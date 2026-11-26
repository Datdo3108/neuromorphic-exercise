"""Fixed-split test of continuous baseline voltage for nonfiring segments."""
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from train_bacteria_lif_new_batches import ROOT, read_trace
from train_bacteria_temporal_conv_snn_v8 import TemporalConvLIF

RUN = ROOT / 'analysis/bacteria_lif_pa_merged_20seeds_20261106_v1'
INPUT = RUN.with_name(RUN.name + '_inputs')
PREVIOUS = ROOT / 'analysis/bacteria_lif_pa_baseline_20261109_v1'
OUT = ROOT / 'analysis/bacteria_lif_pa_baseline_20261109_v2'
SEED = 20931
LOW_BIASES_V = (0., .1)


def wave_features(rows):
    records = []
    for file, group in rows.groupby('file', sort=False):
        t, v = read_trace(file)
        t = t - t[0]
        for i, row in group.iterrows():
            lo, hi = np.searchsorted(t, [row.segment_start_s, row.segment_end_s])
            w = v[lo:hi]
            if len(w) < 2 or not np.isfinite(w).all():
                raise ValueError(f'Invalid segment {i} in {file}')
            p05, median, p95 = np.quantile(w, [.05, .5, .95])
            records.append((i, median, p95-p05))
    return pd.DataFrame(records, columns=['row_id','baseline_V','p95_minus_p05_V']).set_index('row_id')


def fit(x, e, y, ti, vi, name):
    torch.manual_seed(SEED)
    model = TemporalConvLIF()
    if int(y.max()) == 5:
        model.readout = nn.Linear(model.readout.in_features, 6)
    if x.shape[1] != model.context.in_features:
        original = model.context
        rng = torch.get_rng_state()
        model.context = nn.Linear(x.shape[1], original.out_features)
        torch.set_rng_state(rng)
        with torch.no_grad():
            model.context.weight.zero_()
            model.context.weight[:, :original.in_features].copy_(original.weight)
            model.context.bias.copy_(original.bias)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    best = (-1, -float('inf'))
    history = []
    for epoch in range(1, 101):
        model.train()
        for batch in ti[torch.randperm(len(ti))].split(128):
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(x[batch], e[batch]), y[batch]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(x[vi], e[vi])
            pred = logits.argmax(1)
            score = (int(pred.eq(y[vi]).sum()), -float(nn.functional.cross_entropy(logits,y[vi])))
        history.append((epoch, score[0]/len(vi), -score[1]))
        if score > best:
            best, best_pred = score, pred.numpy()
            torch.save(dict(state_dict=model.state_dict(), epoch=epoch, seed=SEED,
                            context_dim=x.shape[1]), OUT/f'{name}_best.pt')
        if epoch % 25 == 0:
            print(name, epoch, history[-1], flush=True)
    pd.DataFrame(history, columns=['epoch','validation_accuracy','validation_loss']).to_csv(
        OUT/f'{name}_history.csv', index=False)
    return best_pred


def main():
    OUT.mkdir()
    torch.set_num_threads(2)
    r = pd.read_csv(RUN/'5_classes/pooled_split_manifest.csv')
    raw = pd.read_csv(INPUT/'segment_manifest.csv')
    keep = raw.label.ne('Abiotic').to_numpy()
    assert raw.loc[keep,['file','segment_index','label']].values.tolist() == r[['file','segment_index','label']].values.tolist()
    with np.load(INPUT/'encoded_inputs.npz') as z:
        x, e = torch.tensor(z['context'][keep]), torch.tensor(z['events'][keep])
    nonfiring = r.segment_cycles.eq(0)
    cache = PREVIOUS/'baseline_features.csv'
    if cache.is_file():
        saved = pd.read_csv(cache)
        keys = ['file','segment_index','segment_start_s','segment_end_s','role']
        pd.testing.assert_frame_equal(saved[keys],r[keys],check_dtype=False)
        r = r.join(saved[['baseline_V','p95_minus_p05_V']])
    else:
        r = r.join(wave_features(r.loc[nonfiring]))
    assert r.baseline_V.notna().equals(nonfiring)
    r['low_bias'] = np.isclose(r.bias_V.to_numpy()[:,None],LOW_BIASES_V,rtol=0,atol=1e-6).any(axis=1)
    r.to_csv(OUT/'baseline_features.csv', index=False)
    print('Nonfiring:', int(nonfiring.sum()), 'Low-bias segments:', int(r.low_bias.sum()), flush=True)
    ti, vi = (torch.tensor(np.flatnonzero(r.role.eq(role))) for role in ['train','validation'])
    # Recover the original randomized index order, not manifest row order.
    from sklearn.model_selection import train_test_split
    train, valid = train_test_split(np.arange(len(r)), test_size=.2, stratify=r.label, random_state=42)
    assert set(train)==set(ti.tolist()) and set(valid)==set(vi.tolist())
    ti, vi = torch.tensor(train), torch.tensor(valid)
    c = torch.load(RUN/'5_classes/run_2_best_lif.pt', weights_only=True, map_location='cpu')
    labels = c['labels']
    y = torch.tensor(r.label.map({s:i for i,s in enumerate(labels)}).to_numpy())
    ref = TemporalConvLIF()
    ref.load_state_dict(c['state_dict'])
    ref.eval()
    with torch.no_grad():
        pred_ref = ref(x[vi],e[vi]).argmax(1).numpy()
    vtrain = r.loc[r.role.eq('train') & nonfiring,'baseline_V']
    mu, sd = vtrain.mean(), vtrain.std(ddof=0)
    assert np.isfinite(sd) and sd > 0
    baseline = ((r.baseline_V-mu)/sd).fillna(0).to_numpy(np.float32)
    xx = torch.cat([x,torch.tensor(baseline[:,None])],1)
    (OUT/'method.json').write_text(json.dumps(dict(seed=SEED, labels=labels,
        baseline='Median raw drain voltage per nonfiring segment; training-only z score; zero for firing',
        mean_V=mu, sd_V=sd, excluded_gate_bias_V=LOW_BIASES_V,
        fallback='Exclude 0 and 0.1 V across all classes unless baseline improves nonfiring accuracy without reducing overall accuracy. Compare on the same retained validation rows.',
        selection='Exploratory best epoch by validation accuracy, then validation loss'), indent=2),encoding='utf-8')
    pred_base = fit(xx,e,y,ti,vi,'baseline_added')
    nf = nonfiring.to_numpy()[vi]
    truth = y[vi].numpy()
    saved = r.iloc[vi].copy()
    saved['reference_prediction'] = np.array(labels)[pred_ref]
    saved['baseline_prediction'] = np.array(labels)[pred_base]
    saved.to_csv(OUT/'validation_predictions.csv',index=False)
    summary = []
    def report(name, pred, mask):
        mr1 = saved.label.eq('MR-1').to_numpy()
        for group, sel in [('all', mask), ('nonfiring',mask & nf), ('firing',mask & ~nf),
                           ('MR-1',mask & mr1), ('MR-1 nonfiring',mask & mr1 & nf)]:
            summary.append(dict(model=name,subset=group,n=int(sel.sum()),
                                correct=int((pred[sel]==truth[sel]).sum()),
                                accuracy=float((pred[sel]==truth[sel]).mean()) if sel.any() else None))
    full = np.ones(len(vi),bool)
    report('original',pred_ref,full)
    report('baseline_added',pred_base,full)
    pd.DataFrame(summary).to_csv(OUT/'comparison.csv',index=False)
    ref_ok, base_ok = pred_ref==truth, pred_base==truth
    if base_ok[nf].sum() <= ref_ok[nf].sum() or base_ok.sum() < ref_ok.sum():
        excluded = r.low_bias.to_numpy()
        retained = ~excluded[vi]
        kept_train = ti[~excluded[ti]]
        assert len(set(y[kept_train].tolist()))==len(labels)
        report('original_same_retained_rows',pred_ref,retained)
        pred_filtered = fit(x,e,y,kept_train,vi[retained],'low_bias_removed')
        pred = pred_ref.copy()
        pred[retained] = pred_filtered
        report('low_bias_removed',pred,retained)
        saved['low_bias_removed_prediction'] = np.where(retained,np.array(labels)[pred],'')
        saved.to_csv(OUT/'validation_predictions.csv',index=False)
    pd.DataFrame(summary).to_csv(OUT/'comparison.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
