"""Compare duration context after grouping identical event tensors."""
import hashlib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
import compare_bacteria_lif_baseline as baseline


def main():
    out = baseline.ROOT/'analysis/bacteria_lif_event_dedup_duration_v1'
    out.mkdir()
    baseline.OUT = out
    torch.set_num_threads(2)
    r = pd.read_csv(baseline.INPUT/'segment_manifest.csv')
    keep = r.segment_cycles.gt(0).to_numpy()
    r = r.loc[keep].reset_index(drop=True)
    with np.load(baseline.INPUT/'encoded_inputs.npz') as z:
        e, x = z['events'][keep], z['context'][keep]
    assert x.shape[1] == 14
    np.testing.assert_allclose(x[:,-1], np.log1p(r.segment_end_s-r.segment_start_s)/np.log1p(30),atol=1e-6)
    labels = sorted(set(r.label)-{'Abiotic'})+['Abiotic']
    y = r.label.map(dict(zip(labels,range(6)))).to_numpy()
    groups = np.array([hashlib.sha256(w.tobytes()).hexdigest() for w in e])
    ti, vi = next(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(e,y,groups))
    assert not set(groups[ti]) & set(groups[vi])
    assert set(y[ti]) == set(y[vi]) == set(range(6))
    r['event_hash'] = groups
    r['role'] = 'train'
    r.loc[vi,'role'] = 'validation'
    r.to_csv(out/'split_manifest.csv',index=False)
    print(f'Train: {len(ti)}, validation: {len(vi)}, overlapping event hashes: 0',flush=True)
    held = r.iloc[vi].copy()
    results = []
    for name, context in [('with_duration',x),('without_duration',x.copy())]:
        if name == 'without_duration':
            context[:,-1] = 0
        pred = baseline.fit(torch.tensor(context),torch.tensor(e),torch.tensor(y),
                            torch.tensor(ti),torch.tensor(vi),name)
        held[name] = np.array(labels)[pred]
        held.to_csv(out/'predictions.csv',index=False)
        for label, mask in [('all',np.ones(len(vi),bool)),*((s,y[vi]==i) for i,s in enumerate(labels))]:
            correct = int((pred[mask]==y[vi][mask]).sum())
            results.append(dict(model=name,label=label,n=int(mask.sum()),correct=correct,accuracy=correct/mask.sum()))
        pd.DataFrame(results).to_csv(out/'comparison.csv',index=False)
        print(results[-7:],flush=True)


if __name__ == '__main__':
    main()
