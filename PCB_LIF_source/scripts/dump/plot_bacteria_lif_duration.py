"""Plot available epoch scores and checkpoint confusion matrices."""
import re
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import compare_bacteria_lif_baseline as base


def main():
    p = base.ROOT/'analysis/bacteria_lif_event_dedup_duration_v1'
    out = p/'figures'
    out.mkdir(exist_ok=True)
    rows = pd.read_csv(p/'split_manifest.csv')
    labels = sorted(set(rows.label)-{'Abiotic'})+['Abiotic']
    short = ['E. coli','Gram+','Mutant','MR-1','PA','Abiotic']
    valid = rows.role.eq('validation').to_numpy()
    raw = pd.read_csv(base.INPUT/'segment_manifest.csv')
    keep = raw.segment_cycles.gt(0).to_numpy()
    assert raw.loc[keep,'file'].tolist()==rows.file.tolist()
    with np.load(base.INPUT/'encoded_inputs.npz') as z:
        e,x = z['events'][keep][valid],z['context'][keep][valid]
    truth = rows.loc[valid,'label'].map(dict(zip(labels,range(6)))).to_numpy()
    log = p.with_suffix('.stdout.log').read_text(encoding='utf-8')
    torch.set_num_threads(2)
    fig,ax = plt.subplots(figsize=(5.6,3.5),layout='constrained')
    for name,title,color in [('with_duration','With duration','#23649a'),('without_duration','Without duration','#bc6139')]:
        history = p/f'{name}_history.csv'
        if history.exists():
            d = pd.read_csv(history)
        else:
            points = re.findall(rf'^{name} (\d+) \(\d+, ([\d.]+),',log,re.M)
            d = pd.DataFrame([(int(a),float(b)) for a,b in points],columns=['epoch','validation_accuracy'])
        if len(d):
            ax.plot(d.epoch,d.validation_accuracy*100,label=title,marker='o' if len(d)<10 else None,color=color)
        checkpoint = p/f'{name}_best.pt'
        if not checkpoint.exists():
            continue
        c = torch.load(checkpoint,map_location='cpu',weights_only=True)
        context = x.copy()
        if name == 'without_duration':
            context[:,-1] = 0
        model = base.TemporalConvLIF(context_dim=c['context_dim'])
        model.readout = torch.nn.Linear(model.readout.in_features,6)
        model.load_state_dict(c['state_dict'])
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(context),torch.tensor(e)).argmax(1).numpy()
        cm = confusion_matrix(truth,pred,labels=range(6))
        pd.DataFrame(cm,index=labels,columns=labels).to_csv(out/f'{name}_confusion.csv')
        cf,ca = plt.subplots(figsize=(5.4,4.4),layout='constrained')
        ca.imshow(cm,cmap='Blues',vmin=0)
        for (i,j),n in np.ndenumerate(cm):
            ca.text(j,i,str(n),ha='center',va='center',color='white' if n>cm.max()/2 else '#202020')
        ca.set(xticks=range(6),yticks=range(6),xticklabels=short,yticklabels=short,
               xlabel='Predicted class',ylabel='True class',
               title=f'{title} | Epoch {c["epoch"]} | {cm.trace()}/{cm.sum()} ({cm.trace()/cm.sum():.2%})')
        plt.setp(ca.get_xticklabels(),rotation=35,ha='right')
        for ext in ['png','pdf']:
            cf.savefig(out/f'{name}_confusion.{ext}',dpi=240)
        plt.close(cf)
        print(name,c['epoch'],cm.trace(),cm.sum(),flush=True)
    ax.set(xlabel='Epoch',ylabel='Validation accuracy (%)',xlim=(0,101))
    if ax.lines:
        ax.legend(frameon=False)
    for ext in ['png','pdf']:
        fig.savefig(out/f'epoch_accuracy.{ext}',dpi=240)
    plt.close(fig)


if __name__=='__main__':
    main()
