"""Reuse frozen v8 event/LIF processing for new-only versus combined training."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import make_bacteria_manuscript_figures as base
import train_bacteria_level_crossing_snn_v6 as encoder
from train_bacteria_temporal_conv_snn_v8 import TemporalConvLIF
from train_bacteria_event_snn_v5 import train
from classify_bacteria_voltage_v9 import Trace, detect_cycles
from validate_bacteria_full_sweep_segments_v2 import split_segments

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis/bacteria_lif_new_batches_20261028_v2'
DATA = Path(r'C:\Users\Jerald_Zhou\OneDrive - Nanyang Technological University\bacteria')
SOURCES = [DATA/'2026-10-16/spike firing', DATA/'2026-10-22/spiking firing/abiotic']
LABELS = list(base.LABELS) + ['Abiotic']
SEED = 20930
original_reader = encoder.numeric_trace

def read_trace(path, modality='periodic'):
    columns = pd.read_csv(path, nrows=0).columns
    if 'CH2 Time' in columns:
        return original_reader(path, modality)
    d = pd.read_csv(path, usecols=['Id Time','Id Voltage']).apply(pd.to_numeric, errors='coerce').dropna()
    t, v = d['Id Time'].to_numpy(float), d['Id Voltage'].to_numpy(float)
    cuts = np.r_[0, np.flatnonzero(np.diff(t)<=0)+1, len(t)]
    lo, hi = max(zip(cuts[:-1],cuts[1:]), key=lambda x:x[1]-x[0])
    return t[lo:hi], v[lo:hi]

def new_segments(extra_aliases=None, exclude=None):
    rows, audit = [], []
    aliases = {'ecoli':'E. coli','sa':'Gram-positive','mutant':'MP-deficient mutant','mr-1':'MR-1','pa':'P. aeruginosa','abiotic':'Abiotic'}
    aliases.update(extra_aliases or {})
    for root in SOURCES:
        for path in sorted(root.rglob('*.csv')):
            info = {'file':str(path), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            if exclude and exclude(root, path):
                audit.append({**info,'status':'excluded_user_condition'}); continue
            match = re.search(r'constant\s+([\d.]+)uA\s+(-?[\d.]+)(?:-\d+)?\s*V',path.stem,re.I)
            if not match:
                audit.append({**info,'status':'not_periodic_constant_current'}); continue
            ua, bias = map(float,match.groups())
            label = next((aliases[x.lower()] for x in reversed(path.parts) if x.lower() in aliases),None)
            info.update(label=label,bias_V=bias,current_uA=ua)
            if label is None or abs(ua-.5)>1e-6 or not 0<=bias<=1.2:
                audit.append({**info,'status':'outside_inherited_label_current_bias_domain'}); continue
            t,v = read_trace(str(path))
            frame = pd.read_csv(path)
            measured_bias = pd.to_numeric(frame['Vg Voltage'],errors='coerce').median()
            if abs(measured_bias-bias)>.02:
                info['filename_bias_V']=bias
                if '2026-10-16' in path.parts and path.parent.name=='ch4' and abs(bias-.2)<1e-6 and abs(measured_bias-.1)<.002:
                    bias=.1
                    info.update(bias_V=bias,bias_correction='User confirmed measured 0.1 V repeat')
                else:
                    audit.append({**info,'status':'filename_recorded_bias_mismatch_pending_confirmation','measured_bias_V':measured_bias}); continue
            tr = Trace(path,label,bias,ua,t,v,None,'firing')
            cycles,_,status = detect_cycles(tr)
            batch = next(part for part in path.parts if re.fullmatch(r'\d{4}-\d{2}-\d{2}',part))
            common = dict(file=str(path),label=label,bias_V=bias,modality='periodic',batch=batch)
            count_before=len(rows)
            if len(cycles)>=6:
                size=5 if len(cycles)>=10 else 3
                for i in range(len(cycles)//size):
                    group=cycles[i*size:(i+1)*size]
                    rows.append({**common,'segment_index':i,'segment_cycles':size,'segment_start_s':min(c['start_s'] for c in group),'segment_end_s':max(c['end_s'] for c in group)})
            elif not status['firing_present']:
                for i,start in enumerate(np.arange(t[0]+.1*(t[-1]-t[0]),t[0]+.9*(t[-1]-t[0])-10+1e-9,10)):
                    if ((t>=start)&(t<start+10)).sum()>=10:
                        rows.append({**common,'segment_index':i,'segment_cycles':0,'segment_start_s':start-t[0],'segment_end_s':start+10-t[0]})
            duration = t[-1]-t[0]
            audit.append({**info,**status,'status':'included' if len(rows)>count_before else 'too_few_cycles_or_duration_for_inherited_segmentation','segments':len(rows)-count_before,'duration_s':duration,'eligible_start_s':.1*duration,'eligible_end_s':.9*duration,'measured_bias_V':measured_bias})
    pd.DataFrame(audit).to_csv(OUT/'source_qc.csv',index=False)
    new=pd.DataFrame(rows)
    new['role']=split_segments(new,np.random.default_rng(20929)).role
    return new

def evaluate(model, rows, events, context, folder, name):
    model.eval()
    with torch.no_grad():
        probs=torch.softmax(model(torch.tensor(context),torch.tensor(events)),dim=1).numpy()
    y=rows.label.map({x:i for i,x in enumerate(LABELS)}).to_numpy(int)
    pred=probs.argmax(1)
    result={'evaluation':name,'n':len(y),'correct':int((y==pred).sum()),'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),'macro_f1':f1_score(y,pred,labels=range(6),average='macro',zero_division=0)}
    table=rows.copy();table['predicted_label']=[LABELS[x] for x in pred]
    for i,label in enumerate(LABELS): table['P_'+label]=probs[:,i]
    table.to_csv(folder/(name+'_predictions.csv'),index=False)
    cm=confusion_matrix(y,pred,labels=range(6))
    pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(folder/(name+'_confusion.csv'))
    pd.DataFrame(classification_report(y,pred,labels=range(6),target_names=LABELS,output_dict=True,zero_division=0)).T.to_csv(folder/(name+'_classification_report.csv'))
    fig,ax=plt.subplots(figsize=(7.5,6),layout='constrained')
    ax.imshow(cm,cmap='Blues')
    for i in range(6):
        for j in range(6):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    short=['E. coli','S. aureus','Mutant','MR-1','P. aeruginosa','Abiotic']
    ax.set(xticks=range(6),yticks=range(6),xticklabels=short,yticklabels=short,xlabel='Predicted',ylabel='True',title=f'{folder.name}: {name}\nAccuracy {result["accuracy"]:.1%}')
    plt.setp(ax.get_xticklabels(),rotation=35,ha='right')
    fig.savefig(folder/(name+'_confusion.png'),dpi=200);fig.savefig(folder/(name+'_confusion.pdf'));plt.close(fig)
    return result

def main():
    if OUT.exists() and any(OUT.iterdir()):raise FileExistsError(OUT)
    OUT.mkdir(parents=True,exist_ok=True)
    new=new_segments()
    old=pd.read_csv(base.SEGMENTS/'all_nonoverlapping_segments.csv').query("modality == 'periodic'")
    manifest=pd.read_csv(base.SEGMENTS/'first_split_segment_manifest.csv').query("modality == 'periodic'")
    old=old.merge(manifest[['file','segment_index','role']],on=['file','segment_index'],validate='one_to_one');old['batch']='old'
    columns=['file','label','bias_V','modality','segment_index','segment_cycles','segment_start_s','segment_end_s','role','batch']
    old=old[columns];new=new[columns]
    combined=pd.concat([old,new],ignore_index=True)
    # Reader adapter changes column names only; inherited event encoder stays unchanged.
    encoder.numeric_trace=read_trace
    events,context,qc=encoder.event_rasters(combined)
    qc.to_csv(OUT/'encoding_qc.csv',index=False)
    combined.to_csv(OUT/'segment_manifest.csv',index=False)
    combined.groupby(['batch','label','role']).size().to_csv(OUT/'sample_counts.csv')
    np.savez_compressed(OUT/'encoded_inputs.npz',events=events,context=context)
    results=[]
    print(combined.groupby(['batch','label','role']).size().to_string(),flush=True)
    for name,subset in [('new_only',combined.batch.ne('old').to_numpy()),('combined',np.ones(len(combined),bool))]:
        folder=OUT/name;folder.mkdir()
        trainmask=subset & combined.role.eq('train').to_numpy()
        valmask=subset & combined.role.eq('validation').to_numpy()
        y=combined.label.map({x:i for i,x in enumerate(LABELS)}).to_numpy(int)
        torch.manual_seed(SEED)
        model=TemporalConvLIF();model.readout=nn.Linear(128,6)
        print(f'TRAIN {name}: {trainmask.sum()} / {valmask.sum()}',flush=True)
        model,history=train(model,context[trainmask],events[trainmask],y[trainmask],context[valmask],events[valmask],y[valmask],epochs=160,seed=SEED)
        history.to_csv(folder/'epoch_history.csv',index=False)
        torch.save({'state_dict':model.state_dict(),'labels':LABELS,'beta':model.beta,'seed':SEED},folder/'trained_lif.pt')
        for evaluation,mask in [('all_heldout',valmask),('new_heldout',valmask & combined.batch.ne('old').to_numpy())]:
            res=evaluate(model,combined.loc[mask].reset_index(drop=True),events[mask],context[mask],folder,evaluation)
            results.append({'training':name,**res});print(results[-1],flush=True)
        fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
        for ax,metric in zip(axes,['loss','accuracy']):
            ax.plot(history.epoch,history['training_'+metric],label='Training')
            ax.plot(history.epoch,history['validation_'+metric],label='Held-out segments')
            ax.set(xlabel='Epoch',ylabel=metric.capitalize());ax.legend(frameon=False)
        fig.savefig(folder/'learning_curves.png',dpi=200);fig.savefig(folder/'learning_curves.pdf');plt.close(fig)
    pd.DataFrame(results).to_csv(OUT/'comparison.csv',index=False)
    config={'labels':LABELS,'epochs':160,'seed':SEED,'model':'Inherited v8 temporal Conv1D -> 128 LIF -> spike-count linear readout; six outputs; no MLP trained','preprocessing':'Inherited v9 cycle detection and v2 segmentation: 30 mV prominence, central 10-90%, 5 cycles (3 for 6-9 cycles); nonfiring 10 s windows; inherited v6 64-step/48-channel absolute level crossings, bias one-hot + duration','negative_bias':'Excluded and logged: outside unchanged 0-1.2 V encoder domain','split':'Old manifest unchanged; new 80/20 per-file random split seed 20929; identical new held-out windows in both runs','interpretation':'Within-record segment validation, NOT independent-device/culture/day generalization. Final epoch reported without selecting best validation epoch.'}
    (OUT/'method.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(pd.DataFrame(results).to_string(index=False),flush=True)

if __name__=='__main__':main()
