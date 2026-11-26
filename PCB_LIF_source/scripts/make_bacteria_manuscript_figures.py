"""Publication-style bacteria neuron plots from frozen raw/extracted data.

Run: .venv-oect/Scripts/python.exe scripts/make_bacteria_manuscript_figures.py
The neural-network results are within-record segment validation only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib import colors
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, precision_recall_curve,
                             roc_curve, roc_auc_score)
from sklearn.preprocessing import RobustScaler, label_binarize
from torch import nn

from classify_bacteria_full_sweep import LABELS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "analysis" / "bacteria_manuscript_figures_20260929_v1"
FULL = ROOT / "analysis" / "bacteria_full_sweep_20260929_v1"
SEGMENTS = ROOT / "analysis" / "bacteria_full_sweep_segment_validation_20260929_v2"
FIRING = Path(r"C:\Users\Jerald_Zhou\Desktop\Bacteria Neuron\data\2026-09-10\spiking firing")
ORDER = {"E. coli":"e coli", "Gram-positive":"gram+", "MP-deficient mutant":"mutant",
         "MR-1":"MR-1", "P. aeruginosa":"PA"}
PALETTE = {"E. coli":"#2878B5", "Gram-positive":"#DE822B",
           "MP-deficient mutant":"#9A61A5", "MR-1":"#328E76",
           "P. aeruginosa":"#D35356"}
SHORT = ["E. coli","Gram+","Mutant","MR-1","P. aeruginosa"]
FEATURES = ["bias_V","firing_present","baseline_V","Vpeak_spike_V",
            "Vvalley_spike_V","amplitude_V","period_s","frequency_Hz",
            "charge_10_90_s","reset_90_10_s","reset_charge_ratio",
            "halfwidth_fraction","pulse_area_normalized","period_cv"]
SEED = 20929
EPOCHS = 80

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.linewidth":0.8,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "svg.fonttype":"none","pdf.fonttype":42,"savefig.facecolor":"white"})


def save(fig: plt.Figure, out: Path, stem: str) -> None:
    for ext in ("png","pdf","svg"):
        fig.savefig(out / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def get_trace(path: Path) -> tuple[np.ndarray,np.ndarray]:
    d = pd.read_csv(path, usecols=["CH2 Time","CH2 Voltage"])
    t,y=d["CH2 Time"].to_numpy(float),d["CH2 Voltage"].to_numpy(float)
    valid=np.isfinite(t)&np.isfinite(y)
    return t[valid],y[valid]


def select_center(t: np.ndarray, y: np.ndarray, window: float=10.0) -> tuple[np.ndarray,np.ndarray]:
    midpoint = (t[0]+t[-1])/2
    start = midpoint-window/2
    mask=(t>=start)&(t<=start+window)
    return t[mask]-start,y[mask]


def raw_grid(out: Path) -> None:
    fig,axes=plt.subplots(5,3,figsize=(10.2,11.2),layout="constrained",sharex=True)
    for i,label in enumerate(LABELS):
        for j,bias in enumerate((0.4,0.5,0.6)):
            path=FIRING/ORDER[label]/f"constant 0.5uA {bias:.1f}V.csv"
            t,y=select_center(*get_trace(path))
            ax=axes[i,j]
            ax.plot(t,y,color=PALETTE[label],lw=1.1)
            if i==0:
                ax.set_title(f"Bias {bias:.1f} V",fontsize=10)
            if j==0:
                ax.set_ylabel(label+"\nOutput (V)",fontsize=8.5)
            else:
                ax.set_ylabel("Output (V)")
            ax.grid(alpha=.12,lw=.5)
            if i==4:
                ax.set_xlabel("Time (s)")
    save(fig,out,"Fig1_Raw_waveforms_5species_3biases")


def mr1_3d(out: Path) -> None:
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    fig=plt.figure(figsize=(10.0,7.0))
    ax=fig.add_subplot(111,projection="3d")
    cmap=plt.get_cmap("viridis")
    rows=[]
    bias_list=[0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7]
    for bias in bias_list:
        path=FIRING/"MR-1"/f"constant 0.5uA {bias:g}V.csv"
        t,y=select_center(*get_trace(path),window=10)
        ax.plot(t,np.full_like(t,bias),y,color=cmap(bias/0.7),lw=1.65)
        ax.plot([0,10],[bias,bias],[0,0],color="#cccccc",lw=.5)
        rows.extend({"time_in_window_s":float(tt),"bias_V":bias,"output_V":float(vv),
                     "source_file":str(path)} for tt,vv in zip(t,y))
    ax.set(xlabel="Time (s)",ylabel="Applied bias (V)",zlabel="Output voltage (V)")
    ax.view_init(elev=26,azim=-62)
    ax.set_box_aspect((1.7,1.1,1.0))
    ax.set_yticks(bias_list)
    ax.set_zlim(bottom=0)
    fig.subplots_adjust(left=.03,right=.9,bottom=.03,top=.96)
    save(fig,out,"Fig2_MR1_spiking_3D_all_biases")
    pd.DataFrame(rows).to_csv(out/"Fig2_MR1_3D_source_data.csv",index=False)


def voltage_profiles(out: Path) -> None:
    d=pd.read_csv(FULL/"all_measured_biases_long.csv")
    specs=[("firing_present","Firing state",""),
           ("Vpeak_spike_V","Spike peak","V"),
           ("Vvalley_spike_V","Spike valley","V"),
           ("period_s","Spike period","s"),
           ("reset_charge_ratio","Reset / charge time","ratio"),
           ("input_current_at_onset_uA","Onset current (ramp)","uA")]
    fig,axes=plt.subplots(2,3,figsize=(12.6,7.3),layout="constrained")
    for k,(feature,title,unit) in enumerate(specs):
        ax=axes.flat[k]
        modality="latency" if k==5 else "periodic"
        for label in LABELS:
            g=d.loc[(d.label==label)&(d.modality==modality)].sort_values("bias_V")
            ax.plot(g.bias_V,g[feature],"o-",lw=1.25,ms=3.7,
                    color=PALETTE[label],label=label)
        ax.set(xlabel="Applied bias (V)",ylabel=unit,title=f"({chr(97+k)}) {title}")
        ax.grid(alpha=.18,lw=.5)
        if k==0:
            ax.set_yticks([0,1],["No spike","Spiking"])
    axes[0,0].legend(fontsize=7,frameon=False,ncol=1,loc="best")
    save(fig,out,"Fig3_Full_voltage_fingerprint")
    d.to_csv(out/"Fig3_fingerprint_source_data.csv",index=False)


class SmallNetwork(nn.Module):
    def __init__(self, features: int):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(features,64),nn.ReLU(),nn.Dropout(.12),
                                   nn.Linear(64,32),nn.ReLU())
        self.classifier=nn.Linear(32,5)

    def forward(self,x,return_embedding=False):
        embed=self.encoder(x)
        return embed if return_embedding else self.classifier(embed)


def train_network(out: Path) -> tuple[pd.DataFrame,pd.DataFrame,np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    source=pd.read_csv(SEGMENTS/"all_nonoverlapping_segments.csv")
    source=source.loc[source.modality=="periodic"].copy()
    manifest=pd.read_csv(SEGMENTS/"first_split_segment_manifest.csv")
    manifest=manifest.loc[manifest.modality=="periodic",
                          ["file","segment_index","role"]]
    merged=source.merge(manifest,on=["file","segment_index"],how="left",validate="one_to_one")
    if merged.role.isna().any():
        raise ValueError("Unassigned source segments in split manifest")
    tr=merged.role=="train"
    va=merged.role=="validation"
    X=merged[FEATURES].to_numpy(float)
    imputer=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
    scaler=RobustScaler()
    Xtr=np.clip(scaler.fit_transform(imputer.fit_transform(X[tr])), -8, 8).astype(np.float32)
    Xva=np.clip(scaler.transform(imputer.transform(X[va])), -8, 8).astype(np.float32)
    y=merged.label.map({label:i for i,label in enumerate(LABELS)}).to_numpy(int)
    ytr,yva=y[tr],y[va]
    Xt=torch.tensor(Xtr)
    Xv=torch.tensor(Xva)
    yt=torch.tensor(ytr,dtype=torch.long)
    yv=torch.tensor(yva,dtype=torch.long)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    network=SmallNetwork(Xtr.shape[1])
    optimizer=torch.optim.AdamW(network.parameters(),lr=0.001,weight_decay=.01)
    history=[]
    for epoch in range(1,EPOCHS+1):
        network.train()
        for batch in torch.randperm(len(Xt)).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(network(Xt[batch]),yt[batch])
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            train_logits=network(Xt)
            val_logits=network(Xv)
            tl=float(nn.functional.cross_entropy(train_logits,yt))
            vl=float(nn.functional.cross_entropy(val_logits,yv))
            ta=float((train_logits.argmax(1)==yt).float().mean())
            v_acc=float((val_logits.argmax(1)==yv).float().mean())
        history.append({"epoch":epoch,"train_loss":tl,"validation_loss":vl,
                        "train_accuracy":ta,"validation_accuracy":v_acc})
    history_df=pd.DataFrame(history)
    history_df.to_csv(out/"Fig4_training_history.csv",index=False)
    with torch.no_grad():
        logits=network(Xv)
        probabilities=torch.softmax(logits,dim=1).numpy()
        embedding=network(Xv,return_embedding=True).numpy()
    val=merged.loc[va,["file","label","bias_V","segment_index","segment_start_s","segment_end_s"]].copy()
    val["predicted_label"]=[LABELS[i] for i in probabilities.argmax(axis=1)]
    for i,label in enumerate(LABELS):
        val["P_"+label]=probabilities[:,i]
    val.to_csv(out/"Fig5_validation_segment_predictions.csv",index=False)
    torch.save({"state_dict":network.state_dict(),"features":FEATURES,"labels":LABELS,
                "imputer":imputer,"scaler":scaler,"seed":SEED,"epochs":EPOCHS},
               out/"network_checkpoint.pt")
    return history_df,val,yva,probabilities,embedding,Xva


def training_curves(history: pd.DataFrame,out: Path) -> None:
    fig,axes=plt.subplots(1,2,figsize=(9.3,3.65),layout="constrained")
    for ax,kind,ylabel in zip(axes,["loss","accuracy"],["Cross-entropy loss","Segment accuracy"]):
        ax.plot(history.epoch,history[f"train_{kind}"],color="#2878B5",lw=1.5,label="Training")
        ax.plot(history.epoch,history[f"validation_{kind}"],color="#D35356",lw=1.5,label="Held-out segments")
        ax.set(xlabel="Epoch",ylabel=ylabel)
        ax.grid(alpha=.18)
    axes[0].set_title("(a) Optimization")
    axes[1].set_title("(b) Within-record validation")
    axes[0].legend(frameon=False,fontsize=8)
    save(fig,out,"Fig4_Neural_network_epochs")


def neural_confusions(val: pd.DataFrame,y: np.ndarray,probs: np.ndarray,out: Path) -> None:
    predicted=probs.argmax(axis=1)
    cm=confusion_matrix(y,predicted,labels=range(5))
    pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(out/"Fig5_segment_confusion.csv")
    # Equal weight per measured voltage when assembling each species's full sweep.
    profile_rows=[]
    for label,g in val.groupby("label"):
        per_bias=g.groupby("bias_V")[["P_"+x for x in LABELS]].mean()
        pooled=per_bias.mean(axis=0).to_numpy(float)
        profile_rows.append({"label":label,"n_measured_biases":len(per_bias),
                             "predicted_label":LABELS[int(pooled.argmax())],
                             **{f"P_{name}":float(pooled[i]) for i,name in enumerate(LABELS)}})
    profiles=pd.DataFrame(profile_rows)
    profiles.to_csv(out/"Fig5_full_sweep_NN_predictions.csv",index=False)
    cm2=confusion_matrix(profiles.label,profiles.predicted_label,labels=LABELS)
    pd.DataFrame(cm2,index=LABELS,columns=LABELS).to_csv(out/"Fig5_full_sweep_NN_confusion.csv")
    fig,axs=plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
    for ax,matrix,title in ((axs[0],cm,"(a) Held-out segments"),
                            (axs[1],cm2,"(b) Full sweeps, pooled by bias")):
        norm=matrix/np.maximum(matrix.sum(axis=1,keepdims=True),1)
        ax.imshow(norm,cmap="Blues",vmin=0,vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j,i,str(matrix[i,j]),ha="center",va="center",fontsize=8,
                        color="white" if norm[i,j]>.55 else "#26323d")
        ax.set(xticks=np.arange(5),yticks=np.arange(5),xticklabels=SHORT,yticklabels=SHORT,
               xlabel="Predicted",ylabel="True",title=title)
        ax.tick_params(axis="x",rotation=25)
    save(fig,out,"Fig5_Neural_network_confusion")


def ablation(out: Path) -> None:
    p=pd.read_csv(SEGMENTS/"segment_level_full_sweep_predictions.csv")
    variants=["periodic_only","latency_only","combined_waveform","combined_onset"]
    labels=["Periodic","Latency","Both: waveform","Both: +onset"]
    data=[p.loc[p.variant==v].groupby("repeat").correct.mean().to_numpy(float) for v in variants]
    fig,ax=plt.subplots(figsize=(7.8,4.2),layout="constrained")
    rng=np.random.default_rng(SEED)
    for i,values in enumerate(data):
        x=i+rng.uniform(-.12,.12,size=len(values))
        ax.scatter(x,values,s=15,alpha=.42,color="#5A788F",edgecolors="none")
        ax.errorbar(i,float(values.mean()),yerr=float(values.std(ddof=1)),fmt="D",
                    color="#C7434A",ms=6,lw=1.3,capsize=3)
        ax.text(i,float(values.mean())+.065,f"{values.mean():.1%}",ha="center",fontsize=9)
    ax.set(xticks=range(4),xticklabels=labels,ylim=(0,1.14),ylabel="Full-sweep accuracy per split",
           xlabel="Input",title="Thirty within-record segment splits")
    ax.grid(axis="y",alpha=.2)
    save(fig,out,"Fig6_Modality_ablation_30_splits")
    p.to_csv(out/"Fig6_ablation_source_data.csv",index=False)


def embedding_and_roc(y: np.ndarray,probs: np.ndarray,emb: np.ndarray,out: Path) -> None:
    position=PCA(n_components=2,random_state=SEED).fit_transform(emb)
    pd.DataFrame({"label":[LABELS[i] for i in y],"PC1":position[:,0],"PC2":position[:,1]}).to_csv(
        out/"Fig7_embedding_coordinates.csv",index=False)
    fig,ax=plt.subplots(figsize=(5.3,4.25),layout="constrained")
    for i,name in enumerate(LABELS):
        ix=y==i
        ax.scatter(position[ix,0],position[ix,1],s=20,alpha=.76,
                   color=PALETTE[name],label=name)
    ax.set(xlabel="PC1 of learned representation",ylabel="PC2 of learned representation",
           title="Held-out segment embeddings")
    ax.legend(fontsize=7,frameon=False,loc="best")
    save(fig,out,"Fig7_Neural_embedding_PCA")

    fig,axes=plt.subplots(1,2,figsize=(9.5,3.9),layout="constrained")
    curve_rows=[]
    for i,name in enumerate(LABELS):
        binary=(y==i).astype(int)
        if len(np.unique(binary))<2:
            continue
        fpr,tpr,_=roc_curve(binary,probs[:,i])
        precision,recall,_=precision_recall_curve(binary,probs[:,i])
        roc_area=auc(fpr,tpr)
        pr_area=auc(recall[::-1],precision[::-1])
        axes[0].plot(fpr,tpr,color=PALETTE[name],lw=1.25,label=f"{name} ({roc_area:.2f})")
        axes[1].plot(recall,precision,color=PALETTE[name],lw=1.25,label=f"{name} ({pr_area:.2f})")
        curve_rows.extend({"class":name,"curve":"ROC","x":float(a),"y":float(b)} for a,b in zip(fpr,tpr))
        curve_rows.extend({"class":name,"curve":"PR","x":float(a),"y":float(b)} for a,b in zip(recall,precision))
    axes[0].plot([0,1],[0,1],ls="--",lw=.8,color="#aaaaaa")
    axes[0].set(title="(a) One-vs-rest ROC",xlabel="False-positive rate",ylabel="True-positive rate")
    axes[1].set(title="(b) Precision-recall",xlabel="Recall",ylabel="Precision")
    for ax in axes:
        ax.set(xlim=(0,1),ylim=(0,1.02))
        ax.legend(fontsize=7,frameon=False,loc="lower right")
        ax.grid(alpha=.16)
    save(fig,out,"Fig8_Neural_ROC_PR")
    pd.DataFrame(curve_rows).to_csv(out/"Fig8_ROC_PR_source_data.csv",index=False)


def write_guide(out: Path,history: pd.DataFrame,val: pd.DataFrame) -> None:
    acc=accuracy_score(val.label,val.predicted_label)
    text=("# Bacterial neuron figure package\n\n"
          "All panels are derived from the specified raw CSVs or frozen v9 feature extractions; no synthetic traces. "
          "Use the PDF/SVG exports for final composition and the corresponding CSVs for Origin.\n\n"
          "Fig1: Five species, three representative common biases, actual central 10 s raw CH2 voltage. "
          "Fig2: MR-1 at every measured 0-0.7 V bias as independent 3D line traces, each a central 10 s window. "
          "Fig3: All-bias feature curves and current-ramp onset data, with gaps where no spike/measurement exists. "
          "Fig4: Real training and held-out-segment loss/accuracy across 80 epochs. "
          "Fig5: Neural confusion matrices for held-out segments and pooled full-bias queries in one fixed split. "
          "Fig6: Thirty random split ablation of periodic, latency and their combinations. "
          "Fig7: PCA of the neural representation for held-out segments. "
          "Fig8: One-vs-rest ROC and precision-recall curves for the same held-out segments.\n\n"
          f"Network split: {len(val)} held-out periodic segments; last-epoch accuracy {acc:.3f}. "
          "The 30-split result in Fig6 is from the separate distance-based full-sweep classifier; "
          "do not interchange its accuracy with the neural-network score.\n\n"
          "Scientific boundary: train and validation segments came from the same original files. "
          "These figures assess within-record repeatability, not accuracy on independent cultures, devices, or sessions. "
          "The latency onset is measured only once per raw latency trace; Fig6 shows with/without that shared value. "
          "A high periodic-only score does not establish incremental value from latency; in these data it does not improve accuracy.\n")
    (out/"FIGURE_GUIDE.md").write_text(text,encoding="utf-8")


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=DEFAULT_OUT)
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory already contains files: {args.output}")
    args.output.mkdir(parents=True,exist_ok=True)
    raw_grid(args.output)
    print("Fig1 raw traces",flush=True)
    mr1_3d(args.output)
    print("Fig2 MR-1 3D",flush=True)
    voltage_profiles(args.output)
    print("Fig3 profiles",flush=True)
    history,val,y,prob,emb,_=train_network(args.output)
    print("NN trained; last val accuracy",accuracy_score(val.label,val.predicted_label),flush=True)
    training_curves(history,args.output)
    neural_confusions(val,y,prob,args.output)
    ablation(args.output)
    embedding_and_roc(y,prob,emb,args.output)
    write_guide(args.output,history,val)
    (args.output/"run_config.json").write_text(json.dumps({"seed":SEED,"epochs":EPOCHS,
       "segment_manifest":str(SEGMENTS/"first_split_segment_manifest.csv"),
       "model":"64-32 MLP on bias plus periodic cycle features",
       "neural_evaluation":"within-record held-out segments; fixed first split",
       "full_sweep_ablation":"30 repeated random within-record splits; nearest fingerprint, separate from NN"},indent=2),encoding="utf-8")
    print("OUTPUT",args.output,flush=True)


if __name__=="__main__":
    main()
