from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel,wilcoxon
from sklearn.metrics import roc_curve,precision_recall_curve,auc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read_scores(paths):
    frames=[pd.read_csv(p) for p in paths]; d=pd.concat(frames,ignore_index=True)
    if d.duplicated(['dataset','image_id','seed']).any(): raise ValueError('Duplicate image/seed rows')
    if d.dataset.nunique()!=1 or d.split.nunique()!=1: raise ValueError('Use a single dataset and split')
    sets=[set(g.image_id) for _,g in d.groupby('seed')]
    if any(s!=sets[0] for s in sets): raise ValueError('Seed runs must contain identical images')
    for k in ('area','solidity'):
        if (d.groupby('image_id')[k].agg(lambda x:x.max()-x.min())>1e-8).any(): raise ValueError('Ground truth differs across seeds')
    out=d.groupby(['dataset','image_id','split'],as_index=False)[['dsc','iou','hd95','bf1','area','solidity']].mean()
    out.attrs['seeds']=sorted(d.seed.unique().tolist()); return out

def paired(a,b):
    if a.attrs.get('seeds')!=b.attrs.get('seeds'): raise ValueError('Seed sets differ')
    if set(a.image_id)!=set(b.image_id): raise ValueError('Paired image IDs differ')
    if a.dataset.iloc[0]!=b.dataset.iloc[0] or a.split.iloc[0]!=b.split.iloc[0]: raise ValueError('Dataset/split mismatch')
    d=a.merge(b,on='image_id',suffixes=('_p','_b'),validate='one_to_one'); x=d.dsc_p; y=d.dsc_b; diff=x-y
    t,p=ttest_rel(x,y); w=wilcoxon(x,y).pvalue if (diff!=0).any() else 1.
    return dict(n=len(d),df=len(d)-1,mean_dsc=y.mean(),difference=diff.mean(),sd_difference=diff.std(ddof=1),t=t,p_t=p,p_w=w)

def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); out=np.empty_like(p); out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p))))); return out

def subgroups(a,b):
    if a.attrs.get('seeds')!=b.attrs.get('seeds') or a.dataset.iloc[0]!=b.dataset.iloc[0] or a.split.iloc[0]!=b.split.iloc[0]: raise ValueError('Seed, dataset or split mismatch')
    if set(a.image_id)!=set(b.image_id): raise ValueError('Subgroup comparison must use same IDs')
    d=a.merge(b[['image_id','dsc','area','solidity']],on='image_id',suffixes=('_p','_b'),validate='one_to_one')
    if not np.allclose(d.area_p,d.area_b) or not np.allclose(d.solidity_p,d.solidity_b): raise ValueError('Ground truths differ')
    groups={'small':d.area_p<10,'medium':d.area_p.between(10,30),'large':d.area_p>30,'irregular':d.solidity_p<.9,'regular':d.solidity_p>=.9}
    return pd.DataFrame([dict(group=k,n=int(m.sum()),proposed_dsc=d.loc[m,'dsc_p'].mean(),proposed_sd=d.loc[m,'dsc_p'].std(),baseline_dsc=d.loc[m,'dsc_b'].mean(),baseline_sd=d.loc[m,'dsc_b'].std(),hd95=d.loc[m,'hd95'].mean()) for k,m in groups.items()])

def curves(directory,out):
    # Exact pooled pixel curves; substantial RAM may be required for native-resolution datasets.
    files=sorted(Path(directory).glob('*.npz'))
    if not files: raise ValueError('No saved probability files')
    ys=[]; ps=[]
    for f in files:
        with np.load(f) as z: ys.append(z['gt'].ravel()); ps.append(z['prob'].ravel())
    y=np.concatenate(ys); p=np.concatenate(ps); fpr,tpr,_=roc_curve(y,p); pr,re,_=precision_recall_curve(y,p); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    for name,x,v in [('ROC',fpr,tpr),('PR',re,pr)]:
        area=auc(x,v); fig,ax=plt.subplots(); ax.plot(x,v,label=f'AUC={area:.4f}'); ax.legend(); ax.set(xlabel='False positive rate' if name=='ROC' else 'Recall',ylabel='True positive rate' if name=='ROC' else 'Precision',xlim=(0,1),ylim=(0,1)); fig.savefig(out/f'{name}.png',dpi=300); plt.close(fig)
        pd.DataFrame({'x':x,'y':v}).to_csv(out/f'{name}.csv',index=False)
    return dict(roc_auc=auc(fpr,tpr),pr_auc=auc(re,pr))

def ring(values,metric,out):
    from matplotlib.patches import Wedge
    colors=['#0072bd','#d95319','#edb120','#7e2f8e','#77ac30','#929b35']; names=['Proposed','FAT-Net','TMU-Net','Swin-Unet','HiFormer-B','AD-LA Former']; lo,hi=(0,12) if metric=='hd95' else (70,100)
    fig,ax=plt.subplots(figsize=(8,8)); ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.35,1.35); ax.set_ylim(-1.22,1.48)
    for i,(name,c) in enumerate(zip(names,colors)):
        r=1-i*.155; v=values[name]; angle=270*(v-lo)/(hi-lo)
        if not 0<=angle<=270: raise ValueError('Metric outside displayed chart scale')
        ax.add_patch(Wedge((0,0),r,90,360,width=.13,color='#e6e6e6')); ax.add_patch(Wedge((0,0),r,90,90+angle,width=.13,color=c)); ax.text(.02,r-.065,f'{v:.2f}'+('' if metric=='hd95' else '%'),va='center',fontsize=14,fontfamily='serif',fontweight='bold'); ax.plot([],[],color=c,lw=5,label=name)
    for x,y,v in [(0,1.18,lo),(-1.18,0,lo+(hi-lo)/3),(0,-1.12,lo+2*(hi-lo)/3),(1.18,0,hi)]: ax.text(x,y,f'{v:g}',ha='center',va='center',fontsize=16,fontfamily='serif',fontweight='bold')
    ax.text(0,1.39,{'hd95':'HD95','dsc':'DSC','iou':'IoU'}[metric],ha='center',fontsize=25,fontfamily='serif',fontweight='bold'); ax.legend(loc='upper right',bbox_to_anchor=(1,.79),prop={'family':'serif','size':12,'weight':'bold'}); fig.savefig(out,dpi=300,bbox_inches='tight',transparent=True); plt.close(fig)
