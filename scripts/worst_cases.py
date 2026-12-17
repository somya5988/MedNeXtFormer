"""Rank every test image from a single actual checkpoint; never select target scores."""
import argparse
from pathlib import Path
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mednextformer.data import manifest
p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--dataset',required=True); p.add_argument('--evaluation',required=True); p.add_argument('--out',required=True); a=p.parse_args()
rows={r['image_id']:r for r in manifest(a.manifest,a.dataset) if r['split']=='test'}
e=Path(a.evaluation); d=pd.read_csv(e/'per_image.csv'); assert set(d.image_id)==set(rows) and len(d)==len(rows) and d.seed.nunique()==1 and set(d.split)=={'test'} and set(d.dataset)=={a.dataset},'Require one complete test evaluation'
w=d.sort_values(['dsc','image_id']).head(5).copy(); w['main_error']=['under-segmentation' if fn>fp else 'over-segmentation' if fp>fn else 'balanced errors' for fp,fn in zip(w.fp,w.fn)]
o=Path(a.out); o.mkdir(parents=True,exist_ok=True); w.to_csv(o/'worst5.csv',index=False)
fig,axes=plt.subplots(5,4,figsize=(12,11));
for i,r in enumerate(w.itertuples()):
 for j,(path,title) in enumerate(zip([rows[r.image_id]['image'],rows[r.image_id]['mask'],e/'masks'/f'{r.image_id}.png',e/'overlays'/f'{r.image_id}.png'],['Input','Ground truth','Prediction','Error overlay'])):
  ax=axes[i,j]; ax.imshow(Image.open(path).convert('RGB')); ax.axis('off');
  if i==0: ax.set_title(title)
  if j==0: ax.text(0,-.07,f'{r.image_id} | DSC {r.dsc:.2f}%',transform=ax.transAxes,fontsize=8)
fig.tight_layout(); fig.savefig(o/'worst5.png',dpi=300); plt.close(fig)
