import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from PIL import Image
from .model import build_model
from .data import input_tensor
from .metrics import score,overlay

def load_checkpoint(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=True); model=build_model(ck['cfg']); model.load_state_dict(ck['model']); return model.to(device).eval(),ck['cfg']

def evaluate(checkpoint,rows,out,device,save_prob=False):
    model,cfg=load_checkpoint(checkpoint,device); out=Path(out); out.mkdir(parents=True,exist_ok=True); records=[]
    for sub in ('masks','overlays','probabilities'):
        if sub!='probabilities' or save_prob: (out/sub).mkdir(exist_ok=True)
    with torch.inference_mode():
        for r in rows:
            im=Image.open(r['image']).convert('RGB'); g=np.asarray(Image.open(r['mask']).convert('L'))>=128
            if im.size != (g.shape[1],g.shape[0]): raise ValueError('Native image/mask mismatch')
            x=input_tensor(im,cfg)[None].to(device)
            with torch.autocast(device.type,dtype=torch.float16,enabled=cfg['amp'] and device.type=='cuda'): z=model(x)
            prob=F.interpolate(z.float().sigmoid(),size=g.shape,mode='bilinear',align_corners=False)[0,0].cpu().numpy(); p=prob>=cfg['threshold']; ident=r['image_id']
            rec=score(g,p,cfg['boundary_tolerance']); records.append(dict(dataset=r['dataset'],image_id=ident,split='val' if cfg.get('fold') else r['split'],seed=cfg['seed'],fold=cfg.get('fold'),model=cfg.get('baseline_factory','MedNeXtFormer'),**rec))
            Image.fromarray(p.astype('uint8')*255).save(out/'masks'/f'{ident}.png'); Image.fromarray(overlay(g,p)).save(out/'overlays'/f'{ident}.png')
            if save_prob: np.savez_compressed(out/'probabilities'/f'{ident}.npz',prob=prob,gt=g)
    df=pd.DataFrame(records); df.to_csv(out/'per_image.csv',index=False); summary=df[['dsc','iou','hd95','bf1']].agg(['mean','std']).to_dict(); (out/'summary.json').write_text(json.dumps(summary,indent=2)); return summary
