import csv, hashlib, random
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF, InterpolationMode
from sklearn.model_selection import KFold

EXPECTED={'ISIC-2017':{'train':2000,'val':150,'test':600},'ISIC-2018':{'train':2594,'val':100,'test':1000}}
def manifest(path,dataset,strict=True):
    path=Path(path); rows=list(csv.DictReader(path.open(encoding='utf-8-sig')))
    rows=[r for r in rows if r['dataset']==dataset]
    if not rows: raise ValueError('No rows for '+dataset)
    ids=set()
    for r in rows:
        if r['split'] not in ('train','val','test'): raise ValueError('Invalid split')
        if r['image_id'] in ids: raise ValueError('Duplicate image ID within dataset: '+r['image_id'])
        ids.add(r['image_id'])
        for k in ('image','mask'):
            r[k]=str((path.parent/r[k]).resolve())
            if not Path(r[k]).is_file(): raise FileNotFoundError(r[k])
    if strict:
        for s,n in EXPECTED[dataset].items():
            if sum(r['split']==s for r in rows)!=n: raise ValueError(f'{dataset} {s}: expected {n} rows; verify actual official split and labels')
    return rows

def partition(rows,fold=None,seed=42):
    tr=sorted([r for r in rows if r['split']=='train'],key=lambda x:x['image_id']); va=[r for r in rows if r['split']=='val']; te=[r for r in rows if r['split']=='test']
    if fold is not None:
        if not 1<=fold<=5: raise ValueError('fold must be 1..5')
        a,b=list(KFold(5,shuffle=True,random_state=seed).split(tr))[fold-1]; return [tr[i] for i in a],[tr[i] for i in b],[]
    return tr,va,te

def mgl(im,strength):
    x=np.asarray(im,dtype=np.float32)/255.; smooth=ndi.gaussian_filter(x,(0.7,0.7,0))
    gy,gx=np.gradient(smooth,axis=(0,1)); lap=sum(ndi.convolve1d(smooth,[1,-2,1],axis=a) for a in (0,1))
    y=np.clip(x+strength*(np.hypot(gx,gy)-lap),0,1)
    return Image.fromarray(np.uint8(np.round(y*255)))

def input_tensor(im,cfg):
    im=mgl(im,cfg['mgl_strength']) if cfg['mgl'] else im
    im=TF.resize(im,[cfg['size']]*2,antialias=True)
    return TF.normalize(TF.to_tensor(im),[.485,.456,.406],[.229,.224,.225])

class Lesions(Dataset):
    def __init__(self,rows,cfg,train=False,ssl=False): self.rows=rows; self.cfg=cfg; self.train=train; self.ssl=ssl
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; im=Image.open(r['image']).convert('RGB'); mask=None if self.ssl else Image.open(r['mask']).convert('L')
        if mask is not None and mask.size!=im.size: raise ValueError('Image/mask dimensions differ: '+r['image_id'])
        if self.train:
            for flip in (TF.hflip,TF.vflip):
                if random.random()<.5: im=flip(im); mask=flip(mask) if mask is not None else None
            angle=random.uniform(-self.cfg['rotation'],self.cfg['rotation']); im=TF.rotate(im,angle,InterpolationMode.BILINEAR); mask=TF.rotate(mask,angle,InterpolationMode.NEAREST) if mask is not None else None
            for key,fn in [('brightness',TF.adjust_brightness),('contrast',TF.adjust_contrast)]: im=fn(im,random.uniform(1-self.cfg[key],1+self.cfg[key]))
        x=input_tensor(im,self.cfg)
        if self.ssl: return x
        y=TF.to_tensor(TF.resize(mask,[self.cfg['size']]*2,interpolation=InterpolationMode.NEAREST)); return x,(y>=.5).float()

def audit(path):
    result={}
    for ds in EXPECTED:
        rows=manifest(path,ds,False); result[ds]={s:{r['image_id'] for r in rows if r['split']==s} for s in ('train','val','test')}
    a,b=result.values(); return {'shared_ids':len(set.union(*a.values()) & set.union(*b.values())),'2017_test_in_2018_train':len(a['test']&b['train']),'2018_test_in_2017_train':len(b['test']&a['train'])}
