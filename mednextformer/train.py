import json, time, random, os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .data import Lesions, input_tensor
from PIL import Image
from .model import build_model

def seed_all(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8'); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.backends.cudnn.benchmark=False; torch.use_deterministic_algorithms(True,warn_only=True)

def loss_fn(logits,y):
    p=logits.float().sigmoid(); d=(2*(p*y).sum((1,2,3))+1e-6)/(p.sum((1,2,3))+y.sum((1,2,3))+1e-6)
    return .5*F.binary_cross_entropy_with_logits(logits.float(),y)+.5*(1-d.mean())

def mask_patches(x,patch,ratio):
    b,c,h,w=x.shape; n=(h//patch)*(w//patch); k=round(n*ratio)
    idx=torch.rand(b,n,device=x.device).argsort(1)[:,:k]; m=torch.zeros(b,n,device=x.device).scatter_(1,idx,1).reshape(b,1,h//patch,w//patch).repeat_interleave(patch,2).repeat_interleave(patch,3)
    return x*(1-m),m

def loader(rows,cfg,train=False,ssl=False):
    return DataLoader(Lesions(rows,cfg,train,ssl),batch_size=cfg['ssl_batch_size'] if ssl else cfg['batch_size'],shuffle=train,num_workers=cfg['workers'],pin_memory=torch.cuda.is_available(),generator=torch.Generator().manual_seed(cfg['seed']))

def train(cfg,tr,va,out,device):
    seed_all(cfg['seed']); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if (out/'best.pt').exists(): raise FileExistsError('Choose a fresh run directory')
    model=build_model(cfg).to(device); amp=cfg['amp'] and device.type=='cuda'; scaler=torch.amp.GradScaler('cuda',enabled=amp)
    (out/'config.json').write_text(json.dumps(cfg,indent=2)); (out/'split_ids.json').write_text(json.dumps({'train':[r['image_id'] for r in tr],'val':[r['image_id'] for r in va]},indent=2))
    history=[]
    if cfg['ssl']:
        if cfg.get('baseline_factory'): raise ValueError('Baseline SSL requires verified reconstruction implementation; set ssl false or adapt the adapter.')
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']); dl=loader(tr,cfg,True,True)
        for epoch in range(cfg['ssl_epochs']):
            model.train(); losses=[]
            for x in dl:
                x=x.to(device); masked,m=mask_patches(x,cfg['mask_patch'],cfg['mask_ratio']); opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type,dtype=torch.float16,enabled=amp): pred=model(masked,reconstruct=True); loss=((pred.float()-x).square()*m).sum()/(m.sum()*x.shape[1])
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); losses.append(float(loss.detach()))
            history.append(dict(phase='ssl',epoch=epoch+1,loss=float(np.mean(losses))))
        torch.save(model.state_dict(),out/'ssl.pt')
    if hasattr(model,'recon'):
        model.recon.requires_grad_(False)
    if device.type=='cuda':
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(device)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=cfg['lr'],weight_decay=cfg['weight_decay']); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['epochs'],eta_min=cfg['min_lr']); dl=loader(tr,cfg,True); best=-1; stale=0
    for epoch in range(cfg['epochs']):
        model.train(); start=time.perf_counter(); losses=[]
        for x,y in dl:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,dtype=torch.float16,enabled=amp): loss=loss_fn(model(x),y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); losses.append(float(loss.detach()))
        if device.type=='cuda': torch.cuda.synchronize()
        duration=time.perf_counter()-start; peak=torch.cuda.max_memory_allocated(device)/1e9 if device.type=='cuda' else None; model.eval(); vals=[]
        with torch.inference_mode():
            for row in va:
                im=Image.open(row['image']).convert('RGB'); y=np.asarray(Image.open(row['mask']).convert('L'))>=128
                x=input_tensor(im,cfg)[None].to(device); g=torch.from_numpy(y).to(device)
                with torch.autocast(device.type,dtype=torch.float16,enabled=amp): z=model(x)
                p=F.interpolate(z.float().sigmoid(),size=y.shape,mode='bilinear',align_corners=False)[0,0]>=cfg['threshold']; den=int(p.sum()+g.sum()); vals.append(200*int((p&g).sum())/den if den else 100.)
        val=float(np.mean(vals)); history.append(dict(phase='supervised',epoch=epoch+1,loss=float(np.mean(losses)),val_dsc_native=val,seconds=duration,peak_training_memory_GB=peak,lr=opt.param_groups[0]['lr']))
        sched.step()
        if val>best: best=val; stale=0; torch.save({'model':model.state_dict(),'cfg':cfg,'epoch':epoch+1},out/'best.pt')
        else: stale+=1
        torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),'cfg':cfg,'epoch':epoch+1},out/'last.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2)); print(history[-1],flush=True)
        if stale>=cfg['patience']: break
    return out/'best.pt'
