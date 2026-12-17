"""Manuscript-derived implementation; architecture choices documented in docs."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.swin_transformer import SwinTransformerBlockV2, PatchMergingV2
import importlib

class GRN(nn.Module):
    def __init__(self,c):
        super().__init__(); self.gamma=nn.Parameter(torch.zeros(c)); self.beta=nn.Parameter(torch.zeros(c))
    def forward(self,x):
        g=torch.linalg.vector_norm(x,dim=(1,2),keepdim=True)
        return x+self.gamma*(x*g/(g.mean(-1,keepdim=True)+1e-6))+self.beta

class ConvBlock(nn.Module):
    def __init__(self,c):
        super().__init__(); self.dw=nn.Conv2d(c,c,7,padding=3,groups=c); self.mlp=nn.Sequential(nn.LayerNorm(c),nn.Linear(c,4*c),nn.GELU(),GRN(4*c),nn.Linear(4*c,c))
    def forward(self,x): return x+self.mlp(self.dw(x).permute(0,2,3,1)).permute(0,3,1,2)

class Attention(nn.Module):
    def __init__(self,c,hidden,kind,ratio):
        super().__init__(); self.kind=kind; self.ratio=ratio
        if kind in ('taa','topk','uniform','matched'):
            self.score=nn.Sequential(nn.Linear(c,hidden),nn.GELU(),nn.Linear(hidden,1)); self.proj=nn.Linear(c,c)
        if kind in ('se','cbam'):
            self.channel=nn.Sequential(nn.Linear(c,max(c//16,1)),nn.ReLU(),nn.Linear(max(c//16,1),c))
        if kind in ('spatial','cbam'): self.spatial=nn.Conv2d(2,1,7,padding=3)
        if kind=='self': self.selfatt=nn.MultiheadAttention(c, max(1,c//32),batch_first=True)
        if kind not in ('taa','topk','uniform','matched','se','cbam','spatial','self','none'): raise ValueError(kind)
    def forward(self,x):
        b,c,h,w=x.shape; k=self.kind
        if k=='none': return x
        if k in ('se','cbam'):
            a=self.channel(x.mean((2,3)))
            if k=='cbam': a=a+self.channel(x.amax((2,3)))
            x=x*a.sigmoid()[:,:,None,None]
        if k in ('spatial','cbam'):
            return x*self.spatial(torch.cat([x.mean(1,keepdim=True),x.amax(1,keepdim=True)],1)).sigmoid()
        if k=='se': return x
        t=x.flatten(2).transpose(1,2)
        if k=='self': t=t+self.selfatt(t,t,t,need_weights=False)[0]
        else:
            scores=self.score(t); a=scores.softmax(1)
            if k=='uniform': a=torch.ones_like(a)/t.shape[1]
            if k=='topk':
                ids=scores.topk(max(1,int(t.shape[1]*self.ratio)),dim=1).indices
                keep=torch.zeros_like(a).scatter_(1,ids,1); t=t*keep
            elif k=='matched': a=scores.sigmoid()/t.shape[1] # same trainable parameter count, independent gates
            t=t+self.proj(t)*a
        return t.transpose(1,2).reshape(b,c,h,w)

class DecodeBlock(nn.Module):
    def __init__(self,cin,cout):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.GroupNorm(1,cout),nn.GELU(),nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.GroupNorm(1,cout),nn.GELU())
    def forward(self,x): return self.net(x)

class MedNeXtFormer(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.cfg=cfg; d=cfg['conv_dims']; f=cfg['fusion_dims']; self.use_swin=cfg['swin']; self.mfsa=cfg['mfsa']
        self.down=nn.ModuleList([nn.Conv2d(3,d[0],4,stride=4)]+[nn.Sequential(nn.GroupNorm(1,d[i-1]),nn.Conv2d(d[i-1],d[i],2,stride=2)) for i in range(1,4)])
        self.conv=nn.ModuleList([nn.Sequential(*[ConvBlock(c) for _ in range(n)]) for c,n in zip(d,cfg['conv_depths'])])
        if self.use_swin:
            self.swin_input=nn.Conv2d(d[0],f[0],1)
            self.merge=nn.ModuleList([PatchMergingV2(f[i]) for i in range(3)])
            self.swin=nn.ModuleList([nn.Sequential(*[SwinTransformerBlockV2(dim=f[i],num_heads=cfg['swin_heads'][i],window_size=[cfg['window']]*2,shift_size=[0 if j%2==0 else cfg['window']//2]*2) for j in range(cfg['swin_depths'][i])]) for i in range(4)])
        self.local=nn.ModuleList([nn.Conv2d(d[i],f[i],1) for i in range(4)])
        if self.mfsa:
            self.aggregate=nn.ModuleList([nn.ModuleList([nn.Conv2d(d[j],f[i],1) for j in range(4)]) for i in range(4)])
            self.scale_weights=nn.Parameter(torch.zeros(4,4))
        self.fuse=nn.ModuleList([nn.Conv2d(f[i]*(2 if self.use_swin else 1),f[i],1) for i in range(4)])
        self.att=nn.ModuleList([Attention(c,cfg['taa_hidden'],cfg['attention'],cfg['topk_ratio']) for c in f])
        self.decode=nn.ModuleList([DecodeBlock(f[i+1]+f[i],f[i]) for i in range(3)])
        self.head=nn.Conv2d(f[0],1,1)
        self.recon=nn.Conv2d(f[0],3,1)
    def features(self,x):
        locals=[]; z=x
        for down,block in zip(self.down,self.conv): z=block(down(z)); locals.append(z)
        outs=[]
        for i,l in enumerate(locals):
            if self.mfsa:
                weights=self.scale_weights[i].softmax(0)
                local=sum(weights[j]*F.interpolate(self.aggregate[i][j](v),size=l.shape[-2:],mode='bilinear',align_corners=False) for j,v in enumerate(locals))
                # Keep a trainable direct local path as well.
                local=local+self.local[i](l)
            else: local=self.local[i](l)
            if self.use_swin:
                if i==0: s=self.swin_input(locals[0]).permute(0,2,3,1)
                else: s=self.merge[i-1](s)
                s=self.swin[i](s); local=torch.cat([local,s.permute(0,3,1,2)],1)
            outs.append(self.att[i](self.fuse[i](local)))
        z=outs[-1]
        for i in (2,1,0): z=self.decode[i](torch.cat([F.interpolate(z,size=outs[i].shape[-2:],mode='bilinear',align_corners=False),outs[i]],1))
        return z
    def forward(self,x,reconstruct=False):
        z=self.features(x); z=self.recon(z) if reconstruct else self.head(z)
        return F.interpolate(z,size=x.shape[-2:],mode='bilinear',align_corners=False)

def build_model(cfg):
    spec=cfg.get('baseline_factory')
    if spec:
        mod,fn=spec.split(':'); return getattr(importlib.import_module(mod),fn)(cfg)
    return MedNeXtFormer(cfg)
