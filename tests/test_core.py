import numpy as np
import torch,yaml
from mednextformer.metrics import score,overlay
from mednextformer.model import MedNeXtFormer,Attention
from mednextformer.train import mask_patches,loss_fn
from mednextformer.analysis import holm

def test_metrics():
    g=np.zeros((10,10),bool); g[2:6,2:6]=True; p=g.copy(); p[2,2]=False; p[8,8]=True
    s=score(g,p); assert s['dsc']==93.75; assert np.isclose(s['iou'],1500/17); assert tuple(overlay(g,p)[2,2])==(0,0,255); assert tuple(overlay(g,p)[8,8])==(255,0,0)
    assert score(g,g)['hd95']==0

def test_mask():
    x=torch.ones(2,3,224,224); _,m=mask_patches(x,16,.75); assert torch.all(m.sum((1,2,3))==147*256)

def test_attention():
    x=torch.randn(1,32,7,7)
    for k in ('taa','se','cbam','spatial','topk','uniform','matched','self','none'):
        a=Attention(32,8,k,.75); assert a(x).shape==x.shape

def test_model():
    torch.set_num_threads(2); cfg=yaml.safe_load(open('configs/paper.yaml')); cfg.update(conv_dims=[16,32,64,128],fusion_dims=[16,32,64,128],conv_depths=[1]*4,swin_depths=[1]*4,swin_heads=[1,2,4,8],window=2,taa_hidden=8)
    m=MedNeXtFormer(cfg); x=torch.randn(1,3,32,32); y=m(x); assert y.shape==(1,1,32,32); loss_fn(y,torch.zeros_like(y)).backward(); assert m(x,reconstruct=True).shape==x.shape

def test_holm(): assert np.allclose(holm([.01,.04,.03]),[.03,.06,.06])
