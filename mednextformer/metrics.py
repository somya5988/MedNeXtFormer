import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import convex_hull_image

def score(gt,pred,tolerance=2):
    g=np.asarray(gt,bool); p=np.asarray(pred,bool)
    if g.shape!=p.shape: raise ValueError('Masks must be aligned')
    tp=int((g&p).sum()); fp=int((~g&p).sum()); fn=int((g&~p).sum()); union=tp+fp+fn
    dice=200*tp/(2*tp+fp+fn) if union else 100.; iou=100*tp/union if union else 100.
    if g.any() and p.any():
        gb=g & ~ndi.binary_erosion(g); pb=p & ~ndi.binary_erosion(p)
        dg=ndi.distance_transform_edt(~gb)[pb]; dp=ndi.distance_transform_edt(~pb)[gb]
        hd=max(np.percentile(dg,95),np.percentile(dp,95)); pr=(dg<=tolerance).mean(); re=(dp<=tolerance).mean(); bf=200*pr*re/(pr+re) if pr+re else 0.
    elif union: hd=np.hypot(*g.shape); bf=0. # explicit finite empty-mask penalty
    else: hd=0.; bf=100.
    area=100*g.mean(); solidity=g.sum()/convex_hull_image(g).sum() if g.any() else 1.
    return dict(dsc=dice,iou=iou,hd95=float(hd),bf1=bf,area=area,solidity=solidity,tp=tp,fp=fp,fn=fn)

def overlay(g,p):
    g=np.asarray(g,bool); p=np.asarray(p,bool); out=np.zeros((*g.shape,3),np.uint8); out[g&p]=255; out[p&~g]=(255,0,0); out[g&~p]=(0,0,255); return out
