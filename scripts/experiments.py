"""Run proposed model, ablations and folds in separate processes. Baseline factories optional."""
import argparse,subprocess,sys,json
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--dataset',required=True,choices=['ISIC-2017','ISIC-2018']); p.add_argument('--suite',required=True,choices=['main','cv','attention','architecture','baselines']); p.add_argument('--root',default='runs'); p.add_argument('--device',default='cuda'); p.add_argument('--config',default='configs/paper.yaml'); p.add_argument('--baseline-config'); a=p.parse_args()
seeds=[42,123,2024]; jobs=[]
if a.suite=='main': jobs=[('proposed',s,None,[]) for s in seeds]
if a.suite=='cv': jobs=[('proposed',42,f,[]) for f in range(1,6)]
if a.suite=='attention': jobs=[(k,s,None,['attention='+k]) for k in ['taa','se','spatial','cbam','self','topk','uniform','matched'] for s in seeds]
if a.suite=='architecture':
 variants={'conv_only':['swin=false','mfsa=false','attention=none','ssl=false'],'conv_swin':['mfsa=false','attention=none','ssl=false'],'without_mfsa':['mfsa=false'],'conv_swin_mfsa':['attention=none','ssl=false'],'without_taa':['attention=none'],'se':['attention=se'],'cbam':['attention=cbam'],'without_ssl':['ssl=false'],'without_mgl':['mgl=false'],'proposed':[]}
 jobs=[(k,s,None,v) for k,v in variants.items() for s in seeds]
if a.suite=='baselines':
 if not a.baseline_config: p.error('--baseline-config is required; use actual baseline adapters')
 registry=json.loads(Path(a.baseline_config).read_text()); jobs=[(k,s,None,['baseline_factory='+v,'ssl=false']) for k,v in registry.items() for s in seeds]
for name,seed,fold,opts in jobs:
 out=Path(a.root)/a.dataset/a.suite/name/('fold'+str(fold) if fold else 'seed'+str(seed)); common=['--manifest',a.manifest,'--dataset',a.dataset,'--device',a.device]+(['--fold',str(fold)] if fold else [])
 subprocess.run([sys.executable,'run.py','train',*common,'--config',a.config,'--seed',str(seed),'--out',str(out),*[v for opt in opts for v in ['--set',opt]]],check=True)
 for split in (['val'] if fold or a.suite=='attention' else ['val','test']):
  subprocess.run([sys.executable,'run.py','evaluate',*common,'--checkpoint',str(out/'best.pt'),'--split',split,'--out',str(out/split)],check=True)
