import argparse,json
from pathlib import Path
import yaml,torch,pandas as pd
from mednextformer.data import manifest,partition,audit
from mednextformer.train import train
from mednextformer.evaluate import evaluate
from mednextformer.analysis import read_scores,paired,holm,subgroups,curves,ring
from mednextformer.benchmark import benchmark

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    for name in ['train','evaluate']:
        q=sub.add_parser(name); q.add_argument('--manifest',required=True); q.add_argument('--dataset',required=True,choices=['ISIC-2017','ISIC-2018']); q.add_argument('--out',required=True); q.add_argument('--device',default='cuda'); q.add_argument('--fold',type=int); q.add_argument('--allow-custom-split',action='store_true')
        if name=='train':
            q.add_argument('--config',default='configs/paper.yaml'); q.add_argument('--seed',type=int); q.add_argument('--set',action='append',default=[],metavar='KEY=YAML_VALUE')
        else: q.add_argument('--checkpoint',required=True); q.add_argument('--split',choices=['val','test'],default='test'); q.add_argument('--save-prob',action='store_true')
    q=sub.add_parser('audit'); q.add_argument('--manifest',required=True)
    q=sub.add_parser('benchmark'); q.add_argument('--checkpoint',required=True); q.add_argument('--device',default='cuda'); q.add_argument('--out',required=True)
    q=sub.add_parser('subgroups'); q.add_argument('--proposed',nargs='+',required=True); q.add_argument('--baseline',nargs='+',required=True); q.add_argument('--out',required=True)
    q=sub.add_parser('paired'); q.add_argument('--proposed',nargs='+',required=True); q.add_argument('--baseline',action='append',nargs='+',required=True,help='NAME CSV [CSV ...], repeat for each baseline'); q.add_argument('--out',required=True)
    q=sub.add_parser('aggregate'); q.add_argument('--scores',nargs='+',required=True); q.add_argument('--out',required=True)
    q=sub.add_parser('curves'); q.add_argument('--probabilities',required=True); q.add_argument('--out',required=True)
    q=sub.add_parser('ring'); q.add_argument('--csv',required=True); q.add_argument('--metric',choices=['dsc','iou','hd95'],required=True); q.add_argument('--out',required=True)
    a=p.parse_args(); cmd=a.cmd
    if cmd in ['train','evaluate']:
        rows=manifest(a.manifest,a.dataset,not a.allow_custom_split); tr,va,te=partition(rows,a.fold); device=torch.device(a.device)
        if cmd=='train':
            cfg=yaml.safe_load(Path(a.config).read_text()); cfg.update({k:yaml.safe_load(v) for k,v in (s.split('=',1) for s in a.set)}); cfg['seed']=a.seed if a.seed is not None else cfg['seed']; cfg.update(dataset=a.dataset,fold=a.fold)
            print(train(cfg,tr,va,a.out,device))
        else:
            cfg=torch.load(a.checkpoint,map_location='cpu',weights_only=True)['cfg']
            if cfg.get('dataset')!=a.dataset or cfg.get('fold')!=a.fold: raise ValueError('Checkpoint dataset/fold mismatch')
            split=va if a.split=='val' else te
            if not split: raise ValueError('No evaluation images; fold runs use --split val')
            print(evaluate(a.checkpoint,split,a.out,device,a.save_prob))
    elif cmd=='audit': print(json.dumps(audit(a.manifest),indent=2))
    elif cmd=='benchmark': Path(a.out).write_text(json.dumps(benchmark(a.checkpoint,torch.device(a.device)),indent=2))
    elif cmd=='subgroups': subgroups(read_scores(a.proposed),read_scores(a.baseline)).to_csv(a.out,index=False)
    elif cmd=='paired':
        x=read_scores(a.proposed); df=pd.DataFrame([dict(model=b[0],**paired(x,read_scores(b[1:]))) for b in a.baseline]); df['p_t_holm']=holm(df.p_t); df['p_w_holm']=holm(df.p_w); df.to_csv(a.out,index=False)
    elif cmd=='aggregate':
        # Each file represents one independent run or fold.
        df=pd.DataFrame([pd.read_csv(f)[['dsc','iou','hd95','bf1']].mean() for f in a.scores]); df.agg(['mean','std']).to_csv(a.out)
    elif cmd=='curves': print(curves(a.probabilities,a.out))
    elif cmd=='ring': ring(pd.read_csv(a.csv).set_index('model')[a.metric].to_dict(),a.metric,a.out)
if __name__=='__main__': main()
