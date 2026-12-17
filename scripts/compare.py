"""Compare actual score summaries to manuscript targets without changing either."""
import argparse,json,csv
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--table',type=int,choices=[7,8,9,10],required=True); p.add_argument('--model',required=True); p.add_argument('--summary',required=True); a=p.parse_args()
rows=list(csv.DictReader(open(f'reference/table_{a.table:02d}_reported.csv',encoding='utf-8'))); r=next(r for r in rows if r['Model']==a.model); s=json.loads(Path(a.summary).read_text())
for metric,col in [('dsc','DSC (%)'),('iou','IoU (%)'),('hd95','HD95'),('bf1','BF1 (%)')]:
 if col in r:
  target=float(r[col]); measured=s[metric]['mean']; print(f'{metric}: reported={target:.4f}, measured={measured:.4f}, delta={measured-target:+.4f}')
