"""Build a manifest from explicitly organized official split directories, never random test splits."""
import argparse,csv
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--out',required=True); a=p.parse_args(); rows=[]
for ds in ('ISIC-2017','ISIC-2018'):
 for split in ('train','val','test'):
  base=Path(a.root)/ds/split; ims=base/'images'; masks=base/'masks'
  if not ims.is_dir() or not masks.is_dir(): raise FileNotFoundError(base)
  for f in sorted(ims.iterdir()):
   if f.suffix.lower() not in ('.jpg','.jpeg','.png'): continue
   candidates=[masks/(f.stem+'_segmentation.png'),masks/(f.stem+'.png')]; found=[m for m in candidates if m.is_file()]
   if len(found)!=1: raise ValueError(f'{f}: expected exactly one mask, got {found}')
   rows.append([ds,split,f.stem,str(f.resolve()),str(found[0].resolve())])
with open(a.out,'w',newline='') as f:
 w=csv.writer(f); w.writerow(['dataset','split','image_id','image','mask']); w.writerows(rows)
print('Rows:',len(rows))
