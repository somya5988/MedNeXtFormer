"""Audit arithmetic constraints on published summaries, not experimental verification."""
from pathlib import Path
import csv
for t in (7,8,9,10):
 for r in csv.DictReader(open(f'reference/table_{t:02d}_reported.csv',encoding='utf-8')):
  d=float(r['DSC (%)']); j=float(r['IoU (%)']); bound=100*d/(200-d)
  if j+0.015<bound or j>d+0.01: print(f'Table {t} {r["Model"]}: IoU {j:.2f}, permissible macro range approximately {bound:.2f}–{d:.2f}')
print('These checks are necessary, not sufficient; use independently measured per-image scores.')
