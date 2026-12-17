"""Synthetic integration check only; never a scientific experiment."""
import tempfile,sys,subprocess,csv,os
from pathlib import Path
import numpy as np
from PIL import Image
with tempfile.TemporaryDirectory() as td:
 root=Path(td); rows=[]
 for split,n in [('train',4),('val',2),('test',2)]:
  for i in range(n):
   ident=f'{split}_{i}'; yy,xx=np.ogrid[:40,:40]; g=(xx-20)**2+(yy-20)**2<(7+i)**2; x=np.full((40,40,3),180,np.uint8); x[g]=[80,50,40]; im=root/f'{ident}.jpg'; mask=root/f'{ident}.png'; Image.fromarray(x).save(im); Image.fromarray(g.astype('uint8')*255).save(mask); rows.append(['ISIC-2017',split,ident,im,mask])
 manifest=root/'manifest.csv'
 with manifest.open('w',newline='') as f:
  w=csv.writer(f); w.writerow(['dataset','split','image_id','image','mask']); w.writerows(rows)
 env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'); common=['--manifest',str(manifest),'--dataset','ISIC-2017','--device','cpu','--allow-custom-split']
 subprocess.run([sys.executable,'run.py','train',*common,'--config','configs/smoke.yaml','--out',str(root/'run')],check=True,env=env)
 subprocess.run([sys.executable,'run.py','evaluate',*common,'--checkpoint',str(root/'run/best.pt'),'--out',str(root/'eval'),'--save-prob'],check=True,env=env)
 assert (root/'eval/per_image.csv').exists(); assert len(list((root/'eval/overlays').glob('*.png')))==2
 print('Synthetic SSL → supervised train → native-resolution evaluation passed.')
