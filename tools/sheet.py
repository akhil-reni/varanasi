import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
# sheet.py A B OUT [x0 y0 x1 y1] : consecutive final frames + numbers: largest local step (8x5 grid) against the neighbours
import sys,os,numpy as np
from PIL import Image,ImageDraw
A,B,O=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; bx=[float(x) for x in sys.argv[4:8]] or [0,0,1,1]; Y=(LANKA+'/cache3/final_png/%04d.png')
fs=[f for f in range(A,B+1) if os.path.exists(Y%f)]; im={}; g={}
for f in fs:
    a=Image.open(Y%f).convert('RGB'); assert a.size==(1920,1080); im[f]=a.crop((int(1920*bx[0]),int(1080*bx[1]),int(1920*bx[2]),int(1080*bx[3]))).resize((380,int(380*(bx[3]-bx[1])*9/((bx[2]-bx[0])*16)))); g[f]=np.asarray(a.resize((32,18),Image.BOX),float).mean(2)
C=min(6,max(1,int(len(fs)**.5)+1)); h=im[fs[0]].size[1]; S=Image.new('RGB',(C*380,-(-len(fs)//C)*h))
for i,f in enumerate(fs): ImageDraw.Draw(im[f]).text((4,4),str(f),fill='white'); S.paste(im[f],(i%C*380,i//C*h))
S.save(O); r=[(round(float(np.abs(g[f+1]-(g[f]+g[f+2])/2).max()),1),f+1) for f in fs if f+1 in g and f+2 in g]; print(len(fs),'frames; strongest single-frame outliers:',sorted(r)[::-1][:6])
