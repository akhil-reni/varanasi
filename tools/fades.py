# lamp-state fades: 606-630 left of the tower A->B, right of it B throughout; 698-712 B->C over the whole picture
from PIL import Image
import numpy as np,os
R=lambda p:np.asarray(Image.open(p).convert('RGB'),float); F='cache3/final_png/%04d.png'; X=np.arange(1920)[None,:,None]/1920.; ss=lambda x:x*x*(3-2*x)
m=1-ss(np.clip((X-.43)/.08,0,1))
for f in range(606,631):
    w=ss((f-605)/26); a,b=R('cache3/finA_png/%04d.png'%f),R('cache3/fin_png/%04d.png'%f); k=m*(1-w); Image.fromarray(np.uint8(np.clip(a*k+b*(1-k)+.5,0,255))).save(F%f)
if all(os.path.exists('cache3/finB_png/%04d.png'%f) for f in range(698,713)):
    for f in range(698,713): w=ss((f-697)/16); a,b=R('cache3/finB_png/%04d.png'%f),R('cache3/fin_png/%04d.png'%f); Image.fromarray(np.uint8(np.clip(a*(1-w)+b*w+.5,0,255))).save(F%f)
    print('second fade done')
def lf(f): return np.asarray(Image.open(F%f).convert('RGB').resize((96,54),Image.BOX),float).mean(2)
for a in (605,630,673,697,712):
    d=[lf(g+1)-lf(g) for g in (a-1,a,a+1)]; j=np.abs(d[1]-(d[0]+d[2])/2); print(a,a+1,'mean change',[round(float(np.abs(x).mean()),2) for x in d],'extra at the join, left/right half',round(float(j[:,:42].mean()),2),round(float(j[:,50:].mean()),2))
