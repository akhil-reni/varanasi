"""follow the clip's sun disc -> lib/look/sun.npz: az, el (deg, glow direction for look3) and px, py (960x540), s (disc strength), r (disc radius px at 1280)"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import sys; sys.path[:0]=[(LANKA+'/v2')]
from cam2 import *; from PIL import Image; from scipy.ndimage import gaussian_filter as GF, gaussian_filter1d as G1
K=[];X=[];N=[]
for f in range(338,549):
    I=np.asarray(Image.open((LANKA+'/ref/frames/%04d.png')%f).convert('RGB').resize((960,540)),float); m=I.min(-1)>228; m[300:]=0; m[:90]=0
    if m.sum()>25: y,x=np.nonzero(m); w=I.min(-1)[m]-220; K.append(f); X.append((np.median(x),np.median(y))); N.append(m.sum())
K=np.array(K); X=np.array(X); F=np.arange(1,721); px=G1(np.interp(F,K,X[:,0]),2.5); py=G1(np.interp(F,K,X[:,1]),2.5); n=G1(np.interp(F,K,N),4.); az=np.zeros(720); el=np.zeros(720)
for f in F: d=nrm(U((f-1)/24.,px[f-1],py[f-1],1.)-CAM[f-1,:3]); az[f-1]=np.degrees(np.arctan2(d[0],d[1])); el[f-1]=np.degrees(np.arcsin(d[2]))
a0,e0=az[340-1],el[340-1]; keyf=[1,60,110,150,200,270,300,318,334]; keya=[-26,-25,-23,-20,-18,-15,-11,-3,a0]; keye=[12,12,12,12,12,9,7,5.5,e0]
e=F<340; az[e]=np.interp(F[e],keyf,keya); el[e]=np.interp(F[e],keyf,keye); l=F>545; az[l]=np.interp(F[l],[545,600,720],[az[544],0,0]); el[l]=np.interp(F[l],[545,600,720],[el[544],3.6,3.6]); az=G1(az,5.); el=G1(el,5.)
s=np.interp(F,[336,342,470,502,526,545,556],[0,1,1,.8,.5,.18,0]); np.savez((LANKA+'/lib/look/sun.npz'),az=az,el=el,px=px,py=py,s=s,r=np.sqrt(n/np.pi)*4/3); print([(int(f),round(az[f-1],1),round(el[f-1],1),round(np.sqrt(n[f-1]/np.pi)*4/3,1)) for f in (300,318,330,340,350,370,400,450,500,540,580,620)])
