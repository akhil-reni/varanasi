"""find burning pixels in the clip, cast them onto the terrain -> evidence map lib/look/firemap.npz (x -260..260, y -470..260, 2 m cells)"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import sys; sys.path[:0]=[(LANKA+'/v2')]
from cam2 import *; from PIL import Image; from scipy.ndimage import gaussian_filter as GF, map_coordinates as MC
sys.path.insert(0,(LANKA+'/v3'))
try: import env as W; W.height(np.zeros(2),np.zeros(2)); print('env terrain')
except Exception as e: print('v2 terrain',e); import world2 as W
X0,Y0,C=-300,-470,2.; NX,NY=300,400; gx=X0+C*np.arange(NX); gy=Y0+C*np.arange(NY); HZ=W.height(*np.meshgrid(gx,gy)); hz=lambda x,y:MC(HZ,[(y-Y0)/C,(x-X0)/C],order=1,mode='nearest')
def cast(o,d,tmax=700):
    t=np.full(len(d),4.); hit=np.zeros(len(d),bool); prev=t.copy()
    while (t<tmax).any() and not hit.all():
        p=o+d*t[:,None]; b=p[:,2]<hz(p[:,0],p[:,1]); hit|=b; go=~hit; prev=np.where(go,t,prev); t=np.where(go,t*1.012+.25,t)
        if t[go].min(initial=1e9)>tmax: break
    return o+d*t[:,None],hit,t
E_=np.zeros((NY,NX)); V=np.zeros((NY,NX)); dbg={}
for f in list(range(84,136,4))+list(range(395,676,5)):
    I=np.asarray(Image.open((LANKA+'/ref/frames/%04d.png')%f).convert('RGB').resize((640,360),Image.BOX),float)/255; l=I.max(-1); loc=np.stack([GF(I[...,c],14) for c in range(3)],-1)
    m=(I[...,0]>.72)&(I[...,1]>.33)&(I[...,1]-loc[...,1]>.13)&(I[...,0]-loc[...,0]>.12); o,r,fw,u=axes((f-1)/24); m[:200 if f>300 else 180]=0
    if f<100: m[320:,240:400]=0
    if 340<f: m[:225]=0
    yy,xx=np.mgrid[0:360:4,0:640:4].reshape(2,-1); 
    for mask,A in((m,E_),(None,V)):
        y,x=(np.nonzero(mask) if mask is not None else (yy,xx)); 
        if not len(x): continue
        d=nrm(fw*747+r*(x[:,None]*1.5-480)+u*(270-y[:,None]*1.5)); p,h,t=cast(o,d); h&=t<420; i=((p[h,1]-Y0)/C).astype(int); j=((p[h,0]-X0)/C).astype(int); ok=(i>=0)&(j>=0)&(i<NY)&(j<NX); w=(t[h][ok]/100)**2*(16 if mask is None else 1); np.add.at(A,(i[ok],j[ok]),w)
    dbg[f]=m.sum()
R=GF(E_,1.2)/(GF(V,3)+.6); np.savez((LANKA+'/lib/look/firemap.npz'),R=R.astype(np.float32),X0=X0,Y0=Y0,C=C)
Image.fromarray((np.clip(np.concatenate([R[::-1]/np.percentile(R,99.5),np.clip(V[::-1]/np.percentile(V,95),0,1)],1),0,1)*255).astype(np.uint8)).save((LANKA+'/cache/look/fmap.png')); 
L=np.clip(R/.12,0,1); fl=.65*GF(L,3.5)+.35*GF(L,9); fl=fl/np.percentile(fl[L>.5],60); np.save((LANKA+'/cache/look/fl.npy'),np.clip(fl,0,1.6)[::-1].copy())
import subprocess; T_=(LANKA+'/lib/look/'); subprocess.run(['/Applications/Blender.app/Contents/Resources/5.2/python/bin/python3.13',T_+'exr.py',(LANKA+'/cache/look/fl.npy'),T_+'firelight.exr'])
print((R>.08).sum()*C*C,'m2',np.percentile(R[R>0],[50,90,99]))
