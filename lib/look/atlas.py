"""sim projections -> looping 8x8 atlases lib/look/fire{A,B,C}.exr : R heat, G smoke density, B smoke relief"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import numpy as np,subprocess,sys; from scipy.ndimage import zoom,gaussian_filter as GF
S=(LANKA+'/cache/look/'); T=(LANKA+'/lib/look/'); CW,CH=384,192; NL,XF=64,12; prev=[]
for k in sys.argv[1:]:
    z=np.load(S+f'f{k}.npz'); F=z['F'].astype(np.float32); D=z['D'].astype(np.float32); n=len(F); assert n>=NL+XF,n
    def loop(a): a=a[-(NL+XF):]; w=(np.arange(XF)+.5)/XF; o=a[:NL].copy(); o[:XF]=a[:XF]*w[:,None,None]+a[NL:NL+XF]*(1-w)[:,None,None]; return o
    h=loop(F[...,0]); d=loop(D[...,0]); H,W=h.shape[1:]
    h=np.stack([np.clip(zoom(x,(CH/H,CW/W),order=3),0,None) for x in h]); d=np.stack([np.clip(zoom(x,(CH/H,CW/W),order=3),0,None) for x in d])
    xs=np.linspace(0,1,CW); ys=np.linspace(0,1,CH); win=np.clip(xs/.10,0,1)*np.clip((1-xs)/.10,0,1); win=win*win*(3-2*win); top=np.clip((1-ys)/.30,0,1); top=top*top*(3-2*top)
    # ragged feet: the bed fades in over an uneven depth instead of one straight line
    rs=np.random.RandomState(ord(k)); nz=GF(rs.normal(0,1,(CH,CW)),(5,9),mode='wrap'); nz/=nz.std(); foot=np.clip((ys[:,None]-.030-.030*nz)/.055,0,1); foot=foot*foot*(3-2*foot)
    h=h/np.percentile(h[h>.05*h.max()],88); h=np.stack([np.clip(x+1.6*(x-GF(x,2.2))+.8*(x-GF(x,7)),0,None) for x in h])**1.3; h=h*win[None,None]*foot[None]; d=d/np.percentile(d[d>.05*d.max()],90)*win[None,None]*top[None,:,None]
    d=np.stack([GF(x,(3.5,6)) for x in d]); rel=np.stack([np.clip((x-np.roll(GF(x,6),9,0))*.8+.5,0,1) for x in d]); A=np.zeros((8*CH,8*CW,3),np.float32)
    for i in range(NL): r,c=divmod(i,8); A[(7-r)*CH:(8-r)*CH,c*CW:(c+1)*CW]=np.stack([h[i],d[i],rel[i]],-1)[::-1]     # row 0 of the atlas at the bottom
    np.save(S+'at.npy',A); subprocess.run(['/Applications/Blender.app/Contents/Resources/5.2/python/bin/python3.13',T+'exr.py',S+'at.npy',T+f'fire{k}.exr']); prev.append(np.concatenate([h[i][::-1] for i in(5,20,40,58)]))
from PIL import Image
def ramp(x):
    p=[0,.12,.35,.7,1.2,2.]; c=np.array([[0,0,0],[.10,.010,.0],[.85,.16,.006],[1.5,.55,.04],[2.,1.15,.22],[2.4,1.9,.8]]); return np.stack([np.interp(x,p,c[:,j]) for j in range(3)],-1)
Image.fromarray((np.clip(ramp(np.concatenate(prev,1)),0,1)**(1/2.2)*255).astype(np.uint8)).save(S+'atlas.png')
