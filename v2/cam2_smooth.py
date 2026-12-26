"""Solved camera, sampled per frame, plus projection helpers in 960x540 reference pixels."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import numpy as np, os, sys
sys.path.insert(0,(LANKA+'/src'))
from core import *
D=np.load(os.path.dirname(os.path.abspath(__file__))+'/cam.npz'); CK=D['C']; LM={k[2:]:D[k] for k in D.files if k[:2]=='L_'}; FPX=747.
def spline(y,x):
    n=len(y); A=np.zeros((n,n)); b=np.zeros((n,y.shape[1])); A[0,0]=A[-1,-1]=1
    for i in range(1,n-1): A[i,i-1:i+2]=1,4,1; b[i]=6*(y[i+1]-2*y[i]+y[i-1])
    m=np.linalg.solve(A,b); i=np.clip(x.astype(int),0,n-2); s=(x-i)[:,None]; return y[i]*(1-s)+y[i+1]*s+((1-s)**3-(1-s))*m[i]/6+(s**3-s)*m[i+1]/6
end=CK[-1]+(CK[-1]-CK[-2])*[.55,.55,.55,.8,.8]; CAM=spline(np.concatenate([CK,end[None]]),T); CAM=gsmooth(CAM,.10)
# shared position correction near Ram (frames ~540-720). Installed centrally as lib/camfix.npy; nobody else adds it again.
_cf=(LANKA+'/lib/camfix.npy'); CAMFIX=os.path.exists(_cf)
if CAMFIX: CAM=CAM.copy(); CAM[:,:3]+=np.load(_cf)
# smoothed camera for the final scene: no yaw reversal at 419/438 and 612/642 (shift on screen at most 1.6 px). START=True (set) also removes the bump at frames 1-9 (up to 4 px at the horizon, 8 px near Hanuman, at frame 1)
START=True; _s=np.load((LANKA+'/lib/cam_smooth.npy')); CAM=CAM.copy(); CAM[(0 if START else 20):]=_s[(0 if START else 20):]
def fr(t): return int(np.clip(round(t*24),0,NF-1))
def axes(t):
    x,y,z,yw,pt=CAM[fr(t)]; r=v(np.cos(yw),-np.sin(yw),0); f=v(np.sin(yw)*np.cos(pt),np.cos(yw)*np.cos(pt),np.sin(pt)); return v(x,y,z),r,f,np.cross(r,f)
def U(t,px,py,d):
    """world point seen at pixel (px,py) at distance d"""
    o,r,f,u=axes(t); return o+nrm(f*FPX+r*(px-480)+u*(270-py))*d
def P(t,p): o,r,f,u=axes(t); q=np.asarray(p,float)-o; z=q@f; return np.stack([480+FPX*(q@r)/z,270-FPX*(q@u)/z,z],-1)
