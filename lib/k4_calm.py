"""after k4_bake: cloth points that flip between two places from frame to frame are filtered in time; all others stay as baked. python3 lib/k4_calm.py  (rewrites kumbha4_<cloth>.pc2, keeps the originals' header and counts)"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys,os,struct; sys.path[:0]=[(LANKA+'/lib'),(LANKA+'/v3')]
import numpy as np; from scipy.ndimage import median_filter as MF, gaussian_filter1d as G1; from k4_cloth import nbr
L=(LANKA+'/lib/kumbha4_'); Z=np.load(L+'cloth.npz')
from k4_body import body,NB; import skin3_v2 as sk; from scipy.spatial import cKDTree
BO=np.memmap(L+'body.pc2','<f4','r',32,(398,53514,3))[1:-1]; KT=cKDTree(sk.subdiv(1)@body().V[:NB])
for n in('pants','sash','tunic','wraps','rags'):
    p=L+n+'.pc2'; h=open(p,'rb').read(32); q=struct.unpack('<12siiffi',h); assert q[3]==324. and q[5]==398; A=np.fromfile(p,'<f4',offset=32).reshape(398,q[2],3)[1:-1].astype(float); A_=nbr(Z['f_'+n],q[2]); rv=Z['v_'+n]; i_=KT.query(rv,k=12)[1]; R=np.stack([b_[i_].mean(1) for b_ in BO]); A-=R          # everything relative to the skin underneath, so the filter cannot lag behind him
    J=lambda X:np.linalg.norm(np.diff(X,2,axis=0),axis=2); j0=J(A)
    for r in range(3):
        j=J(A).max(0); bad=np.nonzero(j>.28)[0]
        if not len(bad): break
        w=np.zeros(q[2]); w[bad]=1; w=np.clip(np.maximum(w,A_@w*1.5),0,1); k=np.nonzero(w>.02)[0]; B=A[:,k]; M=MF(B,size=(9+4*r,1,1),mode='nearest'); M=G1(M,2.2+1.2*r,axis=0,mode='nearest'); A[:,k]=B+(M-B)*w[k][None,:,None]
        X=np.array([a+(A_@a-a)*(.35*w)[:,None] for a in A]); A=X
    j1=J(A); A=A+R; print(n,'points filtered',int((j0.max(0)>.28).sum()),'of',q[2],'worst jump m/f2 %.2f -> %.2f, 99.9%% %.2f -> %.2f'%(j0.max(),j1.max(),np.percentile(j0,99.9),np.percentile(j1,99.9)))
    A=np.concatenate([2*A[:1]-A[1:2],A,2*A[-1:]-A[-2:-1]]).astype('<f4'); open(p+'.tmp','wb').write(h+A.tobytes()); os.replace(p+'.tmp',p)
