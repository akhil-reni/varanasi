"""small z-buffer rasteriser (numba) for quick looks at the head: views(V,F,out,angles,...)"""
import numpy as np, math
from numba import njit
from PIL import Image
@njit(cache=True)
def _ras(q,z,A,T,W,H):
    Z=np.full((H,W),-1e9); B=np.zeros((H,W,A.shape[1])); I=np.full((H,W),-1)
    for t in range(len(T)):
        a,b,c=T[t]; ax,ay=q[a]; bx,by=q[b]; cx,cy=q[c]; D=(bx-ax)*(cy-ay)-(cx-ax)*(by-ay)
        if abs(D)<1e-9: continue
        x0=max(int(min(ax,bx,cx)),0); x1=min(int(max(ax,bx,cx))+1,W-1); y0=max(int(min(ay,by,cy)),0); y1=min(int(max(ay,by,cy))+1,H-1)
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                u=((x-ax)*(cy-ay)-(cx-ax)*(y-ay))/D; w=((bx-ax)*(y-ay)-(x-ax)*(by-ay))/D
                if u<0 or w<0 or u+w>1: continue
                d=z[a]*(1-u-w)+z[b]*u+z[c]*w
                if d>Z[y,x]:
                    Z[y,x]=d; I[y,x]=t
                    for k in range(A.shape[1]): B[y,x,k]=A[a,k]*(1-u-w)+A[b,k]*u+A[c,k]*w
    return Z,B,I
def tri(F): T=np.concatenate([F[:,[0,1,2]],F[:,[0,2,3]]]); return T[T[:,1]!=T[:,2]]
def view(V,N,T,az,el,c,scale,W,H,col=None):
    a,e=math.radians(az),math.radians(el); d=np.array([math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e)]); r=np.array([math.cos(a),math.sin(a),0]); u=np.cross(d,r); X=V-c; q=np.stack([W/2+scale*(X@r),H/2-scale*(X@u)],1)
    A=np.concatenate([N,np.ones((len(V),3)) if col is None else col],1); Z,B,I=_ras(q,X@d,A,T,W,H); n=B[:,:,:3]; n/=np.linalg.norm(n,axis=2,keepdims=True)+1e-9
    K=r*-.55+u*.65+d*.55; K/=np.linalg.norm(K); Q=r*.9+u*.1-d*.1; Q/=np.linalg.norm(Q); back=(n@d)<-.05
    s=np.clip(n@K,0,1)[:,:,None]*np.array([.85,.8,.74])+np.clip(n@Q,0,1)[:,:,None]*np.array([.18,.22,.3])+.10; hv=K+d; hv/=np.linalg.norm(hv); s=s*B[:,:,3:]*.85+(np.clip(n@hv,0,1)**30)[:,:,None]*.10; s[back]=[.8,.1,.6]; s=np.clip(s,0,1)**(1/2.); s[I<0]=(.42,.47,.52)
    return (s*255).astype(np.uint8),q,I
