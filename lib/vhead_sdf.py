"""Target head for the vanaras as an implicit surface: smooth unions of anatomical volumes.
Design frame in millimetres: x = own left, f = forward, z = up; origin midway between the eyeball centres' height on the face plane."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import numpy as np
P0=dict(ex=31.5,ef=-5.,ez=0.,R=17.5, lid=1.2, muzF=0.,muzW=0.,muzL=0., nose=0.,brow=0.,browz=0.,cheek=0.,jaw=0.,chin=0.,fore=0.,foreH=0.,crW=0.,bag=0.,width=1.,mouthW=31.5,smile=6.,open=1.,earS=1.0)
KINDS=dict(hanuman={},
 broad=dict(muzF=-5.,muzW=6.,cheek=6.,jaw=9.,nose=4.,brow=3.,browz=-2.,fore=-2.,width=1.08,mouthW=39.,smile=3.,open=.80,earS=.90),
 lean=dict(muzF=4.,muzW=-6.,muzL=3.,cheek=-9.,jaw=-6.,nose=-2.,brow=1.6,chin=3.,width=.90,mouthW=30.,smile=4.,open=.88,earS=1.05),
 old=dict(muzF=1.,muzL=4.,cheek=-12.,jaw=-2.,nose=3.,brow=3.4,browz=-2.5,chin=5.,bag=1.2,fore=-2.,width=.97,mouthW=36.,smile=2.5,open=.66,earS=1.18),
 young=dict(muzF=-9.,muzW=-3.,muzL=-6.,cheek=4.,jaw=-7.,nose=-2.5,brow=-2.5,browz=2.5,chin=-4.,fore=2.,foreH=3.,width=.94,mouthW=29.,smile=7.5,open=1.15,earS=1.12))
def params(k): P={**P0,**KINDS[k]}; P['ex']*=P['width']; return P
def ell(p,c,r):
    q=p-np.array(c,float); r=np.array(r,float); a=np.linalg.norm(q/r,axis=1); b=np.linalg.norm(q/r**2,axis=1); return np.where(b>1e-9,a*(a-1)/np.maximum(b,1e-9),-r.min())
def cap(p,a,b,ra,rb):
    a,b=np.array(a,float),np.array(b,float); e=b-a; t=np.clip((p-a)@e/(e@e),0,1); return np.linalg.norm(p-a-t[:,None]*e,axis=1)-(ra+(rb-ra)*t)
def un(a,b,k): h=np.maximum(k-np.abs(a-b),0)/k; return np.minimum(a,b)-h*h*k*.25
def sub(a,b,k): return -un(-a,b,k)
def sdf(p,P):
    p=p.copy(); p[:,0]/=P['width']; m=p*[-1,1,1]; a=p.copy(); a[:,0]=np.sqrt(a[:,0]**2+.01)
    two=lambda f,k: un(f(p),f(m),k)
    g=P.get; mf,mw,ml=P['muzF'],P['muzW'],P['muzL']
    d=ell(p,(0,-61,18),(58+P['crW'],70,53+P['foreH'])); d=un(d,ell(p,(0,-34,18),(53,55.5+P['fore'],40+P['foreH'])),18)
    d=un(d,ell(p,(0,-42,-34),(60,57,60)),14)
    d=un(d,ell(a,(45,-31,-25),(20+P['cheek']*.5,29,28)),16)                                       # outer cheek disc
    d=un(d,ell(a,(38,-13,-29),(24,18+P['cheek']*.7,23)),16); d=un(d,cap(a,(36,-1,-19),(56,-28,-13),10,9.5),11)                                        # cheek pad
    j=P['jaw']; d=un(d,cap(a,(10,-2,-93-ml*.6),(42+j,-46,-62),13,14+.3*j),14); d=un(d,ell(p,(0,-38,-78),(38,44,24)),18); d=un(d,ell(a,(23+.5*j,-13,-64),(24,27,24)),16)
    d=un(d,cap(a,(9,8.6,14.5+P['browz']),(31,9.,19+P['browz']),7.5+P['brow']*.6,7.5+P['brow']),11); d=un(d,cap(a,(31,9.,19+P['browz']),(54,-19,9+P['browz']),7.5+P['brow'],7.5),11)
    d=sub(d,ell(a,(31.5,23,0),(18.5,12,11.5)),12)                                                      # sockets
    d=un(d,cap(p,(0,6,8),(0,24.5+mf*.6,-22),12,16.5+P['nose']*.5),13)                               # low broad bridge
    z=-ml*.5; sh=P['smile']*np.clip(a[:,0]/P['mouthW'],0,1.15)**2*np.clip((-34-p[:,2])/26,0,1); p0=p; p=p-np.stack([0*sh,0*sh,sh],1); m=p*[-1,1,1]
    u=ell(p,(0,4+mf*.5,-41.5+z),(38+mw,43.5+mf*.5,28+ml*.5)); u=un(u,ell(p,(0,8+mf,-50.5+z),(36+mw,36.5,22+ml*.4)),12)
    d=un(d,u,14)
    n=P['nose']; pl=p; p=p0; d=un(d,ell(p,(0,39.5+mf,-30.5),(13.5+n*.6,9,8)),6); d=un(d,ell(a,(13.5+n*.7,36.5+mf,-34),(7.5+n*.5,9,7)),4)
    p=pl; d=un(d,ell(p,(0,-1+mf*.7,-70-ml*.5),(33+mw,31,24)),5); low=ell(p,(0,1.2+mf*.8,-80-ml),(32+mw,33,13)); low=un(low,ell(p,(0,1.5+mf*.7+P['chin'],-95-ml),(28+.5*j,27,15)),10); d=un(d,low,3.5)
    if P['bag']: d=un(d,ell(a,(33,7,-17),(15,7+P['bag'],5)),9)
    e=np.linalg.norm(a-[P['ex']/P['width'],P['ef'],P['ez']],axis=1)-P['R']-P['lid']; d=un(d,e,8)
    return d
def grad(p,P,h=.15):
    g=np.stack([sdf(p+np.eye(3)[i]*h,P)-sdf(p-np.eye(3)[i]*h,P) for i in range(3)],1); return g/(np.linalg.norm(g,axis=1,keepdims=True)+1e-9)
def front(x,z,P,f0=70.):
    """depth of the first surface met coming from the front at (x,z)"""
    x,z=np.atleast_1d(x).astype(float),np.atleast_1d(z).astype(float); f=np.full(len(x),f0)
    for _ in range(90): f=f-np.clip(sdf(np.stack([x,f,z],1),P)*.8,-3,6)
    return f
def mesh(P,s=2.):
    from skimage.measure import marching_cubes
    ax=[np.arange(-84,84.1,s),np.arange(-190,62,s),np.arange(-125,105,s)]; g=np.stack(np.meshgrid(*ax,indexing='ij'),-1); D=sdf(g.reshape(-1,3),P).reshape(g.shape[:3]); V,F,_,_=marching_cubes(D,0.,spacing=(s,s,s)); V+=[a[0] for a in ax]; return V,F
def cyl(ph,z,P,fc=-25.,r0=100.):
    """first surface met going inwards to the vertical axis (0,fc) at azimuth ph (0 = straight ahead)"""
    ph,z=np.broadcast_arrays(np.atleast_1d(ph).astype(float),np.atleast_1d(z).astype(float)); u=np.stack([np.sin(ph),np.cos(ph),0*z],1); r=np.full(len(ph),r0); q=lambda r:u*r[:,None]+np.stack([0*z,0*z+fc,z],1)
    for _ in range(90): r=r-np.clip(sdf(q(r),P)*.8,-3,6)
    return q(r)
if __name__=='__main__':
    import sys; sys.path[:0]=[(LANKA+'/lib')]; from vhead_ras import *
    P=params(sys.argv[2] if len(sys.argv)>2 else 'hanuman'); V,F=mesh(P); N=grad(V,P); w=V*[1,-1,1]; n=N*[1,-1,1]; T=F
    O=[view(w,n,T,a,e,np.array([0,40,-10.]),3.1,640,720)[0] for a,e in((0,0),(38,5),(90,0),(20,-25))]; Image.fromarray(np.concatenate(O,1)).save(sys.argv[1])
