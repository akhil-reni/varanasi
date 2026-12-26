"""shared by kumbha.py and ram.py: vertex caches (.pc2), shells, attachments, strand simulation, hair node group"""
import numpy as np, math, os, struct
from core import *
def pc2(path,A,f0):
    A=np.asarray(A,np.float32); tmp=path+'.tmp'
    with open(tmp,'wb') as fo: fo.write(struct.pack('<12siiffi',b'POINTCACHE2\0',1,A.shape[1],float(f0),1.,A.shape[0])); fo.write(A.tobytes())
    os.replace(tmp,path)
def cached(ob,path,f0):
    m=ob.modifiers.new('cache','MESH_CACHE'); m.cache_format='PC2'; m.filepath=path; m.frame_start=f0; m.interpolation='LINEAR'; m.deform_mode='OVERWRITE'; m.time_mode='FRAME'; m.play_mode='SCENE'; return m
def nearest(P,Q,chunk=2000):
    """index of the closest Q for every P"""
    out=np.zeros(len(P),int); q2=(Q**2).sum(1)
    for i in range(0,len(P),chunk): p=P[i:i+chunk]; out[i:i+chunk]=(q2[None]-2*p@Q.T).argmin(1)
    return out
def sub(F): return np.unique(F),np.searchsorted(np.unique(F),F)
def subdivide(V,F,W=None,n=1):
    """midpoint split of quads (tris stored as quads with a repeated corner become quads+tri fans)"""
    for _ in range(n):
        F=np.asarray(F); tri=F[:,2]==F[:,3]; E=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]]]),1); U,iv=np.unique(E,axis=0,return_inverse=True); iv=iv.ravel(); m=len(F); e=[iv[k*m:(k+1)*m]+len(V) for k in range(4)]; c=np.arange(m)+len(V)+len(U)
        C=(V[F[:,0]]+V[F[:,1]]+V[F[:,2]]+V[F[:,3]])/4; V2=np.concatenate([V,V[U].mean(1),C])
        if W is not None: W=np.concatenate([W,W[U].mean(1),(W[F[:,0]]+W[F[:,1]]+W[F[:,2]]+W[F[:,3]])/4])
        q=~tri; Q=np.concatenate([np.stack([F[q,k],e[k][q],c[q],e[k-1][q]],1) for k in range(4)]); t=tri; T_=np.concatenate([np.stack([F[t,0],e[0][t],c[t],e[3][t]],1),np.stack([F[t,1],e[1][t],c[t],e[0][t]],1),np.stack([F[t,2],e[3][t],c[t],e[1][t]],1)]) if t.any() else np.zeros((0,4),int)
        V=V2; F=np.concatenate([Q,T_])
    return (V,F) if W is None else (V,F,W)
def fbm(P,seed=0,oct=4,f=1.):
    """cheap smooth value noise, about -1..1"""
    r=np.random.RandomState(seed); out=0; a=1.; tot=0
    for o in range(oct):
        for k in range(3): d=nrm(r.normal(size=3)); g=r.uniform(.7,1.4)*f; out=out+a*np.sin((P@d)*g*6.283+r.uniform(0,6.28)+1.3*np.sin(P@nrm(r.normal(size=3))*g*4.1+r.uniform(0,6.28)))/3
        tot+=a; a*=.5; f*=2.03
    return out/tot*1.6
def cone(p,d,r,L,n=8,bend=None):
    s=np.linspace(0,1,7); b=v(0,0,0) if bend is None else np.asarray(bend,float); return tube(p+np.outer(s,d)*L+np.outer(s**2,b)*L,r*(1-s)**.8+r*.02,n)
def pack(parts):
    """[(V,faces,mat,W)] -> V,W,quads(tris repeat last),mat per face"""
    Vs=[];Fs=[];Ms=[];Ws=[];o=0
    for V,F,m,W in parts:
        for f in (F if isinstance(F,(list,tuple)) else [F]):
            f=np.asarray(f)
            if not len(f): continue
            if f.shape[1]==3: f=np.concatenate([f,f[:,2:]],1)
            Fs.append(f+o); Ms.append(np.full(len(f),m))
        Vs.append(V); Ws.append(W); o+=len(V)
    return np.concatenate(Vs),np.concatenate(Ws),np.concatenate(Fs),np.concatenate(Ms)
def split(F): t=F[:,2]==F[:,3]; return [F[~t],F[t][:,:3]],np.concatenate([np.nonzero(~t)[0],np.nonzero(t)[0]])
def strands(roots,D,L,n,K,ofs,col,g,wind,stiff=.05,damp=.985,sub_=4,settle=500,dt=1/24.,rnd=None):
    """verlet chains. roots [F,N,3], D [F,N,3] initial directions (world), L [N], col(f,P)->pushed P, wind(t,P)->accel. returns [F,N,n,3]"""
    F,N=roots.shape[:2]; seg=(L/(n-1))[:,None]; s=np.arange(n)[None,:,None]; X=roots[0][:,None]+D[0][:,None]*seg[:,None]*s; Xo=X.copy(); out=np.zeros((F,N,n,3),np.float32); h=dt/sub_
    g_=[g*4]
    def step(X,Xo,r,d,t,f):
        A=np.zeros_like(X); A[...,2]-=g_[0]; A+=wind(t,X); V=(X-Xo)*damp; Xo=X.copy(); X=X+V+A*h*h
        rest=r[:,None]+d[:,None]*seg[:,None]*s; k=stiff*np.exp(-np.arange(n)/1.1)[None,:,None]; X=X+(rest-X)*k
        X=col(f,X); X[:,0]=r; X[:,1]=r+d*seg
        for _ in range(3):
            for j in range(2,n): e=X[:,j]-X[:,j-1]; X[:,j]=X[:,j-1]+e*(seg/np.maximum(np.linalg.norm(e,axis=1,keepdims=True),1e-9))
        return X,Xo
    for i in range(settle): X,Xo=step(X,Xo,roots[0],D[0],-1+i/settle,0)
    g_[0]=g
    for i in range(settle): X,Xo=step(X,Xo,roots[0],D[0],-1+i/settle,0)
    for f in range(F):
        p=max(f-1,0)
        for k in range(sub_): u=(k+1)/sub_; X,Xo=step(X,Xo,roots[p]*(1-u)+roots[f]*u,nrm(D[p]*(1-u)+D[f]*u),(f-1+u)*dt,f)
        out[f]=X
    return out
def polylines(n_s,n):
    i=(np.arange(n_s)[:,None]*n+np.arange(n-1)).ravel(); return np.stack([i,i+1],1)
def hair_object(name,V0,n,coll,mat,path,f0,kids,clump,curl,r,freq=3.,taper=.85,root=.15,ribbon=True):
    """guides (polylines of n points) -> cached mesh -> curves with children"""
    import bpy; from gn import G,S
    N=len(V0)//n; me=bpy.data.meshes.new(name); me.from_pydata([],[],[]); me.vertices.add(len(V0)); me.vertices.foreach_set('co',np.asarray(V0,np.float32).ravel()); E=polylines(N,n); me.edges.add(len(E)); me.edges.foreach_set('vertices',E.astype(np.int32).ravel()); me.update()
    src=bpy.data.objects.new(name+'_guides',me); coll.objects.link(src); cached(src,path,f0); src.hide_render=True; src.display_type='BOUNDS'
    cu=bpy.data.hair_curves.new(name); ob=bpy.data.objects.new(name,cu); coll.objects.link(ob); cu.materials.append(mat)      # curves made on a mesh object are not rendered by Cycles, so host them on a Curves object
    g=G(name+'_gn'); oi=g.node('GeometryNodeObjectInfo',{'Object':src},out='Geometry',transform_space='RELATIVE'); c=g.node('GeometryNodeMeshToCurve',{'Mesh':oi}); d=g.node('GeometryNodeDuplicateElements',{'Geometry':c,'Amount':int(kids)},domain='SPLINE'); ci=g.node('GeometryNodeCurveOfPoint',out='Curve Index'); fa=g.node('GeometryNodeSplineParameter',out='Factor')
    def rv(seed): return g.node('FunctionNodeRandomValue',{'Min':(-1.,-1.,-1.),'Max':(1.,1.,1.),'ID':ci,'Seed':seed},data_type='FLOAT_VECTOR')
    r1=rv(1); q=g.vm('ADD',g.vm('SCALE',rv(2),scale=50.),g.vec(0.,0.,fa*freq)); no=g.node('ShaderNodeTexNoise',{'Vector':q,'Scale':1.,'Detail':2.},out='Color'); no=g.vm('SUBTRACT',no,(.5,.5,.5))
    of=g.vm('ADD',g.vm('SCALE',r1,scale=(fa._m('POWER',.6)*(1.-root)+root)*clump),g.vm('SCALE',no,scale=fa*curl)); sp=g.node('GeometryNodeSetPosition',{'Geometry':d,'Offset':of})
    rr=g.node('FunctionNodeRandomValue',{'Min':.6,'Max':1.3,'ID':ci,'Seed':5},data_type='FLOAT'); rad=g.node('GeometryNodeSetCurveRadius',{'Curve':sp,'Radius':rr*(1.-fa*taper)*r}); sm_=g.node('GeometryNodeSetMaterial',{'Geometry':rad,'Material':mat}); g.out(sm_); g.apply(ob); return ob
def cached_mesh(name,V0,F,coll,mats,path,f0,mi=None,rest=None,scale=1.,levels=1):
    import bpy
    Fs,o=split(F); ob=mk_mesh(name,V0,Fs,coll); [ob.data.materials.append(m) for m in mats]
    if mi is not None and len(ob.data.polygons)==len(o): ob.data.polygons.foreach_set('material_index',np.asarray(mi)[o].astype(np.int32))
    if rest is not None: attr(ob,'rest',rest*scale,'FLOAT_VECTOR')
    cached(ob,path,f0)
    if levels: s=ob.modifiers.new('sub','SUBSURF'); s.levels=0; s.render_levels=levels
    return ob
class Sparse:
    """minimal COO matrix usable without scipy (inside Blender)"""
    def __init__(s,r,c,w,n): s.r,s.c,s.w,s.n=r,c,w,n
    def __matmul__(s,a):
        a=np.asarray(a,float); b=a.reshape(len(a),-1); return np.stack([np.bincount(s.r,s.w*b[s.c,k],s.n) for k in range(b.shape[1])],1).reshape((s.n,)+a.shape[1:])
def ribbon(P_,out,w,th):
    """closed flat band along loop P_ [n,3] with outward directions, half width w, thickness th"""
    n=len(P_); tg=nrm(np.roll(P_,-1,0)-np.roll(P_,1,0)); sd=nrm(np.cross(tg,out)); o=nrm(np.cross(sd,tg)); o*=np.sign((o*out).sum(1,keepdims=True)); pr=[(-1,0),(-1,.7),(-.82,1),(-.4,1.06),(.4,1.06),(.82,1),(1,.7),(1,0)]; X=np.concatenate([P_+sd*a*w+o*b*th for a,b in pr]); i=np.arange(len(pr)-1)[:,None]*n; j=np.arange(n); return X,np.stack([i+n+j,i+n+(j+1)%n,i+(j+1)%n,i+j],-1).reshape(-1,4)
def cuff(V,a,b,prof,near,n=56):
    """smooth ring sleeve round limb a->b. prof: [(t,offset)] with t in fractions of the limb; radius taken from the skin V"""
    d=b-a; L=np.linalg.norm(d); d=d/L; t=(V-a)@d/L; e=(V-a)-((V-a)@d)[:,None]*d; ok=near(V)&(np.linalg.norm(e,axis=1)<.12); u=nrm(np.cross(d,v(0,-1,.01))); w=np.cross(d,u); th=np.linspace(0,2*np.pi,n,endpoint=False); D=np.cos(th)[:,None]*u+np.sin(th)[:,None]*w; R=[]
    for q,_ in prof: m=ok&(np.abs(t-q)<.045); r=(e[m]@D.T).max(0); r=(np.roll(r,1)+np.roll(r,-1)+2*r)/4; R.append(r)
    R=np.array(R); X=np.concatenate([a+d*L*q+D*(R[k]+o)[:,None] for k,(q,o) in enumerate(prof)]); i=np.arange(len(prof)-1)[:,None]*n; j=np.arange(n); return X,np.stack([i+j,i+(j+1)%n,i+n+(j+1)%n,i+n+j],-1).reshape(-1,4)
