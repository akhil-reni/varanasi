"""HANUMAN for the v3 shot. build(M,coll,q) adds him to the scene in world metres, animated frames 1-372; everything of his is hidden after that.
q >= .45 full version (about 1.5 M strand points), .3-.45 slightly fewer strands, .1 quick test. Call after look3.materials(), before look3.key(sc).
tail_point(frame,s) -> (position, tangent, up) on the top surface of the tail; s 0 = waist .. 1 = tip of the part on screen right. The war chariot is already on it.
Rebuild all caches: lib/hanuman_bake.sh (fit -> pose once -> tail, cloth, beads, hair). Checks: lib/hanuman_sil.py (outline overlap), lib/hanuman_profile.py (face line), lib/hanuman_hairview.py"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys,os,math
R_=(LANKA+'/')
for _p in(R_+'src',R_+'v2',R_+'v3',R_+'lib'):
    if _p not in sys.path: sys.path.insert(0,_p)
import numpy as np
from hanuman_body import *
from hanuman_tail import tail_point
F1=372                                              # last cached frame; he has left the picture by then
LIB=R_+'lib/hanuman_'
def write_pc2(fn,frames):
    n=len(frames[0])
    with open(fn,'wb') as f:
        f.write(b'POINTCACHE2\0'); f.write(np.array([1,n],np.int32).tobytes()); f.write(np.array([1.,1.],np.float32).tobytes()); f.write(np.array([len(frames)],np.int32).tobytes())
        for a in frames: f.write(np.asarray(a,np.float32).tobytes())
# ------------------------------------------------------------------ rest body
class Rest: pass
_R=None
def rest():
    """subdivided, sculpted rest body: V1 (human units), F1 quads, W1 weights"""
    global _R
    import hanuman_sculpt
    if _R: return _R
    r=_R=Rest(); h=r.h=human(); n=BODY.max()+1; S,F=catmull(BODY,n); r.S=S; r.F=F; r.SC=110./h.H; r.W=np.asarray(S@weights(h)[:n]); r.V0=np.asarray(S@h.V[:n]); r.V,r.cav,r.fib=hanuman_sculpt.sculpt(r.V0,F,h); r.D=hanuman_sculpt.RELIEF; import skin3_v2 as skin3; d=skin3.detail(h,'hanuman',S=S)*1.35; r.V=r.V+normals(r.V,F)*d[:,None]; return r
def face_maps(r):
    import vhead_v2 as vhead; m,g=vhead.facemask(r.h); c=vhead.coords(r.h); n=r.S.shape[1]; return dict(mask=np.clip(np.asarray(r.S@m[:n]),0,1).astype(np.float32),groom=np.asarray(r.S@g[:n]).astype(np.float32),co=np.asarray(r.S@c[:n]).astype(np.float32))
def live(r,P_,f):
    """muscles that tense with the action, and breath: relief scaled per region along the posed normals"""
    bi=r.h.bi; g=lambda *n:r.W[:,[bi[k] for k in n]].sum(1)
    if not hasattr(r,'reg'):
        r.reg=dict(armR=g('lowerarm01.R','lowerarm02.R'),upR=g('upperarm01.R','upperarm02.R','shoulder01.R'),armL=g('lowerarm01.L','lowerarm02.L'),upL=g('upperarm01.L','upperarm02.L'),legL=g('upperleg01.L','upperleg02.L'),legR=g('upperleg01.R','upperleg02.R','lowerleg01.R','lowerleg02.R'),chest=g('spine01','spine02','spine03','clavicle.L','clavicle.R'),belly=g('spine04','spine05')); X=r.V/r.h.H; r.rib=r.reg['chest']*sm(.17,.22,X[:,2])*sm(.33,.28,X[:,2]); r.bel=r.reg['belly']*sm(.05,.10,X[:,2])*sm(.05,-.05,X[:,1])
    k=lambda *kv:float(pchip([(a,(b,)) for a,b in kv],np.array([float(f)]))[0,0]); t=(f-1)/24; br=math.sin(2*math.pi*t/5.2); R=r.reg; a=.50*R['armR']*k((60,.6),(150,1.),(210,1.2))+.40*R['upR']*k((60,.5),(200,1.))+R['armL']*k((60,.55),(140,.55),(215,.15),(270,.30))+R['upL']*k((60,.40),(215,.30))+.30*R['legL']+.35*R['legR']+R['chest']*(.10+.12*br)+R['belly']*(.12-.10*br)
    if not hasattr(r,'hl'): r.hl=g('wrist.L',*[n for n in bi if n.endswith('.L') and n.startswith(('finger','metacarpal'))])
    z=.22*float(sm(205,150,f)); P0=P_; rim=(r.hl>.25)&(r.hl<.75)
    if z>0: P_=P_+(P_-P_[rim].mean(0))*(z*sm(.15,.95,r.hl))[:,None]                    # the closed fist is large in the lens
    N=normals(P_,r.F); return P_+N*(r.D*a+(r.rib*.0042*br-r.bel*.0030*br)*r.h.H)[:,None]
def bake_skin():
    """skin3's per-vertex maps, computed here because Blender's python has no scipy"""
    import core,skin3_v2 as skin3; from types import SimpleNamespace as NS
    r=rest(); out={}; old=core.attr; core.attr=lambda ob,n,a,typ='FLOAT',dom='POINT':out.__setitem__(n,np.asarray(a,np.float32)); ob=NS(data=NS(vertices=range(len(r.V)),attributes={}))
    try: skin3.attach(ob,r.h,'hanuman',S=r.S)
    finally: core.attr=old
    np.savez(LIB+'skinattr.npz',**out); print({k:x.shape for k,x in out.items()})
def bake_body(only=()):
    r=rest(); h=r.h; n=BODY.max()+1; B0=r.S@h.V[:n]; dn=((r.V-B0)*normals(B0,r.F)).sum(1)[:,None]; todo=[f for f in range(1,F1+1) if not only or f in only]
    rg=rig(h); M0,_=rg.pose_seq([pose(f,r.SC) for f in todo]); MM=np.array([posed(h,f,r.SC,m) for f,m in zip(todo,M0)]); XX=rig(h).deform_seq(MM); fr=[]; Ms=[]; k=0
    for f in range(1,F1+1):                              # smooth cage from rigfix, then the sculpted relief along the posed normals
        if f in todo: P_=r.S@np.asarray(XX[k][:n],float); P_=live(r,P_+normals(P_,r.F)*dn,f)*r.SC; Mk=MM[k]; k+=1
        elif f==1: P_=r.V*r.SC; Mk=MM[0]
        fr.append(P_); Ms.append(Mk)
    if only: write_pc2(R_+'lib/hanumantest_body.pc2',fr[:max(only)]); return
    write_pc2(LIB+'body.pc2',fr); np.savez(LIB+'bones.npz',M=np.array(Ms),SC=r.SC,names=r.h.names); np.save(LIB+'w.npy',r.W.astype(np.float32)); bake_skin()
    np.savez_compressed(LIB+'rest.npz',V=r.V.astype(np.float32),F=r.F.astype(np.int32),cav=r.cav.astype(np.float32),fib=r.fib.astype(np.float32),SC=r.SC,H=r.h.H,**face_maps(r))
def body_at(f): d=np.memmap(LIB+'body.pc2',np.float32,'r',offset=32); r=np.load(LIB+'rest.npz'); n=len(r['V']); return np.array(d[(f-1)*n*3:f*n*3]).reshape(-1,3).astype(float)
def bake_tail():
    import hanuman_tail,hanuman_groom as G; hanuman_tail.solve(); hanuman_tail._T=None; fr,F,s=G.tail_mesh(); write_pc2(LIB+'tail.pc2',fr); np.savez(LIB+'tailmesh.npz',V=fr[184],F=F,s=s,n=20,f=184)
def bake_hair():
    import hanuman_groom as G; r=dict(np.load(LIB+'rest.npz')); r['V']=r['V'].astype(float)
    np.savez(LIB+'fur.npz',**G.body_fur(1.,r)); np.savez(LIB+'tailfur.npz',**G.tail_fur(1.)); m=G.mane(1.,r); np.save(LIB+'mane.npy',m); print('mane strands',len(m))
def cage():
    """loincloth start shape around the posed hips (frame 185) in human units, for lib/hanuman_cloth.py"""
    r=rest(); h=r.h; J=h.J; H=h.H; P_=body_at(185)/r.SC; V=r.V; z=V[:,2]; az=np.abs(V[:,0]); A,B=J['l-upper-leg'],J['l-knee']; M=V*1.; M[:,0]=az; t=(M-A)@(B-A)/((B-A)@(B-A)); top=J['pelvis'][2]+.050*H
    hem=.36+.21*sm(.02,-.09,V[:,0])+.035*np.sin(V[:,1]*26+V[:,0]*9)-.05*sm(.05,-.10,V[:,1]); m=(z<top)&(t<hem)&(az<.36)&(z>-.40); F=r.F[m[r.F].all(1)]; u,w=np.unique(F,return_inverse=True); F=w.reshape(-1,4); N=normals(P_,r.F)[u]
    import scipy.sparse as sp
    E=edgesof(F); n=len(u); Ad=sp.coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(n,n)).tocsr(); dg=np.asarray(Ad.sum(1)); e4=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]]]),1); ue,ct=np.unique(e4,axis=0,return_counts=True); edge=np.zeros(n,bool); edge[np.unique(ue[ct==1])]=1; pin=sm(top-.030,top-.010,z[u]); X=P_[u]+N*.012
    for _ in range(12): Y=X+.5*(Ad@X/np.maximum(dg,1)-X); Y=X+N*((Y-X)*N).sum(1,keepdims=True); d=((Y-P_[u])*N).sum(1); Y+=N*np.clip(.010-d,0,None)[:,None]; X=np.where(edge[:,None],X,Y)
    X+=N*(.014*sm(-.16,0.,t[u]-hem[u]))[:,None]                                             # the hem stands off the thigh
    S,F2=catmull(F,n); XX=[S@X]; FF=[F2]; pp=[S@pin]; rr_=[S@V[u]]; o=S.shape[0]
    V_=np.concatenate(XX); under=(M_(V)[:,2]<top-.006*H)&(t<hem-.06)&(az<.36)&(z>-.40)
    np.savez(LIB+'cage.npz',under=under,V=V_,F=np.concatenate(FF),pin=np.concatenate(pp),B=P_,BF=r.F,rest=np.concatenate(rr_),nwrap=S.shape[0]); print('cloth verts',len(V_))
def M_(V): return V
def bind(Q,P0,F,k=5):
    from scipy.spatial import cKDTree
    import hanuman_groom as G
    T3=G.tris(F); c=P0[T3].mean(1); d,i=cKDTree(c).query(Q,k); w=1/(d+.05)**2; w/=w.sum(1,keepdims=True); R=G.frames(P0,T3); off=np.einsum('nkji,nkj->nki',R[i],Q[:,None]-c[i])
    def at(P_): c=P_[T3].mean(1); R=G.frames(P_,T3); return ((c[i]+np.einsum('nkij,nkj->nki',R[i],off))*w[:,:,None]).sum(1)
    return at
def thread_rest():
    """sacred thread: three twisted cords from the left shoulder to the right hip, stretched round the chest (rest pose, metres)"""
    r=rest(); h=r.h; H=h.H; V=r.V*r.SC; X=r.V/H; a,b,c=v(.070,-.03,.318)*110*1.0,v(-.105,-.03,.085)*110,v(.070,.05,.318)*110; n=nrm(np.cross(b-a,c-a)); tor=(np.abs(X[:,0])<.118)&(X[:,2]>.05)&(X[:,2]<.335); q=V-a; m=tor&(np.abs(q@n)<.9); e=nrm(b-a); f=np.cross(n,e); P2=np.stack([q[m]@e,q[m]@f],1)
    from scipy.spatial import ConvexHull
    hu=P2[ConvexHull(P2).vertices]; hu=np.concatenate([hu,hu[:1]]); L=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(hu,axis=0),axis=1))]); s=np.linspace(0,L[-1],900,endpoint=False); y=np.stack([np.interp(s,L,hu[:,k]) for k in(0,1)],1)
    k=np.exp(-.5*(np.arange(-14,15)/6.)**2); k/=k.sum(); y=np.stack([np.convolve(np.concatenate([y[-14:,j],y[:,j],y[:14,j]]),k,'valid') for j in(0,1)],1); ce=y.mean(0); o=nrm(y-ce); y=y+o*.42; C=a+y[:,:1]*e+y[:,1:]*f; O_=o[:,:1]*e+o[:,1:]*f; Vs=[];Fs=[];o0=0
    for j in range(3):
        an=2*np.pi*(j/3+s/3.2); P_=C+(O_*np.cos(an)[:,None]+n*np.sin(an)[:,None])*.155; t=nrm(np.roll(P_,-1,0)-np.roll(P_,1,0)); u=nrm(np.cross(t,n)); w=np.cross(t,u); A=np.linspace(0,2*np.pi,9,endpoint=False); Vs.append((P_[:,None]+.165*(np.cos(A)[None,:,None]*u[:,None]+np.sin(A)[None,:,None]*w[:,None])).reshape(-1,3)); i=np.arange(900)[:,None]*9; i2=((np.arange(900)+1)%900)[:,None]*9; jj=np.arange(9); k2=(jj+1)%9; Fs.append(np.stack([i+jj,i+k2,i2+k2,i2+jj],-1).reshape(-1,4)+o0); o0+=8100
    return np.concatenate(Vs),np.concatenate(Fs)
def malas():
    """two strands of rudraksha beads round the neck, laid on the rest body (metres)"""
    from scipy.spatial import ConvexHull
    r=rest(); H=r.h.H; V=r.V*r.SC; X=r.V/H; tor=(np.abs(X[:,0])<.088)&(X[:,2]<.350)&(X[:,2]>.15); Vs=[];Fs=[];G_=[];o0=0; rs=np.random.RandomState(6)
    nu,nv=18,13; a,b=np.meshgrid(np.arange(nu)*2*np.pi/nu,np.linspace(0,np.pi,nv),indexing='ij'); bump_=1+.10*np.cos(5*a)*np.sin(b)+.05*np.sin(11*a+3*b)*np.sin(b)**2+.05*np.cos(7*b+a*4)*np.sin(b); S_=np.stack([np.sin(b)*np.cos(a),np.sin(b)*np.sin(a),np.cos(b)*.92],-1)*bump_[...,None]; i=np.arange(nu)[:,None]*nv; i2=((np.arange(nu)+1)%nu)[:,None]*nv; j=np.arange(nv-1); BF=np.stack([i+j,i+j+1,i2+j+1,i2+j],-1).reshape(-1,4); S_=S_.reshape(-1,3)
    for zf,br_ in((.232,.56),):
        A_=v(0,.045,.338)*110; e=nrm(v(0,-.105,zf)*110-A_); f=v(1,0,0); n=np.cross(e,f); q=V-A_; m=tor&(np.abs(q@n)<.55)&(q@e>-6); P2=np.stack([q[m]@e,q[m]@f],1); hu=P2[ConvexHull(P2).vertices]; hu=np.concatenate([hu,hu[:1]]); L=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(hu,axis=0),axis=1))]); s=np.linspace(0,L[-1],720,endpoint=False); y=np.stack([np.interp(s,L,hu[:,k]) for k in(0,1)],1); k=np.exp(-.5*(np.arange(-20,21)/9.)**2); k/=k.sum(); y=np.stack([np.convolve(np.concatenate([y[-20:,j_],y[:,j_],y[:20,j_]]),k,'valid') for j_ in(0,1)],1); ce=y.mean(0); y=y+nrm(y-ce)*br_*.75
        L=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(np.concatenate([y,y[:1]]),axis=0),axis=1))]); nb=int(L[-1]/(br_*1.93)); yy=np.concatenate([y,y[:1]])
        for t in range(nb):
            c=np.array([np.interp((t+.5)/nb*L[-1],L,yy[:,k_]) for k_ in(0,1)]); c1=np.array([np.interp(((t+.5)/nb*L[-1]+.1)%L[-1],L,yy[:,k_]) for k_ in(0,1)]); d=nrm((c1-c)[0]*e+(c1-c)[1]*f); u=nrm(np.cross(d,n+.3*rs.normal(size=3))); w=np.cross(d,u); gold=t%14==7; R=br_*(.72 if gold else rs.uniform(.90,1.06)); Vs.append(A_+c[0]*e+c[1]*f+rs.normal(size=3)*.03+(S_*(1 if not gold else 1.))@np.stack([u,w,d])*R); Fs.append(BF+o0); o0+=len(S_); G_.append(np.full(len(BF),int(gold)))
    return np.concatenate(Vs),np.concatenate(Fs),np.concatenate(G_)
def bake_thread():
    r=rest(); Q,F,g=malas(); n=18*13; C=Q.reshape(-1,n,3).mean(1); at=bind(np.concatenate([C,C+v(.4,0,0),C+v(0,0,.4)]),r.V*r.SC,r.F,8); k=len(C); fr=[]     # beads stay rigid
    E0=np.stack([np.tile(v(1,0,0),(k,1)),np.tile(v(0,1,0),(k,1)),np.tile(v(0,0,1.),(k,1))],2); lo=Q.reshape(-1,n,3)-C[:,None]
    for f in range(1,F1+1): x=at(body_at(f)); c,a,b=x[:k],nrm(x[k:2*k]-x[:k]),x[2*k:]-x[:k]; b=nrm(b-a*(a*b).sum(1)[:,None]); R=np.stack([a,np.cross(b,a),b],2); fr.append((c[:,None]+np.einsum('nij,nkj->nki',R,lo)).reshape(-1,3))
    write_pc2(LIB+'mala.pc2',fr); np.savez(LIB+'mala.npz',V=Q,F=F,gold=g)
    bake_cord()
def bake_cord():
    r=rest(); Q,F=thread_rest(); at=bind(Q,r.V*r.SC,r.F,8); write_pc2(LIB+'thread.pc2',[at(body_at(f)) for f in range(1,F1+1)]); np.savez(LIB+'thread.npz',V=Q,F=F)
def bake_cloth():
    d=np.load(LIB+'cloth.npz'); F=np.load(LIB+'rest.npz')['F']; g=np.load(LIB+'cage.npz'); Q=d['V'].astype(float); fl=d['free']; r=rest(); nw=int(g['nwrap']); P0=g['B']*r.SC            # the body the cloth was draped on; later shape changes are followed
    # swags: catenary folds hung between the clasp and the far hip, deepest in front
    J=r.h.J; M=np.load(LIB+'bones.npz')['M'][184]; q=lambda b,x:(M[r.h.bi[b],:3,:3]@x+M[r.h.bi[b],:3,3])*r.SC; fr=nrm(q('spine05',v(0,-1.,0))-q('spine05',v(0,0,0.))); sd=np.cross(UPV,fr); c0=q('spine05',v(-.02,-.10,J['pelvis'][2]+.075)); W=Q[:nw]; N=normals(Q,d['F'])[:nw]; a=(W-c0)@sd; dn=-(W-c0)[:,2]; rho=dn+.055*a*a*.55+.9*np.sin(a*.21+1.); ph=rho/1.45+.22*np.sin(a*.55)+.12*np.sin(a*1.7+rho); s=ph-np.floor(ph); prof=np.where(s<.72,(s/.72)**1.6,((1-s)/.28)**.8); amp=.92*sm(.5,2.2,dn)*(.60+.40*sm(-.4,.6,N@fr))*sm(1.,.86,0*dn+.5); Q[:nw]=W+N*(amp*(prof-.25))[:,None]+N*(.10*np.sin(a*2.3+rho*1.1)*np.sin(rho*.9))[:,None]
    at=bind(Q,P0,F); P0=Q; fr=[]
    for f in range(1,F1+1):
        x=at(body_at(f)); t=f/24; x[:,2]+=fl*(.22*np.sin(t*1.7+P0[:,0]*.35)); x+=fl[:,None]*(-axes(8)[1])*.35*np.sin(t*2.1+P0[:,2]*.4+P0[:,1]*.2)[:,None]; fr.append(x)
    write_pc2(LIB+'cloth.pc2',fr)
if __name__=='__main__' and 'bpy' not in sys.modules:
    st=sys.argv[1] if len(sys.argv)>1 else 'body'
    if st=='body' or st.isdigit(): bake_body([int(a) for a in sys.argv[1:] if a.isdigit()])
    else: dict(tail=bake_tail,hair=bake_hair,cage=cage,cloth=bake_cloth,thread=bake_thread)[st]()
# ------------------------------------------------------------------ Blender side
def cached(ob,fn):
    m=ob.modifiers.new('cache','MESH_CACHE'); m.cache_format='PC2'; m.filepath=fn; m.frame_start=1; m.interpolation='LINEAR'; return m
def face(ob,d,M):
    """facial skin from vhead on the head's faces"""
    attr(ob,'vh_mask',d['mask']); attr(ob,'vh_co',d['co'],'FLOAT_VECTOR'); attr(ob,'vh_groom',nrm(d['groom']+1e-6),'FLOAT_VECTOR'); ob.data.materials.append(M['vh_skin']); hd=d['mask'][d['F']].max(1)>.02; ob.data.polygons.foreach_set('material_index',hd.astype(np.int32))
def body(M,c,q):
    import bpy
    d=np.load(LIB+'rest.npz'); ob=mk_mesh('H_body',d['V']*d['SC'],d['F'],c,mat=M['s3_H']); attr(ob,'rest',d['V']/d['H'],'FLOAT_VECTOR'); attr(ob,'cav',d['cav']); attr(ob,'fib',d['fib']); sa=np.load(LIB+'skinattr.npz'); [attr(ob,k,sa[k],'FLOAT_VECTOR' if sa[k].ndim==2 else 'FLOAT') for k in sa.files]; cached(ob,LIB+'body.pc2')
    s=ob.modifiers.new('s','SUBSURF'); s.levels=0; s.render_levels=1 if q>.3 else 0; return ob
def bones():
    d=np.load(LIB+'bones.npz'); return d['M'],float(d['SC']),{n:i for i,n in enumerate(d['names'])}
_E={}; GUST=(6.0,9.0,.34,-.03)     # a gust carries the mane up until ~frame 150, then it settles
def mount(bone,c):
    """empty that carries the skin transform of one bone: children are placed in rest space (metres)"""
    import bpy
    if bone in _E:
        try: _E[bone].name; return _E[bone]
        except ReferenceError: pass
    M,SC,bi=bones(); m=M[:,bi[bone]]; o=_E[bone]=bpy.data.objects.new('H_mt_'+bone,None); c.objects.link(o); o.rotation_mode='QUATERNION'; bake(o,'location',m[:,:3,3]*SC); bake(o,'rotation_quaternion',mat2quat(m[:,:3,:3])); return o
def hairs(name,O,rad,c,mt):
    """O [n,k,3]; rad root radius -> hair curves object"""
    import bpy
    n,k=O.shape[:2]; hc=bpy.data.hair_curves.new(name); hc.add_curves([k]*n); hc.attributes['position'].data.foreach_set('vector',O.astype(np.float32).ravel()); u=np.linspace(0,1,k)
    a=hc.attributes.get('radius') or hc.attributes.new('radius','FLOAT','POINT'); a.data.foreach_set('value',(np.tile((1-.85*u**1.5),n)*np.repeat(np.broadcast_to(rad,(n,)),k)).astype(np.float32)); a=hc.attributes.new('u','FLOAT','POINT'); a.data.foreach_set('value',np.tile(u,n).astype(np.float32)); hc.materials.append(mt); ob=bpy.data.objects.new(name,hc); c.objects.link(ob); return ob
def furry(name,fn,base,rad,c,mt,q,sway=0.):
    """fur bound to the triangles of the deformed base mesh by geometry nodes"""
    from gn import G
    d=np.load(LIB+fn); n=int(len(d['a'])*min(q,1)); g_=1/math.sqrt(max(q,.05)); ob=hairs(name,d['off'][:n],rad*min(g_,2.),c,mt); hc=ob.data; tri=d['tri'][:n]
    for i in range(3): hc.attributes.new('t%d'%i,'INT','CURVE').data.foreach_set('value',tri[:,i])
    for k,x in(('ba',d['a'][:n]),('bb',d['b'][:n]),('rnd',d['rnd'][:n]),('hue',d['hue'][:n])): hc.attributes.new(k,'FLOAT','CURVE').data.foreach_set('value',x)
    hc.attributes.new('rest','FLOAT_VECTOR','CURVE').data.foreach_set('vector',(d['p'][:n]/110).ravel())
    g=G(name+'_gn'); oi=g.node('GeometryNodeObjectInfo',{},out='Geometry',transform_space='ORIGINAL'); oi.n.inputs[0].default_value=base; pos=g.node('GeometryNodeInputPosition'); P_=[g.node('GeometryNodeSampleIndex',{'Geometry':oi,'Value':pos,'Index':g.attr('t%d'%i,'INT')},data_type='FLOAT_VECTOR',domain='POINT') for i in range(3)]
    a,b=g.attr('ba'),g.attr('bb'); e1=g.vm('SUBTRACT',P_[1],P_[0]); e2=g.vm('SUBTRACT',P_[2],P_[0]); e=g.vm('NORMALIZE',e1); nn=g.vm('NORMALIZE',g.vm('CROSS_PRODUCT',e,e2)); bt=g.vm('CROSS_PRODUCT',nn,e); x,y,z=g.sep(pos)
    p=g.vm('ADD',g.vm('ADD',P_[0],g.vm('SCALE',e1,scale=a)),g.vm('SCALE',e2,scale=b)); o=g.vm('ADD',g.vm('ADD',g.vm('SCALE',e,scale=x),g.vm('SCALE',bt,scale=y)),g.vm('SCALE',nn,scale=z)); p=g.vm('ADD',p,o)
    if sway: t=g.sec(); u=g.attr('u'); q_=g.sep(p); p=g.vm('ADD',p,g.vm('SCALE',g.vec((q_[0]*.23+q_[2]*.31-t*2.3).sin(),(q_[1]*.27-t*1.9).sin(),(q_[0]*.19+q_[1]*.21-t*2.7).sin()),scale=u*u*sway*g.vm('LENGTH',pos)))
    g.out(g.node('GeometryNodeSetPosition',{'Geometry':g.inp,'Position':p})); g.apply(ob); return ob
def mane(c,q,mt):
    from gn import G
    O=np.load(LIB+'mane.npy'); st=max(1,int(round(5./max(q,.05)))); O=O[::st][:,::2]; rs=np.random.RandomState(1); ob=hairs('H_mane',O,(.0145*math.sqrt(st))*rs.uniform(.7,1.3,len(O)),c,mt); hc=ob.data; hc.attributes.new('rnd','FLOAT','CURVE').data.foreach_set('value',rs.rand(len(O)).astype(np.float32)); hc.attributes.new('clr','FLOAT','CURVE').data.foreach_set('value',np.load(LIB+'manelock.npy')[::st]); ln=np.linalg.norm(np.diff(O,axis=1),axis=2).sum(1); hc.attributes.new('fl','FLOAT','CURVE').data.foreach_set('value',(sm(7,11,ln)*(np.linalg.norm(O[:,-1]-O[:,0],axis=1)>6)).astype(np.float32)); ob.parent=mount('head',c)
    # wind: slow waves travel down the locks; written in the head's frame, amplitude grows toward the tips
    g=G('H_wind'); pos=g.node('GeometryNodeInputPosition'); u=g.attr('u'); t=g.sec(); x,y,z=g.sep(pos); L=g.node('GeometryNodeSplineLength',out='Length'); a=(u**1.6)*L*.055; big=(x*.10+y*.13+z*.12-t*1.15)
    d=g.vec((big+z*.21).sin()+(y*.47-t*2.3).sin()*.4,(big*1.1+x*.25+1.7).sin()*.7+(z*.52-t*2.0).sin()*.35,(big*.9+y*.22+4.).sin()*.9+(x*.43+y*.3-t*2.5).sin()*.4); Mb,SC,bi=bones(); up=Mb[184,bi['head'],:3,:3].T@(UPV*1.+D(-1,0,0)*.35); gust=g.node('ShaderNodeMapRange',{'Value':t,'From Min':GUST[0],'From Max':GUST[1],'To Min':GUST[2],'To Max':GUST[3]},interpolation_type='SMOOTHERSTEP'); lift=g.vm('SCALE',tuple(up),scale=gust*L*(u**1.5)*g.attr('fl')); g.out(g.node('GeometryNodeSetPosition',{'Geometry':g.inp,'Offset':g.vm('ADD',g.vm('SCALE',d,scale=a),lift)})); g.apply(ob); return ob
def tail(M,c,q):
    d=np.load(LIB+'tailmesh.npz'); ob=mk_mesh('H_tail',d['V'],d['F'],c,mat=M['H_tailskin']); attr(ob,'rest',d['V']/110,'FLOAT_VECTOR'); cached(ob,LIB+'tail.pc2'); return ob
def jewel(M,c,body_ob):
    """props fitted to the limbs at frame 185, then carried by one bone"""
    import bpy,props; from mathutils import Matrix
    f0=185; Mb,SC,bi=bones(); P_=body_at(f0); r=np.load(LIB+'rest.npz'); V=r['V'].astype(float); h=human(); J=h.J; pt=lambda b,x:(Mb[f0-1,bi[b],:3,:3]@x+Mb[f0-1,bi[b],:3,3])*SC
    pc=np.memmap(LIB+'body.pc2',np.float32,'r',offset=32).reshape(F1,-1,3); last={}
    def seat(ix):
        """rigid motion of a patch of skin relative to frame 185: rotation and shift per frame"""
        A=P_[ix]; ca=A.mean(0); Q=np.asarray(pc[:,ix],float); cq=Q.mean(1); U_,_,Vt=np.linalg.svd(np.einsum('fni,nj->fij',Q-cq[:,None],A-ca)); d=np.sign(np.linalg.det(U_@Vt)); U_[:,:,2]*=d[:,None]; R=U_@Vt; return R,cq-R@ca
    def carrier(name,W,ix):
        """empty with world matrix W at frame 185 that follows the skin patch"""
        R,t=seat(ix); s_=np.linalg.norm(W[:3,:3],axis=0); e=bpy.data.objects.new(name,None); c.objects.link(e); e.rotation_mode='QUATERNION'; e.scale=s_; bake(e,'location',R@W[:3,3]+t); bake(e,'rotation_quaternion',mat2quat(R@(W[:3,:3]/s_))); return e
    def put(item,ce,ax,front,sx,sy,sz,off=(0,0,0),ix=None):
        z=nrm(ax); y=-nrm(front-z*(front@z)); x=np.cross(y,z); R=np.stack([x,y,z],1); W=np.eye(4); W[:3,:3]=R*np.array([sx,sy,sz]); W[:3,3]=ce+R@np.array(off,float); obs=props.get(item,c); top=[o for o in obs if o.parent is None or o.parent not in obs]; e=carrier('H_'+item,W,last['ix'] if ix is None else ix)
        for o in top: b=o.matrix_basis.copy(); o.parent=e; o.matrix_parent_inverse=Matrix(); o.matrix_basis=b
        for o in obs: o.name='H_'+o.name
        return obs
    def ringfit(A,B,t,front,near,half=.012,mask=None,pad=1.05):
        """slice of the posed limb: centre and radii along the front and side axes"""
        d=nrm(B-A); f=nrm(front-d*(front@d)); s=np.cross(d,f); C=A+(B-A)*t; q=P_-C; m=(np.abs(q@d)<half*110)&(np.linalg.norm(q,axis=1)<near)
        if mask is not None: m&=mask
        last['ix']=np.nonzero(m)[0]; a,b=q[m]@f,q[m]@s; ce=C+f*(a.max()+a.min())/2+s*(b.max()+b.min())/2; return ce,d,(b.max()-b.min())/2*pad,(a.max()-a.min())/2*pad
    cam=lambda p:nrm(CAM[f0-1,:3]-p); X=V/float(r['H']); lf,rt=X[:,0]>0,X[:,0]<0
    for q,l,sg in(('L','l-',1),('R','r-',-1)):
        E,W=pt('lowerarm01.'+q,J[l+'elbow']),pt('wrist.'+q,J[l+'hand']); Sh=pt('upperarm01.'+q,J[l+'shoulder']); K,A=pt('lowerleg01.'+q,J[l+'knee']),pt('foot.'+q,J[l+'ankle']); side=lf if sg>0 else rt; arm=side&(np.abs(X[:,0])>.10)
        fr=nrm(cam(W)+D(.5*sg,.1,0)); ce,d,sx,sy=ringfit(W,E,.17,fr,9,mask=arm); put('P_cuff',ce,d,fr,sx,sy,3.3)
        for j_ in range(3): ce,d,sx,sy=ringfit(W,E,.305+j_*.030,fr,9,mask=arm); beads(M,c,carrier('H_wrap'+q+str(j_),np.eye(4),last['ix']),np.eye(4),1.,ce,d,fr,sx,sy,.40,j_)
        fr=nrm(cam(E)+D(.6*sg,.2,0)); ce,d,sx,sy=ringfit(E,Sh,.52,fr,10,mask=arm&(np.abs(X[:,0])>.13)); put('P_armband',ce,d,fr,sx,sy,3.6)
        fr=nrm(cam(A)); ce,d,sx,sy=ringfit(A,K,.13,fr,9,mask=side&(X[:,2]<-.1)); put('P_anklet',ce,d,fr,sx,sy,2.6)
    # belt: in the pelvis frame
    pb=lambda x:pt('spine05',x); z0=J['pelvis'][2]+.040*h.H; m=(np.abs(V[:,2]-z0)<.012*h.H)&(np.abs(X[:,0])<.14); Q=P_[m]; up=nrm(pb(v(0,0,1.))-pb(v(0,0,0.))); fr=nrm(pb(v(0,-1.,0))-pb(v(0,0,0.))); s=np.cross(up,fr); ce=Q.mean(0); a,b=(Q-ce)@fr,(Q-ce)@s; ce=ce+fr*(a.max()+a.min())/2+s*(b.max()+b.min())/2; obs=put('P_belt',ce,up,fr,(b.max()-b.min())/2*1.07,(a.max()-a.min())/2/.72*1.08,6.2,ix=np.nonzero(m)[0])
    for i,o in enumerate(obs):
        if '.hang' in o.name: ph=i*1.3; base=o.rotation_euler.copy(); bake(o,'rotation_euler',np.stack([base.x+.10*np.sin(T*1.9+ph),base.y+.12*np.sin(T*1.6+ph*1.7),0*T+base.z],1))
    # neck ornament and circlet
    n0,n1=J['neck']+v(0,.0,-.006*h.H),J['head']; A,B=pt('neck01',n0),pt('neck02',n1); fr=nrm(pt('spine01',v(0,-1,0.))-pt('spine01',v(0,0,0.))); ce,d,sx,sy=ringfit(A,B,.12,fr,9,half=.006); put('P_neck',ce,nrm(d+up*.4),fr,sx*.98,sy*.98,(sx+sy)*.42)
    hu=nrm(pt('head',v(0,-.16,1.))-pt('head',v(0,0,0.))); hf=nrm(pt('head',v(0,-1.,0))-pt('head',v(0,0,0.))); C=pt('head',J['l-eye']*v(0,1,1)+v(0,.075,.082)); q=P_-C; hm=(np.abs(q@hu)<.6)&(X[:,2]>J['neck'][2]/h.H+.05); s=np.cross(hu,hf); a,b=q[hm]@hf,q[hm]@s; ce=C+hf*(a.max()+a.min())/2+s*(b.max()+b.min())/2; put('P_circlet',ce,hu,hf,(b.max()-b.min())/2*1.05,(a.max()-a.min())/2*1.04,6.,ix=np.nonzero(hm)[0])
    # hair: gold band round the topknot, jewelled clasp in the mane, heavy ear ornaments that swing
    g=np.load(LIB+'headgear.npz'); mh=mount('head',c)
    def local(item,p,ax,front,s,name):
        z=nrm(ax); y=-nrm(front-z*(front@z)); R=np.stack([np.cross(y,z),y,z],1); e=bpy.data.objects.new(name,None); c.objects.link(e); e.parent=mh; W=np.eye(4); W[:3,:3]=R*np.array(s,float); W[:3,3]=p; e.matrix_basis=Matrix(W)
        for o in props.get(item,c):
            if o.parent is None: b=o.matrix_basis.copy(); o.parent=e; o.matrix_parent_inverse=Matrix(); o.matrix_basis=b
        return e
    local('P_anklet',g['bun']-g['ax']*1.55,g['ax'],v(-1.,-.3,0),(1.75,1.75,2.1),'H_bunband'); vw=nrm(Mb[f0-1,bi['head'],:3,:3].T@cam(pt('head',J['head']))); fl=Mb[f0-1,bi['head'],:3,:3].T@D(-.9,-.35,0); local('P_armband',g['clasp'],fl,vw,(1.45,1.45,2.0),'H_clasp')
    gold=next((m for m in bpy.data.materials if m.name.startswith('P_gold')),None)
    for sg in(1,-1):
        A=[];lobe=J['l-eye']*v(0,1,1)+v(sg*.0,.075,-.030); vv=r['V'][(X[:,2]>J['neck'][2]/h.H)&(np.abs(V[:,2]-lobe[2])<.02)&(np.abs(V[:,1]-lobe[1]-.0)<.025)]; ex=np.abs(vv[:,0]).max() if len(vv) else .09; an=np.linspace(0,2*np.pi,49)[:-1]; ring=lambda R0,z0,rr:tube(np.concatenate([np.stack([0*an,R0*np.sin(an),z0-R0*np.cos(an)],1),[[0,0,z0-R0]]]),rr,12)
        eo=props.get('P_earring',c)[0]; eo.name='H_ear%d'%sg; eo.scale=(3.3,)*3; eo.rotation_mode='XYZ'; eo.parent=mh; eo.location=v(sg*ex,lobe[1],lobe[2])*SC; bake(eo,'rotation_euler',np.stack([.16*np.sin(T*1.7+sg),.10*np.sin(T*2.1),0*T+.2*sg],1))
def thread(M,c,q):
    if not os.path.exists(LIB+'thread.pc2'): return
    d=np.load(LIB+'thread.npz'); ob=mk_mesh('H_thread',d['V'],d['F'],c,mat=M['H_thread']); attr(ob,'rest',d['V']/110,'FLOAT_VECTOR'); cached(ob,LIB+'thread.pc2')
    d=np.load(LIB+'mala.npz'); ob=mk_mesh('H_mala',d['V'],d['F'],c,mat=M['H_bead']); attr(ob,'rest',d['V'],'FLOAT_VECTOR'); cached(ob,LIB+'mala.pc2'); import bpy; g=next((m for m in bpy.data.materials if m.name.startswith('P_gold')),None); g and ob.data.materials.append(g); g and ob.data.polygons.foreach_set('material_index',d['gold'].astype(np.int32))
CH=[(1,.17),(90,.187),(120,.197),(150,.219),(185,.238),(222,.250),(270,.262),(320,.271),(400,.285),(720,.285)]   # frame, place along the visible tail: read from the clip
def chariot(c):
    """the little war chariot that runs along the tail"""
    import props
    from mathutils import Matrix
    o=props.chariot(c,lo=True); s=pchip(CH,np.arange(1,NF+1.))[:,0]-.02; L=[];Q=[]            # size and place measured at frame 222: clip 64 px wide
    for f in range(1,NF+1): p,t,u=tail_point(min(f,398),s[f-1]); L.append(p+u*.10); Q.append(np.stack([t,np.cross(u,t),u],1))
    o.rotation_mode='QUATERNION'; o.animation_data_clear(); o.scale=(1.45,)*3; bake(o,'location',gsmooth(np.array(L),.06)); bake(o,'rotation_quaternion',mat2quat(np.array(Q))); return o
def beads(M,c,mt,m,SC,ce,ax,fr,sx,sy,br,seed):
    z=nrm(ax); y=nrm(fr-z*(fr@z)); x=np.cross(y,z); a=np.linspace(0,2*np.pi,721)[:-1]; P_=ce+np.outer(np.cos(a)*(sx+br*.55),x)+np.outer(np.sin(a)*(sy+br*.55),y); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.r_[P_,P_[:1]],axis=0),axis=1))]; n=int(L[-1]/(br*1.95)); d=np.load(LIB+'mala.npz'); k=18*13; S_=d['V'][:k]; S_=S_-S_.mean(0); S_/=np.linalg.norm(S_,axis=1).mean(); F0=d['F'][:18*12]; rs=np.random.RandomState(seed); V=[];F=[]
    for i in range(n): c_=np.array([np.interp((i+.5*(seed%2))/n*L[-1],L,np.r_[P_,P_[:1]][:,j]) for j in range(3)]); Q,_=np.linalg.qr(rs.normal(size=(3,3))); V.append(c_+rs.normal(size=3)*.03+S_@Q*br*rs.uniform(.92,1.05)); F.append(F0+i*k)
    V=(np.concatenate(V)-m[:3,3]*SC)@m[:3,:3]; o=mk_mesh('H_wristbeads',V,np.concatenate(F),c,mat=M['H_bead']); attr(o,'rest',V,'FLOAT_VECTOR'); o.parent=mt
def held(M,c,q):
    """uprooted tree in the right fist: Poly Haven crown and trunk, grown roots with soil"""
    import bpy
    Mb,SC,bi=bones(); h=human(); J=h.J; n=len(Mb); g=np.mean([J['r-finger-2-2'],J['r-finger-3-2'],J['r-finger-4-2'],J['r-finger-5-2'],J['r-hand']],0); palm=(J['r-finger-3-1']+J['r-finger-4-1'])/2
    R=Mb[:,bi['wrist.R'],:3,:3]; t=Mb[:,bi['wrist.R'],:3,3]; Mf=Mb[:,bi['finger3-2.R']]; fist=((np.einsum('nij,j->ni',R,palm)+t)*.5+(np.einsum('nij,j->ni',Mf[:,:3,:3],J['r-finger-3-3'])+Mf[:,:3,3])*.5)*SC
    with bpy.data.libraries.load(R_+'lib/env_trees.blend') as (a,b): b.objects=['tree01_L0' if q>.3 else 'tree01_L1']
    me=b.objects[0].data; ob=bpy.data.objects.new('H_tree',me); c.objects.link(ob); me.materials[0]=M['H_bark']; me.materials[1]=M['H_leaf']; rs=np.random.RandomState(4); e=bpy.data.objects.new('H_treeroot',None); c.objects.link(e); S_=1.50; ob.parent=e; ob.scale=(S_*.86,S_*.86,S_); e.rotation_mode='XYZ'; nv=len(me.vertices); co=np.empty(nv*3,np.float32); me.vertices.foreach_get('co',co); co=co.reshape(-1,3); mi=np.empty(len(me.polygons),np.int32); me.polygons.foreach_get('material_index',mi); vi=np.empty(len(me.loops),np.int32); me.loops.foreach_get('vertex_index',vi); st=np.empty(len(me.polygons),np.int32); me.polygons.foreach_get('loop_start',st); lf=co[vi[st[mi==1]]]; cc=(np.percentile(lf,4,axis=0)+np.percentile(lf,96,axis=0))/2; rr=(np.percentile(lf,96,axis=0)-np.percentile(lf,4,axis=0))/2; off=v(-cc[0]*S_*.86,-cc[1]*S_*.86,-cc[2]*S_+.6); ob.location=off        # the fist closes on the trunk inside the crown, as in the clip
    for k in range(7 if q>.3 else 2): o2=ob.copy(); c.objects.link(o2); o2.name='H_tree_%d'%k; o2.rotation_euler=(.10*math.sin(k*2.),.10*math.cos(k*3.),1.7*(k+1)); o2.scale=(S_*(.98-.04*k),)*2+(S_*(1.0-.04*k),); o2.location=v(-cc[0]*o2.scale[0],-cc[1]*o2.scale[0],-cc[2]*o2.scale[2]+.6) if abs(cc[0])+abs(cc[1])<.4 else off
    f=np.concatenate([fist,np.repeat(fist[-1:],NF-n,0)]); a=sm(3.5,10.5,T); bake(e,'location',f+D(-1,.15,0)*2.4); bake(e,'rotation_euler',np.stack([.10+.10*a+.02*np.sin(T*1.3),-.10-.20*a+.03*np.sin(T*1.1+1),.6+.25*a],1))
    parts=[]
    def grow(p,d,L,r0,lev):
        k=9; x=[p]; 
        for i in range(k): d=nrm(d+rs.normal(size=3)*.30+v(0,0,-.10)); x.append(x[-1]+d*L/k)
        x=np.array(x); parts.append(tube(x,r0*(1-np.linspace(0,1,k+1))**.8+.012,6 if lev else 9))
        if lev<3:
            for _ in range((5,4,3)[lev]): i=rs.randint(2,k); grow(x[i],nrm(x[i]-x[i-1]+rs.normal(size=3)*.8+v(0,0,-.25)),L*rs.uniform(.35,.65),r0*(1-i/k)**.8*.6+.01,lev+1)
    for i in range(15): an=i*2.4; grow(v(math.cos(an)*.35,math.sin(an)*.35,.1),nrm(v(math.cos(an),math.sin(an),-rs.uniform(.25,1.6))),rs.uniform(2.6,5.2),rs.uniform(.16,.34),0)
    V,Tt,Qd=cat(*parts); ro=mk_mesh('H_roots',V,[Tt,Qd],c,mat=M['H_bark']); ro.parent=e; ro.location=off
    from world import rockmesh
    X,Fk=rockmesh(8,26,False,.22); X=X/np.abs(X).max(0)*rr*np.array([S_*.86,S_*.86,S_*.86]); co_=mk_mesh('H_crowncore',X+v(0,0,.9),Fk,c,mat=M['H_leaf']); attr(co_,'lv',np.zeros(len(X))); co_.parent=e
def cloth(M,c,q):
    if not os.path.exists(LIB+'cloth.pc2'): print('no cloth cache'); return
    d=np.load(LIB+'cloth.npz'); ob=mk_mesh('H_cloth',d['V'],d['F'],c,mat=M['H_cloth']); attr(ob,'rest',d['V']/110,'FLOAT_VECTOR'); cached(ob,LIB+'cloth.pc2'); s=ob.modifiers.new('t','SOLIDIFY'); s.thickness=.16; s.offset=0
    if q>.3: s=ob.modifiers.new('s','SUBSURF'); s.levels=0; s.render_levels=1
def calm_skin(m,k=.66):
    """at film distance the fine red/brown mottling reads as marble: pull the body colour (not the face maps) toward one olive-brown, folds and relief stay"""
    t=m.node_tree; p=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED'); s=p.inputs['Base Color']; src=s.links[0].from_socket; a=t.nodes.new('ShaderNodeAttribute'); a.attribute_name='vh_mask'; f=t.nodes.new('ShaderNodeMath'); f.operation='MULTIPLY_ADD'; f.use_clamp=True; t.links.new(a.outputs['Fac' if 'Fac' in a.outputs else 'Factor'],f.inputs[0]); f.inputs[1].default_value=-k; f.inputs[2].default_value=k
    x=t.nodes.new('ShaderNodeMix'); x.data_type='RGBA'; t.links.new(f.outputs[0],x.inputs[0]); t.links.new(src,x.inputs[6]); x.inputs[7].default_value=(.128,.066,.023,1); t.links.new(x.outputs[2],s)
def soften_rim(m,keep=.3):
    """tail fur and tuft: in the clip a plain dark band; only `keep` of the hair's edge light stays, the rest is matt"""
    t=m.node_tree; o=next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL'); h=next(n for n in t.nodes if n.type=='BSDF_HAIR_PRINCIPLED'); outs=[l.to_socket for l in h.outputs[0].links]; d=t.nodes.new('ShaderNodeBsdfDiffuse'); d.inputs[0].default_value=(.0065,.0045,.0013,1); x=t.nodes.new('ShaderNodeMixShader'); x.inputs[0].default_value=keep
    for k in outs: t.links.new(x.outputs[0],k)
    t.links.new(d.outputs[0],x.inputs[1]); t.links.new(h.outputs[0],x.inputs[2])
def materials(M):
    import bpy; from mats import mat,simple; wrap=(sys.modules.get('look3') or __import__('look')).wrap
    hz=bpy.data.node_groups.get('HAZE'); done=[]
    # skin: fur-brown, muscle fibre striation, pores, creases, veins; very little shine
    m,n=mat('H_skin'); p=n.attr('rest','Vector'); fib=n.attr('fib'); cav=n.attr('cav'); big=n.noise(p,9.,5,.6); mid=n.noise(p,46.,6,.62,.5); fine=n.noise(p,330.,4,.65); po=n.voro(p,620.); wr=n.noise(n.vm('MULTIPLY',p,(1.,1.,3.2)),85.,5,.65,1.); st=n.noise(n.vec(fib*900.,mid*2.,big*3.),1.,3,.55); ve=n.voro(n.vm('ADD',p,n.vm('SCALE',n.n('TexNoise',{'Vector':p,'Scale':30.,'Detail':2.},out=1),scale=.02)),21.,'DISTANCE_TO_EDGE'); vein=n.mr(ve,0.,.030,1.,0.)*n.mr(n.noise(p,14.),.50,.62)
    c=n.mix(n.mr(big,.32,.68),(.105,.036,.0145),(.175,.064,.026)); c=n.mix(n.mr(mid,.45,.75)*.6,c,(.235,.098,.044)); c=n.mix(n.mr(cav,-1.4,.2,.75,0.),c,(.028,.010,.004)); c=n.mix(vein*.25,c,(.06,.030,.022)); hgt=mid*.42+fine*.16+po*.10+wr*.36+n.mr(st,.3,.7)*.30+vein*.55
    n.out(n.pbsdf(c,n.mr(mid,.3,.7,.66,.50),n.bump(hgt,.55,.24),Specular_IOR_Level=.22)); M['H_skin']=m; done.append(m)
    M['H_tailskin']=simple('H_tailskin',(.030,.0135,.0060),.8,.8,1.6,.10,c2=(.010,.005,.003)); done.append(M['H_tailskin'])
    def hair(nm,root,tip,rough):
        m,n=mat(nm); u=n.attr('u'); r=n.attr('rnd'); c=n.mix(u,root,tip); c=n.mix(n.attr('hue')*.75,c,n.vm('SCALE',c,scale=.22)) if nm=='H_fur' else c; c=n.vm('SCALE',c,scale=n.mr(r,0.,1.,.55,1.45)); m_=n.t.nodes.new('ShaderNodeBsdfHairPrincipled'); m_.model='CHIANG'; m_.parametrization='COLOR'; n.link(c,m_.inputs['Color']); m_.inputs['Roughness'].default_value=rough; m_.inputs['Radial Roughness'].default_value=.45; m_.inputs['Random Roughness'].default_value=.2; n.t.links.new(m_.outputs[0],n.t.nodes.new('ShaderNodeOutputMaterial').inputs[0]); M[nm]=m; done.append(m)
    hair('H_fur',(.045,.017,.0055),(.235,.100,.032),.36); hair('H_hair',(.0060,.0030,.0016),(.026,.0115,.0050),.32); hair('H_tuft',(.009,.0038,.0017),(.038,.016,.0060),.36); soften_rim(M['H_tuft'])
    m,n=mat('H_cloth'); p=n.attr('rest','Vector'); a=n.noise(p,22.,6,.65); w1=n.sep(p); weave=(w1[2]*5200.).sin()*.5+((w1[0]+w1[1])*5200.).sin()*.5; thr=n.noise(n.vm('MULTIPLY',p,(1.,1.,.10)),420.,4); c=n.mix(n.mr(a,.3,.7),(.20,.070,.016),(.36,.145,.036)); c=n.mix(n.mr(thr,.45,.75)*.35,c,(.12,.035,.010)); b=n.bump(weave*.25+thr*.7+a*.4,.4,.12); pr=n.pbsdf(c,.82,b,Sheen_Weight=.3,Specular_IOR_Level=.15); tr=n.n('BsdfTranslucent',{'Color':c}); n.out(n.n('MixShader',{0:.28,1:pr,2:tr})); M['H_cloth']=m; done.append(m)
    m,n=mat('H_thread'); p=n.attr('rest','Vector'); a=n.noise(p,60.,5); w=(n.sep(p)[2]*2600.+n.sep(p)[0]*1900.).sin(); n.out(n.pbsdf(n.mix(n.mr(a,.3,.7),(.36,.22,.09),(.55,.40,.20)),.8,n.bump(w,.5,.08),Specular_IOR_Level=.15)); M['H_thread']=m; done.append(m)
    m,n=mat('H_bead'); p=n.attr('rest','Vector'); a=n.noise(p,.35,4); w=n.noise(p,2.6,5,.65); po=n.voro(p,4.5); c=n.mix(n.mr(a,.3,.7),(.045,.014,.006),(.120,.042,.016)); c=n.mix(n.mr(w,.35,.6,1.,0.)*.75,c,(.012,.005,.003)); n.out(n.pbsdf(c,n.mr(w,.3,.7,.60,.40),n.bump(w*.8+po*.5,.6,.10),Specular_IOR_Level=.3)); M['H_bead']=m; done.append(m)
    M['H_bark']=simple('H_bark',(.035,.024,.015),.85,.8,1.2,.10,c2=(.012,.008,.006)); done.append(M['H_bark']); m,n=mat('H_leaf'); r=n.attr('lv'); c=n.mix(r,(.003,.005,.0015),(.010,.013,.0035)); d=n.pbsdf(c,.65); tr=n.n('BsdfTranslucent',{'Color':n.vm('SCALE',c,scale=1.6)}); n.out(n.n('MixShader',{0:.35,1:d,2:tr})); M['H_leaf']=m; done.append(m)
    import skin3_v2 as skin3; M['s3_H']=skin3.body_material(M,'hanuman',unit=67.7,tilak=.85,name='s3_H'); calm_skin(M['s3_H'])
    for nd in M['s3_H'].node_tree.nodes:                                       # dry skin: sweat only as a faint sheen
        if nd.type=='BSDF_PRINCIPLED':
            for k_,x_ in(('Specular IOR Level',.17),('Coat Weight',.02)): [M['s3_H'].node_tree.links.remove(l) for l in list(nd.inputs[k_].links)]; nd.inputs[k_].default_value=x_
            k=nd.inputs['Roughness']; src=k.links[0].from_socket if k.links else None
            if src: a_=M['s3_H'].node_tree.nodes.new('ShaderNodeMath'); a_.operation='ADD'; a_.inputs[1].default_value=.17; a_.use_clamp=True; M['s3_H'].node_tree.links.new(src,a_.inputs[0]); M['s3_H'].node_tree.links.new(a_.outputs[0],k)
    import vhead_v2 as vhead; vhead.material(M,tone=(.74,.76,.70),unit=67.7,age=vhead.AGE['hanuman'],tilak=1.)
    for nd in M['vh_skin'].node_tree.nodes:
        if nd.type=='BSDF_PRINCIPLED':
            for k_,x_ in(('Specular IOR Level',.28),('Coat Weight',.03)): [M['vh_skin'].node_tree.links.remove(l) for l in list(nd.inputs[k_].links)]; nd.inputs[k_].default_value=x_
    m,n=mat('H_eye'); c=n.attr('iris','Vector'); n.out(n.pbsdf(c,.10,Coat_Weight=1.,Coat_Roughness=.03)); M['H_eye']=m; done.append(m)
    if hz:
        for m in done: wrap(m,hz,.45 if m.name in('H_leaf','H_bark') else 1.)
def eyes(M,c):
    import vhead_v2 as vhead
    h=human(); SC=bones()[1]; mt=mount('head',c); ob=vhead.add_eyes(h,c,M,SC,'H_eyes'); ob.parent=mt; return
    P_,R=vhead.brows(h); O=(P_*SC).astype(np.float32); b=hairs('H_brows',O,R[:,0]*SC*.8,c,M['H_hair']); b.data.attributes.new('rnd','FLOAT','CURVE').data.foreach_set('value',np.random.RandomState(0).rand(len(O)).astype(np.float32)); b.parent=mt
def thicker(o,k):
    """fewer, wider strands: at 100 m a strand is far thinner than a pixel"""
    a=o.data.attributes['radius']; x=np.empty(len(a.data),np.float32); a.data.foreach_get('value',x); a.data.foreach_set('value',x*k)
def lean(o,k):
    """same strands with k points each"""
    import bpy
    a=o.data; n=len(a.curves); off=np.empty(n+1,np.int32); a.curve_offset_data.foreach_get('value',off); ln=np.diff(off); ix=(off[:-1,None]+np.round(np.linspace(0,1,k)[None]*(ln-1)[:,None]).astype(int)).ravel(); b=bpy.data.hair_curves.new(a.name+'_lean'); b.add_curves([k]*n); F=dict(FLOAT='value',INT='value',FLOAT_VECTOR='vector',FLOAT2='vector',BOOLEAN='value',INT8='value'); D=dict(FLOAT=(1,np.float32),INT=(1,np.int32),FLOAT_VECTOR=(3,np.float32),FLOAT2=(2,np.float32),BOOLEAN=(1,bool),INT8=(1,np.int8))
    for t in a.attributes:
        if t.data_type not in F or t.name in('curve_type',): continue
        d,ty=D[t.data_type]; x=np.empty(len(t.data)*d,ty); t.data.foreach_get(F[t.data_type],x); x=x.reshape(-1,d); x=x[ix] if t.domain=='POINT' else x; u=b.attributes.get(t.name) or b.attributes.new(t.name,t.data_type,t.domain); u.data.foreach_set(F[t.data_type],x.ravel())
    for m in a.materials: b.materials.append(m)
    o.data=b; bpy.data.hair_curves.remove(a)
def groom(M,ob,c,q):
    """velvet, hairline curls, sideburns, beard, brows and body fur from skin3, carried by the cached skin"""
    import skin3_v2 as skin3
    h=human(); SC=bones()[1]; S=skin3.subdiv(1); wd=tuple(nrm(-Rr+v(0,0,.12))); under=np.load(LIB+'cage.npz')['under'][:13380]
    mh_=skin3.hair_material(M,'hanuman',SC,haze=.72,bright=.12); mf=skin3.hair_material(None,'hanuman',SC,name='s3_fur_hanuman',bright=1.05)
    f=skin3.fur(ob,h,'hanuman',M,density=.127*q,coll=c,S=S,unit=SC,mask=1.-under,wind=.35,wind_dir=wd); thicker(f,2.3); lean(f,5); f.name='H_fur'; f.data.materials[0]=mf
    for o in skin3.hair(ob,h,'hanuman',M,density=.10*q,coll=c,S=S,unit=SC,wind=.8,wind_dir=wd): o.name='H_hair3'; thicker(o,2.6); lean(o,8 if len(o.data.curves)>5000 else 6)
    return mh_
SMOKE=.52                                           # share of look3's smoke banks that lies between him and the lens; the rest is behind him
def before_smoke(obs):
    """in the clip hair, tree and arm are dark shapes against the smoke, not swallowed by it: his materials use a copy of the haze with thinner banks"""
    import bpy
    g=bpy.data.node_groups.get('HAZE')
    if g is None or not bpy.data.node_groups.get('SMOKEBANKS'): return
    h=bpy.data.node_groups.get('HAZE_H')
    if h is None:
        h=g.copy(); h.name='HAZE_H'; b=next((n for n in h.nodes if n.type=='GROUP' and n.node_tree and n.node_tree.name=='SMOKEBANKS'),None)
        for l in (list(b.outputs['Fac'].links) if b else ()): m=h.nodes.new('ShaderNodeMath'); m.operation='MULTIPLY'; m.inputs[1].default_value=SMOKE; to=l.to_socket; h.links.remove(l); h.links.new(b.outputs['Fac'],m.inputs[0]); h.links.new(m.outputs[0],to)
    done={}
    def conv(m):
        if m is None: return m
        if m.name not in done:
            c=m.copy() if m.name.startswith('P_') else m; done[m.name]=c
            for n in (c.node_tree.nodes if c.node_tree else ()):
                if n.type=='GROUP' and n.node_tree==g: n.node_tree=h
        return done[m.name]
    for o in obs:
        for s in o.material_slots:
            if s.material:
                m=conv(s.material)
                if m!=s.material: s.link='OBJECT'; s.material=m
def leave(obs):
    """he has walked out of the picture by frame F1: nothing of him may show up later"""
    for o in obs:
        if o.type=='EMPTY':
            if o.parent is None: s=np.array(o.scale); bake(o,'scale',np.where((np.arange(NF)<F1)[:,None],s[None],1e-5))
        elif not o.animation_data or not o.animation_data.action: keyvis(o,0.,F1/24.)
def build(M,coll,q=1.):
    """q >= .45 final (6 GB peak alone in the scene), .3-.45 slightly fewer strands, .1 quick test. Returns the body object."""
    q=1. if q>=.45 else .75 if q>=.3 else q                                       # the full version is lean enough (about 2.2 M hair points)
    before={o.name for o in coll.objects}; _E.clear(); materials(M); b=body(M,coll,q); eyes(M,coll); t=tail(M,coll,q); cloth(M,coll,q)
    for fn in(jewel,):
        fn(M,coll,b)
    thread(M,coll,q)
    held(M,coll,q); chariot(coll)
    mh_=groom(M,b,coll,max(q,.12))
    furry('H_tailfur','tailfur.npz',t,.015,coll,M['H_tuft'],max(.14*q,.08),sway=.05)
    mane(coll,q,mh_); mine=[o for o in list(coll.objects) if o.name not in before]; before_smoke([o for o in mine if not o.name.startswith('H_tail')]); leave(mine); return b
