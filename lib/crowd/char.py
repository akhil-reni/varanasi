"""Vanara warriors: four bodies from mh, fur, manes, cloth, straps, armour; posed in numpy. Rest space = mh.Human.V (facing -Y, metres)."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import sys,os; sys.path[:0]=[(LANKA+'/v3')]
from mh import *
import mh
try:
    import bpy
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
except ImportError: bpy=None                                                # pose checks run in plain python
try: import vhead_v2 as VH, skin3_v2 as S3
except Exception as _e: raise RuntimeError('crowd library needs v3/vhead_v2.py and v3/skin3_v2.py') from _e
MATS=['VC_fur','VC_tuft','VC_cloth','VC_leather','VC_metal','VC_wood','VC_eye','VC_flag','VC_bead']+['S3S_'+k for k in('black','blond','red','elder','curly')]; FUR,TUFT,CLOTH,LEATH,METAL,WOOD,EYE,FLAG,BEAD=range(9)
_o='macrodetails/universal-male-old-'; EAR={'ears/l-ear-scale-incr':.9,'ears/r-ear-scale-incr':.9,'ears/l-ear-wing-incr':.8,'ears/r-ear-wing-incr':.8,'ears/l-ear-shape-round':.6,'ears/r-ear-shape-round':.6}
COM={'arms/measure-upperarm-length-incr':1.15,'arms/measure-lowerarm-length-incr':1.35,'legs/measure-upperleg-height-decr':.45,'legs/measure-lowerleg-height-decr':.40,'*hands/?-hand-scale-incr':.75,'*feet/?-foot-scale-incr':.75,'nose/nose-width2-incr':.9,'nose/nose-scale-vert-decr':.7,'nose/nose-flaring-incr':.6,'chin/chin-width-incr':.6,'mouth/mouth-scale-horiz-incr':.7,'mouth/mouth-philtrum-volume-incr':.7,**EAR}
VAR={'black':({'macrodetails/african-male-young':.5,CAUC:.5,T_+'maxmuscle-maxweight':.72,T_+'maxmuscle-averageweight':.30,'torso/torso-scale-horiz-incr':.55,'torso/torso-muscle-dorsi-incr':1.,'torso/torso-muscle-pectoral-incr':.55,'torso/torso-vshape-incr':.5,'*arms/?-upperarm-shoulder-muscle-incr':1.,'*arms/?-upperarm-muscle-incr':.9,'*arms/?-lowerarm-muscle-incr':1.,'neck/neck-scale-horiz-incr':1.,'neck/neck-scale-depth-incr':.8,**{**COM,'arms/measure-lowerarm-length-incr':1.7}},'broad',1.0),
 'blond':({CAUC:.4,'macrodetails/caucasian-male-young':.6,T_+'averagemuscle-minweight':.55,T_+'maxmuscle-minweight':.45,'torso/torso-vshape-incr':.15,'stomach/stomach-tone-incr':1.,'torso/measure-waist-circ-decr':.4,**COM},'young',1.45),
 'red':({CAUC:1.,T_+'maxmuscle-averageweight':.95,T_+'maxmuscle-minweight':.10,'torso/torso-vshape-incr':.6,'stomach/stomach-tone-incr':.9,'torso/torso-muscle-pectoral-incr':.45,'torso/torso-muscle-dorsi-incr':.6,'*arms/?-upperarm-shoulder-muscle-incr':.75,'*arms/?-upperarm-muscle-incr':.7,'*arms/?-lowerarm-muscle-incr':.7,'*legs/?-upperleg-muscle-incr':.5,**COM},'lean',1.2),
 'elder':({'macrodetails/asian-male-old':.7,CAUC:.3,_o+'averagemuscle-maxweight':.55,T_+'averagemuscle-averageweight':.45,'stomach/stomach-pregnant-incr':.38,'stomach/stomach-tone-decr':.6,'neck/neck-double-incr':.4,'*arms/?-upperarm-shoulder-muscle-incr':.3,**COM},'old',.6),
 'curly':({CAUC:.6,'macrodetails/caucasian-male-young':.4,T_+'maxmuscle-averageweight':.80,T_+'averagemuscle-averageweight':.20,'torso/torso-vshape-incr':.45,'torso/torso-scale-horiz-incr':.25,'torso/torso-muscle-pectoral-incr':.4,'*arms/?-upperarm-shoulder-muscle-incr':.55,'*arms/?-lowerarm-muscle-incr':.6,'neck/neck-scale-horiz-incr':.5,**COM},'broad',1.0)}
KINDS=list(VAR); STY={'black':0,'blond':3,'red':1,'elder':2,'curly':4}
class Sub:
    """linear 1-to-4 split as an operator, for carrying per-vertex maps to the divided body"""
    def __init__(s,n,F): E=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]]]),1); u=np.unique(E[:,0]*n+E[:,1]); s.a,s.b,s.F=u//n,u%n,F
    def __matmul__(s,A): A=np.asarray(A,float); return np.concatenate([A,(A[s.a]+A[s.b])/2,A[s.F].mean(1)])
def headsculpt(k):
    f0=vanara_head(k)
    def f(V,s):
        V=f0(V,s); J=s.J; e=(J['l-eye']+J['r-eye'])/2; c=v(0,e[1]-.02,e[2])
        V=bump(V,c+v(0,-.03,-.055),(.040,.05,.040),v(0,-.012*k,0)); V=bump(V,c+v(.030,-.02,-.055),(.018,.04,.028),v(.007*k,-.006*k,0)); V=bump(V,c+v(.020,-.02,.026),(.026,.035,.009),v(.002,-.007*k,-.003)); return V
    return f
def quadsplit(X,F,W):
    """one linear 1-to-4 split of a quad mesh, weights interpolated"""
    n=len(X); E=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]]]),1); u,inv=np.unique(E[:,0]*n+E[:,1],return_inverse=True); a,b=u//n,u%n; m=len(F); inv=inv.reshape(4,m); X2=np.concatenate([X,(X[a]+X[b])/2,X[F].mean(1)]); W2=np.concatenate([W,(W[a]+W[b])/2,W[F].mean(1)]); e=n+inv; c=n+len(u)+np.arange(m); return X2,np.concatenate([np.stack([F[:,0],e[0],c,e[3]],1),np.stack([e[0],F[:,1],e[1],c],1),np.stack([c,e[1],F[:,2],e[2]],1),np.stack([e[3],c,e[2],F[:,3]],1)]),W2
def smoothw(W,E,it):
    n=len(W); deg=np.maximum(np.bincount(E.ravel(),minlength=n),1)[:,None]
    for _ in range(it):
        A=np.zeros_like(W)
        for j in np.nonzero(W.any(0))[0]: A[:,j]=np.bincount(E[:,0],W[E[:,1],j],n)+np.bincount(E[:,1],W[E[:,0],j],n)
        W=.5*W+.5*A/deg
    return (W/np.maximum(W.sum(1,keepdims=True),1e-6)).astype(np.float32)
def muzzle(f0,kind):
    """on top of the shared head: snout pushed forward, brow heavier, mouth corners pulled down for the grim ones"""
    a={'black':1.25,'blond':.9,'red':1.05,'elder':1.,'curly':1.15}[kind]; d={'black':-.0035,'red':-.003,'elder':-.002}.get(kind,0.)
    def f(V,h): V=f0(V,h); e=(h.J['l-eye']+h.J['r-eye'])/2; c=v(0,e[1]-.02,e[2]); V=bump(V,c+v(0,-.035,-.052),(.034,.055,.036),v(0,-.0135*a,-.001)); V=bump(V,c+v(.020,-.01,.021),(.026,.035,.010),v(0,-.004*a,-.001)); return bump(V,c+v(.026,-.03,-.070),(.012,.035,.012),v(.001,0,d)) if d else V
    return f
def tri(F): return np.concatenate([F[:,[0,1,2]],F[:,[0,2,3]]]) if F.shape[1]==4 else F
STRAP=((-1,0),(-1,.95),(-.93,1.35),(-.80,1.35),(-.74,1.),(.74,1.),(.80,1.35),(.93,1.35),(1,.95),(1,0))
TILT=math.radians(33)
class Part:
    __slots__=('V','F','W','m','cd','R','hit','full','lag','mode','b','off','E','F0','lbs','tk')
    def __init__(s,V,F,W,m,cd=None): s.V=np.asarray(V,float); s.F=[np.asarray(f,int) for f in F if len(f)]; s.W=W; s.m=m; s.hit=0.; s.full=None; s.lag=None; s.mode=s.b=s.off=s.E=s.F0=s.tk=None; s.lbs=False; s.cd=np.tile(v(0,0,1.),(len(V),1)) if cd is None else np.broadcast_to(np.asarray(cd,float),(len(V),3)).copy(); s.R=s.V.copy()
import rigfix_v11 as rigfix                                                 # frozen copy
_RIG={}
def rig(c):
    if c.kind not in _RIG: _RIG[c.kind]=rigfix.Rig(c.h)
    return _RIG[c.kind]
class PM(np.ndarray): p=None                                                  # bone matrices that remember the pose they came from
def pose(c,p): M=rig(c).pose(p)[0].view(PM); M.p=p; return M
def settle(c,frames):
    """solve a closed loop as one motion: three laps through rigfix.pose_seq, middle lap kept"""
    P=[f[0].p for f in frames]; MM=np.asarray(rig(c).pose_seq(P*3)[0])[len(P):2*len(P)]; return [(M,*f[1:]) for M,f in zip(MM,frames)]
def skinseq(c,MM):
    """posed base skins [F,13380,3] of a closed loop: run twice, second lap kept, so twist is continuous across the seam"""
    return rig(c).deform_seq(list(MM)*3)[len(MM):2*len(MM)]
def attach(c,V,k=4):
    """rigfix.Rig.bind, but what lies left of the middle holds on to the left leg only, and right to right"""
    r=rig(c); V=np.asarray(V,float); F=r.frames(r.lap(r.V,2)); ix=np.zeros((len(V),k),int); d2=np.zeros((len(V),k)); low=c.J['pelvis'][2]+.02
    for sg in(1,-1,0):
        m=np.nonzero((V[:,2]<low)&(V[:,0]*sg>.004))[0] if sg else np.nonzero(~((V[:,2]<low)&(np.abs(V[:,0])>.004)))[0]; q=np.nonzero(r.V[:,0]*sg>.0005)[0] if sg else np.arange(len(r.V)); x2=(r.V[q]**2).sum(1)
        for i in range(0,len(m),1500): j=m[i:i+1500]; D=(V[j]**2).sum(1)[:,None]+x2[None]-2*V[j]@r.V[q].T; a=np.argpartition(D,k,1)[:,:k]; ix[j]=q[a]; d2[j]=np.maximum(np.take_along_axis(D,a,1),0)
    w=1/(d2+1e-6); w/=w.sum(1,keepdims=True); return ix,w,np.einsum('vkji,vkj->vki',F[ix],V[:,None]-r.V[ix])
def place(c,p,M,X):
    """carry one part to the posed base skin X: the body itself, things seated on the skin, or things rigid with a bone"""
    if p.mode is None:
        r=p.W.max(0); p.mode='body' if p.off is not None else 'bone' if r.max()>.999 and (p.W[:,r.argmax()]>.999).all() or p.lbs else 'skin'
    if p.mode=='bone': return c.h.deform(M,p.V,p.W)
    if p.mode=='skin':
        if p.b is None: p.b=attach(c,p.V)
        Y=rig(c).follow(p.b,X)
        if p.tk is not None and p.full is not None: Y=Y-normals(Y,np.concatenate([np.concatenate([q,q[:,-1:]],1) if q.shape[1]==3 else q for q in p.full]))*p.tk[:,None]       # tucked skin keeps its own attachment and only sinks
        return Y
    Y=c.S@X; Y=lap(lap(Y,p.E,2,.5),p.E,2,-.42); return Y+normals(Y,p.F0)*p.off[:,None]
class Char:
    def __init__(s,kind):
        t,k,amp=VAR[kind]; s.head=k; s.kind=kind; s.h=h=Human(t,muzzle(VH.sculpt(k,neck=1.4),kind),amp=amp); s.idx=KINDS.index(kind); s.tone=10.*s.idx; nb=BODY.max()+1; s.nb=nb; s.BV=h.V[:nb]; s.BF=np.where(BODY[:,3:]==BODY[:,2:3],BODY,BODY); s.N=normals(s.BV,BODY); s.BW=h.W[:nb]
        T3=tri(BODY); T3=T3[(T3[:,0]!=T3[:,1])&(T3[:,1]!=T3[:,2])&(T3[:,0]!=T3[:,2])]; s.T3=T3; s.bvh=bpy and BVHTree.FromPolygons([tuple(x) for x in s.BV],[tuple(map(int,f)) for f in T3]); s.J=h.J; s.ground=h.V[:nb,2].min()
        J=s.J; e=(J['l-eye']+J['r-eye'])/2; s.eye=e; s.hc=v(0,e[1]+.085,e[2]+.02)
        # fur density: 0 bare .. 1 full
        V=s.BV; f=np.ones(nb); face=np.exp(-(((V-v(0,e[1]-.04,e[2]-.035))/v(.058,.075,.075))**2).sum(1)**2); f=np.minimum(f,1-1.15*face); ear=(np.abs(V[:,0])>.070)&(V[:,2]>e[2]-.06)&(V[:,2]<e[2]+.06); f[ear]*=.25
        for q in 'LR':
            w=sum(s.BW[:,i] for i,n in enumerate(h.names) if n.endswith('.'+q) and ('finger' in n or 'metac' in n or 'wrist' in n)); f*=1-.8*w; w=sum(s.BW[:,i] for i,n in enumerate(h.names) if n.endswith('.'+q) and ('toe' in n or n[:4]=='foot')); f*=1-.75*w
        fr=np.exp(-((V[:,0]/.12)**2+((V[:,2]-.27)/.26)**2))*(s.N[:,1]<-.2); f*=1-.42*fr; s.f=np.clip(f,0,1)
        if VH: m_,g_=VH.facemask(h); hw=sum(s.BW[:,i] for i,n in enumerate(h.names) if n in('head','jaw')); s.f=np.clip(S3.coverage(kind)*(1-hw)+(1-np.clip(m_,0,1))*hw,0,1); s.vg=(hw,g_)
        # groom direction from skin weights
        G=np.zeros((len(h.names),3))
        for i,n in enumerate(h.names):
            q='l-' if n.endswith('.L') else 'r-'
            if 'upperarm' in n: G[i]=nrm(J[q+'elbow']-J[q+'shoulder'])
            elif 'lowerarm' in n: G[i]=nrm(J[q+'hand']-J[q+'elbow'])
            elif any(a in n for a in('wrist','finger','metac')): G[i]=nrm(J[q+'finger-3-1']-J[q+'hand'])
            elif 'upperleg' in n: G[i]=nrm(J[q+'knee']-J[q+'upper-leg'])
            elif 'lowerleg' in n: G[i]=nrm(J[q+'ankle']-J[q+'knee'])
            elif 'foot' in n or 'toe' in n: G[i]=v(0,-1,-.3)
            elif n in('head','jaw'): G[i]=v(0,1,-.35)
            else: G[i]=v(0,.15,-1)
        s.G=S3.flow(h); s.parts=[]
        A,B,C_=(s.BV[T3[:,i]] for i in range(3)); s.ar=np.linalg.norm(np.cross(B-A,C_-A),axis=1)/2
    # ---------------------------------------------------------------- binding helpers
    def bind(s,X,off=False):
        W=np.zeros((len(X),s.BW.shape[1]),np.float32); P=np.zeros((len(X),3))
        for i,x in enumerate(np.asarray(X,float)):
            c,n,fi,d=s.bvh.find_nearest(Vector(x)); t=s.T3[fi]; dd=1/(np.linalg.norm(s.BV[t]-np.array(c),axis=1)+1e-5); W[i]=(dd/dd.sum())@s.BW[t]; P[i]=c
        return (W,P) if off else W
    def rigid(s,n,b): W=np.zeros((n,s.BW.shape[1]),np.float32); W[:,s.h.bi[b]]=1; return W
    def add(s,V,F,m,W=None,cd=None): s.parts.append(Part(V,F,s.bind(V) if W is None else W,m,cd)); return s.parts[-1]
    def ring(s,c,ax,ref,n=20,rmax=.4):
        """points and normals where rays from c, perpendicular to ax, leave the skin"""
        ax=nrm(ax); u=nrm(ref-ax*np.dot(ref,ax)); w=np.cross(ax,u); P=[];D_=[]
        for a in np.linspace(0,2*np.pi,n,endpoint=False):
            d=u*math.cos(a)+w*math.sin(a); h=s.bvh.ray_cast(Vector(c),Vector(d),rmax); P.append(np.array(h[0]) if h[0] else c+d*.1); D_.append(d)
        P=np.array(P); D_=np.array(D_); r=np.linalg.norm(P-c,axis=1); r=np.maximum(r,(np.roll(r,1)+np.roll(r,-1))/2); return c+D_*r[:,None],D_
    def band(s,c,ax,ref,w,th,m,n=20,prof=((-1,.0),(-1,1.),(0,1.35),(1,1.),(1,.0)),cd=None,W=None):
        """band of half width w and thickness th lying on the skin around c"""
        ax=nrm(ax); L=[]
        for (z,o) in prof: P,D_=s.ring(c+ax*z*w,ax,ref,n); L.append(P+D_*(o*th+.001))
        k=len(prof); V=np.concatenate(L); i=np.arange(k-1)[:,None]*n; j=np.arange(n); F=np.stack([i+j,i+(j+1)%n,i+n+(j+1)%n,i+n+j],-1).reshape(-1,4); return s.add(V,[F],m,W,cd)
    # ---------------------------------------------------------------- body levels
    def body(s,V=None,F=None,W=None,f=None):
        hero=False
        if V is None:
            s.S=Sub(len(s.BV),s.BF); hero=True; V,F,W=quadsplit(s.BV,s.BF,np.concatenate([s.BW,s.f[:,None].astype(np.float32)],1)); F=F[np.array([len(set(q))>2 for q in F.tolist()])]; f=W[:,-1]; W=W[:,:-1]; E=edgesof(F); V=lap(V,E,2,.5); V=lap(V,E,2,-.42); off=S3.detail(s.h,s.kind,s.S); V=V+normals(V,F)*off[:,None]; F0=F; E0=E; W=np.asarray(lap(W,E,2,.5),np.float32) if W.shape[1]==3 else smoothw(W,E,2)
        zw=s.J['pelvis'][2]+.06; zl=s.J['l-knee'][2]+.13; N=normals(V,np.concatenate([F,F[:,-1:]],1) if F.shape[1]==3 else F); arm=sum(W[:,i] for i,n in enumerate(s.h.names) if 'arm' in n or n[:4] in('wris','fing','meta')); k=sm(zl,zl+.05,V[:,2])*sm(zw+.01,zw-.03,V[:,2])*(arm<.05); V=V-N*(.016*k)[:,None]      # tuck the skin in under the wrap
        s.parts.append(Part(V,[F],W,BEAD+1+s.idx if hero else FUR,np.stack([f,0*f,1+0*f+s.tone],1)))
        if hero: q=s.parts[-1]; q.off=off-.016*k; q.E=E0; q.F0=F0
    def eyes(s,n=22,m=26):
        if VH: V,F,at=VH.eyes(s.h,n,m); s.add(V,[F],EYE,s.rigid(len(V),'head'),cd=np.stack([at['th'],0*at['th'],1+0*at['th']],1)); return
        for q in 'lr': F=faces(f'helper-{q}-eye'); i,inv=np.unique(F,return_inverse=True); s.add(s.h.V[i],[inv.reshape(F.shape)],EYE,s.rigid(len(i),'head'),cd=(.8,0,1))
    def brows(s,rs):
        if not VH: return
        P,R=VH.brows(s.h,260); C=P[:,[0,2,5]]; s.strips(C,s.rigid(len(C),'head'),np.full(len(C),.0011),np.full(len(C),.6))
    def decimate(s,ratio):
        o=mk_mesh('_d',s.BV,[s.T3]); g=o.vertex_groups.new(name='k'); hw=np.clip(s.BW[:,s.h.bi['head']]+s.BW[:,s.h.bi['jaw']],0,1)*(s.BV[:,1]<s.hc[1]); [g.add(np.nonzero(np.round((1-hw)*4)==q)[0].tolist(),max(q/4,.02),'REPLACE') for q in range(5)]; m=o.modifiers.new('d','DECIMATE'); m.ratio=ratio; best=None
        for fac in(0,.02,.05,.1,.2,.4,.8,1.6,3.):                             # strongest face protection that still leaves two thirds of the mesh to the body
            m.vertex_group='k' if fac else ''; m.vertex_group_factor=max(fac,.001); o.update_tag(); e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); V=np.empty(len(e.vertices)*3,np.float32); e.vertices.foreach_get('co',V); V=V.reshape(-1,3).astype(float); F=np.empty(len(e.polygons)*3,np.int32); e.polygons.foreach_get('vertices',F); fr=(V[:,2]>s.eye[2]-.12).mean()
            if best is None or fr<.34: best=(V,F.reshape(-1,3),fr,fac)
        V,F,fr,fac=best; bpy.data.objects.remove(o,do_unlink=True); assert fr<.62,'decimated body starved: %.2f of the vertices are in the head'%fr
        log_=(V[:,2]>s.eye[2]-.12).sum(); print('  decimated to',len(V),'verts,',int(log_),'in the head, factor',fac)
        W,P=s.bind(V,True); f=np.array([s.f[s.T3[s.bvh.find_nearest(Vector(x))[2]]].mean() for x in V]); s.body(V,F,W,f); return V,F,W
    def sample(s,n,rs,dens=None):
        p=s.ar*(s.f[s.T3].mean(1) if dens is None else dens[s.T3].mean(1)); i=rs.choice(len(p),n,p=p/p.sum()); a,b=rs.rand(n),rs.rand(n); k=a+b>1; a[k],b[k]=1-a[k],1-b[k]; w=np.stack([1-a-b,a,b],1); t=s.T3[i]; g=lambda A:np.einsum('nk,nkj->nj',w,A[t]); return g(s.BV),nrm(g(s.N)),g(s.BW),nrm(g(s.G)),(w*s.f[t]).sum(1)
    def field(s,style):
        """scalp mask, and the point hair is combed toward"""
        e=s.eye; V=s.BV; hc=s.hc; h=s.h; hd=np.clip(s.BW[:,h.bi['head']]+s.BW[:,h.bi['neck03']]+s.BW[:,h.bi['neck02']],0,1); y,z=V[:,1]-e[1],V[:,2]-e[2]; ax=np.abs(V[:,0])
        line=y-(.020+.25*np.clip(.075-z,0,.2)*(ax>.03)-.06*np.clip(z-.055,0,.1)/.1); scalp=hd*sm(-.004,.012,line)*(z>-.10)*((z>.055)|(y>.045)); ear=(ax>.062)&(np.abs(z+.012)<.045)&(y<.115)&(y>.02); scalp=np.where(ear,0,scalp)
        burn=hd*(ax>.045)*(y>-.005)*(y<.050)*(z<.02)*(z>-.11)*(~ear); beard=hd*(z<-.068)*(z>-.125)*(y<.045)*(ax<.055); return np.clip(scalp,0,1),burn,beard
    def lay(s,P,W,ln,flow,k,rise,rs,clump=.030):
        """grow strands from P that follow flow(x,t) but stay just above the skin: combed, not radial"""
        n=len(P); q=np.round(P/clump); h=np.abs(np.sin(q@v(12.9898,78.233,37.719))*43758.5453)%1; cl=np.stack([np.sin(h*50),np.sin(h*91),np.sin(h*133)],1)*.26; x=P.copy(); C=[P.copy()]
        for j in range(1,k+1):
            t=j/k; d=nrm(nrm(flow(x,t))+cl*(.4+t)+rs.normal(0,.05,P.shape)); x=x+d*(ln/k)[:,None]
            for i in range(n):
                c,nn,fi,dd=s.bvh.find_nearest(Vector(x[i])); c=np.array(c); nn=np.array(nn); o=(x[i]-c)@nn; m=rise*(.35+.65*t)*(.6+.8*h[i])
                if o<m: x[i]=x[i]+nn*(m-o)
            C.append(x.copy())
        return np.stack(C,1),h
    def strips(s,C,W,wd,tone,tip=.12):
        n,m,_=C.shape; k=m-1; T_=np.gradient(C,axis=1); c0=np.array([0,s.eye[1]+.09,s.eye[2]]); o=C-c0; S=nrm(np.cross(T_,o)+1e-9); t=np.linspace(0,1,m); w=(wd[:,None]*np.interp(t,[0,.25,.7,1],[.75,1.,.7,tip]))[...,None]; Vv=np.stack([C-S*w,C+S*w],2).reshape(-1,3); b=np.arange(n)[:,None]*2*m; F=np.concatenate([b+[2*j,2*j+1,2*j+3,2*j+2] for j in range(k)]); cd=np.stack([np.ones(n*2*m),np.tile(np.repeat(t,2),n),np.repeat(tone,2*m)+s.tone+100],1); s.parts.append(Part(Vv,[F],np.repeat(W,2*m,0),TUFT,cd)); s.parts[-1].lag=np.tile(np.repeat(t**1.4,2),n)*np.repeat(np.clip(np.linalg.norm(np.diff(C,axis=1),axis=2).sum(1)/.16,0,1.6),2*m)
    def fuzz(s,n,rs,L=.026,wd=.0013):
        """mid level pelt: single fine hairs on forearms, shoulders, back and shins, only there to catch the backlight along the outline"""
        P,N,W,G,f=s.sample(n,rs,np.clip(s.f,0,1)**1.3*(1-sum(s.BW[:,s.h.bi[b]] for b in('head','jaw')))+1e-9); G=nrm(G-N*(G*N).sum(1,keepdims=True)+rs.normal(0,.22,P.shape)); S=nrm(np.cross(N,G)+rs.normal(0,.3,P.shape)); l=(L*rs.uniform(.5,1.5,n)*(.5+.5*f))[:,None]; V=np.stack([P-N*.001-S*wd,P-N*.001+S*wd,P+G*l*.85+N*l*rs.uniform(.25,.75,(n,1))],1).reshape(-1,3); s.parts.append(Part(V,[np.arange(3*n).reshape(-1,3)],np.repeat(W,3,0),TUFT,np.stack([np.ones(3*n),np.tile([0,0,1.],n),np.repeat(rs.uniform(.8,1.5,n),3)+s.tone],1)))
    def cap(s,off,lo=.35,V=None,F=None,W=None):
        """solid under-layer of hair so the scalp never shows through"""
        sc,bu,be=s.field(0); m=(sc>lo); F=s.T3[m[s.T3].all(1)]; i,inv=np.unique(F,return_inverse=True); s.parts.append(Part(s.BV[i]+s.N[i]*off,[inv.reshape(-1,3)],s.BW[i],TUFT,(1,.25,.8+s.tone+100)))
    def hair(s,lv,rs,style):
        """0 swept back, 1 topknot, 2 long white-bearded elder, 3 short cropped"""
        n,k,w={2:(1500,8,.0034),1:(330,5,.0085),0:(44,3,.026)}[lv]; n=int(n*(1.35 if style==4 else 1)); k+=2*(style==4 and lv>0); sc,bu,be=s.field(style); hc=s.hc; L={0:.120,1:.150,2:.120,3:.105,4:.300}[style]; knot=v(0,hc[1]+.050,s.eye[2]+.135)
        P,N,W,_,f=s.sample(n,rs,sc+1e-9); P=P+N*.003
        if style==1: flow=lambda x,t:(knot-x)*4+v(0,.2,.1); ln=np.linalg.norm(knot-P,axis=1)*1.02
        else: flow=lambda x,t:v(0,1.,-.10-1.35*t)+np.stack([.25*np.sign(x[:,0])*(np.abs(x[:,0])>.03)*(1-t),0*t*x[:,0],0*x[:,0]],1)-np.stack([0*x[:,0],np.clip(x[:,1]-hc[1]-.10,0,.2)*9,np.clip(x[:,1]-hc[1]-.06,0,.2)*9],1); ln=L*rs.choice([.55,.8,1.,1.3],n)*rs.uniform(.8,1.2,n)
        s.cap(.005 if lv else .016,.80 if lv else .5); C,h=s.lay(P,W,ln,flow,k,.011 if style not in(0,3) else .006,rs)
        if style==4: t_=np.linspace(0,1,k+1)[None,:]; C=C+np.stack([np.sin(t_*17+h[:,None]*40),np.cos(t_*15+h[:,None]*70),0*t_*h[:,None]],2)*(.010*np.sqrt(t_))[...,None]
        s.strips(C,W,w*rs.uniform(.7,1.3,n),.65+.7*h)
        if style==1:                                                         # wound knot, cord and loose tail
            m=max(8,{2:46,1:16,0:5}[lv]); a=rs.uniform(0,6.28,m); C=[]
            t=np.linspace(0,1,6)
            for i in range(m): u=rs.uniform(-.5,.5); r=.034*math.sqrt(1-u*u*1.6); th=a[i]+t*2.4; C.append(np.stack([knot[0]+np.cos(th)*r,knot[1]+np.sin(th)*r*.9,knot[2]+.012+u*.055+.010*np.sin(t*3.1)],1))
            for i in range(m//2): d=v(rs.normal(0,.35),.8,.25); C.append(knot+v(0,.01,.02)+np.stack([d[0]*t*.09,.10*t*d[1],.05*np.sin(t*2.6)-.075*t*t],1))
            C=np.array(C); s.strips(C,s.rigid(len(C),'head'),np.full(len(C),{2:.0075,1:.013,0:.022}[lv]),rs.uniform(.6,1.2,len(C))); V,F=tube(np.stack([knot+v(0,0,z) for z in(-.035,-.012,.012,.036)]),np.array([.020,.032,.032,.016]),8); s.add(V,F,TUFT,s.rigid(len(V),'head'),cd=(1,.3,.7+s.tone+100)); 
            if lv: V,F=tube(np.stack([knot+v(0,0,z) for z in(-.034,-.024)]),.0275,10); s.add(V,F,CLOTH,s.rigid(len(V),'head'),cd=(0,.3,1))
        if lv:
            n2={2:420,1:190}[lv]; P,N,W,_,f=s.sample(n2,rs,bu+1e-9); C,h=s.lay(P,W,rs.uniform(.022,.070,n2),lambda x,t:v(0,.75,-1.)+np.stack([.45*np.sign(x[:,0]),0*x[:,0],0*x[:,0]],1),max(3,k-3),.006,rs); s.strips(C,W,np.full(n2,w*.9),.6+.6*h)
            bl={0:.034,1:.036,2:.070,3:.012,4:.052}[style]; n3={2:700,1:120}[lv]; P,N,W,_,f=s.sample(n3,rs,be+1e-9); C,h=s.lay(P,W,bl*rs.uniform(.6,1.2,n3),lambda x,t:v(0,-.25+.45*t,-1.)-np.stack([x[:,0]*7*t,0*x[:,0],0*x[:,0]],1),max(3,k-3),.004,rs); s.strips(C,W,np.full(n3,w*.85),.6+.6*h)
    def strands(s,n,rs,L=.026):
        """hero pelt: dense short hairs combed along the limb. (points [n,k,3], weights, cd)"""
        k=4; P,N,W,G,f=s.sample(n,rs); l=L*rs.uniform(.55,1.45,n)*(.45+.55*f); T_=nrm(G-N*(G*N).sum(1,keepdims=True)+rs.normal(0,.10,P.shape)); t=np.linspace(0,1,k); C=[P-N*.001+T_*(l*x)[:,None]+N*(l*(.62*x-.30*x*x))[:,None] for x in t]; return np.stack(C,1),W,np.stack([np.ones(n),rs.uniform(.65,1.35,n)+s.tone],1)
    # ---------------------------------------------------------------- dress
    def cloth(s,style,rs,lv=1):
        """short wrapped dhoti: fitted cage, finely divided, pleats running from the front knot round each thigh; rolled waist, sash with loose ends, pleated apron"""
        h=s.h; J=s.J; zw=J['pelvis'][2]+.070; F=faces('helper-tights'); V=h.V; zc=V[F][:,:,2].mean(1); ln=rs.uniform(.09,.155); lo=J['l-knee'][2]+ln; F=F[(zc<zw)&(zc>lo)&(np.abs(V[F][:,:,0].mean(1))<.33)]; i,inv=np.unique(F,return_inverse=True); X=V[i].copy(); F=inv.reshape(F.shape); W=h.W[i]
        for _ in range(2 if lv>1 else 1): X,F,W=quadsplit(X,F,W)
        P=np.zeros_like(X); Nn=np.zeros_like(X)
        for j,x in enumerate(X): c,nn,_f,_d=s.bvh.find_nearest(Vector(x)); P[j]=c; Nn[j]=nn
        E=edgesof(F); P=lap(P+Nn*.012,E,6); Nn=nrm(lap(Nn,E,8)); low=np.clip((zw-X[:,2])/(zw-lo),0,1); sd=np.where(X[:,0]>=0,1.,-1.); cx=sd*J['l-upper-leg'][0]*1.05; a=np.arctan2(X[:,0]*sd-np.abs(cx),-(X[:,1]-J['l-upper-leg'][1])); fz=a*7.0+X[:,2]*21*(1+.5*np.sin(a))+rs.uniform(0,6); pl=(1-np.abs(np.sin(fz)))**1.0; pl=lap(np.repeat(pl[:,None],3,1),edgesof(F),1)[:,0]; pl2=np.sin(fz*2.1+1.7)*.5+.5; amp=.0035+.0125*low**.8; out_=nrm(np.stack([X[:,0]-cx*low,X[:,1]-J['l-upper-leg'][1],0*X[:,0]],1)+Nn*.7)
        out_=nrm(lap(out_,E,6)); X=P+out_*(.004+.016*low+amp*(pl*.62+pl2*.30))[:,None]; X=lap(X,E,1); X[:,2]-=.012*low*np.sin(a*2+1); s.parts.append(Part(X,[F],W,CLOTH,np.stack([0*low,.15+.85*low,.75+.45*pl],1))); s.parts[-1].hit=.008; s.parts[-1].R=X.copy(); b=s.parts[0]; cov=(b.R[:,2]<zw-.035)&(b.R[:,2]>lo+.055)&(sum(b.W[:,i] for i,n in enumerate(h.names) if 'arm' in n or n[:4] in('wris','fing','meta'))<.05); b.full=[f.copy() for f in b.F]; s.cov=cov; s.near=(b.R[:,2]<zw-.065)&(b.R[:,2]>lo+.015)&(sum(b.W[:,i] for i,n in enumerate(h.names) if 'arm' in n or n[:4] in('wris','fing','meta'))<.05); b.F=[f[~cov[f].all(1)] for f in b.F]                     # skin fully under the wrap is removed
        # rolled waist and sash: three twisted strands
        P,D_=s.ring(v(0,0,zw-.012),v(0,-.05,1),v(0,-1,0),24)
        for r in range(3 if lv>1 else 2): th=np.linspace(0,2*np.pi,25)[:-1]; Q=P+D_*(.017+.007*np.cos(th*5+r*2.09))[:,None]+v(0,0,1)*(.013*np.sin(th*5+r*2.09)-.004)[:,None]; m=6 if lv<2 else 8; Vt=np.concatenate([Q[j]+.0125*(np.cos(b_)*D_[j]+v(0,0,1)*np.sin(b_)*1.25)[None] for j in range(24) for b_ in np.linspace(0,2*np.pi,m,endpoint=False)]); jj=np.arange(24)[:,None]*m; kk=np.arange(m); s.add(Vt,[np.stack([jj+kk,(jj+m)%(24*m)+kk,(jj+m)%(24*m)+(kk+1)%m,jj+(kk+1)%m],-1).reshape(-1,4)],CLOTH,cd=(0,.12,.55 if r==1 else .9))
        def panel(b,sg,L,w0,npl,off,x0=0.,ny=9):
            nx=npl*2+1; y=np.linspace(0,1,ny); x=np.linspace(-1,1,nx); yy,xx=np.meshgrid(y,x,indexing='ij'); zz=np.where(np.arange(nx)%2,1.,-1.)[None]*(.3+.7*yy); Q=np.stack([b[0]+x0+xx*w0*(.62+.48*yy)+.010*np.sin(yy*4+x0*30),b[1]-sg*(off+.010*zz+.020*yy+.012*np.sin(yy*3)),b[2]-yy*L*(1-.10*np.abs(xx))],-1).reshape(-1,3); i=(np.arange(ny-1)[:,None]*nx+np.arange(nx-1)).ravel(); yl=yy.ravel(); W=np.zeros((len(Q),s.BW.shape[1]),np.float32); W[:,h.bi['root']]=1-.42*yl; sx=np.clip(Q[:,0]/.12+.5,0,1); W[:,h.bi['upperleg02.L']]=.42*yl*sx; W[:,h.bi['upperleg02.R']]=.42*yl*(1-sx); s.parts.append(Part(Q,[np.stack([i,i+1,i+nx+1,i+nx],1)],W,CLOTH,np.stack([0*yl,yl,(.95+.22*zz).ravel()],1))); s.parts[-1].lbs=True; s.parts[-1].hit=.013; s.parts[-1].lag=1.1*yl
        panel(P[0],1,rs.uniform(.30,.40),.052,4,.030); panel(P[0],1,.24,.020,1,.046,.055); panel(P[0],1,.17,.018,1,.050,.085)
        V,F_=tube(np.stack([P[0]+v(.05,-.030,z) for z in(.018,0,-.018)]),np.array([.010,.022,.010]),8); s.add(V,F_,CLOTH,s.rigid(len(V),'root'),cd=(0,.2,.8))
    def beads(s,P,W,r,lv,cd=(0,.5,1.)):
        """one bead per point, each rigid with the skin under it"""
        a,b=(8,6) if lv>1 else (5,4); th=np.linspace(.25,np.pi-.25,b); V0=np.concatenate([np.stack([np.sin(t)*np.cos(u:=np.arange(a)*2*np.pi/a),np.sin(t)*np.sin(u),0*u+np.cos(t)],1) for t in th]); i=np.arange(b-1)[:,None]*a; j=np.arange(a); Q=np.stack([i+j,i+a+j,i+a+(j+1)%a,i+(j+1)%a],-1).reshape(-1,4); n=len(P); m=len(V0); rr=np.broadcast_to(np.asarray(r,float),(n,)); V=(P[:,None]+V0[None]*rr[:,None,None]).reshape(-1,3); F=(Q[None]+np.arange(n)[:,None,None]*m).reshape(-1,4); s.parts.append(Part(V,[F],np.repeat(W,m,0),BEAD,cd))
    def mala(s,rs,lv,drop,r,wd=.105):
        """rudraksha string: round the nape, over the collar bones, hanging in a U on the chest"""
        J=s.J; zn=J['neck'][2]-.012; f=np.linspace(-np.pi,np.pi,181)[:-1]; z=zn-drop*((1+np.cos(f))/2)**1.5-.035*np.sin(np.abs(f))*(np.abs(f)<2.2); G=np.stack([wd*np.sin(f)*(1-.25*np.cos(f/2)**2*(drop>.2)),-.21*np.cos(f)+.01,z],1); P=[]
        for x in G:
            for _ in range(3): c,n,fi,d=s.bvh.find_nearest(Vector(x)); q=np.array(c)+np.array(n)*r*1.02; x=v(x[0],q[1],x[2]) if abs(n[2])<.75 else v(x[0],x[1],q[2])
            P.append(q)
        P=np.array(P); P=(np.roll(P,1,0)+P*2+np.roll(P,-1,0))/4; l=np.r_[0,np.cumsum(np.linalg.norm(np.roll(P,-1,0)-P,axis=1))]; n=int(l[-1]/(2.02*r)); t=np.linspace(0,l[-1],n+1)[:-1]; C=np.stack([np.interp(t,l,np.r_[P[:,k],P[0,k]]) for k in range(3)],1); s.beads(C,s.bind(C),r*rs.uniform(.88,1.08,n),lv,(0,.5,rs.uniform(.7,1.3))); s.parts[-1].lag=np.repeat(np.clip((C[:,2].max()-C[:,2])/.30,0,1)**1.5*(C[:,1]<0)*.9,len(s.parts[-1].V)//n)
        if drop>.2: b=C[np.argmin(C[:,2])]; V=[b+v(0,-.004,-.018)]; s.beads(np.array(V),s.bind(V),r*1.7,lv,(0,.5,1.5))
    def wristbeads(s,q,rs,lv,rows=3,r=.0072):
        a,b=s.J[q+'-elbow'],s.J[q+'-hand']; ax=b-a; k=np.linalg.norm(ax)
        for i in range(rows): P,D_=s.ring(a+ax*(.86-i*1.9*r/k),ax,v(0,-1,0),24); per=np.linalg.norm(np.roll(P,-1,0)-P,axis=1).sum(); P,D_=s.ring(a+ax*(.86-i*1.9*r/k),ax,v(.1*i,-1,.1*i),max(8,int(per/(2.05*r)))); P=P+D_*r*.85; s.beads(P,s.bind(P),r,lv,(0,.5,.8))
    def earrings(s,rs,lv,bell=False):
        m=np.asarray(VH.earmask())[:s.nb]
        for sg,q in((1,'L'),(-1,'R')):
            i=np.nonzero((m>.5)&(s.BV[:,0]*sg>0))[0]
            if not len(i): continue
            e=s.BV[i[np.argsort(s.BV[i,2])[:4]]].mean(0)+v(sg*.003,0,.004); n=20 if lv>1 else 9; t=np.linspace(0,2*np.pi,n); r=.0085 if bell else .0165; V,F=tube(e+np.stack([.15*sg*r*np.cos(t),r*np.sin(t),-r+r*np.cos(t)],1),.0012 if bell else .0020,6 if lv>1 else 4,cap=False); s.add(V,F,METAL,s.rigid(len(V),'head'))
            if bell: V,F=tube(np.stack([e+v(0,0,-.0165-z) for z in(0,.003,.010,.017,.0185)]),np.array([.002,.006,.0085,.0125,.0125]),12 if lv>1 else 6); s.add(V,F,METAL,s.rigid(len(V),'head'))
    def straps(s,rs,both=False):
        J=s.J; c=v(0,.01,J['spine-2'][2]+.07)
        for sg in ((1,-1) if both else (1,)): s.band(c,v(sg*.72,0,.69),v(0,-1,0),.022,.0042,LEATH,30,prof=STRAP)
    def armour(s,rs,lv,band=False,kit=False):
        J=s.J
        if not kit: s.band(v(0,.0,J['pelvis'][2]+.112),v(0,-.05,1),v(0,-1,0),.018,.0045,LEATH,26,prof=STRAP); P,D_=s.ring(v(0,0,J['pelvis'][2]+.112),v(0,0,1),v(0,-1,0),8); V,F=tube(np.stack([P[0]+v(0,y,0) for y in(-.006,-.016,-.020)]),np.array([.027,.024,.012]),12); s.add(V,F,METAL,s.rigid(len(V),'spine05'))
        for q in 'lr':
            a,b=J[q+'-elbow'],J[q+'-hand']; ax=b-a
            if kit: pass
            elif lv>0:
                s.band(a+ax*.62,ax,v(0,-1,0),.062,.0042,LEATH,18,prof=((-1,0),(-1,1.3),(-.93,1.3),(-.90,1.),(-.33,1.1),(.33,1.05),(.90,1.),(.93,1.3),(1,1.3),(1,0)))
                for z in(.40,.84): s.band(a+ax*z,ax,v(0,-1,0),.0075,.010,METAL,14)
            else: s.band(a+ax*.80,ax,v(0,-1,0),.022,.005,LEATH,12)
            if lv>1: a,b=J[q+'-shoulder'],J[q+'-elbow']; s.band(a+(b-a)*.62,b-a,v(0,-1,0),.011,.006,METAL,14)
            if lv>0 and q=='l': a,b=J['l-knee'],J['l-ankle']; s.band(a+(b-a)*.90,b-a,v(0,-1,0),.010,.007,METAL,12)
        if lv>2: s.cuirass()
        if band: s.band(v(0,s.hc[1]-.012,s.eye[2]+.050),v(0,.24,1),v(0,-1,0),.0105,.010,CLOTH if lv<2 else METAL,20,W=None,cd=(0,.2,.8))
    def refit(s,V,F,m):
        """piece modelled in the rest space of mh.vanara(): carried to this body by matching skin points"""
        global _RV
        if '_RV' not in globals(): h=mh.vanara(); X=h.V[:s.nb]; _RV=(X,BVHTree.FromPolygons([tuple(x) for x in X],[tuple(map(int,f)) for f in s.T3]))
        X,bv=_RV; Q=np.zeros_like(V,dtype=float); W=np.zeros((len(V),s.BW.shape[1]),np.float32)
        for i,x in enumerate(np.asarray(V,float)): c,n,fi,d=bv.find_nearest(Vector(x)); t=s.T3[fi]; dd=1/(np.linalg.norm(X[t]-np.array(c),axis=1)+1e-4); dd/=dd.sum(); Q[i]=x-dd@X[t]+dd@s.BV[t]; W[i]=dd@s.BW[t]
        E=np.concatenate([edgesof(f if f.shape[1]==4 else np.concatenate([f,f[:,-1:]],1)) for f in F]); W=smoothw(W,E,6); D0=lap(Q-V,E,12); s.parts.append(Part(V+D0,F,W,m,(0,.3,1.)))
    def patch(s,mask,off,m,cd=None,rim=.006):
        F=s.T3[mask[s.T3].all(1)]; i,inv=np.unique(F,return_inverse=True); F=inv.reshape(-1,3); X=s.BV[i]+s.N[i]*off; n=len(i); E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); k=np.sort(E,1); u,ix,ct=np.unique(k[:,0]*n+k[:,1],return_index=True,return_counts=True); B=E[ix[ct==1]]; X2=s.BV[i]+s.N[i]*.002; V=np.concatenate([X,X2]); s.parts.append(Part(V,[F,np.stack([B[:,1],B[:,0],B[:,0]+n,B[:,1]+n],1)],np.concatenate([s.BW[i]]*2),m,cd))
    def cuirass(s):
        V=s.BV; J=s.J; z=V[:,2]; tw=1-sum(s.BW[:,i] for i,n in enumerate(s.h.names) if 'arm' in n or 'clav' in n or 'shoulder' in n); s.patch((z>J['spine-3'][2]-.01)&(z<J['spine-1'][2]+.075-.25*np.abs(V[:,0]))&(tw>.75),.013,LEATH)
    def pauldron(s,q):
        J=s.J; c=J[q+'-shoulder']; a=nrm(J[q+'-elbow']-c); out=nrm(nrm(c*v(1,0,0))*.8+v(0,0,.8))
        for i,(o,r) in enumerate(((-.012,.074),(.030,.068),(.068,.061))):
            n,m=12,4; L=[]
            for j in range(m+1):
                ph=math.radians(8+22*j); ax=nrm(out+a*.25*i); u=nrm(v(0,-1,0)-ax*ax[1]*-1); w=np.cross(ax,u); L+= [c+a*o+ax*(r*1.05*math.cos(ph)-.0)+(u*math.cos(t)+w*math.sin(t))*r*1.05*math.sin(ph)*1.15 for t in np.linspace(0,2*np.pi,n,endpoint=False)]
            V=np.array(L); i_=np.arange(m)[:,None]*n; jj=np.arange(n); F=np.stack([i_+jj,i_+n+jj,i_+n+(jj+1)%n,i_+(jj+1)%n],-1).reshape(-1,4); s.add(V,[F],METAL if i==0 else LEATH,s.rigid(len(V),'shoulder01.'+q.upper())*.5+s.rigid(len(V),'upperarm01.'+q.upper())*.5)
    # ---------------------------------------------------------------- weapon in hand: local +Z = head end, origin = grip
    def grip(s,q='R'):
        l=q.lower()+'-'; J=s.J; K=np.mean([J[l+f'finger-{i}-1'] for i in(2,3,4,5)],0); hd=nrm(K-J[l+'hand']); ac=nrm(J[l+'finger-2-1']-J[l+'finger-5-1']); sg=1 if q=='L' else -1; pn=nrm(np.cross(hd,ac))*-sg; pn=pn if pn@v(0,0,-1)>0 or abs(pn[2])<.3 else -pn; return K+hd*.012+pn*.030,ac,hd,pn
    def weapon(s,parts,q='R',sc=1.):
        """parts: [(V,[F],mat)] in weapon space"""
        o,ac,hd,pn=s.grip(q); ac=nrm(ac-hd*(ac@hd)); ac,hd=math.cos(TILT)*ac+math.sin(TILT)*hd,math.cos(TILT)*hd-math.sin(TILT)*ac; R=np.stack([np.cross(hd,ac),hd,ac],1)
        for V,F,m in parts: s.parts.append(Part(o+(np.asarray(V)*sc)@R.T,F,s.rigid(len(V),'wrist.'+q),m,(0,.5,1.)))
    # ---------------------------------------------------------------- pose
    def solve(s,p,hands={},feet={}):
        """p: mh pose dict with torso. hands[q]=(wrist target,pole,hand dir,palm normal,curl,spread); feet[q]=(ankle target,pole,R,toe)"""
        h=s.h; p=dict(p); H=h.head0; base=neutral(h)
        for q in 'LR': p.setdefault('arm'+q,base['arm'+q]); p.setdefault('leg'+q,base['leg'+q])
        M=h.pose(p); tg={}
        for it in range(2):
            for q in hands:
                t,po,hd,pn,cu,sp=hands[q]; t=np.array(t,float)+tg.get('h'+q,0); a=h.at(M,'upperarm01.'+q,H['upperarm01.'+q]); l=np.linalg.norm; e,w=two_bone(a,t,l(H['lowerarm01.'+q]-H['upperarm01.'+q]),l(H['wrist.'+q]-H['lowerarm01.'+q]),np.array(po,float)); p['arm'+q]=(e-a,w-e,hd,pn,cu,sp)
            for q in feet:
                t,po,Rf,toe=feet[q]; t=np.array(t,float)+tg.get('f'+q,0); a=h.at(M,'upperleg01.'+q,H['upperleg01.'+q]); l=np.linalg.norm; k,w=two_bone(a,t,l(H['lowerleg01.'+q]-H['upperleg01.'+q]),l(H['foot.'+q]-H['lowerleg01.'+q]),np.array(po,float)); p['leg'+q]=(k-a,w-k,Rf,toe)
            M=h.pose(p)
            for q in hands: d=np.array(hands[q][0])-h.at(M,'wrist.'+q,H['wrist.'+q]); tg['h'+q]=tg.get('h'+q,0)+(d if np.linalg.norm(d)<.08 else 0)
            for q in feet: d=np.array(feet[q][0])-h.at(M,'foot.'+q,H['foot.'+q]); tg['f'+q]=tg.get('f'+q,0)+(d if np.linalg.norm(d)<.08 else 0)
        return pose(s,p)
    def tuck(s,i,d):
        """sink skin around vertices i by up to d metres, with a soft edge so the surface stays clean. returns every vertex moved"""
        b=s.parts[0]; Q=np.concatenate([np.concatenate([q,q[:,-1:]],1) if q.shape[1]==3 else q for q in b.full]); e=np.zeros(len(b.V)); i=np.asarray(i); lo_,hi_=b.R[i].min(0)-.05,b.R[i].max(0)+.05; q=np.nonzero(((b.R>lo_)&(b.R<hi_)).all(1))[0]; dd=np.concatenate([np.sqrt(((b.R[q[k:k+800]][:,None]-b.R[i][None])**2).sum(2).min(1)) for k in range(0,len(q),800)]); e[q]=1-sm(0,.045,dd)                 # fades out over 4.5 cm of skin, whatever the mesh density
        b.tk=np.zeros(len(b.V)) if b.tk is None else b.tk; g=np.minimum(d*e,np.maximum(.020-b.tk,0)); b.tk=b.tk+g; e=g/d; j=np.nonzero(e>.02)[0]                # never more than 2 cm in all: deeper would crumple the skin
        if not len(j): return np.array(i)
        if b.off is not None: b.off[j]-=d*e[j]; return j
        return j
    def skin(s,M,X0,push=True):
        """pose every part; cloth is then pushed out of the posed skin"""
        L=[place(s,p,M,X0) for p in s.parts]; b=s.parts[0]
        if push and b.full is not None:
            t=np.concatenate([tri(f) for f in b.full]); limb=sum(b.W[:,i] for i,n in enumerate(s.h.names) if 'arm' in n or n[:4] in('wris','fing','meta'))>.35; t=t[~limb[t].any(1)]; bv=BVHTree.FromPolygons([tuple(x) for x in L[0]],[tuple(map(int,f)) for f in t])
            for p,Y in zip(s.parts,L):
                if not p.hit: continue
                E=edgesof(p.F[0])
                for it in range(3):
                    if it: D_=lap(Y.copy(),E,2,.5)-Y; Y+=D_*np.minimum(1,(mv>0)*1.+lap(np.repeat((mv>0)[:,None]*1.,3,1),E,3)[:,:1]*4) if False else D_*np.clip(lap(np.repeat((mv>0)[:,None]*1.,3,1),E,3)[:,:1]*4,0,1)
                    mv=np.zeros(len(Y))
                    for j,x in enumerate(Y):
                        c,n,fi,d=bv.find_nearest(Vector(x)); o=(Vector(x)-c).dot(n)
                        if o<p.hit: Y[j]=np.array(c)+np.array(n)*p.hit; mv[j]=p.hit-o
        return np.concatenate(L)
    def poke(s,Y):
        """number of visible skin vertices lying outside the cloth in posed vertices Y"""
        k=next((i for i,p in enumerate(s.parts) if p.hit),None)
        if k is None: return 0
        o=np.cumsum([0]+[len(p.V) for p in s.parts]); p=s.parts[k]; C=Y[o[k]:o[k+1]]; B=Y[:o[1]]; t=np.concatenate([tri(f) for f in p.F]); bv=BVHTree.FromPolygons([tuple(x) for x in C],[tuple(map(int,f)) for f in t]); N=normals(B,np.concatenate([np.concatenate([f,f[:,-1:]],1) if f.shape[1]==3 else f for f in s.parts[0].full])); vis=np.unique(np.concatenate([f.ravel() for f in s.parts[0].F])); n=0; s.badv=[]
        for i in vis:
            if not s.near[i]: continue
            h=bv.ray_cast(Vector(B[i]-N[i]*.030),Vector(N[i]),.030)                       # cloth found under the skin
            if h[0] is not None: n+=1; s.badv.append(i)
        return n
def basic_weapons():
    """placeholders until the props library is read"""
    st=lambda a,b,r,n=6,k=2:tube(np.stack([v(0,0,z) for z in np.linspace(a,b,k)]),r,n)
    def blob(c,r,n=10,m=6): t=np.linspace(.12,np.pi-.12,m); return tube(np.stack([c+v(0,0,-math.cos(a)*r) for a in t]),np.sin(t)*r,n)
    P=np.array([[0,0,-.35],[.02,.01,.1],[-.02,.02,.55],[.05,.03,1.0]]); br=[(*tube(P,np.array([.022,.030,.042,.030]),7),WOOD)]; rs=np.random.RandomState(3)
    for i in range(5): b=P[2]+(P[3]-P[2])*rs.uniform(-.4,1); d=nrm(rs.normal(0,1,3)+v(0,0,.7)); br.append((*tube(np.stack([b,b+d*.12,b+d*.12+nrm(d+v(0,0,.6))*rs.uniform(.08,.25)]),np.array([.016,.010,.003]),4),WOOD))
    ax=[(*st(-.3,.62,.016),WOOD)]; V=[];
    for z,x in ((.44,.02),(.60,.02),(.66,.17),(.52,.20),(.38,.17)): V+=[v(x,-.010 if x<.1 else -.001,z),v(x,.010 if x<.1 else .001,z)]
    V=np.array(V); ax.append((V,[np.array([[0,2,4,6],[0,6,8,8],[1,7,5,3],[1,9,9,7],[2,3,5,4],[4,5,7,6],[6,7,9,8],[8,9,1,0],[0,1,3,2]])],METAL)); from world import rockmesh; V,F=rockmesh(45,6,False,.3)
    return dict(gada=[(*st(-.22,.75,.017),WOOD),(*blob(v(0,0,.82),.15),METAL)],spear=[(*st(-1.05,1.2,.014),WOOD),(*tube(np.stack([v(0,0,z) for z in(1.15,1.2,1.35)]),np.array([.012,.032,.002]),4),METAL)],branch=br,axe=ax,rock=[(V*.15+v(0,-.02,.02)*[1,-1,1]+v(0,.10,0)*0,[F],WOOD)])
