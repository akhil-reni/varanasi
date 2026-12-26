"""Shared constants, maths, SDF modeller, pose solver and bpy helpers. Units: metres, seconds.
World: +Y out to sea / toward the sun, camera mostly looks +Y, water at z=0, shoreline y=-60."""
import numpy as np, math
FPS=24; NF=720; T=np.arange(NF)/FPS          # frame f (1-based) is at time (f-1)/24
SHORE=-60.0
RAM=np.array([-75.,60.,0.]); CAUSE_Z=2.6       # causeway deck height
T_FOOT=1.45; T_FOOT2=3.95; T_LAND=7.40; T_CATCH=7.55; T_BREAK=8.60; T_SPLASH=13.2
T_NOCK=22.8; T_DRAW0=23.6; T_DRAW1=25.4; T_WIND=27.0; T_REL=28.6
def v(*a): return np.array(a,float)
def nrm(a): a=np.asarray(a,float); return a/(np.linalg.norm(a,axis=-1,keepdims=True)+1e-12)
def sm(a,b,x): x=np.clip((np.asarray(x,float)-a)/(b-a),0,1); return x*x*(3-2*x)
def sm5(a,b,x): x=np.clip((np.asarray(x,float)-a)/(b-a),0,1); return x**3*(10+x*(6*x-15))
def lerp(a,b,t): return a+(b-a)*t
def ground(x,y):
    y=np.asarray(y,float)
    z=np.where(y<SHORE,0.02*(SHORE-y),-0.03*(y-SHORE))
    z=z+0.04*np.clip(-260-y,0,None)
    return z-57*sm(40,230,y)
def causeway_x(y): y=np.asarray(y,float); return -75+6*np.sin((y-60)/170.)-.0013*np.clip(y-85,0,None)**2
def pchip(keys,t):
    """monotone cubic through (time,value) keys, flat ends -> never a linear key"""
    ks=sorted(keys,key=lambda k:k[0]); x=np.array([k[0] for k in ks],float); y=np.array([np.atleast_1d(k[1]) for k in ks],float)
    if len(x)==1: return np.repeat(y,len(t),0)
    h=np.diff(x)[:,None]; d=np.diff(y,axis=0)/h; m=np.zeros_like(y)
    if len(x)>2:
        w1=2*h[1:]+h[:-1]; w2=h[1:]+2*h[:-1]; same=(d[1:]*d[:-1])>0
        with np.errstate(divide='ignore',invalid='ignore'):
            mm=(w1+w2)/(w1/d[:-1]+w2/d[1:])
        m[1:-1]=np.where(same,mm,0)
    i=np.clip(np.searchsorted(x,t,side='right')-1,0,len(x)-2); s=np.clip((t-x[i])/h[i,0],0,1)[:,None]; hh=h[i]
    return (1+2*s)*(1-s)**2*y[i]+s*(1-s)**2*hh*m[i]+s*s*(3-2*s)*y[i+1]+s*s*(s-1)*hh*m[i+1]
def gsmooth(a,sig):
    r=int(sig*3*FPS)+1; k=np.exp(-0.5*(np.arange(-r,r+1)/(sig*FPS))**2); k/=k.sum()
    a=np.asarray(a,float); p=np.concatenate([np.repeat(a[:1],r,0),a,np.repeat(a[-1:],r,0)])
    if a.ndim==1: return np.convolve(p,k,'valid')
    return np.stack([np.convolve(p[:,j],k,'valid') for j in range(a.shape[1])],1)
def wob(t,seed,f=0.5):
    r=np.random.RandomState(seed); return sum(np.sin(2*np.pi*f*(1+.7*i)*t*r.uniform(.8,1.2)+r.uniform(0,6.28))/(1+i) for i in range(4))/2
def Rx(a): c,s=math.cos(a),math.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def Ry(a): c,s=math.cos(a),math.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def Rz(a): c,s=math.cos(a),math.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def eul(p,y,r):
    """degrees. characters face -Y: p>0 bends forward, y>0 turns to own left, r>0 leans to own left"""
    d=math.pi/180; return Rz(y*d)@Ry(r*d)@Rx(p*d)
def basis(d,h): d=nrm(d); h=nrm(h-d*np.dot(h,d)); return np.stack([d,h,np.cross(d,h)],1)
def align(d0,h0,d1,h1): return basis(d1,h1)@basis(d0,h0).T
# ------------------------------------------------------------------ skeleton
def skeleton(p):
    """p: proportions in fractions of height. Rest: A pose, legs apart, facing -Y. returns joints"""
    J={}; hip=p['hip']; J['pel']=v(0,0,hip); J['sp1']=v(0,-.004,hip+p['tor']*.28); J['sp2']=v(0,.004,hip+p['tor']*.60)
    J['neck']=v(0,.008,hip+p['tor']); J['head']=v(0,-.004-p.get('hfwd',0),hip+p['tor']+p['nk']); J['top']=J['head']+v(0,-.005,p['hd'])
    a=math.radians(42)
    for s,S in ((1,'L'),(-1,'R')):
        J['clav'+S]=v(s*.02,-.005,J['neck'][2]-.022); J['sho'+S]=v(s*p['shw'],.006,J['neck'][2]-p.get('shd',.03))
        d=v(s*math.cos(a),0,-math.sin(a)); J['elb'+S]=J['sho'+S]+d*p['ua']+v(0,.006,0); J['wri'+S]=J['elb'+S]+d*p['fa']+v(0,-.012,0)
        J['kn'+S]=J['wri'+S]+d*p['ha']*.48; J['fg'+S]=J['kn'+S]+d*p['ha']*.28; J['tip'+S]=J['fg'+S]+d*p['ha']*.27
        J['th0'+S]=J['wri'+S]+d*p['ha']*.12+v(0,-.012*p['ha']/.11,0); J['th1'+S]=J['th0'+S]+(d*.5+v(0,-.55,0))*p['ha']*.62
        J['hip'+S]=v(s*p['hipw'],0,hip-.012); J['kne'+S]=v(s*(p['hipw']+.028),-.008,p['ank']+p['sh']); J['ank'+S]=v(s*(p['hipw']+.045),.012,p['ank'])
        J['ball'+S]=J['ank'+S]+v(s*.012,-p['ft']*.55,-p['ank']*.72); J['toe'+S]=J['ball'+S]+v(s*.004,-p['ft']*.26,-.002)
    return J
BONES=[('pelvis','pel','sp1'),('spine','sp1','sp2'),('chest','sp2','neck'),('neck','neck','head'),('head','head','top')]
for S in 'LR': BONES+=[(n+S,a+S,b+S) for n,a,b in (('clav','clav','sho'),('uarm','sho','elb'),('farm','elb','wri'),('hand','wri','kn'),('f1','kn','fg'),('f2','fg','tip'),('thumb','th0','th1'),('thigh','hip','kne'),('shin','kne','ank'),('foot','ank','ball'),('toes','ball','toe'))]
BN=[b[0] for b in BONES]; BI={n:i for i,n in enumerate(BN)}
def two_bone(a,c,l1,l2,pole):
    d=c-a; L=np.linalg.norm(d); Lc=min(L,(l1+l2)*.999); Lc=max(Lc,abs(l1-l2)*1.05+1e-6); u=d/(L+1e-9); c=a+u*Lc
    x=(l1*l1-l2*l2+Lc*Lc)/(2*Lc); h=math.sqrt(max(l1*l1-x*x,0)); pp=nrm(pole-u*np.dot(pole,u)); return a+u*x+pp*h,c
class Solver:
    """Turns sparse controls into a rigid transform (S,t) per bone; x' = S x + t in metres"""
    def __init__(s,J,scale): s.J={k:x*scale for k,x in J.items()}; s.sc=scale; J=s.J; s.len=lambda a,b:np.linalg.norm(J[a]-J[b])
    def torso(s,root,Rp,sp=(0,0,0),nk=(0,0,0),hd=(0,0,0),shr=(0,0),shf=(0,0)):
        J=s.J; S={}; P={}; S['pelvis']=Rp; P['pel']=root
        e=np.array(sp,float); S['spine']=Rp@eul(*(e*.45)); S['chest']=Rp@eul(*e); S['neck']=S['chest']@eul(*nk); S['head']=S['neck']@eul(*hd)
        for b,a,c in BONES[:5]: P[c]=P[a]+S[b]@(J[c]-J[a])
        for i,q in enumerate('LR'):
            P['clav'+q]=P['sp2']+S['chest']@(J['clav'+q]-J['sp2']); sg=1 if q=='L' else -1
            S['clav'+q]=S['chest']@eul(0,-sg*shf[i],0)@eul(0,0,-sg*shr[i]); P['sho'+q]=P['clav'+q]+S['clav'+q]@(J['sho'+q]-J['clav'+q])
            P['hip'+q]=P['pel']+Rp@(J['hip'+q]-J['pel'])
        return S,P
    def arm(s,S,P,q,target,pole,hR=None,curl=.3,hdir=None,palm=None):
        """target: wrist world. hdir/palm: finger direction and palm normal (world)."""
        J=s.J; sg=1 if q=='L' else -1; e,w=two_bone(P['sho'+q],target,s.len('sho'+q,'elb'+q),s.len('elb'+q,'wri'+q),pole); P['elb'+q]=e; P['wri'+q]=w
        d0=J['wri'+q]-J['sho'+q]; h0=v(0,1,0)                       # rest: elbow bends toward +Y (back)
        h0e=nrm(h0-nrm(d0)*np.dot(h0,nrm(d0))); u=nrm(w-P['sho'+q]); pe=nrm((e-P['sho'+q])-u*np.dot(e-P['sho'+q],u)+pole*1e-3)
        S['uarm'+q]=align(J['elb'+q]-J['sho'+q],h0e,e-P['sho'+q],pe); S['farm'+q]=align(J['wri'+q]-J['elb'+q],h0e,w-e,pe)
        dh=nrm(J['kn'+q]-J['wri'+q]); pn0=nrm(np.cross(dh,v(0,-1,0)))*sg  # palm normal at rest faces the body/down
        if pn0[2]>0: pn0=-pn0
        if hdir is not None: S['hand'+q]=align(dh,pn0,hdir,palm)
        elif hR is not None: S['hand'+q]=S['farm'+q]@hR
        else: S['hand'+q]=S['farm'+q]
        ax=nrm(np.cross(dh,pn0)); 
        def rot(a,ang): K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]); return np.eye(3)+math.sin(ang)*K+(1-math.cos(ang))*K@K
        S['f1'+q]=S['hand'+q]@rot(ax,curl*1.5); S['f2'+q]=S['f1'+q]@rot(ax,curl*1.9); S['thumb'+q]=S['hand'+q]@rot(nrm(dh),0)@rot(ax,curl*.9)
        P['kn'+q]=P['wri'+q]+S['hand'+q]@(J['kn'+q]-J['wri'+q]); P['fg'+q]=P['kn'+q]+S['f1'+q]@(J['fg'+q]-J['kn'+q]); P['th0'+q]=P['wri'+q]+S['hand'+q]@(J['th0'+q]-J['wri'+q])
    def leg(s,S,P,q,ank,yaw,pitch,pole,toe=0):
        J=s.J; k,a=two_bone(P['hip'+q],ank,s.len('hip'+q,'kne'+q),s.len('kne'+q,'ank'+q),pole); P['kne'+q]=k; P['ank'+q]=a
        u=nrm(a-P['hip'+q]); pe=nrm((k-P['hip'+q])-u*np.dot(k-P['hip'+q],u)+pole*1e-3); d0=nrm(J['ank'+q]-J['hip'+q]); h0=nrm(v(0,-1,0)-d0*np.dot(v(0,-1,0),d0))
        S['thigh'+q]=align(J['kne'+q]-J['hip'+q],h0,k-P['hip'+q],pe); S['shin'+q]=align(J['ank'+q]-J['kne'+q],h0,a-k,pe)
        S['foot'+q]=eul(pitch,yaw,0); S['toes'+q]=S['foot'+q]@eul(-toe,0,0); P['ball'+q]=a+S['foot'+q]@(J['ball'+q]-J['ank'+q])
    def finish(s,S,P):
        out=np.zeros((len(BN),4,4)); out[:,3,3]=1
        for i,(n,a,b) in enumerate(BONES): out[i,:3,:3]=S[n]; out[i,:3,3]=P[a]-S[n]@s.J[a]
        return out
def footsteps(steps,t,lift):
    """steps: [(t_lift,t_land,(x,y,z),yaw)], first entry = initial plant. Returns pos,yaw,pitch arrays"""
    p=np.zeros((len(t),3)); yw=np.zeros(len(t)); pt=np.zeros(len(t)); p[:]=steps[0][2]; yw[:]=steps[0][3]
    for (l0,t0,a,ya),(l1,t1,b,yb) in zip(steps[:-1],steps[1:]):
        a=np.array(a,float); b=np.array(b,float); w=np.clip((t-l1)/(t1-l1),0,1); m=t>=l1; e=sm5(0,1,w**.9)
        p[m]=(a+(b-a)*e[:,None])[m]; h=lift*np.sin(np.pi*np.clip(w,0,1)**1.35)**1.2; p[m,2]+=h[m]; yw[m]=(ya+(yb-ya)*e)[m]
        pt[m]=(30*np.exp(-((w-.18)/.14)**2)-16*np.exp(-((w-.86)/.10)**2))[m]*(w[m]<1)
    return p,yw,pt
def spring(target,freq,damp,dt=1/FPS,sub=8):
    x=target[0].copy(); vel=np.zeros_like(x); out=[]; w=2*np.pi*freq
    for i in range(len(target)):
        for k in range(sub):
            tg=target[max(i-1,0)]*(1-(k+1)/sub)+target[i]*(k+1)/sub; acc=w*w*(tg-x)-2*damp*w*vel; vel=vel+acc*dt/sub; x=x+vel*dt/sub
        out.append(x.copy())
    return np.array(out)
# ------------------------------------------------------------------ SDF modeller
class Body:
    def __init__(s): s.p=[]
    def cap(s,a,b,ra,rb,bone,k=.015,op='add'): s.p.append(('c',(np.array(a,float),np.array(b,float),ra,rb),bone,k,op)); return s
    def ell(s,c,r,bone,k=.015,R=None,op='add'): s.p.append(('e',(np.array(c,float),np.array(r,float)*np.ones(3),np.eye(3) if R is None else R),bone,k,op)); return s
    @staticmethod
    def dist(kind,q,P):
        if kind=='c':
            a,b,ra,rb=q; ab=b-a; h=np.clip(((P-a)@ab)/max(ab@ab,1e-12),0,1); return np.linalg.norm(P-a-h[...,None]*ab,axis=-1)-(ra+(rb-ra)*h)
        c,r,R=q; L=(P-c)@R; k0=np.linalg.norm(L/r,axis=-1); k1=np.linalg.norm(L/(r*r),axis=-1); return np.where(k0<1e-6,-r.min(),k0*(k0-1)/(k1+1e-12))
    @staticmethod
    def bb(kind,q):
        if kind=='c': a,b,ra,rb=q; r=max(ra,rb); return np.minimum(a,b)-r,np.maximum(a,b)+r
        c,r,R=q; e=np.sqrt(((R*r)**2).sum(1)); return c-e,c+e
    def field(s,lo,hi,h):
        n=np.ceil((hi-lo)/h).astype(int)+1; D=np.full(n,.2,np.float32); ax=[lo[i]+h*np.arange(n[i]) for i in range(3)]
        for kind,q,bone,k,op in s.p:
            a,b=s.bb(kind,q); m=k+4*h; i0=np.clip(((a-m-lo)/h).astype(int),0,n); i1=np.clip(((b+m-lo)/h).astype(int)+2,0,n)
            if (i1<=i0).any(): continue
            P=np.stack(np.meshgrid(*[ax[i][i0[i]:i1[i]] for i in range(3)],indexing='ij'),-1); d=s.dist(kind,q,P); sl=tuple(slice(i0[i],i1[i]) for i in range(3)); o=D[sl]
            if op=='add': g=np.clip(k-np.abs(o-d),0,None)/k; D[sl]=np.minimum(o,d)-g*g*k*.25
            else: d=-d; g=np.clip(k-np.abs(o-d),0,None)/k; D[sl]=np.maximum(o,d)+g*g*k*.25
        return D
    def mesh(s,h,lo=None,hi=None):
        import openvdb
        A=np.array([s.bb(k,q)[0] for k,q,_,_,op in s.p if op=='add']).min(0)-4*h; B=np.array([s.bb(k,q)[1] for k,q,_,_,op in s.p if op=='add']).max(0)+4*h
        cut=(lo,hi); lo=A if lo is None else np.maximum(A,lo); hi=B if hi is None else np.minimum(B,hi)
        D=s.field(lo,hi,h); g=openvdb.FloatGrid(.2); g.copyFromArray(np.clip(D,-.2,.2)); g.gridClass=openvdb.GridClass.LEVEL_SET
        V,Tt,Q=g.convertToPolygons(isovalue=0.0,adaptivity=0.0); return V*h+lo,Tt[:,::-1],Q[:,::-1]
    def shell(s,h,off,th,region,lo,hi,wob=None,rnd=.004):
        """plate/cloth hugging the body: |d-off|<th inside region (callable -> signed distance)"""
        import openvdb
        lo=np.array(lo,float); hi=np.array(hi,float); D=s.field(lo,hi,h); ax=[lo[i]+h*np.arange(D.shape[i]) for i in range(3)]; P=np.stack(np.meshgrid(*ax,indexing='ij'),-1)
        o=off if wob is None else off+wob(P); a=np.abs(D-o)-th; b=region(P); g=np.clip(rnd-np.abs(a-b),0,None)/rnd; F=np.maximum(a,b)+g*g*rnd*.25
        F[[0,-1]]=.05; F[:,[0,-1]]=.05; F[:,:,[0,-1]]=.05
        g=openvdb.FloatGrid(.05); g.copyFromArray(np.clip(F,-.05,.05).astype(np.float32)); g.gridClass=openvdb.GridClass.LEVEL_SET; V,Tt,Q=g.convertToPolygons(isovalue=0.0,adaptivity=0.0); return V*h+lo,[Tt[:,::-1],Q[:,::-1]]
    def weights(s,V,soft=.010,bones=BN):
        out=np.zeros((len(V),len(bones)),np.float32); ix={n:i for i,n in enumerate(bones)}
        D=np.full((len(V),len(bones)),1.,np.float32)
        for kind,q,bone,k,op in s.p:
            if op!='add': continue
            items=bone if isinstance(bone,dict) else {bone:0}
            for b in items: D[:,ix[b]]=np.minimum(D[:,ix[b]],s.dist(kind,q,V))
        m=D.min(1,keepdims=True); out=np.exp(-(D-m)/soft); out[out<.02]=0
        idx=np.argsort(-out,1)[:,4:]; np.put_along_axis(out,idx,0,1); return out/out.sum(1,keepdims=True)
def smooth_weights(W,edges,it):
    n=len(W); deg=np.bincount(edges.ravel(),minlength=n)[:,None]+1e-6
    for _ in range(it):
        A=np.zeros_like(W)
        for j in range(W.shape[1]):
            c=W[:,j]
            if c.any(): A[:,j]=np.bincount(edges[:,0],c[edges[:,1]],n)+np.bincount(edges[:,1],c[edges[:,0]],n)
        W=.5*W+.5*A/deg
    return W/W.sum(1,keepdims=True)
# ------------------------------------------------------------------ bpy helpers
def bag(ob,kind='OBJECT'):
    import bpy
    if not ob.animation_data: ob.animation_data_create()
    ad=ob.animation_data
    if not ad.action:
        a=bpy.data.actions.new(ob.name+'_act'); sl=a.slots.new(kind,ob.name); a.layers.new('L').strips.new(type='KEYFRAME'); ad.action=a; ad.action_slot=sl
    return ad.action.layers[0].strips[0].channelbag(ad.action_slot,ensure=True)
def bake(ob,path,arr,kind='OBJECT',group=None,f0=1,step=1):
    """dense per-frame keys, bezier/auto-clamped"""
    arr=np.asarray(arr,float); arr=arr[:,None] if arr.ndim==1 else arr; b=bag(ob,kind); scal=arr.shape[1]==1
    fr=f0+np.arange(len(arr))*step
    for i in range(arr.shape[1]):
        fc=b.fcurves.find(path,index=i) or b.fcurves.new(path,index=i); 
        while len(fc.keyframe_points): fc.keyframe_points.clear()
        fc.keyframe_points.add(len(arr)); co=np.empty(2*len(arr)); co[0::2]=fr; co[1::2]=arr[:,i]; fc.keyframe_points.foreach_set('co',co)
        e=np.full(len(arr),2,np.int32) ; fc.keyframe_points.foreach_set('interpolation',e); fc.update()
def keyvis(ob,t0,t1):
    """visible only for t0<=t<t1 seconds"""
    f=np.arange(NF); h=~((f/FPS>=t0)&(f/FPS<t1)); b=bag(ob)
    for p in ('hide_render','hide_viewport'):
        fc=b.fcurves.new(p,index=0); ch=[0]+[i for i in range(1,NF) if h[i]!=h[i-1]]
        for i in ch: k=fc.keyframe_points.insert(i+1,float(h[i])); k.interpolation='CONSTANT'
def mk_mesh(name,V,faces,coll=None,smooth=True,mat=None):
    import bpy
    me=bpy.data.meshes.new(name); V=np.asarray(V,np.float32); fl=[np.asarray(f,np.int32) for f in (faces if isinstance(faces,(list,tuple)) else [faces]) if len(f)]
    me.vertices.add(len(V)); me.vertices.foreach_set('co',V.ravel()); nl=sum(f.size for f in fl); np_=sum(len(f) for f in fl); me.loops.add(nl); me.polygons.add(np_)
    me.loops.foreach_set('vertex_index',np.concatenate([f.ravel() for f in fl])); tot=np.concatenate([np.full(len(f),f.shape[1],np.int32) for f in fl]); st=np.concatenate([[0],np.cumsum(tot)[:-1]]).astype(np.int32)
    me.polygons.foreach_set('loop_start',st); me.update(calc_edges=True); me.validate(); me.polygons.foreach_set('use_smooth',np.full(len(me.polygons),smooth)); 
    ob=bpy.data.objects.new(name,me); (coll or bpy.context.scene.collection).objects.link(ob)
    if mat: me.materials.append(mat)
    return ob
def attr(ob,name,data,typ='FLOAT',dom='POINT'):
    a=ob.data.attributes.new(name,typ,dom); data=np.asarray(data); 
    a.data.foreach_set({'FLOAT':'value','INT':'value','FLOAT_VECTOR':'vector','FLOAT_COLOR':'color'}[typ],data.astype(np.int32 if typ=='INT' else np.float32).ravel()); return a
def coll(name,parent=None):
    import bpy
    c=bpy.data.collections.get(name)
    if not c: c=bpy.data.collections.new(name); (parent or bpy.context.scene.collection).children.link(c)
    return c
def mat2quat(M):
    from mathutils import Matrix
    q=[Matrix(m).to_quaternion() for m in M]
    for i in range(1,len(q)):
        if q[i].dot(q[i-1])<0: q[i].negate()
    return np.array([list(x) for x in q])
def make_rig(name,J,scale,xf,c,extra=()):
    """flat armature; xf [F,B,4,4] skin transforms in metres; extra: [(bone,head,tail)] appended in order"""
    import bpy
    arm=bpy.data.armatures.new(name); ob=bpy.data.objects.new(name,arm); c.objects.link(ob); bpy.context.view_layer.objects.active=ob; bpy.ops.object.mode_set(mode='EDIT')
    L=[(n,J[a]*scale,J[b]*scale) for n,a,b in BONES]+list(extra)
    for n,a,b in L: e=arm.edit_bones.new(n); e.head=a; e.tail=b if np.linalg.norm(np.subtract(b,a))>1e-5 else np.add(a,(0,0,1e-3))
    bpy.ops.object.mode_set(mode='OBJECT')
    for i,(n,_,_) in enumerate(L):
        M0=np.array(arm.bones[n].matrix_local); B=np.linalg.inv(M0)@xf[:,i]@M0; pb=ob.pose.bones[n]; pb.rotation_mode='QUATERNION'
        bake(ob,f'pose.bones["{n}"].location',B[:,:3,3]); bake(ob,f'pose.bones["{n}"].rotation_quaternion',mat2quat(B[:,:3,:3]))
    return ob
def skin(ob,rig,W,names):
    for j,n in enumerate(names):
        w=W[:,j]; nz=np.nonzero(w>1e-3)[0]
        if not len(nz): continue
        g=ob.vertex_groups.new(name=n); qv=np.round(w[nz]*50).astype(int)
        for q in np.unique(qv):
            if q>0: g.add(nz[qv==q].tolist(),q/50,'REPLACE')
    m=ob.modifiers.new('rig','ARMATURE'); m.object=rig; ob.parent=rig
def cat(*parts):
    """merge [(V,[faces..])] -> V, tris, quads"""
    Vs=[];Ts=[];Qs=[];o=0
    for V,F in parts:
        Vs.append(V)
        for f in F:
            f=np.asarray(f)
            if len(f): (Ts if f.shape[1]==3 else Qs).append(f+o)
        o+=len(V)
    return np.concatenate(Vs),(np.concatenate(Ts) if Ts else np.zeros((0,3),int)),(np.concatenate(Qs) if Qs else np.zeros((0,4),int))
def tube(P,r,n=10,cap=True):
    """swept tube along points P with radii r"""
    P=np.asarray(P,float); m=len(P); r=np.ones(m)*r; tg=nrm(np.gradient(P,axis=0)); u=np.cross(tg[0],v(0,0,1)); 
    if np.linalg.norm(u)<1e-3: u=np.cross(tg[0],v(1,0,0))
    u=nrm(u); V=[]; a=np.linspace(0,2*np.pi,n,endpoint=False)
    for i in range(m):
        u=nrm(u-tg[i]*np.dot(u,tg[i])); w=np.cross(tg[i],u); V.append(P[i]+r[i]*(np.cos(a)[:,None]*u+np.sin(a)[:,None]*w))
    V=np.concatenate(V); i=np.arange(m-1)[:,None]*n; j=np.arange(n); k=(j+1)%n
    Q=np.stack([i+j,i+k,i+n+k,i+n+j],-1).reshape(-1,4); Tt=np.zeros((0,3),int)
    if cap: V=np.concatenate([V,P[:1],P[-1:]]); c0=m*n; Tt=np.concatenate([np.stack([k,j,np.full(n,c0)],1),np.stack([(m-1)*n+j,(m-1)*n+k,np.full(n,c0+1)],1)])
    return V,[Q,Tt]
