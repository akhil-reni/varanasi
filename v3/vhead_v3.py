"""Vanara head for MakeHuman bodies (vertex order kept).
  h=mh.Human(targets,sculpt=vhead.sculpt('hanuman'))     kinds: hanuman broad lean old young, and the human heads ram kumbha; sculpt(kind,scale=1.,neck=1.)
  V,F,at=vhead.eyes(h)                eyeballs in the rest frame of h (rigid with bone 'head'); at['th'] angle from gaze /90deg, at['side']
  m,g=vhead.facemask(h)               per body vertex (13380): bare skin 1..fur 0, unit fur direction (rest frame, tangent)
  vhead.coords(h)                     per body vertex canonical head coordinates (for vhead.material, same for every kind)
  vhead.attach(ob,h,S=None)           writes attributes vh_mask, vh_co, vh_groom on a mesh; S = optional sparse subdivision matrix
  vhead.material(M) / eye_material(M) facial skin and eye materials (also stored as M['vh_skin'], M['vh_eye'])
  vhead.teeth(h)                      V,F,dict(tooth,jaw): separate teeth and gums, blend bones head/jaw by 'jaw'; teeth_material(M)
  vhead.relax_mouth(h,k)              optional offset for the base vertices: calmer mouth corners
  vhead.relief(co,age)                skin relief in mm for real displacement; AGE = suggested age per kind
  vhead.brows(h)                      eyebrow strands (points, radii), rest frame, for a hair object
  vhead.add_eyes(h,coll,M,scale=1.)   mesh object with material and smooth shading
Rebuild the shapes with: python3 lib/vhead_conform.py [kinds]; design volumes in lib/vhead_sdf.py."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys,math,numpy as np
_R=(LANKA+'/')
for _p in(_R+'src',_R+'v2',_R+'v3',_R+'lib'):
    if _p not in sys.path: sys.path.append(_p)
from core import v,nrm,sm
KINDS=('hanuman','broad','lean','old','young'); HUMANS=('ram','kumbha'); NBV=13380; _C={}; FL=np.array([1,-1,1.])
def data(kind):
    if kind not in _C: d=np.load(_R+f'lib/vhead_{kind}.npz'); _C[kind]={k:np.asarray(d[k],float) for k in d.files}
    return _C[kind]
def sculpt(kind='hanuman',scale=1.,neck=1.):
    """-> f(V,human). scale: size of the head (1 = MakeHuman head); neck: amount of thickening"""
    if kind not in KINDS+HUMANS: raise ValueError(kind)
    def f(V,h):
        import mh
        d=data(kind); B=d['base']; O=(h.J['l-eye']+h.J['r-eye'])/2*np.array([0,1,1]); z=B[:,2]; near=(z>-215)&(np.abs(B[:,0])<115); s=scale/1000
        piv=np.array([0,-60.,-118.])                        # grow from the top of the neck
        H=O+((d['V']-piv)*scale+piv)/1000*FL; w=(sm(-172,-122,z)*near)[:,None]; X=V*(1-w)+H*w
        b=neck*sm(-212,-160,z)*sm(-70,-118,z)*near*(np.abs(B[:,0])<95); c=O+np.array([0,.070,0]); X[:,0]+=(X[:,0]-c[0])*.17*b; X[:,1]+=(X[:,1]-c[1])*.12*b*(1-.6*sm(-60,-20,B[:,1]))
        for k in list(h.J):
            if k in('head','head-2','jaw','mouth') or 'eye' in k or 'lid' in k or k.startswith('tongue'): h.J[k]=mh.cube(X,'joint-'+k)
        e=d['eye']; E=O+((e[:3]-piv)*scale+piv)/1000*FL; h.J['l-eye']=E.copy(); h.J['r-eye']=E*[-1,1,1]; h.vh=dict(kind=kind,scale=scale,R=e[3]*s); return X
    return f
def _k(h): 
    if not hasattr(h,'vh'): raise ValueError('human was not built with vhead.sculpt')
    return data(h.vh['kind'])
def facemask(h): d=_k(h); return d['mask'].copy(),d['groom'].copy()
def coords(h): return data('hanuman')['V'][:NBV]*.01
def eyes(h,n=48,m=64):
    """two closed eyeballs with a cornea bulge; gaze straight ahead, slightly converging"""
    _k(h); R=h.vh['R']; a=np.pi*np.linspace(0,1,n)**1.25; b=np.arange(m)*2*np.pi/m; i=np.arange(n-1)[:,None]*m; j=np.arange(m); q=np.stack([i+j,i+m+j,i+m+(j+1)%m,i+(j+1)%m],-1).reshape(-1,4); VV=[];FF=[];th=[];sd=[]
    rr=R*(1+.055*np.clip(1-(a/.60)**2,0,1)); X=np.stack([np.outer(np.sin(a)*rr,np.cos(b)),-np.outer(np.cos(a)*rr,np.ones(m)),np.outer(np.sin(a)*rr,np.sin(b))],-1).reshape(-1,3)
    for k,s in enumerate((1,-1)): t=math.radians(-1.5*s); Rz=np.array([[math.cos(t),-math.sin(t),0],[math.sin(t),math.cos(t),0],[0,0,1]]); gp=math.radians(float(_k(h).get('gaze',0.))); Rp=np.array([[1,0,0],[0,math.cos(gp),-math.sin(gp)],[0,math.sin(gp),math.cos(gp)]]).T; VV.append(X@Rp.T@Rz.T+h.J['l-eye' if s>0 else 'r-eye']); FF.append(q+k*n*m); th.append(np.repeat(a/(np.pi/2),m)); sd.append(np.full(n*m,s))
    return np.concatenate(VV),np.concatenate(FF),dict(th=np.concatenate(th),side=np.concatenate(sd).astype(float))
def brows(h,n=1300,seed=4):
    """arched eyebrows and upper lashes as strands: (points [n,6,3], radii [n,6]) in the rest frame of h"""
    import mh
    d=_k(h); s=h.vh['scale']/1000; X=h.V[:NBV]; O=(h.J['l-eye']+h.J['r-eye'])/2; N=mh.normals(X,mh.BODY); f=(X[:,1]<O[1]+.02)&(N[:,1]<-.25)&(X[:,2]>O[2]+.009*h.vh['scale']); X,N=X[f],N[f]; rs=np.random.RandomState(seed); P=[];R=[]
    t=rs.beta(1.1,1.2,n); w=np.interp(t,[0,.12,.6,1],[2.6,3.3,2.5,1.1]); x=9+t*45; z=12.5+10.5*np.sin(np.clip(t*1.12,0,1)*2.35)-1.*t+rs.normal(size=n)*w*.55; u=np.linspace(0,1,6)
    for i in range(n):
        for sg in(1,-1):
            q=O+np.array([sg*x[i]*s,0,z[i]*s]); dd=(X[:,0]-q[0])**2+(X[:,2]-q[2])**2; k=np.argpartition(dd,4)[:4]; wt=1/(dd[k]+1e-7)**1.5; wt/=wt.sum(); nn=nrm(wt@N[k]); y=wt@(X[k,1]-((q[0]-X[k,0])*N[k,0]+(q[2]-X[k,2])*N[k,2])/N[k,1]); q[1]=y; q=q+nn*.0003; a=math.radians(np.interp(t[i],[0,.15,.6,1],[70,38,10,-28])+rs.normal()*15); g=np.array([sg*math.cos(a),0,math.sin(a)]); g=nrm(g-nn*(g@nn)); l=s*np.interp(t[i],[0,.3,1],[7,9,6.5])*rs.uniform(.5,1.3); P.append(q+np.outer(u*l,g)+np.outer((.34*u-.16*u*u)*l,nn)); R.append(.085*s*(1-.85*u))
    return np.array(P),np.array(R)
def attach(ob,h,S=None):
    from core import attr
    m,g=facemask(h); c=coords(h); f=(lambda a:a) if S is None else (lambda a:np.asarray(S@a)); n=len(ob.data.vertices); m,g,c=f(m),f(g),f(c)
    if len(m)>n: m,g,c=m[:n],g[:n],c[:n]
    attr(ob,'vh_mask',np.clip(m,0,1)); attr(ob,'vh_co',c,'FLOAT_VECTOR'); attr(ob,'vh_groom',nrm(g),'FLOAT_VECTOR'); return ob
def _wrap(m,amt):
    import bpy; g=bpy.data.node_groups.get('HAZE')
    if g: import look; look.wrap(m,g,amt)
def relief(co,age=0.):
    """skin relief in mm (per unit head) at canonical coordinates co, for real displacement on dense meshes"""
    global _RL
    try: _RL
    except NameError: _RL=np.load(_R+'lib/vhead_relief.npy').astype(np.float32)
    from scipy.ndimage import map_coordinates
    c=np.asarray(co)*100; ph=np.degrees(np.arctan2(c[:,0],c[:,1]+25)); H,W,_=_RL.shape; u=(ph+78)/156*(W-1); w=(48-c[:,2])/166*(H-1); g=lambda k:map_coordinates(_RL[:,:,k],[w,u],order=1,mode='nearest'); return (g(0)+age*g(1))*sm(76,66,np.abs(ph))*sm(48,44,c[:,2])
AGE=dict(hanuman=.12,broad=.22,lean=.18,old=1.,young=0.)
def teeth(h,canine=None):
    """two rows of separate teeth with gums behind the lips: V,F(quads),dict(tooth 1/gum 0, jaw 0 upper..1 lower). Upper row rides on bone 'head', lower on 'jaw'"""
    d=_k(h); k=h.vh['kind']; s=h.vh['scale']/1000; X=h.V[:NBV]; O=(h.J['l-eye']+h.J['r-eye'])/2; L=lambda i:(X[i]-O)/s*[1,-1,1]; mid=(L(537)+L(540))/2; cor=L(10398); hw=max(abs(cor[0])*.93,20.); y0=mid[1]-3.2; dp=max((mid[1]-cor[1])*1.25,16.)+14; can=(3.2 if k in KINDS else .8) if canine is None else canine
    n,m=9,10; a=np.linspace(-np.pi/2,np.pi/2,n); b=np.linspace(0,2*np.pi,m,endpoint=False); se=lambda c,e:np.sign(c)*np.abs(c)**e; U=np.stack([np.outer(se(np.cos(a),.45),se(np.cos(b),.55)),np.outer(se(np.cos(a),.45),se(np.sin(b),.55)),np.outer(se(np.sin(a),.62),np.ones(m))],-1).reshape(-1,3); i=np.arange(n-1)[:,None]*m; j=np.arange(m); q=np.stack([i+j,i+(j+1)%m,i+m+(j+1)%m,i+m+j],-1).reshape(-1,4)
    W=[4.4,3.5,4.0,3.7,3.8,5.,5.]; VV=[];FF=[];tt=[];jw=[];o=0; rs=np.random.RandomState(7)
    for low in(0,1):
        w=np.array(W)*(.80 if low else 1.)*hw/27.; w[0]*=(.72/.8 if low else 1.); ins=2.2*low; H0=(4.6 if low else 5.4)
        ph=np.linspace(0,np.pi/2,200); cx,cy=(hw-ins)*np.sin(ph),y0-ins-dp*(1-np.cos(ph)); sl=np.r_[0,np.cumsum(np.hypot(np.diff(cx),np.diff(cy)))]
        c=np.cumsum(w*2)-w; sw=2.8 if k=='kumbha' else 1.2; zl=mid[2]+(sw-1.2-H0*.92 if low else -sw-.6+H0*.92)
        for sd in(1,-1):
            for t in range(7):
                x,y=np.interp(c[t],sl,cx),np.interp(c[t],sl,cy); g=np.interp(c[t],sl,ph); an=math.atan2(dp*math.sin(g),(hw-ins)*math.cos(g)+1e-6); h1=H0*(1.+(.0 if t<5 else -.18))+rs.normal()*.12; dz=0
                if t==2: h1+=can*.5; dz=can*.5*(1 if low else -1)
                Y=U*[w[t]*.97,(2.6 if t<3 else 4.),h1]; tip=(Y[:,2]/h1)*(1 if low else -1); Y[:,:2]*=(1-(.45 if t==2 else .10)*np.clip(tip,0,1)**(1.3 if t==2 else 3))[:,None]*(1-.14*np.clip(-tip,0,1))[:,None]; ca,sa=math.cos(an+rs.normal()*.03),math.sin(an); P=np.stack([Y[:,0]*ca-Y[:,1]*sa*-1*0+Y[:,1]*sa,Y[:,1]*ca-Y[:,0]*sa,Y[:,2]+zl+dz+(mid[2]*0+(cor[2]-mid[2])*(x/hw)**2*.5)],1)+[x,y,0]; P[:,0]*=sd; VV.append(P); FF.append((q if sd<0 else q[:,::-1])+o); o+=len(P); tt.append(np.ones(len(P))); jw.append(np.full(len(P),float(low)))
        K=41; g=np.linspace(-1.45,1.45,K); G=np.stack([(hw-ins)*np.sin(g),y0-ins-dp*(1-np.cos(g))-.6,zl+(-1 if low else 1)*(H0*.95)+(cor[2]-mid[2])*np.sin(g)**2*.5],1); nr=np.stack([np.sin(g),np.cos(g),0*g],1); a2=np.linspace(0,2*np.pi,m,endpoint=False); P=(G[:,None]+nr[:,None]*(3.9*np.cos(a2))[None,:,None]+np.array([0,0,1.])*(4.4*np.sin(a2))[None,:,None]).reshape(-1,3); i2=np.arange(K-1)[:,None]*m; VV.append(P); FF.append(np.stack([i2+j,i2+(j+1)%m,i2+m+(j+1)%m,i2+m+j],-1).reshape(-1,4)[:,::-1]+o); o+=len(P); tt.append(0*P[:,0]); jw.append(np.full(len(P),float(low)))
    return np.concatenate(VV)*[1,-1,1]*s+O,np.concatenate(FF),dict(tooth=np.concatenate(tt),jaw=np.concatenate(jw))
def teeth_material(M=None,haze=1.,name='S3V3_vh_teeth'):
    import bpy
    from mats import mat
    if name in bpy.data.materials: m=bpy.data.materials[name]
    else: m,n=mat(name); t=n.attr('tooth'); p=n.n('TexCoord',out='Object'); c=n.mix(t,(.20,.035,.028),(.52,.42,.27)); c=n.mix(n.mr(n.noise(p,90.,4),.45,.75)*.4,c,(.16,.09,.04)); n.out(n.pbsdf(c,.30,None,Coat_Weight=.5,Coat_Roughness=.1)); _wrap(m,haze)
    if M is not None: M[name]=m
    return m
def relax_mouth(h,k=1.):
    """expression offset [13380,3] (rest frame, metres): lowers the mouth corners by up to 3 mm for a neutral, sterner mouth. Optional; the stored heads do not change"""
    _k(h); c=data('hanuman')['V'][:NBV]; w=np.exp(-((np.abs(c[:,0])-32)/12)**2-((c[:,2]+65)/10)**2)*sm(-22,-6,c[:,1]); return np.stack([0*w,0*w,-.0032*k*h.vh['scale']*w],1)
def earmask():
    """1 on the ears (base vertices), soft edge"""
    B=data('hanuman')['base'][:NBV]; r=np.sqrt(((B[:,1]+76)/21)**2+((B[:,2]+16)/33)**2); return sm(1.12,.80,r)*sm(61,66,np.abs(B[:,0]))
def face_nodes(n,K=None,age=0.,tilak=0.):
    """colour and relief (mm) sockets of the bare face from vh_co; K: skin3 look (its skin colours tint the face)"""
    import bpy
    D,Md,Lt,Rd=K['skin'] if K else ((.120,.036,.018),(.228,.069,.034),(.330,.128,.072),(.300,.070,.036)); mul=lambda c,s:tuple(x*s for x in c)
    p=n.attr('vh_co','Vector'); x,f,z=n.sep(p); ax=x._m('ABSOLUTE'); L=lambda q:n.n('VectorMath',{0:q},out='Value',operation='LENGTH'); rad=lambda c,r:L(n.vm('DIVIDE',n.vm('SUBTRACT',n.vec(ax,f,z),c),r))
    ph=n.n('Math',{0:x,1:f+.25},operation='ARCTAN2'); uv=n.vec((ph*57.29578+78.)/156.,(z*100.+118.)/166.,0.); im=bpy.data.images.load(_R+'lib/vhead_relief.png',check_existing=True); im.colorspace_settings.name='Non-Color'; tx=n.n('TexImage',{'Vector':uv},image=im,extension='EXTEND',interpolation='Cubic'); r,a,var=n.sep(tx); r,a=r-.5,a-.5
    sf=K.get('smooth',0.) if K else 0.; ed=n.mr(ph._m('ABSOLUTE'),1.15,1.34,1.,0.)*n.mr(z,.42,.47,1.,0.); h=(r*(1.-sf)+a*age)*ed; big=n.noise(p,2.4,4,.6); fine=n.noise(p,60.,3,.6)
    c=n.mix(n.mr(big,.3,.7),mul(Md,.82),mul(Md,1.18)); mz=n.mr(rad((0,.28,-.52),(.44,.5,.30)),.55,1.25,1.,0.); c=n.mix(mz*.60,c,Lt); ck=n.mr(rad((.46,-.05,-.22),(.24,.4,.20)),.3,1.1,1.,0.); c=n.mix(ck*.35,c,Rd); ey=n.mr(rad((.32,.12,.02),(.25,.4,.15)),.55,1.2,1.,0.); c=n.mix(ey*(.42*(1.-.75*sf)),c,mul(D,.80)); ns=n.mr(rad((0,.42,-.33),(.17,.3,.09)),.6,1.3,1.,0.); c=n.mix(ns*.45,c,mul(D,1.08))
    lp=n.mr(rad((0,.20,-.70),(.36,.6,.042)),.6,1.2,1.,0.); c=n.mix(lp*.70,c,mul(Rd,.45+.25*sf)); c=n.mix(n.mr(var,.40,.75)*(.40*(1.-.7*sf)),c,n.vm('SCALE',c,scale=.50)); c=n.vm('SCALE',c,scale=n.mr(h,-.18,.05,.62,1.05))
    if K and K.get('stubble'):                       # shaven beard: cool shadow with single dark roots, and a livelier nose and cheeks
        bs=n.mr(rad((0,.05,-.90),(.62,.75,.34)),.62,1.08,1.,0.).max(n.mr(rad((0,.30,-.54),(.34,.4,.09)),.55,1.1,1.,0.))*(1.-lp); dt=n.mr(n.voro(p,85.),.10,.26,1.,0.); c=n.mix(bs*K['stubble']*.30,c,(D[0]*.62,D[1]*.80,D[2]*.95)); c=n.mix(bs*dt*K['stubble']*.45,c,mul(D,.35)); rn=n.mr(rad((0,.34,-.30),(.20,.3,.16)),.4,1.1,1.,0.).max(ck)*n.mr(n.noise(p,7.,4,.6),.35,.68); c=n.mix(rn*.40,c,Rd); c=n.mix(n.mr(n.noise(p,16.,4,.65),.52,.70)*.22,c,mul(D,1.05)); pr=n.mr(n.voro(p,120.),.06,.30,1.,0.); h=h-pr*.012
    if tilak:                                        # vertical forehead mark of a Rama devotee, worn thin
        w=n.noise(p,30.,3,.6); q=n.mr((ax-.050-n.mr(z,.10,.40)*.020)._m('ABSOLUTE'),.010,.016,1.,0.)*n.mr(z,.115,.125)*n.mr(z,.385,.40,1.,0.); b=n.mr(rad((0,.2,.115),(.052,.5,.022)),.8,1.,1.,0.); rd=n.mr(ax,.009,.015,1.,0.)*n.mr(z,.14,.15)*n.mr(z,.355,.375,1.,0.); wr=n.mr(w,.32,.55)*tilak; c=n.mix((q.max(b))*wr*.85,c,(.62,.50,.33)); c=n.mix(rd*wr*.95,c,(.62,.055,.012))
    n.vh=dict(var=var,lp=lp); return c,h*2.4+fine*(.035*(1.-.5*sf))
def material(M=None,haze=1.,name='S3V3_vh_skin',tone=(1.,1.,1.),unit=1.,age=0.,bump=1.,tilak=0.):
    """warm brown-red bare skin. Needs attach(). unit: scene metres per human metre (67.7 for Hanuman), age: 0..1 wrinkles"""
    import bpy
    from mats import mat
    if name in bpy.data.materials: m=bpy.data.materials[name]
    else:
        m,n=mat(name); c,h=face_nodes(n,None,age,tilak); c=n.vm('MULTIPLY',c,tone); n.out(n.pbsdf(c,n.mr(n.vh['var'],.3,.7,.46,.60)-n.vh['lp']*.08,n.bump(h,1.*bump,.001*unit*1.15),Specular_IOR_Level=.45,Coat_Weight=.10,Coat_Roughness=.35)); _wrap(m,haze)
    if M is not None: M[name]=m
    return m
def eye_material(M=None,haze=1.,name='S3V3_vh_eye'):
    import bpy
    from mats import mat
    if name in bpy.data.materials: m=bpy.data.materials[name]
    else:
        m,n=mat(name); t=n.attr('th','Fac'); p=n.n('TexCoord',out='Object'); t=t+0.; iris=n.mix(n.mr(t,.13,.27),(.105,.034,.008),(.028,.009,.003)); iris=n.mix(n.mr(t,.265,.305),iris,(.006,.003,.002)); c=n.mix(n.mr(t,.125,.140),(.0015,.001,.001),iris); wh=n.mix(n.mr(t,.40,.95),(.40,.34,.28),(.34,.13,.09)); c=n.mix(n.mr(t,.305,.335),c,wh); n.out(n.pbsdf(c,.6,None,Specular_IOR_Level=0.,Coat_Weight=.8,Coat_Roughness=.02)); _wrap(m,haze)
    if M is not None: M[name]=m
    return m
def add_eyes(h,coll,M=None,scale=1.,name='vh_eyes'):
    from core import mk_mesh,attr
    V,F,a=eyes(h); ob=mk_mesh(name,V*scale,F,coll,mat=eye_material(M)); attr(ob,'th',a['th']); attr(ob,'side',a['side']); return ob
