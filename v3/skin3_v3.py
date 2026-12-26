"""v3: next round, own material names (S3V3_); may stand next to skin3_v2 in one scene. Shared surface realism for MakeHuman bodies: skin material, relief, fur and hair. Vertex order of mh.BODY (13380) is assumed.
  kinds: 'hanuman' 'kumbha' 'ram' 'black' 'blond' 'red' 'elder' 'curly'  ('vanara' = 'red')            looks: skin3.KIND[kind] (dict, copy and edit freely)
  attach(ob,h,kind,S=None,offset=0)      write the attributes the material needs on a body mesh. S = sparse/array subdivision matrix from the 13380 base vertices
                                         (omit it if the mesh is mh.BODY itself); works on partial meshes with idx=<base/fine vertex ids>
  body_material(M,kind,unit=1,age=None,wet=None,haze=1,name=None,tilak=0)      unit = scene metres per human metre (67.7 Hanuman). Also covers the face
  detail(h,kind,S=None,grip=0,muscle=1)  -> d [n] metres (human units) along the normal: veins, tendons, knuckles, folds, navel, nails; add as V+=N*d[:,None] on 2-3x subdivided bodies
  masks(h=None) -> dict of per base-vertex arrays (joint, fold, vein, palm, nail, lip, sweat, sun, coverage regions ...)
  coverage(kind) -> fur density 0..1 per base vertex;  flow(h) -> unit fur direction per base vertex, rest frame
  fur(ob,h,kind,M=None,density=1,length=1,seed=0,coll=None,S=None,unit=1,tier=('under','guard','fly')) -> Curves object following ob (mesh cache, armature.. evaluated per frame, motion blur ok)
  hair(ob,h,kind,M=None,style=None,density=1,seed=0,coll=None,S=None,unit=1) -> head hair, sideburns, beard, brows; hlen, blen scale long hair and Kumbhakarna's beard; style: mane swept topknot combed curls ascetic
  points=200_000 on fur() and hair(): about this many control points in all (radius grows to keep the coverage); final counts are printed. Without it a head has several million
  thin(ob,points) -> the same budget applied to an existing fur()/hair() object, also one from skin3_v2
  wind=0..1 and wind_dir (object space) on fur() and hair(): travelling gusts, stronger toward the tips
  hair_material(M,kind,unit=1)
  hairtie(h,coll,unit) -> empty holding the bead tie P_hairtie, placed on the topknot (rest frame)
  knot(h) -> (point, radius, axis) of the topknot for the bead tie
  subdiv(1|2) -> S for the attach/detail/fur calls when the mesh is mh.BODY Catmull-Clark subdivided (same order as hanuman_body.catmull); works without scipy
ob's mesh coordinates must be the rest pose in scene units (h.V*unit) with the pose coming from modifiers. If the mesh is stored already posed (Ram), give fur()/hair() rest=S@h.V[:13380] (human units, same vertex order)."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys,math,numpy as np
_R=(LANKA+'/')
for _p in(_R+'src',_R+'v2',_R+'v3',_R+'lib'):
    if _p not in sys.path: sys.path.append(_p)
from core import v,nrm,sm
NB=13380
# skin: dark, mid, light, red (joints/sun); hair: root, tip; cov = overall fur amount, patch = raggedness of its borders
KIND=dict(
 hanuman=dict(skin=((.085,.030,.014),(.200,.074,.034),(.300,.125,.062),(.270,.060,.030)),hair=((.006,.003,.0018),(.038,.016,.007)),cov=1.0,patch=.45,len=1.,age=.12,wet=.18,freck=.3,dirt=.45,scar=.3,vein=1.,style='mane',head='hanuman',flen=1.),
 kumbha =dict(skin=((.030,.015,.009),(.080,.039,.022),(.140,.070,.040),(.150,.046,.027)),hair=((.004,.003,.002),(.022,.012,.007)),cov=.55,patch=.7,len=.8,age=.55,wet=.45,freck=.15,dirt=.6,scar=1.,vein=1.2,style='mane',head='kumbha',flen=.8),
 ram    =dict(skin=((.150,.066,.034),(.270,.130,.070),(.360,.190,.108),(.330,.110,.062)),hair=((.004,.003,.002),(.016,.009,.006)),cov=.0,patch=.3,len=.4,age=.04,smooth=.45,stubble=1.,wet=.16,freck=.05,dirt=.10,scar=0.,vein=.55,style='ascetic',head='ram',flen=.4),
 black  =dict(skin=((.012,.009,.008),(.030,.022,.019),(.060,.044,.037),(.060,.030,.024)),hair=((.003,.0025,.003),(.014,.011,.011)),cov=1.15,patch=.35,len=.9,age=.2,wet=.35,freck=0.,dirt=.2,scar=.3,vein=.7,style='swept',head='broad',flen=.9),
 blond  =dict(skin=((.230,.105,.056),(.400,.205,.115),(.500,.290,.175),(.460,.150,.090)),hair=((.095,.044,.014),(.340,.185,.062)),cov=.90,patch=.62,len=.8,age=0.,wet=.15,freck=.7,dirt=.5,scar=.1,vein=.8,style='swept',head='young',flen=.7),
 red    =dict(skin=((.110,.036,.018),(.245,.088,.046),(.340,.140,.078),(.330,.064,.036)),hair=((.010,.0055,.0035),(.070,.030,.012)),cov=.88,patch=.75,len=.8,age=.18,wet=.30,freck=.8,dirt=.6,scar=.6,vein=1.3,style='topknot',head='lean',flen=.8),
 elder  =dict(skin=((.170,.078,.044),(.310,.155,.090),(.400,.225,.140),(.400,.110,.066)),hair=((.170,.120,.070),(.500,.420,.300)),cov=1.02,patch=.55,len=1.15,age=.65,wet=.08,freck=1.,dirt=.4,scar=.3,vein=.9,style='combed',head='old',flen=1.2),
 curly  =dict(skin=((.130,.050,.026),(.260,.110,.060),(.350,.170,.100),(.360,.090,.052)),hair=((.010,.005,.0025),(.130,.056,.015)),cov=1.05,patch=.48,len=1.3,age=.25,wet=.25,freck=.5,dirt=.5,scar=.4,vein=.8,style='curls',head='broad',flen=1.35))
KIND['vanara']=KIND['red']
def _hash3(n,seed): return np.random.RandomState(seed).rand(n,n,n).astype(np.float32)
def vnoise(p,f=1.,seed=0,oct=3):
    """smooth value noise 0..1 (mean .5) at points p"""
    n=32; out=0; tot=0; a=1.; p=np.asarray(p,float)
    for o in range(oct):
        T=_hash3(n,seed*7+o); q=p*f+seed*3.7+o*11.3; i=np.floor(q).astype(int); t=q-i; t=t*t*(3-2*t); i%=n; j=(i+1)%n; g=lambda a_,b_,c_:T[a_,b_,c_]; x,y,z=t.T
        c=(g(i[:,0],i[:,1],i[:,2])*(1-x)+g(j[:,0],i[:,1],i[:,2])*x)*(1-y)+(g(i[:,0],j[:,1],i[:,2])*(1-x)+g(j[:,0],j[:,1],i[:,2])*x)*y; d=(g(i[:,0],i[:,1],j[:,2])*(1-x)+g(j[:,0],i[:,1],j[:,2])*x)*(1-y)+(g(i[:,0],j[:,1],j[:,2])*(1-x)+g(j[:,0],j[:,1],j[:,2])*x)*y
        out=out+a*(c*(1-z)+d*z); tot+=a; a*=.55; f*=2.03
    return out/tot
_B=None
def base():
    """canonical body: coordinates, normals, joints, bone groups (same for every human, indexed by base vertex)"""
    global _B
    if _B is None:
        import mh; h=mh.Human({mh.CAUC:1.,mh.T_+'maxmuscle-averageweight':1.}); X=h.V[:NB]; N=mh.normals(X,mh.BODY); g=lambda *k:sum(h.W[:NB,i] for i,n in enumerate(h.names) if any(n.startswith(q) for q in k))
        _B=dict(X=X,N=N,J=h.J,h=h,uarm=g('upperarm','shoulder01'),farm=g('lowerarm'),hand=g('wrist','finger','metacarpal'),thigh=g('upperleg'),shin=g('lowerleg'),foot=g('foot','toe'),neck=g('neck'),head=g('head','jaw','eye'),torso=g('spine','clavicle','pelvis','root','breast'))
    return _B
_K=None
def masks(h=None):
    global _K
    if _K is not None: return _K
    b=base(); X,N,J=b['X'],b['N'],b['J']; ax=np.abs(X[:,0]); M=X*1.; M[:,0]=ax; Nm=N*1.; Nm[:,0]*=np.sign(X[:,0]+1e-9); d=lambda c,r:np.exp(-(((M-c)/r)**2).sum(1)); L=lambda k:J['l-'+k]; k={}
    A,E,W,H_,Kn,An=L('shoulder'),L('elbow'),L('hand'),L('upper-leg'),L('knee'),L('ankle')
    def ax_t(a,c): e=c-a; return (M-a)@e/(e@e),nrm(e)
    hd=nrm(np.mean([J[f'l-finger-{i}-1'] for i in(2,3,4,5)],0)-W); ac=nrm(J['l-finger-2-1']-J['l-finger-5-1']); pn=nrm(np.cross(hd,ac)); pn=pn if pn[2]<0 else -pn; k['palmN']=pn       # palm side
    pal=Nm@pn; hand=b['hand']; k['palm']=hand*sm(.05,.55,pal); k['dorsum']=hand*sm(.0,.5,-pal); sole=b['foot']*sm(.3,.7,-N[:,2]); k['sole']=sole; k['instep']=b['foot']*sm(-.1,.5,N[:,2])
    kn=np.zeros(NB); nail=np.zeros(NB)
    for i in range(1,6):
        for j in((1,2,3) if i>1 else (2,3)): kn=np.maximum(kn,d(J[f'l-finger-{i}-{j}'],.0105)*(1.6 if j<3 else 1.2))
        T=J[f'l-finger-{i}-4']; Q=J[f'l-finger-{i}-3']; u=nrm(T-Q); r=M-(T-u*.001); s=r@u; c=nrm(np.cross(u,pn)); nail=np.maximum(nail,(np.abs(s)<.0085)*(np.abs(r@c)<.0068)*(Nm@(-pn if i>1 else nrm(-pn+c*.0))>.45)*(np.linalg.norm(r,axis=1)<.016))
        T=J[f'l-toe-{i}-'+('3' if i==1 else '4')]; nail=np.maximum(nail,(np.linalg.norm(M-T-v(0,.004,.004),axis=1)<(.013 if i==1 else .008))*(N[:,2]>.55))
    k['knuckle']=np.clip(kn,0,1); k['nail']=nail; k['joint']=np.clip(k['knuckle']+d(E,.050)*1.2+d(Kn+v(0,-.03,0),.060)*1.2+d(An,.04)*.8+d(A+v(.02,0,.03),.07)*.8,0,1)
    tE,eE=ax_t(A,E); tF,eF=ax_t(E,W); inner=lambda e,out:sm(-.1,.7,-(Nm@nrm(out-e*(out@e)))); up=v(0,.15,1.); front=sm(.1,.7,-N[:,1]); back=sm(-.1,.6,N[:,1])
    k['under_arm']=b['uarm']*inner(eE,nrm(v(.6,.1,.8))); k['inner_fore']=b['farm']*inner(eF,nrm(v(.5,.45,.75))); tT,eT=ax_t(H_,Kn); k['inner_thigh']=b['thigh']*sm(.1,.8,-Nm[:,0])
    chest=b['torso']*front*sm(.17,.24,X[:,2]); belly=b['torso']*front*sm(.25,.17,X[:,2]); k['chest'],k['belly'],k['back']=chest,belly,b['torso']*back
    k['fold']=np.clip(d(A+v(-.035,-.01,-.075),.045)*1.2+d(E+v(-.02,-.035,.0),.022)+d(H_+v(-.02,-.07,.0),.04)*.8+sm(.02,0,np.abs(X[:,2]-.115))*b['torso']*.3,0,1); k['lip']=0*ax
    k['navel']=np.exp(-(((X-X[np.argmin(np.where(np.abs(X[:,0])<.004,np.abs(X[:,2]-.115)+(X[:,1]>0)*9,9))])/.010)**2).sum(1)); np_=J['l-shoulder']*[.52,0,1]+v(0,0,-.115); fr=(N[:,1]<-.3)*b['torso']; k['nipple']=np.exp(-(((ax-np_[0])/.012)**2+((X[:,2]-np_[2])/.011)**2)**2)*fr
    k['sweat']=np.clip(chest*.8+d(A,.09)*.7+b['neck']*.7+k['back']*np.exp(-(X[:,0]/.04)**2)*.9+b['head']*sm(.75,.80,X[:,2])*.6,0,1); k['sun']=np.clip(sm(.0,.8,N[:,2])*(b['torso']+b['uarm']+b['neck'])+d(A,.10)*.8+b['farm']*.4*(1-k['inner_fore'])+b['head']*.4,0,1); k['dirt']=np.clip(b['foot']+b['shin']*sm(.6,1.05,ax_t(Kn,An)[0])+hand*.5+d(Kn+v(0,-.03,0),.05)*.8+d(E+v(0,.02,0),.04)*.6,0,1)
    # fur regions
    c=.95*b['farm']*(1-.70*k['inner_fore'])+b['uarm']*(.80*(1-.85*k['under_arm']))+b['torso']*0; sh=np.exp(-(np.linalg.norm(M-(A+v(.005,.01,.035)),axis=1)/.085)**2); c=np.maximum(c,.92*sh); bk=b['torso']*back; c=np.maximum(c,bk*(.35+.60*sm(.24,.40,X[:,2])+.20*sm(.10,.02,X[:,2]))); c=np.maximum(c,b['torso']*(.50+.25*sm(.12,.0,X[:,2]))*sm(.30,.9,np.abs(N[:,0]))*sm(.1,.5,1-front)); c=np.maximum(c,chest*(.22+.22*np.exp(-(X[:,0]/.03)**2))+belly*(.20+.30*np.exp(-(X[:,0]/.018)**2)))
    c=np.maximum(c,b['thigh']*(.80-.62*k['inner_thigh'])*(.62+.38*sm(.05,.45,ax_t(H_,Kn)[0]))); c=np.maximum(c,b['shin']*.95*(1-.45*sm(.0,.7,-Nm[:,0]))); c=np.maximum(c,b['neck']*np.where(X[:,1]>-.03,.88,.62)); c=np.maximum(c,k['dorsum']*.62*sm(.095,.045,(M-W)@hd)); c=np.maximum(c,k['instep']*.55*sm(-.155,-.10,X[:,1])); c*=(1-k['palm'])*(1-sole)*(1-.45*d(Kn+v(0,-.055,0),.036))*(1-.7*d(E+v(.01,.035,0),.028)); k['cov']=np.clip(c,0,1)*(1-sm(.3,.8,b['head']))
    # fur flow (left side, mirrored)
    G=np.tile(v(0,.25,-1.),(NB,1)); lim=lambda w,e,x:(w[:,None]*nrm(e+x)); G=G*(b['torso']+b['neck'])[:,None]+lim(b['uarm'],eE,v(0,.25,-.30))+lim(b['farm'],eF,v(.10,.25,-.55))+lim(hand,hd,v(0,.05,-.2))+lim(b['thigh'],eT,v(0,.30,0))+lim(b['shin'],nrm(An-Kn),v(0,.35,0))+lim(b['foot'],v(0,-1.,-.25),v(0,0,0)); G+=(chest+belly)[:,None]*np.stack([-.5*sm(0,.05,ax),0*ax,0*ax],1)+bk[:,None]*np.stack([-.35*sm(0,.08,ax),0*ax,0*ax],1); G[:,0]*=np.sign(X[:,0]+1e-9); G=nrm(G-N*(G*N).sum(1)[:,None]); k['flow']=G; k['len']=.55+.55*b['farm']+.45*sh+.45*b['shin']+.35*bk+.35*b['thigh']+.2*b['neck']-.35*hand-.25*b['foot']
    _K=k; return k
def coverage(kind,X=None):
    """ragged coverage: broad bald patches, tongues of fur along the flow, finer break-up; borders fade over several cm"""
    k=masks(); K=KIND[kind]; c=k['cov']*K['cov']; X=base()['X'] if X is None else X; sd=3+sum(map(ord,kind))%17; big=vnoise(X*[1,1,.6],7.5,sd,2); med=vnoise(X*[1,1,.45],22.,sd+1,3); fin=vnoise(X,70.,sd+2,2); n=(big-.5)*1.05+(med-.5)*.85+(fin-.5)*.35; p=c+K['patch']*n*1.55*sm(.02,.25,c); return np.clip(sm(.18,.80,p),0,1)
def flow(h):
    """fur direction carried from the canonical body to this human's surface"""
    import mh; import vhead_v3 as vhead; g=masks()['flow'].copy(); N=mh.normals(h.V[:NB],mh.BODY); 
    if hasattr(h,'vh'): m,gh=vhead.facemask(h); w=sm(.3,.8,base()['head'])[:,None]; g=g*(1-w)+gh*w
    return nrm(g-N*(g*N).sum(1)[:,None])
class Subdiv:
    """S1/S2: Catmull-Clark matrix of mh.BODY without scipy; use as S@array (13380 or more rows in, fine vertices out). .F fine quads"""
    def __init__(s,level): d=np.load(_R+f'lib/skin3_S{level}.npz'); s.ptr,s.idx,s.val,s.F,s.n=d['ptr'],d['idx'],d['val'].astype(float),d['F'],int(d['n']); s.shape=(len(s.ptr)-1,s.n)
    def __matmul__(s,a): a=np.asarray(a,float)[:s.n]; v=a[s.idx]*(s.val if a.ndim==1 else s.val[:,None]); return np.add.reduceat(v,s.ptr[:-1],axis=0)
def subdiv(level): return Subdiv(level)
def _ap(S,a,idx=None): a=np.asarray(a,float); a=a if S is None else np.asarray(S@a); return a if idx is None else a[idx]
def attach(ob,h,kind='red',S=None,offset=0,idx=None):
    """s3_co canonical coordinates (m), s3_a..s3_d packed masks, vh_co/vh_mask when h has a vhead"""
    from core import attr
    n=len(ob.data.vertices); b,k=base(),masks(); P=lambda x:np.concatenate([np.zeros((offset,)+x.shape[1:]),x,np.zeros((max(0,n-offset-len(x)),)+x.shape[1:])])[:n]
    pk=lambda *q:P(_ap(S,np.stack([k[i] if isinstance(i,str) else i for i in q],1),idx)); w=lambda nm,a:attr(ob,nm,a,'FLOAT_VECTOR') if nm not in ob.data.attributes else ob.data.attributes[nm].data.foreach_set('vector',a.astype(np.float32).ravel())
    w('s3_co',P(_ap(S,b['X'],idx))); w('s3_a',pk('joint','fold','palm')); w('s3_b',pk('nail','sweat','sun')); w('s3_c',pk('dirt','nipple','knuckle')); w('s3_d',pk(coverage(kind),b['head'],'sole')); w('s3_e',pk('navel',b['farm']+b['hand']+b['foot']+.6*b['shin'],'belly'))
    w('s3_f',P(np.stack([veinmask(h,S) if idx is None else veinmask(h,S)[idx]]*3,1)))
    if hasattr(h,'vh'):
        import vhead_v3 as vhead; m,_=vhead.facemask(h); m2=m*sm(.4,.9,b['head']); w('vh_co',P(_ap(S,vhead.coords(h),idx))); a=P(_ap(S,m2,idx)); attr(ob,'vh_mask',np.clip(a,0,1)) if 'vh_mask' not in ob.data.attributes else None
    return ob
_L={}
def _lines():
    """veins, tendons and folds as polylines on the canonical left side: (points, half width mm, height mm, group)"""
    if _L: return _L['l']
    b=base(); X,N,J=b['X'],b['N'],b['J']; L=[]; lf=X[:,0]>0
    def lm(a,c,t,ang,g):
        P0,P1=J['l-'+a],J['l-'+c]; e=P1-P0; l=np.linalg.norm(e); d=e/l; f=nrm(v(0,-1,0)-d*(v(0,-1,0)@d)); o=np.cross(d,f); o=o if o@v(1,0,.4)>0 else -o; r=X-P0; tt=r@d/l; q=r-(r@d)[:,None]*d; R=np.linalg.norm(q,axis=1); dr=f*math.cos(math.radians(ang))+o*math.sin(math.radians(ang)); w=np.where(lf&(b[g]>.4)&(R<.11),np.exp(-((tt-t)/.035)**2)*np.clip((q@dr)/(R+1e-9),0,1)**60,0); return (w@X)/w.sum() if w.sum()>1e-6 else P0+e*t+dr*.03
    def add(pts,w,h,g): L.append((np.array(pts),w,h,g))
    fo=lambda *k:[lm('elbow','hand',t,a,'farm') for t,a in k]; ua=lambda *k:[lm('shoulder','elbow',t,a,'uarm') for t,a in k]; sh=lambda *k:[lm('knee','ankle',t,a,'shin') for t,a in k]
    add(ua((.35,0),(.6,8),(.85,18))+fo((.05,10)),2.6,1.5,'vein'); add(fo((.05,-20),(.3,8),(.55,40),(.8,70),(1.,85)),2.3,1.5,'vein'); add(fo((.08,30),(.35,62),(.6,88),(.9,105)),2.0,1.3,'vein'); add(fo((.3,8),(.5,-22),(.75,-30),(.95,-20)),1.8,1.1,'vein'); add(fo((.35,62),(.52,42)),1.6,1.0,'vein'); add(fo((.6,88),(.75,68)),1.6,1.0,'vein')
    add(sh((.15,55),(.4,-30),(.7,-50),(.95,-60)),2.4,1.2,'vein'); add(sh((.4,-30),(.55,30),(.8,45)),1.9,.9,'vein')
    pn=masks()['palmN']; W=J['l-hand']; hs=b['hand']>.6
    def sk(p,off=0.): q=p-pn*.02; k=np.where(hs&lf&(N@-pn>.2),np.exp(-(np.linalg.norm(X-q,axis=1)/.007)**2),0); return (k@X)/k.sum() if k.sum()>1e-9 else q
    for i in(2,3,4,5): K=J[f'l-finger-{i}-1']; add([sk(W+(K-W)*t) for t in(.10,.35,.6,.85,1.)],1.9,1.15,'tendon')
    for i,j in((2,3),(3,4),(4,5)): A,B=J[f'l-finger-{i}-1'],J[f'l-finger-{j}-1']; m=(A+B)/2; add([sk(m),sk(W+(m-W)*.72+v(0,0,0)),sk(W+(m-W)*.45+(A-B)*.25),sk(W+(m-W)*.12)],1.7,1.2,'vein')
    for i in(2,3,4,5):
        for j in(1,2,3): add([sk(J[f'l-finger-{i}-{j}'])]*2,5.0 if j==1 else 3.8,1.5 if j==1 else .9,'knuckle')
    F_=J['l-foot-1']; An=J['l-ankle']; ft=b['foot']>.5
    def fs(p): k=np.where(ft&lf&(N[:,2]>.2),np.exp(-(np.linalg.norm((X-p)*[1,1,.3],axis=1)/.009)**2),0); return (k@X)/k.sum() if k.sum()>1e-9 else p
    for i in(1,2,3,4,5): T=J[f'l-toe-{i}-1']; add([fs(An+(T-An)*t) for t in(.35,.6,.85,1.)],2.0,1.2,'tendon')
    add([fs(An+v(.01,-.03,0)),fs(An+v(.015,-.07,0)),fs(An+v(-.01,-.10,0))],2.2,1.2,'vein')
    # folds: neck rings, waist, front of the elbow, armpit line, groin
    fz=lambda x,z,fr=1:(lambda k:(k@X)/k.sum())(np.where(((N[:,1]<-.05) if fr else (N[:,1]>.05))&(b['torso']+b['neck']>.5),np.exp(-(((X[:,0]-x)/.007)**2+((X[:,2]-z)/.007)**2)),1e-30)); nz=J['neck'][2]
    for q,h in((.012,-.9),(.030,-.6)): add([fz(x,nz+q+.12*x) for x in(-.001,.02,.038)],1.8,h,'fold')
    for z,h in((.085,-1.2),(.150,-.7)): add([fz(x,z+.10*x) for x in(-.001,.03,.06,.09)],2.6,h,'fold')
    # torso: midline, outer edge and cross grooves of the rectus, ribs of the serratus, front edge of the lat, pec underline
    sd=lambda y,z:(lambda k:(k@X)/k.sum())(np.where((N[:,0]>.35)&(b['torso']>.5),np.exp(-(((X[:,1]-y)/.009)**2+((X[:,2]-z)/.009)**2)),1e-30))
    add([fz(.0005,z) for z in(.43,.39,.35,.32)],5.,-1.0,'muscle'); add([fz(.0005,z) for z in(.300,.26,.22,.185)],5.,-2.0,'muscle'); add([fz(x,z) for x,z in((.060,.292),(.066,.235),(.063,.17),(.049,.10),(.032,.06))],8.5,-2.6,'muscle')
    for z,c in((.262,.012),(.216,.005),(.172,.0)): add([fz(x,z+c*(x/.05)) for x in(.004,.028,.054)],5.,-1.9,'muscle')
    for z in(.284,.240,.195): add([fz(.031,z),fz(.0325,z)],15.,2.0,'muscle')
    add([fz(x,z) for x,z in((.016,.330),(.050,.318),(.085,.326),(.112,.355))],8.,-1.4,'muscle')
    for i in range(4): z=.330-.027*i; add([sd(-.052+.004*i,z-.006),sd(-.022+.004*i,z+.010)],8.5,1.6,'muscle')
    for i in range(3): z=.225-.032*i; add([sd(-.012,z+.018),sd(-.045,z),fz(.080,z-.010)],10.,1.6,'muscle')
    add([sd(.028,.385),sd(.022,.33),sd(.022,.28),sd(.032,.225)],12.,3.2,'muscle'); add([sd(.002,.375),sd(.000,.325),sd(.004,.275)],7.,-1.8,'muscle')
    add(fo((.0,-55),(.0,-15),(.0,25)),2.2,-1.1,'fold'); add(ua((.96,-45),(.96,-10),(.96,20)),1.8,-.7,'fold'); _L['l']=L; return L
def veinmask(h,S=None):
    """0..1 along the drawn veins, fine vertices"""
    b=base(); X=_ap(S,b['X']); M=X*1.; M[:,0]=np.abs(M[:,0]); D=np.zeros(len(X)); w0=.0032 if len(X)<100000 else .0022
    for P,w,ht,g in _lines():
        if g!='vein': continue
        i=np.nonzero(((M>P.min(0)-.02)&(M<P.max(0)+.02)).all(1))[0]
        if not len(i): continue
        y=M[i]; bd=np.full(len(i),9.)
        for a,c in zip(P[:-1],P[1:]): e=c-a; t=np.clip((y-a)@e/(e@e+1e-12),0,1); bd=np.minimum(bd,np.linalg.norm(y-a-t[:,None]*e,axis=1))
        D[i]=np.maximum(D[i],np.exp(-((bd+.0012*(vnoise(y,60.,9)-.5))/max(w/1000,w0))**2))
    return D
def detail(h,kind='red',S=None,groups=('vein','tendon','knuckle','fold','muscle'),grip=0.,muscle=1.):
    """relief in human metres along the outward normal"""
    b,k=base(),masks(); X=_ap(S,b['X']); q=lambda n:_ap(S,k[n]); K=KIND[kind]; M=X*1.; M[:,0]=np.abs(M[:,0]); amp=dict(vein=1.35*K['vein'],muscle=muscle*dict(ram=.55,kumbha=.45,elder=.25,blond=.6).get(kind,1.),tendon=(.55+.45*min(K['vein'],1.2))*(.62+.38*grip),knuckle=1.,fold=.6+.8*K['age']); D=np.zeros(len(X)); D2=D.copy(); hd=q('knuckle')*0+_ap(S,b['head'])
    for P,w,ht,g in _lines():
        if g not in groups: continue
        w=w/1000; lo,hi=P.min(0)-.02,P.max(0)+.02; i=np.nonzero(((M>lo)&(M<hi)).all(1))[0]; 
        if not len(i): continue
        bd=np.full(len(i),9.); y=M[i]
        for a,c in zip(P[:-1],P[1:]): e=c-a; t=np.clip((y-a)@e/(e@e+1e-12),0,1); bd=np.minimum(bd,np.linalg.norm(y-a-t[:,None]*e,axis=1))
        if g=='vein': bd=bd+.0012*(vnoise(y,60.,9)-.5)
        z=ht/1000*np.exp(-(bd/w)**2)*amp[g]
        if ht>0: D[i]=np.maximum(D[i],z)
        else: D2[i]=np.minimum(D2[i],z)
    D=D+D2
    return D*(1-sm(.3,.8,hd))-.0045*q('navel')+.0012*q('nipple')+.0007*np.clip(q('nail'),0,1)
def body_material(M=None,kind='red',unit=1.,age=None,wet=None,haze=1.,name=None,tilak=0.):
    """skin for the whole body, face included. Noise frequencies are per human metre, with extra finer layers for giants"""
    import bpy
    from mats import mat
    K=KIND[kind]; name=name or 'S3V3_skin_'+kind; age=K['age'] if age is None else age; wet=K['wet'] if wet is None else wet
    if name in bpy.data.materials: m=bpy.data.materials[name]
    else:
        m,n=mat(name); p=n.attr('s3_co','Vector'); at=lambda a:n.sep(n.attr(a,'Vector')); jo,fo,pa=at('s3_a'); na,sw,su=at('s3_b'); di,ni,kn=at('s3_c'); cv,hd,so=at('s3_d'); nv,lb,be=at('s3_e'); D,Md,Lt,Rd=K['skin']; sc=lambda c,s:tuple(x*s for x in c)
        big=n.noise(p,9.,5,.6,.4); mid=n.noise(p,42.,5,.62,.6); fine=n.noise(p,230.,4,.62); warp=n.vm('ADD',p,n.vm('SCALE',n.n('TexNoise',{'Vector':p,'Scale':14.,'Detail':2.},out=1),scale=.03))
        c=n.mix(n.mr(big,.30,.70),D,Md); c=n.mix(n.mr(mid,.42,.76)*.60,c,Lt); red=((jo*.55+su*.60*n.mr(n.noise(p,13.,4,.65,.8),.38,.62)+kn*.35)*n.mr(mid,.25,.65)).clamp(); c=n.mix((red*1.1).clamp(),c,Rd); c=n.mix((pa+so).clamp()*.55,c,sc(Lt,1.15)); c=n.mix(be*.25,c,Lt)
        ed=n.voro(warp,31.,'DISTANCE_TO_EDGE'); ve=n.mr(ed,.0,.075,1.,0.)*n.mr(n.noise(p,8.,3),.46,.60)*lb*K['vein']; dv=n.sep(n.attr('s3_f','Vector'))[0]*min(1.2,K['vein']); c=n.mix((ve*.30+dv*.50).clamp(),c,(Md[0]*.50,Md[1]*.72,Md[2]*.85))                      # veins under the skin
        fr=n.mr(n.voro(p,120.),.12,.30,1.,0.)*n.mr(n.noise(p,21.,3),.48,.66)*(su*.8+.25).clamp(); fr2=n.mr(n.voro(p,260.),.14,.30,1.,0.)*n.mr(n.noise(p,14.,3),.44,.60)*(su+.35).clamp(); c=n.mix(((fr*.9+fr2*.75)*K['freck']*1.35).clamp()*.85,c,sc(D,.70)); c=n.mix(fo*.55,c,sc(D,.62)); c=n.mix(ni*.85,c,sc(Rd,.62)); c=n.mix(nv*.8,c,sc(D,.5)); c=n.mix(na*.7,c,tuple(.45*x+.55*y for x,y in zip(Lt,(.42,.27,.19))))
        dn=n.mr(n.noise(p,26.,6,.7,.5),.44,.68); dm=((di*.75+.16)*dn*K['dirt']).clamp(); c=n.mix(dm*.75,c,(.060,.043,.028)); cr=n.voro(n.vm('MULTIPLY',warp,(1.,1.,.45)),7.,'DISTANCE_TO_EDGE'); sr=n.mr(cr,0.,.007,1.,0.)*n.mr(n.noise(p,6.,2),.58,.66)*K['scar']; c=n.mix(sr*.6,c,tuple(min(1,x*1.5) for x in Lt))
        c=n.mix(cv*.45*(1.-hd),c,sc(D,.70))                                                                                                                                           # skin is darker where fur grows
        # relief, millimetres of a human body: plates of fine skin lines, pores, creases at joints, wrinkles
        gs=3.2 if unit>5 else 1.; pl=n.voro(warp,430.*gs,'DISTANCE_TO_EDGE'); pl2=n.voro(n.vm('MULTIPLY',p,(1.,1.,1.6)),150.*gs,'DISTANCE_TO_EDGE'); po=n.voro(p,620.*gs); kr=n.n('TexNoise',{'Vector':n.vm('MULTIPLY',p,(40.,40.,190.)),'Scale':1.,'Detail':4.,'Roughness':.6,'Distortion':1.2}); h=n.mr(pl,0.,.22)*(.12/gs**.5)+n.mr(pl2,0.,.10)*((.045+age*.14+jo*.26)/gs**.7)-n.mr(po,.05,.30,1.,0.)*.12+mid*.8+fine*.28+ve*1.1+sr*.30+kr*(jo*.55+fo*.35+age*.25)+na*0.
        if unit>5: g=n.noise(p,unit*22.,5,.66); g2=n.voro(p,unit*30.,'DISTANCE_TO_EDGE'); h=h+(g*.10+n.mr(g2,0.,.12)*.035); c=n.mix(n.mr(g,.35,.75)*.30,c,sc(D,.75))
        smth=1.-na*.85; ro=n.mr(mid,.3,.7,.62,.78)+dm*.18-na*.20; wm=((sw*.75+.12+su*.15)*n.mr(n.noise(p,17.,6,.68),.47,.60)*wet*2.4).clamp(); fm=n.attr('vh_mask')*n.mr(hd,.4,.8)
        # the face takes its colours and relief from the vhead maps
        import vhead_v3 as vhead; fc,fh=vhead.face_nodes(n,K,age,tilak); c=n.mix(fm,c,fc); hh=h*smth*(1.-fm)+fh*fm; ro=ro-wm*.26
        n.out(n.pbsdf(c,ro,n.bump(hh,1.,.001*unit),Specular_IOR_Level=.34,Coat_Weight=(wm*.75).clamp(),Coat_Roughness=.20,Subsurface_Weight=.0 if unit>5 else .10,Subsurface_Radius=(1.,.35,.18),Subsurface_Scale=.006*unit)); vhead._wrap(m,haze)
    if M is not None: M[name]=m
    return m
def hair_material(M=None,kind='red',unit=1.,haze=1.,name=None,bright=1.):
    """dark root to lighter tip, per-strand and per-clump variation; attributes u (0..1 along), rnd, clr written by fur()/hair()"""
    import bpy
    from mats import mat
    K=KIND[kind]; name=name or 'S3V3_hair_'+kind
    if name in bpy.data.materials: m=bpy.data.materials[name]
    else:
        import vhead_v3 as vhead
        m,n=mat(name); u=n.n('HairInfo',out='Intercept'); r=n.attr('rnd'); cl=n.attr('clr'); R,T=K['hair']; c=n.mix(n.mr(u,.05,.95),tuple(x*bright for x in R),tuple(x*bright for x in T)); c=n.vm('SCALE',c,scale=n.mr(r,0.,1.,.55,1.40,False)*n.mr(cl,0.,1.,.62,1.35,False)); b=n.n('BsdfHairPrincipled',{'Color':c},parametrization='COLOR')
        for a,x in(('Roughness',.46),('Radial Roughness',.62),('Random Roughness',.25),('Coat',0.),('IOR',1.36)):
            if a in b.n.inputs: b.n.inputs[a].default_value=x
        n.out(b); vhead._wrap(m,haze)
    if M is not None: M[name]=m
    return m
# ------------------------------------------------------------------ strands
def _tri(F): F=np.asarray(F); T=np.concatenate([F[:,[0,1,2]],F[:,[0,2,3]]]) if F.shape[1]==4 else F; return T[(T[:,1]!=T[:,2])&(T[:,0]!=T[:,2])]
def _near(P,Q,ch=1500):
    o=np.zeros(len(P),int); q2=(Q**2).sum(1)
    for i in range(0,len(P),ch): p=P[i:i+ch]; o[i:i+ch]=(q2-2*p@Q.T).argmin(1)
    return o
class Bed:
    """scalp or pelt: scatter roots on triangles and grow strands. X vertices, T triangles, N normals (metres of a human)"""
    def __init__(s,X,T,seed=0): s.X,s.T=np.asarray(X,float),T; a,b,c=s.X[T[:,0]],s.X[T[:,1]],s.X[T[:,2]]; cr=np.cross(b-a,c-a); s.ar=np.linalg.norm(cr,axis=1)*.5; N=np.zeros_like(s.X); [np.add.at(N,T[:,k],cr) for k in range(3)]; s.N=nrm(N); s.rs=np.random.RandomState(seed); s.out=[]
    def grow(s,per_cm2,dens,length,flow,K=6,clump=20,tight=.7,rad=.05,lift=.3,wave=0.,freq=1.3,curl=0.,grav=0.,jit=.08,cj=.22,cap=900000,taper=.12,keep=None):
        """per_cm2 strands per cm2 where dens=1; length metres; clump strands per clump; tight 0..1 pull to the clump at the tip; rad root radius in mm"""
        rs=s.rs; w=s.ar*np.clip(dens[s.T].mean(1),0,1)*1e4*per_cm2; n=int(min(cap,w.sum())); 
        if n<8: return
        t=np.searchsorted(np.cumsum(w)/w.sum(),rs.rand(n)).clip(0,len(s.T)-1); a,b=rs.rand(n),rs.rand(n); k=a+b>1; a[k],b[k]=1-a[k],1-b[k]; T=s.T[t]; at=lambda q:(q[T[:,0]].T*(1-a-b)+q[T[:,1]].T*a+q[T[:,2]].T*b).T
        p=at(s.X); nn=nrm(at(s.N)); f=nrm(at(flow)); l=at(length)*rs.uniform(.55,1.15,n); nc=max(1,n//clump); ci=rs.choice(n,nc,False); 
        o=np.argsort(p[ci,2]); ci=ci[o]; cz=p[ci,2]; id_=np.zeros(n,int); od=np.argsort(p[:,2]); win=.03 if nc>400 else 9.
        for i in range(0,n,2500): q=od[i:i+2500]; lo,hi=np.searchsorted(cz,p[q[0],2]-win),np.searchsorted(cz,p[q[-1],2]+win); lo,hi=(0,nc) if hi-lo<4 else (lo,hi); id_[q]=lo+_near(p[q],p[ci[lo:hi]])
        l=np.minimum(l*.45+l[ci][id_]*.55,l*1.35); rc=rs.normal(size=(nc,3))[id_]; ph=rs.uniform(0,6.283,(nc,3))[id_]; fq=rs.uniform(.75,1.3,nc)[id_]*freq; own=rs.normal(size=(n,3)); d=nrm(f+nn*lift+rc*cj+own*jit); st=(l/(K-1))[:,None]; Q=np.zeros((n,K,3)); Q[:,0]=p-nn*.0006; e1=nrm(np.cross(f,nn)); e2=np.cross(f,e1)
        for j in range(1,K):
            x=j/(K-1); wv=wave*np.sin(ph+x*6.283*fq[:,None]*np.array([1.,.9,1.1])); dd=d*(1-.6*x)+f*(.25+.6*x)+wv*(.25+x)-np.array([0,0,grav])*x
            if curl: an=ph[:,:1]+x*6.283*fq[:,None]*l[:,None]/.055; dd=nrm(dd)+curl*(e1*np.cos(an)+e2*np.sin(an))
            Q[:,j]=Q[:,j-1]+nrm(dd)*st
            c=((Q[:,j]-p)*nn).sum(1); Q[:,j]+=nn*np.maximum(.0012*x-c,0)[:,None]*np.exp(-np.linalg.norm(Q[:,j]-p,axis=1)/.03)[:,None]
        cc=Q[ci][id_]; x=np.linspace(0,1,K)[None,:,None]; Q=cc+(Q-cc)*(1-tight*x**.8); Q[:,0]=p-nn*.0006; s.out.append(dict(Q=Q,T=T,a=a,b=b,r=rad/1000*np.linspace(1,taper,K)[None]*rs.uniform(.7,1.3,(n,1)),rnd=rs.rand(n),clr=rs.rand(nc)[id_]))
    def drape(s,per_cm2,dens,length,flow,K=24,clump=40,tight=.6,rad=.08,lift=.3,wave=.1,freq=1.2,curl=0.,grav=1.,stiff=.5,cj=.12,jit=.0012,cap=420000,taper=.25,gap=.004,seedflow=None,target=None):
        """long hair: guides grow over the skin with gravity and collision, strands follow their guide. gap: thickness of the hair layer (m); target: point the hair is combed to"""
        rs=s.rs; w=s.ar*np.clip(dens[s.T].mean(1),0,1)*1e4*per_cm2; n=int(min(cap,w.sum()))
        if n<20: return
        t=np.searchsorted(np.cumsum(w)/w.sum(),rs.rand(n)).clip(0,len(s.T)-1); a,b=rs.rand(n),rs.rand(n); k=a+b>1; a[k],b[k]=1-a[k],1-b[k]; T=s.T[t]; at=lambda q:(q[T[:,0]].T*(1-a-b)+q[T[:,1]].T*a+q[T[:,2]].T*b).T; p=at(s.X); nn=nrm(at(s.N)); f=nrm(at(flow)); l=at(length); m=max(6,n//clump); g=rs.choice(n,m,False); id_=np.zeros(n,int)
        for i in range(0,n,3000): id_[i:i+3000]=_near(p[i:i+3000],p[g])
        col=np.nonzero((s.X[:,2]>p[:,2].min()-length.max()*1.05)&(getattr(s,'nocol',np.zeros(len(s.X)))<.3))[0]; sf=(at(np.broadcast_to(stiff,(len(s.X),)).astype(float))[g])[:,None]; col=col[::max(1,len(col)//9000)]; CX,CN=s.X[col],s.N[col]; G=np.zeros((m,K,3)); G[:,0]=p[g]; gl=l[g]*rs.uniform(.8,1.12,m); d=nrm(f[g]+nn[g]*lift+rs.normal(size=(m,3))*cj); ph=rs.uniform(0,6.283,(m,3)); fq=rs.uniform(.75,1.3,m)*freq; st=gl/(K-1); th=gap*rs.rand(m)
        if target is not None: d=nrm(nrm(target-G[:,0])+nn[g]*.05)
        for j in range(1,K):
            x=j/(K-1); goal=f[g]*sf*(1-.65*x)+np.array([0,0,-grav])*(.12+x)*(1/(1+.6*sf)) if target is None else nrm(target-G[:,j-1]); tk=.28 if target is None else .60; d=nrm(d*(1-tk)+nrm(goal)*tk+wave*.35*np.sin(ph+x*6.283*fq[:,None]*np.array([1.,.8,1.2]))); y=G[:,j-1]+d*st[:,None]
            for _ in range(2): i=_near(y,CX); h_=((y-CX[i])*CN[i]).sum(1); need=th*min(1,x*5)+.0022; fix=np.clip(need-h_,0,.02)*(np.linalg.norm(y-CX[i],axis=1)<.05); y=y+CN[i]*fix[:,None]
            d=nrm(y-G[:,j-1]); G[:,j]=G[:,j-1]+d*st[:,None]
            if target is not None: nr=np.linalg.norm(target-G[:,j-1],axis=1)<np.maximum(st*1.3,.007); G[nr,j]=G[nr,j-1]*.5+target*.5
        for _ in range(5): G[:,1:-1]=.5*G[:,1:-1]+.25*(G[:,2:]+G[:,:-2])
        x=np.linspace(0,1,K); lf=np.clip(rs.normal(.92,.12,n),.45,1.08); gi=G[id_]; u=np.clip(x[None]*lf[:,None],0,1)*(K-1); i0=np.minimum(u.astype(int),K-2); fr=(u-i0)[:,:,None]; R=np.arange(n)[:,None]; Q=gi[R,i0]*(1-fr)+gi[R,i0+1]*fr; off=p-p[g][id_]; Q=Q+off[:,None]*(1-tight*x[None,:,None]**.7); own=rs.uniform(0,6.283,(n,3)); Q+=jit*np.sin(own[:,None]+x[None,:,None]*rs.uniform(5,16,(n,1,1)))*np.sqrt(x)[None,:,None]
        if curl: tg=nrm(np.gradient(gi,axis=1)); e1=nrm(np.cross(tg,np.array([.3,.9,.2]))); e2=np.cross(tg,e1); an=ph[id_][:,:1]+x[None]*l[:,None]/.045*6.283*rs.uniform(.92,1.08,(n,1)); A=curl*np.minimum(x*4,1)[None,:,None]; Q+=A*(e1*np.cos(an)[:,:,None]+e2*np.sin(an)[:,:,None])
        fly=rs.rand(n)<(.05 if target is None else .012); Q[fly]+=(rs.normal(size=(fly.sum(),3))*(.012 if target is None else .006))[:,None]*(x**1.5)[None,:,None]; Q[:,0]=p-nn*.0006; s.out.append(dict(Q=Q,T=T,a=a,b=b,r=rad/1000*np.linspace(1,taper,K)[None]*rs.uniform(.7,1.3,(n,1)),rnd=rs.rand(n),clr=rs.rand(m)[id_]))
def _budget(parts,points,name='hair',imp=None,kmin=4,kmax=12):
    """thin the strands to about `points` control points in all: fewer points per strand first, then fewer strands; those that stay get thicker so that the covered area stays the same.
    imp(roots [n,3]) -> relative importance per strand: where it is high more strands stay and they stay finer"""
    n0=sum(len(p['Q']) for p in parts); p0=sum(p['Q'].shape[0]*p['Q'].shape[1] for p in parts)
    if not points or p0<=points: print(f'{name}: {n0} strands, {p0} points'); return parts
    ln=[float(np.linalg.norm(np.diff(p['Q'][:200],axis=1),axis=2).sum(1).mean()) for p in parts]; k=[int(np.clip(round(3+l*70),kmin,min(kmax,p['Q'].shape[1]))) for l,p in zip(ln,parts)]
    w=[(np.ones(len(p['Q'])) if imp is None else imp(p['Q'][:,0]))*(.35 if l<.016 and imp is None else .55 if l<.016 else 1.) for l,p in zip(ln,parts)]; lo,hi=0.,3.
    for _ in range(40):
        m=(lo+hi)/2; tot=sum(np.minimum(m*a,1).sum()*b for a,b in zip(w,k)); lo,hi=(m,hi) if tot<points else (lo,m)
    out=[]; big=1.
    for p,a_,kk in zip(parts,w,k):
        n=len(p['Q']); pr=np.minimum(lo*a_,1); pr=np.maximum(pr,min(1.,24/n)); i=np.nonzero(np.random.RandomState(n).rand(n)<pr)[0]
        if not len(i): continue
        g=np.minimum(pr[i]**-.86,5. if a_.max()<2.6 and np.linalg.norm(np.diff(p['Q'][:50],axis=1),axis=2).sum(1).mean()<.016 else 16.); big=max(big,float(g.max())); K=p['Q'].shape[1]; u=np.linspace(0,1,kk)*(K-1); a=np.minimum(u.astype(int),K-2); t=u-a; Q=p['Q'][i]; Q=Q[:,a]*(1-t)[None,:,None]+Q[:,a+1]*t[None,:,None]; R=np.broadcast_to(p['r'],p['Q'].shape[:2])[i]; R=(R[:,a]*(1-t)+R[:,a+1]*t)*g[:,None]; out.append(dict(p,Q=Q,T=p['T'][i],a=p['a'][i],b=p['b'][i],r=R,rnd=p['rnd'][i],clr=p['clr'][i]))
    print(f"{name}: {n0} strands, {p0} points -> {sum(len(p['Q']) for p in out)} strands, {sum(p['Q'].shape[0]*p['Q'].shape[1] for p in out)} points, thickest x{big:.1f}"); return out
def thin(ob,points):
    """same budget for a fur or hair object that already exists (also one made by skin3_v2): replaces its curves in place, keeps material, binding and wind"""
    import bpy
    cu=ob.data; n=len(cu.curves); off=np.empty(n+1,np.int32); cu.curve_offset_data.foreach_get('value',off); ct=np.diff(off); N=int(off[-1]); X=np.empty(N*3,np.float32); cu.attributes['position'].data.foreach_get('vector',X); X=X.reshape(-1,3); g=lambda k,m,t:(lambda a:(cu.attributes[k].data.foreach_get('value',a),a)[1])(np.empty(m,t)); R=g('radius',N,np.float32); T=np.stack([g('t%d'%i,n,np.int32) for i in range(3)],1); A={k:g(q,n,np.float32) for k,q in(('a','ba'),('b','bb'),('rnd','rnd'),('clr','clr'))}; P=[]; big=float(np.abs(X).max()); un=max(1.,big/.6) if big>3 else 1.
    st=np.r_[0,np.nonzero(np.diff(ct))[0]+1,n]                      # runs of strands with equal point count = the layers they were grown in
    for i,j in zip(st[:-1],st[1:]): K=int(ct[i]); q=slice(off[i],off[j]); P.append(dict(Q=X[q].reshape(-1,K,3)/un,T=T[i:j],r=R[q].reshape(-1,K),**{k:v_[i:j] for k,v_ in A.items()}))
    P=_budget(P,points,ob.name); new=bpy.data.hair_curves.new(cu.name+'_thin'); new.add_curves([p['Q'].shape[1] for p in P for _ in range(len(p['Q']))]); new.attributes['position'].data.foreach_set('vector',(np.concatenate([p['Q'].reshape(-1,3) for p in P])*un).astype(np.float32).ravel()); r=new.attributes.get('radius') or new.attributes.new('radius','FLOAT','POINT'); r.data.foreach_set('value',np.concatenate([p['r'].ravel() for p in P]).astype(np.float32)); T=np.concatenate([p['T'] for p in P]); [new.attributes.new('t%d'%i,'INT','CURVE').data.foreach_set('value',T[:,i].astype(np.int32)) for i in range(3)]
    for k,q in(('ba','a'),('bb','b'),('rnd','rnd'),('clr','clr')): new.attributes.new(k,'FLOAT','CURVE').data.foreach_set('value',np.concatenate([p[q] for p in P]).astype(np.float32))
    [new.materials.append(m) for m in cu.materials]; ob.data=new
    if cu.users==0: bpy.data.hair_curves.remove(cu)
    return ob
def _curves(name,parts,ob,unit,coll,mat,wind=0.,wind_dir=(-1.,.3,.25),rest=None):
    """Curves object whose strands ride on ob's evaluated triangles (rest offsets in the triangle frame)"""
    import bpy; from gn import G
    cu=bpy.data.hair_curves.new(name); sz=[p['Q'].shape[1] for p in parts for _ in range(len(p['Q']))]; cu.add_curves(sz); X=np.empty(len(ob.data.vertices)*3,np.float32); ob.data.vertices.foreach_get('co',X); X=X.reshape(-1,3).astype(float) if rest is None else np.asarray(rest,float)*unit; off=[]
    for p in parts: a,b,c=(X[p['T'][:,i]] for i in range(3)); e=nrm(b-a); n=nrm(np.cross(e,c-a)); R=np.stack([e,np.cross(n,e),n],2); root=a+(b-a)*p['a'][:,None]+(c-a)*p['b'][:,None]; off.append(np.einsum('nji,nkj->nki',R,p['Q']*unit-root[:,None]).reshape(-1,3))
    cu.attributes['position'].data.foreach_set('vector',np.concatenate(off).astype(np.float32).ravel()); r=cu.attributes.get('radius') or cu.attributes.new('radius','FLOAT','POINT'); r.data.foreach_set('value',np.concatenate([(np.broadcast_to(p['r'],p['Q'].shape[:2])*unit).ravel() for p in parts]).astype(np.float32))
    T=np.concatenate([p['T'] for p in parts]); [cu.attributes.new('t%d'%i,'INT','CURVE').data.foreach_set('value',T[:,i].astype(np.int32)) for i in range(3)]
    for k,q in(('ba','a'),('bb','b'),('rnd','rnd'),('clr','clr')): cu.attributes.new(k,'FLOAT','CURVE').data.foreach_set('value',np.concatenate([p[q] for p in parts]).astype(np.float32))
    o=bpy.data.objects.new(name,cu); (coll or bpy.context.scene.collection).objects.link(o); cu.materials.append(mat); g=G(name+'_ride'); oi=g.node('GeometryNodeObjectInfo',{},out='Geometry',transform_space='RELATIVE'); oi.n.inputs[0].default_value=ob; pos=g.node('GeometryNodeInputPosition')
    P=[g.node('GeometryNodeSampleIndex',{'Geometry':oi,'Value':pos,'Index':g.attr('t%d'%i,'INT')},data_type='FLOAT_VECTOR',domain='POINT') for i in range(3)]; e1,e2=g.vm('SUBTRACT',P[1],P[0]),g.vm('SUBTRACT',P[2],P[0]); e=g.vm('NORMALIZE',e1); nn=g.vm('NORMALIZE',g.vm('CROSS_PRODUCT',e,e2)); bt=g.vm('CROSS_PRODUCT',nn,e); x,y,z=g.sep(pos); q=g.vm('ADD',g.vm('ADD',P[0],g.vm('SCALE',e1,scale=g.attr('ba'))),g.vm('SCALE',e2,scale=g.attr('bb'))); q=g.vm('ADD',q,g.vm('ADD',g.vm('ADD',g.vm('SCALE',e,scale=x),g.vm('SCALE',bt,scale=y)),g.vm('SCALE',nn,scale=z))); 
    if wind:                                         # gusts travel through the hair; amplitude grows with length and toward the tip
        t=g.sec(); w=g.node('GeometryNodeSplineParameter',out='Factor'); ln=g.node('GeometryNodeSplineLength',out='Length'); wx,wy,wz=g.sep(q); k=1./unit; ph=g.attr('clr')*5.; gu=((wx*.9*k+wy*1.3*k+wz*1.1*k)*3.-t*1.7).sin()*.5+((wy*2.1*k-wz*1.7*k)*4.-t*2.9+ph).sin()*.25+.62; sw=g.vec((wz*7.*k-t*3.7+ph).sin(),(wx*8.*k-t*3.1+ph).sin(),(wy*7.*k-t*4.3+ph).sin()); amp=w*w*ln*wind; q=g.vm('ADD',q,g.vm('ADD',g.vm('SCALE',tuple(nrm(np.array(wind_dir,float))),scale=amp*gu*.45),g.vm('SCALE',sw,scale=amp*.10)))
    g.out(g.node('GeometryNodeSetPosition',{'Geometry':g.inp,'Position':q})); g.apply(o); return o
def _bed(ob,h,S,unit,seed,rest=None):
    me=ob.data; X=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',X); me.calc_loop_triangles(); T=np.empty(len(me.loop_triangles)*3,np.int32); me.loop_triangles.foreach_get('vertices',T); return Bed(X.reshape(-1,3)/unit if rest is None else np.asarray(rest,float)[:len(X)//3],T.reshape(-1,3),seed)
def fur(ob,h,kind='red',M=None,density=1.,length=1.,seed=0,coll=None,S=None,unit=1.,tier=('under','guard','fly'),mask=None,wind=0.,wind_dir=(-1.,.3,.25),rest=None,points=None):
    """body fur in three levels. ob: body mesh in rest pose (h.V*unit, optionally subdivided with S). mask: extra per base-vertex density factor (e.g. 0 under cloth)"""
    b=_bed(ob,h,S,unit,seed+11,rest); n=len(b.X); f=lambda a:(lambda q:np.concatenate([q,np.zeros((max(0,n-len(q)),)+q.shape[1:])])[:n])(_ap(S,a)); K=KIND[kind]; cv=coverage(kind)*(1 if mask is None else mask); cv=f(cv)*(1-f(sm(.3,.8,base()['head']))); g=f(flow(h)); ln=f(masks()['len'])*.027*length*K['flen']*(.40+.60*cv)*(.75+.5*vnoise(b.X,14.,5,2)); ds=density/(1. if unit<5 else 1.)
    if 'under' in tier: b.grow(60*ds,cv**1.2,ln*.50,g,4,14,.45,.080,.42,.10,1.,0,.1,.16,.30)
    if 'guard' in tier: b.grow(34*ds,cv,ln*1.15,g,7,18,.72,.095,.34,.22,1.2,0,.35,.09,.30)
    if 'fly' in tier: b.grow(3.5*ds,np.clip(cv*1.3,0,1)**.6,ln*1.35,g,7,3,.15,.055,.75,.40,1.5,0,.2,.30,.45)
    b.out=_budget(b.out,points,ob.name+'_fur')
    return _curves(ob.name+'_fur',b.out,ob,unit,coll,hair_material(M,kind,unit),wind,wind_dir,rest) if b.out else None
STYLE=dict(mane=1,swept=1,topknot=1,combed=1,curls=1,ascetic=1)
def hair(ob,h,kind='red',M=None,style=None,density=1.,seed=0,coll=None,S=None,unit=1.,beard=1.,wind=0.,wind_dir=(-1.,.3,.25),hlen=1.,blen=1.,rest=None,points=None):
    """head hair with velvet face edge, sideburns, beard and brows. Returns [hair, brows]"""
    import vhead_v3 as vhead; K=KIND[kind]; style=style or K['style']; b=_bed(ob,h,S,unit,seed+23,rest); n=len(b.X); f=lambda a:(lambda q:np.concatenate([q,np.zeros((max(0,n-len(q)),)+q.shape[1:])])[:n])(_ap(S,a)); mk,gr=vhead.facemask(h); sc=h.vh['scale']; O=(h.J['l-eye']+h.J['r-eye'])/2*v(0,1,1); Q=(b.X-O)*1000/sc*[1,-1,1]; x,fw,z=Q.T; ax=np.abs(x); sx=np.sign(x+1e-6); m0=1-f(mk); hd=f(sm(.25,.7,base()['head']+.6*base()['neck']))
    edge=Q[(f(mk)>.35)&(f(mk)<.65)&(fw>-40)&(np.abs(x)<90)&(z>-130)&(z<70)]; edge=edge[::max(1,len(edge)//500)]; ds=np.sqrt(np.min(np.stack([((Q-e)**2).sum(1) for e in edge]),0)) if len(edge) else 0*x; ear=np.clip(f(vhead.earmask()),0,1); m=np.clip(1.2*m0-.15,0,1)*hd*(z>-150)*(1-ear); L=lambda mm:np.asarray(mm)/1000*sc; F=lambda a,c,d:nrm(np.stack([np.broadcast_to(a,x.shape),-np.broadcast_to(c,x.shape),np.broadcast_to(d,x.shape)],1).astype(float)); g=f(gr); D=density; scalp=m*np.maximum(sm(12,24,z),sm(-20,-34,fw)*sm(-95,-70,z)); side=m*(fw>-52)*sm(20,8,z)*sm(-78,-60,z)*sm(30,42,ax); chin=m*sm(-62,-76,z)*sm(-150,-128,z)*(fw>-66)
    b.grow(150*D,m*sm(-60,-20,fw)*sm(26,6,ds),L(2.5+np.minimum(ds*.42,8.)),g,4,8,.25,.038,.40,0,1,0,0,.10,.15)                                      # velvet at the mask edge
    b.grow(26*D,m,L(np.minimum(4+ds,14.)),g,4,14,.4,.050,.45,.1,1,0,0,.14,.25)                                                                     # undercoat
    if beard:
        bl={'mane':1.,'swept':.45,'topknot':.8,'combed':.75,'curls':1.15,'ascetic':0.}[style]*beard
        if bl: b.grow(60*D,side,L(6+np.minimum(ds*1.1,20)*bl),F(.55*sx,.15,-.95),9,22,.62,.055,.38,.22,1.2,.25*(style=='curls'),.2,.07,.22); b.grow(75*D,chin,L(8+np.minimum(ds*1.5,36)*bl),F(.12*sx,.28,-1.),11,24,.66,.058,.42,.26,1.3,.35*(style=='curls'),.25,.07,.24)
    b.nocol=ear; fr=sm(-25,8,fw)*sm(5,25,z); hl=1-fr*(1-sm(4.5,11.,ds)); sc0=scalp; scalp=scalp*hl; long=scalp*(z>-60); st0=.35+.9*fr
    if 1: nz=vnoise(np.stack([x,fw,z],1)/1000,130.,31,2); n2=vnoise(np.stack([x,fw,z],1)/1000,55.,37,2); de=ds-(11*(nz-.45)+15*(n2-.45))*sm(-55,-35,fw); scalp=scalp*np.where(fw>-55,sm(0,19,de)**1.5*sm(.30,.58,vnoise(np.stack([x,fw,z*.4],1)/1000,330.,41,2)+.30*sm(8,22,de)),1); long=scalp*(z>-60)       # uneven hairline that thins out
    if 1: b.grow(34*D,sc0*fr*sm(16,8,ds),L(9+0*x),F(.35*sx,-1.,.45),10,4,.45,.032,.22,.28,1.6,.45,0,.18,.3); b.grow(2.5*D,sc0*fr*sm(14,7,ds),L(24+0*x),F(.6*sx,-.2,-.2),16,3,.7,.036,.55,.25,1.8,1.0,.25,.12,.35)     # baby hairs and loose curls at the hairline
    dm=dict(gap=.012*sc)
    if beard and h.vh['kind'] in vhead.HUMANS and kind!='ram':            # full beard and moustache on a human face, placed by the shared head coordinates
        c=vhead.coords(h)*100; cx=np.abs(c[:,0]); hb=base()['head']; lip=np.exp(-((c[:,2]+69)/6.5)**4)*sm(39,34,cx); ck=sm(-34,-50,c[:,2]+.55*(cx-46))*sm(34,43,cx); ch=sm(-79,-86,c[:,2]); mo=sm(-43,-49,c[:,2])*sm(-66,-61,c[:,2])*sm(40,34,cx); bm=f(np.clip(np.maximum(np.maximum(ck,ch),mo*.9)*(1-lip)*(c[:,1]>-75)*sm(.2,.6,hb),0,1))*(1-ear); mu=f(mo)
        b.grow(60*D,bm,L(9+0*x),F(.25*sx,.25,-.9),6,14,.4,.070,.45,.25,1.2,.2,.1,.12,.25); b.drape(260*D,bm*(1-.6*mu),L((26+38*f(ch))*blen),F(.30*sx,.45,-1.),18,34,.62,.085,.55,.30,1.5,.0028,.55,.5,.18,gap=.012*sc); b.grow(150*D,mu,L(17+0*x),F(.95*sx*sm(0,8,ax)+.05,.35,-.62),10,16,.6,.075,.40,.18,1.1,.15,.25,.07,.14)
    if style=='mane': b.drape(420*D,scalp,L((30+np.clip(ds*2.4,0,150))*hlen),F(.40*sx*sm(5,45,ax),-1.1,.55*fr+.25-.85*sm(25,-50,z)),int(24*max(1,hlen**.6)),95,.68,.085,.60,.22,1.4,.002,.75,st0,.14,gap=.035*sc)
    if style=='swept': b.drape(300*D,long,L(28+np.clip(ds*1.0,0,60)),F(.15*sx,-1.,.15-.7*sm(30,-40,z)),16,30,.60,.080,.30,.08,.8,0,.45,.9,.06,gap=.007*sc)
    if style=='combed': b.drape(210*D,long*(.65+.35*sm(0,24,ds)),L(34+np.clip(ds*1.3,0,85)),F(.15*sx,-1.,.05-.9*sm(35,-40,z)),20,24,.62,.075,.22,.10,.9,0,.75,.8,.07,gap=.006*sc)
    if style=='curls': b.drape(400*D,long,L((110+np.clip(ds*3.2,0,250))*hlen),F(.45*sx*sm(5,45,ax),-.9,.3*fr+.1-.9*sm(40,-10,z)),42,170,.90,.085,.45,.30,1.3,.0070,1.15,st0,.20,gap=.022*sc); b.grow(4*D,scalp*sm(16,4,ds)*(z>10),L(38+0*x),F(.35*sx,.25,-.9),22,5,.7,.050,.6,.2,1.6,1.0,.3,.1,.3)
    if style in('topknot','ascetic'):
        kt,kr,kax=knot(h); low=np.zeros_like(x); upm=1+low
        if style=='ascetic':                       # upper hair tied up in loose waves, lower hair long down the back, a few locks free at the temples
            scalp=scalp*(1-sm(10,-8,z)*sm(-62,-52,fw)); lz=z+.25*(fw+70)+10*(nz-.5); low=sm(34,14,lz)*sm(-50,-62,fw); upm=1-sm(4,-14,lz)*sm(-54,-66,fw); tmp=sm(9,3,ds)*sm(30,44,ax)*sm(34,20,z)*sm(2,12,z)*(fw>-48)
            b.drape(300*D,scalp*low,L(230+90*vnoise(np.stack([x,fw,z],1)/1000,40.,33,2)),F(.12*sx,-.8,-.7),40,95,.74,.082,.25,.24,1.25,.0022,1.1,.35,.12,gap=.014*sc)
            fw_=sc0*sm(12,3,ds)*sm(26,40,z)*(fw>-40); b.drape(7*D,fw_,L(62+70*nz),F(.75*sx+.25,.15,-.35),26,7,.82,.055,.75,.50,1.3,.0030,.95,.45,.35,gap=.012*sc); b.grow(9*D,fw_,L(26+22*n2),F(.45*sx,-.6,.35),14,5,.5,.038,.60,.35,1.5,.55,.35,.15,.45)      # wisps that escape at the front
            b.drape(60*D,scalp*tmp,L(105+50*nz),F(.55*sx,.1,-.8),34,22,.80,.070,.55,.42,1.5,.0040,.85,.25,.25,gap=.010*sc)
        wv=.20 if style=='ascetic' else .05; b.drape(230*D,scalp*upm,L(np.clip(np.linalg.norm(np.stack([x,fw+70,z-74],1),axis=1)*1.12,8,170)),F(0*x,-.6,.6),20,26 if style=='topknot' else 55,.35 if style=='topknot' else .55,.082,.05,wv,1.7,0,0,1.,.02,.0006 if style=='topknot' else .0012,taper=.6,gap=(.003 if style=='topknot' else .008)*sc,target=kt+kax*.004); b.grow(3*D,scalp*sm(18,4,ds),L(26+0*x),F(.3*sx,-.2,-.6),14,4,.5,.045,.7,.25,1.6,.7,.1,.2,.4); _knot(b,kt,kr,kax,D)
    def imp(p0):                                       # the budget goes to the hairline, temples and front of the scalp first, least to the back
        q=(p0-O)*1000/sc*[1,-1,1]; return .45+3.6*sm(-75,-15,q[:,1])*sm(-5,22,q[:,2])+1.0*sm(-80,-50,q[:,1])
    b.out=_budget(b.out,points,ob.name+'_hair',imp); mt=hair_material(M,kind,unit); r=[_curves(ob.name+'_hair',b.out,ob,unit,coll,mt,wind,wind_dir,rest)]
    B=vhead.brows(h); b2=Bed(b.X,b.T,seed); q,rd=B; ct=b.X[b.T].mean(1); fr=np.nonzero((np.abs(ct[:,0])<.075*sc)&(ct[:,1]<O[1]+.02)&(np.abs(ct[:,2]-O[2]-.018)<.035))[0]; t=fr[_near(q[:,0],ct[fr])]; T=b.T[t]; z0=np.zeros(len(q)); r.append(_curves(ob.name+'_brows',_budget([dict(Q=q,T=T,a=z0+1/3,b=z0+1/3,r=rd,rnd=b.rs.rand(len(q)),clr=z0+.3)],points and max(1500,int(points*.02)),ob.name+'_brows'),ob,unit,coll,hair_material(M,kind,unit,name='S3V3_brow_'+kind,bright=.6 if kind!='elder' else .8),rest=rest)); return r
def knot(h):
    """where the topknot sits: (centre of its base, radius of the tied neck, unit axis) in the rest frame; put the bead tie P_hairtie there"""
    sc=h.vh['scale']/1000; O=(h.J['l-eye']+h.J['r-eye'])/2*v(0,1,1); X=h.V[:NB]; ax=nrm(v(0,.42,1.)); q=X-(O+v(0,.070,0)*sc*1000/1000); t=q@ax; i=np.nonzero((np.linalg.norm(q-t[:,None]*ax,axis=1)<.016)&(t>0))[0]; top=q[i]@ax; return O+v(0,.070,0)*sc*1000/1000+ax*top.max(),.0125*sc*1000,ax
def hairtie(h,coll=None,unit=1.,lo=False):
    """bead tie from props.py round the topknot, rest frame in scene units; parent it to whatever carries the head bone"""
    import bpy,props; from mathutils import Matrix
    c,R,ax=knot(h); x=nrm(np.cross(v(0,1,0),ax)); y=np.cross(ax,x); W=np.eye(4); W[:3,:3]=np.stack([x,y,ax],1)*R*1.02*unit; W[:3,3]=(c+ax*R*.10)*unit; e=bpy.data.objects.new('hairtie',None); (coll or bpy.context.scene.collection).objects.link(e); e.matrix_world=Matrix(W)
    for o in props.get('P_hairtie_lo' if lo else 'P_hairtie',coll):
        if o.parent is None: b=o.matrix_basis.copy(); o.parent=e; o.matrix_parent_inverse=Matrix(); o.matrix_basis=b
    return e
def _knot(b,c,R0,ax,D):
    """coiled strand knot: a rope of hair wound three times round itself, tips tucked in"""
    rs=b.rs; ct=b.X[b.T].mean(1); t=int(np.argmin(((ct-c)**2).sum(1))); n=int(9000*min(D,1.5)); K=44; u=np.linspace(0,1,K); e1=nrm(np.cross(ax,v(1,0,0))); e2=np.cross(ax,e1); s0=rs.rand(n)*.86; s1=s0+rs.uniform(.10,.26,n); q=s0[:,None]+(s1-s0)[:,None]*u; turns=3.1
    hz=lambda q:R0*(.55+3.0*q); rr=lambda q:R0*(1.15+.35*np.sin(np.clip(q*1.05,0,1)*np.pi)-.95*np.clip(q-.62,0,1)*1.6); rope=lambda q:R0*(.62-.20*q); an=q*turns*6.283; a0=rs.uniform(0,6.283,n)[:,None]+q*9.; ra=np.sqrt(rs.uniform(.35,1.,n))[:,None]; lob=1+.16*np.cos(4*(a0-q*22.))+rs.normal(size=(n,1))*.05; wv=.035*np.sin(q*70+rs.uniform(0,6.28,(n,1))); rad=rr(q)+rope(q)*ra*lob*(np.cos(a0)+wv)-R0*.25; h_=hz(q)+rope(q)*ra*lob*(np.sin(a0)+wv); d1=np.cos(an)[:,:,None]*e1+np.sin(an)[:,:,None]*e2; Q=c+d1*rad[:,:,None]+ax*h_[:,:,None]
    m=int(2600*min(D,1.5)); a1=rs.uniform(0,6.283,m); w=np.sqrt(rs.uniform(.5,1,m))*R0*.92; g=np.cos(a1)[:,None]*e1+np.sin(a1)[:,None]*e2; hh=np.linspace(-.35,1.0,K); Q2=c+(g*w[:,None])[:,None]*(1+.45*np.abs(hh)**1.5)[None,:,None]+ax*(hh*R0)[None,:,None]       # tied neck
    out=rs.rand(n)<.035; Q[out]+=rs.normal(size=(int(out.sum()),1,3))*.010*u[None,:,None]**2
    for P_,cl in((Q,np.floor(((a0[:,0]/6.283)%1)*4)/4*.7+rs.rand(n)*.3),(Q2,rs.rand(m))): k=len(P_); b.out.append(dict(Q=P_,T=np.tile(b.T[t],(k,1)),a=np.full(k,1/3),b=np.full(k,1/3),r=.085/1000*np.linspace(1,.6,K)[None]*rs.uniform(.7,1.3,(k,1)),rnd=rs.rand(k),clr=cl))
