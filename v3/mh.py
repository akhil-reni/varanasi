"""Anatomical bodies from the CC0 MakeHuman base mesh: morph targets, muscle amplification, direction-driven posing."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys,os,json,gzip,numpy as np,math
sys.path[:0]=[(LANKA+'/v2'),(LANKA+'/src')]
from core import *
D=os.path.expanduser('~/Library/Application Support/Blender/5.2/extensions/blender_org/mpfb/data/')
def _load():
    V=[];G={};g=None
    UV=[];FU=[]
    for l in open(D+'3dobjs/base.obj'):
        if l[:2]=='v ': V.append([float(x) for x in l.split()[1:4]])
        elif l[:3]=='vt ': UV.append([float(x) for x in l.split()[1:3]])
        elif l[:2]=='g ': g=l.split()[1]; G.setdefault(g,[])
        elif l[:2]=='f ': G[g].append([tuple(int(b)-1 for b in a.split('/')[:2]) for a in l.split()[1:]])
    return np.array(V),np.array(UV),G
RAW,UV,GRP=_load()
def target(n):
    f=gzip.open(D+'targets/'+n+'.target.gz','rt'); d=np.zeros_like(RAW)
    for l in f:
        if l[0]=='#' or not l.strip(): continue
        i,x,y,z=l.split()[:4]; d[int(i)]=float(x),float(y),float(z)
    return d
zup=lambda a:np.stack([a[:,0],-a[:,2],a[:,1]],1)*.1
def cube(V,n): return V[np.unique([a[0] for f in GRP[n] for a in f])].mean(0)
RIG=json.load(open(D+'rigs/standard/rig.default.json')); WT=json.load(open(D+'rigs/standard/weights.default.json'))['weights']
def faces(*names):
    F=[[a[0] for a in f] for n in names for f in GRP[n]]; return np.array([f if len(f)==4 else f+[f[-1]] for f in F])
BODY=faces('body')
def edgesof(F): E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]]]); E=E[E[:,0]!=E[:,1]]; return np.unique(np.sort(E,1),axis=0)
def lap(V,E,it,lam=.5):
    n=len(V); deg=np.bincount(E.ravel(),minlength=n)[:,None]+1e-9
    for _ in range(it): V=V+lam*((np.stack([np.bincount(E[:,0],V[E[:,1],i],n)+np.bincount(E[:,1],V[E[:,0],i],n) for i in range(3)],1))/deg-V)*(deg>.5)
    return V
def normals(V,F):
    n=np.cross(V[F[:,2]]-V[F[:,0]],V[F[:,3]]-V[F[:,1]]); N=np.zeros_like(V)
    for k in range(4): np.add.at(N,F[:,k],n)
    return nrm(N)
class Human:
    def __init__(s,targets,sculpt=None,amp=0.,ampit=12):
        V=RAW.copy()
        for n,w in targets.items():
            if n[0] in '*': V+=w*(target(n[1:].replace('?','l'))+target(n[1:].replace('?','r')))
            else: V+=w*target(n)
        V=zup(V); s.E=edgesof(BODY)
        s.J={n[6:]:cube(V,n) for n in GRP if n.startswith('joint-')}
        nb=BODY.max()+1
        if amp:                                   # exaggerate mid-frequency muscle relief on torso and limbs; leave hands, feet and face alone
            S=lap(V[:nb].copy(),s.E,ampit); d=V[:nb]-S; J=s.J; m=np.ones(nb)
            for a,r in [('l-hand',.05),('r-hand',.05),('l-ankle',.05),('r-ankle',.05)]: pass
            z=V[:nb,2]; hz=J['neck'][2]; m*=1-sm(hz-.01,hz+.05,z)
            for q,sg in(('l',1),('r',-1)):
                w=J[q+'-hand']; e=J[q+'-elbow']; dd=nrm(w-e); m*=1-sm(-.05,.0,(V[:nb]-w)@dd)*(np.linalg.norm(V[:nb]-w,axis=1)<.28); m*=1-(1-sm(J[q+'-ankle'][2]+.0,J[q+'-ankle'][2]+.08,z))
            N=normals(V[:nb],BODY); V[:nb]+=N*((d*N).sum(1)*amp*m)[:,None]
        if sculpt: V=sculpt(V,s)
        s.V=V; s.names=list(RIG); s.bi={n:i for i,n in enumerate(s.names)}; W=np.zeros((len(V),len(s.names)),np.float32)
        for b,l in WT.items():
            if b in s.bi and l: a=np.array(l); W[a[:,0].astype(int),s.bi[b]]=a[:,1]
        # face bones follow the head: only the jaw is kept free
        for i,n in enumerate(s.names):
            if any(k in n for k in('levator','oris','orbic','oculi','risor','special','tempor','tongue')): 
                jaw=n in('oris01','oris07.L','oris07.R','oris06.L','oris06.R','oris02') or 'tongue' in n; W[:,s.bi['jaw' if jaw else 'head']]+=W[:,i]; W[:,i]=0
            if n.startswith('breast'): W[:,s.bi['spine02']]+=W[:,i]; W[:,i]=0
        s.W=W/np.maximum(W.sum(1,keepdims=True),1e-6); s.head0={}
        for n in s.names:
            h=RIG[n]['head']; s.head0[n]=cube(V,h['cube_name']) if h['strategy']=='CUBE' else V[h['vertex_indices']].mean(0) if h['strategy']=='MEAN' else V[h['vertex_index']]
        s.H=V[:nb,2].max()-V[:nb,2].min()
    def pose(s,p):
        """p: pos (pelvis), Rp, Rc, Rh world rotations; arm{L,R}=(upper dir, fore dir, hand dir, palm normal, curl 0..1 or 5-list, spread); leg{L,R}=(thigh dir, shin dir, foot R, toe); clav{L,R}=(up,fwd) degrees; jaw degrees. returns skin matrices [B,4,4]"""
        J=s.J; R={}; h=s.head0; Rp,Rc,Rh=p['Rp'],p['Rc'],p['Rh']
        def slerp(A,B,t):
            M=A.T@B; a=math.acos(np.clip((np.trace(M)-1)/2,-1,1))
            if a<1e-6: return A
            ax=np.array([M[2,1]-M[1,2],M[0,2]-M[2,0],M[1,0]-M[0,1]])/(2*math.sin(a)); return A@rotv(ax,a*t)
        def rotv(ax,ang): K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); return np.eye(3)+math.sin(ang)*K+(1-math.cos(ang))*K@K
        for n in('root','pelvis.L','pelvis.R'): R[n]=Rp
        for n,t in(('spine05',.12),('spine04',.35),('spine03',.62),('spine02',.88),('spine01',1.)): R[n]=slerp(Rp,Rc,t)
        for n,t in(('neck01',.25),('neck02',.5),('neck03',.75),('head',1.)): R[n]=slerp(Rc,Rh,t)
        R['jaw']=Rh@Rx(math.radians(p.get('jaw',0)))
        for q,l,sg in(('L','l-',1),('R','r-',-1)):
            u,f,hd,pn,cu,sp=p['arm'+q]; cl=p.get('clav'+q,(0,0)); Rcl=Rc@eul(0,0,0)@Ry(-sg*math.radians(cl[0]))@Rz(-sg*math.radians(cl[1])); R['clavicle.'+q]=Rcl; R['shoulder01.'+q]=Rcl
            S0,E0,W0=J[l+'shoulder'],J[l+'elbow'],J[l+'hand']; u0,f0=nrm(E0-S0),nrm(W0-E0); fr=v(0,-1,0); hn0=nrm(np.cross(u0,fr)); u,f=nrm(u),nrm(f); hn=np.cross(u,f)
            hn=nrm(hn) if np.linalg.norm(hn)>.05 else nrm(np.cross(u,Rc@fr)); Ru=align(u0,hn0,u,hn); Rf=align(f0,hn0,f,hn)
            K0=np.mean([J[l+f'finger-{i}-1'] for i in(2,3,4,5)],0); hd0=nrm(K0-W0); ac=nrm(J[l+'finger-2-1']-J[l+'finger-5-1']); pn0=nrm(np.cross(hd0,ac))*-sg   # palm normal, rest
            pn0=pn0 if pn0@v(0,0,-1)>0 or abs(pn0@v(0,0,1))<.3 else -pn0; s.pn0=pn0
            Rw=align(hd0,pn0,nrm(hd),pn)
            R['upperarm01.'+q]=slerp(Rcl,Ru,.80) if False else Ru; R['upperarm02.'+q]=Ru
            tw=align(f0,Rw.T@Rw@hn0,f,hn); R['lowerarm01.'+q]=Rf
            # half of the wrist twist is carried by the lower forearm
            a=Rf@pn0; b=nrm(pn-f*np.dot(pn,f)); a=nrm(a-f*np.dot(a,f)); ang=math.atan2(np.dot(np.cross(a,b),f),np.dot(a,b)); R['lowerarm02.'+q]=rotv(f,ang*.6)@Rf; R['wrist.'+q]=Rw
            cu=[cu]*5 if np.isscalar(cu) else cu
            for i in range(1,5): R[f'metacarpal{i}.'+q]=Rw
            for i in range(2,6):
                ax=nrm(np.cross(hd0,pn0)); c=cu[i-1]; M=Rw@rotv(pn0,sp*(3.4-i)*.12*(-sg)); 
                for k,a in((1,1.35),(2,1.7),(3,1.0)): M=M@rotv(ax,c*a); R[f'finger{i}-{k}.'+q]=M
            t0=nrm(J[l+'finger-1-3']-J[l+'finger-1-1']); ax=nrm(np.cross(t0,nrm(pn0*.6+nrm(K0-J[l+'finger-1-1'])*.8))); M=Rw@rotv(ax,cu[0]*.5)
            for k,a in((1,0.),(2,.6),(3,.8)): M=M@rotv(ax,cu[0]*a); R[f'finger1-{k}.'+q]=M
            H0,N0,A0=J[l+'upper-leg'],J[l+'knee'],J[l+'ankle']; th,sh,Rft,toe=p['leg'+q]; th,sh=nrm(th),nrm(sh); t0,s0=nrm(N0-H0),nrm(A0-N0); kn=th-sh; kn=nrm(kn-th*np.dot(kn,th)) if np.linalg.norm(np.cross(th,sh))>.06 else nrm((Rp@fr)-th*np.dot(Rp@fr,th))
            kp=p.get('knee'+q); kn=kn if kp is None else nrm(kp); Rt=align(t0,fr,th,kn); Rs=align(s0,fr,sh,nrm(kn+th*.0) if abs(kn@sh)<.98 else -th)
            hx=np.cross(th,kn); Rs=align(s0,np.cross(v(1,0,0),s0)*1.,sh,np.cross(nrm(-hx) if (hx@(Rt@v(1,0,0)))<0 else nrm(hx),sh)); Rt=align(t0,np.cross(v(1,0,0),t0),th,np.cross(Rs@v(1,0,0),th))
            R['upperleg01.'+q]=slerp(Rp,Rt,.75) if np.dot(Rp@t0,th)>-.2 else Rt; R['upperleg02.'+q]=Rt; R['lowerleg01.'+q]=Rs; R['lowerleg02.'+q]=Rs; R['foot.'+q]=Rft
            for n in s.names:
                if n.startswith('toe') and n.endswith(q): R[n]=Rft@Rx(math.radians(toe*(1 if '-1' in n else .6)))
        M=np.tile(np.eye(4),(len(s.names),1,1)); hw={}
        order=[]; 
        def go(n):
            if n in order: return
            q=RIG[n]['parent']
            if q: go(q)
            order.append(n)
        for n in s.names: go(n)
        for n in order:
            q=RIG[n]['parent']; r=R.get(n,R['head']); 
            if not q: pos=np.array(p['pos'],float)+r@(h[n]-J['pelvis'])
            else: pos=M[s.bi[q]][:3,:3]@h[n]+M[s.bi[q]][:3,3]
            i=s.bi[n]; M[i][:3,:3]=r; M[i][:3,3]=pos-r@h[n]
        s.M=M; return M
    def at(s,M,bone,x): m=M[s.bi[bone]]; return m[:3,:3]@np.asarray(x,float)+m[:3,3]
    def deform(s,M,V=None,W=None):
        V=s.V if V is None else V; W=s.W if W is None else W; A=np.einsum('vb,bij->vij',W,M[:,:3]); return np.einsum('vij,vj->vi',A[:,:,:3],V)+A[:,:,3]
T_='macrodetails/universal-male-young-'; P_='macrodetails/proportions/male-young-'
def bump(V,c,r,d,sym=True):
    out=V.copy()
    for s in ((1,-1) if sym and abs(c[0])>1e-6 else (1,)):
        cc=np.array(c)*[s,1,1]; w=np.exp(-(((V-cc)/np.array(r))**2).sum(1)); out+=w[:,None]*np.array(d)*[s,1,1]
    return out
def vanara_head(k=1.):
    def f(V,s):
        J=s.J; e=(J['l-eye']+J['r-eye'])/2; c=v(0,e[1]-.02,e[2]); fw=np.zeros(len(V),bool)
        # muzzle forward, flat wide nose, heavy brow, receding forehead
        V=bump(V,c+v(0,-.02,-.060),(.034,.055,.034),v(0,-.030*k,.002)); V=bump(V,c+v(0,-.02,-.035),(.020,.05,.016),v(0,.004*k,.004)); V=bump(V,c+v(.022,-.01,.022),(.022,.04,.010),v(.001,-.011*k,-.002)); V=bump(V,c+v(0,0,.062),(.06,.06,.030),v(0,.012*k,-.004)); V=bump(V,c+v(.040,.012,-.030),(.022,.04,.022),v(.008*k,-.004*k,0)); V=bump(V,c+v(0,-.01,-.098),(.030,.05,.018),v(0,-.012*k,-.002)); return V
    return f
CAUC='macrodetails/asian-male-young'
def hanuman(): return Human({CAUC:1.,T_+'maxmuscle-averageweight':1.,P_+'maxmuscle-averageweight-idealproportions':.9,'torso/torso-vshape-incr':.55,'torso/torso-muscle-dorsi-incr':.6,'torso/torso-muscle-pectoral-incr':.45,'*arms/?-upperarm-shoulder-muscle-incr':.55,'*arms/?-upperarm-muscle-incr':.5,'*arms/?-lowerarm-muscle-incr':.6,'*legs/?-upperleg-muscle-incr':.5,'*legs/?-lowerleg-muscle-incr':.5,'stomach/stomach-tone-incr':1.,'neck/neck-scale-horiz-incr':.6,'neck/neck-scale-depth-incr':.4,'*hands/?-hand-scale-incr':.4,'*feet/?-foot-scale-incr':.3,'nose/nose-width2-incr':.8,'nose/nose-flaring-incr':.6,'nose/nose-scale-vert-decr':.6,'nose/nose-greek-decr':.7,'mouth/mouth-scale-horiz-incr':.5,'chin/chin-width-incr':.6,'chin/chin-prominent-incr':.3,'mouth/mouth-philtrum-volume-incr':.6,'head/head-square':.4},vanara_head(1.),amp=1.1)
def kumbha(): return Human({'macrodetails/african-male-young':1.,T_+'maxmuscle-maxweight':.75,T_+'maxmuscle-averageweight':.25,'torso/torso-scale-horiz-incr':.6,'torso/torso-muscle-dorsi-incr':.9,'torso/torso-muscle-pectoral-incr':.6,'torso/torso-vshape-incr':.45,'*arms/?-upperarm-shoulder-muscle-incr':.9,'*arms/?-upperarm-muscle-incr':.9,'*arms/?-lowerarm-muscle-incr':.9,'*legs/?-upperleg-muscle-incr':.8,'*legs/?-lowerleg-muscle-incr':.7,'neck/neck-scale-horiz-incr':1.,'neck/neck-scale-vert-decr':.6,'*hands/?-hand-scale-incr':.8,'*feet/?-foot-scale-incr':.6,'head/head-square':.8,'head/head-age-incr':.5,'chin/chin-width-incr':1.,'chin/chin-prominent-incr':.7,'nose/nose-scale-horiz-incr':.8,'nose/nose-hump-incr':.5,'nose/nose-volume-incr':.6},None,amp=.9)
def ram(): return Human({'macrodetails/asian-male-young':.5,'macrodetails/caucasian-male-young':.5,T_+'maxmuscle-averageweight':.55,T_+'averagemuscle-averageweight':.45,P_+'maxmuscle-averageweight-idealproportions':.7,'torso/torso-vshape-incr':.45,'stomach/stomach-tone-incr':.6,'*arms/?-upperarm-shoulder-muscle-incr':.3},None,amp=.7)
def vanara(): return Human({CAUC:1.,T_+'maxmuscle-averageweight':.8,T_+'maxmuscle-minweight':.2,'torso/torso-vshape-incr':.3,'arms/measure-upperarm-length-incr':.5,'arms/measure-lowerarm-length-incr':.5,'stomach/stomach-tone-incr':.6,'nose/nose-width2-incr':.8,'nose/nose-scale-vert-decr':.6,'chin/chin-width-incr':.6},vanara_head(1.25),amp=.9)
def neutral(h,pos=(0,0,0)):
    I=np.eye(3); J=h.J; p=dict(pos=J['pelvis']+np.array(pos,float),Rp=I,Rc=I,Rh=I)
    for q,l in(('L','l-'),('R','r-')):
        K0=np.mean([J[l+f'finger-{i}-1'] for i in(2,3,4,5)],0); p['leg'+q]=(J[l+'knee']-J[l+'upper-leg'],J[l+'ankle']-J[l+'knee'],I,0); p['arm'+q]=(J[l+'elbow']-J[l+'shoulder'],J[l+'hand']-J[l+'elbow'],K0-J[l+'hand'],v(0,0,-1),0,0)
    return p
