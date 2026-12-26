"""Better posing and skinning for every mh.Human (numpy only, works inside Blender and in plain python3).
  R=rigfix.Rig(h)              once per character (about 3 s; h = mh.Human after all sculpting)
  M,p2=R.pose(p)               instead of h.pose(p): same pose dict, model units. Raises clavicle + scapula with the arm, keeps wrist and ankle inside their
                               range (first swivels the elbow, then lifts the heel, only then turns the hand/foot); knuckles and ball of the foot stay where you put them.
                               p2 = corrected pose dict. Props held in a hand must follow M[wrist], not the old directions.
                               clavL/clavR=(up,forward): missing or None = automatic; 0 = automatic too, blending smoothly to your own value as it grows (up ~16, forward ~8 deg).
                               Arms ease in before full stretch (from 95.5% of the length), so a hand asked to go further stops up to a few mm short.
  MM,p2=R.pose_seq([p,...])    consecutive frames: same, and carries the elbow plane of nearly straight arms from frame to frame. Use it for anything animated
                               (or R.pose(p,prev=R.state) in your own loop, frames in order).
  X=R.deform(M)                instead of h.deform(M): [13380,3] body vertices. M may be scaled and moved (M[:,:3,:3]*SC, +ORG). Old matrices from h.pose work as well.
  R.deform_seq(MM)             [F,13380,3] for a whole shot; keeps twist angles continuous over time
  R.bind(V) / R.follow(b,X,scale)   clothes, straps, beads: carried by the finished skin surface X, so they stay seated on it
                               (guards over a flexed forearm want about 9 mm of offset instead of 6)
Quaternion-blended rotation about per-vertex centres of rotation (no candy wrapper, no bulge), twist spread along upper arm, forearm, thigh and shin,
corrective smoothing at shoulder, armpit, elbow, wrist, groin, knee and ankle, then flexion shapes. python3 v3/rigfix.py ram|kumbha|hanuman frame out.png = before/after picture
python3 v3/rigfix.py test = sweeps clavicle, arm extension, elevation and wrist and fails on jumps.   Version 1.1"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys,math,numpy as np
for _p in('v3','v2','src'):
    _p=(LANKA+'/')+_p
    if _p not in sys.path: sys.path.append(_p)
from mh import BODY,RIG,normals,nrm,sm,v,Rx,Ry,Rz,align
from core import two_bone
NB=13380; RAD=math.pi/180
def rot(a,t): K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]); return np.eye(3)+math.sin(t)*K+(1-math.cos(t))*K@K
def quat(R):
    w=np.array([1+R[0,0]+R[1,1]+R[2,2],1+R[0,0]-R[1,1]-R[2,2],1-R[0,0]+R[1,1]-R[2,2],1-R[0,0]-R[1,1]+R[2,2]]); i=w.argmax(); s=2*math.sqrt(max(w[i],1e-12)); a,b,c=R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]
    d,e,f=R[0,1]+R[1,0],R[0,2]+R[2,0],R[1,2]+R[2,1]; return np.array([[s*s/4,a,b,c],[a,s*s/4,d,e],[b,d,s*s/4,f],[c,e,f,s*s/4]][i])/s
def qmul(a,b): w,x,y,z=a; return np.stack([w*b[...,0]-x*b[...,1]-y*b[...,2]-z*b[...,3],w*b[...,1]+x*b[...,0]+y*b[...,3]-z*b[...,2],w*b[...,2]-x*b[...,3]+y*b[...,0]+z*b[...,1],w*b[...,3]+x*b[...,2]-y*b[...,1]+z*b[...,0]],-1)
def qrot(q,x): u=q[:,1:]; t=2*np.cross(u,x); return x+q[:,:1]*t+np.cross(u,t)
def polar(A):
    U,s,Vt=np.linalg.svd(A); return U@Vt
def minrot(a,b):
    """smallest rotation taking unit a to unit b"""
    c=np.cross(a,b); s=np.linalg.norm(c); return np.eye(3) if s<1e-8 else rot(c/s,math.atan2(s,a@b))
def split(R,a):
    """R = S @ rot(a,t): twist angle t about rest axis a, and swing S"""
    q=quat(R); t=2*math.atan2(q[1:]@a,q[0]); t=(t+math.pi)%(2*math.pi)-math.pi; return t,R@rot(a,-t)
def rvec(R):
    q=quat(R); q=q if q[0]>=0 else -q; n=np.linalg.norm(q[1:]); return q[1:]*0 if n<1e-9 else q[1:]/n*2*math.atan2(n,q[0])
def soft(x,lo,hi):
    """clamp with a soft shoulder, so limits never pop"""
    k=(hi-lo)*.12; hi2,lo2=hi-k,lo+k
    if x>hi2: return hi2+k*math.tanh((x-hi2)/k)
    if x<lo2: return lo2-k*math.tanh((lo2-x)/k)
    return x
SEG=(('upperarm','shoulder','elbow','shoulder01',('upperarm01','upperarm02'),.05,.90),('lowerarm','elbow','hand',None,('lowerarm01','lowerarm02'),.10,.97),('upperleg','upper-leg','knee','pelvis',('upperleg01','upperleg02'),.0,.80),('lowerleg','knee','ankle',None,('lowerleg01','lowerleg02'),.30,.97))
ANC=dict(upperarm01='shoulder',upperarm02='shoulder',lowerarm01='elbow',lowerarm02='elbow',wrist='hand',upperleg01='upper-leg',upperleg02='upper-leg',lowerleg01='knee',lowerleg02='knee',foot='ankle')      # limb bones turn about the joints themselves: twist never moves a hand or foot
class Rig:
    clav_max=30.; scap_max=20.; wrist=(-55.,55.); dev=(-28.,22.); pron=100.; ankle=(-28.,52.); inv=(-22.,22.); fyaw=(-30.,30.)
    def __init__(s,h,mush=24,relief=1.):
        s.h=h; V=h.V[:NB]; s.V=V; J=h.J; bi=h.bi; s.mush=mush; s.relief=relief; s.order=[]
        def go(n):
            if n not in s.order:
                q=RIG[n]['parent']; q and go(q); s.order.append(n)
        [go(n) for n in h.names]
        E=h.E; E=np.concatenate([E,E[:,::-1]]); E=E[np.argsort(E[:,0],kind='stable')]; d=np.bincount(E[:,0],minlength=NB); D=d.max(); st=np.r_[0,np.cumsum(d)[:-1]]; k=np.arange(D)[None]; s.nb=E[np.minimum(st[:,None]+k,len(E)-1),1]; s.nb=np.where(k<d[:,None],s.nb,np.arange(NB)[:,None]).astype(np.int32); s.nw=(k<d[:,None])/np.maximum(d,1)[:,None]
        W=h.W[:NB].astype(float); fine=np.clip(sum(W[:,bi[n]] for n in h.names if n.startswith(('finger','metacarpal','toe','jaw','eye','tongue'))),0,1)
        def spread(c,r): return np.exp(-((V-c)**2).sum(1)/(2*r*r))
        m=np.zeros(NB)
        for l in('l-','r-'):
            for j,r in(('shoulder',.085),('elbow',.050),('hand',.030),('upper-leg',.085),('knee',.055),('ankle',.032)): m=np.maximum(m,np.clip(1.5*spread(J[l+j],r),0,1))
            ax=J[l+'shoulder']*.72+J[l+'elbow']*.28+v(0,0,-.03); m=np.maximum(m,np.clip(1.4*spread(ax,.07),0,1))
        m*=1-np.clip(fine*3,0,1); hd=W[:,bi['head']]; m*=1-np.clip(hd*4,0,1); s.m=s.lap(m[:,None],6)*(1-np.clip(fine*3,0,1))[:,None]; s.m=np.clip(s.m,0,1)
        for _ in range(16): W+=s.m*(s.avg(W)-W)*.6                                   # wide, smooth falloff at the joints
        W/=W.sum(1,keepdims=True); s.W=W; s.G=[]; keep=np.ones(len(h.names),bool)
        for q,l,sg in(('L','l-',1),('R','r-',-1)):
            for nm,a,b,par,bs,f0,f1 in SEG:
                A,B=J[l+a],J[l+b]; L=np.linalg.norm(B-A); ax=(B-A)/L; ib=[bi[n+'.'+q] for n in bs]; w=W[:,ib].sum(1); ix=np.nonzero(w>1e-4)[0]; keep[ib]=False; t=(V[ix]-A)@ax/L; f=np.clip((t-f0)/(f1-f0),0,1); f=.6*f+.4*f*f*(3-2*f)
                s.G.append(dict(nm=nm,q=q,A=A,ax=ax,ib=ib,ix=ix,w=w[ix],f=f,par=None if par is None else bi[par+'.'+q],end=bi[{'lowerarm':'wrist.','lowerleg':'foot.'}.get(nm,'root')+(q if nm.startswith('lower') else '')]))
        s.keep=keep; s.Wk=np.where(keep,W,0)
        GW=np.concatenate([s.Wk]+[np.bincount(g['ix'],g['w'],NB)[:,None] for g in s.G],1); GW=GW[:,GW.max(0)>1e-4]; act=np.nonzero(GW.max(1)<.995)[0]; C=V.copy(); g2=(GW**2).sum(1); x2=(V**2).sum(1)
        for i in range(0,len(act),1500):                                              # centres of rotation: middle of all skin with the same weights
            a=act[i:i+1500]; D=g2[a][:,None]+g2[None]-2*GW[a]@GW.T; X2=x2[a][:,None]+x2[None]-2*V[a]@V.T; K=np.exp(-np.maximum(D,0)/.02-np.maximum(X2,0)/(2*.10**2)); C[a]=K@V/K.sum(1)[:,None]
        for _ in range(4): C=.5*C+.5*s.avg(C)
        s.C=C; s.S0=s.smooth(V); s.t0=s.nb[:,0]; F0=s.frames(s.S0); s.D0=np.einsum('vji,vj->vi',F0,V-s.S0); s.last=None; s._shapes()
        s.fd=[(k,q,.8*s.lap(np.clip(1.35*spread(J[l+j]*(1-u)+J[l+'elbow']*u if k=='raise' else J[l+j],r),0,1)[:,None],8)) for q,l in(('L','l-'),('R','r-')) for k,j,r,u in(('raise','shoulder',.105,.25),('elbow','elbow',.05,0),('knee','knee',.055,0))]
    def avg(s,X): return np.einsum('vk,vkj->vj',s.nw,X[s.nb])
    def lap(s,X,n):
        for _ in range(n): X=.5*X+.5*s.avg(X)
        return X
    def smooth(s,X):
        for _ in range(s.mush): X=X+s.m*.5*(s.avg(X)-X)
        return X
    def frames(s,X): n=normals(X,BODY); e=X[s.t0]-X; t=nrm(e-n*(e*n).sum(1)[:,None]); return np.stack([t,np.cross(n,t),n],2)
    # ---------------------------------------------------------------- posing
    def fk(s,R,pos):
        h=s.h; M=np.tile(np.eye(4),(len(h.names),1,1)); J=h.J
        for n in s.order:
            q=RIG[n]['parent']; i=h.bi[n]; r=R[i]; x=J[('l-' if n[-1]=='L' else 'r-')+ANC[n[:-2]]] if n[:-2] in ANC else h.head0[n]; pp=pos+r@(x-J['pelvis']) if not q else M[h.bi[q]][:3,:3]@x+M[h.bi[q]][:3,3]; M[i][:3,:3]=r; M[i][:3,3]=pp-r@x
        return M
    def _hand0(s,l,sg):
        J=s.h.J; K0=np.mean([J[l+f'finger-{i}-1'] for i in(2,3,4,5)],0); hd0=nrm(K0-J[l+'hand']); ac=nrm(J[l+'finger-2-1']-J[l+'finger-5-1']); pn0=nrm(np.cross(hd0,ac))*-sg; return K0,hd0,(pn0 if pn0@v(0,0,-1)>0 or abs(pn0[2])<.3 else -pn0)
    def pose(s,p,clav=True,limits=True,iters=3,prev=None):
        """clav: True or strength 0..1. prev: R.state of the previous frame"""
        h=s.h; J=h.J; bi=h.bi; p=dict(p); M=h.pose(p); Rc=p['Rc']; Rp=p['Rp']; at=lambda M,b,x:h.at(M,b,x); ck=1. if clav is True else float(clav); scap={}; W0={}; K0={}
        for q,l,sg in(('L','l-',1),('R','r-',-1)): K0[q]=s._hand0(l,sg); a_=p['arm'+q]; g_=p['leg'+q]; ln=lambda a,b:np.linalg.norm(J[l+b]-J[l+a]); W0[q+'R']=M[bi['wrist.'+q]][:3,:3].copy(); S_=at(M,'upperarm01.'+q,J[l+'shoulder']); e_=S_+nrm(a_[0])*ln('shoulder','elbow'); w_=e_+nrm(a_[1])*ln('elbow','hand'); W0[q+'e']=e_; W0[q+'k']=w_+W0[q+'R']@(K0[q][0]-J[l+'hand']); W0[q+'F']=(g_[2],float(g_[3])); h_=at(M,'upperleg01.'+q,J[l+'upper-leg']); W0[q+'n']=h_+nrm(g_[0])*ln('upper-leg','knee'); W0[q+'a']=W0[q+'n']+nrm(g_[1])*ln('knee','ankle')
        for q,l,sg in(('L','l-',1),('R','r-',-1)):
            u=Rc.T@nrm(p['arm'+q][0]); el=math.degrees(math.acos(np.clip(-u[2],-1,1))); c=p.get('clav'+q) or (0.,0.); c0,c1=[0. if x is None else float(x) for x in c]
            au=ck*s.clav_max*float(sm(35,150,el))+c0*(1-float(sm(3,16,abs(c0)))); d=c0-au; up=.5*(c0+au+math.sqrt(d*d+4.)-2.*math.exp(-abs(d)/2)); af=ck*16*max(0,-u[1])*float(sm(30,80,el)); fw=c1+af*(1-float(sm(0,8,abs(c1)))); p['clav'+q]=(up,fw); scap[q]=ck*s.scap_max*float(sm(70,165,el))
        AR={}; st={}
        def full():
            M=h.pose(p); R=M[:,:3,:3].copy()
            for q,sg in(('L',1),('R',-1)):
                i=bi['shoulder01.'+q]; R[i]=R[i]@Ry(-sg*scap[q]*RAD)
                if q in AR:
                    for n in(1,2): R[bi[f'upperarm0{n}.'+q]],R[bi[f'lowerarm0{n}.'+q]]=AR[q]
            return s.fk(R,np.array(p['pos'],float))
        for it in range(iters if limits else 1):
            M=full(); 
            for q,l,sg in(('L','l-',1),('R','r-',-1)):
                S0,E0,H0=J[l+'shoulder'],J[l+'elbow'],J[l+'hand']; l1,l2=np.linalg.norm(E0-S0),np.linalg.norm(H0-E0); S_=at(M,'upperarm01.'+q,S0); arm=p['arm'+q]; Rwo=W0[q+'R']; Rw=M[bi['wrist.'+q]][:3,:3]; k0,hd0,pn0=K0[q]; tgt=W0[q+'k']-Rw@(k0-H0); f0=nrm(H0-E0); u0=nrm(E0-S0); hn0=nrm(np.cross(u0,v(0,-1,0))); ax=nrm(tgt-S_)
                L=np.linalg.norm(tgt-S_)/(l1+l2); L=L if L<.955 else .955+.040*math.tanh((L-.955)/.040); tg=S_+ax*L*(l1+l2); pp=W0[q+'e']-S_; pp=pp-ax*(pp@ax); bn=np.linalg.norm(pp)/min(l1,l2); dp=Rp@(prev[q] if prev else v(0,0,0))+0. if prev else Rc@v(sg*.35,.60,-.70); dp=nrm(dp-ax*(dp@ax)); th_=.05+.40*max(0.,-float(nrm(pp)@dp)); w=float(sm(th_,th_+.25,bn)); pole=nrm(pp/(np.linalg.norm(pp)+1e-9)*w+dp*(1-w)+1e-9); st[q]=Rp.T@pole
                def solve(psi):
                    po=rot(ax,psi)@pole; e,w=two_bone(S_,tg,l1,l2,po); u,f=nrm(e-S_),nrm(w-e); hn=nrm(np.cross(po,ax)); return u,f,align(f0,hn0,f,hn),align(u0,hn0,u,hn)
                def angles(Rf):
                    t,S=split(Rf.T@Rwo,f0); r=rvec(S)/RAD; a=nrm(np.cross(hd0,pn0)); return t/RAD,r@a,r@pn0,S          # pronation, flexion toward the palm, deviation
                psi=0.
                if limits:
                    g=np.arange(-60,61,6.); ex=lambda x,lo,hi:max(0,x-hi*.8)+max(0,lo*.8-x); cost=[]
                    for a_ in g: t,fl,dv,_=angles(solve(a_*RAD)[2]); cost.append(ex(fl,*s.wrist)**2+2*ex(dv,*s.dev)**2+.6*ex(t,-s.pron,s.pron)**2+.12*a_*a_)
                    w_=np.exp(-(np.array(cost)-min(cost))/(60.+.12*min(cost))); psi=(w_*g).sum()/w_.sum()*RAD
                u,f,Rf,Ru=solve(psi); AR[q]=(Ru,Rf)
                if limits:
                    t,fl,dv,_=angles(Rf); f2,d2,t2=soft(fl,*s.wrist),soft(dv,*s.dev),soft(t,-s.pron,s.pron)
                    a=nrm(np.cross(hd0,pn0)); rv=(a*f2+pn0*d2)*RAD; n=np.linalg.norm(rv); Rw=Rf@(rot(rv/n,n) if n>1e-6 else np.eye(3))@rot(f0,t2*RAD)
                p['arm'+q]=(u,f,Rw@hd0,Rw@pn0)+tuple(arm[4:])
                if limits:
                    A0,N0,U0=J[l+'ankle'],J[l+'knee'],J[l+'upper-leg']; B0=J.get(l+'toe-2-1',J[l+'foot-1']); Rft,toe=W0[q+'F']; th,sh=p['leg'+q][:2]; s0=nrm(A0-N0); L1,L2=np.linalg.norm(N0-U0),np.linalg.norm(A0-N0); hp=at(M,'upperleg01.'+q,U0); an=W0.get(q+'A',W0[q+'a']); ball=W0[q+'a']+Rft@(B0-A0)
                    def leg(psi,an):
                        """knee swivelled about the hip-ankle line; a nearly straight leg takes its facing from the foot"""
                        ha=nrm(an-hp); e,w=two_bone(hp,an,L1,L2,rot(ha,psi)@(W0[q+'n']-W0[q+'h'])); t_,s_=nrm(e-hp),nrm(w-e); kd=t_-s_; ft=Rft@v(0,-1,0); ft=nrm(ft+Rft@v(0,0,-1)*max(0,ft@s_)*0-s_*(ft@s_)); bend=np.linalg.norm(kd); kd=nrm(kd*float(sm(.05,.40,bend))+ft*.30*(1-float(sm(.15,.45,bend)))+1e-6); x=nrm(np.cross(t_,kd)); x=-x if x@(Rp@v(1,0,0))<0 else x
                        Rs=align(s0,np.cross(v(1,0,0),s0),s_,np.cross(x,s_)); return t_,s_,Rs,nrm(kd)
                    W0.setdefault(q+'h',at(M,'upperleg01.'+q,U0)); g=np.arange(-45,46,5.); cost=[]
                    for a_ in g: Rs=leg(a_*RAD,an)[2]; t,S=split(Rs.T@Rft,s0); r=rvec(S)/RAD; ex=lambda x,lo,hi:max(0,x-hi*.7)+max(0,lo*.7-x); cost.append(ex(t/RAD,*s.fyaw)**2+ex(r[1],*s.inv)**2+.10*a_*a_)
                    w_=np.exp(-(np.array(cost)-min(cost))/(60.+.12*min(cost))); psi=(w_*g).sum()/w_.sum()*RAD; t_,s_,Rs,kd=leg(psi,an); t,S=split(Rs.T@Rft,s0); r=rvec(S)/RAD; pi,iv=soft(r[0],*s.ankle),soft(r[1],*s.inv); t2=soft(t/RAD,*s.fyaw)
                    rv=v(pi,iv,r[2])*RAD; n=np.linalg.norm(rv); Rn=Rs@(rot(rv/n,n) if n>1e-6 else np.eye(3))@rot(s0,t2*RAD); an=ball-Rn@(B0-A0); d=math.degrees(rvec(Rft.T@Rn)[0]); t_,s_,Rs,kd=leg(psi,an)
                    W0[q+'A']=an; p['leg'+q]=(t_,s_,Rn,float(np.clip(toe-d,-55,40))); p['knee'+q]=kd
        M=full(); s.Mp=M; s.state=st; return M,p
    def pose_seq(s,ps,**k):
        MM=[];P2=[];prev=None; ps=list(ps)
        for _ in range(4): s.pose(ps[0],prev=prev,**k); prev=s.state                  # settle the elbow plane before the first frame
        for p in ps: M,p2=s.pose(p,prev=prev,**k); prev=s.state; MM.append(M); P2.append(p2)
        return np.array(MM),P2
    # ---------------------------------------------------------------- skinning
    def deform(s,M,prev=None,shapes=True):
        A=M[:,:3,:3]; tr=M[:,:3,3]; sc=abs(np.linalg.det(A[s.h.bi['pelvis.L']]))**(1/3.); R=polar(A); Str=np.einsum('bji,bjk->bik',R,A); nb=len(R); q=np.array([quat(r) for r in R]); ends={}; tw=[]
        segs=[]
        for k,g in enumerate(s.G):
            i=g['ib'][0]; ax=g['ax']; Rb=R[g['ib'][-1]] if g['par'] is not None else R[i]; 
            if g['par'] is not None: P=R[g['par']]; Q=minrot(P@ax,Rb@ax)@P; t,_=split(Q.T@Rb,ax)
            else: Q=Rb; t,_=split(Q.T@R[g['end']],ax)
            if prev is not None: t+=2*math.pi*round((prev[k]-t)/(2*math.pi))
            tw.append(t); segs.append((g,Q,t,R[i]@Str[i]@g['A']+tr[i],Str[i]))
        # signs: every bone agrees with its parent; limbs are chained through the end of the twist
        done={}
        for n in s.order:
            i=s.h.bi[n]; pa=RIG[n]['parent']; 
            if pa:
                ref=done[pa]; 
                if q[i]@ref<0: q[i]=-q[i]
            done[n]=q[i]
        by={(g['nm'],g['q']):x for g,x in zip(s.G,segs)}; qs={}
        for side in'LR':
            for up,lo,par,end in(('upperarm','lowerarm','shoulder01.','wrist.'),('upperleg','lowerleg','pelvis.','foot.')):
                g,Q,t,_,_=by[(up,side)]; a=quat(Q); a=a if a@q[s.h.bi[par+side]]>=0 else -a; qs[(up,side)]=a; e=qmul(a,np.r_[math.cos(t/2),math.sin(t/2)*g['ax']]); g,Q,t,_,_=by[(lo,side)]; b=quat(Q); b=b if b@e>=0 else -b; qs[(lo,side)]=b; e=qmul(b,np.r_[math.cos(t/2),math.sin(t/2)*g['ax']]); i=s.h.bi[end+side]
                if q[i]@e<0:
                    for n in s.order:                                                   # flip the hand or foot with all its children
                        c=n
                        while c and c!=end+side: c=RIG[c]['parent']
                        if c: q[s.h.bi[n]]*=-1
        Qv=s.Wk@q; Cv=np.einsum('vb,bij->vij',s.Wk,A); X=np.einsum('vij,vj->vi',Cv,s.C)+s.Wk@tr; Sv=np.einsum('vb,bij->vij',s.Wk,Str)
        for g,Q,t,o,St in segs:
            ix,w,a=g['ix'],g['w'],g['ax']; h2=t*g['f']/2; qt=np.concatenate([np.cos(h2)[:,None],np.sin(h2)[:,None]*a],1); Qv[ix]+=w[:,None]*qmul(qs[(g['nm'],g['q'])],qt); d=(s.C[ix]-g['A'])@St.T; X[ix]+=w[:,None]*(qrot(qt,d)@Q.T+o); Sv[ix]+=w[:,None,None]*St
        Qv/=np.linalg.norm(Qv,axis=1,keepdims=True); Y=X+qrot(Qv,np.einsum('vij,vj->vi',Sv,s.V-s.C)); s.tw=tw
        fx,fa=s._flex(R); Z=s.smooth(Y); F=s.frames(Z); Z=Z+np.einsum('vij,vj->vi',F,s.D0)*sc*(1-fa); Y=Y+(Z-Y)*s.m
        if shapes and s.relief: Y=Y+normals(Y,BODY)*(fx*sc*s.relief)[:,None]
        return Y
    def deform_seq(s,MM,**k):
        out=np.zeros((len(MM),NB,3),np.float32); prev=None
        for i,M in enumerate(MM): out[i]=s.deform(M,prev=prev,**k); prev=s.tw
        return out
    def _shapes(s):
        """flexion shapes as outward offsets (human metres), driven by joint angles"""
        V,J=s.V,s.h.J; s.sh=[]; N=normals(V,BODY); g=lambda c,r,n=None:np.exp(-((V-c)**2).sum(1)/(2*r*r))*(1 if n is None else np.clip(N@nrm(n)+.25,0,1))
        for q,l,sg in(('L','l-',1),('R','r-',-1)):
            S,E,H,U,K,A=[J[l+k] for k in('shoulder','elbow','hand','upper-leg','knee','ankle')]; fr=nrm(np.cross(nrm(E-S),nrm(np.cross(nrm(E-S),v(0,-1,0)))))*-1; arm=np.abs(V[:,0])>.6*abs(S[0])
            s.sh.append(('elbow',q,s.lap((.012*g(S+(E-S)*.62+v(0,-.03,0),.045,v(0,-1,0))*arm+.006*g(E+(H-E)*.22+v(0,-.02,0),.035)*arm)[:,None],2)[:,0]))
            s.sh.append(('knee',q,s.lap((.010*g(K+(A-K)*.30+v(0,.05,0),.055,v(0,1,0)))[:,None],2)[:,0]))
            s.sh.append(('raise',q,s.lap((.007*g(S*[.45,1,1]+v(0,.02,.050),.045,v(0,.3,1)))[:,None],4)[:,0]))
    def _flex(s,R):
        o=np.zeros(NB); fa=np.zeros((NB,1)); J=s.h.J; bi=s.h.bi
        for k,q,d in s.sh:
            l='l-' if q=='L' else 'r-'
            if k=='raise': u=R[bi['spine01']].T@R[bi['upperarm02.'+q]]@nrm(J[l+'elbow']-J[l+'shoulder']); w=float(sm(-.2,.8,u[2]))
            else:
                a,b,c=(('shoulder','elbow','hand') if k=='elbow' else ('upper-leg','knee','ankle')); r1,r2=R[bi[('upperarm02.' if k=='elbow' else 'upperleg02.')+q]],R[bi[('lowerarm01.' if k=='elbow' else 'lowerleg01.')+q]]; ang=math.acos(np.clip(r1@nrm(J[l+b]-J[l+a])@(r2@nrm(J[l+c]-J[l+b])),-1,1))/RAD; w=float(sm(35,120,ang))
            if w:
                o+=d*w
                for k2,q2,m in s.fd:
                    if k2==k and q2==q: fa=np.maximum(fa,m*w)
        return o,fa
    # ---------------------------------------------------------------- things worn on the skin
    def bind(s,V,k=4):
        V=np.asarray(V,float); N=normals(s.V,BODY); ix=np.zeros((len(V),k),int); w=np.zeros((len(V),k)); x2=(s.V**2).sum(1)
        for i in range(0,len(V),1500): D=((V[i:i+1500]**2).sum(1)[:,None]+x2[None]-2*V[i:i+1500]@s.V.T); j=np.argpartition(D,k,1)[:,:k]; d=np.maximum(np.take_along_axis(D,j,1),0); ix[i:i+1500]=j; w[i:i+1500]=1/(d+1e-6)
        w/=w.sum(1,keepdims=True); F=s.frames(s.lap(s.V,2)); d=np.einsum('vkji,vkj->vki',F[ix],V[:,None]-s.V[ix]); return ix,w,d
    def follow(s,b,X,scale=1.):
        ix,w,d=b; F=s.frames(s.lap(np.asarray(X,float),2)); return ((X[ix]+np.einsum('vkij,vkj->vki',F[ix],d)*scale)*w[:,:,None]).sum(1)
def demo(who,f,out):
    sys.path[:0]=[(LANKA+'/lib')]; import time; from kumbha_view import panel,grid,SK; mod=__import__(who); h=mod.human()
    if who=='hanuman': import hanuman_body as hb; h=hb.human(); p=hb.pose(f,110/h.H); M0=h.pose(p)
    else:
        P=[]; o=h.pose; h.pose=lambda p:(P.append(dict(p)),o(p))[1]
        if who=='ram': mod.pose_one(f)
        else: ff,X=mod.params(); mod.pose_one(X[list(ff).index(f)],f/24)
        h.pose=o; p=P[-1]; M0=h.pose(p)
    t=time.time(); R=Rig(h); print('Rig %.1fs'%(time.time()-t)); A=h.deform(M0)[:NB]; t=time.time(); M,p2=R.pose(p); t1=time.time(); B=R.deform(M); print('pose %.0f ms, deform %.0f ms'%((t1-t)*1e3,(time.time()-t1)*1e3)); rows=[]
    for X,M_,lb in((A,M0,'before'),(B,M,'after')):
        J=h.J; j=lambda b,k:h.at(M_,b,J[k]); c=(X.min(0)+X.max(0))/2; s_=560/np.ptp(X[:,2]); b=[(X,BODY,SK)]; Yw=math.degrees(math.atan2(p['Rp'][0,1]*-1,p['Rp'][1,1])) if who=='ram' else 0; pn=lambda az,el,c,k,w=400,lab=None:panel(b,az+Yw,el,c,s_*k,w,600,lab)
        rows.append([pn(0,0,c,1,470,lb),pn(180,0,c,1,470),pn(90,0,c,1,400)]); rows.append([pn(20,10,j('upperarm01.L','l-shoulder'),2.6),pn(-20,10,j('upperarm01.R','r-shoulder'),2.6),pn(160,10,j('upperarm01.L','l-shoulder'),2.6)]); rows.append([pn(0,10,j('wrist.L','l-hand'),3.6),pn(0,10,j('wrist.R','r-hand'),3.6),pn(60,10,j('foot.L','l-ankle'),3),pn(60,10,j('foot.R','r-ankle'),3)])
    H=[np.concatenate(r,1) for r in rows]; W=max(x.shape[1] for x in H); H=[np.pad(x,((0,0),(0,W-x.shape[1]),(0,0))) for x in H]; a=np.concatenate(H[:3],0); b_=np.concatenate(H[3:],0); from PIL import Image; Image.fromarray(np.concatenate([a,np.full((len(a),12,3),255,np.uint8),b_],1)).save(out)
def test():
    """small even steps in, no big step out: worst second difference of any skin vertex per sweep"""
    import mh; h=mh.ram(); R=Rig(h); J=h.J; n=61; T_=np.linspace(0,1,n); bad=0; e=lambda el,az:v(math.sin(el*RAD)*math.cos(az*RAD),-math.sin(el*RAD)*math.sin(az*RAD),-math.cos(el*RAD)); base=lambda:mh.neutral(h)
    def arm(el,az,fe,fa,w=0.,c=(0,0)): p=base(); f=e(fe,fa); n=e(fe-90,fa); w*=RAD; p['armL']=(e(el,az),f,f*math.cos(w)-n*math.sin(w),n*math.cos(w)+f*math.sin(w),.3,.2); p['clavL']=c; return p
    S={'clavicle forward -10..10':[arm(90,60,90,80,0,(5,20*t-10)) for t in T_],'clavicle up 0..30':[arm(100,20,110,40,0,(30*t,0)) for t in T_],'elbow bend 60..0..-10':[arm(90,45,90,105-70*t) for t in T_],
       'overhead, bend 40..0':[arm(165,30,125+40*t,30+70*(1-t)) for t in T_],'elevation 10..165':[arm(10+155*t,30,14+155*t,45) for t in T_],'wrist flexion -100..100':[arm(80,40,80,70,200*t-100) for t in T_]}
    for k,ps in S.items():
        for nm,seq in(('single',np.array([R.pose(p)[0] for p in ps])),('sequence',R.pose_seq(ps)[0])):
            X=R.deform_seq(seq); d1=np.linalg.norm(np.diff(X,axis=0),axis=2).max(1)*1e3; d2=np.linalg.norm(np.diff(X,2,axis=0),axis=2).max(1)*1e3; ok=d2.max()<8; bad+=not ok; print('%-26s %-8s step max %.1f mm, change of step max %.1f mm at %d  %s'%(k,nm,d1.max(),d2.max(),d2.argmax()+1,'ok' if ok else 'JUMP'))
    print('FAILED' if bad else 'all smooth'); return bad
if __name__=='__main__': sys.exit(test()) if sys.argv[1]=='test' else demo(sys.argv[1],int(sys.argv[2]),sys.argv[3])
