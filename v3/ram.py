"""Ram, the archer on top of the tower. build(M,coll,q); feet(frame) -> foot contact points; nock() -> world path of the arrow head.
bake (once, inside Blender): tools/bl.py -P v3/ram.py -- bake      writes lib/ram_*.pc2 / .npz (cloth simulation, hair, arcs)"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys,os; sys.path[:0]=[(LANKA+'/v3'),(LANKA+'/v2'),(LANKA+'/src'),(LANKA+'/lib')]
from mh import *; from ram_kit import *
LIB=(LANKA+'/lib/'); BASE=LIB+'ram_'; F0,F1=540,720; FN=np.arange(F0,F1+1)                  # still before F0 (he is a few pixels tall)
_D=np.load(BASE+'fit.npz'); X0=_D['X']; SC=float(_D['SC']); ORG=X0[17:20]; A=nrm(v(.565,.815,.02)); C=nrm(v(A[1],-A[0],0)); YA=math.degrees(math.atan2(A[0],-A[1])); UP=v(0,0,1); AL=.86*1.10; BX,BZ=.965,.69; BSC=np.array([BX,1.,BZ])      # bow scale: X along the arrow, Z height
_H=None
def human():
    """lean athletic young ascetic, original face"""
    global _H
    if _H is None:
        import vhead; _H=Human({'macrodetails/asian-male-young':.5,'macrodetails/caucasian-male-young':.5,T_+'maxmuscle-averageweight':.55,T_+'averagemuscle-averageweight':.45,P_+'maxmuscle-averageweight-idealproportions':.7,'torso/torso-vshape-incr':.45,'stomach/stomach-tone-incr':.6,'*arms/?-upperarm-shoulder-muscle-incr':.3},vhead.sculpt('ram'),amp=.7); h=_H; B_=h.V[:13380]; tw=np.clip(sum(h.W[:13380,h.bi[n]] for n in h.names if n.startswith(('spine','clavicle','shoulder','upperarm','lowerarm','upperleg','lowerleg','pelvis','neck01','neck02'))),0,1); tw=lap(np.stack([tw]*3,1),h.E,5)[:,:1]
        for it,k in((4,.30),(14,.42)): S_=lap(B_.copy(),h.E,it); N_=normals(B_,BODY); d_=((B_-S_)*N_).sum(1,keepdims=True); B_+=N_*np.clip(d_*k,-.006,.006)*tw
    return _H
_RG=None
def rig():
    global _RG
    if _RG is None: import ram_rigfix; _RG=ram_rigfix.Rig(human())      # frozen copy (v3/rigfix.py of 18:49): later versions must not move a baked character
    return _RG
def raise_(f): return sm5(566,602,f)
def draw_(f): return sm5(608,650,f)*(1-.012*np.sin(f*.9)*sm(640,660,f))
def tang(d,a): d=nrm(np.array(d,float)); u=nrm(np.cross(d,v(.13,.31,.94))); w=np.cross(d,u); return nrm(d+u*a[0]+w*a[1])
PRI=dict(tL=nrm(A*.75-v(0,0,.62)),sL=nrm(-A*.10-v(0,0,1)),tR=nrm(-A*.42+C*.15-v(0,0,.85)),sR=nrm(-A*.62-v(0,0,.75)))
def rot(ax,a): ax=nrm(ax); K_=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); return np.eye(3)+math.sin(a)*K_+(1-math.cos(a))*K_@K_
FOOT_L=v(.633,1.277,62.848); FOOT_R=v(.123,.760,62.844)                                                       # agreed contact of the rear foot (ball), fixed for the tower
def _pose(f,dA):
    """frame -> world bone matrices, bow frame (3x3 columns X arrow, Y, Z up; origin grip), nock point, draw 0..1. Built from the contacts: string at the mouth corner, straight bow arm, planted feet"""
    h=human(); J=h.J; t=f/24.; r=float(raise_(f)); d=float(draw_(f)); br=math.sin(t*2.); hold=float(sm(636,668,f)); tr=lambda s:hold*.0013*(math.sin(f*1.15+s)+.6*math.sin(f*1.85+2*s)); push=float(sm(672,684,f))
    Rp=eul(X0[3]+6,X0[4],X0[5]); Rc=eul(X0[6]+7+(1-r)*8-d*1.5+2.*push+.6*br,X0[7]+4+(1-r)*16-d*6,X0[8]-6+.5*br+1.*push); Rh=eul(3+(1-r)*14,YA-10-(1-r)*12,-2)
    p=dict(pos=X0[:3],Rp=Rp,Rc=Rc,Rh=Rh,clavL=(-5+.6*br,1.05+8*r),clavR=(3+.6*br,-1.05-13*d),jaw=0); g={k:tang(PRI[k],X0[9+2*i:11+2*i]) for i,k in enumerate(PRI)}
    p['legL']=(g['tL'],g['sL'],eul(0,YA-14,0),0); p['legR']=(g['tR'],g['sR'],np.eye(3),0); p['armL']=(A,A,A,C,.8,0.); p['armR']=(nrm(-A*.6+C*.6),A,A,-C,.55,0.)
    M0=h.pose(p); sway=-UP*.028-A*.083-C*.066+A*(.022*push+.004*math.sin(t*1.7))+UP*(-.012*push+.0035*br)+C*.004*math.sin(t*1.1); p['pos']=X0[:3]+sway/SC
    # legs: ankles fixed in the world, knees follow. The rear heel is up, the foot keeps an open angle to the shin, the toes stay flat
    pitch=30.; RfR=eul(pitch,YA-34,0); b0=np.array([*J['r-foot-1'][:2],h.V[:13380,2].min()+.004])
    for q,l in(('L','l-'),('R','r-')):
        an=h.at(M0,'foot.L',J['l-ankle']) if q=='L' else (FOOT_R-ORG)/SC-RfR@(b0-J['r-ankle']); kn=h.at(M0,'lowerleg01.'+q,J[l+'knee']); hp=h.at(M0,'upperleg01.'+q,J[l+'upper-leg'])+sway/SC; an=an+dA[q]/SC; pol=kn-hp if q=='L' else nrm(kn-hp)+C*.35; e,w=two_bone(hp,an,np.linalg.norm(J[l+'knee']-J[l+'upper-leg']),np.linalg.norm(J[l+'ankle']-J[l+'knee']),pol); p['leg'+q]=(nrm(e-hp),nrm(w-e))+((p['legL'][2],0) if q=='L' else (RfR,-pitch*.72))
    aim=nrm(A*1.-UP*.045); low=nrm(A*.55+C*.45-UP*.62); ax=nrm(low*(1-r)+aim*r); z=nrm(UP*(.35+.65*r)+A*(.75*(1-r))+C*(.10*r+.25*(1-r))); z=nrm(z-ax*(z@ax)); RB=np.stack([ax,np.cross(z,ax),z],1); side=-RB[:,1]
    M=h.pose(p); at=lambda b,x:h.at(M,b,x)*SC+ORG; sL=at('upperarm01.L',J['l-shoulder']); K=lambda l:np.mean([J[l+f'finger-{i}-1'] for i in(2,3,4,5)],0); seg=lambda a,b:np.linalg.norm(J[a]-J[b])*SC
    mc=at('head',J['mouth']+v(-.052,-.052,-.050))                                                     # corner of the mouth, on the skin
    # grip: on the arrow line through the mouth corner, at the reach of a nearly straight arm
    Lr=.997*(seg('l-shoulder','l-elbow')+seg('l-elbow','l-hand'))+np.linalg.norm(K('l-')-J['l-hand'])*SC*.92; q_=mc-sL; b_=q_@aim; s_=-b_+math.sqrt(max(b_*b_-(q_@q_-Lr*Lr),1e-4)); G1=mc+aim*s_; G0=sL+A*.34+C*.16-UP*.38; G=G0*(1-r)+G1*r+v(tr(0),tr(1),tr(2))
    dl=(.204+.527*d)*BX; nk1=G-RB[:,0]*dl; nk=nk1
    def reach(q,l,palm,hd0_,pn0_,curl,pole,fol,pfol):
        """palm: world position of the knuckle centre. The hand keeps fol of the forearm direction and pfol of its natural palm facing, so the wrist stays in range"""
        l1,l2=np.linalg.norm(J[l+'elbow']-J[l+'shoulder']),np.linalg.norm(J[l+'hand']-J[l+'elbow']); hd,pn=nrm(hd0_),nrm(pn0_); u0,f0=nrm(J[l+'elbow']-J[l+'shoulder']),nrm(J[l+'hand']-J[l+'elbow']); hn0=nrm(np.cross(u0,v(0,-1,0))); _,h0,p0=rig()._hand0(l,1 if q=='L' else -1)
        for it in range(6):
            pn_=nrm(pn-hd*(pn@hd)); p['arm'+q]=(p['arm'+q][0],p['arm'+q][1],hd,pn_,curl,0.); M_=h.pose(p); Rw=M_[h.bi['wrist.'+q]][:3,:3]; w=(palm-ORG)/SC-Rw@(K(l)-J[l+'hand']); s=h.at(M_,'upperarm01.'+q,J[l+'shoulder']); po=pole if _ELB is None else (_ELB[q][int(f)-F0]-ORG)/SC-s
            Dv=np.linalg.norm(w-s); k0=.86*(l1+l2); k1=.125*(l1+l2); w=w if q=='L' or Dv<k0 else s+(w-s)/Dv*(k0+k1*math.tanh((Dv-k0)/k1)); e,w=two_bone(s,w,l1,l2,po); u_,f_=nrm(e-s),nrm(w-e); p['arm'+q]=(u_,f_,hd,pn_,curl,0.)
            hn=np.cross(u_,f_); n_=np.linalg.norm(hn)
            if n_<.02: break
            Rf=align(f0,hn0,f_,hn/n_); hd=nrm(hd*.4+.6*nrm(nrm(hd0_)*(1-fol)+Rf@h0*fol)); pn=nrm(pn*.4+.6*nrm(nrm(pn0_)*(1-pfol)+Rf@p0*pfol))
    X_,Z_=RB[:,0],RB[:,2]; pL=nrm(side*.80-Z_*.55); reach('L','l-',G-pL*.021+X_*.024,X_*1.+Z_*.20*r,pL,[.55,.62,.70,.74,.78],nrm(-UP*.55-side*.9),.35+.25*(1-r),.0)
    pR=nrm(-side*.94+Z_*.10); reach('R','r-',nk-X_*.010+side*.016-Z_*.006,X_*1.-side*.06-Z_*.02,pR,[.95,.50,.54,.56,.90],nrm(C*1.-A*.32+UP*(.16*r-.35*(1-r))),.80,.40)
    M,_=rig().pose(p,limits=False); B=np.tile(np.eye(4),(len(M),1,1)); B[:,:3,:3]=M[:,:3,:3]*SC; B[:,:3,3]=M[:,:3,3]*SC+ORG; return B,RB,G,nk,d
_ELB=None
def _contact(B):
    h=human(); J=h.J; z0=h.V[:13380,2].min(); o={}
    for q,l in(('L','l-'),('R','r-')): m=B[h.bi['foot.'+q]]; o[q]=m[:3,:3]@np.array([*(((J[l+'ankle']+J[l+'foot-1'])/2)[:2] if q=='L' else J[l+'foot-1'][:2]),z0])+m[:3,3]
    return o
_dA={q:np.zeros(3) for q in'LR'}
def pose_one(f):
    """as _pose, with the ankles nudged until both soles sit exactly on FOOT_L / FOOT_R"""
    dA={q:x.copy() for q,x in _dA.items()}
    for k in range(6):
        r=_pose(f,dA); c=_contact(r[0]); e={'L':FOOT_L-c['L'],'R':FOOT_R-c['R']}
        if max(np.abs(e['L']).max(),np.abs(e['R']).max())<.0006: break
        for q in'LR': dA[q]+=e[q]
    _dA.update(dA); return r
_P=None
def poses():
    global _P,_ELB
    if _P is None and os.path.exists(BASE+'pose.npz') and 'solve' not in sys.argv and 'body' not in sys.argv: z=np.load(BASE+'pose.npz'); _P=[z[k] for k in('B','RB','G','nk','d')]
    if _P is None:
        r=[pose_one(f) for f in FN]; B=np.array([a[0] for a in r]); h=human()                      # pass 1; pass 2 follows a smoothed elbow path, so the hinge never snaps
        E={q:np.einsum('fij,j->fi',B[:,h.bi['lowerarm01.'+q]][:,:3,:3],h.J[l+'elbow'])+B[:,h.bi['lowerarm01.'+q]][:,:3,3] for q,l in(('L','l-'),('R','r-'))}; _ELB={q:gsmooth(gsmooth(x,.20),.12) for q,x in E.items()}
        r=[pose_one(f) for f in FN]; _P=[np.array([a[k] for a in r]) for k in range(5)]
        if 'body' in sys.argv: np.savez(BASE+'pose.npz',**dict(zip(('B','RB','G','nk','d'),_P)))
    return _P
def feet(frame):
    """world contact points under the soles (ball of the foot) and the foot headings at a frame: dict(L=(xyz,yaw), R=(xyz,yaw)). L is the front foot, screen right. Constant: he never steps."""
    h=human(); J=h.J; B=poses()[0][int(np.clip(frame,F0,F1))-F0]; z0=h.V[:13380,2].min(); o={}
    for q,l in(('L','l-'),('R','r-')): m=B[h.bi['foot.'+q]]; b=np.array([*(((J[l+'ankle']+J[l+'foot-1'])/2)[:2] if q=='L' else J[l+'foot-1'][:2]),z0]); d=m[:3,:3]@v(0,-1,0); o[q]=(m[:3,:3]@b+m[:3,3],math.atan2(d[0],-d[1]))
    return o
def nock():
    """(720,3) arrow head positions, for look3.key(sc,nock)"""
    _,RB,G,nk,_=poses(); h=nk+RB[:,:,0]*AL; return np.concatenate([np.repeat(h[:1],F0-1,0),h])
def charge():
    """the real blue light at the bow hand, for look3/post3: dict(pos (720,3) world, power (720,) watts, rising smoothly, grow (720,) 0..1, px (720,2) in 960x540). Also saved as lib/ram_charge.npz"""
    from cam2 import P as P2
    _,RB,G,nk,_=poses(); f=np.arange(NF)+1.; p=G+RB[:,:,0]*.10-RB[:,:,1]*.03; p=np.concatenate([np.repeat(p[:1],F0-1,0),p]); g=GROW(f); return dict(pos=p,power=np.maximum(g,0)**1.5*1000.,grow=g,px=np.array([P2(t,x)[:2] for t,x in zip(T,p)]))
GROW=lambda f:np.interp(f,[684,688,694,700,706,712,720],[0,.10,.30,.52,.80,.95,1.])
# ------------------------------------------------------------------ garments in rest space
def shell(h,mask,off,smooth=4,nsub=1,rel=None,thick=.6):
    V=h.V[:13380]; N=normals(V,BODY); F=BODY[mask(V[BODY].mean(1))]; ix,F=sub(F); E=edgesof(F); Y=lap(V[ix],E,smooth); Y=Y+nrm(lap(N[ix],E,4))*off; W=h.W[ix]; Y,F,W=subdivide(Y,F,W,nsub)
    if rel is not None: Y=Y+normals(Y,F)*rel(Y)[:,None]
    n=normals(Y,F); e=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]]]); k=np.sort(e,1); _,iv,ct=np.unique(k,axis=0,return_inverse=True,return_counts=True); b=e[ct[iv.ravel()]==1]; b=b[b[:,0]!=b[:,1]]; o=len(Y)
    return np.concatenate([Y,Y-n*off*thick]),[F,np.stack([b[:,1],b[:,0],b[:,0]+o,b[:,1]+o],1)],np.concatenate([W,W])
def dhoti_rest(h):
    """cage for the simulation: loose wrapped cloth from the waist to mid calf"""
    V=h.V[:13380]; J=h.J; pz=J['pelvis'][2]; kz=J['l-knee'][2]; zt=pz+.060; zh=kz-.215; N=normals(V,BODY); c=V[BODY].mean(1); lg=sum(h.W[:13380,h.bi[n]] for n in h.names if n.startswith(('upperleg','lowerleg','pelvis','root','spine05','spine04')))
    F=BODY[(c[:,2]<zt)&(c[:,2]>zh+.010*np.sin(9*np.arctan2(c[:,1],np.abs(c[:,0])-.1)))&(lg[BODY].mean(1)>.6)]; ix,F=sub(F); E=edgesof(F); Y=lap(V[ix].copy(),E,14); n=nrm(lap(N[ix],E,8)); W=smooth_weights(h.W[ix],E,6); t=(zt-Y[:,2])/(zt-zh)
    Y=Y+n*(.010+.030*sm(.02,.35,t)+.012*sm(.45,.85,t))[:,None]; w=np.exp(-(Y[:,0]/.055)**2)*sm(pz-.03,pz-.12,Y[:,2]); Y[:,2]-=.07*w; Y,F,W=subdivide(Y,F,W,2); Y=lap(Y,edgesof(F),3); t=(zt-Y[:,2])/(zt-zh)
    an=np.arctan2(Y[:,1],np.abs(Y[:,0])-.10-.04*t); sd=np.sign(Y[:,0]); fr_=np.exp(-((an+1.35)/.75)**2)                                       # knife pleats at the front, looser wrap folds behind
    pl=.0075*(np.abs(((an*16/np.pi+2.2*t*sd)%2)-1)*2-1)*(.45+fr_)+.0040*np.sin(an*9+t*13*sd+1.5*np.sin(t*7)); Y=Y+normals(Y,F)*(pl*sm(.02,.14,t))[:,None]
    return Y,F,W,np.where(t<.06,1.,0.),t
def grid(nu,nv): i=(np.arange(nu-1)[:,None]*nv+np.arange(nv-1)).ravel(); return np.stack([i,i+nv,i+nv+1,i+1],1)
def beads(P_,r,n=7):
    a=np.linspace(0,np.pi,n); b=np.linspace(0,2*np.pi,10,endpoint=False); Vs=[];o=0;Fs=[]; q=np.stack([np.sin(a)[:,None]*np.cos(b),np.sin(a)[:,None]*np.sin(b),np.cos(a)[:,None]*np.ones(10)],-1).reshape(-1,3); i=np.arange(n-1)[:,None]*10; j=np.arange(10); f=np.stack([i+j,i+10+j,i+10+(j+1)%10,i+(j+1)%10],-1).reshape(-1,4)
    for k,p in enumerate(P_): s=r*(1+.12*math.sin(k*2.3)); Vs.append(p+q*s*(1+.10*np.sin(q[:,:1]*9+k)*np.sin(q[:,1:2]*9))); Fs.append(f+o); o+=len(q)
    return np.concatenate(Vs),np.concatenate(Fs)
def attach(P_,h): return h.W[:13380][nearest(P_,h.V[:13380])]
class Gear:
    """ornaments built on the finished skin of each frame: loops are threaded over the body, then rigid beads, strap, belt and cuffs are laid along them.
    materials: 0 thread 1 leather 2 gold 3 rudraksha 4 (unused) 5 waist cloth"""
    def __init__(s,h,S,FF):
        s.h=h; s.FF=FF; V=h.V[:13380]; J=h.J; s.V=np.asarray(S@V); W=np.asarray(S@h.W[:13380]); g=lambda *k:sum(W[:,h.bi[n]] for n in h.names if n.startswith(k)); tr=g('spine','pelvis','root','clavicle','shoulder','neck','breast'); s.trunk=tr>.5
        s.limb={(a,q):sum(W[:,h.bi[n]] for n in h.names if n.endswith('.'+q) and n.startswith(k))>.5 for a,k in(('fore',('lowerarm','wrist')),('up',('upperarm',)),('shin',('lowerleg','foot'))) for q in'LR'}
        TV=V[np.clip(sum(h.W[:13380,h.bi[n]] for n in h.names if n.startswith(('spine','pelvis','root','clavicle','shoulder','neck'))),0,1)>.6]; pz=J['pelvis'][2]; nz=J['neck'][2]; s.pz=pz; zc=(nz+pz)/2+.055; s.loops={}
        def ring(fz,n,w=.020,lim=None):
            q=[]
            for t in np.linspace(0,2*np.pi,n,endpoint=False):
                d=v(math.sin(t),-math.cos(t),0); r=.12
                for _ in range(3): z=fz(d,r); m=TV[(np.abs(TV[:,2]-z)<w)&(np.abs(TV@v(math.cos(t),math.sin(t),0))<.040)]; r=(m@d).max() if len(m) else r
                q.append(d*r+v(0,0,fz(d,r)))
            q=np.array(q); return sum(np.roll(q,k,0) for k in range(-3,4))/7
        s.loops['thread']=ring(lambda d,r:min(zc+1.32*d[0]*r,nz-.022),130); s.loops['strap']=ring(lambda d,r:min(zc-1.05*d[0]*r,nz-.020),130)
        s.loops['mala1']=ring(lambda d,r:nz-.018-.080*((1-d[1])/2)**2.2,72); s.loops['mala2']=ring(lambda d,r:nz-.026-.170*((1-d[1])/2)**2.4,100); s.loops['belt']=ring(lambda d,r:pz+.055,96)
        s.rg=rig(); s.b={k:s.rg.bind(q) for k,q in s.loops.items()}
    def thread(s,k,body,X,N,tree,off,smooth=2):
        """follow the skin, then keep the whole loop at least off above it, taut and smooth"""
        q=np.asarray(s.rg.follow(s.b[k],body,SC))
        def lift(q,it=3):
            for _ in range(it): _,ix=tree.query(q,k=6); d=((q[:,None]-X[ix])*N[ix]).sum(-1).max(1); o=nrm(N[ix].mean(1)); p=np.clip(off-d,-.0,.03); q=q+o*p[:,None]
            return q
        for _ in range(smooth): q=lift(q,2); q=(np.roll(q,1,0)+2*q+np.roll(q,-1,0))/4
        q=lift(q); _,ix=tree.query(q,k=10); o=nrm(N[ix].mean(1)); o=nrm(np.roll(o,1,0)+2*o+np.roll(o,-1,0)); L=np.linalg.norm(np.roll(q,-1,0)-q,axis=1); c=np.r_[0,np.cumsum(L)]; u=np.linspace(0,c[-1],len(q),endpoint=False); Q=np.concatenate([q,q[:1]]); O=np.concatenate([o,o[:1]]); f=lambda A_:np.stack([np.interp(u,c,A_[:,j]) for j in range(3)],1); return f(Q),nrm(f(O))
    def frame(s,body,X,B):
        """-> V,F,mat in world metres"""
        from scipy.spatial import cKDTree
        h=s.h; J=h.J; N=normals(X,s.FF); it=np.nonzero(s.trunk)[0]; Xt,Nt=X[it],N[it]; tree=cKDTree(Xt); P_=[]; add=lambda V_,F_,m:P_.append((V_,F_,m,np.zeros((len(V_),1)))); M=lambda b,x:B[h.bi[b]][:3,:3]@x+B[h.bi[b]][:3,3]; wrap=lambda a:np.concatenate([a,a[:2]])
        q,o=s.thread('thread',body,Xt,Nt,tree,.0024)
        up=np.cross(nrm(np.roll(q,-1,0)-np.roll(q,1,0)),o)
        for k in range(3): a=np.linspace(0,2*np.pi*48,len(q),endpoint=False)+k*2.094; w=(k-1)*.0030*np.sin(np.linspace(0,9.42,len(q))); add(*tube(wrap(q+o*(.0011*np.cos(a))[:,None]+up*(.0017*np.sin(a)+w)[:,None]),.0011,6),0)
        q,o=s.thread('strap',body,Xt,Nt,tree,.0042,4); V_,F_=ribbon(q,o,.0145,.0042); add(V_,[F_],1); sd=nrm(np.cross(nrm(np.roll(q,-1,0)-np.roll(q,1,0)),o))
        for e in(-1,1): add(*tube(wrap(q+sd*e*.0108+o*.0043),.0007,5),0)
        for nm,rb in(('mala1',.0062),('mala2',.0052)):
            q,o=s.thread(nm,body,Xt,Nt,tree,rb*1.08+(.0045 if nm=='mala2' else .0),3); V_,F_=beads(q,rb); add(V_,[F_],3); add(*tube(wrap(q),.0008,5),0)
            if nm=='mala2': c=q[0]+o[0]*.004-UP*.016; V_,F_=beads([c,c-UP*.019],.0095); add(V_,[F_],2)
        # waistband: cloth folds, leather belt, two gold cords, clasp
        q,o=s.thread('belt',body,Xt,Nt,tree,.0060,3); ax=nrm(B[h.bi['spine05']][:3,2]); o=nrm(o-ax*(o@ax)[:,None]); m_=len(q); th=np.linspace(0,2*np.pi,m_,endpoint=False)
        def loft(pr,m,wv=None): X_=np.concatenate([q+o*((b+(0 if wv is None else wv(th,a)))*np.ones(m_))[:,None]+ax*a for a,b in pr]); a_=np.arange(len(pr)-1)[:,None]*m_; b_=np.arange(m_); add(X_,[np.stack([a_+b_,a_+(b_+1)%m_,a_+m_+(b_+1)%m_,a_+m_+b_],-1).reshape(-1,4)],m)
        loft([(a,.002+.010*math.cos(a/.046*1.45)) for a in np.linspace(-.046,.046,19)],5,lambda t,a:.0026*np.sin(a*330+1.6*np.sin(t*3))+.0012*np.sin(a*610+2.2*np.sin(t*5)))
        loft([(-.0155,.010),(-.0145,.0155),(-.006,.0168),(.006,.0168),(.0145,.0155),(.0155,.010)],1)
        for a in(-.0150,.0150): add(*tube(wrap(q+o*.0168+ax*a),.0022,8),2)
        c=q[0]+o[0]*.0175; n0=o[0]; sx=nrm(np.cross(ax,n0)); r=np.linspace(0,1,12); a=np.linspace(0,2*np.pi,48,endpoint=False); prof=.0100*(1-r**3)+.0030*np.cos(r*17); rr=.0290*np.outer(r,np.ones(48))*(1+.10*np.cos(a*8)*(r[:,None]>.6)); X_=(c+sx*(rr*np.cos(a))[...,None]+ax*(rr*np.sin(a))[...,None]+n0*prof[:,None,None]).reshape(-1,3); i=np.arange(11)[:,None]*48; jj=np.arange(48); add(X_,[np.stack([i+jj,i+48+jj,i+48+(jj+1)%48,i+(jj+1)%48],-1).reshape(-1,4)],2)
        # bead tie round the topknot, rigid with the head
        import skin3_v3; c0,rk,ka=skin3_v3.knot(h); c0=np.asarray(c0,float); ka=nrm(np.asarray(ka,float)); ux=nrm(np.cross(ka,v(0,1,.01))); uy=np.cross(ka,ux); nb=int(2*np.pi*rk*1.06/.0098); a=np.linspace(0,2*np.pi,nb,endpoint=False)
        for dz_ in(-.0048,.0048): V_,F_=beads(np.array([M('head',c0+ka*(rk*.10+dz_)+(ux*math.cos(x+dz_*60)+uy*math.sin(x+dz_*60))*rk*1.06) for x in a]),.0051*SC); add(V_,[F_],3)
        # sleeves and rings round the limbs
        def put(kind,Q_,ja,jb,ba,bb,prof,m,n=64):
            sel=s.limb[(kind,Q_)]|(s.limb[('up',Q_)] if (kind,Q_)==('fore','L') else False); Y=X[sel]; a=M(ba+'.'+Q_,J[ja]); b=M(bb+'.'+Q_,J[jb]); d=b-a; L=np.linalg.norm(d); d=d/L; R=B[h.bi[(ba[:-2] if ba[-2:]=='01' else ba)+('02' if ba[-2:]=='01' else '')+'.'+Q_]][:3,:3]; u=R@v(0,-1,.2); u=nrm(u-d*(u@d)); w=np.cross(d,u); t=(Y-a)@d/L; e=(Y-a)-((Y-a)@d)[:,None]*d; ok_=np.linalg.norm(e,axis=1)<.085; t=np.where(ok_,t,9.); ph=np.linspace(0,2*np.pi,n,endpoint=False); D=np.cos(ph)[:,None]*u+np.sin(ph)[:,None]*w; Rr=[]
            ts=np.linspace(min(x for x,_ in prof),max(x for x,_ in prof),max(3,int((prof[-1][0]-prof[0][0])/.03)+1))
            for x in ts: k=np.abs(t-x)<.022; r=(e[k]@D.T).max(0); Rr.append(np.maximum(r,(np.roll(r,1)+np.roll(r,-1)+2*r)/4)+.0008)
            Rr=np.array(Rr); Rr=np.maximum(Rr,np.concatenate([(Rr[:1]+Rr[1:2])/2,(Rr[:-2]+2*Rr[1:-1]+Rr[2:])/4,(Rr[-1:]+Rr[-2:-1])/2]) if len(Rr)>2 else Rr); V_=[]
            for x,off in prof: k=np.clip(np.searchsorted(ts,x)-1,0,len(ts)-2); f=(x-ts[k])/(ts[k+1]-ts[k]); V_.append(a+d*L*x+D*(np.maximum(Rr[k]*(1-f)+Rr[k+1]*f,0)+off)[:,None])
            i=np.arange(len(prof)-1)[:,None]*n; jj=np.arange(n); add(np.concatenate(V_),[np.stack([i+jj,i+(jj+1)%n,i+n+(jj+1)%n,i+n+jj],-1).reshape(-1,4)],m)
        band=lambda t0,w,of:[(t0-w,.0004),(t0-w*.95,of*.8),(t0-w*.72,of*1.25),(t0-w*.45,of*.8),(t0,of*1.05),(t0+w*.45,of*.8),(t0+w*.72,of*1.25),(t0+w*.95,of*.8),(t0+w,.0004)]; hoop=lambda t0,w,of:[(t0-w,.0004),(t0-w*.9,of*.8),(t0-w*.4,of),(t0,of*1.12),(t0+w*.4,of),(t0+w*.9,of*.8),(t0+w,.0004)]
        f_=('l-elbow','l-hand','lowerarm01','wrist'); put('fore','L',*f_,[(.38,.0010),(.383,.0056)]+[(x,.0060+.0005*math.sin(x*120)) for x in np.linspace(.39,.88,40)]+[(.887,.0050),(.89,.0004)],1); put('fore','L',*f_,hoop(.395,.016,.0082),2); put('fore','L',*f_,hoop(.875,.016,.0062),2)
        for x in(.50,.63,.76): put('fore','L',*f_,hoop(x,.010,.0078),1)                                               # lacing straps of the arm guard
        f_=('r-elbow','r-hand','lowerarm01','wrist'); put('fore','R',*f_,[(.79,.0004),(.793,.0034)]+[(x,.0036+.0006*math.sin(x*160)) for x in np.linspace(.80,.90,12)]+[(.907,.0034),(.91,.0004)],1); put('fore','R',*f_,hoop(.795,.010,.0052),2); put('fore','R',*f_,hoop(.905,.010,.0052),2)
        for Q_,l in(('L','l-'),('R','r-')):
            u_=(l+'shoulder',l+'elbow','upperarm01','lowerarm01'); put('up',Q_,*u_,band(.56,.050,.0040),2); put('up',Q_,*u_,hoop(.67,.014,.0040),2); put('shin',Q_,l+'knee',l+'ankle','lowerleg01','foot',hoop(.90,.014,.0042),2)
        V_,_,F_,m=pack(P_); return V_,F_,m
HN=16
def hair(h,B,seed=5):
    """combed scalp + topknot + long hair down the back blown toward screen left. returns [F,N,HN,3]"""
    rs=np.random.RandomState(seed); V=h.V[:13380]; J=h.J; F=BODY; c=V[F].mean(1); nn=np.cross(V[F[:,2]]-V[F[:,0]],V[F[:,3]]-V[F[:,1]]); ar=np.linalg.norm(nn,axis=1); nn=nrm(nn); hz=J['head'][2]; hc=v(0,-.035,hz+.055); u=np.linspace(0,1,HN)
    line=hz+np.interp(c[:,1],[-.17,-.125,-.09,-.03,.02,.06],[.125,.108,.092,.050,.010,-.030]); ok=(c[:,2]>line)&(np.abs(c[:,0])<.10)&~((np.abs(c[:,0])>.072)&(c[:,2]<hz+.075)&(c[:,1]<.0)&(c[:,1]>-.09)); kn=v(0,.022,V[:,2].max()+.022)      # knot centre
    def roots(n,m): i=rs.choice(np.nonzero(m)[0],n,p=ar[m]/ar[m].sum()); a=rs.rand(n,2); f=F[i]; return (V[f[:,0]]*(1-a[:,:1])+V[f[:,1]]*a[:,:1])*(1-a[:,1:])+(V[f[:,3]]*(1-a[:,:1])+V[f[:,2]]*a[:,:1])*a[:,1:],nn[i]
    out=[]
    # 1 combed into the knot, hugging the skull
    P0,N0=roots(3000,ok&(c[:,2]>hz+.035)); t=u[None,:,None]; S_=P0[:,None]*(1-t)+(kn-v(0,0,.020))*t; dd=S_-hc; r0=np.linalg.norm(P0-hc,axis=1)[:,None,None]; r1=np.linalg.norm(kn-v(0,0,.02)-hc); S_=hc+nrm(dd)*(r0*(1-t**1.5)+r1*t**1.5+.006*np.sin(np.pi*t)); S_+=rs.normal(0,1,(3000,1,3))*.0016*(t*(1-t)*4); out.append(S_)
    # 2 the knot: coils
    n=700; a0=rs.uniform(0,6.28,n); el=rs.uniform(-.9,.9,n); R_=.036; tw=rs.uniform(3.,5.,n); a=a0[:,None]+tw[:,None]*u; e_=el[:,None]+.5*np.sin(u*6+a0[:,None]); rr=R_*(1+.10*np.sin(a*3+e_*7))+rs.normal(0,.0012,(n,1)); out.append(kn+np.stack([rr*np.cos(e_)*np.cos(a),rr*np.cos(e_)*np.sin(a),rr*np.sin(e_)*.92],-1))
    S0=np.concatenate(out); mh_=B[:,h.bi['head']]; W1=np.einsum('fij,nkj->fnki',mh_[:,:3,:3],S0)+mh_[:,None,None,:3,3]
    # 3 long hair at the back
    n=2200; P0,N0=roots(n,ok&(c[:,2]<hz+.085)&(c[:,1]>-.045)); nc=130; ci=rs.choice(n,nc,replace=False); cl=((P0[:,None]-P0[ci][None])**2).sum(-1).argmin(1); L_=rs.uniform(.32,.52,nc)[cl]*rs.uniform(.85,1.08,n); wild=(rs.rand(nc)<.2)[cl]; ph=rs.uniform(0,6.28,nc)[cl]+rs.normal(0,.2,n); ms=B[:,h.bi['spine01']]; X=lambda m,p:np.einsum('fij,nj->fni',m[:,:3,:3],p)+m[:,None,:3,3]
    A0=X(mh_,P0); D0=nrm(np.einsum('fij,nj->fni',mh_[:,:3,:3],nrm(N0*.6+v(0,.45,-.75)))); wd=nrm(v(-1.,-.10,0)); tt=(FN/24)[:,None]; g=1.55+.40*np.sin(tt*1.7+ph*.35)+.22*np.sin(tt*3.9+ph)+.5*wild
    tip=A0+(nrm(-UP[None,None]*1.0+wd[None,None]*g[...,None]*1.15)*(L_*SC)[None,:,None]); P1=A0+D0*.085*SC; P2=A0+D0*.10*SC+(tip-A0)*.50+(rs.normal(0,1,(n,3))*.007)[None]; b=[(1-u)**3,3*u*(1-u)**2,3*u*u*(1-u),u**3]; H=sum(k[None,None,:,None]*q[:,:,None] for k,q in zip(b,(A0,P1,P2,tip)))
    s=u[None,None]**1.5; q=ph[None,:,None]; T3=tt[:,:,None]; H=H+(wd[None,None,None]*(.030*s*np.sin(3.1*T3-5*u+q)+.014*s*np.sin(7*T3-9*u+2*q))[...,None]+UP*(.022*s*np.sin(3.7*T3-6*u+1.4*q))[...,None]+v(0,1,0)*(.020*s*np.sin(2.7*T3-4*u+q*1.9))[...,None])
    cap=[('head',hc+v(0,.012,.01),hc+v(0,.012,.035),.094),('neck02',J['neck']-v(0,-.01,.03),J['neck']+v(0,.012,.09),.066),('spine01',J['neck']+v(-.10,.035,-.10),J['neck']+v(.10,.035,-.10),.098)]
    for i in range(len(B)):
        for bn,a0,a1,r_ in cap:
            m=B[i,h.bi[bn]]; a=m[:3,:3]@a0+m[:3,3]; e=m[:3,:3]@a1+m[:3,3]; ab=e-a; k=np.clip((H[i]-a)@ab/(ab@ab),0,1); cc=a+k[...,None]*ab; dl=H[i]-cc; dd=np.linalg.norm(dl,axis=-1,keepdims=True); R=r_*SC*np.clip(u*6,0,1)[None,:,None]; H[i]=np.where(dd<R,cc+dl/np.maximum(dd,1e-6)*R,H[i])
    # 4 eyebrows
    n=260; sg=rs.choice([-1,1],n); a=rs.rand(n); ey=J['l-eye']; bp=np.stack([sg*(.012+.036*a),0*a,ey[2]+.021+.006*np.sin(a*2.4)+rs.normal(0,.0014,n)],1); fr_=V[(V[:,1]<ey[1]+.03)&(np.abs(V[:,2]-ey[2]-.02)<.03)]; bp[:,1]=fr_[nearest(bp*[1,0,1]+v(0,-.2,0),fr_*[1,0,1]+v(0,-.2,0))][:,1]-.0012; d=nrm(np.stack([sg*1.,.30+0*a,.38-.7*a],1)); S4=bp[:,None]+d[:,None]*(u*.0085)[None,:,None]; W4=np.einsum('fij,nkj->fnki',mh_[:,:3,:3],S4)+mh_[:,None,None,:3,3]
    return W1.astype(np.float32),H.astype(np.float32),W4.astype(np.float32)
# ------------------------------------------------------------------ electricity
AF0=684; CARRIERS=True                                                     # switch on when the final top figures of the crowd exist, then re-run: tools/bl.py -P v3/ram.py -- arcs
def tower_runs(fr,fw_,rx=np.array([.99,.14,0.])):
    """visible stretches of the crowd's outlines as overlapping pieces -> [(points [len(fr),k,3], start frame, radius, growth time)]. The front runs down by height below Ram's feet; tails run root to tip"""
    D=np.load(LIB+'tower_top_outline.npz'); pts=D['pts'].astype(float); nr=D['normal'].astype(float); vis=D['visible'].astype(bool); st=D['start']; ff=np.clip(fr-int(D['frames'][0]),0,len(pts)-1); out=[]; rs=np.random.RandomState(12); zt=min(FOOT_L[2],FOOT_R[2])+.10
    for i in range(len(st)-1):
        g=int(D['figure'][i]); tail=str(D['kind'][i])=='tail'; a,b=int(st[i]),int(st[i+1])
        if g not in(0,1,2,3,5) or b-a<6: continue
        q=pts[len(pts)//2,a:b]; L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; ok=vis[a:b]; k=0
        if g<2 and not tail and q[:,2].max()<zt-.75: continue                                   # loose bits far down the holders' legs
        while k<b-a:
            if not ok[k]: k+=1; continue
            r1=k
            while r1+1<b-a and ok[r1+1]: r1+=1                                                    # one unbroken visible run k..r1
            tot=L[r1]-L[k]; clos=np.linalg.norm(q[r1]-q[k])<.10
            if tot>.16 and not (clos and tot<.75):
                n_=max(1,int(round(tot/.30)))
                for c_ in range(n_):
                    lo,hi=L[k]+tot*c_/n_,L[k]+tot*(c_+1.0+rs.uniform(-.25,.35))/n_; m=np.nonzero((L>=lo-1e-6)&(L<=hi)&(np.arange(b-a)>=k)&(np.arange(b-a)<=r1))[0]
                    if len(m)<3: continue
                    P_=pts[ff][:,a+m]+nr[ff][:,a+m]*.006-fw_*.010; dz=max(0.,zt-q[m[0],2]); left=-(nr[len(nr)//2,a+m]@rx).mean(); ank=min(np.linalg.norm(q[m]-(X+UP*.10),axis=1).min() for X in(FOOT_L,FOOT_R))<.15; f_in=2.2
                    if tail and g==1: t0,sz,dm=699.6+(lo-L[0])*2.0,.0060,1.
                    elif tail and g==0:                                                            # the clip's right tail: short and dim
                        if (lo-L[0])>.40*(L[-1]-L[0]): continue
                        t0,sz,dm=708.5+(lo-L[0])*2.5,.0026,.22
                    elif tail: continue
                    elif ank: t0,sz,dm=705.+rs.uniform(0,3),.0014,.40                              # holders' hands: only a hint, no anklets of light
                    elif g<2:
                        if left<-.10 and rs.rand()<.75 or rs.rand()<.16: continue
                        t0,sz,dm=(703.2 if dz<.30 and left>.3 else 708.2+dz*3.),rs.uniform(.0024,.0042),rs.uniform(.6,1.)
                    else:
                        if left<.15 or rs.rand()<.25: continue
                        t0,sz,dm=714.+max(0.,dz-.9)*2.,rs.uniform(.0018,.0030),.65
                    out.append((P_,min(t0,717.),sz,f_in,dm))
            k=r1+1
    return out
def arcs(bow0,bow1,strg):
    """bow0/bow1: centre lines of the bow limbs (local, full draw), strg: string line. returns [frames,N,24,3] world, radii [N]. Discharge crawls outward from the arrow head, timed on the clip"""
    h=human(); J=h.J; B,RB,G,nk,_=poses(); rs=np.random.RandomState(3); dims={}; K=24; u=np.linspace(0,1,K); fr=np.arange(AF0,F1+1); ii=fr-F0; out=[];rad=[]
    V=h.V[:13380]; W=h.W[:13380]
    def rs_line(P_): P_=np.asarray(P_,float); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P_,axis=0),axis=1))]; return np.stack([np.interp(u*d[-1],d,P_[:,k]) for k in range(3)],1)
    loc=lambda P_:np.stack([G[i]+rs_line(P_)@RB[i].T for i in ii]); head=np.stack([nk[i]+RB[i][:,0]*AL for i in ii])
    def on(bone,p): return np.stack([B[i][h.bi[bone]][:3,:3]@p+B[i][h.bi[bone]][:3,3] for i in ii])
    def through(pts): P_=np.stack(pts,1); return np.stack([rs_line(q) for q in P_])
    def add(path,t0,dur,amp,r,n=1,seed=0,fade=None):
        for k in range(n):
            s=rs.randint(1<<30); D_=np.zeros_like(path)
            for m,f in enumerate(fr):
                r2=np.random.RandomState((s+(f//2)*7919)%(1<<31)); nz=np.zeros((K,3))
                for fq,am in((3,1.),(7,.6),(15,.38)): c=r2.normal(0,1,(fq+1,3)); nz+=am*np.stack([np.interp(u*fq,np.arange(fq+1),c[:,j]) for j in range(3)],1)
                P_=path[m]+nz*amp*(np.sin(np.pi*np.clip(u*1.05,0,1))**.4)[:,None]; g=np.clip((f-t0)/dur,0,1); lim=g*(K-1); idx=np.minimum(np.arange(K),lim); a=np.floor(idx).astype(int); b=np.minimum(a+1,K-1); w=(idx-a)[:,None]; P_=P_[a]*(1-w)+P_[b]*w
                if g<=0: P_=np.repeat(path[m][:1],K,0)
                D_[m]=P_
            out.append(D_); rad.append(r)
    # bow limbs from the hand to the tips, then the string back to the drawing hand
    up,dn=loc(bow1),loc(bow0); add(up,700,5,.008,.0125,1); add(up,700,5,.010,.0050,1); add(up,701,5,.022,.0018,2); add(dn,701,5,.008,.0120,1); add(dn,701,5,.010,.0050,1); add(dn,702,5,.020,.0018,2)
    s_=np.asarray(strg); top=s_[s_[:,2].argmax()]; bot=s_[s_[:,2].argmin()]; mid=np.array([-.731*BX,0,0]); add(loc([top,mid]),702,4,.006,.0085,1); add(loc([bot,mid]),703,4,.006,.0080,1)
    shaft=np.stack([nk[i]+np.outer(u,G[i]-nk[i]) for i in ii])[:,::-1]; add(shaft,696,6,.005,.0060,1)      # hand to string only: the tip belongs to the white core
    # contours as the camera sees them: the outermost point per height band, a little in front of the surface
    from cam2 import P as P2, axes as AX
    F_c=712; tc=(F_c-1)/24.; eye,rx,fw_,up_=AX(tc); ic=F_c-F0
    def rim(V_,side,y0=0.,y1=1.,n=26,sm_it=3):
        """side +1 right edge, -1 left edge; y0..y1 fraction of the height from the top"""
        q=P2(tc,V_)[:,:2]; lo,hi=q[:,1].min(),q[:,1].max(); e=np.linspace(lo+(hi-lo)*y0,lo+(hi-lo)*y1,n+1); L_=[]
        for k in range(n):
            m=np.nonzero((q[:,1]>=e[k])&(q[:,1]<=e[k+1]))[0]
            if len(m): L_.append(V_[m[(side*q[m,0]).argmax()]])
        L_=np.array(L_)
        for _ in range(sm_it): L_[1:-1]=(L_[:-2]+2*L_[1:-1]+L_[2:])/4
        return L_-fw_*.02+rx*side*.004
    hold=lambda P_:np.repeat(rs_line(P_)[None],len(ii),0)
    body=rd_pc2(BASE+'body.pc2')[ic].astype(float); dh=rd_pc2(BASE+'dhoti.pc2')[ic].astype(float); DV=dhoti_rest(h)[0]; W_=h.W[:13380]; ws=lambda *k:sum(W_[:,h.bi[n]] for n in h.names if n.startswith(k)); hd_=body[ws('head','neck')>.6]; tr=body[ws('spine','clavicle','breast')>.6]
    legL=np.concatenate([dh[DV[:,0]>.02],body[(ws('lowerleg','foot')>.5)&(h.V[:13380,0]>0)]]); legR=np.concatenate([dh[DV[:,0]<-.02],body[(ws('lowerleg','foot')>.5)&(h.V[:13380,0]<0)]])
    aL=body[(W_[:,[h.bi[n] for n in h.names if n.endswith('.L') and n.startswith(('upperarm','lowerarm'))]].sum(1)>.6)]; ord_=(aL-G[ic])@A; bins=np.linspace(ord_.min(),ord_.max(),22); up_edge=np.array([aL[m][(P2(tc,aL[m])[:,1]).argmin()] for k in range(21) for m in [np.nonzero((ord_>=bins[k])&(ord_<=bins[k+1]))[0]] if len(m)])[::-1]
    add(hold(up_edge-fw_*.02+UP*.004),700,5,.007,.0105,1); add(hold(rim(tr,1,.05,1.)),702,4,.009,.0125,1); add(hold(np.concatenate([rim(hd_,1,0,.75)[::-1],rim(hd_,-1,0,.8)])),702,4,.007,.0070,1)
    add(hold(rim(legL,1)),703,5,.008,.0075,1); add(hold(rim(legL,-1,.35,1.)),705,5,.008,.0048,1); add(hold(rim(legR,-1)),705,6,.008,.0060,1); add(hold(rim(legR,1,.45,1.)),706,5,.008,.0045,1)
    q0=hd_.mean(0)-rx*.24+UP*.02                                                                     # faint cluster behind the head
    for k in range(3): d=nrm(-rx+UP*rs.uniform(-.5,.7)); add(hold(np.array([q0,q0+d*rs.uniform(.05,.12)])),704+k,3,.012,.0030)
    # on down the figures that carry him: lib/tower_top_outline.npz from the crowd (moving polylines, top to bottom, tails root to tip)
    if CARRIERS:
        n0=len(out)
        for P_,t0,sz,fin,dm in tower_runs(fr,fw_,rx): dims[len(out)]=dm; add(np.stack([rs_line(x) for x in P_]),t0,fin,.006,sz,1)
        print('tower contour lines',len(out)-n0)
    base=[x for k,x in enumerate(out) if k not in dims]
    for k in range(60):
        b=base[rs.randint(len(base))]; m=rs.randint(3,K-3); d=nrm(rs.normal(0,1,3))*rs.uniform(.02,.055); add(b[:,m][:,None]+(u[:,None]*d)[None],rs.uniform(702,714),3,.005,.0030)
    for k in range(9):
        t0=rs.uniform(700,716); c0=G[ii]; vel=nrm(rs.normal(0,1,3)+v(0,0,.4))*rs.uniform(.5,1.6); life=rs.uniform(5,10); D_=np.zeros((len(fr),K,3))
        for m,f in enumerate(fr): on_=0<f-t0<life; w=np.clip((f-t0)/24.,0,1); D_[m]=(c0[m]+vel*w-UP*1.6*w*w+np.outer(u,nrm(vel-UP*3.2*w))*.012) if on_ else G[ii[m]]
        out.append(D_); rad.append(.0008)
    return np.stack(out,1).astype(np.float32),np.array(rad,np.float32),np.array([dims.get(k,1.) for k in range(len(out))],np.float32)
def props_(n):
    import props; return props.get(n)
def limb_line(ob_v,n=26):
    """centre line of the bow by height bins"""
    z=ob_v[:,2]; b=np.linspace(z.min(),z.max(),n+1); return np.array([ob_v[(z>=b[i])&(z<=b[i+1])].mean(0) for i in range(n) if ((z>=b[i])&(z<=b[i+1])).any()])
def key_co(o,val=1.):
    """object vertices with the draw key at val"""
    me=o.data; n=len(me.vertices); X=np.empty(n*3,np.float32); me.vertices.foreach_get('co',X); X=X.reshape(-1,3).copy()
    if me.shape_keys and 'draw' in me.shape_keys.key_blocks: k=me.shape_keys.key_blocks['draw']; Y=np.empty(n*3,np.float32); k.data.foreach_get('co',Y); X=X+(Y.reshape(-1,3)-X)*val
    M=np.array(o.matrix_basis); return X@M[:3,:3].T+M[:3,3]
# ------------------------------------------------------------------ bake
def bake_body():
    """python3 v3/ram.py body  (needs scipy): skin with relief, gear, eyes, brows, hair, cloth start shapes"""
    import time,skin3,vhead; from hanuman_body import catmull
    t0=time.time(); h=human(); J=h.J; B,RB,G,nk,_=poses(); rg=rig(); body=np.asarray(rg.deform_seq(B),np.float32); pc2(BASE+'body.pc2',body,F0); print('body %.0fs'%(time.time()-t0),flush=True)
    c=[_contact(b) for b in B]; print('sole drift mm',{q:round(float(np.abs(np.array([x[q] for x in c])-(FOOT_L if q=='L' else FOOT_R)).max()*1000),2) for q in'LR'})
    S,FF=catmull(BODY,13380); D_=skin3.detail(h,'ram',S,grip=1.); fine=np.zeros((len(body),S.shape[0],3),np.float32)
    for i,x in enumerate(body): X=np.asarray(S@x.astype(float)); fine[i]=X+normals(X,FF)*(D_*SC)[:,None]
    pc2(BASE+'fine.pc2',fine,F0); C_=S.tocoo(); sk=lambda V,W:np.stack([h.deform(m,V,W) for m in B]).astype(np.float32); hd=lambda V:np.repeat(np.eye(len(h.names))[h.bi['head']][None],len(V),0)
    gr=Gear(h,S,FF); Gs=[gr.frame(body[i],fine[i].astype(float),B[i]) for i in range(len(B))]; pc2(BASE+'gear.pc2',tsmooth(np.stack([x[0] for x in Gs])),F0); GV,GF,Gm=Gs[0]; print('gear',len(GV),'%.0fs'%(time.time()-t0),flush=True)
    EV,EF,Ea=vhead.eyes(h); pc2(BASE+'eyes.pc2',sk(EV,hd(EV)),F0); BP,BR=vhead.brows(h); nb=BP.shape[1]; bp=BP.reshape(-1,3); pc2(BASE+'brow.pc2',sk(bp,hd(bp)),F0); H1,H2,_=hair(h,B); pc2(BASE+'hair1.pc2',H1.reshape(len(B),-1,3),F0); pc2(BASE+'hair2.pc2',H2.reshape(len(B),-1,3),F0)
    DV,DF,DW,pin,_=dhoti_rest(h); bd=rg.bind(DV); dw=np.stack([rg.follow(bd,x,SC) for x in body]).astype(np.float32); np.savez_compressed(BASE+'skin.npz',fine0=fine[0],FF=FF,r=C_.row,c=C_.col,w=C_.data,n=S.shape[0],GV=GV,GF=GF,Gm=Gm,EV=EV,EF=EF,Eth=Ea['th'],Eside=Ea['side'],BP=bp,nb=nb,BR=BR,H1=H1[0].reshape(-1,3),H2=H2[0].reshape(-1,3),dw=dw); print('done body %.0fs'%(time.time()-t0))
def drape():
    """python3 v3/ram.py drape (after the simulation): pleated cut as the base, large movement from the simulation, gusts travelling down the cloth, kept off the skin"""
    from scipy.spatial import cKDTree
    K_=np.load(BASE+'skin.npz'); FF=K_['FF']; dw=K_['dw'].astype(float); sim=rd_pc2(BASE+'dhoti_sim.pc2'); fine=rd_pc2(BASE+'fine.pc2'); DV,DF,_,pin,t=dhoti_rest(human()); E=edgesof(DF); x=DV[:,0]; an=np.arctan2(DV[:,1],np.abs(x)-.1); out=[]; sg=np.sign(x)
    for i,f in enumerate(FN):
        T_3=f/24.; b=dw[i]; mv=lap(sim[i].astype(float)-b,E,40); w=sm(.05,.6,t); g=.6+.4*math.sin(T_3*1.9)+.2*math.sin(T_3*4.3); n=normals(b,DF); n=lap(n,E,6)
        wv=np.sin(9*t-7.2*T_3+1.3*an+sg)+.5*np.sin(17*t-12.*T_3-2.*an); y=b+mv*(.16*w)[:,None]+n*(.0075*g*w*wv)[:,None]+v(-1.,.12,.05)*(.030*g*t**2)[:,None]
        X=fine[i].astype(float); N=normals(X,FF); tr=cKDTree(X)
        for _ in range(3): dd,ix=tr.query(y,k=5); d=((y[:,None]-X[ix])*N[ix]).sum(-1).max(1); ps=np.where(dd[:,0]<.05,np.clip(.0060-d,0,.03),0); ps=np.maximum(ps,lap(np.stack([ps]*3,1),E,4)[:,0]); y=y+nrm(N[ix].mean(1))*ps[:,None]
        out.append(lap(y,E,1,.4))
    D_=tsmooth(np.array(out,np.float32),2).astype(np.float32); pc2(BASE+'dhoti.pc2',D_,F0); M_=dict(np.load(BASE+'mesh.npz')); M_['D0']=D_[0]; np.savez_compressed(BASE+'mesh_tmp.npz',**M_); os.replace(BASE+'mesh_tmp.npz',BASE+'mesh.npz'); a=np.linalg.norm(np.diff(D_[60:],2,axis=0),axis=2)*1000; print('drape done, peak cloth change mm/f2 %.1f'%a.max())
def tsmooth(A_,n=3):
    for _ in range(n): A_=(np.concatenate([A_[:1],A_[:-1]])+2*A_+np.concatenate([A_[1:],A_[-1:]]))/4
    return A_
def bake_gear():
    """python3 v3/ram.py gear : ornaments only, on the skin already baked"""
    from hanuman_body import catmull
    h=human(); B=poses()[0]; S,FF=catmull(BODY,13380); body=rd_pc2(BASE+'body.pc2'); fine=rd_pc2(BASE+'fine.pc2'); gr=Gear(h,S,FF); Gs=[gr.frame(body[i],fine[i].astype(float),B[i]) for i in range(len(B))]; A_=tsmooth(np.stack([x[0] for x in Gs])); pc2(BASE+'gear.pc2',A_,F0); K_=dict(np.load(BASE+'skin.npz')); K_.update(GV=A_[0],GF=Gs[0][1],Gm=Gs[0][2]); np.savez_compressed(BASE+'skin_tmp.npz',**K_); os.replace(BASE+'skin_tmp.npz',BASE+'skin.npz'); a=np.linalg.norm(np.diff(A_,2,axis=0),axis=2)*1000; print('gear',A_.shape,'largest vertex jitter mm/f2 %.1f at frame %d, after 650: %.1f'%(a.max(),F0+1+a.max(1).argmax(),a[110:].max()))
def rd_pc2(path): b=np.fromfile(path,np.uint8,32); n=int(np.frombuffer(b[16:20].tobytes(),np.int32)[0]); return np.fromfile(path,np.float32,offset=32).reshape(-1,n,3)
def bake_all():
    """tools/bl.py -P v3/ram.py -- bake : cloth simulation and arcs, after bake_body"""
    import bpy,time; t0=time.time(); bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; h=human(); J=h.J; B,RB,G,nk,_=poses(); nf=len(FN); sk=lambda V,W:np.stack([h.deform(m,V,W) for m in B]).astype(np.float32); body=rd_pc2(BASE+'body.pc2')
    # cloth simulation, frames 1.. = 40 frames of settling then F0..F1
    PR=40; ext=lambda A_:np.concatenate([np.repeat(A_[:1],PR,0),A_]); o0=ORG.copy(); sc.frame_start=1; sc.frame_end=PR+nf; sc.render.fps=24
    DV,DF,DW,pin,_=dhoti_rest(h); dw=np.load(BASE+'skin.npz')['dw']; tmp=BASE+'tmp_'; pc2(tmp+'b.pc2',ext(body)-o0.astype(np.float32),1); pc2(tmp+'d.pc2',ext(dw)-o0.astype(np.float32),1)
    b=mk_mesh('b',body[0]-o0,split(BODY)[0]); cached(b,tmp+'b.pc2',1); m=b.modifiers.new('c','COLLISION'); b.collision.thickness_outer=.006; b.collision.cloth_friction=12
    def cloth(o,pins,mass,bend,q=7,self_=True,grav=1.,wind=1.):
        g=o.vertex_groups.new(name='pin'); qv=np.round(np.asarray(pins)*50).astype(int); [g.add([int(i) for i in np.nonzero(qv==k)[0]],k/50.,'REPLACE') for k in np.unique(qv) if k>0]; m=o.modifiers.new('cl','CLOTH'); s=m.settings; s.quality=q; s.mass=mass; s.vertex_group_mass='pin'; s.tension_stiffness=s.compression_stiffness=12; s.shear_stiffness=6; s.bending_stiffness=bend; s.tension_damping=s.compression_damping=3; s.bending_damping=.5; s.air_damping=1.; s.effector_weights.gravity=grav; s.effector_weights.wind=wind; s.effector_weights.turbulence=.4+.6*(grav<.9); s.pin_stiffness=1.; c=m.collision_settings; c.distance_min=.006; c.collision_quality=3; c.use_self_collision=self_; c.self_distance_min=.005; m.point_cache.frame_start=1; m.point_cache.frame_end=PR+nf; return m
    d=mk_mesh('d',dw[0]-o0,split(DF)[0]); cached(d,tmp+'d.pc2',1); cloth(d,pin,.15,.35,q=6,wind=.22)
    # waist sash tails: pinned, gathered at the back of the hip, streaming to screen left
    pz=J['pelvis'][2]; ST=[]; mw=B[:,h.bi['spine05']]; lf=nrm(v(-1.,.10,0)); tt=np.arange(1-PR,nf+1)/24.+F0/24.
    def wing(sid,a0,len_,wid,nu,nv,Lk,ph,drop):
        x=np.linspace(-.5,.5,nu); y=np.linspace(0,1,nv); X_,Y_=np.meshgrid(x,y,indexing='ij'); L_=np.interp(X_,Lk[0],Lk[1])*len_; W_=.13+(wid-.13)*sm(0,.55,Y_); an=np.einsum('fij,j->fi',mw[:,:3,:3],a0)+mw[:,:3,3]-o0; an=ext(an); F_=[]
        for k,t in enumerate(tt):
            g=1+.16*math.sin(t*1.9+ph)+.09*math.sin(t*4.3+ph*2); amp=Y_**1.15; w1=np.sin(5.2*Y_-6.8*t+2.2*X_+ph); w2=np.sin(9.5*Y_-10.5*t-3.5*X_+2*ph)
            dn=-(drop*Y_**1.3)*(1.25-.35*g)+.05*sm(.72,1,Y_)*(X_>-.1); gx=X_*W_+dn+amp*(.040*w1+.016*w2); z_=v(0,1,0)*1.; dep=.030*np.sin(X_*30+ph+2*Y_)*(1-.55*Y_)+amp*(.055*np.sin(4.6*Y_-6.8*t+4*X_+ph+1.2)+.020*np.sin(10*Y_-11*t+6*X_))
            F_.append((an[k]+lf*(Y_*L_*(.97+.05*g))[...,None]+UP*gx[...,None]+z_*dep[...,None]).reshape(-1,3))
        F_=np.array(F_,np.float32); pc2(tmp+'s%d.pc2'%sid,F_,1); o=mk_mesh('s%d'%sid,F_[0],[grid(nu,nv)]); cached(o,tmp+'s%d.pc2'%sid,1); goal=np.where(Y_.ravel()<.02,1.,.10+.10*(1-Y_.ravel())); cloth(o,goal,.10,.35,grav=.25,wind=.10); ST.append((o,nu,nv))
    wing(0,v(-.03,.150,pz+.055),.80,.38,56,84,([-.5,-.38,-.16,.08,.26,.5],[.50,.72,.60,1.05,.66,.80]),.3,.07); wing(1,v(-.085,.120,pz+.045),.60,.15,22,60,([-.5,0,.5],[1.02,.80,.92]),2.1,.16)
    # pleated front panel
    nu,nv=33,44; x=np.linspace(-.5,.5,nu); y=np.linspace(0,1,nv); X_,Y_=np.meshgrid(x,y,indexing='ij'); fy=(h.V[:13380][(np.abs(h.V[:13380,0])<.03)&(np.abs(h.V[:13380,2]-pz-.02)<.03)][:,1]).min()-.030; P0=np.stack([X_*.13*(1+.5*Y_),fy-.012*np.abs(((X_+.5)*8)%2-1)-.012*Y_,pz+.040-.40*Y_],-1).reshape(-1,3); Wp=h.W[:13380][nearest(np.stack([0*X_,fy+0*X_,pz+.03+0*X_],-1).reshape(-1,3),h.V[:13380])]; pw=sk(P0,Wp); pc2(tmp+'p.pc2',ext(pw)-o0.astype(np.float32),1); o=mk_mesh('p',pw[0]-o0,[grid(nu,nv)]); cached(o,tmp+'p.pc2',1); cloth(o,(Y_.ravel()<.03)*1.,.12,.10,grav=.7,wind=.25); ST.append((o,nu,nv))
    def ff(typ,loc,rt,st,**k): bpy.ops.object.effector_add(type=typ,location=loc,rotation=rt); e=bpy.context.object; e.field.strength=st; [setattr(e.field,a,b_) for a,b_ in k.items()]; return e
    w=ff('WIND',(3,.3,0),(0,-math.pi/2+.10,0),9.,flow=.4,noise=2.); 
    fc=bag(w).fcurves.new('field.strength',index=0) if False else None
    for f in range(1,PR+nf,5): w.field.strength=34+9*math.sin(f*.13)+6*math.sin(f*.31+1); w.keyframe_insert('field.strength',frame=f)
    ff('TURBULENCE',(0,0,0),(0,0,0),4.,size=.40,flow=.3)
    cl=[d]+[a[0] for a in ST]; res=[[] for _ in cl]
    for f in range(1,PR+nf+1):
        sc.frame_set(f); dg=bpy.context.evaluated_depsgraph_get()
        if f>PR:
            for k,o in enumerate(cl): me=o.evaluated_get(dg).data; X=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',X); res[k].append(X.reshape(-1,3)+o0)
        if f%40==0: print('sim',f,'%.0fs'%(time.time()-t0),flush=True)
    R_=[np.array(r,np.float32) for r in res]; print('nan',[int(np.isnan(r).sum()) for r in R_],'reach',[float(np.abs(r-ORG).max()) for r in R_])
    kr=np.array([.25,.5,.25]); R_=[np.stack([(r[max(i-1,0)]+2*r[i]+r[min(i+1,nf-1)])/4 for i in range(nf)]) for r in R_]
    E0=edgesof(DF); R_[0]=np.stack([lap(x,E0,2,.45) for x in R_[0]]).astype(np.float32); Es=[edgesof(grid(a[1],a[2])) for a in ST]; R_[1:]=[np.stack([lap(x,e,1,.45) for x in r]).astype(np.float32) for r,e in zip(R_[1:],Es)]
    pc2(BASE+'dhoti_sim.pc2',R_[0],F0); pc2(BASE+'dhoti.pc2',R_[0],F0); SV=np.concatenate(R_[1:],1); pc2(BASE+'sash.pc2',SV,F0); SF=[];SU=[];o=0;SM=[]
    for k,(_,nu,nv) in enumerate(ST): SF.append(grid(nu,nv)+o); o+=nu*nv; a,b_=np.meshgrid(np.linspace(0,1,nu),np.linspace(0,1,nv),indexing='ij'); SU.append(np.stack([a.ravel(),b_.ravel(),0*a.ravel()+k],1)); SM.append(np.full((nu-1)*(nv-1),k))
    for k in('b','d','s0','s1','p'): os.remove(tmp+k+'.pc2')
    np.savez_compressed(BASE+'mesh.npz',DV=DV,DF=DF,D0=R_[0][0],S0=SV[0],SF=np.concatenate(SF),SU=np.concatenate(SU),SM=np.concatenate(SM)); bake_arcs(); print('done %.0fs'%(time.time()-t0))
def bake_arcs():
    import bpy; c=bpy.data.collections.new('tmpbow'); bpy.context.scene.collection.children.link(c); import props; obs=props.get('P_bow',c); st=[o for o in obs if o.type=='MESH' and 'string' in o.name.lower()]; bw=[o for o in obs if o.type=='MESH' and o not in st]; print('bow parts',[o.name for o in obs]); X=np.concatenate([key_co(o) for o in bw])*BSC; L_=limb_line(X); i=np.abs(L_[:,2]).argmin(); SX=np.concatenate([key_co(o) for o in st])*BSC if st else X
    Ar,r,dm=arcs(L_[:i+1][::-1],L_[i:],SX); pc2(BASE+'arcs.pc2',Ar.reshape(len(Ar),-1,3),AF0); np.savez(BASE+'arcs_tmp.npz',P0=Ar[0].reshape(-1,3),r=r,n=Ar.shape[2],dim=dm); os.replace(BASE+'arcs_tmp.npz',BASE+'arcs.npz'); print('arcs',Ar.shape)

# ------------------------------------------------------------------ materials and scene
def materials(M,haze=1.):
    import bpy; from mats import mat,N; from mats import lin; import look3 as look; g=bpy.data.node_groups['HAZE']; O={}
    m,n=mat('rm_skin'); p=n.attr('rest','Vector'); big=n.noise(p,6.,5,.6); mid=n.noise(p,34.,6,.6,.5); po=n.voro(p,520.); po2=n.voro(p,260.); fi=n.noise(n.vm('MULTIPLY',p,(1.,1.,2.4)),190.,5,.65,1.1); red=n.mr(n.noise(p,11.,4),.45,.7)
    c=n.mix(n.mr(big,.3,.7),(.155,.066,.032),(.255,.120,.062)); c=n.mix(red*.30,c,(.235,.070,.036)); c=n.mix(n.mr(mid,.55,.80)*.30,c,(.085,.034,.018)); lp=n.attr('lip'); c=n.mix(lp*.75,c,(.155,.040,.030)); st=n.attr('stub'); c=n.mix(st*.42,c,(.055,.034,.026)); dirt=n.mr(n.noise(p,17.,6,.7),.52,.72); c=n.mix(dirt*.32,c,(.060,.040,.026))
    ve=n.voro(n.vm('ADD',p,n.vm('SCALE',n.n('TexNoise',{'Vector':p,'Scale':9.},out=1),scale=.10)),15.,'DISTANCE_TO_EDGE'); vein=n.mr(ve,0.,.028,1.,0.)*n.attr('vein'); h=po*.20+po2*.16+fi*.45+mid*.30+vein*.55; ro=n.mr(mid,.3,.7,.54,.36)+dirt*.18-n.attr('sweat')*.12
    n.out(n.pbsdf(c,ro,n.bump(h,.42,.0022),Subsurface_Weight=.16,Subsurface_Radius=(1.,.32,.14),Subsurface_Scale=.012,Specular_IOR_Level=.42,Coat_Weight=n.attr('sweat')*.18,Coat_Roughness=.28)); O['skin']=m
    def cloth(name,a,b,hem,tr,sc=1.,uv=False):
        m,n=mat(name); p=n.attr('rest','Vector'); q=n.noise(p,7.*sc,6,.65); x,y,z=n.sep(p); w=((z*2300.).sin()*.5+.5)*((x*2100.+y*1700.).sin()*.5+.5); th=n.noise(n.vm('MULTIPLY',p,(1.,1.,.10)),160.,4,.6); c=n.mix(n.mr(q,.3,.7),a,b); c=n.mix(n.mr(th,.5,.75)*.35,c,tuple(k*.45 for k in a)); hm=n.attr('hem'); c=n.mix(n.mr(hm,.35,.6)*.85,c,hem); dt=n.attr('dirt')*n.mr(n.noise(p,14.,6,.7),.32,.62); c=n.mix(dt*.7,c,(.055,.036,.022)); b_=n.bump(w*.35+th*.5+hm*.6,.5,.0018); pr=n.pbsdf(c,.86,b_,Sheen_Weight=.25,Sheen_Roughness=.4,Specular_IOR_Level=.18); tl=n.n('BsdfTranslucent',{'Color':n.vm('SCALE',c,scale=1.5),'Normal':b_}); n.out(n.n('MixShader',{0:tr,1:pr,2:tl})); return m
    O['dhoti']=cloth('rm_dhoti',(.40,.30,.185),(.60,.48,.32),(.42,.13,.025),.16); O['sash']=cloth('rm_sash',(.30,.045,.018),(.42,.085,.026),(.58,.36,.10),.38); O['upper']=cloth('rm_thread',(.62,.55,.42),(.78,.71,.56),(.62,.55,.42),.10); O['band']=cloth('rm_band',(.22,.034,.015),(.33,.060,.022),(.5,.3,.08),.10)
    def solid(name,c0,c1,sc,ro,met,d,edge=None):
        m,n=mat(name); p=n.attr('rest','Vector'); a=n.noise(p,sc,7,.65,.4); f=n.noise(p,sc*8,5,.6); c=n.mix(n.mr(a*.6+f*.4,.35,.65),c0,c1); pt=n.n('NewGeometry',out='Pointiness'); c=n.mix(n.mr(pt,.51,.57)*.7,c,edge or c1); c=n.mix(n.mr(pt,.44,.49,1.,0.)*.8,c,tuple(k*.25 for k in c0)); n.out(n.pbsdf(c,n.mr(f,.3,.7,ro-.08,ro+.16),n.bump(a+f*.6,.5,d),Metallic=met)); return m
    O['leather']=solid('rm_leather',(.045,.020,.010),(.115,.055,.026),26.,.55,0.,.0016,(.20,.11,.055)); O['gold']=solid('rm_gold',(.42,.22,.055),(.78,.46,.13),40.,.30,1.,.0007,(.95,.66,.26)); O['seed']=solid('rm_seed',(.060,.020,.009),(.150,.052,.022),160.,.62,0.,.0012)
    m,n=mat('rm_eye'); e=n.attr('iris'); c=n.mix(n.mr(e,.0,.10),(.004,.003,.003),(.060,.026,.010)); c=n.mix(n.mr(e,.42,.50),c,(.62,.57,.52)); n.out(n.pbsdf(c,.10,Coat_Weight=1.,Coat_Roughness=.03,Specular_IOR_Level=.6)); O['eye']=m
    m,n=mat('rm_hair'); r=n.n('HairInfo',out='Random'); i_=n.n('HairInfo',out='Intercept'); c=n.mix(r,(.008,.005,.004),(.030,.015,.009)); c=n.mix(i_*.45,c,(.055,.028,.015)); n.out(n.pbsdf(c,.42,Specular_IOR_Level=.45,Anisotropic=.6)); O['hair']=m
    for k,m in O.items(): look.wrap(m,g,haze)
    import skin3_v3 as skin3; O['skin']=skin3.body_material(M,'ram',unit=SC,haze=haze,tilak=.9)
    m,n=mat('rm_arc'); hv=n.n('CombineXYZ'); hv.n.name='HAND'; a=n.mr(n.vm('DISTANCE',n.n('NewGeometry',out='Position'),hv),.05,.24,1.,0.); tm=n.n('Value'); tm.n.name='ARC'; n.out(n.n('Emission',{0:n.mix(a,(.055,.60,1.),(.62,.93,1.)),1:tm*n.attr('dim')})); O['arc']=m; return O
def body_attrs(h):
    V=h.V[:13380]; J=h.J; ey=J['l-eye']; m=J['mouth']; W=lambda *k:sum(h.W[:13380,h.bi[n]] for n in h.names if n.startswith(k)); f=nrm(V-J['head'])
    lip=np.exp(-((V[:,0]/.021)**4+((V[:,2]-m[2]+.002)/.0085)**4))*(V[:,1]<m[1]-.03); stub=sm(.0,.5,np.exp(-(((V[:,2]-m[2]+.030)/.040)**4+(V[:,0]/.075)**4)))*(V[:,1]<J['neck'][1]-.03)*(1-lip)
    return dict(lip=lip,stub=stub*.8,vein=np.clip(W('lowerarm','wrist','metacarpal','foot'),0,1)*.9,sweat=np.clip(W('spine01','spine02','head','clavicle'),0,1)*.6)
def build(M,coll,q=1.,haze=1.):
    import bpy,props; D=np.load(BASE+'mesh.npz'); O=materials(M,haze); h=human(); HH=h.H; B,RB,G,nk,d=poses(); lv=0 if q<.3 else 1 if q<.8 else 2; obs=[]; full=lambda a:np.concatenate([np.repeat(a[:1],F0-1,0),a])
    import skin3_v3 as skin3, vhead_v3 as vhead; K_=np.load(BASE+'skin.npz'); S_=Sparse(K_['r'],K_['c'],K_['w'],int(K_['n']))
    b=cached_mesh('R_body',K_['fine0'],K_['FF'],coll,[O['skin']],BASE+'fine.pc2',F0,levels=max(lv-1,0)); skin3.attach(b,h,'ram',S=S_)
    g=cached_mesh('R_gear',K_['GV'],K_['GF'],coll,[O[k] for k in('upper','leather','gold','seed','eye','band')],BASE+'gear.pc2',F0,mi=K_['Gm'],rest=(K_['GV']-ORG)/HH,levels=0); attr(g,'iris',np.ones(len(K_['GV'])))
    ey=cached_mesh('R_eyes',K_['EV'],K_['EF'],coll,[vhead.eye_material(M)],BASE+'eyes.pc2',F0,levels=0); attr(ey,'th',K_['Eth']); attr(ey,'side',K_['Eside']); obs.append(ey)
    dh=cached_mesh('R_dhoti',D['D0'],D['DF'],coll,[O['dhoti']],BASE+'dhoti.pc2',F0,rest=D['DV']/HH,levels=0); z=D['DV'][:,2]; t=(z.max()-z)/np.ptp(z); attr(dh,'hem',sm(.93,.965,t)); attr(dh,'dirt',sm(.3,1.,t)); so=dh.modifiers.new('thick','SOLIDIFY'); so.thickness=.0035; so.offset=1.
    U_=D['SU']; e=np.maximum(np.abs(U_[:,0]-.5)*2,U_[:,1]); sa=cached_mesh('R_sash',D['S0'],D['SF'],coll,[O['sash'],O['sash'],O['dhoti']],BASE+'sash.pc2',F0,mi=D['SM'],rest=np.stack([U_[:,0]*.2+U_[:,2],U_[:,2]*.3,U_[:,1]*.5],1),levels=0); attr(sa,'hem',sm(.80,.90,np.abs(U_[:,0]-.5)*2)+sm(.90,.95,U_[:,1])); attr(sa,'dirt',.5*U_[:,1]); so=sa.modifiers.new('thick','SOLIDIFY'); so.thickness=.0022
    import skin3_v3; hh=skin3_v3.hair(b,h,'ram',M,points=int(200_000*min(1.,.4+.6*q)),coll=coll,S=S_,unit=SC,rest=S_@h.V[:13380],wind=.6,wind_dir=(-1.,.12,.12)); obs+=[x for x in (hh if isinstance(hh,(list,tuple)) else [hh]) if x is not None]; obs+=[b,g,dh,sa]
    # bow, arrow and quiver from the props library
    R3=lambda R_:mat2quat(R_)
    def ride(o,pos,quat,sc_=(1,1,1)): o.rotation_mode='QUATERNION'; o.scale=sc_; bake(o,'location',full(pos)); bake(o,'rotation_quaternion',full(quat)); o.cycles.use_motion_blur=True; obs.append(o)
    for o in props.get('P_bow',coll):
        ride(o,G,R3(RB),(BX,1.05,BZ)); sk_=o.data.shape_keys
        if sk_: sk_.key_blocks['draw'].slider_min=0; bake(sk_,'key_blocks["draw"].value',full(d[:,None]),'KEY')
    for o in props.get('P_arrow',coll): ride(o,nk,R3(RB),(1.10,1.05,1.05))
    ms=B[:,h.bi['spine01']]; rs_=ms[:,:3,:3]/SC; J=h.J; ax=nrm(v(-.09,.05,1.)); yb=nrm(v(0,-1,0)-ax*(v(0,-1,0)@ax)); Lq=np.stack([np.cross(yb,ax),yb,ax],1); qp=v(-.020,.0,0)+v(0,h.V[:13380][(np.abs(h.V[:13380,0])<.06)&(np.abs(h.V[:13380,2]-J['neck'][2]+.20)<.05)][:,1].max()+.074/SC,J['neck'][2]-.235)
    for o in props.get('P_quiver',coll): ride(o,np.einsum('fij,j->fi',ms[:,:3,:3],qp)+ms[:,:3,3],R3(rs_@Lq),(1.05,1.05,.92))
    # electricity: arcs, the charge light and its reach over the figures below
    A_=np.load(BASE+'arcs.npz'); n=int(A_['n']); src=arc_object('R_arcs',A_['P0'],n,A_['r'],coll,O['arc'],BASE+'arcs.pc2',AF0,A_['dim'] if 'dim' in A_.files else None); keyvis(src,(AF0+4)/24.,1e9); src.cycles.use_motion_blur=False; obs.append(src); fr=np.arange(NF)+1.      # arcs are redrawn every other frame: blur would smear them into ribbons
    hv=O['arc'].node_tree.nodes['HAND']; [setattr(hv.inputs[k],'default_value',float(G[-1][k])) for k in range(3)]
    disp=np.interp(fr,[1,682,691,700,709,715,720],[1,1,.87,.68,.44,.30,.18])**2.2                       # warm contour and valley bounce, only on him
    from mathutils import Vector
    for nm,dr,col_,en,an_ in(('R_RIM',(.80,.50,.38),(1.,.60,.22),3.4,.05),('R_BOUNCE',(-.45,-.75,-.30),(1.,.48,.16),.28,.6)):
        en=en*np.interp(fr,[697,706],[1,0])
        L=bpy.data.lights.new(nm,'SUN'); L.color=col_; L.angle=an_; bake(L,'energy',en*disp,'LIGHT'); o=bpy.data.objects.new(nm,L); coll.objects.link(o); o.rotation_mode='QUATERNION'; o.rotation_quaternion=Vector(dr).to_track_quat('Z','Y'); o.light_linking.receiver_collection=coll
    fk=1.; em=GROW(fr)*fk; bake(O['arc'].node_tree,[f'nodes["{x.name}"].outputs[0].default_value' for x in O['arc'].node_tree.nodes if x.name.startswith('ARC')][0],5+17*em,'NODETREE')
    CH=charge(); hp=np.einsum('ij,j->i',B[-1,h.bi['pelvis.L']][:3,:3],J['pelvis'])+B[-1,h.bi['pelvis.L']][:3,3]; Lk=[('R_CHARGE',CH['pos'],CH['power'],.05),('R_BOWGLOW',np.repeat((G[-1]+RB[-1]@v(-.25,-.10,.35))[None],NF,0),np.interp(fr,[699,706,720],[0,.8,1.])*fk*22,.10),('R_LEGGLOW',np.repeat((hp+A*.75-UP*.55)[None],NF,0),np.interp(fr,[704,711,720],[0,.7,1.])*fk*60,.12),('R_LOWGLOW',np.repeat((hp+v(.1,-.95,-2.0))[None],NF,0),np.interp(fr,[706,714,720],[0,.6,1.])*fk*260,.25)]
    for nm,loc,en,rad in Lk: L=bpy.data.lights.new(nm,'POINT'); L.color=(.045,.42,1.); L.shadow_soft_size=rad; o=bpy.data.objects.new(nm,L); coll.objects.link(o); bake(o,'location',loc); bake(L,'energy',np.maximum(en,0),'LIGHT')
    teal(obs+[x for x in coll.objects if x.name.startswith('P_')],fr); return obs
def teal(objs,fr):
    """glowing blue air in front of him from frame 700: own material copies, camera rays only"""
    import bpy; from mats import N; done={}
    for o in objs:
        if o.name.startswith('R_arcs') or not hasattr(o.data,'materials'): continue
        o_own=o.name.startswith('P_')
        for k,m in enumerate(o.data.materials):
            if m is None or m.name.startswith('rm_arc'): continue
            if m.name not in done:
                c=m.copy(); done[m.name]=done[c.name]=c; t=c.node_tree; ou=next(x for x in t.nodes if x.type=='OUTPUT_MATERIAL' and x.inputs[0].links); src=ou.inputs[0].links[0].from_socket; n=N.__new__(N); n.t=t; a=n.n('Value'); a.n.name='TEAL'; f=a*n.n('LightPath',out='Is Camera Ray'); e=n.n('Emission',{0:(.006,.105,.185),1:1.}); mx=n.n('MixShader',{0:f}); t.links.new(src,mx.n.inputs[1]); t.links.new(e.k,mx.n.inputs[2]); t.links.new(mx.k,ou.inputs[0]); bake(t,'nodes["TEAL"].outputs[0].default_value',np.interp(fr,[698,703,708,713,720],[0,.18,.52,.70,.74]),'NODETREE')
            if o_own: sl=o.material_slots[k]; sl.link='OBJECT'; sl.material=done[m.name]
            else: o.data.materials[k]=done[m.name]
def arc_object(name,P0,n,r,coll,m,path,f0,dim=None):
    """cached polylines -> emissive curves; per-arc radius, hotter where thick"""
    import bpy; from gn import G as GN
    N_=len(P0)//n; me=bpy.data.meshes.new(name); me.vertices.add(len(P0)); me.vertices.foreach_set('co',np.asarray(P0,np.float32).ravel()); E=polylines(N_,n); me.edges.add(len(E)); me.edges.foreach_set('vertices',E.astype(np.int32).ravel()); me.update(); src=bpy.data.objects.new(name+'_guides',me); coll.objects.link(src); w_=np.random.RandomState(9).rand(N_,n); w_=(np.roll(w_,1,1)+2*w_+np.roll(w_,-1,1))/4; w_=np.clip(.30+2.6*(w_-.30),.12,1.7); w_[w_<.30]=.02; attr(src,'rad',np.repeat(r,n)*np.tile(np.interp(np.linspace(0,1,n),[0,.1,.8,1],[.8,1,.9,.35]),N_)*w_.ravel()); attr(src,'hot',np.zeros(len(P0))); attr(src,'dim',np.repeat(np.ones(N_) if dim is None else dim,n)); cached(src,path,f0); src.hide_render=True
    cu=bpy.data.hair_curves.new(name); ob=bpy.data.objects.new(name,cu); coll.objects.link(ob); cu.materials.append(m); g=GN(name+'_gn'); oi=g.node('GeometryNodeObjectInfo',{'Object':src},out='Geometry',transform_space='RELATIVE'); c=g.node('GeometryNodeMeshToCurve',{'Mesh':oi}); rd=g.node('GeometryNodeSetCurveRadius',{'Curve':c,'Radius':g.attr('rad')}); g.out(g.node('GeometryNodeSetMaterial',{'Geometry':rd,'Material':m})); g.apply(ob); return ob
if __name__=='__main__':
    if 'bake' in sys.argv: bake_all()
    if 'arcs' in sys.argv: bake_arcs()
    if 'body' in sys.argv: bake_body()
    if 'gear' in sys.argv: bake_gear()
    if 'drape' in sys.argv: drape()
    if 'charge' in sys.argv: c_=charge(); np.savez(LIB+'ram_charge.npz',**c_); print({f:(c_['px'][f-1].round(1).tolist(),round(float(c_['power'][f-1]))) for f in(684,688,690,700,706,712,716,720)})
