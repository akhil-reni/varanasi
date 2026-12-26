"""Charge loops. sprint(): CMU sprints (141_01, 143_01, 127_xx, 16_4x) closed into one cycle, exaggerated, stance feet locked to the ground speed.
leap(), quad(), shout(): keyed vanara actions. Every maker returns (frames, speed m/s, cycles per second); frames as build.write() wants them."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import os,pickle
from char import *
ROOT=LANKA; UP=v(0,0,1); LN=np.linalg.norm
def clip(name):
    """best single stride cycle of a file, as joint positions relative to the moving hip, 120 Hz"""
    f=ROOT+'/lib/crowd/clips2.pkl'; C=pickle.load(open(f,'rb')) if os.path.exists(f) else {}
    if name in C: return C[name]
    src=open(ROOT+'/src/army.py').read().split('def loops')[0].replace('import bodies',''); g={}; exec(src,g); P=g['bvh'](ROOT+'/assets/bvh/%s.bvh'%name); Q={k:P[m]*.056444 for k,m in g['MAP'].items()}; n=len(Q['pel']); keys=list(Q); A=np.stack([Q[k]-Q['pel']*[1,1,0] for k in keys],1); vel=np.gradient(A,axis=0)*8; best=None
    for s in range(1,max(n-54,2),2):
        for L in range(52,min(112,n-s-1),1):
            sp=LN((Q['pel'][s+L]-Q['pel'][s])[:2])/(L/120.)
            if sp<2.5: continue
            e=np.abs(A[s+L]-A[s]).mean()+.6*np.abs(vel[s+L]-vel[s]).mean()+.0004*L
            if best is None or e<best[0]: best=(e,s,L,sp)
    assert best,name; e,s,L,sp=best; d=nrm(np.append((Q['pel'][s+L]-Q['pel'][s])[:2],0)); R=Rz(-math.atan2(d[0],-d[1])); u=np.arange(L)/L; X=A[s:s+L]+(A[s]-A[s+L])[None]*u[:,None,None]; X=X@R.T; X[:,:,0]-=X[:,keys.index('pel'),0].mean(); leg=LN(Q['hipL'][5]-Q['kneL'][5])+LN(Q['kneL'][5]-Q['ankL'][5])
    C[name]=dict(X=X,keys=keys,sp=sp,L=L,leg=leg,err=e); pickle.dump(C,open(f,'wb')); print('clip',name,'closure %.3f speed %.2f stride %.2fs'%(e,sp,L/120)); return C[name]
def pk(u,K):
    """periodic smooth keys [(u,value)]"""
    a=np.array(K,float); x=np.concatenate([a[:,0]-1,a[:,0],a[:,0]+1]); y=np.tile(a[:,1],3); g=np.linspace(-.035,.035,9); return float(np.mean([np.interp((u+q)%1.,x,y) for q in g]))
def rot(a,ax): ax=nrm(ax); K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); return np.eye(3)+math.sin(a)*K+(1-math.cos(a))*K@K
def gripper(c):
    o,ac,h0,pn0=c.grip('R'); s0=np.sign(np.cross(h0,pn0)@ac)
    def f(a,fore):
        """weapon axis a, forearm direction fore -> hand. The shaft lies diagonally across the palm (TILT), so the wrist needs less bend"""
        a=nrm(a); fore=nrm(fore); e=nrm(fore-a*(fore@a)*.98); e=nrm(e-a*(e@a)); hh=math.sin(TILT)*a+math.cos(TILT)*e; ac_=math.cos(TILT)*a-math.sin(TILT)*e; return hh,s0*np.cross(ac_,hh),(.8,.9,.9,.9,.9),0
    return f
def shieldarm(c,Rc,sw):
    g=c.grip('L'); sL=np.sign(np.cross(g[2],g[3])@g[1]); a=nrm(v(.10*sw,.12,1)); hh=nrm(v(-.93,-.36,.10*sw)); hh=nrm(hh-a*(hh@a)); return (Rc@v(.42,-.52+.10*sw,-.74),Rc@v(-.72,-.62,.30+.10*sw),hh,sL*np.cross(a,hh),.8,0)
def jawset(c,seed): return min((0.,5.,13.,2.)[seed%4],8. if c.head=='broad' else 14.)                 # shut, snarl, roar, set
def runtail(seed):
    b=(seed*37%100)/100; S_=seed%3; side=1 if seed%2 else -1
    def shape(p0,Rp,s,ph,L):
        bk=Rp@v(0,1,0); bk=nrm(bk*v(1,1,.3)); sd=v(1,0,0); ds=L/(len(s)-1); C=[p0]
        for j in range(1,len(s)):
            t=s[j]; an=-.12+{0:3.0*t**1.2,1:1.9*math.sin(t*3.3)*(1-.25*t)+.7*t,2:1.55*math.sin(t*5.2+.3)*(1-.2*t)+.5*t}[S_]+(.14+.70*t)*math.sin(2*ph-4.6*t); lt=side*((.95+.5*b)*math.sin(min(t*1.9,1.6))-1.4*max(0,t-.60)*(1 if S_==1 else .2))+.75*t*math.sin(ph-4.2*t); C.append(C[-1]+nrm(bk*math.cos(an)+UP*math.sin(an)+sd*lt)*ds)
        return np.array(C)
    return shape
def lockfeet(c,poses,rate,NP,tol=.045):
    """measure the ground speed from the stance feet, then pin each stance foot to a straight line at that speed. poses: list of (p dict, dict q->ankle world)"""
    An=np.array([[a[q] for q in 'LR'] for _,a in poses]); z=An[...,2]; z0=z.min(0); st=z<z0+tol; vy=(np.roll(An[...,1],-1,0)-np.roll(An[...,1],1,0))*NP*rate/2; sp=float(np.median(vy[st])); n=[]
    for k in range(2):
        i=np.nonzero(st[:,k])[0]; m=i[np.argmin(np.abs(vy[i,k]-sp))] if len(i) else 0; c_=np.angle(np.exp(2j*np.pi*i/NP).mean()); u=((np.arange(NP)/NP-c_/(2*np.pi)+.5)%1)-.5; hw=len(i)/NP/2; w=1-sm(hw*.8,hw*1.6+.02,np.abs(u)); ym=np.interp(0,u[np.argsort(u)],An[np.argsort(u),k,1]); T_=An[:,k].copy(); T_[:,1]=ym+sp*u/rate; T_[:,2]=np.maximum(z0[k]+.012*np.clip(u/max(hw,.01),0,2)**2,z0[k]); n.append(An[:,k]*(1-w[:,None])+T_*w[:,None])
    return sp,np.stack(n,1)
def arms(p,Rc,G,mode,ph,seed):
    """weapon arm on top of the run"""
    sw=math.sin(ph+seed*1.7); cw=math.cos(ph+seed*1.7)
    if mode=='raise':
        k_=seed%3; p['clavR']=((24,4),(16,3),(20,14))[k_]
        if k_==0: a_=v(-.50-.16*cw,.62*sw-.16,.80); u_=v(-.76,-.20-.30*sw,.50+.10*cw); f_=v(-.16,-.36+.52*sw,.92)              # swung overhead
        elif k_==1: a_=v(-.30+.1*cw,.80+.12*sw,.45); u_=v(-.86,.22+.16*sw,.18+.10*cw); f_=v(.05,.10+.20*sw,1.)              # cocked behind the ear
        else: a_=v(-.22,-.30+.30*sw,.92); u_=v(-.52,-.78,.12+.14*sw); f_=v(-.05,-.72,.62+.18*sw)                          # thrust out in front
        f_=nrm(f_); p['armR']=(Rc@u_,Rc@f_,*G(a_,Rc@f_))
    elif mode=='shoulder': f_=v(-.05,-.74,.66+.10*sw); p['armR']=(Rc@v(-.42,-.40-.14*sw,-.80),Rc@f_,*G(v(-.42,.62+.08*sw,.70),Rc@f_))
    elif mode=='carry': fo=p['armR'][1]; p['armR']=(p['armR'][0],fo,*G(nrm(v(-.22,-.62,.55)+fo*.25),fo))
    elif mode=='spear': f_=v(-.02,-.90,-.14+.14*sw); p['armR']=(Rc@v(-.45,.45+.12*sw,-.75),Rc@f_,*G(v(0,-.97,.16+.10*sw),Rc@f_))
    elif mode=='flag': f_=v(.10,-.80,.50+.08*sw); p['armR']=(Rc@v(-.32,-.55,-.74),Rc@f_,*G(v(0,.16,1),Rc@f_))
def sprint(c,name,mode,seed=0,NP=20,lean=15.,amp=1.15,knee=1.12,pump=1.25,mirror=False,bounce=1.2,rate=1.,shield=False):
    C=clip(name); keys=C['keys']; X=C['X'].copy(); L=len(X); ix={k:i for i,k in enumerate(keys)}
    if mirror:
        Y=X.copy()
        for k in keys: o=k[:-1]+{'L':'R','R':'L'}[k[-1]] if k[-1] in 'LR' else k; Y[:,ix[k]]=X[:,ix[o]]*[-1,1,1]
        X=Y
    J=c.J; h=c.h; k=(LN(J['l-knee']-J['l-upper-leg'])+LN(J['l-ankle']-J['l-knee']))/C['leg']; B0=basis(v(1,0,0),v(0,0,1)); G=gripper(c); r=120./L*rate; ps=[]; tl=runtail(seed)
    fr=[X[int(i*L/NP)]*(1-(i*L/NP)%1)+X[(int(i*L/NP)+1)%L]*((i*L/NP)%1) for i in range(NP)]; M_=np.mean(fr,0)
    ang=lambda d:math.atan2(-d[1],-d[2])                                      # sagittal angle of a limb, 0 = straight down, + = forward
    aT={q:np.array([ang(f[ix['kne'+q]]-f[ix['hip'+q]]) for f in fr]) for q in 'LR'}; aU={q:np.array([ang(f[ix['elb'+q]]-f[ix['sho'+q]]) for f in fr]) for q in 'LR'}; pz=np.array([f[ix['pel']][2] for f in fr])
    for i,f in enumerate(fr):
        ph=2*np.pi*i/NP; g=lambda a:f[ix[a]]; lat=nrm(g('hipL')-g('hipR')); up=nrm(g('neck')-(g('hipL')+g('hipR'))/2); now=math.degrees(math.atan2(-up[1],up[2])); add=eul(lean-np.mean([math.degrees(math.atan2(-(q[ix['neck']]-(q[ix['hipL']]+q[ix['hipR']])/2)[1],(q[ix['neck']]-(q[ix['hipL']]+q[ix['hipR']])/2)[2])) for q in fr]),0,0)
        Rp=add@basis(lat,up)@B0.T; ls=nrm(g('shoL')-g('shoR')); Rc=add@basis(ls,up)@B0.T@eul(6,0,0); Rh=eul(3+3*math.sin(2*ph+1),6*math.sin(ph+seed),0); z=(pz.mean()+(pz[i]-pz.mean())*bounce)*k; p=dict(pos=v(g('pel')[0]*k,g('pel')[1]*k,z),Rp=Rp,Rc=Rc,Rh=Rh,jaw=jawset(c,seed)); kn={}
        for q,s in(('L',1),('R',-1)):
            th=nrm(g('kne'+q)-g('hip'+q)); a=aT[q][i]; a2=aT[q].mean()+(a-aT[q].mean())*amp+math.radians(3); th=nrm(rot(-(a2-a),v(1,0,0))@th); sh=nrm(g('ank'+q)-g('kne'+q)); fl=ang(th)-ang(nrm(g('ank'+q)-g('kne'+q)))-(a2-a); sh=nrm(rot(-(a2-a),v(1,0,0))@sh); extra=max(fl,0)*(knee-1); sh=nrm(rot(extra,v(1,0,0))@sh); fd=nrm(g('ball'+q)-g('ank'+q)); b0=nrm(J[q.lower()+'-foot-1']-J[q.lower()+'-ankle']); p['leg'+q]=(th,sh,align(b0,v(1,0,0),nrm(rot(extra*.6-(a2-a)*.5,v(1,0,0))@fd),nrm(lat*v(1,1,.3))),0)
            ua=nrm(g('elb'+q)-g('sho'+q)); b=aU[q][i]; b2=aU[q].mean()+(b-aU[q].mean())*pump; ua=nrm(rot(-(b2-b),v(1,0,0))@ua+v(s*.06,0,0)); fo=nrm(rot(-(b2-aU[q].mean())*.35-math.radians(82),v(1,0,0))@ua+v(-s*.18,0,0)); p['arm'+q]=(ua,fo,fo,nrm(-s*Rc[:,0]+v(0,0,-.2)),.80,0); p['clav'+q]=(4,8+5*math.sin(ph+(0 if s>0 else math.pi)))
        arms(p,Rc@eul(-.6*lean,0,0),G,mode,ph,seed)
        if shield: p['armL']=shieldarm(c,Rc,math.sin(2*ph+.8)*.8)
        M=h.pose(p); ps.append((p,{q:h.at(M,'foot.'+q,h.head0['foot.'+q]) for q in 'LR'}))
    sp,T_=lockfeet(c,ps,r,NP); out=[]
    for (p,a),t in zip(ps,T_):
        F={q:(t[k_],p['leg'+q][0]-p['leg'+q][1],p['leg'+q][2],0) for k_,q in enumerate('LR')}; out.append((c.solve(p,{},F),tl,None))
    return out,sp,r
def dash(c,mode,seed=0,NP=20,lean=16.,rate=1.75,reach=1.,lift=1.,pump=1.,bob=1.,shield=False):
    """full sprint built from the key positions of a track sprint: strike, absorb, toe-off, heel to seat, high knee, reach. Two flights per stride. Small seeded irregularities"""
    rs=np.random.RandomState(700+seed); lean+=5; G=gripper(c); h=c.h; ps=[]; tl=runtail(seed); r=lambda s_=1.:rs.normal(0,s_); j=[(r(3),r(5)) for _ in range(16)]; w1,w2,w3=r(3),r(8),r(4); fl=.055*bob
    TH=[(0,27*reach),(.12,4),(.25,-25*reach),(.38,-21),(.54,24),(.69,66*lift),(.85,52*lift)]; KN=[(0,18),(.12,40),(.25,16),(.38,82),(.54,122),(.69,98),(.85,38)]; FT=[(0,-6),(.12,0),(.25,42),(.38,62),(.54,50),(.69,22),(.85,4)]
    for i in range(NP):
        u=i/NP; ph=2*np.pi*u; o=lambda q:0. if q=='L' else .5; f=lambda u_:max(0,math.sin(math.pi*np.clip((u_%.5-.25)/.25,0,1))); ya=9*math.cos(ph)+w1; Rp=eul(lean*.65+3*math.cos(2*ph+.4),-ya,4*math.sin(ph)); Rc=eul(lean*1.15+3*math.cos(2*ph+1.2),(12+4*pump)*math.cos(ph)+w2,-3.5*math.sin(ph)+w3)
        p=dict(pos=v(.012*math.sin(ph),0,0),Rp=Rp,Rc=Rc,Rh=eul(2+4*math.sin(2*ph+1),7*math.sin(ph+seed),0),jaw=jawset(c,seed)); L=[]
        for n,q in enumerate('LR'): t=u-o(q); K_=lambda T,a:pk(t,[(x,y+j[(m+8*n)%16][a]*(.35 if m<3 else 1)) for m,(x,y) in enumerate(T)]); L.append((K_(TH,0),max(K_(KN,1),4),pk(t,FT)))
        _legs(p,*L,spl=.055)
        for q,s_ in(('L',1),('R',-1)):
            t=u-o(q)+.5; b=math.radians(pk(t,[(0,46*pump),(.25,-8),(.5,-68*pump),(.75,-12)])+4); e=math.radians(pk(t,[(0,112),(.25,92),(.5,84),(.75,96)])); ua=v(s_*.33,-math.sin(b),-math.cos(b)); fo=v(-s_*(-.02+.16*max(0,math.sin(b))),-math.sin(b+e),-math.cos(b+e)); R0=eul(lean*.5,(8*pump)*math.cos(ph),0); ua,fo=R0@nrm(ua),R0@nrm(fo); p['arm'+q]=(ua,fo,fo,nrm(-s_*Rc[:,0]+v(0,0,-.15)),.75,0); p['clav'+q]=(3+4*math.sin(b),9+6*math.sin(b))
        arms(p,Rc@eul(-.6*lean,0,0),G,mode,ph,seed)
        if shield: p['armL']=shieldarm(c,Rc,math.sin(2*ph+.8)*.8)
        M=h.pose(p); a={q:h.at(M,'foot.'+q,h.head0['foot.'+q]) for q in 'LR'}; toe={q:h.at(M,'foot.'+q,c.J[q.lower()+'-foot-1']) for q in 'LR'}; st='L' if u%1<.5 else 'R'; p['pos'][2]=-min(a[st][2]-.066,toe[st][2]-.022)*(f(u)<1e-6)+0; ps.append((p,a,f(u)))
    # pelvis height: from the planted leg in stance, a ballistic arc between
    z=np.array([q[0]['pos'][2] for q in ps]); fz=np.array([q[2] for q in ps]); g=np.nonzero(fz<1e-6)[0]; X=np.concatenate([g-NP,g,g+NP]); zz=np.interp(np.arange(NP),X,np.tile(z[g],3))+fl*fz; k_=np.array([.25,.5,.25]); zz=np.array([k_@zz[[(i-1)%NP,i,(i+1)%NP]] for i in range(NP)]); P2=[]
    for (p,a,_),q in zip(ps,zz): p['pos'][2]=q; P2.append((p,{k:x+v(0,0,q) for k,x in a.items()}))
    sp,T_=lockfeet(c,P2,rate,NP,.030); out=[]
    for (p,a),t in zip(P2,T_): out.append((c.solve(p,{},{q:(t[m],p['leg'+q][0]-p['leg'+q][1],p['leg'+q][2],0) for m,q in enumerate('LR')}),tl,None))
    return out,sp,rate
def _legs(p,Lk,Rk,spl=.10):
    for q,s,(a,k,f) in(('L',1,Lk),('R',-1,Rk)): a_,b=math.radians(a),math.radians(a-k); p['leg'+q]=(v(s*spl,-math.sin(a_),-math.cos(a_)),v(s*spl*.3,-math.sin(b),-math.cos(b)),eul(f,s*8,0),0)
def leap(c,seed=0,NP=24,H=.95,rate=1.02,spread=1.,mode=None):
    """bounding leap: drive off the right foot, long flight with arms flung wide, land left, one quick step"""
    rs=np.random.RandomState(300+seed); G=gripper(c); h=c.h; ps=[]; tl=runtail(seed)
    for i in range(NP):
        u=i/NP; ph=2*np.pi*u; fl=max(0.,math.sin(math.pi*np.clip((u-.04)/.68,0,1))) if .04<u<.72 else 0.; k=lambda *K:pk(u,K)
        p=dict(pos=v(0,0,0),Rp=eul(k((0,22),(.2,6),(.45,8),(.68,24),(.8,30),(.92,24)),k((0,10),(.4,-14),(.8,-6)),0),Rc=eul(k((0,16),(.2,-6),(.45,2),(.7,26),(.85,30)),k((0,-12),(.4,16),(.8,8)),0),Rh=eul(k((0,-4),(.3,-14),(.7,2)),0,0),jaw=8 if c.head=='broad' else 16)
        _legs(p,(k((0,25),(.16,82),(.42,72),(.66,38),(.76,8),(.90,-34)),k((0,95),(.16,92),(.42,48),(.66,14),(.76,34),(.90,30)),k((0,20),(.3,20),(.66,-14),(.78,0),(.92,40))),(k((0,-36),(.18,-44),(.45,-30),(.66,2),(.84,58),(.94,14)),k((0,14),(.18,46),(.45,74),(.66,96),(.84,64),(.94,26)),k((0,46),(.3,50),(.7,30),(.9,-6))))
        for q,s in(('L',1),('R',-1)):
            o=.04*s; r_=k((0,-.55),(.18,.35),(.42,.42),(.64,.05),(.82,-.60)); y=k((0,.25*s),(.2,-.05),(.45,.22),(.8,-.30*s)); ud=nrm(v(s*(.95*spread),y,r_+o)); fd=nrm(v(s*k((0,.2),(.2,.85),(.5,.8),(.8,.1)),-.35,r_*.5+k((0,.2),(.2,.45),(.5,.1),(.8,.35)))); p['arm'+q]=(ud,fd,fd,nrm(v(-s*.25,-.35,-1)),.25,.8); p['clav'+q]=(k((0,2),(.25,22),(.5,18),(.8,0)),0)
        if mode: fd=p['armR'][1]; p['armR']=(p['armR'][0],fd,*G(nrm(v(-.45,-.25,.85)),fd))
        M=h.pose(p); a={q:h.at(M,'foot.'+q,h.head0['foot.'+q]) for q in 'LR'}; toe={q:h.at(M,'foot.'+q,c.J[q.lower()+'-foot-1']) for q in 'LR'}; low=min(min(a[q][2]-.065,toe[q][2]-.02) for q in 'LR'); p['pos']=v(0,0,-low+H*fl); ps.append(p)
    return [(pose(c,p),tl,None) for p in ps],5.7,rate
def quad(c,seed=0,NP=20,rate=1.75,sp=5.4):
    """gallop on all fours: hands reach and strike, back folds, feet land beside the hands and drive"""
    rs=np.random.RandomState(330+seed); tl=runtail(seed+1); out=[]; J=c.J; sh=-J['l-ankle'][2]
    def gait(u,du,y0,lift):
        """stance fraction du; y runs backwards under the body at ground speed, then swings forward"""
        u=u%1.; S_=sp*du/rate; return (y0-S_/2+S_*u/du,0.) if u<du else (y0+S_/2-S_*sm(0,1,(u-du)/(1-du)),lift*math.sin(math.pi*(u-du)/(1-du))**.8)
    for i in range(NP):
        u=i/NP; ph=2*np.pi*u; pit=75+10*math.sin(ph-.6); z=.51+.065*math.sin(ph+2.2); fl=eul(pit-10*math.cos(ph),0,0); p=dict(pos=v(0,.28,z),Rp=eul(pit-14+16*math.sin(ph+1.9),0,3*math.sin(ph)),Rc=fl,Rh=eul(26+6*math.sin(ph),0,0),jaw=8 if c.head=='broad' else 14); H={};F={}
        for q,s,o in(('L',1,0.),('R',-1,.10)):
            y,l=gait(u-o,.26,-.30,.22); H[q]=(v(s*.20,y,.075+l),v(s*.7,.8,.2),nrm(v(0,-.75,-.45+1.2*l) if l>.02 else v(0,-.9,-.25)),nrm(v(0,-.35,-1)),.35,.5); p['clav'+q]=(10,10); y,l=gait(u-o-.50,.27,.30,.20); F[q]=(v(s*.17,y,.09+l*1.0+.05*max(0,(y-.30))),v(s*.5,-1,.1),eul(np.clip(38*(y-.25)+l*90,-10,70),s*10,0),0)
        out.append((c.solve(p,H,F),tl,None))
    return out,sp,rate
def shout(c,seed=0,NP=20,rate=.72,shield=False,weapon=True):
    """planted, bent knees, weapon pumped at the sky, chest and head thrown about"""
    G=gripper(c); tl=runtail(seed); out=[]; Z=-c.J['l-ankle'][2]
    for i in range(NP):
        ph=2*np.pi*i/NP; s1,s2=math.sin(ph),math.sin(2*ph+.6); yw=14*math.sin(ph+1.); p=dict(pos=v(.05*s1,.0,Z-.115+.05*s2),Rp=eul(6+4*s2,yw*.5,3*s1),Rc=eul(-8+8*s2,yw*1.6,-5*s1),Rh=eul(-20+9*s2,yw*2.0+(10 if seed%2 else -10),0),jaw=8 if c.head=='broad' else 24); H={}
        z_=.84+.13*s2; f_=nrm(v(-.15,-.10+.2*s2,1)); p['clavR']=(28,0); hh,pn,cu,sp_=G(nrm(v(-.35,.30*s2-.1,.95)),f_) if weapon else (f_,v(0,-1,0),.95,0); H['R']=(p['pos']+v(-.30,-.10-.05*s2,z_),v(-1.,-.3,-.3),hh,pn,cu,sp_)
        Rc=p['Rc']; p['armL']=shieldarm(c,Rc,s2) if shield else (Rc@v(.75,-.25+.2*s1,-.55),Rc@v(.25,-.65,.70+.2*s2),Rc@v(.1,-.6,.8),nrm(-Rc[:,0]),.9,0); F={'L':(v(.25,-.20,.085),v(.4,-1,0),eul(2,22,0),0),'R':(v(-.24,.20,.085),v(-.4,-1,0),eul(6,-26,0),0)}; out.append((c.solve(p,H,F),tl,None))
    return out,0.,rate
