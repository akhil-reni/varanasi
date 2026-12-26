"""HANUMAN for frames 1-117 only: same model as v3/hanuman.py, but the near tail loop and the legs follow the clip's opening.
build(M,coll,q) like v3/hanuman.py. Frames 118+ are bit-identical copies of the delivered caches. python3 v3/late/hanuman_open.py bakes lib/hanuman_open_* (never touches lib/hanuman_*)."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import sys,os,math
R_=(LANKA+'/')
for _p in(R_+'src',R_+'v2',R_+'v3',R_+'lib'):
    if _p not in sys.path: sys.path.insert(0,_p)
import numpy as np
import hanuman as H, hanuman_tail as HT, hanuman_body as B
from hanuman_body import *
OLD=R_+'lib/hanuman_'; NEW=R_+'v3/late/hanuman_open_v2/cache/hanuman_open_'; N1=117; N2=121      # the tail runs on to N2 in its new ring numbering, so motion blur at 117 has a proper next frame
NA,NK,NL,NB,NR,NT=HT.NA,HT.NK,HT.NL,HT.NB,HT.NR,HT.NT
def use_new():
    H.LIB=NEW; HT.CACHE=NEW+'tail.npz'; HT._T=None
# ------------------------------------------------------------------ the loop, traced in the clip (960x540): anchors base C E B G K end sit at fixed points of the tail
AN=[0,60,95,170,230,290,360]; F_=F                  # F: screen depth axis from hanuman_body
W={1:[30,36,34,45,46,34,20,14],6:[30,34,34,44,46,36,19,13],12:[30,34,34,45,50,36,18,12],18:[30,33,35,44,48,38,17,12],24:[30,30,38,45,46,40,15,11],30:[28,28,34,42,46,40,13,11],36:[26,24,32,38,44,40,12,10],42:[25,22,30,36,43,39,12,10],48:[24,20,28,33,42,38,11,9],54:[23,18,26,30,40,36,11,9],60:[22,17,24,28,38,34,11,8],67:[21,16,22,26,36,32,10,8],75:[20,15,20,25,34,30,10,8],82:[19,14,18,22,32,28,10,7],90:[18,13,17,20,30,26,10,7],105:[14,10,12,14,18,15,8,6]}     # widths at base C E mid B G K end
S1_=[(520,-70),(400,-75),(310,-50),(258,0),(225,50),(195,95),(178,133)]
S1={48:[(400,-190),(310,-140),(258,-75),(235,0),(218,30),(210,60),(207,88)],54:[(430,-130),(340,-95),(285,-45),(250,0),(215,40),(192,80),(187,107)],60:S1_,67:[(480,-50),(390,-50),(320,-25),(268,15),(220,65),(185,120),(160,165)],75:[(490,-35),(400,-38),(340,-22),(290,0),(250,40),(215,80),(185,120),(165,160),(147,203)],82:[(480,15),(400,15),(340,30),(290,55),(245,95),(205,140),(175,190),(150,225),(137,235)],90:[(500,66),(430,60),(370,58),(300,75),(250,100),(210,130),(175,165),(150,200),(135,235),(124,282)],105:[(495,100),(400,115),(330,120),(270,145),(220,185),(175,240),(140,290),(115,330)]}
S2={1:[(545,-150),(622,-60),(627,-10)],6:[(510,-125),(590,-20),(600,15)],12:[(470,-95),(528,-10),(535,30)],18:[(410,-60),(468,2),(486,40),(494,85)],24:[(350,-25),(375,2),(411,35),(434,90)],30:[(300,6),(312,14),(350,42),(386,80),(405,115)],36:[(258,28),(285,50),(325,90),(345,118),(352,145)],42:[(230,57),(250,85),(285,115),(312,140),(328,175)],48:[(207,88),(215,100),(235,125),(268,155),(290,190)],54:[(187,107),(192,130),(210,155),(240,185),(258,210),(265,235)],60:[(178,133),(183,165),(200,192),(222,222),(235,262)],67:[(160,165),(160,200),(175,225),(192,250),(205,290)],75:[(147,203),(145,230),(155,262),(172,292),(190,330)],82:[(137,235),(135,265),(145,290),(160,320),(172,370)],90:[(124,282),(124,320),(133,350),(143,385),(149,425)],105:[(115,330),(98,355),(96,385),(102,415),(115,455)]}
S3={1:[(622,40),(608,80),(588,125),(555,170),(520,210),(485,245),(440,280),(390,305),(330,325),(265,340)],6:[(590,70),(568,115),(530,165),(490,210),(440,255),(390,290),(330,325),(270,345),(205,362)],12:[(528,75),(508,125),(480,170),(440,215),(400,255),(350,300),(290,340),(230,375),(145,396)],18:[(488,115),(470,150),(435,200),(390,245),(345,290),(290,325),(225,365),(150,395),(50,425)],24:[(432,120),(415,160),(385,200),(345,245),(300,295),(255,335),(210,370),(150,405),(90,435),(0,465)],30:[(403,140),(390,180),(360,220),(315,260),(275,300),(230,345),(180,380),(120,415),(60,440),(-60,490)],36:[(350,165),(330,205),(295,250),(255,295),(210,340),(165,380),(115,415),(60,445),(-80,505)],42:[(322,205),(300,240),(265,280),(225,330),(180,375),(130,405),(80,430),(30,455),(-110,520)],48:[(285,215),(268,250),(235,290),(200,325),(150,360),(100,395),(50,425),(-130,520)],54:[(258,262),(240,285),(210,315),(170,345),(120,380),(60,420),(-140,540)],60:[(230,290),(210,315),(180,338),(140,362),(100,390),(50,425),(-150,560)],67:[(203,315),(190,345),(165,370),(125,400),(80,430),(30,460),(-160,575)],75:[(193,360),(183,390),(160,415),(125,440),(80,470),(30,500),(-165,600)],82:[(172,395),(160,420),(135,445),(100,475),(55,500),(10,525),(-170,620)],90:[(143,445),(125,468),(95,490),(50,515),(0,540),(-170,640)],105:[(112,490),(98,520),(75,550),(40,580),(0,602)]}
S4={1:[(215,340),(165,325),(120,295),(90,255),(75,205)],6:[(160,362),(115,348),(75,318),(50,280),(42,235)],12:[(100,395),(50,375),(15,345),(-5,310),(-8,265)],18:[(0,430),(-40,415),(-60,380),(-62,330)],24:[(-60,470),(-110,450),(-130,400),(-125,340)],30:[(-110,495),(-160,470),(-175,420),(-165,355)],36:[(-130,510),(-180,480),(-195,430),(-185,365)],105:[(-35,595),(-58,565),(-58,515),(-50,470)]}
S5={1:[(78,160),(90,110),(110,60),(135,20),(150,0),(190,-45)],6:[(45,190),(60,140),(80,95),(105,50),(130,15),(185,-35)],12:[(10,200),(30,150),(60,95),(95,45),(130,10),(180,-22)],18:[(-40,270),(0,212),(40,160),(80,105),(115,58),(145,20),(190,-8)],24:[(-60,250),(0,185),(35,140),(80,95),(120,55),(170,20)],30:[(-80,280),(0,205),(30,165),(75,110),(115,65),(150,40),(185,18)],36:[(-90,290),(0,195),(30,165),(70,120),(110,75),(150,45)],42:[(-95,310),(0,215),(40,165),(85,115),(115,90),(145,68)],48:[(-110,330),(0,225),(30,185),(55,155),(90,120),(130,100)],54:[(-110,330),(0,225),(40,180),(75,150),(115,125)],60:[(-90,350),(20,232),(42,212),(60,195),(95,163)],67:[(-80,365),(20,250),(50,215),(85,195)],75:[(-90,410),(0,300),(20,280),(50,245),(85,220)],82:[(-80,420),(10,305),(45,270),(85,245)],90:[(-90,460),(-10,352),(20,330),(70,298)],105:[(-40,425),(-10,395),(30,362),(90,335)]}
S6={1:[(250,-70),(330,-85),(430,-95),(520,-120)],6:[(250,-55),(330,-68),(430,-78),(525,-105)],12:[(240,-38),(330,-48),(440,-58),(540,-88)],18:[(240,-20),(330,-28),(430,-32),(550,-65)],24:[(220,2),(300,-10),(420,-12),(560,-45)],30:[(230,8),(300,6),(400,8),(480,0),(570,-28)],36:[(200,35),(270,33),(350,35),(430,38),(500,22),(580,-8)],42:[(200,58),(270,58),(340,56),(420,48),(500,25),(585,-5)],48:[(180,90),(250,85),(330,80),(400,68),(450,50),(500,25),(545,5)],54:[(190,107),(260,103),(340,100),(420,75),(480,45),(550,10)],60:[(150,145),(200,138),(280,130),(350,115),(420,93),(480,65),(545,35)],67:[(140,170),(200,160),(280,150),(360,130),(440,100),(500,75),(550,50)],75:[(120,210),(190,200),(260,193),(330,180),(400,155),(460,125),(520,100)],82:[(120,232),(200,224),(270,215),(340,195),(410,165),(480,130),(530,105)],90:[(130,273),(200,256),(280,238),(340,215),(400,193),(470,165),(520,140)],105:[(150,318),(220,300),(290,280),(350,260),(420,230),(490,205)]}
def ray(f,px,py):
    """metres to the hill along the view ray"""
    import env
    o=CAM[f-1,:3]; d=nrm(U((f-1)/24.,px,py,1.)-o); s=np.geomspace(1.5,300,700); p=o+s[:,None]*d; k=np.nonzero(p[:,2]<env.height(p[:,0],p[:,1])+.15)[0]; return s[k[0]] if len(k) else 300.
CARD=None
def card(f,xy):
    """metres to look3's front smoke card (a fixed upright plane) along each view ray"""
    global CARD
    if CARD is None: c=U(7.,430,270,72); fw=axes(7.)[2]; CARD=c,nrm(v(fw[0],fw[1],0))
    c,n=CARD; o,r_,fw,u_=axes((f-1)/24.); d=nrm(fw*FPX+r_*(xy[:,:1]-480)+u_*(270-xy[:,1:2])); q=((c-o)@n)/np.maximum(d@n,.05); return np.clip(q,20,90)
def line(f,root):
    """key frame -> [361,4]: x, y, distance, width (960 px)"""
    from anim2 import smoothpath
    b=P((f-1)/24.,root)
    if f in S1: s1=S1[f]
    else:                                          # upper part above the frame: carried over from the shape at 48
        d=np.array(S2[f][0],float)-np.array(S1[48][-1]); s1=[tuple(np.array(p)+d) for p in S1[48]]
    s4=S4.get(f) or [tuple(np.array(p)-np.array(S3[36][-1])+np.array(S3[f][-1])) for p in S4[36]]
    seg=[[tuple(b[:2])]+list(s1),S2[f],[S2[f][-1]]+S3[f],[S3[f][-1]]+s4,[s4[-1]]+S5[f],[S5[f][-1]]+S6[f]]; seg[1]=[s1[-1]]+list(S2[f][1:]) if np.hypot(*(np.array(s1[-1])-S2[f][0]))<30 else [s1[-1]]+list(S2[f]); out=[]
    for q,(i,j) in zip(seg,zip(AN[:-1],AN[1:])):
        q=np.array([p for n,p in enumerate(q) if n==0 or np.hypot(p[0]-q[n-1][0],p[1]-q[n-1][1])>1.],float); out.append(smoothpath(np.c_[q,0*q[:,0]],j-i+1)[:,:2][(0 if i==0 else 1):])
    xy=np.concatenate(out); k=np.exp(-.5*(np.arange(-9,10)/3.5)**2); k/=k.sum(); xy=np.stack([np.convolve(np.r_[2*xy[0,j]-xy[9:0:-1,j],xy[:,j],2*xy[-1,j]-xy[-2:-11:-1,j]],k,'valid') for j in(0,1)],1)
    s=np.arange(361.); w=np.interp(s,[0,60,95,132,170,230,290,360],W[f]); dn=np.array([ray(f,*xy[i]) for i in range(0,361,6)]); dn=np.interp(s,np.arange(0,361,6),np.minimum(dn,300)); d=np.minimum(np.minimum(1345./w,np.interp(s,[0,335,360],[1,1,1.9])*.86*card(f,xy)),.70*dn);      # nearer than the front smoke card, which would slice through it
    d=np.array([d[max(0,i-9):i+10].min() for i in range(361)]); k=np.exp(-.5*(np.arange(-24,25)/9.)**2); k/=k.sum(); d=np.exp(np.convolve(np.r_[np.full(24,np.log(d[0])),np.log(d),np.full(24,np.log(d[-1]))],k,'valid')); d=np.maximum(d,5.); d=np.where(s<45,np.exp(np.log(b[2])*(1-sm(0,45,s))+np.log(d)*sm(0,45,s)),d); return np.c_[xy,d,w]
def tail():
    """new X [400,660,3] and ring radius [400,660]"""
    d=np.load(OLD+'tail.npz'); X=d['X'].astype(float); r0=d['r'].astype(float); Rr_=np.repeat(r0[None],len(X),0); h=human(); SC=110/h.H; J=h.J; V=h.V[:13380]; back=V[np.argmax(np.where((np.abs(V[:,0])<.02)&(np.abs(V[:,2]-J['pelvis'][2]-.065)<.02),V[:,1],-9))]; Bn=np.load(NEW+'bones.npz')['M']; root=np.array([h.at(M,'spine05',back)*SC for M in Bn[:130]])
    K={f:line(f,root[f-1]) for f in W}
    n0=NA+NK+NL; ix=np.interp(np.arange(n0+1),AN,[0,150,171,192,228,262,360]); pick=lambda q:np.stack([np.interp(ix,np.arange(len(q)),q[:,k]) for k in range(q.shape[1])],1)       # delivered curve, read off at the same landmarks
    Xo=X.copy(); ro=np.interp(ix,np.arange(len(r0)),r0)
    for f in range(100,N2+1): Xo[f-1,:n0]=pick(X[f-1])[:n0]
    for f in(117,120): x_=pick(X[f-1]); q=P((f-1)/24.,x_); dd=np.linalg.norm(x_-CAM[f-1,:3],axis=1); K[f]=np.c_[q[:,:2],dd,2*(ro+.10)*747/dd]
    ks=sorted(K); A=np.stack([np.c_[K[f][:,:2],np.log(K[f][:,2:])] for f in ks]); Y=gsmooth(pchip(list(zip(map(float,ks),A.reshape(len(ks),-1))),np.arange(1.,N2+1.)),.07).reshape(N2,361,4); hh=lambda p,q,tp,tq,n:(lambda s:(1+2*s)*(1-s)**2*p+s*(1-s)**2*tp+s*s*(3-2*s)*q+s*s*(s-1)*tq)(np.linspace(0,1,n+2)[1:-1,None])
    for f in range(1,N2+1):
        y=Y[f-1]; t=(f-1)/24.; o,r_,fw,u_=axes(t); dr=fw*FPX+r_*(y[:,:1]-480)+u_*(270-y[:,1:2]); x=o+nrm(dr)*np.exp(y[:,2:3]); w=np.exp(y[:,3]); a=sm(108,117,f); x=x[:n0]; e=root[f-1]-x[0]; x=x+e*(1-sm(0,25,np.arange(n0)))[:,None]; new=Xo[f-1].copy(); new[:n0]=x; p,q=x[-1],new[n0+NB]; dd=np.linalg.norm(q-p); tl=nrm(x[-1]-x[-6]); tr=nrm(new[n0+NB+5]-new[n0+NB]); new[n0:n0+NB]=hh(p,q,tl*dd*1.2,tr*dd*1.6,NB); g=np.exp(-.5*(np.arange(-6,7)/3.)**2); g/=g.sum(); z=np.concatenate([np.repeat(new[:1],6,0),new,np.repeat(new[-1:],6,0)]); z=np.stack([np.convolve(z[:,k],g,'valid') for k in range(3)],1); new[1:n0+NB]=z[1:n0+NB]; X[f-1]=Xo[f-1]*a+new*(1-a)
        rt=(w*np.exp(y[:,2])/1494*.92)[:n0]; rt=np.maximum(rt,.16); rr=r0.copy(); s=np.arange(n0); rt=np.maximum(rt,1.9*(1-sm(0,26,s))); rr[:n0]=rt; rr[n0:n0+NB]=np.interp(np.arange(NB),[0,NB],[rt[-1],r0[n0+NB]]); r1=r0.copy(); r1[:n0]=ro[:n0]; Rr_[f-1]=r1*a+rr*(1-a)
    np.savez_compressed(NEW+'tail.npz',X=X.astype(np.float32),r=r0.astype(np.float32),rt=Rr_.astype(np.float32)); return X,Rr_
def tail_mesh(X,Rt,n=20):
    m=X.shape[1]; a=np.linspace(0,2*np.pi,n,endpoint=False); s=np.arange(m); mod=1+.05*np.sin(s*.33)[:,None]*np.cos(a)[None]+.04*np.cos(2*a+s[:,None]*.05)+.03*np.sin(s*.9)[:,None]; fr=[]
    for x,r in zip(X[:N2],Rt):
        t=nrm(np.gradient(x,axis=0)); u=np.zeros_like(x); c=nrm(np.cross(t[0],v(0,0,1))); u[0]=c
        for i in range(1,m): c=c-t[i]*(c@t[i]); c/=np.sqrt(c@c); u[i]=c
        w=np.cross(t,u); rr=r[:,None]*mod; fr.append((x[:,None]+rr[:,:,None]*(np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None])).reshape(-1,3))
    return fr
def patch(name,frames):
    """copy of the delivered cache with the first frames replaced"""
    import shutil
    shutil.copyfile(OLD+name,NEW+name); f=open(NEW+name,'r+b'); f.seek(32); [f.write(np.asarray(a,np.float32).tobytes()) for a in frames]; f.close()
def loop_fur():
    """separate dense coat for the loop: strands are stored on the thick tail of frame 24 and scale with its girth"""
    import hanuman_groom as G
    d=np.load(OLD+'tailmesh.npz'); F=d['F']; s=d['s']; m=np.memmap(NEW+'tail.pc2',np.float32,'r',offset=32); n=len(s); V=np.array(m[23*n*3:24*n*3]).reshape(-1,3).astype(float); T=np.load(NEW+'tail.npz'); X=T['X'][23].astype(float); rt=np.repeat(T['rt'][23],20).astype(float); g=np.repeat(nrm(np.gradient(X,axis=0)),20,0); near=(s<NA+NK+NL+10)*1.; w=np.repeat(1/np.maximum(np.linalg.norm(X-CAM[23,:3],axis=1),8),20)
    L=rt*.30; D=near*np.clip(w*w*500,.12,1.)
    A=G.fur(V,F,62000,D,L,g,K=5,tilt=(22,7),seed=18,jit=.14,tuft=.26); C=G.fur(V,F,26000,D,L*1.3,g,K=5,tilt=(22,9),seed=19,jit=.12,tuft=.30,clump=.45); E=G.fur(V,F,3500,D,L*1.8,g,K=5,tilt=(36,20),seed=20,jit=.5,tuft=.4); Z=G.mix(A,C,E); Z['e0']=np.linalg.norm(V[Z['tri'][:,1]]-V[Z['tri'][:,0]],axis=1).astype(np.float32); np.savez(NEW+'loopfur.npz',**Z)
    o=np.load(OLD+'tailfur.npz'); k=s[o['tri'][:,0]]>=NA+NK+NL+10; np.savez(NEW+'tailfur.npz',**{q:o[q][k] for q in o.files}); print('loop strands',len(Z['a']),'rest of tail',k.sum())
# ------------------------------------------------------------------ legs
_tp=B.topose
def topose_open(x,f=185,SC=67.7):
    """in the opening the forward foot trails down and to the left, along the picture plane"""
    p=_tp(x,f,SC); w=float(1-sm(50,104,f))
    if w>0:
        th,sh,R,toe=p['legL']; T_=align(nrm(v(0,-1.,-.22)),nrm(v(0,-.22,1.)),D(-.72,-.70,-.22),D(.66,-.70,-.10)); U_,_,Vt=np.linalg.svd(R*(1-w)+T_*w); p['legL']=(th,sh,U_@np.diag([1,1,np.linalg.det(U_@Vt)])@Vt,toe*(1-w)+4*w)
    return p
B.topose=topose_open
OBS={1:dict(anR=(690,-20),anL=(903,-45)),12:dict(anR=(632,22),anL=(866,4)),24:dict(anR=(581,70),anL=(814,38)),36:dict(anR=(541,112),anL=(764,74)),48:dict(anR=(497,152),anL=(720,104)),60:dict(anR=(466,200),anL=(673,149)),75:dict(anR=(430,258),anL=(632,198)),90:dict(anR=(392,312),anL=(604,253))}
for _f,_o in OBS.items():                          # the glints sit on the front edge of the ankle, the joint lies behind them
    _k=float(1-sm(36,75,_f)); _o['anL']=tuple(np.array(_o['anL'])+np.array([-22,-3])*_k); _o['anR']=tuple(np.array(_o['anR'])+np.array([-15,-2])*_k)
def legs():
    """pose vectors for 1-117: ankles on the clip's anklets, handed over to the delivered pose between 92 and 114"""
    from scipy.optimize import least_squares
    B._X=None; B.pose(1); old=B._X.copy(); h=human(); SC=110/h.H; J=h.J; K=sorted(OBS); V=h.V[:13380]; m=(np.abs(V[:,0]-J['l-knee'][0])<.03)&(np.abs(V[:,2]-J['l-knee'][2]-.02)<.03); i=np.nonzero(m)[0]; kn=V[i[np.argmin(V[i,1])]]
    PT=dict(anL=('foot.L',J['l-ankle']),anR=('foot.R',J['r-ankle']),knL=('lowerleg01.L',kn)); free=np.r_[OFF[N.index('pos')]:OFF[N.index('pos')]+3,OFF[N.index('tL')]:OFF[-1]]; Xk=[]; pos=[]
    def pix(M,f): return {k:P((f-1)/24.,h.at(M,b,p)*SC)[:2] for k,(b,p) in PT.items()}
    for f in K:
        x0=old[f-1].copy(); tg={k:np.array(c,float) for k,c in OBS[f].items()}; goal=dict(tg); x=x0.copy()
        for it in range(4):
            def res(z):
                y=x0.copy(); y[free]=z; q=pix(spread(h,h.pose(topose_open(y,f,SC)),SC),f); return np.concatenate([(q[k]-c)/4. for k,c in goal.items()]+[(z-x0[free])*np.r_[np.full(3,4.),np.full(len(free)-3,3.)]])
            x[free]=least_squares(res,x[free],max_nfev=25).x; B._X=old.copy(); B._X[f-1]=x; q=pix(posed(h,f,SC),f)
            for k in goal: goal[k]=goal[k]+(tg[k]-q[k])*.9
        print(f,'moved (m)',((x-x0)[:3]*10).round(2),'left over px1280',{k:((q[k]-tg[k])*4/3).round(1).tolist() for k in tg},'knee L px960',q['knL'].round(0)); Xk.append(x-x0)
    D_=pchip(list(zip(map(float,K),Xk)),np.arange(1.,721.)); D_=gsmooth(D_,.12)*(1-sm(92,114,np.arange(1.,721.)))[:,None]; X=old+D_; X[114:]=old[114:]; np.save(NEW+'pose.npy',X); return X
def link():
    for n in('rest.npz','cage.npz','cloth.npz','headgear.npz','mane.npy','manelock.npy','skinattr.npz','eyes.npz','tailmesh.npz','thread.npz','mala.npz','fur.npz'):
        if not os.path.lexists(NEW+n): os.symlink(OLD+n,NEW+n)
def bake_all():
    link(); X=legs(); use_new(); B._X=X; r=H.rest(); h=r.h; n=BODY.max()+1; B0=r.S@h.V[:n]; dn=((r.V-B0)*normals(B0,r.F)).sum(1)[:,None]; todo=range(1,N1+1); rg=rig(h); M0,_=rg.pose_seq([pose(f,r.SC) for f in todo]); MM=np.array([posed(h,f,r.SC,m) for f,m in zip(todo,M0)]); XX=rg.deform_seq(MM); fr=[]
    for k,f in enumerate(todo): P_=r.S@np.asarray(XX[k][:n],float); fr.append(H.live(r,P_+normals(P_,r.F)*dn,f)*r.SC)
    old=np.memmap(OLD+'body.pc2',np.float32,'r',offset=32).reshape(H.F1,-1,3); print('hand-over: new 117 vs old 117, mean/max m %.4f %.4f'%(np.linalg.norm(fr[-1]-old[116],axis=1).mean(),np.linalg.norm(fr[-1]-old[116],axis=1).max())); patch('body.pc2',fr); d=dict(np.load(OLD+'bones.npz')); d['M']=d['M'].copy(); d['M'][:N1]=MM; np.savez(NEW+'bones.npz',**d)
    soft(); bake_tail()
def soft():
    use_new()
    for fn,nm in((H.bake_cloth,'cloth.pc2'),(H.bake_thread,None)): fn()
    for nm in('cloth','thread','mala'):
        a=np.memmap(NEW+nm+'.pc2',np.float32,'r',offset=32).reshape(H.F1,-1,3); b=np.memmap(OLD+nm+'.pc2',np.float32,'r',offset=32).reshape(H.F1,-1,3); print(nm,'118+ difference m',float(np.abs(a[N1:]-b[N1:]).max())); f=np.array(a[:N1]); patch(nm+'.pc2',f)
def bake_tail(): X,Rt=tail(); patch('tail.pc2',tail_mesh(X,Rt)); loop_fur()
if __name__=='__main__' and 'bpy' not in sys.modules: dict(all=bake_all,tail=lambda:(use_new(),bake_tail()),legs=legs)[sys.argv[1] if len(sys.argv)>1 else 'all']()
# ------------------------------------------------------------------ Blender side
def coat(base,c,mt,q):
    """loop fur: H.furry's binding, with strand size following the girth of the tail"""
    from gn import G
    d=np.load(NEW+'loopfur.npz'); n=int(len(d['a'])*min(1,q)); r=.0062/math.sqrt(max(min(1,q),.05)); rs=np.random.RandomState(3); ob=H.hairs('H_loopfur',d['off'][:n],r*rs.uniform(.7,1.4,n),c,mt); hc=ob.data; tri=d['tri'][:n]
    for i in range(3): hc.attributes.new('t%d'%i,'INT','CURVE').data.foreach_set('value',tri[:,i])
    for k,x in(('ba',d['a']),('bb',d['b']),('rnd',d['rnd']),('hue',d['hue']),('e0',d['e0'])): hc.attributes.new(k,'FLOAT','CURVE').data.foreach_set('value',x[:n])
    g=G('H_loopfur_gn'); oi=g.node('GeometryNodeObjectInfo',{},out='Geometry',transform_space='ORIGINAL'); oi.n.inputs[0].default_value=base; pos=g.node('GeometryNodeInputPosition'); P_=[g.node('GeometryNodeSampleIndex',{'Geometry':oi,'Value':pos,'Index':g.attr('t%d'%i,'INT')},data_type='FLOAT_VECTOR',domain='POINT') for i in range(3)]
    e1=g.vm('SUBTRACT',P_[1],P_[0]); e2=g.vm('SUBTRACT',P_[2],P_[0]); e=g.vm('NORMALIZE',e1); nn=g.vm('NORMALIZE',g.vm('CROSS_PRODUCT',e,e2)); bt=g.vm('CROSS_PRODUCT',nn,e); x,y,z=g.sep(pos); k=(g.vm('LENGTH',e1)/g.attr('e0')).max(.15).min(4.); p=g.vm('ADD',g.vm('ADD',P_[0],g.vm('SCALE',e1,scale=g.attr('ba'))),g.vm('SCALE',e2,scale=g.attr('bb'))); o=g.vm('ADD',g.vm('ADD',g.vm('SCALE',e,scale=x*k),g.vm('SCALE',bt,scale=y*k)),g.vm('SCALE',nn,scale=z*k)); sp=g.node('GeometryNodeSetPosition',{'Geometry':g.inp,'Position':g.vm('ADD',p,o)}); sa=g.node('GeometryNodeStoreNamedAttribute',{'Geometry':g.inp,'Name':'shade','Value':g.vm('DOT_PRODUCT',nn,tuple(nrm(Rr*.62+UPV*.70-F_*.30)))},data_type='FLOAT',domain='CURVE'); g.link(sa,sp.n.inputs['Geometry']); g.out(sp); g.apply(ob); return ob
core_bake=bake
def build(M,coll,q=1.):
    import bpy
    use_new(); fur=H.furry
    def furry(name,fn,base,rad,c,mt,q_,sway=0.):
        o=fur(name,fn,base,rad,c,mt,q_,sway)
        if name=='H_tailfur': s=base.modifiers.new('s','SUBSURF'); s.levels=0; s.render_levels=1; coat(base,c,loop_material(M),1. if q>=.3 else .3); d_=np.load(NEW+'tailmesh.npz'); base.data.materials.append(loop_material(M,True)); base.data.polygons.foreach_set('material_index',np.r_[(d_['s'][d_['F']].max(1)<NA+NK+NL).astype(np.int32),np.zeros(len(base.data.polygons)-len(d_['F']),np.int32)])
        return o
    H.furry=furry
    try:
        o=H.build(M,coll,q); m=next(m for m in bpy.data.objects['H_tail'].modifiers if m.type=='MESH_CACHE'); m.play_mode='CUSTOM'; m.time_mode='FRAME'          # tail.pc2 holds frames 1-122 in the loop's ring numbering, then 121-400 in the delivered one: change over at 121.5, while the shutter is shut
        core_bake(bpy.data.objects['H_tail'],'modifiers["%s"].eval_frame'%m.name,[0.]*4); fc=next(fc for fc in bag(bpy.data.objects['H_tail']).fcurves if 'eval_frame' in fc.data_path)
        for k,(x,y) in zip(fc.keyframe_points,((1.,0.),(121.46,120.46),(121.54,122.54),(400.,401.))): k.co=(x,y); k.interpolation='LINEAR'
        fc.extrapolation='CONSTANT'; fc.update(); return o
    finally: H.furry=fur
def loop_material(M,skin=False):
    """In the clip the loop is a dim olive tube, near black by the lens and a little lighter with distance, with a soft sheen on the side facing upper right.
    Almost no albedo (the golden key and its shadow edge hardly register); the base tone is a weak emission shaped by the tail's own normal."""
    import bpy
    from mats import mat
    m,n=mat('H_loopskin' if skin else 'H_loopfur'); Ld=nrm(Rr*.62+UPV*.70-F_*.30)
    if skin: sh=n.vm('DOT_PRODUCT',n.n('NewGeometry',out='Normal'),tuple(Ld)); var=.62
    else: sh=n.attr('shade'); u=n.attr('u'); var=n.mr(n.attr('rnd'),0.,1.,.62,1.30)*n.mr(n.attr('hue'),0.,1.,1.12,.80)*n.mr(u,0.,1.,.62,1.12)
    D_=n.n('CameraData',out='View Distance'); c=n.mix(n.mr(D_,11.,42.),(.0032,.0030,.0018),(.0150,.0118,.0062)); fd=n.n('Value'); fd.n.name='LOOPFADE'; em=n.n('Emission',{0:n.vm('SCALE',c,scale=n.mr(sh,-.8,.95,.42,1.65)*var*fd),1:1.}); bake(m.node_tree,'nodes["LOOPFADE"].outputs[0].default_value',1-.92*sm(103,116,np.arange(NF)+1.),'NODETREE'); al=n.vm('SCALE',(.0015,.0013,.0007),scale=1.); d=n.n('BsdfDiffuse',{'Color':al}); x=n.t.nodes.new('ShaderNodeAddShader'); n.t.links.new(d.k,x.inputs[0]); n.t.links.new(em.k,x.inputs[1]); n.t.links.new(x.outputs[0],n.t.nodes.new('ShaderNodeOutputMaterial').inputs[0]); m.cycles.emission_sampling='NONE'; g=bpy.data.node_groups.get('HAZE')
    if g: (sys.modules.get('look3') or __import__('look')).wrap(m,g,1.)
    veil(m); return m
def veil(m):
    """The loop stands in front of look3's front smoke card until about 107, crosses it near the thigh from 74 on and lies behind it from 110. The card would cut it off with a hard end.
    So the card's own smoke (same nodes, same place along the view ray) is laid over the strand before it gets there: along the last metres in front of the card, and over the whole loop from 95 to 107.5. Off at 1-70 and from 117."""
    look=sys.modules.get('look3')
    if look is None: print('hanuman_open: no look3, no veil'); return
    N_=look.N; cap={}; c,(_,r_,fw,_u)=look.CARDS['front']; nn=nrm(v(fw[0],fw[1],0)); rh=nrm(v(r_[0],r_[1],0)); n=N_.__new__(N_); n.t=m.node_tree
    p=n.n('NewGeometry',out='Position'); I=n.n('NewGeometry',out='Incoming'); dl=n.vm('DOT_PRODUCT',n.vm('SUBTRACT',tuple(c),p),tuple(nn)); q=n.vm('SUBTRACT',n.vm('ADD',p,n.vm('SCALE',I,scale=dl/n.vm('DOT_PRODUCT',I,tuple(nn)))),tuple(c)); ob=n.vec(n.vm('DOT_PRODUCT',q,tuple(rh)),0.,n.sep(q)[2])
    class C(N_):
        def n(s,typ,inp={},out=0,**k):
            if typ=='TexCoord': return ob
            if typ=='CameraData': return look.val(n,'FAR_',100.)
            if typ=='MixShader': cap['al']=inp[0]; return None
            if typ=='Emission': cap['col']=inp[0]; return None
            if typ=='BsdfTransparent': return None
            return N_.n(s,typ,inp,out,**k)
        def out(s,*a): pass
    f=C.__new__(C); f.t=m.node_tree; old=look.mat; look.mat=lambda name:(m,f)
    try: look.bank_material('front')
    finally: look.mat=old
    F=np.arange(NF)+1.; on=look.val(n,'VEILNEAR',0.); al=look.val(n,'VEILALL',0.); t=m.node_tree
    for a,x in(('VEILNEAR',sm(70.5,76.5,F)*(1-sm(112,117,F))),('VEILALL',sm(95,107.5,F)*(1-sm(112,117,F)))): bake(t,'nodes["%s"].outputs[0].default_value'%a,x,'NODETREE')
    k=(1.-(1.-n.mr(dl,.4,6.5,1.,0.)*on)*(1.-al))*dl._m('GREATER_THAN',0.); o=next(x for x in t.nodes if x.type=='OUTPUT_MATERIAL'); src=o.inputs[0].links[0].from_socket; e=n.n('Emission',{0:cap['col'],1:1.}); x=t.nodes.new('ShaderNodeMixShader'); n.link(k*cap['al'],x.inputs[0]); t.links.new(src,x.inputs[1]); t.links.new(e.k,x.inputs[2]); t.links.new(x.outputs[0],o.inputs[0])
