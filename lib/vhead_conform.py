"""Conform the MakeHuman head to the vanara target (vhead_sdf). python3 lib/vhead_conform.py [kinds] -> lib/vhead_<kind>.npz
Eye, mouth and nostril edge loops are placed explicitly, everything else by RBF warp, projection to the target surface and relaxation."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/lib'),(LANKA+'/v3')]
import mh; from mh import *; import vhead_sdf as Q
from collections import defaultdict
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
LIB=(LANKA+'/lib/vhead_')
O=v(0,-.118,.702); FL=v(1,-1,1); NBV=13380
base=Human({CAUC:1.,T_+'maxmuscle-averageweight':1.}); B=(base.V-O)*1000*FL         # design frame, mm
raw=RAW*v(-1,1,1); _d,MIR=cKDTree(RAW).query(raw)
EF=defaultdict(list); NB=defaultdict(list)
for i,f in enumerate(BODY):
    for k in range(4):
        a,b=int(f[k]),int(f[(k+1)%4])
        if a!=b:
            EF[frozenset((a,b))].append(i)
            if b not in NB[a]: NB[a].append(b)
            if a not in NB[b]: NB[b].append(a)
def loop(a,b):
    L=[a,b]
    while len(L)<200:
        p,c=L[-2:]; fs=set(EF[frozenset((p,c))]); nx=[q for q in NB[c] if q!=p and not(set(EF[frozenset((c,q))])&fs)]
        if len(NB[c])!=4 or len(nx)!=1: return None
        if nx[0]==a: return L
        L.append(nx[0])
def nextring(L,prev): s=set(L)|set(prev); o=[[q for q in NB[i] if q not in s] for i in L]; return [x[0] for x in o]
def rings(L,prev,n):
    R=[list(L)]; prev=list(prev)
    for _ in range(n): r=nextring(R[-1],prev); prev=R[-1]; R.append(r)
    return R
# eye: 28 columns, margin outwards
_m=loop(13352,13353); _o=loop(6785,6784); _i=[[q for q in NB[a] if q not in _m and q not in _o][0] for a in _m]; EYE=rings(_m,_i,9)
# mouth: 38 columns, column 0 = upper midline, running to +x first
_a=loop(520,7267); MU=[]
def mouthring(a): 
    q=[q for q in NB[a] if B[q,0]>.5]; L=[loop(a,x) for x in q]; L=[l for l in L if l and len(l)==38]; return L[0]
MOUTH=[mouthring(a) for a in(537,520,474,468,509,467,466,455,362)]
MOUT9=mouthring(5342)
NOST=[[7076,7054,7095,7055,7088,7085,7084,7124,7043,7064,7068,7072],[7093,7094,7096,7082,7087,7086,7083,7125,7089,7090,7091,7092],[7113,7114,7115,7105,7108,7107,7106,7126,7109,7110,7111,7112],[7149,7150,7151,7141,7144,7143,7142,7152,7145,7146,7147,7148]]
def inside():
    """body vertices that are not on the outer skin: eye sockets, nostrils, mouth bag"""
    stop=set(EYE[0])|set(MIR[EYE[0]])|set(MOUTH[0])|set(NOST[0])|set(MIR[NOST[0]]); seen={879}; st=[879]
    while st:
        a=st.pop()
        for b in NB[a]:
            if b not in seen:
                seen.add(b)
                if b not in stop: st.append(b)
    m=np.ones(NBV,bool); m[list(seen)]=False; return m
INS=inside(); HEAD=(B[:NBV,2]>-190)
_E=edgesof(BODY); ADJ=coo_matrix((np.ones(2*len(_E)),(np.r_[_E[:,0],_E[:,1]],np.r_[_E[:,1],_E[:,0]])),(NBV,NBV)).tocsr(); ADJ=ADJ.multiply(1/np.maximum(np.asarray(ADJ.sum(1)),1)).tocsr()
EYEH={q:np.unique([a[0] for f in GRP[f'helper-{q}-eye'] for a in f]) for q in 'lr'}
def eyeopening(P):
    """almond in the plane, relative to the eyeball centre: u 0..1 from the inner corner over the upper lid to the outer corner, 1..2 back along the lower lid"""
    k=P['open']*.83; up=np.array([(-17.,-4.0),(-14.,-1.2),(-9.5,2.5),(-4.,4.7),(2.,5.3),(8.,4.9),(13.2,3.6),(17.4,1.9)]); lo=np.array([(17.4,1.9),(14.,-1.5),(9.,-4.6),(3.,-6.3),(-3.,-6.6),(-9.,-5.8),(-13.6,-4.6),(-17.,-4.0)])
    L=(up[-1,1]-up[0,1])/(up[-1,0]-up[0,0]); ax=lambda x:up[0,1]+(x-up[0,0])*L
    for c in(up,lo): c[:,0]*=.88; c[:,1]*=.95
    for c in(up,lo): c[:,1]=ax(c[:,0])+(c[:,1]-ax(c[:,0]))*k
    from scipy.interpolate import CubicSpline
    def mk(c): t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]; t/=t[-1]; s=CubicSpline(t,c); return s
    return mk(up),mk(lo)
def eye_targets(P):
    up,lo=eyeopening(P); E=np.array([P['ex'],P['ef'],P['ez']]); R=P['R']; X=B[EYE[1]]; n=28; io=int(np.argmax(X[:,0])); ii=int(np.argmin(X[:,0]-.0)); T={}
    def arc(i,j):                       # columns from i to j going forward
        c=[(i+k)%n for k in range((j-i)%n+1)]; l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(X[c],axis=0),axis=1))]; return c,l/l[-1]
    c1,t1=arc(io,ii); c2,t2=arc(ii,io); upc=(c2,t2) if X[c2,2].mean()>X[c1,2].mean() else (c1,t1); loc=(c1,t1) if upc[0] is c2 else (c2,t2)
    if upc[0][0]!=ii: upc=(upc[0][::-1],1-upc[1][::-1])
    if loc[0][0]!=io: loc=(loc[0][::-1],1-loc[1][::-1])
    pt=np.zeros((n,2)); U=np.zeros(n)
    for c,t in zip(*loc): pt[c]=lo(t); U[c]=-math.sin(math.pi*t)
    for c,t in zip(*upc): pt[c]=up(t); U[c]=math.sin(math.pi*t)
    q=np.roll(pt,-1,0)-np.roll(pt,1,0); nn=np.stack([q[:,1],-q[:,0]],1); nn/=np.linalg.norm(nn,axis=1,keepdims=True); nn*=np.sign((nn*pt).sum(1).mean())
    dU=[0,.15,.7,1.5,2.9,4.3,5.4,7.0,9.0,12.0]; dL=[0,.15,.7,1.5,2.7,4.2,5.8,7.6,9.8,13.0]
    for j,r in enumerate(EYE):
        d=np.where(U>0,dU[j]*(.62+.38*U),dL[j]*(.62-.38*U)); 
        for _ in range(0): pass
        w=pt+nn*d[:,None]; x,z=w[:,0]+E[0],w[:,1]+E[2]; f=Q.front(x,z,P); sp=lambda t:E[1]+np.sqrt(np.maximum((R+t)**2-(w**2).sum(1),(.30*R)**2))
        if j==0: f=np.where(np.hypot(*w.T)<R*.97,sp(.25),f-1.5)
        elif j==1: f=np.minimum(f-.1,np.maximum(sp(1.35),f-1.0))
        f=np.minimum(f,sp(0)+[1.2,2.4,3.4,4.6,6.5,9,12,99,99,99][j])
        if j in(4,5): f=f-np.array([0,0,0,0,.5,1.25])[j]*np.clip(U,0,1)**.7
        if j==6: f=f+.35*np.clip(U,0,1)
        if j==4: f=f-.35*np.clip(-U,0,1)
        for a,p in zip(r,np.stack([x,f,z],1)): T[a]=p
    return T
def mouth_targets(P):
    R4=B[MOUTH[4]]; n=38; T={}; kc=int(np.argmax(R4[:20,0])); fr=np.zeros(n); th=np.zeros(n); xm=R4[kc,0]
    for k in range(20): fr[k]=min(1,R4[k,0]/xm); 
    fr[kc]=1.; pc=math.asin(min(.9,P['mouthW']/50.)); d=[0,.15,.45,1.1,2.2,3.5,4.9,6.4,10.]; ml=P['muzL']; d[-1]+=ml*.4
    for j,r in enumerate(MOUTH):
        ks=np.arange(20); up=ks<=kc; f=fr[:20]; s=np.sqrt(np.clip(1-f**5,0,1)); s[kc]=0; e=np.where(up,1,-1)*s; c=np.sqrt(1-s*s); sc=np.where(up,1.,.92)*(.62+.38*s) if j>2 else np.ones(20)*(.4+.6*s)
        ph0=pc*f; z0=-69.8-ml+P['smile']*f**2*.92-.5*np.cos(f*math.pi*1.0)*0; dd=d[j]*sc; z=z0+dd*e; ph=ph0+dd*c/46.*np.where(f>.5,1,0)
        p=Q.cyl(ph,z,P); u=np.stack([np.sin(ph),np.cos(ph),0*z],1)
        ref=Q.cyl(ph0,z0+3.2*sc*e,P); ins=[3.6,2.0,.75,.1][j] if j<4 else 0.
        if j<4:
            rr=np.minimum(((p-[0,-25,0])*u).sum(1),((ref-[0,-25,0])*u).sum(1)); p=u*(rr-ins)[:,None]+np.stack([0*z,0*z-25,z],1)
        else: p=p+u*(np.array([0,0,0,0,.55,.8,.55,-.1,0])[j]*s)[:,None]
        for k in range(20): T[r[k]]=p[k]; T[int(MIR[r[k]])]=p[k]*[-1,1,1]
        T[r[0]][0]=0; T[r[19]][0]=0
    global SOFT9
    SOFT9=[]
    for k in range(kc-4,kc+5):
        t0,t1=T[MOUTH[6][k]],T[MOUTH[8][k]]; y=t1+(t1-t0)*.95; y=Q.cyl(math.atan2(y[0],y[1]+25),y[2],P)[0]; T[MOUT9[k]]=y; T[int(MIR[MOUT9[k]])]=y*[-1,1,1]; SOFT9+=[MOUT9[k]]
    # round the corner the surface is made ruled, so that neighbouring rings cannot cross
    AX=np.array([0,-25.,0]); 
    for k in range(1,19):
        w=float(np.clip(1.25*(1-s[k]),0,1)) if abs(k-kc)<=4 else 0
        if w<=0: continue
        q=np.array([T[MOUTH[j][k]] for j in range(4,9)])-AX; rr=np.hypot(q[:,0],q[:,1]); t=np.array(d[4:9]); A=np.stack([t,1+0*t],1); fit=lambda x:A@np.linalg.lstsq(A,x,rcond=None)[0]; r2=fit(rr)
        for i,j in enumerate(range(4,9)):
            g=(1-w)*rr[i]+w*r2[i]; y=q[i]*[g/rr[i],g/rr[i],1]+AX; T[MOUTH[j][k]]=y; T[int(MIR[MOUTH[j][k]])]=y*[-1,1,1]
        r0=r2[0]
        for j,ins in((3,.25),(2,.9),(1,2.0),(0,3.4)): y=T[MOUTH[j][k]]-AX; h0=math.hypot(y[0],y[1]); g=(1-w)*h0+w*(r0-ins); y=y*[g/h0,g/h0,1]+AX; T[MOUTH[j][k]]=y; T[int(MIR[MOUTH[j][k]])]=y*[-1,1,1]
    return T
def nose_targets(P):
    T={}; g=P['nose']; cx,cz=9.2+.4*g,-37.; ax,az,ti=5.4+.3*g,2.5+.15*g,math.radians(27); sf=lambda x,z,o=0.:np.array([x,Q.front(x,z,P)[0]+o,z])
    def el(k,s): a=math.radians(-90+30*(k-.3)); x,z=ax*s*math.cos(a),az*s*math.sin(a); return cx+x*math.cos(ti)-z*math.sin(ti),cz+x*math.sin(ti)+z*math.cos(ti)
    for j,(s,o,up) in enumerate(((1.08,-.25,0),(.86,-1.8,.2),(.74,-5.,1.),(.55,-9.,2.2))):
        for k,a in enumerate(NOST[j]): x,z=el(k,s); T[a]=sf(x,z,o)+[0,0,up]
    for a,k in((7119,2.2),(7121,1.2),(7120,.2),(7077,-.9),(7080,3.4),(7081,4.6),(7056,5.7),(7127,6.7),(7044,7.9),(7065,9.2),(7069,10.4),(7073,11.4)): x,z=el(k,1.45 if a not in(7065,7069,7073) else 1.25); T[a]=sf(x,z)
    m={201:-15.5,291:-19.,5134:-23.,294:-27.,5054:-30.2,297:-33.,302:-35.4,307:-37.8,312:-39.8,317:-41.6,343:-43.4,5072:-47.5}
    for a,z in m.items(): T[a]=sf(0,z)
    for a,x,z in((7067,2.4,-35.4),(7063,2.6,-33.),(7070,3.,-37.),(7071,1.7,-37.8),(7075,1.5,-39.9),(7074,3.0,-39.7),(7078,2.9,-41.7),(7104,2.,-43.4),(7103,4.2,-43.),(7057,18.5,-41.5),(7099,18.8,-38.5),(7098,18.3,-34.5),(11710,16.,-31.8),(7097,12.8,-30.6),(7045,9.,-30.8),(7062,5.8,-31.8),(11669,21.,-38.),(11673,21.,-35.5),(7053,20.6,-31.),(11750,21.5,-43.5)): T[a]=sf(x+.4*g*(x>4),z)
    return T
def mid_targets(P):
    T={}; b=P['browz']*.6; h=P['foreH']; m={164:-10.5,5063:-6.5,131:-3.,135:-.2,134:2.5,133:5.,132:7.4,136:9.8,169:12.5,220:16.+b,227:20.+b,234:25.+b,237:31.+b,5320:37.+b,3750:42.+b,244:46.5+b,5192:51.+h}
    lo={5337:-86.4,724:-90.,733:-93.5,5162:-97.,5211:-100.3,5171:-103.2,5225:-105.6}; ml=P['muzL']
    for a,z in m.items(): T[a]=np.array([0,Q.front(0,z,P)[0],z])
    for a,z in lo.items(): T[a]=np.array([0,Q.front(0,z-ml,P)[0],z-ml])
    return T
def rbf(X,Y,Z):
    """biharmonic warp with affine part; displacement of controls X->Y evaluated at Z"""
    D=np.linalg.norm(X[:,None]-X[None],axis=2); n=len(X); A=np.zeros((n+4,n+4)); A[:n,:n]=D-np.eye(n)*.02; A[:n,n]=1; A[:n,n+1:]=X; A[n,:n]=1; A[n+1:,:n]=X.T; b=np.zeros((n+4,3)); b[:n]=Y-X; w=np.linalg.solve(A,b); o=np.zeros_like(Z)
    for i in range(0,len(Z),3000): z=Z[i:i+3000]; o[i:i+3000]=np.linalg.norm(z[:,None]-X[None],axis=2)@w[:n]+w[n]+z@w[n+1:]
    return Z+o
def cran(p,P): q=p.copy(); k=sm(-55,0,q[:,2]); q[:,0]*=1-k*(1-.80*(1+(P['width']-1)*.7)); q[:,1]=np.where(q[:,1]<-45,-45+(q[:,1]+45)*(1-.27*k),q[:,1]); q[:,2]=np.where(q[:,2]>0,q[:,2]*(.70+P['foreH']*.004),q[:,2]); return q
EARC=v(70,-76,-16)
def conform(kind):
    P=Q.params(kind); T={}
    for a,p in{**eye_targets(P),**nose_targets(P)}.items(): T[int(a)]=p; T[int(MIR[a])]=p*[-1,1,1]
    T.update({int(a):p for a,p in mouth_targets(P).items()}); T.update(mid_targets(P))
    for a in T:
        if MIR[a]==a: T[a]=T[a]*[0,1,1]
    ids=np.array(sorted(T)); X=[B[ids]]; Y=[np.array([T[i] for i in ids])]
    c=np.nonzero(HEAD&~INS&(B[:NBV,1]<-48)&(B[:NBV,2]>-52))[0]; c=c[(np.abs(B[c,1]-EARC[1])>30)|(np.abs(B[c,2]-EARC[2])>38)][::5]; c=np.unique(np.r_[c,MIR[c]]); X.append(B[c]); Y.append(cran(B[c],P))
    t=np.array([879,881,882,1013,5368]); X.append(B[t]); Y.append(cran(B[t],P))
    c=np.nonzero(HEAD&(B[:NBV,2]<-135))[0][::6]; c=np.unique(np.r_[c,MIR[c]]); X.append(B[c]); Y.append(B[c])
    X=np.concatenate(X); Y=np.concatenate(Y); _,u=np.unique(X.round(3),axis=0,return_index=True); X,Y=X[u],Y[u]
    near=np.nonzero(B[:,2]>-190)[0]; near=near[np.abs(B[near,0])<110]; V=B.copy(); V[near]=rbf(X,Y,B[near])
    # projection on the target, then relaxation
    s=~INS&HEAD; fz=np.zeros(NBV,bool); fz[ids]=True; kc=int(np.argmax(B[MOUTH[4][:20],0])); soft=[q for k,q in enumerate(MOUTH[8]) if min(abs(k-kc),abs(k-(38-kc)))>3]+SOFT9+[7057,7099,11669,11673,11750,7119,7121,7053,7098]; soft=[i for i in soft if MIR[i]!=i]; fz[soft]=False; fz[MIR[soft]]=False; pw=np.maximum(sm(-88,-50,V[:NBV,1])*sm(-132,-112,V[:NBV,2]),sm(-6,22,V[:NBV,2]))*s; er=np.maximum(np.abs(V[:NBV,1]-EARC[1])/26,np.abs(V[:NBV,2]-EARC[2])/36); pw*=sm(.85,1.35,er); free=np.nonzero((pw>0)&~fz)[0]
    def proj(k=1.,n=3):
        for _ in range(n):
            q=V[free]; g=Q.grad(q,P); V[free]=q-g*(np.clip(Q.sdf(q,P),-6,6)*pw[free]*k)[:,None]
    proj(.6,6); proj(1.,3)
    for it in range(60):
        L=(ADJ@V[:NBV])[free]-V[free]; g=Q.grad(V[free],P); L-=g*(L*g).sum(1)[:,None]*pw[free][:,None]; V[free]+=.45*L*pw[free][:,None]; proj(1.,1)
    proj(1.,3)
    # untangle: faces turned against the target surface are relaxed until they lie right
    hard=np.ones(NBV,bool); hard[np.nonzero(s&(pw>.3))[0]]=False; hard[np.concatenate(MOUTH[:8]+EYE[:4]+[MIR[r] for r in EYE[:4]]+NOST[:1]+[MIR[NOST[0]]])]=True; sf=np.nonzero((~hard[BODY]).any(1)&(~INS[BODY]).all(1))[0]
    for it in range(60):
        q=BODY[sf]; X_=V[q]*FL; fn=np.cross(X_[:,2]-X_[:,0],X_[:,3]-X_[:,1]); g=Q.grad(V[q].mean(1),P)*FL; bad=(fn*g).sum(1)<.12*np.linalg.norm(fn,axis=1); 
        if not bad.any(): break
        m=np.zeros(NBV); m[q[bad].ravel()]=1; m=np.maximum(m,(ADJ@m>0)*.8); m=np.maximum(m,(ADJ@m>0)*.5); m[hard]=0; i=np.nonzero(m)[0]; V[i]+=((ADJ@V[:NBV])[i]-V[i])*(.6*m[i])[:,None]
        y=V[i]; V[i]=y-Q.grad(y,P)*(np.clip(Q.sdf(y,P),-3,3)*pw[i])[:,None]
    ids_=np.unique(BODY[sf][bad]); print(kind,[int(i) for i in ids_ if V[i,2]<-50][:12])
    print(kind,'folded faces left',int(bad.sum()),'after',it)
    # neck and jaw transition: relax the band that is only half projected
    band=np.nonzero(s&(pw<.98)&~fz&(V[:NBV,2]<-60)&(V[:NBV,2]>-150))[0]; bw=(1-pw[band])*sm(-150,-128,V[band,2])*sm(-60,-78,V[band,2])
    for _ in range(12): V[band]+=((ADJ@V[:NBV])[band]-V[band])*(.5*bw)[:,None]
    # ears: larger, higher, rounded point
    for sg in(1,-1):
        c=EARC*[sg,1,1]; q=(B[:NBV]-c)*[sg,1,1]; r=np.sqrt((q[:,1]/21)**2+(q[:,2]/33)**2); on=s&(B[:NBV,0]*sg>48); w=sm(1.25,.95,r)*on; ws=sm(2.6,.9,r)*on; k=P['earS']; hx,hf=62-70,14.; X0=q[:,0]-hx; F0=q[:,1]-hf; t=math.radians(11)
        x=(X0*math.cos(t)+F0*math.sin(t)*sm(0,8,X0))*k*1.05; f=(F0*math.cos(t)-X0*math.sin(t))*k; z=q[:,2]*k*.98+5.*sm(8,30,q[:,2])*np.exp(-((q[:,1]+4)/9)**2)
        D0=np.stack([(x-X0)*sg,f-F0,z-q[:,2]],1); V[:NBV]+=D0*w[:,None]+np.array([0,2.,4.])*ws[:,None]; i=np.nonzero(w>.5)[0]; pr=np.maximum(X0[i],0)
        for _ in range(4): y=V[i]; e=np.minimum(1.2+.5*pr,7.)-Q.sdf(y,P); V[i,0]+=sg*np.maximum(e,0)*(pr>1.5)
        rim=np.nonzero((r>.9)&(r<1.7)&on&(X0<9))[0]
        for _ in range(10): V[rim]+=.5*((ADJ@V[:NBV])[rim]-V[rim])
    # seams: side of the face in front of the ear, and the nape
    x,f,z=B[:NBV].T; r=np.sqrt(((f-EARC[1])/21)**2+((z-EARC[2])/33)**2); a=s&~fz&(V[:NBV,1]<-28)&(V[:NBV,1]>-100)&(z<30)&(z>-125)&(np.abs(x)>25); wa=np.where(a,sm(-28,-42,V[:NBV,1])*(.12+.88*sm(-82,-58,z))*np.where(np.abs(x)>48,sm(1.25,1.6,r),1),0); nb=s&(f<-85)&(z<25)&(z>-100); wa=np.maximum(wa,np.where(nb,sm(-85,-100,f)*sm(25,0,z)*sm(-105,-80,z),0)); i=np.nonzero(wa>0)[0]
    for _ in range(30): V[i]+=((ADJ@V[:NBV])[i]-V[i])*(.5*wa[i])[:,None]
    # keep the socket lining clear of the eyeball, seat the eyeball helpers
    for sg,q in((1,'l'),(-1,'r')):
        E=v(P['ex']*sg,P['ef'],P['ez']); r=V[:NBV]-E; l=np.linalg.norm(r,axis=1); m=(l<P['R']+.3)&HEAD; V[:NBV][m]=E+r[m]/l[m][:,None]*(P['R']+.3); c=(B[EYEH[q]].max(0)+B[EYEH[q]].min(0))/2; V[EYEH[q]]=E+nrm(B[EYEH[q]]-c)*P['R']
        for g in(f'joint-{q}-eye',f'joint-{q}-eye-target'):
            i=np.unique([a[0] for f in GRP[g] for a in f]); V[i]=V[i]-V[i].mean(0)+E+(v(0,P['R']+8,0) if 'target' in g else 0)
    # mouth lining stays well under the skin
    lv={i:0 for i in MOUTH[0]}; fr=list(MOUTH[0])
    for k in range(1,9):
        nx=[b for i in fr for b in NB[i] if b not in lv and INS[b]]; 
        for b in nx: lv[b]=k
        fr=list(set(nx))
    li=np.array([i for i,k in lv.items() if k]); dp=np.array([1.6+1.5*lv[i] for i in li]).clip(0,8.)
    for _ in range(14): y=V[li]; e=np.clip(Q.sdf(y,P)+dp,0,2.5); V[li]=y-Q.grad(y,P)*(e*.7)[:,None]
    V=.5*(V+V[MIR]*[-1,1,1]); return V,P,ids
def mask_groom(V,P):
    """per-vertex bare-skin mask (heart shape) and fur direction in the design frame"""
    X=V[:NBV]; x,f,z=np.abs(X[:,0])/P['width'],X[:,1],X[:,2]; ph=np.degrees(np.arctan2(x,f+45.))          # angle round the head
    # outline: half-angle allowed as a function of height, with a widow's peak in the middle of the forehead
    zz=np.array([-125,-112,-104,-94,-82,-68,-50,-30,-12,4,16,26,34,42,60.]); aa=np.array([0,0,17,29,36,43,50,54,54,52,49,43,31,10,0.]); lim=np.interp(z,zz,aa); top=np.interp(x,[0,7,16,27,40,55],[37,41.5,43.5,40,31,16])+P['foreH']*.6
    d=np.minimum((lim-ph)*1.05,top-z); d=np.minimum(d,z+108+P['muzL']*0); m=sm(-3.,3.,d)*(f>-30); m[INS]=1.
    g=np.zeros((NBV,3)); c=np.array([0,20.,-28.]); r=X-c; r[:,1]*=.25; g=nrm(r); back=sm(10,-60,f)[:,None]; g=nrm(g*(1-back)+back*np.stack([.15*np.sign(X[:,0]),-1+0*x,-.55+0*x],1)); dn=sm(-55,-95,z)[:,None]; g=nrm(g*(1-dn)+dn*np.stack([.12*np.sign(X[:,0]),.05+0*x,-1+0*x],1)); n=mh.normals(V[:NBV]*FL,BODY)*FL; g=nrm(g-n*(g*n).sum(1)[:,None]); return m,g
if __name__=='__main__':
    for kd in (sys.argv[1:] or list(Q.KINDS)):
        if '--force' not in sys.argv: print(kd,'is LOCKED (other agents have baked it); nothing written'); continue
        if kd=='--force': continue
        V,P,ids=conform(kd); m,g=mask_groom(V,P); np.savez_compressed(LIB+kd+'.npz',V=V.astype(np.float32),base=B.astype(np.float32),mask=m.astype(np.float32),groom=(g*FL).astype(np.float32),eye=np.array([P['ex'],P['ef'],P['ez'],P['R']]),fixed=ids); print(kd,'ok')
