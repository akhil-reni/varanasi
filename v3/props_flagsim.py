"""Storm flag cloth: small-step XPBD in numpy (no Blender needed). python3.13 props_flagsim.py variant outdir
A 3.1 x 1.55 m pennant plus two spear-tip ribbons in a gusty wind along -X. All wind terms repeat every LOOP frames, and variants share the same gust curve,
so flags placed with props.wind_phase() answer the same gusts. Result: [LOOP, nverts, 3] float32, seam cross-faded over 40 frames."""
import numpy as np, sys, math, time
FN,FM,FL,FH,LOOP=105,31,3.1,1.55,240; RN,RM,RL,RW=46,3,1.35,.075; FPS=24.
def grid():
    u=np.linspace(0,1,FN)[:,None]; w=np.linspace(-.5,.5,FM)[None]; X=FL*u*np.ones((1,FM)); Y=FH*w*(1-.955*u); P=[np.stack([-X-.05,0*X,6.0+Y],-1).reshape(-1,3)]; U=[np.stack([X,Y,0*X],-1).reshape(-1,3)]
    f=lambda n,m,o:(lambda i:np.stack([i,i+1,i+m+1,i+m],1)+o)((np.arange(n-1)[:,None]*m+np.arange(m-1)).ravel()); F=[f(FN,FM,0)]; o=FN*FM
    for k in(0,1):
        s=np.linspace(0,1,RN)[:,None]; t=np.linspace(-.5,.5,RM)[None]; l=RL*(1. if k==0 else .78); P.append(np.stack([-.055-s*l*np.ones((1,RM)),(k-.5)*.03+0*s*t,6.70+.05*k+RW*t*(1-.35*s)],-1).reshape(-1,3)); U.append(np.stack([s*l*np.ones((1,RM)),RW*t*np.ones((RN,1)),np.full((RN,RM),1.+k)],-1).reshape(-1,3)); F.append(f(RN,RM,o)); o+=RN*RM
    return np.concatenate(P),np.concatenate(F),np.concatenate(U)
def gust(ph):
    """ph 0..1 over the loop: storm speed factor with two lulls and hard refills, same for every variant"""
    w=2*math.pi*ph; g=1.+.16*math.sin(w*2+.4)+.12*math.sin(w*5+1.9)+.07*math.sin(w*9+.3)
    for c,d,wd in((.30,.80,.045),(.74,.68,.050)): x=(ph-c+.5)%1-.5; g*=1-d*math.exp(-(x/wd)**2)*(1. if x<0 else 1.); g*=1+.38*math.exp(-((x-.095)/.030)**2)
    return g
def sim(var,sub=26,verbose=True):
    P,F,U=grid(); n=len(P); r=np.random.RandomState(100+var); nf=FN*FM
    batches=[]                                                                 # vertex-disjoint constraint sets
    def add(a,b,comp): a,b=np.asarray(a).ravel(),np.asarray(b).ravel(); batches.append((a,b,np.linalg.norm(P[a]-P[b],axis=1),comp))
    for n0,N,M in((0,FN,FM),(nf,RN,RM),(nf+RN*RM,RN,RM)):
        I=n0+np.arange(N)[:,None]*M+np.arange(M)
        for s in(0,1): add(I[s:-1:2],I[s+1::2],1e-7) if (len(I[s:-1:2])==len(I[s+1::2])) else add(I[s:-1:2][:len(I[s+1::2])],I[s+1::2],1e-7)
        for s in(0,1): a,b=I[:,s:-1:2],I[:,s+1::2]; m=min(a.shape[1],b.shape[1]); add(a[:,:m],b[:,:m],3e-7)
        for s in(0,1):
            a,b=I[s:-1:2],I[s+1::2]; m=min(len(a),len(b)); a,b=a[:m],b[:m]; add(a[:,:-1],b[:,1:],4e-5); add(a[:,1:],b[:,:-1],4e-5)
        for s in range(4): a,b=I[s:-2:4],I[s+2::4]; m=min(len(a),len(b)); add(a[:m],b[:m],2.2e-3)                       # bending along the fly
        for s in range(4):
            if M>4: a,b=I[:,s:-2:4],I[:,s+2::4]; m=min(a.shape[1],b.shape[1]); add(a[:,:m],b[:,:m],2.6e-3)
    m=np.zeros(n); A=np.linalg.norm(np.cross(P[F[:,2]]-P[F[:,0]],P[F[:,3]]-P[F[:,1]]),axis=1)/2
    for k in range(4): np.add.at(m,F[:,k],A/4)
    m*=.17; m=np.maximum(m,m[m>0].min()); w=1/m; rib=np.arange(n)>=nf
    pin=np.zeros(n,bool); pin[[int(round(k)) for k in np.linspace(0,FM-1,7)]]=True; pin[nf:nf+RM]=True; pin[nf+RN*RM:nf+RN*RM+RM]=True; w[pin]=0; edge=np.arange(FM); soft=edge[~pin[edge]]
    bt=[(a,b,l,c,(w[a]+w[b])) for a,b,l,c in batches]; bt=[(a[q>0],b[q>0],l[q>0],c,q[q>0]) for a,b,l,c,q in bt]
    dt=1/FPS/sub; U0=11.6*(1.,1.1,.95,1.06,.9,1.14)[var%6]; yaw=math.radians((0,4,-4,7,-7,2)[var%6]); D=np.array([-math.cos(yaw),math.sin(yaw),0.]); side=np.array([-D[1],D[0],0.]); X=P.copy(); X[:,1]+=.03*np.sin(X[:,0]*5+var); V=np.zeros_like(X); T=LOOP/FPS
    wav=[(int(round(T*4.6/lam)),lam,a,r.uniform(0,6.28),r.uniform(-2.6,2.6)) for lam,a in((1.35,4.6),(1.02,3.4),(1.80,2.6),(.60,1.8),(2.9,1.6))]        # whole cycles per loop
    slow=[(k,r.uniform(.25,.6)/math.sqrt(k),r.uniform(0,6.28)) for k in(1,2,3,5,7)]; fly=np.where(rib,1.2,np.clip(U[:,0]/FL,0,1)); near=None; out=[]; warm=LOOP; rest=P.copy(); far=None; t0=time.time(); tot=warm+LOOP+40; cl=np.arange(0,nf,2); tr=X[cl]; far=np.linalg.norm(P[cl][:,None]-P[cl][None],axis=2)>.09
    for f in range(tot):
        for s in range(sub):
            t=(f+s/sub)/FPS; ph=(t/T)%1.; g=gust(ph); Uw=U0*g; c_lat=0.
            for k,lam,a,p0,kz in wav: c_lat=c_lat+a*np.sin(2*math.pi*(k*ph+X[:,0]/lam)+p0+kz*(X[:,2]-6.))           # travels toward the fly edge (-X)
            env=(.45+.75*fly)*(1+.35*math.sin(2*math.pi*3*ph+var)); sway=sum(a*math.sin(2*math.pi*k*ph+q) for k,a,q in slow)*1.1; up=1.1*math.sin(2*math.pi*4*ph+var*1.3)+.9*np.sin(2*math.pi*(6*ph+X[:,0]/2.2)+var)+.55
            W=D*Uw+side*((c_lat*env*(.45+.55*g)+sway)[:,None]); W[:,2]+=up*g
            a_,b_=X[F[:,2]]-X[F[:,0]],X[F[:,3]]-X[F[:,1]]; Nn=np.cross(a_,b_); ar=np.linalg.norm(Nn,axis=1)+1e-12; Nn/=ar[:,None]; ar=ar/2; vr=(W-V)[F].mean(1); vn=(vr*Nn).sum(1); sp=np.linalg.norm(vr,axis=1); q=.6*1.25*ar
            Fc=Nn*(q*1.35*vn*np.maximum(np.abs(vn),.35*sp))[:,None]+(vr-Nn*vn[:,None])*(q*.042*sp)[:,None]; Ff=np.zeros_like(X)                          # pressure + skin drag
            for k in range(4):
                for d in range(3): Ff[:,d]+=np.bincount(F[:,k],Fc[:,d]/4,n)
            acc=Ff*w[:,None]; acc[:,2]-=9.81*(~pin); al=np.linalg.norm(acc,axis=1); acc*=np.minimum(1,1500/np.maximum(al,1e-9))[:,None]; V+=acc*dt; V*=1-.35*dt; Q=X+V*dt
            for a,b,l,comp,ws in bt:
                d=Q[a]-Q[b]; L=np.sqrt((d*d).sum(1))+1e-12; C=L-l
                if comp>1e-3: C=np.minimum(C,0.)                               # bending struts only resist folding up
                lam=(-C/(ws+comp/m.mean()*.0+comp/(dt*dt)))/L; d*=lam[:,None]; Q[a]+=d*w[a][:,None]; Q[b]-=d*w[b][:,None]
            r2=np.hypot(Q[:,0],Q[:,1]); hit=(r2<.047)&(~pin); Q[hit,:2]*=(.047/np.maximum(r2[hit],1e-6))[:,None]                                    # pole
            if s%9==4:                                                         # self contact
                Y=Q[cl].astype(np.float32); sq=(Y*Y).sum(1); d2=sq[:,None]+sq[None]-2*Y@Y.T; i,j=np.nonzero((d2<.040**2)&far); k=i<j; i,j=i[k],j[k]
                if len(i): d=Q[cl[i]]-Q[cl[j]]; L=np.sqrt((d*d).sum(1))+1e-9; d*=((.040-L)/L*.25)[:,None]; np.add.at(Q,cl[i],d); np.add.at(Q,cl[j],-d); Q[pin]=X[pin]
            V=(Q-X)/dt; sv=np.linalg.norm(V,axis=1); V*=np.minimum(1,15/np.maximum(sv,1e-9))[:,None]; X=Q
        if f>=warm: out.append(X.astype(np.float32).copy())
        if verbose and f%60==0: print(var,f,f'{time.time()-t0:.0f}s tip',X[(FN-1)*FM+FM//2].round(2),'stretch',round(float(np.linalg.norm(np.diff(X[:nf].reshape(FN,FM,3)[:,FM//2],axis=0),axis=1).sum()/FL),3),flush=True)
    S_=np.array(out); A_=S_[:LOOP].copy(); k=40
    for j in range(k): x=(j+.5)/k; x=x*x*(3-2*x); A_[j]=x*S_[j]+(1-x)*S_[LOOP+j]
    return A_
def stats(A):
    f=A[:,:FN*FM].reshape(len(A),FN,FM,3); tip=-f[:,-1,:,0].mean(1)/FL; cov=(f[...,0].max((1,2))-f[...,0].min((1,2)))/FL; c=f[:,:,FM//2]; y=c[:,:,1]-np.linspace(0,1,FN)*c[:,-1:,1]; z=(np.diff(np.sign(np.diff(y[:,4:-2],axis=1)),axis=1)!=0).sum(1)
    return dict(tip_mean=tip.mean(),tip_min=tip.min(),cover_mean=cov.mean(),cover_min=cov.min(),waves=(z/2).mean(),droop=(c[:,-1,2]-6).min(),step=np.abs(np.diff(A,axis=0)).max(),seam=np.abs(A[0]-A[-1]).max())
if __name__=='__main__':
    v_=int(sys.argv[1]); A=sim(v_,int(sys.argv[3]) if len(sys.argv)>3 else 26); np.save(f'{sys.argv[2]}/storm{v_}.npy',A); print('STORM',v_,{k:round(float(x),2) for k,x in stats(A).items()})
