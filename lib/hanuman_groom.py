"""numpy side of fur, mane, tail mesh. Everything is stored relative to a skin triangle or the head bone, so hair follows the skin."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import numpy as np, sys
sys.path[:0]=[(LANKA+'/lib')]
from hanuman_body import *
import hanuman_tail as HT
LIB=(LANKA+'/lib/hanuman_')
def vn(V,F): return normals(V,F)
def tris(F): return np.concatenate([F[:,[0,1,2]],F[:,[0,2,3]]])
def frames(V,Tr): a,b,c=V[Tr[:,0]],V[Tr[:,1]],V[Tr[:,2]]; e=nrm(b-a); n=nrm(np.cross(e,c-a)); return np.stack([e,np.cross(n,e),n],2)       # columns
def noise3(p,seed,f): r=np.random.RandomState(seed); return sum(np.sin(p@(nrm(r.normal(size=(3,3)))*f*(1+.6*k))@np.eye(3)+r.uniform(0,6.28,3))/(1+k) for k in range(3))/1.6
def scatter(V,F,N,dens,seed=0):
    Tr=tris(F); d=dens[Tr].mean(1); ar=.5*np.linalg.norm(np.cross(V[Tr[:,1]]-V[Tr[:,0]],V[Tr[:,2]]-V[Tr[:,0]]),axis=1)*d; rs=np.random.RandomState(seed); t=np.searchsorted(np.cumsum(ar)/ar.sum(),rs.rand(N)).clip(0,len(Tr)-1); a,b=rs.rand(N),rs.rand(N); k=a+b>1; a[k],b[k]=1-a[k],1-b[k]; return Tr[t],a,b,rs
def mix(*A):
    n=sum(len(a['a']) for a in A); p=np.random.RandomState(0).permutation(n); return {k:np.concatenate([a[k] for a in A])[p] for k in A[0]}
def fur(V,F,N,dens,length,groom,K=4,tilt=(38,14),seed=0,jit=.28,tuft=.35,fr=None,clump=0.):
    """V rest verts (metres), per-vertex density, length (m) and groom direction -> dict of arrays"""
    T3,a,b,rs=scatter(V,F,N,dens,seed); w=lambda q:q[T3[:,0]]*(1-a-b).reshape(-1,*[1]*(q.ndim-1))+q[T3[:,1]]*a.reshape(-1,*[1]*(q.ndim-1))+q[T3[:,2]]*b.reshape(-1,*[1]*(q.ndim-1)); p=w(V); L=w(length)*rs.uniform(.55,1.15,N); n=nrm(w(vn(V,F))); g=nrm(w(groom)); nz=noise3(p,seed+1,1.1)*tuft+noise3(p,seed+2,4.)*tuft*.6+rs.normal(size=(N,3))*jit
    g=g+nz; g=nrm(g-n*(g*n).sum(1)[:,None]); R=frames(V,T3); o=np.zeros((N,K,3)); u=np.linspace(0,1,K)
    for k in range(1,K):
        an=np.radians(tilt[0]+(tilt[1]-tilt[0])*u[k-1])*rs.uniform(.7,1.3,N); o[:,k]=o[:,k-1]+(g*np.cos(an)[:,None]+n*np.sin(an)[:,None])*(L*(u[k]-u[k-1]))[:,None]
    if clump:                                       # tips lean toward the nearest of a sparse set of clump centres
        from scipy.spatial import cKDTree
        c=rs.choice(N,max(1,N//9),replace=False); d,i=cKDTree(p[c]).query(p); h_=np.clip(d/(L*.9+1e-6),0,1); to=(p[c][i]-p)*(1-h_)[:,None]
        for k in range(1,K): o[:,k]+=to*(u[k]**1.2*.80*clump)
    hue=np.clip(.5+.5*(noise3(p,seed+7,.21)[:,0]*.8+noise3(p,seed+8,1.3)[:,0]*.35),0,1)
    return dict(hue=hue.astype(np.float32),tri=T3.astype(np.int32),a=a.astype(np.float32),b=b.astype(np.float32),off=np.einsum('nji,nkj->nki',R,o).astype(np.float32),p=p.astype(np.float32),rnd=rs.rand(N).astype(np.float32))
def body_fur(q,r):
    """r: dict from rest.npz. density, length and groom painted by region (rest pose, fractions of height)"""
    V,F=r['V'],r['F']; H=float(r['H']); SC=float(r['SC']); h=human(); J={k:x/H for k,x in h.J.items()}; X=V/H; n=vn(V,F); az=np.abs(X[:,0]); z=X[:,2]; M=X*1.; M[:,0]=az; nk=J['neck'][2]; seg=lambda a,b:(lambda A,B:((M-A)@(B-A)/((B-A)@(B-A)),np.linalg.norm(M-A-np.clip((M-A)@(B-A)/((B-A)@(B-A)),0,1)[:,None]*(B-A),axis=1),nrm(B-A)))(J['l-'+a],J['l-'+b])
    tu,du,au=seg('shoulder','elbow'); tf,df,af=seg('elbow','hand'); tt,dt,at=seg('upper-leg','knee'); ts,ds,as_=seg('knee','ankle'); S=np.where(X[:,0]<0,-1,1)[:,None]*v(1,0,0)+v(0,1,1)
    G=np.tile(v(0,.15,-1),(len(X),1)); L=np.full(len(X),.45); D=np.full(len(X),.035); front=sm(.1,-.5,n[:,1]); patch=.5+.5*np.clip(noise3(X*110,31,.23)[:,0]*.8+noise3(X*110,32,.75)[:,0]*.45,-1,1); soft=lambda q,a=.22:sm(a,.75,q+(patch-.5)*.62)      # irregular borders
    arm=(du<.075)&(tu>-.05)&(az>.105)|(df<.07)&(az>.16); fo=(df<.062)&(tf>-.05)&(az>.18); leg=(z<.0)&(dt<.12)|(z<J['l-knee'][2]+.03)
    G[arm]=(au*S)[arm]; G[fo]=(af*S)[fo]; G[leg]=((at+v(0,.25,0))*S)[leg]; sh=z<J['l-knee'][2]; G[sh]=((as_+v(0,.35,0))*S)[sh]
    inner=sm(.1,.7,n@v(0,-.55,-.3)-n[:,0]*S[:,0]*.5)                                                        # hollow of the elbow and inside of the arm stay thin
    s=np.exp(-((tu-.10)/.36)**2)*(du<.095)*(az>.085); out_=np.clip(n[:,0]*S[:,0]*.8+n[:,2]*.6+n[:,1]*.35,-1,1); shd=s*sm(-.35,.35,out_); D+=soft(shd)*1.; L+=1.05*shd
    upa=((du<.075)&(tu>.25)&(az>.12))*1.; D+=soft(upa*(.62-.35*inner))*.75; L+=.45*upa
    und=sm(.0,.8,-n[:,2]); f_=fo*1.; D+=soft(f_*(1.-.30*inner))*1.1; L+=f_*(.85+1.25*und*sm(1.02,.55,tf)); G+=(f_*und)[:,None]*v(0,0,-.55)                       # long hair hanging under the forearm
    th_=leg*(~sh)*1.; D+=soft(th_*(.60+.30*sm(-.3,.5,n[:,0]*S[:,0])+.15*sm(-.2,.5,n[:,1])))*.80; L+=.42*th_; sn_=sh*1.; D+=soft(sn_*(.80+.2*sm(-.2,.6,n[:,1])))*1.; L+=(.75+.45*sm(-.2,.6,n[:,1]))*sn_
    back=sm(-.1,.45,n[:,1])*(z>.0)*(z<nk)*(~arm); up_=sm(.10,.25,z); D+=soft(back*(.35+.55*up_))*.9; L+=(.35+.45*up_)*back; mid=np.exp(-(X[:,0]/.016)**2)*(z<.10)*(z>.02)*front; D+=.35*mid; L+=.12*mid; che=np.exp(-(((az-.030)/.045)**2+((z-.262)/.035)**2))*front; D+=.10*che*patch
    hw=J['l-hand']; dh=nrm(hw-J['l-elbow']); hd=((M-hw)@dh>-.004)&(az>.2); k=nrm(np.cross(J['l-finger-2-1']-J['l-finger-5-1'],dh)); k=k if k[2]>0 else -k; up=(n*S)@k; D[hd]=(.55*sm(.1,.6,up)*sm(.105,.03,(M-hw)@dh))[hd]; L[hd]=.22; G[hd]=(dh*S)[hd]
    ft=z<J['l-ankle'][2]+.004; D[ft]=(.45*sm(.1,.7,n[:,2])*sm(-.085,-.04,X[:,1]))[ft]; L[ft]=.22; G[ft]=v(0,-1,-.2)
    # face: velvet that follows the head's own groom, bare where the head says so
    e=J['l-eye']; cx=X-(J['head']+v(0,-.01,.0)); D[(z>nk+.03)&((cx*n).sum(1)<.35*np.linalg.norm(cx,axis=1))]=0; hdm=(z>nk+.025); bare=r['mask']; D[hdm]=(.9*np.where(bare>.10,0,1-bare*4))[hdm]; G[hdm]=np.where(np.linalg.norm(r['groom'],axis=1,keepdims=True)>.3,r['groom'],v(0,.4,-1))[hdm]; L[hdm]=(.35+.9*(1-bare)*sm(e[1]-.02,e[1]+.03,X[:,1]+.35*(e[2]-X[:,2])))[hdm]
    D[(z>nk+.03)&((cx*n).sum(1)<.35*np.linalg.norm(cx,axis=1))]=0; cl=np.load(LIB+'cage.npz')['under']; D[cl]=0; L*=.80                                                     # none under the loincloth
    # never seen from this camera: skip
    see=np.zeros(len(V),bool); from hanuman import body_at
    for f in(45,90,130,170,210,250,290,320): P_=body_at(f); N=vn(P_,F); see|=((P_-CAM[f-1,:3])*N).sum(1)<.30*np.linalg.norm(P_-CAM[f-1,:3],axis=1)
    D=np.clip(D,0,1.2)*see; Lm=L.copy()
    U_=fur(V*SC,F,int(900000*q),D,L*.62,G,K=4,tilt=(26,8),seed=3,jit=.20,tuft=.55)                             # undercoat
    C_=fur(V*SC,F,int(420000*q),np.where(D>.10,D,0),L*1.12,G,K=4,tilt=(22,7),seed=4,jit=.05,tuft=.55,clump=1.)      # guard hairs drawn into wet-looking points
    W_=fur(V*SC,F,int(26000*q),D,L*1.5,G,K=4,tilt=(42,30),seed=5,jit=.55,tuft=.4)                              # flyaways
    return mix(U_,C_,W_)
def tail_mesh(n=20):
    X,r=HT.load(); m=X.shape[1]; a=np.linspace(0,2*np.pi,n,endpoint=False); s=np.arange(m); rr=r[:,None]*(1+.05*np.sin(s*.33)[:,None]*np.cos(a)[None]+.04*np.cos(2*a+s[:,None]*.05)+.03*np.sin(s*.9)[:,None]); fr=[]
    for x in X:
        t=nrm(np.gradient(x,axis=0)); u=np.zeros_like(x); c=nrm(np.cross(t[0],v(0,0,1))); u[0]=c
        for i in range(1,m): c=c-t[i]*(c@t[i]); c/=np.sqrt(c@c); u[i]=c
        w=np.cross(t,u); fr.append((x[:,None]+rr[:,:,None]*(np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None])).reshape(-1,3))
    i=np.arange(m-1)[:,None]*n; j=np.arange(n); k=(j+1)%n; F=np.stack([i+j,i+k,i+n+k,i+n+j],-1).reshape(-1,4); s_=np.repeat(s,n); return fr,F,s_
def tail_fur(q):
    d=np.load(LIB+'tailmesh.npz'); V,F,s=d['V'].astype(float),d['F'],d['s']; X,_=HT.load(); g=np.repeat(nrm(np.gradient(X[int(d['f'])],axis=0)),int(d['n']),0); u=(s-(HT.NT-HT.NR))/HT.NR; tf=sm(.80,.90,u); base=sm(60,0,s); L=(.42-.20*sm(60,120,s)*sm(HT.NT-HT.NR,HT.NT-HT.NR-60,s))+.25*base+2.9*tf*(1+.30*sm(.93,1.,u)); D=1+1.8*tf
    A=fur(V,F,int(330000*q),D,L,g,K=4,tilt=(26,8),seed=8,jit=.12,tuft=.16); return A
def _clasp(h,SC):
    """the jewelled hair clasp glinting in the clip behind the head (frame 185), a little nearer than the head"""
    M=np.load(LIB+'bones.npz')['M'][184]; p=M[h.bi['head']][:3,3]*SC; d=np.linalg.norm(p-CAM[184,:3]); return U(184/24,417,111,d-7.5)
WAVE=.60
def mane(q,r):
    """world-space locks built at frame 185 and stored relative to the head bone. wind to screen left"""
    V,F=r['V'],r['F']; H=float(r['H']); SC=float(r['SC']); h=human(); X=V/H; J={k:x/H for k,x in h.J.items()}; from hanuman import body_at; M=np.load(LIB+'bones.npz')['M'][184]; P_=body_at(185); N=vn(P_,F); rs=np.random.RandomState(5); e=J['l-eye']; az=np.abs(X[:,0]); z=X[:,2]; y=X[:,1]
    ear=J['l-eye'][1]+.052; hl=e[2]+.036-.030*sm(.022,.050,az)                                                              # hairline
    sc=((z>hl)&(y<ear)&(r['mask']<.5))|((y>=ear)&(z>J['neck'][2]+.022)); sc&=z>J['neck'][2]+.0; side=(r['mask']<.4)&(az>.030)&(y<ear+.002)&(z<e[2]+.012)&(z>J['mouth'][2]-.03); jaw=(r['mask']<.06)&(z<J['mouth'][2]-.006)&(y<ear-.01)&(z>J['neck'][2]+.004)&(y<J['neck'][1]-.012); 
    cx=X-(J['head']+v(0,-.01,.0)); shell=(cx*vn(V,F)).sum(1)>.35*np.linalg.norm(cx,axis=1); sc&=shell; side&=shell; jaw&=shell          # not the inside of the mouth
    Mh=M[h.bi['head']]; Rh=Mh[:3,:3]; hv=(P_[sc]-0)@Rh; hc=(hv.max(0)+hv.min(0))/2; rd=(hv.max(0)-hv.min(0))/2; hc[2]=hv[:,2].max()-rd[1]*1.02; rd=np.array([rd[0],rd[1],rd[1]*1.02]); back=Rh@v(0,1.,0); top=Rh@v(0,0,1.)
    def out_of_skull(x,k=1.03): q=(x@Rh-hc)/rd; l=np.linalg.norm(q); return x if l>k else (q/l*k*rd+hc)@Rh.T
    out=[]; lock=[]
    def locks(mask,nl,per,L0,L1,flow,spread,lift,curl,rad,grav,seed,npt=26):
        T3,a,b,rs=scatter(P_,F,nl,mask.astype(float)+1e-9,seed); at=lambda q:q[T3[:,0]]*(1-a-b)[:,None]+q[T3[:,1]]*a[:,None]+q[T3[:,2]]*b[:,None]; p=at(P_); n=nrm(at(N)); u=np.linspace(0,1,npt)
        for i in range(nl):
            L=rs.uniform(L0,L1); hh=(p[i,2]-P_[sc,2].min())/(P_[sc,2].max()-P_[sc,2].min()); fl=nrm(flow(hh,n[i],rs)); tb=nrm(back+top*.15-n[i]*((back+top*.15)@n[i])); d=nrm(n[i]*lift+tb*(1.-lift)*1.3+fl*.15); x=[p[i]]; ph=rs.uniform(0,6.28,3); s1=nrm(np.cross(fl,UPV)); s2=np.cross(fl,s1); fq=rs.uniform(1.1,2.2)
            for k in range(1,npt): d=nrm(d+(fl-d)*(.16+.10*u[k])-UPV*grav*u[k]*.12); x.append(x[-1]+(d+s1*curl*math.sin(fq*6.28*u[k]+ph[0])*(.3+u[k])+s2*curl*math.sin(fq*4.9*u[k]+ph[1])*(.3+u[k]))*L/(npt-1)); x[-1]=x[-1] if L1<5 else out_of_skull(x[-1],1.015+.04*(i%5)/4+(.05+.12*max(0,hh-.45)*((i*7)%11)/10.)*sm(0,.22,u[k]))
            x=np.array(x); m=max(2,int(per*rs.uniform(.5,1.5))); R0=rad*rs.uniform(.7,1.5); oo=rs.normal(size=(m,2)); oo/=np.maximum(np.linalg.norm(oo,axis=1,keepdims=True),.75); fly=(rs.rand(m)<.10)*rs.uniform(1.,4.5,m)
            wd=R0*(1.15-.75*u**1.3)[None,:]*(1+fly[:,None]*u[None]); tw=rs.uniform(-2.5,2.5)*u; c_,s_=np.cos(tw),np.sin(tw); o1=(oo[:,:1]*c_-oo[:,1:]*s_)*wd; o2=(oo[:,:1]*s_+oo[:,1:]*c_)*wd; ln=rs.uniform(.72,1.08,m)[:,None]; uu=np.clip(u[None]*ln,0,1.); y_=np.stack([np.interp(uu.ravel(),u,x[:,j]).reshape(m,npt) for j in range(3)],2)
            f1=rs.uniform(0,6.28,(m,1)); wa=rs.uniform(.55,1.25)*WAVE; wl=max(rs.uniform(3.2,6.0),L/4.6); sp=uu*L/wl*6.283; q0=rs.uniform(0,6.28); df=rs.normal(size=(m,1))*.35; am=(wa*sm(.04,.45,uu)*np.clip(L/14.,.15,1.)*min(1.,wl/5.))
            fr=(am*np.sin(sp+q0+df))[:,:,None]*s1+(am*np.cos(sp*.93+q0*1.7+df))[:,:,None]*s2; Y=y_+o1[:,:,None]*s1+o2[:,:,None]*s2+fr; out.append(Y.astype(np.float32)); lock.append(np.full(m,rs.rand()))
    per=lambda n:max(3,int(n*q)) 
    crown=sc&(y>ear-.030)                                                               # skin3 grooms the front; these long locks carry the outline
    locks(crown&(z<hl+.09),620,per(170),15,27,lambda hh,n,r:D(-.92,-.66+.36*hh+r.normal()*.10,.10+r.normal()*.18),0,.50,.080,.44,.6,11)
    locks(crown,420,per(150),13,24,lambda hh,n,r:D(-.90+r.normal()*.08,-.60+r.normal()*.12,r.normal()*.22),0,.6,.080,.42,.6,17)
    locks(sc&(z<e[2]+.045)&(y>ear+.006),330,per(130),7,12,lambda hh,n,r:D(-.86+r.normal()*.08,-.60+r.normal()*.10,r.normal()*.20+.18),0,.55,.075,.40,.7,12)
    locks(crown,300,per(16),8.,18,lambda hh,n,r:D(-.90,-.32+r.normal()*.30,r.normal()*.26),0,.35,.16,.16,.5,13)                 # loose flyaway locks
    # topknot: hair wound round a bun behind the crown
    bc=(hc+rd*v(0,.66,.92))@Rh.T+top*1.25+back*.5; ax=nrm(top*.80+back*.60); e1=nrm(np.cross(ax,back)); e2=np.cross(ax,e1); u=np.linspace(0,1,26)
    for i in range(max(400,int(16000*q))):
        th0=rs.uniform(0,6.28); ph=rs.uniform(-1.25,1.35); turns=rs.uniform(.9,1.7); a_=th0+u*turns*6.28; p_=ph+.35*np.sin(a_*.5+th0)*.6; R_b=2.35*(1+rs.normal()*.035)*(1+.06*np.sin(a_*3+ph*4)); x=bc+(e1*np.cos(a_)[:,None]+e2*np.sin(a_)[:,None])*(np.cos(p_)*R_b)[:,None]+ax*(np.sin(p_)*R_b*.86)[:,None]
        if rs.rand()<.05: x+=nrm(rs.normal(size=3)+ax)*(u**2*rs.uniform(.4,2.2))[:,None]
        out.append(x[None].astype(np.float32)); lock.append(np.array([rs.rand()]))
    np.savez(LIB+'headgear.npz',bun=(bc-Mh[:3,3]*SC)@Rh,ax=ax@Rh,hc=hc,rd=rd,clasp=(U((222-1)/24,397,126,1.)*0+_clasp(h,SC)-Mh[:3,3]*SC)@Rh)
    np.save(LIB+'manelock.npy',np.concatenate(lock).astype(np.float32)); Y=np.concatenate(out); Mh=M[h.bi['head']]; R=Mh[:3,:3]; t=Mh[:3,3]*SC; return ((Y-t)@R).astype(np.float32)
