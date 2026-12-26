"""python3 lib/kumbha_bake.py [body cloth hair] : all vertex caches of Kumbhakarna, frames 325..720 (needs scipy, not Blender). Writes lib/kumbha2_*"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys,time,struct; sys.path[:0]=[(LANKA+'/lib')]
from k4_plant import *; from k4_cloth import Cloth; from k4_dress import Dress,NAMES; import skin3_v2 as skin3, vhead_v2 as vhead; from kumbha_kit import pc2,strands
F0,F1=325,720; OUT=__import__('os').environ.get('KUMBHA_OUT',LIB+'kumbha4_')
assert 'kumbha4_' in OUT and 'kumbha2_' not in OUT,'this script may only write kumbha4_ files'
def cubic(K,X,t):
    n=len(K); h=np.diff(K); A=np.zeros((n,n)); b=np.zeros((n,X.shape[1])); A[0,0]=A[-1,-1]=1
    for i in range(1,n-1): A[i,i-1:i+2]=h[i-1],2*(h[i-1]+h[i]),h[i]; b[i]=6*((X[i+1]-X[i])/h[i]-(X[i]-X[i-1])/h[i-1])
    m=np.linalg.solve(A,b); i=np.clip(np.searchsorted(K,t,side='right')-1,0,n-2); u=(t-K[i])[:,None]; w=(K[i+1]-t)[:,None]; H=h[i][:,None]; return m[i]*w**3/(6*H)+m[i+1]*u**3/(6*H)+(X[i]/H-m[i]*H/6)*w+(X[i+1]/H-m[i+1]*H/6)*u
def params():
    D=np.load(DAT+'kumbha_fit2.npz'); f=np.arange(F0,F1+1).astype(float); K,Y=D['KF'].astype(float),D['X']; X=pchip(list(zip(K,Y)),f); X=.35*cubic(K,Y,np.clip(f,K[0],K[-1]))+.65*X; e=f<K[0]; s=(Y[0]-Y[1])/(K[1]-K[0]); X[e]=X[K[0].astype(int)-F0]
    for a,b in((0,3),(30,33)): X[e,a:b]+=(s[a:b]*(np.array([1/SC]*3)*SC if a==0 else 1))[None]*(K[0]-f[e])[:,None]
    k=np.exp(-.5*(np.arange(-12,13)/4.5)**2); k/=k.sum(); X=np.stack([np.convolve(np.pad(X[:,j],12,mode='reflect',reflect_type='odd'),k,'valid') for j in range(36)],1); t=f/24
    # heave: the load sinks and is pushed up again with every breath, and trembles; hands stay on the stone because it is the stone that moves
    hv=np.sin(1.5*t-.6); tr=np.sin(t*41.)*.5+np.sin(t*57.+1.)*.35+np.sin(t*73.+2.)*.25; env=.55+.45*np.sin(1.5*t+.4); X[:,32]+=.55*hv+.045*tr*env; X[:,33]+=.35*np.sin(1.5*t+.9)+.02*tr; X[:,35]+=.30*np.sin(.9*t)+.03*np.sin(t*49.)*env; X[:,2]+=(.18*hv)/SC; X[:,6]+=.6*np.sin(1.5*t-.9); return f,X
def rest_fine(h,S):
    V=S@h.V[:NB]; d=skin3.detail(h,'kumbha',S,grip=1.,muscle=1.); return V,d
def load():
    """0..1 how hard he works, every frame: the stone pushed up against the head, its acceleration, and the breath held under load"""
    z=np.load(LIB+'kumbha4_motion.npz'); J=z['joints']; k=np.exp(-.5*(np.arange(-15,16)/5.)**2); k/=k.sum(); sm_=lambda a:np.convolve(np.pad(a,15,mode='edge'),k,'valid'); h_=sm_(J[:,4,2]-J[:,0,2]); v_=np.gradient(h_); a_=np.gradient(v_); n=lambda a:a/(np.abs(a).max()+1e-9); t=np.arange(F0,F1+1)/24; return np.clip(.55+.28*n(v_)+.15*n(a_)+.10*np.sin(6.2832*t/3.1+1.2),0,1)
def body():
    import k4_body; h=k4_body.body(); S=skin3.subdiv(1); f,X=params(); import k4_face as KF; RO=KF.delta(); d=skin3.detail(h,'kumbha',S,grip=1.,muscle=.25); n=len(d); N_=len(f); from k4_muscle import Flesh; FL=Flesh(h,SC); ld=load(); t0=time.time(); prev=None; B=np.zeros((N_,NB,3),np.float32); W=[];SP=[];SR=[];info=[]; fo=open(OUT+'body.pc2.tmp','wb'); fo.write(struct.pack('<12siiffi',b'POINTCACHE2\0',1,n,float(F0),1.,N_)); import k4_slab as SL
    hand=np.nonzero(sum(h.W[:NB,h.bi[k]] for k in h.names if k.startswith(('wrist','finger','metacarpal')))>.5)[0]; mk=np.zeros(NB); mk[hand]=1; fh=np.nonzero(S@mk>.6)[0]; deep=[]; R=rig()
    fs_,Pm,F_,s_=locked(); X=np.load(LIB+'kumbha4_motion.npz')['X']; drop=np.zeros(len(fs_)); down=0*drop; legs=[]; mf=np.zeros(NB); fL=np.nonzero(h.W[:NB,[h.bi[k] for k in h.names if k.endswith('.L') and k.startswith(('foot','toe'))]].sum(1)>.5)[0]; mf[fL]=1; fine=np.nonzero(S@mf>.6)[0]
    def press(a,j): z=a[j,2]; a[j,2]=np.where(z<0,.03*z,z)                                     # the loaded sole flattens on the ground
    for _ in range(6): M,Sr,c,I=lift(X[0],f[0]/24); w,c,_j=plant(M,Sr,c,Pm[0],0.,0.); w[:,:3,3]-=Pm[0]; skin(w,prev); prev=R.tw      # the twist settles before the first frame
    for i in range(N_):
        M,Sr,c,I=lift(X[i],f[i]/24); w,c,J_=plant(M,Sr,c,Pm[i],drop[i],down[i]); w[:,:3,3]-=Pm[i]; c=c-Pm[i]; legs.append([J_[k] for k in('reach','knee','miss','footR')])          # space of the ground piece
        x=skin(w,prev); prev=R.tw; hd=h.bi['head']; x=x+RO@w[hd][:3,:3].T*(.93+.07*math.sin(1.5*f[i]/24)); press(x,fL); xb,y=FL(x.astype(float),float(ld[i])); press(xb,fL); B[i]=xb; y=y+normals(y,S.F)*(d*SC)[:,None]
        q=(y[fh]-c)@Sr; s=SL.at(q); b=np.nonzero(s<.03)[0]                                                          # skin flattens on the stone
        for _ in range(3):
            if not len(b): break
            g=SL.grad(q[b]); q[b]+=g*(.04-s[b])[:,None]*(s[b]<.03)[:,None]; s[b]=SL.at(q[b])
        y[fh]=q@Sr.T+c; press(y,fine); deep.append(float(s.min())); fo.write(y.astype(np.float32).tobytes()); W.append(w); SP.append(c); SR.append(Sr); info.append([I[q_][k] for q_ in'LR' for k in('reach','twist','flex','dev','miss')])
        if i%60==0: print(int(f[i]),'%.0fs'%(time.time()-t0),flush=True)
    fo.close(); import os; os.replace(OUT+'body.pc2.tmp',OUT+'body.pc2'); np.save(OUT+'base.npy',B); info=np.array(info); np.savez(OUT+'pose.npz',f=f,W=np.array(W),SP=np.array(SP),SR=np.array(SR),info=info,legs=np.array(legs),drop=drop,down=down)
    print('deepest skin in the stone %.3f m'%min(deep),'; reach/twist/flex/dev/miss ranges L',info[:,:5].min(0).round(2),info[:,:5].max(0).round(2),'R',info[:,5:].min(0).round(2),info[:,5:].max(0).round(2))
_C=None
def _setup():
    global _C
    import k4_body; _C=Dress(k4_body.body(),SC); _C.bindto(rig()); _C.lag=np.load(LIB+'kumbha4_motion.npz')['lag']; return _C
def _skin(i):
    """fine skin of frame i, straight from the body cache"""
    h=struct.unpack('<12siiffi',open(OUT+'body.pc2','rb').read(32)); return np.asarray(np.memmap(OUT+'body.pc2','<f4','r',32,(h[5],h[2],3))[i+(1 if h[5]==F1-F0+3 else 0)]).astype(float)
def _one(i):
    C=_C or _setup(); B=np.load(OUT+'base.npy',mmap_mode='r'); return [p[0].astype(np.float32) for p in C.frame(B[i],(F0+i)/24,C.lag[i],_skin(i))]
def _fin(a):
    """after the light smoothing in time: clear the skin again and count what is still below it"""
    i,P_=a; from k4_cloth import Solid
    C=_C or _setup(); B=np.load(OUT+'base.npy',mmap_mode='r'); so=Solid(_skin(i),C.BF); C.last=(so,None); Q=[C.clear(p.astype(float),so,.0025*SC) for p in P_]; Q=[C.cover(C.S[n_],q,so,.003*SC,3) if n_ in('pants','tunic') else q for n_,q in zip(NAMES,Q)]; return [q.astype(np.float32) for q in Q],C.penetration([(q,None) for q in Q])
def cloth():
    from multiprocessing import get_context
    n=F1-F0+1; t0=time.time(); m=len(NAMES)
    with get_context('spawn').Pool(5) as po:
        O=po.map(_one,range(n),chunksize=8); A=[np.array([o[j] for o in O]) for j in range(m)]; print('shapes %.0fs'%(time.time()-t0),flush=True)
        k=np.exp(-.5*(np.arange(-4,5)/1.7)**2); k/=k.sum(); A=[sum(w*a[np.clip(np.arange(n)+d,0,n-1)] for w,d in zip(k,range(-4,5))).astype(np.float32) for a in A]
        sm_=lambda A,s: [sum(w*a[np.clip(np.arange(n)+d,0,n-1)] for w,d in zip(np.exp(-.5*(np.arange(-4,5)/s)**2)/np.exp(-.5*(np.arange(-4,5)/s)**2).sum(),range(-4,5))).astype(np.float32) for a in A]
        for s_ in(1.6,1.2): R_=po.map(_fin,[(i,[a[i] for a in A]) for i in range(n)],chunksize=8); A=sm_([np.array([r[0][j] for r in R_]) for j in range(m)],s_)          # smooth and clear in turns, so pushing out of the skin never pops
        R_=po.map(_fin,[(i,[a[i] for a in A]) for i in range(n)],chunksize=8)
    bad=np.array([[p[0] for p in r[1]] for r in R_]).sum(0); gap=np.array([[p[1] for p in r[1]] for r in R_]).min(0)
    for j,nm in enumerate(NAMES): pc2(OUT+nm+'.pc2',np.array([r[0][j] for r in R_]),F0)
    C=_setup(); np.savez(OUT+'cloth.npz',**{'v_'+n:v for n,v in zip(NAMES,C.restv)},**{'f_'+n:v for n,v in zip(NAMES,C.faces)}); print('cloth %.0fs'%(time.time()-t0),'vertices under the skin, all frames',dict(zip(NAMES,bad.tolist())),'smallest gap m',gap)
def pad():
    """one more frame at each end (324, 721), carried on in a straight line, so that motion blur has clean neighbours; same vertex count in every frame. pc2 files then start at 324 and hold 398 frames"""
    import os; N=F1-F0+1
    for nm in('body',)+tuple(NAMES):
        p=OUT+nm+'.pc2'; h=struct.unpack('<12siiffi',open(p,'rb').read(32)); n=h[2]
        if h[5]==N+2: print(nm,'already padded'); continue
        assert h[5]==N and os.path.getsize(p)==32+N*n*12,(nm,h); A=np.memmap(p,'<f4','r',32,(N,n,3))
        with open(p+'.tmp','wb') as fo:
            fo.write(struct.pack('<12siiffi',h[0],1,n,float(F0-1),1.,N+2)); fo.write((2*A[0]-A[1]).astype('<f4').tobytes())
            for i in range(0,N,40): fo.write(np.asarray(A[i:i+40]).tobytes())
            fo.write((2*A[-1]-A[-2]).astype('<f4').tobytes())
        del A; os.replace(p+'.tmp',p); print(nm,n,'vertices, 398 frames')
    e=lambda a:np.concatenate([2*a[:1]-a[1:2],a,2*a[-1:]-a[-2:-1]])
    def on(R): u,_,w=np.linalg.svd(R); return u@w
    Z=np.load(OUT+'pose.npz'); W=e(Z['W']); k=np.cbrt(np.linalg.det(W[:,:,:3,:3])); W[:,:,:3,:3]=on(W[:,:,:3,:3])*k[...,None,None]; mo=np.load(LIB+'kumbha4_motion.npz'); np.savez(OUT+'pose_pad.npz',f=np.arange(F0-1,F1+2),W=W,SP=e(Z['SP']),SR=on(e(Z['SR'])),lag=e(mo['lag']))
    hold=lambda a:np.concatenate([a[:1],a,a[-1:]])      # like the ground piece in env.py, so the foot cannot slide against it in the blur
    U_=np.load(LIB+'kumbha3_unit.npz'); np.savez(LIB+'kumbha4_unit.npz',**{**{k_:U_[k_] for k_ in U_.files},'frames':np.arange(F0-1,F1+2),'F':hold(U_['F']),'s':hold(U_['s'])}); print('unit 324..721')
if __name__=='__main__':
    for a in sys.argv[1:] or ['body','cloth','pad']: globals()[a]()
