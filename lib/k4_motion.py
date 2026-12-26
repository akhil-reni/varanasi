"""whole performance 325..720 solved to the tracked clip points. python3 lib/k4_motion.py -> lib/kumbha4_motion.npz (X [396,36], lags)"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/lib')]
from k4_solve import *; from multiprocessing import get_context
TR=np.load(LIB+'kumbha4_track.npz',allow_pickle=True); NM=[str(n) for n in TR['names']]; STEP=5
def targets(f): p=TR['P'][f-F0]; return {n:p[i] for i,n in enumerate(NM)}
def one(a):
    f,x0,xp,kp,n=a; fs,Pm,F,s=locked(); T=targets(f)
    if xp is not None:      # what the joint limits of the finished rig still move at the raised knee is added to its target
        k=lambda b:P((f-1)/24,points(lift(x0,f/24,b)[0])['kR'])[:2]*4/3
        T['kR']=T['kR']-np.clip(k(True)-k(False),-6,6)
    return solve(f,T,x0,Pm[f-F0],xp=xp,kp=kp,nfev=n)
def spline(K,Y,t):
    from scipy.interpolate import CubicSpline
    return CubicSpline(K,Y,axis=0,bc_type='natural')(t)
def spring(p,hz,ze,fps=24.):
    """damped follower of p [F,3]: returns follower - p"""
    w=6.2832*hz; x=p[0].copy(); v_=(p[1]-p[0])*fps; o=np.zeros_like(p); n=8; h=1/fps/n
    for i in range(1,len(p)):
        for k in range(n): q=p[i-1]+(p[i]-p[i-1])*(k+1)/n; a=w*w*(q-x)-2*ze*w*(v_-(p[i]-p[i-1])*fps); v_=v_+a*h; x=x+v_*h
        o[i]=x-p[i]
    return o
def within(X,top=.984):
    """standing leg never longer than it is: whole figure and stone slide along the line of sight (smooth in time) until hip-ankle is at most top of the leg length"""
    from scipy.ndimage import maximum_filter1d as MX; from cam2 import CAM; fs,Pm,F,s=locked(); J=body().J; h=body(); l=np.linalg.norm; LL=(l(J['l-knee']-J['l-upper-leg'])+l(J['l-ankle']-J['l-knee']))*SC; X=X.copy(); n=len(X); D=np.zeros(n); V_=np.zeros((n,3))
    for it in range(3):
        d=np.zeros(n)
        for i in range(n):
            M,_,_,_=lift(X[i],(F0+i)/24); hp=h.at(M,'upperleg01.L',J['l-upper-leg'])*SC+ORG; an=Pm[i]+eul(0,YAW,0)@geom_()['off']-v(0,0,SINK); r=nrm(hp-CAM[F0+i-1,:3]); V_[i]=r; q=hp-an; b=q@r; c_=q@q-(top*LL)**2
            if c_>0: di=b*b-c_; d[i]=-b+np.sign(b)*np.sqrt(di) if di>0 else -b      # shortest slide along the ray that brings the hip within reach
        if np.abs(d).max()<.02: break
        sg=np.sign(d[np.abs(d).argmax()]); e=smooth(MX(np.maximum(d*sg,0),25)[:,None],7.)[:,0]*sg; X[:,:3]+=(V_*e[:,None])/SC; X[:,30:33]+=V_*e[:,None]; D+=e; print('leg reach: slide along the view up to %.2f m at %d'%(np.abs(e).max(),np.abs(e).argmax()+F0),flush=True)
    for it in range(4):                                             # what the line of sight cannot give: the figure sinks a little toward its foot
        d=np.zeros(n); V_=np.zeros((n,3))
        for i in range(n): M,Sr,c,_=lift(X[i],(F0+i)/24); hp,an,L=plant(M,Sr,c,Pm[i],0.,0.,only=True); q=an-hp; r=l(q); V_[i]=q/r; d[i]=max(0,r-.988*L)
        if d.max()<.01: break
        e=smooth(MX(d,15)[:,None],5.)[:,0]; X[:,:3]+=V_*e[:,None]/SC; X[:,30:33]+=V_*e[:,None]; print('hips sink toward the foot up to %.2f m at %d'%(e.max(),e.argmax()+F0),flush=True)
    return X
if __name__=='__main__':
    import k4_bake as KB,time; t0=time.time(); X0=KB.params()[1]; KFR=[325]+list(range(330,721,STEP))
    with get_context('spawn').Pool(5) as po:
        # coarse keys first, then every 5th frame started from them, then a pass tied to the neighbours
        C=list(range(340,721,20)); xd={640:one((640,X0[640-F0],None,0.,45))}
        for sgn in(1,-1):
            for f in C if sgn>0 else C[::-1]:
                if (f-640)*sgn>0: q=xd[f-20*sgn]; g=q.copy(); m_=TR['P'][f-F0]-TR['P'][f-20*sgn-F0]; d_=X0[f-F0]-X0[f-20*sgn-F0]; g[:3]+=d_[:3]; g[30:33]+=d_[30:33]; xd[f]=one((f,g,g,.10,22))
        xc=[xd[f] for f in C]; print('keys %.0fs'%(time.time()-t0),flush=True); Xg=np.array([np.interp(KFR,C,np.array(xc)[:,j]) for j in range(36)]).T
        Y=np.array(po.map(one,[(f,x,x,.10,16) for f,x in zip(KFR,Xg)],chunksize=1)); print('every %d frames %.0fs'%(STEP,time.time()-t0),flush=True)
        for _ in range(4): Ys=smooth(Y,1.3); Ys[:,1]=smooth(Y,4.)[:,1]; Ys[:,31]+=(Ys[:,1]-Y[:,1])*SC; Y=np.array(po.map(one,[(f,x,x,.45,8) for f,x in zip(KFR,Ys)],chunksize=1))
        Y[:,1]=smooth(Y,2.)[:,1]; print('tied %.0fs'%(time.time()-t0),flush=True)
    Y=smooth(Y,.9); f=np.arange(F0,F1+1); X=spline(np.array(KFR,float),Y,f.astype(float)); t=f/24
    X=within(X)
    XB=X.copy()
    # life on top of the clip's own timing: breath starts in the hips, reaches chest, head and stone 2-4 frames later each; strain tremor far below a pixel
    b=lambda lag:np.sin(6.2832*(t-lag/24)/3.1)+.35*np.sin(6.2832*(t-lag/24)/1.9+1.); X[:,2]+=.10*b(0)/SC; X[:,6]+=.55*b(3); X[:,9]-=.45*b(5); X[:,32]+=.16*b(7); X[:,33]+=.10*b(8); tr=np.sin(t*46.)*.5+np.sin(t*61.+1.)*.3+np.sin(t*77.+2.)*.2; ev=.6+.4*b(2)/1.35; X[:,32]+=.030*tr*ev; X[:,35]+=.02*np.sin(t*53.)*ev
    fs,Pm,F,s=locked(); J=body().J; h=body(); Q=[]
    for i,q in enumerate(f):
        M,Sr,c,_=lift(X[i],q/24); A=lambda b_,x:h.at(M,b_,x)*SC+ORG-Pm[i]; Q.append([(A('upperleg01.L',J['l-upper-leg'])+A('upperleg01.R',J['r-upper-leg']))/2,A('spine01',J['neck']),(A('lowerarm01.L',J['l-elbow'])+A('lowerarm01.R',J['r-elbow']))/2,A('head',J['head']),c-Pm[i],A('foot.R',J['r-ankle'])])
    Q=np.array(Q); L=np.stack([np.clip(spring(Q[:,j],hz,.32)*k,-1.6,1.6) for j,hz,k in((0,.85,1.),(1,.9,1.),(2,1.05,1.),(3,.75,1.3))],1); np.savez(LIB+'kumbha4_motion.npz',X=X,keys=KFR,Y=Y,joints=Q,lag=L); print('done %.0fs'%(time.time()-t0),'cloth swing max m',np.abs(L).max((0,2)).round(2))
