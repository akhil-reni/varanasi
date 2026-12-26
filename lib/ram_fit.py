"""Ram's archer lunge solved from pixel landmarks; one pose for all frames, camera residual absorbed by a small per-frame offset. system python3 (scipy). -> lib/ram_fit.npz"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/v3'),(LANKA+'/v2'),(LANKA+'/src')]
from mh import *; from cam2 import P
from scipy.optimize import least_squares
KF=[600,640,665,690,700,706,710,714,718]; N_=len(KF); X_=None
L=dict(top=[(496.5,142),(480,151.5),(465,155),(453,148.5),(443,143.5)]+[X_]*4,
 hL=[(504,147),(490.5,157),(476.5,162),(470,160),(462,155.5),(458.9,162.4),(456.4,165.8),(453.8,169.8),(451.5,174)],
 hip=[(498,152),(481.5,165),(467,171),(455,172),(446.5,168)]+[X_]*4,
 kL=[(501.5,155),(489,168),(476,176),(467.5,179.5),(459.5,180.5),(455.5,188),(453.0,193),(450,198.5),(447,205)],
 aL=[(500.5,161),(486,178),(472.5,189),(463.5,197),(454,201)]+[X_]*4,
 kR=[(495.5,157),(478.5,173),(462,183),(449.5,187),(440.5,186)]+[X_]*4,
 aR=[(494,161),(475.5,179),(457,190),(444.5,196),(435,199)]+[X_]*4,
 bt=[X_,(489,151)and X_,(468,147),(460,141),(451.5,132.5),(446.3,135.7),(442.8,138.5),(439.2,141.5),(436.7,144.7)])
h=ram(); J=h.J; SC=1.70/h.H; A=nrm(v(.565,.815,.02)); C=nrm(v(A[1],-A[0],0)); FL=h.V[:13380,2].min()
def tang(d,a): d=nrm(np.array(d,float)); u=nrm(np.cross(d,v(.13,.31,.94))); w=np.cross(d,u); return nrm(d+u*a[0]+w*a[1])
PRI=dict(tL=nrm(A*.75-v(0,0,.62)),sL=nrm(-A*.10-v(0,0,1)),tR=nrm(-A*.42+C*.15-v(0,0,.85)),sR=nrm(-A*.62-v(0,0,.75)))
YA=math.degrees(math.atan2(A[0],-A[1]))
def unpack(x):
    p=dict(pos=x[:3],Rp=eul(*x[3:6]),Rc=eul(*x[6:9]),Rh=eul(4,YA-14,0),clavL=(4,4),clavR=(6,-10)); d={k:tang(PRI[k],x[9+2*i:11+2*i]) for i,k in enumerate(PRI)}
    p['armL']=(A,nrm(A+C*.04),A,C,.8,0.); p['armR']=(nrm(-A*.72+C*.55+v(0,0,.12)),nrm(A-C*.35),A,-C,.6,0.); yf=eul(0,YA-6,0); yr=eul(0,YA-62,0); p['legL']=(d['tL'],d['sL'],yf,0); p['legR']=(d['tR'],d['sR'],yr@Rx(math.radians(14)),-10); return p
def pts(p):
    M=h.pose(p); K=lambda l:np.mean([J[l+f'finger-{i}-1'] for i in(2,3,4,5)],0); B=h.V[:13380]; top=B[B[:,2].argmax()]+v(0,.03,.03); g=lambda b,x:h.at(M,b,x)*SC
    return dict(top=g('head',top),hL=g('wrist.L',K('l-')),hip=(g('upperleg01.L',J['l-upper-leg'])+g('upperleg01.R',J['r-upper-leg']))/2,kL=g('lowerleg01.L',J['l-knee']),aL=g('foot.L',J['l-ankle']),kR=g('lowerleg01.R',J['r-knee']),aR=g('foot.R',J['r-ankle'])),M
import cam2; CF=np.zeros((720,3)) if getattr(cam2,'CAMFIX',False) else np.load((LANKA+'/lib/camfix_candidate.npy'))     # position fix is solved separately (lib/ram_camfix.py) and fixed here
PC=lambda f,p:P((f-1)/24,np.asarray(p)-CF[f-1])
BT=v(0,0,.63)-A*.27                                                                                # drawn bow tip from the grip
def res(x):
    p=unpack(x); r,_=pts(p); o=x[17:20]; r['bt']=r['hL']+BT; out=[]
    for k in L:
        for i,f in enumerate(KF):
            if L[k][i] is not None: out+=list((PC(f,r[k]+o)[:2]-np.array(L[k][i]))*(1.3 if k in('top','kL','hL') else 1.)*min(1.,.5+i*.12))
    return np.array(out+list((x[3:6]-[10,YA-30,8])*.22)+list((x[6:9]-[26,YA-60,16])*.22)+list(x[9:17]*2.5)+[(o[1]-.5)*3])
if __name__=='__main__':
    x=np.zeros(20); x[3:6]=10,YA-30,8; x[6:9]=26,YA-60,16; x[17:20]=0,.5,63.7; sc=np.r_[[.02]*3,[10]*6,[.2]*8,[.1]*3]
    R=lambda y:res(np.r_[x[:3],y])
    def J_(y): f0=R(y); return np.stack([(R(y+np.eye(17)[k]*sc[3:][k]*1e-3)-f0)/(sc[3:][k]*1e-3) for k in range(17)],1)
    r=least_squares(R,x[3:],jac=J_,x_scale=sc[3:],max_nfev=60); X=np.r_[x[:3],r.x]; q,M=pts(unpack(X)); o=X[17:20]; q['bt']=q['hL']+BT
    print('cost',r.cost.round(1),'Rp',X[3:6].round(1),'Rc',X[6:9].round(1),'org',o.round(2))
    for k in L: print(k,(q[k]+o).round(2),[(PC(f,q[k]+o)[:2]-np.array(L[k][i])).round(1).tolist() if L[k][i] is not None else '-' for i,f in enumerate(KF)])
    np.savez((LANKA+'/lib/ram_fit.npz'),X=X,SC=SC)
