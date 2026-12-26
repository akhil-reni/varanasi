"""Fits Hanuman's pose to landmarks picked in the clip (960x540 px). python3 lib/hanuman_fit.py -> lib/hanuman_pose.npz"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/v3')]
from mh import *; from cam2 import *
import os
from scipy.optimize import least_squares
import hanuman_body as HB
h=HB.human(); SC=110./h.H; J=h.J; V=h.V[:13380]
mid=np.abs(V[:,0])<.012
def pick(m,k): i=np.nonzero(m)[0]; return V[i[np.argmin(k[i])]]
nose=pick(mid&(V[:,2]>(J['mouth'][2]+J['l-eye'][2])/2)&(V[:,2]<J['l-eye'][2]),V[:,1]); chin=pick(mid&(V[:,2]>J['neck'][2])&(V[:,2]<J['mouth'][2]-.03),V[:,1]-.0*V[:,2]); wz=J['spine-4'][2]
clasp=pick(mid&(np.abs(V[:,2]-wz)<.02),V[:,1]); crotch=pick(mid&(V[:,2]>J['l-knee'][2]),V[:,2]); knee=pick((np.abs(V[:,0]-J['l-knee'][0])<.03)&(np.abs(V[:,2]-J['l-knee'][2]-.02)<.03),V[:,1]); pit=pick(mid&(np.abs(V[:,2]-J['l-clavicle'][2]-.02)<.015),V[:,1])
K=[60,90,120,150,185,222,270,300]
PT={'nose':('head',nose),'chin':('head',chin),'pit':('spine01',pit),'shL':('upperarm01.L',J['l-shoulder']),'elL':('lowerarm01.L',J['l-elbow']),'wrL':('wrist.L',J['l-hand']),'shR':('upperarm01.R',J['r-shoulder']),'elR':('lowerarm01.R',J['r-elbow']),'wrR':('wrist.R',J['r-hand']),'clasp':('spine05',clasp),'crotch':('pelvis.L',crotch),'knL':('lowerleg01.L',knee),'anL':('foot.L',J['l-ankle']),'hpR':('upperleg01.R',J['r-upper-leg']),'knR':('lowerleg01.R',J['r-knee']),'anR':('foot.R',J['r-ankle'])}
OBS={60:dict(knL=(850,92),anL=(672,150),anR=(486,155),knR=(572,75)),
90:dict(clasp=(657,46),knL=(762,195),anL=(603,255),anR=(390,314),knR=(478,215),elL=(700,28)),
120:dict(clasp=(604,168),knL=(726,305),anL=(571,367),anR=(347,438),knR=(425,338),shL=(610,72),elL=(634,133),wrL=(699,125),wrR=(445,85)),
150:dict(hpR=(455,318),clasp=(572,258),knL=(706,400),anL=(551,466),knR=(405,412),shL=(586,152),elL=(626,222),wrL=(686,197),wrR=(357,190),nose=(572,68),chin=(563,108)),
185:dict(hpR=(438,345),clasp=(556,297),knL=(689,420),anL=(542,490),knR=(395,455),shL=(573,196),elL=(622,247),wrL=(687,221),wrR=(298,240),nose=(549,108),chin=(540,144)),
222:dict(hpR=(420,342),clasp=(530,302),knL=(660,402),anL=(521,483),knR=(372,455),shL=(552,200),elL=(614,247),wrL=(671,215),wrR=(266,258),nose=(521,119),chin=(512,150)),
270:dict(hpR=(293,278),clasp=(405,240),knL=(545,328),shL=(447,133),elL=(524,180),wrL=(584,152),wrR=(112,206),knR=(228,400)),
300:dict(clasp=(232,132),knL=(400,250),shL=(296,18),elL=(393,85),wrL=(465,54))}
from hanuman_body import *
def x0(f):
    a=float(sm(120,270,f)); q={}
    q['pos']=(LM['waist']+v(-1,5,-4))/10; q['Rp']=v(8,yp,0)/20; q['Rc']=v(2,yc,2)/20; q['Rh']=v(-2,yh,0)/20; q['clL']=v(6,0)/20; q['clR']=v(6,0)/20
    q['uL']=D(.62,-.55,-.45); q['fL']=lerp(D(.75,.12,-.55),D(.72,.5,-.4),a); q['uR']=D(-.62,-.35,-.6); q['fR']=lerp(D(-.4,-.15,-.8),D(-.8,-.25,-.5),a)
    q['tL']=D(.86,-.46,-.12); q['sL']=D(-.86,-.48,.1); q['tR']=D(-.45,-.8,-.25); q['sR']=D(-.55,-.8,.1); return np.concatenate([q[n] for n in N])
WR=np.concatenate([np.full(d,w) for d,w in zip(DM,[.6,1.6,1.5,1.,4,4,.4,.4,1.5,1.5,1.5,1.5,1.5,1.5])])
WT_=np.concatenate([np.full(d,w) for d,w in zip(DM,[12,14,8,12,8,8,6,6,5,5,10,10,8,8])])
def proj(x,f):
    M=spread(h,h.pose(topose(x,f,SC)),SC); return {k:P((f-1)/24,h.at(M,b,p)*SC)[:2] for k,(b,p) in PT.items()}
if __name__=='__main__':
    X0=np.stack([x0(f) for f in K]); KT=np.array(K,float)
    def res(z):
        X=z.reshape(len(K),NP); r=[]
        for i,f in enumerate(K):
            q=proj(X[i],f); r+=[(q[k]-np.array(c))/4. for k,c in OBS[f].items()]
        r=[np.concatenate(r)]; r.append(((X-X0)*WR).ravel()); r.append((np.diff(X,axis=0)/np.sqrt(np.diff(KT)/35)[:,None]*WT_).ravel()); return np.concatenate(r)
    z=X0.ravel(); from scipy.sparse import lil_matrix
    n0=sum(len(OBS[f])*2 for f in K); m=n0+len(K)*NP+(len(K)-1)*NP; S=lil_matrix((m,len(z)),dtype=int); r=0
    for i,f in enumerate(K): c=len(OBS[f])*2; S[r:r+c,i*NP:(i+1)*NP]=1; r+=c
    for j in range(len(z)): S[r+j,j]=1
    r+=len(z)
    for j in range((len(K)-1)*NP): S[r+j,j]=1; S[r+j,j+NP]=1
    s=least_squares(res,z,jac_sparsity=S,max_nfev=14,loss='soft_l1',f_scale=2.); X=s.x.reshape(len(K),NP)
    for i,f in enumerate(K):
        q=proj(X[i],f); print(f,{k:(q[k]-c).round(0).astype(int).tolist() for k,c in OBS[f].items()})
    for i,n in enumerate(N): print(n,X[[0,3,5,7],OFF[i]:OFF[i+1]].round(2).tolist())
    np.savez((LANKA+'/lib/hanuman_pose.npz'),K=KT,X=X)
    # slide the head to the clip's nose and chin, measured with the head at rest on the neck
    KK=[60,150,185,222,270,300]; O=dict((f,[OBS[f]['nose'],OBS[f]['chin']]) for f in(150,185,222)); O[270]=[(414,44),(405,76)]; off={}
    for f,o_ in O.items():
        q=proj(X[K.index(f)],f); e=(np.array(o_[0])-q['nose'])*.85+(np.array(o_[1])-q['chin'])*.15-np.array([{150:1,185:8,222:9,270:8}[f],{150:3,185:2,222:2,270:0}[f]]); z=P((f-1)/24,h.at(spread(h,h.pose(topose(X[K.index(f)],f,SC)),SC),'head',nose)*SC)[2]; _,rr,_,uu=axes((f-1)/24); off[f]=(rr*e[0]-uu*e[1])*z/FPX; print('head',f,e.round(1),off[f].round(2))
    off[60]=off[150]; off[300]=off[270]; np.savez((LANKA+'/lib/hanuman_headset.npz'),K=np.array(sorted(off),float),D=np.array([off[k] for k in sorted(off)]))
