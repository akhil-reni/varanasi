"""pose from points read in the clip. solve(f, targets, x0, Pm) -> 36 numbers of k4_lift; targets in px at 1280x720: joint centres sR eR wR sL eL wL top hp kR fR(ball of the raised foot) aR(its ankle), slab corners TL TR BR BL"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/lib')]
from k4_plant import *; from scipy.optimize import least_squares
W8=dict(sR=.6,sL=.8,eR=1.4,eL=1.4,wR=.35,wL=.35,top=1.9,hp=.8,kR=1.1,fR=.45,aR=1.,wa=1.3); SCL=np.concatenate([[.05]*3,[10]*11,[.2]*16,[3]*3,[10]*3]); S=4/3.
def points(M):
    h=body(); J=h.J; A=lambda b,x:h.at(M,b,x)*SC+ORG; tp=h.V[:NB]; tp=tp[tp[:,2].argmax()]+v(0,.01,.012)
    return dict(sL=A('upperarm01.L',J['l-shoulder']),sR=A('upperarm01.R',J['r-shoulder']),eL=A('lowerarm01.L',J['l-elbow']),eR=A('lowerarm01.R',J['r-elbow']),wL=A('wrist.L',J['l-hand']),wR=A('wrist.R',J['r-hand']),top=A('head',tp),wa=A('spine04',J['spine-3']),hp=(A('upperleg01.L',J['l-upper-leg'])+A('upperleg01.R',J['r-upper-leg']))/2,kR=A('lowerleg01.R',J['r-knee']),aR=A('foot.R',J['r-ankle']),fR=A('foot.R',J['r-toe-3-1']))
def solve(f,T,x0,pm,xp=None,kp=0.,nfev=30,verbose=False):
    t=(f-1)/24; h=body(); J=h.J; l=np.linalg.norm; LL=(l(J['l-knee']-J['l-upper-leg'])+l(J['l-ankle']-J['l-knee'])); ank=(pm+eul(0,YAW,0)@geom_()['off']-v(0,0,SINK)-ORG)/SC; T={k:np.asarray(p,float)/S for k,p in T.items()}; HD=h.V[:NB][(h.W[:NB,h.bi['head']]>.8)&(h.V[:NB,2]>J['l-eye'][2]+.03)][::25]
    import k4_slab as SL
    def res(x):
        M,Sr,c,I=lift(x,t,False); r=points(M); o=[]
        for k,p in T.items():
            if k in W8: d_=(P(t,r[k])[:2]-p)*W8[k]; o+=[d_[0]] if k=='wa' else list(d_)
        q=P(t,slabc(x[30:36]))[:,:2]; a,b=q[:4],q[4:]; ax=nrm(T['TR']-T['TL']); n=np.array([-ax[1],ax[0]])
        for e,(u,w) in((a,('TL','BL')),(b,('TR','BR'))): d=e@n; o+=[1.6*(d.min()-T[u]@n),1.6*(d.max()-T[w]@n)]
        o+=[1.7*((a@ax).min()-min(T['TL']@ax,T['BL']@ax)),1.7*((b@ax).max()-max(T['TR']@ax,T['BR']@ax))]
        for j in I.values(): ex=lambda z,a,b:max(0,z-b)+max(0,a-z); o+=[60*max(0,j['reach']-.975),.22*ex(j['flex'],-50,42),.25*ex(j['dev'],-24,22),.10*ex(j['twist'],-80,80),.25*ex(j['hum'],-92,92)]
        hl=h.at(M,'upperleg01.L',J['l-upper-leg']); o.append(150*max(0,l(ank-hl)/LL-.982))
        o+=list(x[3:6]*.12)+[(x[6]+8)*.20,x[7]*.45,x[8]*.12]+[(x[9]-18)*.25,x[10]*.25,x[11]*.10]+list((x[12:14]-16)*.16)+list(x[14:22]*.5)+list(x[22:30]*.8)+[x[34]*1.,(x[31]-(ORG[1]+x[1]*SC-6))*.16,(x[33]-14)*.04,(x[1]-x0[1])*4.]
        gp=[float(np.linalg.norm(0))]; hw=(h.at(M,'head',v(0,0,0))[None]+HD@M[h.bi['head']][:3,:3].T)*SC+ORG; dd=((hw-c)@Sr)[:,2]; o.append(1.*max(0,1.6-(-SLZ/2-dd.max())))
        if xp is not None: o+=list((x-xp)/SCL*kp)
        return np.array(o)
    def jac(x): f0=res(x); return np.stack([(res(x+np.eye(36)[a]*SCL[a]*1e-3)-f0)/(SCL[a]*1e-3) for a in range(36)],1)
    r=least_squares(res,x0,jac=jac,max_nfev=nfev,x_scale=SCL)
    if verbose:
        M,Sr,c,I=lift(r.x,t,False); q=points(M); print(f,'cost %.0f'%r.cost,{k:((P(t,q[k])[:2]-T[k])*S).round(1).tolist() for k in T if k in W8},'\n    ',{a:{b:round(float(z),2) for b,z in j.items() if b in('reach','flex','dev','twist','hum','el')} for a,j in I.items()},'clav',r.x[12:14].round(),'chest',r.x[6:9].round(),flush=True)
    return r.x
