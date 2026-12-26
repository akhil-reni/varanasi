"""Kumbhakarna's lift: 36 numbers per key -> bone matrices with both hands fixed on the stone.  python3 lib/k4_lift.py fit  -> lib/kumbha_fit2.npz"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/lib')]
import numpy as np, math; from k4_body import *; from core import *; from cam2 import P,U,axes; import rigfix; from rigfix import rot,split,rvec,quat,soft
LIB=(LANKA+'/lib/'); DAT=LIB; G=np.load(DAT+'kumbha4_grip.npz'); SC=float(G['SC']); ORG=v(28,607,24); RAD=math.pi/180; SLX,SLZ=64.5,20.5; DEP=(41.,25.)
FB=[[f'finger{i}-{k}.' for k in(1,2,3)] for i in range(1,6)]; _R=None
def rig():
    global _R
    if _R is None:
        _R=rigfix.Rig(body()); V=body().V[:NB]; J=body().J; near=np.zeros(NB)
        for l in('l-','r-'): near=np.maximum(near,np.exp(-((V-J[l+'elbow'])**2).sum(1)/(2*.055**2)))
        _R.m=_R.m*(1-.72*np.clip(1.3*near,0,1))[:,None]; _R.fd=[x for x in _R.fd if x[0]!='elbow']                 # an elbow is a corner, not a bend in a hose
    return _R
def tang(d,a): d=nrm(np.array(d,float)); u=nrm(np.cross(d,v(.13,.99,.05))); w=np.cross(d,u); return nrm(d+u*a[0]+w*a[1])
PRI=dict(uL=(.95,-.25,.05),fL=(.02,-.12,1),uR=(-.8,-.25,.5),fR=(.15,-.12,1),tL=(.22,-.10,-.95),sL=(.18,.15,-.95),tR=(-.35,-.72,-.62),sR=(.35,.42,-.85))
def _foot(Rs,J,want):
    """wanted world attitude of the hanging foot, kept inside the ankle's free range about the shin, so that the rig has no reason to swivel the knee"""
    import rigfix_v11 as RF; s0=nrm(J['r-ankle']-J['r-knee'])
    Sh=Rs@_basis0(s0).T; t,S=RF.split(Sh.T@want,s0); r=RF.rvec(S)/RAD; r=v(np.clip(r[0],-18,32),np.clip(r[1],-14,14),r[2])*RAD; n=np.linalg.norm(r); t=np.clip(t/RAD,-28,28)*RAD
    return Sh@(RF.rot(r/n,n) if n>1e-6 else np.eye(3))@RF.rot(s0,t)
def _basis0(s0):
    x=v(1,0,0); x=nrm(x-s0*(x@s0)); return np.stack([x,np.cross(-s0,x),-s0],1)
def lift(x,t=0.,final=True,shake=0.):
    """-> M (model units), slab rotation, slab centre (m), info"""
    R_=rig(); h=R_.h; J=h.J; bi=h.bi; br=math.sin(t*1.5); d={k:tang(PRI[k],x[14+2*j:16+2*j]) for j,k in enumerate(PRI)}; b=1. if final else 0.
    Rp,Rc,Rh=eul(*x[3:6]),eul(x[6]-.8*br*b,x[7],x[8]),eul(x[9]+(.8*math.sin(t*1.1)-.5*br)*b,x[10]+1.5*b*math.sin(t*.7),x[11]); S=eul(*x[33:36]); c=x[30:33]
    p=dict(pos=x[:3],Rp=Rp,Rc=Rc,Rh=Rh,clavL=(x[12]+1.2*br*b,-4),clavR=(x[13]+1.2*br*b,-4),jaw=(16+1.8*br+.5*math.sin(t*9.)) if final else 9)
    for q,sg in(('L',1),('R',-1)): p['arm'+q]=(d['u'+q],v(0,0,1),v(0,0,1),v(-sg,0,0),0.,0.)
    ty=-d['sL']; p['legL']=(d['tL'],d['sL'],eul(0,8,0),0); p['kneeL']=nrm(v(.30,-1,.0)); sR=d['sR']; tR=d['tR']; kn=nrm(tR-sR); xR=nrm(np.cross(tR,kn)); xR=xR if xR[0]>0 else -xR; Rs=np.stack([xR,np.cross(-sR,xR),-sR],1); p['legR']=(tR,sR,_foot(Rs,h.J,eul(40,-7,0)),4)
    if final: M,_=R_.pose(dict(p),clav=0.)
    else: M=h.pose(p)
    R=M[:,:3,:3].copy(); info={}
    for q,l,sg in(('L','l-',1),('R','r-',-1)):
        S0,E0,H0=J[l+'shoulder'],J[l+'elbow'],J[l+'hand']; l1,l2=np.linalg.norm(E0-S0),np.linalg.norm(H0-E0); Rcl=R[bi['clavicle.'+q]]; w=(c+S@G[q+'p']-ORG)/SC; Rw=S@G[q+'R']; u=d['u'+q]; R[bi['shoulder01.'+q]]=Rcl@Ry(-sg*12*RAD); M1=R_.fk(R,np.array(p['pos'],float)); s=h.at(M1,'upperarm01.'+q,S0)
        ax=nrm(w-s); L=np.linalg.norm(w-s)/(l1+l2); po=nrm(u-ax*(u@ax)); e,w2=two_bone(s,w,l1,l2,po); u_,f_=nrm(e-s),nrm(w2-e); hn=nrm(np.cross(po,ax)); u0,f0=nrm(E0-S0),nrm(H0-E0); hn0=nrm(np.cross(u0,v(0,-1,0))); Ru=align(u0,hn0,u_,hn); Rf=align(f0,hn0,f_,hn)
        for n in(1,2): R[bi[f'upperarm0{n}.'+q]],R[bi[f'lowerarm0{n}.'+q]]=Ru,Rf
        R[bi['wrist.'+q]]=Rw
        for k in(1,2,3,4): R[bi[f'metacarpal{k}.'+q]]=Rw
        for i in range(5):
            for k in range(3): R[bi[FB[i][k]+q]]=Rw@G[q+'F'][i,k]
        Pq=R[bi['shoulder01.'+q]]; hum=split((rigfix.minrot(Pq@u0,u_)@Pq).T@Ru,u0)[0]/RAD; K0,hd0,pn0=R_._hand0(l,sg); t_,Sw=split(Rf.T@Rw,f0); r=rvec(Sw)/RAD; info[q]=dict(hum=hum,reach=L,twist=t_/RAD,flex=r@nrm(np.cross(hd0,pn0)),dev=r@pn0,el=math.degrees(math.acos(-(Rc.T@u_)[2])),w=w,miss=np.linalg.norm(w2-w)*SC)
    M=R_.fk(R,np.array(p['pos'],float)); return M,S,c,info
_K={}
def skin(W,prev=None):
    """rigfix skin plus what only this lift needs: the fold under the raised arm, the neck and the loaded wrist are relaxed (smoothing without shrinking)"""
    R=rig(); X=R.deform(W,prev=prev); h=R.h; J=h.J; V=h.V[:NB]
    if 'm' not in _K:
        _tw()
        g=lambda c,r:np.exp(-((V-c)**2).sum(1)/(2*r*r)); m=np.zeros(NB); hd=np.clip(h.W[:NB,h.bi['head']]*2.,0,1); hd=np.maximum(hd,np.clip(h.W[:NB,h.bi['jaw']]*4,0,1))
        for l,sg in(('l-',1),('r-',-1)): S0,E0,H0=J[l+'shoulder'],J[l+'elbow'],J[l+'hand']; m=np.maximum.reduce([m,1.6*g(S0*.72+E0*.28+v(0,.02,-.05),.060),.8*g(S0+v(-sg*.05,.02,-.10),.055),1.3*g(v(sg*.075,.015,J['neck'][2]+.015),.035),.9*g(H0,.022)])
        N0=normals(V,BODY); un=np.zeros(NB)
        for l,sg in(('l-',1),('r-',-1)): S0,E0=J[l+'shoulder'],J[l+'elbow']; dn=nrm(v(-sg*.62,0,-.78)); un=np.maximum(un,(1.7*g(S0*.66+E0*.34+dn*.05,.070)+1.0*g(S0+v(-sg*.045,.02,-.12),.055))*np.clip(N0@dn*1.6+.45,0,1))
        _K['u']=R.lap(np.clip(un,0,1)[:,None],5)
        _K['m']=R.lap((np.clip(m,0,1)*(1-hd))[:,None],4)
    X0=X
    for _ in range(16): X=X+_K['m']*.5*(R.avg(X)-X)
    for _ in range(40): X=X+_K['u']*.6*(R.avg(X)-X)
    return X
def _tw():
    for g in rig().G:
        if g['nm']=='upperarm':
            J=body().J; l='l-' if g['q']=='L' else 'r-'; L=np.linalg.norm(J[l+'elbow']-J[l+'shoulder']); u=np.clip(((body().V[g['ix']]-g['A'])@g['ax']/L-.22)/.80,0,1); g['f']=.5*u+.5*u*u*(3-2*u)          # the shoulder cap and armpit stay with the trunk
def world(M): A=np.tile(np.eye(4),(len(M),1,1)); A[:,:3,:3]=M[:,:3,:3]*SC; A[:,:3,3]=M[:,:3,3]*SC+ORG; return A
def landmarks():
    import types,inspect; src=open(LIB+'kumbha_fit.py').read(); a=src.index('KF=['); b=src.index("WT_="); g={'np':np}; exec(src[a:b],g); o=np.argsort(g['KF']); [g['L'].__setitem__(k,[(x+a,y+b) for x,y in g['L'][k]]) for k,(a,b) in dict(eR=(-2.8,1.5),eL=(3.,2.),wa=(-3.,-3.),hp=(-2.5,0.),kR=(-2.5,0.),tR=(1.5,0.),fL=(-1.,0.)).items()]; return np.array(g['KF'])[o],{k:np.array(z,float)[o] for k,z in g['L'].items()}
def slabc(s):
    R=eul(s[3],s[4],s[5]); c=[]
    for sx,dy in((-1,DEP[0]),(1,DEP[1])):
        for y in(-.5,.5):
            for z in(-SLZ/2-1.1,SLZ/2+1.5): c.append(R@v(sx*SLX/2,y*dy,z)+s[:3])
    return np.array(c)
WT_=dict(eR=1.,eL=1.,top=.7,sR=.3,sL=.3,wa=.7,hp=1.2,kR=1.,kL=.8,tR=1.,fL=1.)
def pts(M):
    h=body(); J=h.J; A=lambda b,x:h.at(M,b,x)*SC+ORG; tp=h.V[:NB]; tp=tp[tp[:,2].argmax()]+v(0,.01,.012); return dict(eL=A('lowerarm01.L',J['l-elbow']),eR=A('lowerarm01.R',J['r-elbow']),top=A('head',tp),sL=A('upperarm01.L',J['l-shoulder']),sR=A('upperarm01.R',J['r-shoulder']),wa=A('spine04',J['spine-3']),hp=(A('upperleg01.L',J['l-upper-leg'])+A('upperleg01.R',J['r-upper-leg']))/2,kL=A('lowerleg01.L',J['l-knee']),kR=A('lowerleg01.R',J['r-knee']),fL=A('foot.L',np.array([J['l-ankle'][0],J['l-ankle'][1],h.V[:NB,2].min()])),tR=A('toe1-1.R',J['r-toe-1-3']))
def fit():
    from scipy.optimize import least_squares
    KF,L=landmarks(); old=np.load(LIB+'kumbha_fit.npz'); X0=old['X'].copy(); assert (old['KF']==KF).all(); X0[:,9]=np.clip(X0[:,9],0,30); X0[:,12:14]=15; X=X0*0; wt=dict(WT_); sc=np.concatenate([[.05]*3,[10]*11,[.2]*16,[3]*3,[10]*3])
    def res(x,i,xp,k):
        t=(KF[i]-1)/24; M,S,c,I=lift(x,t,False); r=pts(M); out=[]
        for n,w in wt.items():
            if KF[i]<460 and n in('fL','kL','sL','wa'): w*=.3
            out+=list((P(t,r[n])[:2]-L[n][i])*w)
        q=P(t,slabc(x[30:36]))[:,:2]; l,r_=q[:4],q[4:]; ax=nrm(L['TR'][i]-L['TL'][i]); n=np.array([-ax[1],ax[0]])
        for e,(a,b) in((l,('TL','BL')),(r_,('TR','BR'))): d=e@n; out+=[d.min()-L[a][i]@n,d.max()-L[b][i]@n]
        out+=[(l@ax).min()-min(L['TL'][i]@ax,L['BL'][i]@ax),(r_@ax).max()-max(L['TR'][i]@ax,L['BR'][i]@ax)]
        for j in I.values(): ex=lambda z,a,b:max(0,z-b)+max(0,a-z); out+=[60*max(0,j['reach']-.95),.25*ex(j['flex'],-48,40),.3*ex(j['dev'],-20,16),.12*ex(j['twist'],-75,75),.30*ex(j['hum'],-92,92)]
        out+=list(x[3:6]*.12)+[(x[6]-17)*.25,x[7]*.12,x[8]*.12]+[(x[9]-16)*.40,x[10]*.12,x[11]*.12]+list((x[12:14]-15)*.25)+list(x[14:22]*1.)+list(x[22:30]*1.8)+[x[34]*.6,(x[31]-(ORG[1]+x[1]*SC-6))*.10,x[1]*SC*.03,(x[33]-14)*.05]
        return np.array(out+list((x-xp)*k))
    order=[600,560,520,480,440,400,380,360,345,640,665,690,715,720]; PV=dict(zip(order[1:],order[:-1])); PV[640]=600; kI={int(k):i for i,k in enumerate(KF)}
    for o in order:
        i=kI[o]; first=o not in PV; xp=X0[i] if first else X[kI[PV[o]]]; k=np.concatenate([[1.]*3,[.03]*9,[.05]*2,[.5]*8,[.8]*8,[.02]*3,[.03]*3])*(0 if first else 1.); st=X0[i] if first else xp+(X0[i]-X0[kI[PV[o]]])*np.r_[np.ones(3),np.zeros(27),np.ones(3),np.zeros(3)]
        f=lambda x:res(x,i,xp,k); jac=lambda x:np.stack([(f(x+np.eye(36)[a]*sc[a]*1e-3)-f0(x))/(sc[a]*1e-3) for a in range(36)],1); cache={}
        def f0(x):
            z=x.tobytes()
            if z not in cache: cache.clear(); cache[z]=f(x)
            return cache[z]
        s=least_squares(f,st,jac=jac,max_nfev=25,x_scale=sc); X[i]=s.x; t=(o-1)/24; M,S,c,I=lift(s.x,t,False); r=pts(M); print(o,'cost %.0f'%s.cost,{n:(P(t,r[n])[:2]-L[n][i]).round(1).tolist() for n in WT_},'\n   root',(s.x[:3]*SC).round(1),'Rp',s.x[3:6].round(),'Rc',s.x[6:9].round(),'Rh',s.x[9:12].round(),'cl',s.x[12:14].round(),'slab',s.x[30:].round(),{q:{a:round(float(b),2) for a,b in j.items() if a!='w'} for q,j in I.items()},flush=True)
        np.savez(DAT+'kumbha_fit2.npz',X=X,KF=KF,SC=SC,ORG=ORG)
def refine(rounds=3):
    """small pattern search on the outline itself (overlap with the traced masks), frames with a mask; the correction is spread to the other keys"""
    import kumbha_mask as KM; from k4_cloth import Cloth; from k4_check import sil,hairblob
    D=dict(np.load(DAT+'kumbha_fit2.npz')); X=D['X'].copy(); KF=D['KF']; S_=np.load(DAT+'kumbha4_slab.npz'); SV=S_['V'].astype(float); Q=S_['Q']; CC=Cloth(body(),SC); import k4_slab as SL; HD=np.nonzero((body().W[:NB,body().bi['head']]>.8)&(body().V[:NB,2]>body().J['l-eye'][2]+.03))[0]; fr=sorted(KM.MASK); dX=np.zeros((len(fr),36)); idx=[0,2,30,32,33,35,8,14,15,18,19,22,23,24,25,26,27,28,29,6,5]; st0=dict(zip(idx,[.022,.022,1.3,1.3,3,1.2,2.5]+[.08]*4+[.05]*8+[3,2.5]))
    for n,f in enumerate(fr):
        i=int(np.nonzero(KF==f)[0][0]); x=X[i].copy(); t=(f-1)/24; K=2; a=KM.clip(f)[::2,::2]; o=KM.BOX[f]; lim=lambda I:sum(max(0,j['reach']-.97)*4+max(0,abs(j['flex'])-54)*.01+max(0,abs(j['dev'])-32)*.008+max(0,abs(j['hum'])-100)*.008+max(0,abs(j['twist'])-105)*.004 for j in I.values())
        def score(x):
            M,Sr,c,I=lift(x,t); W=world(M); Xb=skin(W); C=Xb[CC.ix]; nn=normals(Xb,BODY)[CC.ix]; C=CC.M@(C+CC.cr[:,None]*v(0,0,-.04)*SC); C=C+nrm(CC.M@nn)*(CC.off*SC)[:,None]; b=sil(t,[(Xb,BODY),(SV@Sr.T+c,Q),(C,CC.F)]+hairblob(W),o,KM.SZ,K); b[int((KM.FOOT[f]-o[1])*K):]=False; hd=Xb[HD][::5]; gap=float(SL.at((hd-c)@Sr).min()); return KM.iou(a,b)-lim(I)-.02*max(0,3.6-gap)-.0004*(((x-X[i])[3:30]/np.array([st0.get(k,1) for k in range(3,30)]))**2).sum()
        st=dict(st0); s=score(x); s0=s
        for _ in range(rounds):
            for k,s_ in((('both',0),(1.5,)),(('both',2),(1.5,)),(('deep',1),(14.,))):
                for sg in(1,-1):
                    y=x.copy(); d=sg*s_[0]; y[k[1]]+=d/SC; y[30+k[1]]+=d; z=score(y)+0.
                    if z>s: x,s=y,z; break
            for k in idx:
                for sg in(1,-1):
                    y=x.copy(); y[k]+=sg*st[k]
                    if k in(0,2): y[30 if k==0 else 32]+=0
                    z=score(y)
                    if z>s: x,s=y,z; break
                else: st[k]*=.5
        dX[n]=x-X[i]; M,Sr,c,I=lift(x,t); print('refine',f,'%.3f -> %.3f'%(s0,s),'head to stone %.1f m'%SL.at((skin(world(M))[HD]-c)@Sr).min(),{q:{k:round(float(j[k]),2) for k in('hum','reach','twist','flex','dev')} for q,j in I.items()},flush=True)
    for i,f in enumerate(KF): X[i]+=np.array([np.interp(f,fr,dX[:,j]) for j in range(36)])
    np.savez(DAT+'kumbha_fit2.npz',**{**D,'X':X})
def sheet(out,frames,X=None,cloth=None):
    from kumbha_view import panel,grid,SK,ST; from kumbha_kit import split as _s; S_=np.load(DAT+'kumbha4_slab.npz'); D=np.load(DAT+'kumbha_fit2.npz'); rows=[]
    for f in frames:
        i=int(np.nonzero(D['KF']==f)[0][0]); M,S,c,I=lift(D['X'][i],(f-1)/24); Xb=skin(world(M)); SV=S_['V'][:].astype(float)@S.T+c; al=np.concatenate([Xb,SV]); ce=(al.min(0)+al.max(0))/2; s=700/np.ptp(al[:,2]); rows.append([panel([(Xb,BODY,SK),(SV,S_['Q'],ST)],a,0,ce,s,470,740,'%d az %d'%(f,a)) for a in(0,180,90,-90)])
    grid(rows,out)
if __name__=='__main__':
    if sys.argv[1]=='fit': fit()
    elif sys.argv[1]=='refine': refine(int(sys.argv[2]))
    else: sheet(sys.argv[1],[int(a) for a in sys.argv[2].split(',')])
