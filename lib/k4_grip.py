"""solve both hands on the stone (python3 with scipy). Everything in slab space, metres. -> lib/kumbha_grip.npz: wrist rotation + position, finger rotations relative to the wrist"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/lib')]
import numpy as np, math; from k4_body import *; import k4_slab as SL; from rigfix import rot,_p; from scipy.optimize import least_squares
from core import *
SC=115/1.7114
FB=[[f'finger{i}-{k}.' for k in(1,2,3)] for i in range(1,6)]
def rest(h,q):
    l='l-' if q=='L' else 'r-'; sg=1 if q=='L' else -1; J=h.J; W=J[l+'hand']; K0=np.mean([J[l+f'finger-{i}-1'] for i in(2,3,4,5)],0); hd=nrm(K0-W); ac=nrm(J[l+'finger-2-1']-J[l+'finger-5-1']); pn=nrm(np.cross(hd,ac))*-sg; pn=pn if pn[2]<0 else -pn; ac=nrm(ac-hd*(ac@hd)-pn*(ac@pn)); return dict(l=l,sg=sg,W=W,K0=K0,hd=hd,ac=ac,pn=pn)      # ac: toward the thumb side
def fk(h,r,q,Rw,pw,ang,sc=SC):
    """ang [5,4]: abduction, flex1, flex2, flex3 (radians; thumb: spread, oppose, flex2, flex3) -> dict bone -> (R, t) in the target space: x' = R x*sc + t"""
    J=h.J; out={'wrist':(Rw,pw-Rw@r['W']*sc)}
    for i in range(1,6):
        R=Rw; o=J[r['l']+f'finger-{i}-1']; p=Rw@(o-r['W'])*sc+pw; pts=[J[r['l']+f'finger-{i}-{k}'] for k in(1,2,3,4)]
        if i==1: t0=nrm(pts[2]-pts[0]); fx=nrm(np.cross(t0,nrm(r['pn']*.55-r['ac']*.85))); ab=nrm(np.cross(t0,fx))
        else: t0=nrm(pts[3]-pts[0]); fx=nrm(np.cross(t0,r['pn'])); ab=r['pn']
        for k in range(3):
            R=R@(rot(ab,ang[i-1][0]) if k==0 else np.eye(3))@rot(fx,ang[i-1][k+1]); out[FB[i-1][k]]=(R,p-R@pts[k]*sc)
            if k<2: p=p+R@(pts[k+1]-pts[k])*sc
    return out
def skinhand(h,q,B,ix,sc=SC):
    X=np.zeros((len(ix),3)); w0=1.
    W=h.W[ix]; tot=np.zeros(len(ix)); V=h.V[ix]*sc
    for n,(R,t) in B.items():
        if n=='wrist': continue
        w=W[:,h.bi[n+q]]; X+=w[:,None]*(V@R.T+t); tot+=w
    R,t=B['wrist']; X+=(1-tot)[:,None]*(V@R.T+t); return X
def solve(h,q,verbose=True):
    r=rest(h,q); bi=h.bi; V=h.V[:NB]; N=normals(V,BODY); W=h.W[:NB]; sg=r['sg']; n=SL.BN[q]; c=SL.BP[q]
    pn=-n; hd=nrm(v(-n[2]*sg*1.,0,abs(n[0]))); hd=nrm(hd-pn*(hd@pn)); hd=nrm(hd*math.cos(.60)+v(0,1,0)*math.sin(.60)); Rw0=align(r['hd'],r['pn'],hd,pn)
    wr=W[:,[bi[k+'.'+q] for k in('wrist','metacarpal1','metacarpal2','metacarpal3','metacarpal4')]].sum(1); rel=(V-r['W']); along=rel@r['hd']; Lp=np.linalg.norm(r['K0']-r['W']); palm=(wr>.8)&(N@r['pn']>.6)&(along>.12*Lp)
    across=rel@r['ac']; heel=palm&(along<.5*Lp); pads=palm&(along>.72*Lp); a0=np.median(across[palm]); G=[np.nonzero(m)[0] for m in(heel&(across>a0),heel&(across<=a0),pads&(across>a0),pads&(across<=a0))]; print(q,'palm %.1f m'%(Lp*SC),[len(g) for g in G])
    edge=c+hd*3.6; edge[1]=SL.HY[q]; p0=edge-Rw0@(r['K0']-r['W'])*SC-pn*2.0
    def pose(x): Rw=Rw0@rot(r['ac'],x[3])@rot(r['hd'],x[4]); return Rw,p0+x[:3]
    def res(x):
        Rw,pw=pose(x); o=[]
        for g in G: d=SL.at((V[g]-r['W'])@Rw.T*SC+pw); o.append((np.sort(d)[:4].mean()+.12)*2.)
        k=Rw@(r['K0']-r['W'])*SC+pw; return np.array(o+[(k-edge)@hd*.3,(k[1]-SL.HY[q])*.5,x[3]*3,x[4]*3])
    s=min((least_squares(res,np.r_[SL.BN[q]*o+hd*b,0,0],diff_step=1e-3,x_scale=[1,1,1,.1,.1]) for o in(.3,1.2,2.4) for b in(0.,1.)),key=lambda s:s.cost); Rw,pw=pose(s.x); print(' palm residual',res(s.x).round(2))
    ang=np.zeros((5,4)); seg=[[np.nonzero(W[:,bi[b+q]]>.55)[0] for b in FB[i]] for i in range(5)]
    LO=np.radians([[-35,-30,-10,-10]]+[[-7,-12,46,16]]*4); HI=np.radians([[40,60,60,70]]+[[7,42,96,66]]*4); ST=np.radians([[10,10,15,20]]+[[0,10,72,34]]*4)
    for i in range(5):
        def rf(a):
            A=ang.copy(); A[i]=a; B=fk(h,r,q,Rw,pw,A); o=[]
            for k in range(3): R,t=B[FB[i][k]]; X=V[seg[i][k]]*SC@R.T+t; d=np.sort(SL.at(X)); m=d[:3].mean(); w=(1.6,2.6,3.6)[k]; o.append(w*(m+.10) if m<-.10 or k>0 else .5*m); 
            tip=X[np.argsort(-((V[seg[i][2]]-h.J[r['l']+f'finger-{i+1}-3'])@nrm(h.J[r['l']+f'finger-{i+1}-4']-h.J[r['l']+f'finger-{i+1}-3'])))[:6]]; o.append(1.2*(SL.at(tip).min()+.10))
            fan=(0,.05,.0,-.05,-.10)[i]*(-sg); return np.array(o+list((a-ST[i])*([.9,.25,.25,.3] if i==0 else [.9,1.8,2.0,1.4]))+[ (a[0]-fan)*3. if i else 0.,(max(0,a[3]-.75*a[2]))*2.,(a[2]-np.radians(68))*(1. if i else 0.)])
        best=None
        for s0,f1 in((.8,0),(1.,0),(1.2,0),(.6,12),(1.,25),(1.3,15)):
            x0=np.clip(ST[i]*s0+np.radians([0,f1 if i else 0,0,0]),LO[i]+.01,HI[i]-.01); s=least_squares(rf,x0,bounds=(LO[i],HI[i]),diff_step=1e-3)
            if best is None or s.cost<best.cost: best=s
        ang[i]=best.x; print('  finger',i+1,'angles',np.degrees(best.x).round(),'gap prox/mid/tip (m)',(rf(best.x)[:3]/[1.6,2.6,3.6]-.10).round(2))
    return dict(R=Rw,p=pw,ang=ang)
if __name__=='__main__':
    h=body(); O={}
    for q in'LR':
        g=solve(h,q); r=rest(h,q); B=fk(h,r,q,np.eye(3),np.zeros(3),g['ang'],1.); O[q+'R']=g['R']; O[q+'p']=g['p']; O[q+'ang']=g['ang']; O[q+'F']=np.array([[B[b][0] for b in f] for f in FB])
    np.savez(SL.LIB+'kumbha4_grip.npz',SC=SC,**O)
    from kumbha_view import *
    S=np.load(SL.LIB+'kumbha4_slab.npz'); SV,SQ=S['V'].astype(float),S['Q']; rows=[]
    for q in'LR':
        r=rest(h,q); sg=r['sg']; ix=np.nonzero((h.V[:NB]-r['W'])@r['hd']>-.09)[0]; ix=ix[h.V[ix,0]*sg>.35]; mp=-np.ones(NB,int); mp[ix]=np.arange(len(ix)); F=mp[BODY]; F=F[(F>=0).all(1)]; B=fk(h,r,q,O[q+'R'],O[q+'p'],O[q+'ang']); X=skinhand(h,q,B,ix); ok=(np.abs(SV[SQ[:,0],0]-sg*30)<16); print(q,'deepest vertex %.2f m'%SL.at(X).min()); c=X.mean(0)
        rows.append([panel([(X,F,SK),(SV,SQ[ok],ST)],a,e,c,16,620,600) for a,e in((0,0),(180,0),(90*sg,0),(35*sg,-35))])
    grid(rows,sys.argv[1])
