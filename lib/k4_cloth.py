"""Kumbhakarna's wrapped cloth, built on the finished skin of each frame: continuous dhoti (pelvis + both thighs, one surface), broad waist sash, hanging front fold. Pushed out of the body every frame.
C=Cloth(h); C.frame(X13380,t) -> list of (vertices, faces) in the order pants, sash, panel; C.penetration(...) counts vertices below the skin"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/lib')]
import numpy as np, math; from k4_body import *; from kumbha_kit import sub,subdivide,fbm; from scipy.spatial import cKDTree; from scipy import sparse
def nbr(F,n):
    E=edgesof(F); A=sparse.coo_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(n,n)).tocsr(); return sparse.diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1))@A
def submat(F,n,lv=1):
    M=sparse.identity(n,format='csr')
    for _ in range(lv):
        m=M.shape[0]; tri=F[:,2]==F[:,3]; E=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]]]),1); U=np.unique(E,axis=0); q=len(U); S=sparse.vstack([sparse.identity(m),sparse.coo_matrix((np.full(2*q,.5),(np.tile(np.arange(q),2),U.T.ravel())),(q,m)),sparse.coo_matrix((np.full(4*len(F),.25),(np.tile(np.arange(len(F)),4),F.T.ravel())),(len(F),m))]).tocsr(); _,F=subdivide(np.zeros((m,3)),F,None,1); M=S@M
    return M,F
def ridge(x): return (1-np.abs(np.sin(x)))**1.4*2-.7
class Solid:
    """nearest-surface tests against a quad mesh"""
    def __init__(s,X,F): s.X,s.F=X,F; s.N=normals(X,F); s.T=cKDTree(X)
    def depth(s,P,k=4): d,i=s.T.query(P,k=k); w=1/(d+1e-3)**2; w/=w.sum(1,keepdims=True); n=nrm((s.N[i]*w[:,:,None]).sum(1)); h=(((P[:,None]-s.X[i])*s.N[i]).sum(2)*w).sum(1); return h,n
class Cloth:
    def __init__(s,h,SC):
        s.h=h; s.SC=SC; V=h.V[:NB]; J=h.J; pz=J['pelvis'][2]; c=V[BODY].mean(1); lg=sum(h.W[:NB,h.bi[n]] for n in h.names if n.startswith(('upperleg','pelvis','root','spine05','spine04','lowerleg01')))[BODY].mean(1); s.top=pz+.085
        q=lambda P:np.stack([(P-J[l+'upper-leg'])@nrm(J[l+'knee']-J[l+'upper-leg'])/np.linalg.norm(J[l+'knee']-J[l+'upper-leg']) for l in('l-','r-')],1); tk=np.where(c[:,0]>0,q(c)[:,0],q(c)[:,1]); F=BODY[(c[:,2]<s.top)&(tk<.985)&(lg>.55)]; s.ix,F=sub(F); s.M,s.F=submat(F,len(s.ix),2); s.A0=nbr(F,len(s.ix)); s.A=nbr(s.F,s.M.shape[0]); s.Fb=F
        R=V[s.ix]; Q=s.M@R; sd=np.where(Q[:,0]>0,1,-1); hp=np.stack([np.where(Q[:,0]>0,J['l-upper-leg'][k],J['r-upper-leg'][k]) for k in range(3)],1); s.t=np.where(Q[:,0]>0,q(Q)[:,0],q(Q)[:,1]); a=np.arctan2((Q-hp)[:,0]*sd,-(Q-hp)[:,1]); s.rest=Q; t=s.t; z0=np.clip((s.top-Q[:,2])/(s.top-pz+.02),0,1)      # a: 0 front, +90 deg outside
        fb=lambda f,sd_:fbm(Q,sd_,3,f)
        swag=ridge(3.14159*(3.7*t+.85*np.cos(a-.9)+.30*sd*np.sin(1.7*a)+.75*fb(2.2,1)))*sm(-.05,.25,t)*(1-sm(.88,1.05,t)); hang=ridge(5.5*a+2.2*t+1.2*fb(2.5,2))*(.35+.65*sm(.2,.8,t)); gath=np.sin(21*a+3*fb(3.,3)+5*t)*(sm(.78,1.01,t)+.6*sm(.35,.05,z0*0+t)*sm(.9,.4,z0)); fine=ridge(9*a+14*t+2.5*fb(4.,4))*.5+fb(14.,5)*.5
        s.fold=.0062*swag*(.55+.75*np.clip(.5+fb(2.6,8),0,1))+.0042*hang+.0030*gath+.0016*fine; prof=.011+.0185*sm(.02,.50,t)*(1-sm(.66,1.02,t))+.003*np.clip(np.sin(a),0,1)*sm(.05,.5,t)*(1-sm(.6,.95,t)); s.off=prof
        e=np.concatenate([s.F[:,[0,1]],s.F[:,[1,2]],s.F[:,[2,3]],s.F[:,[3,0]]]); e=e[e[:,0]!=e[:,1]]; u_,ct=np.unique(np.sort(e,1),axis=0,return_counts=True); be=u_[ct==1]; nv=len(Q); L_=sparse.coo_matrix((np.ones(2*len(be)),(np.r_[be[:,0],be[:,1]],np.r_[be[:,1],be[:,0]])),(nv,nv)).tocsr(); dg=np.asarray(L_.sum(1)).ravel(); s.hv=np.nonzero((dg>0)&(t>.6))[0]; s.HL=(sparse.diags(1/np.maximum(dg,1))@L_)[s.hv]      # the hem as a closed line
        s.cr=np.exp(-(R[:,0]/.075)**4)*sm(pz-.01,pz-.07,R[:,2]); s.crf=s.M@s.cr; s.hem=sm(.88,.98,t); s.bm,s.BF=submat(BODY,NB,1); tr=h.W[:NB,[h.bi[n] for n in h.names if n.startswith(('wrist','finger','metacarpal','lowerarm','upperarm','head','jaw','eye','tongue','neck','foot','toe'))]].sum(1)<.3; s.keep=np.nonzero(np.concatenate([tr,np.zeros(s.bm.shape[0]-NB,bool)]) | (np.arange(s.bm.shape[0])>=NB))[0]
        # broad sash: rest ring around the waist, wound three times; carried by the skin
        n,m=220,26; th=np.arange(n)*2*np.pi/n; u=np.linspace(0,1,m); tw=sum(h.W[:NB,h.bi[k]] for k in h.names if k.startswith(('spine','pelvis','root','upperleg'))); B=V[(tw>.6)&(V[:,2]>pz-.02)&(V[:,2]<pz+.17)]; P=[]
        for j in range(m):
            z=pz+.012+.112*u[j]; sl=B[np.abs(B[:,2]-z)<.020]; d=np.stack([np.sin(th),-np.cos(th),0*th],1); r=(sl@d.T).max(0); r=np.convolve(np.tile(r,3),np.ones(9)/9,'same')[n:2*n]; P.append(d*[1,1,0]*r[:,None]+v(0,0,1)*(z-.008*np.cos(th)-.006*np.sin(th))[:,None])
        s.sn,s.sm_=n,m; P=np.array(P).reshape(-1,3); uu=np.repeat(u,n); tt=np.tile(th,m); w=uu*3+.5*np.sin(tt+.7)*.35; s.sF=np.array([[j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i] for j in range(m-1) for i in range(n)]); fr=np.mod(w,1.)
        s.so=.015+.012*np.sin(np.pi*uu)**.5+.0060*(fr**.6*(1-sm(.88,1.,fr))*2-1)+.0022*ridge(13*uu+2.2*np.sin(tt*2)+1.5*fbm(P,6,3,3.))+.0010*fbm(P,7,3,14.); s.sr=P; s.sA=nbr(s.sF,len(P))
        # hanging front fold: accordion pleats out of the sash
        a_,b_=np.meshgrid(np.linspace(-1,1,61),np.linspace(0,1,40),indexing='ij'); s.pa,s.pb=a_,b_; i=(np.arange(60)[:,None]*40+np.arange(39)).ravel(); s.pF=np.stack([i,i+1,i+41,i+40],1); s.pA=nbr(s.pF,61*40)
    def bindto(s,rig): s.rig=rig; s.sb=rig.bind(s.sr)
    def push(s,C,A,solids,thr,it=5,free=None):
        for k in range(it):
            tot=np.zeros(len(C))
            for so in solids:
                h,n=so.depth(C); p=np.clip(thr-h,0,None); C=C+n*p[:,None]; tot+=p
            if k<it-2 and tot.max()>0: w=np.clip(tot/(thr+1e-9),0,1)[:,None]; w=np.maximum(w,A@w); C=C+.5*w*(A@C-C)
        return C
    def exact(s,so,C):
        """signed distance to the triangles, closest point, outward normal"""
        if not hasattr(so,'K'): T=np.concatenate([so.F[:,[0,1,2]],so.F[:,[0,2,3]]]); T=T[(T[:,1]!=T[:,2])&(T[:,0]!=T[:,2])]; so.t3=T; so.tn=nrm(np.cross(so.X[T[:,1]]-so.X[T[:,0]],so.X[T[:,2]]-so.X[T[:,0]])); so.K=cKDTree(so.X[T].mean(1))
        _,i=so.K.query(C,k=16); best=np.full(len(C),1e9); sg=np.zeros(len(C)); Q=C.copy(); nn=np.zeros_like(C)
        for k in range(16):
            t=so.t3[i[:,k]]; q=clos(C,so.X[t[:,0]],so.X[t[:,1]],so.X[t[:,2]]); d=np.linalg.norm(C-q,axis=1); n=so.tn[i[:,k]]; sd=((C-q)*n).sum(1); u=(d<best-1e-6)|((d<best+1e-6)&(np.abs(sd)>np.abs(sg))); best=np.where(u,d,best); sg=np.where(u,sd,sg); Q=np.where(u[:,None],q,Q); nn=np.where(u[:,None],n,nn)
        return np.where(sg<0,-best,best),Q,nn
    def clear(s,C,so,thr):
        """closest-point correction; where two skin surfaces pinch the cloth the clearance shrinks until it fits between them"""
        C=C.copy(); act=np.arange(len(C))
        for k in range(24):
            th=thr*(1. if k<6 else .4 if k<12 else .12 if k<18 else .04); h,q,n=s.exact(so,C[act]); b=h<th*(.8 if k<6 else .3)
            if not b.any(): break
            C[act[b]]=q[b]+n[b]*th
            if k>=4: act=act[b]
        return C
    def lay(s,P,so,sp):
        """front fold rests on the cloth, its end swings free"""
        b=s.pb.ravel()
        for _ in range(3): h1,_n=sp.depth(P); h2,_n=so.depth(P); g=np.clip(np.minimum(h1,h2)-.010*s.SC,0,.10*s.SC); P=P+v(0,1,0)*(g*.75*sm(0,.12,b)*(1-.45*b))[:,None]
        return P
    def frame(s,X,t=0.):
        SC=s.SC; h=s.h; Xb=X.astype(float); fine=s.bm@Xb; so=Solid(fine,s.BF); n0=normals(Xb,BODY); C=Xb[s.ix]; n=n0[s.ix]
        cr=s.cr[:,None]
        for _ in range(10): C=.5*C+.5*(s.A0@C); n=.5*n+.5*(s.A0@n)
        D=C.copy()
        for _ in range(45): D=D+cr*.6*(s.A0@D-D)
        C=D+cr*v(0,0,-.040)*SC; C=s.M@C; n=nrm(s.M@n)
        for _ in range(4): C=.5*C+.5*(s.A@C)
        for _ in range(10):                                                                   # round, even hem
            for _k in range(8): C[s.hv]=.5*C[s.hv]+.5*(s.HL@C)
            C=C+(sm(.70,.88,s.t)*.5)[:,None]*(s.A@C-C)
        sway=.0035*np.sin(1.9*t-7*s.t+2.*np.sin(s.rest[:,0]*9))*sm(.1,.7,s.t)*(1-s.hem); C=C+n*((s.off*(1-.55*s.crf)+sway)*SC)[:,None]; C=s.push(C,s.A,[so],.008*SC,4)
        for _ in range(3): C=.6*C+.4*(s.A@C)
        C=C+nrm(normals(C,s.F))*(s.fold*SC)[:,None]; hh,nn=so.depth(C); C=C-nn*(sm(.91,.98,s.t)*np.clip(hh-.006*SC,0,None)*.85)[:,None]; C=s.clear(s.push(C,s.A,[so],.0045*SC,6),so,.0045*SC); sp=Solid(C,s.F)
        S=s.rig.follow(s.sb,Xb,SC); nS=normals(S,s.sF); c=S.mean(0); nS*=np.sign(((S-c)*nS).sum(1).mean()); 
        for _ in range(10): S=.5*S+.5*(s.sA@S)
        nS=normals(S,s.sF); nS*=np.sign(((S-c)*nS).sum(1).mean()); S=S+nS*(s.so*SC)[:,None]; ue=np.repeat(np.linspace(0,1,s.sm_),s.sn); ue=1.08*sm(.66,.96,ue)+.7*sm(.22,0.,ue); hh,nn=so.depth(S); hh=np.minimum(hh,Solid.depth(sp,S)[0]*0+hh); S=S-nn*(ue*np.clip(hh-.0055*SC,0,None)*.92)[:,None]
        for _ in range(8): S=S+(.55*ue.clip(0,1))[:,None]*(s.sA@S-S)
        S=s.push(S,s.sA,[so,sp],.0035*SC,5); S=s.clear(S,so,.0035*SC)
        # panel: starts under the sash at the front, hangs with gravity, rests on the cloth of the leading thigh
        G=S.reshape(s.sm_,s.sn,3); k=(np.arange(-10,11))%s.sn; base=G[5][k]; aa=s.pa[:,0]; xs=np.interp(aa*10,np.arange(-10,11),np.arange(21)); i0=np.clip(xs.astype(int),0,19); f=(xs-i0)[:,None]; root=base[i0]*(1-f)+base[i0+1]*f; fw=nrm(np.array([0,-1.,0])); L=.165*SC; sw=(.045*np.sin(1.45*t)+.02*np.sin(3.1*t+1))
        b=s.pb[:,:,None]; wd=1-.38*sm(0,.5,s.pb)+.10*s.pb; mid=root[30]; P=mid+(root[:,None]-mid)*wd[:,:,None]+v(-.55*sw-.05,-.02,-1.)*b*L*(1-.10*s.pa[:,:,None]**2)+v(-1,0,0)*(sw*.8*b**2*L); pl=(.55*np.sin(s.pa*8.5+1.3*np.sin(2.1*s.pa+.8)+.9*np.sin(2.6*s.pb+.7*s.pa+.6*t))+.30*np.sin(s.pa*17+2.2*np.sin(3*s.pb-1.5*s.pa))+.35*fbm(np.stack([s.pa.ravel()*.5,s.pb.ravel(),0*s.pa.ravel()],1),9,3,2.).reshape(s.pa.shape))*(.0040+.0050*s.pb); P=P+fw*(pl[:,:,None]*SC+.004*SC); P=P.reshape(-1,3); P=s.lay(P,so,sp); P=s.push(P,s.pA,[so,sp],.0050*SC,6); P=s.clear(P,so,.004*SC)
        s.last=(so,sp); return [(C,s.F),(S,s.sF),(P,s.pF)]
    def finish(s,P_,so,thr):
        """last pass on finished shapes: sash evened out along its length (no notches), hem rounded along its line, skin cleared again"""
        C,S,L=[p.astype(float) for p in P_]; k=np.hanning(17); k/=k.sum()
        for r in range(3):
            G=S.reshape(s.sm_,s.sn,3); G=sum(w*np.roll(G,d,1) for w,d in zip(k,range(-8,9))); u=np.linspace(0,1,s.sm_)[:,None,None]; e=np.maximum(sm(.55,.85,u),.6*sm(.3,.0,u)); w=.35+.65*e; S=(S.reshape(s.sm_,s.sn,3)*(1-w)+G*w).reshape(-1,3); S=s.clear(S,so,thr)
        for r in range(6):
            for _ in range(14): C[s.hv]=.5*C[s.hv]+.5*(s.HL@C)
            C=C+(sm(.76,.95,s.t)*.55)[:,None]*(s.A@C-C)
        return [s.clear(C,so,thr),S,s.clear(L,so,thr)]
    def penetration(s,parts):
        """per part: vertices under the skin (exact closest point on the subdivided body mesh), smallest gap in metres"""
        out=[]
        for C,_ in parts: h,_,_=s.exact(s.last[0],C); out.append((int((h<0).sum()),round(float(h.min()),3)))
        return out
def clos(p,a,b,c):
    ab,ac,ap=b-a,c-a,p-a; d=lambda x,y:(x*y).sum(1); d00,d01,d11,d20,d21=d(ab,ab),d(ab,ac),d(ac,ac),d(ap,ab),d(ap,ac); dn=d00*d11-d01*d01+1e-20; v_=(d11*d20-d01*d21)/dn; w=(d00*d21-d01*d20)/dn; q=a+ab*v_[:,None]+ac*w[:,None]; ins=(v_>=0)&(w>=0)&(v_+w<=1)
    def seg(x,y): e=y-x; return x+e*np.clip(d(p-x,e)/(d(e,e)+1e-20),0,1)[:,None]
    cs=np.stack([seg(a,b),seg(b,c),seg(c,a)]); j=np.linalg.norm(p-cs,axis=2).argmin(0); return np.where(ins[:,None],q,cs[j,np.arange(len(p))])
