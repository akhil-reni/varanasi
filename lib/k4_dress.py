"""Kumbhakarna's clothes: straight wide trousers to the knee, broad sash, torn short-sleeved tunic, wrapped forearms and shins, loose strips. Built each frame on the finished skin; nothing below the skin.
D=Dress(h,SC); D.bindto(rig); D.frame(X,t,lag=None) -> [(V,F)] in the order of NAMES"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/lib')]
from k4_cloth import *
NAMES=('pants','sash','tunic','wraps','rags')
def ax_(h,l,a,b): J=h.J; A,B=J[l+a],J[l+b]; d=nrm(B-A); return A,d,np.linalg.norm(B-A)
class Shell:
    """piece of the body surface lifted off the skin: faces, subdivision matrix, hem lines"""
    def __init__(s,h,F,lv=2):
        s.ix,F=sub(F); s.M,s.F=submat(F,len(s.ix),lv); s.A0=nbr(F,len(s.ix)); s.A=nbr(s.F,s.M.shape[0]); s.R0=h.V[s.ix]; s.rest=s.M@s.R0; n=len(s.rest); e=np.concatenate([s.F[:,[0,1]],s.F[:,[1,2]],s.F[:,[2,3]],s.F[:,[3,0]]]); e=e[e[:,0]!=e[:,1]]; u,c=np.unique(np.sort(e,1),axis=0,return_counts=True); b=u[c==1]; L=sparse.coo_matrix((np.ones(2*len(b)),(np.r_[b[:,0],b[:,1]],np.r_[b[:,1],b[:,0]])),(n,n)).tocsr(); d=np.asarray(L.sum(1)).ravel(); s.hv=np.nonzero(d>0)[0]; s.HL=(sparse.diags(1/np.maximum(d,1))@L)[s.hv]; g=np.zeros(n); g[s.hv]=1; q=g.copy()
        for _ in range(10): q=np.maximum(q,.86*(s.A@q)*1.15)
        s.near=np.clip(q,0,1)                                                       # 1 on the edge, fading inwards
class Near(Solid):
    """an open piece of cloth as obstacle: only acts on points close to it"""
    def __init__(s,X,F,r): super().__init__(X,F); s.r=r
    def depth(s,P,k=4): h,n=super().depth(P,k); d=s.T.query(P)[0]; return np.where(d<s.r,h,1e3),n
def lift_(X,C,n):
    """C smoothed copy of the skin X: keep what bridges the hollows, never sink into a bulge"""
    d=((C-X)*n).sum(1)[:,None]; return X+n*np.maximum(d,0)+(C-X-n*d)*.35
class Dress(Cloth):
    def __init__(s,h,SC):
        super().__init__(h,SC); V=h.V[:NB]; J=h.J; c=V[BODY].mean(1); W=h.W[:NB]; bi=h.bi; wt=lambda *n:sum(W[:,bi[k]] for k in h.names if k.startswith(n))[BODY].mean(1); pz,nz=J['pelvis'][2],J['neck'][2]; s.J=J; s.S={}
        s.ring={k:np.argsort(((V-J[k])**2).sum(1))[:60] for k in('l-shoulder','r-shoulder','l-elbow','r-elbow','l-hand','r-hand','l-upper-leg','r-upper-leg','l-knee','r-knee','l-ankle','r-ankle','neck','pelvis')}
        ta=np.full(len(c),-9.)
        for l,sg in(('l-',1),('r-',-1)): A,d,L=ax_(h,l,'shoulder','elbow'); k=c[:,0]*sg>.18; ta[k]=((c-A)@d/L)[k]
        arm=wt('upperarm','lowerarm','wrist','finger','metacarpal'); trunk=(c[:,2]>pz+.058+.034*fbm(c*v(1,1,.2),61,3,7.))&(c[:,2]<nz-.012)&(wt('head','jaw')<.2); up=(ta<.62)&(ta>-3)
        deep=(np.abs(c[:,0])<.034+.055*np.clip((c[:,2]-(nz-.16))/.13,0,1))&(c[:,1]<0)&(c[:,2]>nz-.16)                                      # torn neckline
        hole=np.zeros(len(c),bool)
        for l,sg in(('l-',1),('r-',-1)):                                       # torn open over the deltoid
            A,d,L=ax_(h,l,'shoulder','elbow'); r=c-A; t_=r@d/L; e=r-(r@d)[:,None]*d; e/=np.linalg.norm(e,axis=1)[:,None]+1e-9; f_=nrm(v(0,-1,0)+d*d[1]); lt=np.cross(d,f_); lt=lt if lt[0]*sg>0 else -lt; an=np.degrees(np.arctan2(e@lt,e@f_)); w=fbm(c,51+sg,3,9.); hole|=(c[:,0]*sg>.17)&(np.abs(an-88)<34+26*w)&(t_>-.02+.08*w)&(t_<.40+.10*w)
        # only the big tear per shoulder stays, no pinholes
        from scipy.sparse.csgraph import connected_components as CC
        def big(m,k):
            i=np.nonzero(m)[0]; q=BODY[i]; a_=sparse.coo_matrix((np.ones(q.size),(np.repeat(np.arange(len(i)),4),q.ravel())),(len(i),NB)).tocsr(); l_=CC(a_@a_.T,directed=False)[1]; n_=np.bincount(l_); o=np.zeros(len(m),bool); o[i[n_[l_]>=k]]=1; return o
        hole=big(hole,30)
        mk_=(((arm<.5)&trunk)|((arm>=.5)&up))&~deep&~hole; us=wt('head','jaw','eye')<.5; mk_|=~mk_&~big(~mk_,40)&us; mk_=big(mk_,300); F=BODY[mk_]; T=s.S['tunic']=Shell(h,F,2); Q=T.rest; T.ta=np.full(len(Q),-1.); T.sg=np.where(Q[:,0]>0,1,-1); T.un=np.zeros(len(Q)); ap=np.zeros(len(T.R0))
        for l,sg in(('l-',1),('r-',-1)):
            A,d,L=ax_(h,l,'shoulder','elbow'); k=Q[:,0]*sg>.17; T.ta[k]=((Q-A)@d/L)[k]; dn=nrm(v(-sg*.62,0,-.78)); T.un[k]=np.clip((nrm(Q-A-((Q-A)@d)[:,None]*d)@dn)[k],0,1); p=A+d*L*.16+dn*.085; ap=np.maximum(ap,np.exp(-(((T.R0-p)/np.array([.085,.12,.12]))**2).sum(1)))
        T.ap=np.clip(1.5*ap,0,1); T.cuff=T.near*np.maximum(sm(.38,.55,T.ta),.55*sm(-.1,.02,T.ta)*(1-sm(.38,.55,T.ta))); T.neck=T.near*(Q[:,2]>nz-.2)*(T.ta<.3); T.bot=T.near*(Q[:,2]<pz+.15)*(np.abs(Q[:,0])<.3); T.up=sm(-.05,.35,T.ta); T.low=sm(pz+.50,pz+.10,Q[:,2])*(1-T.up)
        a=np.arctan2(Q[:,0],-Q[:,1]); wv=lambda x:(.5+.5*np.sin(x))**1.5; T.fold=(.0230*wv(7*a+2.6*fbm(Q,31,3,1.8)+1.2*np.sin(Q[:,2]*7))*(.20+.80*T.low)+.0105*wv(13*a+3.4*fbm(Q,36,3,2.6))*T.low+.0125*wv(Q[:,2]*30+3.*np.cos(a-.6)+3.*fbm(Q,37,3,2.2))*sm(pz+.62,pz+.35,Q[:,2])*(1-.6*T.low))*(1-T.up)+.0042*ridge(T.ta*13+1.7*fbm(Q,32,3,3.))*T.up+.0022*fbm(Q,33,3,9.); T.rag=np.clip(.45+.9*fbm(Q,34,3,9.)+.35*fbm(Q,35,2,22.),0,1.5)
        # wraps: forearms and shins, spiral bands
        F=[]; info=[]
        for l,sg in(('l-',1),('r-',-1)):
            for a_,b_,lo,hi,r in(('elbow','hand',.34,.93,.10),('knee','ankle',.40,.97,.14)):
                A,d,L=ax_(h,l,a_,b_); t=(c-A)@d/L; e=np.linalg.norm((c-A)-((c-A)@d)[:,None]*d,axis=1); k=(t>lo)&(t<hi)&(e<r)&(c[:,0]*sg>.02)&((np.abs(c[:,0])>.30)==(a_=='elbow')); F.append(BODY[k])
        Wp=s.S['wraps']=Shell(h,np.concatenate(F),2); Q=Wp.rest; Wp.h=np.zeros(len(Q))
        for l,sg in(('l-',1),('r-',-1)):
            for a_,b_,n_,am in(('elbow','hand',5.5,1.),('knee','ankle',6.5,1.25)):
                A,d,L=ax_(h,l,a_,b_); k=(Q[:,0]*sg>.02)&((np.abs(Q[:,0])>.30)==(a_=='elbow')); r=Q-A; t=r@d/L; u=nrm(np.cross(d,v(0,1,0))); w_=np.cross(d,u); an=np.arctan2(r@u,r@w_); raw=t*n_*(1+.10*np.sin(t*9+sg))+an/6.2832+.30*fbm(Q,36+sg,2,3.); ph=np.mod(raw,1.); bi_=np.floor(raw); al=an*3+bi_*2.4; fold=ridge(ph*2.6+.55*np.sin(al)+1.3*fbm(Q,38,3,7.))*(.35+.65*np.sin(al*1.3+bi_)**2); sag=np.sin(bi_*12.9)*.5+.5; Wp.h[k]=(am*(.0045+(.0085+.0045*sag)*(ph**.6*(1-sm(.90,1.,ph)))+.0042*fold+.0018*fbm(Q,39,3,14.)))[k]
        # trousers: long, straight
        P_=s.S['pants']=None; lg=wt('upperleg','pelvis','root','spine05','spine04','lowerleg'); tk=np.where(c[:,0]>0,(c-J['l-upper-leg'])@ax_(h,'l-','upper-leg','knee')[1]/ax_(h,'l-','upper-leg','knee')[2],(c-J['r-upper-leg'])@ax_(h,'r-','upper-leg','knee')[1]/ax_(h,'r-','upper-leg','knee')[2]); F=BODY[(c[:,2]<s.top)&(tk<1.02)&(lg>.55)]; G_=s.S['pants']=Shell(h,F,2); Q=G_.rest; sd=np.where(Q[:,0]>0,1,-1); tt=lambda q,l:(q-J[l+'upper-leg'])@ax_(h,l,'upper-leg','knee')[1]/ax_(h,l,'upper-leg','knee')[2]; G_.t=np.where(Q[:,0]>0,tt(Q,'l-'),tt(Q,'r-')); hp=np.stack([np.where(Q[:,0]>0,J['l-upper-leg'][k],J['r-upper-leg'][k]) for k in range(3)],1); an=np.arctan2((Q-hp)[:,0]*sd,-(Q-hp)[:,1]); G_.cr0=np.exp(-(G_.R0[:,0]/.075)**4)*sm(pz-.01,pz-.07,G_.R0[:,2]); t0=np.where(G_.R0[:,0]>0,tt(G_.R0,'l-'),tt(G_.R0,'r-')); G_.str=sm(-.55,-.2,t0)*(1-sm(.93,1.05,t0)); G_.cr=G_.M@G_.cr0
        f=lambda q,k:fbm(Q,k,3,q); G_.fold=(.0068*ridge(4.2*an+2.6*G_.t+1.5*f(2.2,41))*(.25+.75*sm(.0,.6,G_.t))+.0040*ridge(9.*an-3.*G_.t+1.8*f(3.,42))*sm(-.2,.3,G_.t)+.0024*f(11.,43))*(1-.6*G_.cr); G_.inn=np.clip(-np.sin(an)*1.3,0,1)*sm(.02,.2,G_.t); G_.off=(.012+.012*sm(-.1,.5,G_.t))*(1-.75*G_.inn)+.006*sm(.6,1.,G_.t)+.014*np.clip(np.sin(an)*1.2,0,1)*sm(-.55,-.12,G_.t)*(1-sm(.45,.95,G_.t)); G_.rag=np.clip(.45+.9*f(8.,44)+.4*f(20.,45),0,1.5)*(1-.7*G_.inn); G_.hem=G_.near*sm(.6,.85,G_.t)
        # loose strips: (kind, anchor point in rest space, length, width, seed, stiffness)
        rs=np.random.RandomState(12); L_=[]
        for sg in(1,-1):
            for k in range(5): a=rs.uniform(.9,2.1)*sg; L_.append(('waist',a,rs.uniform(.03,.075),rs.uniform(.010,.022),rs.uniform(-.01,.05)))
        s.strip=[]; X0=V; Wst=(V[:,2]>pz+.02)&(V[:,2]<pz+.13)&(np.abs(V[:,0])<.28)
        for _,a,L,w,dz in L_: d=v(math.sin(a),-math.cos(a),0); q=V[Wst&(np.abs(V[:,2]-pz-.06-dz)<.02)]; p=q[(q@d).argmax()]; s.strip.append((int(((V-p)**2).sum(1).argmin()),L,w,.020,rs.randint(99)))
        for l,sg in(('l-',1),('r-',-1)):
            A,d,L=ax_(h,l,'shoulder','elbow'); dn=nrm(v(-sg*.62,0,-.78))
            for tq,Lq,wq in((.50,.036 if sg>0 else .026,.026),(.45,.026,.018)): p=A+d*L*tq+dn*.09; s.strip.append((int(((V-p)**2).sum(1).argmin()),Lq,wq,.016,rs.randint(99)))
            A,d,L=ax_(h,l,'elbow','hand')
            for tq,Lq,wq,o in(((.62,.060,.012,1.),(.70,.045,.010,.6),(.50,.030,.011,-.4)) if sg>0 else ((.60,.028,.010,1.),(.75,.022,.009,-.5))): p=A+d*L*tq+nrm(v(sg*.8,0,.3*o))*.05; s.strip.append((int(((V-p)**2).sum(1).argmin()),Lq,wq,.007,rs.randint(99)))
            A,d,L=ax_(h,l,'knee','ankle')
            for tq in(.42,.55,.68,.80): p=A+d*L*tq+v(rs.uniform(-.06,.06),rs.uniform(-.03,.06),0); s.strip.append((int(((V-p)**2).sum(1).argmin()),rs.uniform(.018,.036),rs.uniform(.008,.014),.008,rs.randint(99)))
        s.nu,s.nw=9,4; i=np.arange(s.nu-1)[:,None]*s.nw+np.arange(s.nw-1); f=np.stack([i,i+1,i+s.nw+1,i+s.nw],-1).reshape(-1,4); s.rF=np.concatenate([f+k*s.nu*s.nw for k in range(len(s.strip))]); s.faces=[s.S['pants'].F,s.sF,s.S['tunic'].F,s.S['wraps'].F,s.rF]; s.restv=[s.S['pants'].rest,s.sr,s.S['tunic'].rest,s.S['wraps'].rest,np.repeat(np.array([V[a[0]] for a in s.strip]),s.nu*s.nw,0)+np.tile(np.stack(np.meshgrid(np.linspace(0,.06,s.nu),np.linspace(0,.02,s.nw),[0.],indexing='ij'),-1).reshape(-1,3),(len(s.strip),1))]
    def edge(s,S_,C,w,rag,amt,dirn,it=8):
        for _ in range(it):
            for _k in range(6): C[S_.hv]=.5*C[S_.hv]+.5*(S_.HL@C)
            C=C+(w*.5)[:,None]*(S_.A@C-C)
        return C+dirn*(w*rag*amt)[:,None]
    def cover(s,S_,C,so,thr,it=6):
        """cloth points can all be clear of the skin and a bulge still come through between them: find skin points outside the cloth and lift the cloth over them"""
        if not hasattr(S_,'under'):
            r=s.bm@s.h.V[:NB]; d,i=cKDTree(S_.rest).query(r); S_.under=np.nonzero((d<.016)&(S_.near[i]<.35)&((s.bm@s.dense)[:,0]<.05 if hasattr(s,'dense') else True))[0]
        from k4_cloth import cKDTree as KD
        for _ in range(it):
            K=so.X[S_.under]; n=so.N[S_.under]; sc=Solid(C,S_.F); d,q,_n=s.exact(sc,K); g=((q-K)*n).sum(1); far=np.linalg.norm(q-K,axis=1); b=(g<thr*.5)&(far<.07*s.SC)&((_n*n).sum(1)>-.2)
            if not b.any(): break
            w_,j=sc.T.query(q[b],k=5); up=(thr-g[b])[:,None]*np.exp(-(w_/(w_[:,:1]+.35))**2*.5); D=np.zeros(len(C)); np.maximum.at(D,j.ravel(),up.ravel()); N=np.zeros_like(C)
            for k in range(5): np.add.at(N,j[:,k],n[b]*up[:,k:k+1])
            C=C+nrm(N+1e-12)*D[:,None]
        return C
    def frame(s,X,t=0.,vel=None,fine=None):
        """vel: how far hips/chest/arms lag, metres (3,3) or None -> drives the swing of cloth"""
        SC=s.SC; Xb=np.asarray(X,float); so=Solid(s.bm@Xb if fine is None else np.asarray(fine,float),s.BF); n0=normals(Xb,BODY); g=v(0,0,-1.); jp=lambda k:Xb[s.ring[k]].mean(0); vel=np.zeros((3,3)) if vel is None else vel
        if not hasattr(s,'AB'): s.AB=nbr(BODY,NB)
        if not hasattr(s,'dense'):                                    # navel and nipples are finely meshed: smooth them as wide as the rest
            V=s.h.V[:NB]; e=np.concatenate([BODY[:,[0,1]],BODY[:,[1,2]],BODY[:,[2,3]],BODY[:,[3,0]]]); l_=np.linalg.norm(V[e[:,0]]-V[e[:,1]],axis=1); L_=np.bincount(e[:,0],l_,NB)/np.maximum(np.bincount(e[:,0],minlength=NB),1); pz_=s.J['pelvis'][2]; k_=(V[:,2]>pz_+.03)&(V[:,2]<pz_+.60)&(np.abs(V[:,0])<.2)&(V[:,1]<-.03)&(L_>0)&(L_<.007); m=np.zeros(NB)
            for g_ in(np.abs(V[:,0])<.04,V[:,0]>.04,V[:,0]<-.04):
                if (k_&g_).any(): c_=np.median(V[k_&g_],axis=0); m=np.maximum(m,sm(.040,.022,np.linalg.norm(V-c_,axis=1)))
            s.dense=np.clip(m,0,1)[:,None]; print('dense cloth support points',int((m>.5).sum()))
        # trousers
        P_=s.S['pants']; C=Xb[P_.ix]; n=n0[P_.ix]
        X0=C.copy(); n_=n.copy()
        for _ in range(8): C=.5*C+.5*(P_.A0@C); n=.5*n+.5*(P_.A0@n)
        C=lift_(X0,C,n_); n=nrm(n)
        D=C.copy(); st=P_.str[:,None]; cr=P_.cr0[:,None]
        for k in range(46): D=D+np.maximum(st*.55,cr*.6)*(P_.A0@D-D)
        out_=np.clip(((D-C)*n).sum(1),0,None)[:,None]; C=C+n*out_*(1-cr)+(D-C)*cr+cr*v(0,0,-.018)*SC                         # taut over the hollows, never inside the bulges
        C=P_.M@C; n=nrm(P_.M@n)
        X1=C.copy()
        for _ in range(6): C=.5*C+.5*(P_.A@C)
        C=lift_(X1,C,n)
        lag=vel[0]*(sm(.05,1.,P_.t)*(1-P_.cr))[:,None]; sw=.0035*np.sin(1.9*t-6*P_.t+2.*np.sin(P_.rest[:,0]*9))*sm(.2,1.,P_.t); C=C+n*((P_.off+sw)*SC)[:,None]+lag
        kn=np.where((P_.rest[:,0]>0)[:,None],nrm(jp('l-knee')-jp('l-upper-leg'))[None],nrm(jp('r-knee')-jp('r-upper-leg'))[None]); C=s.edge(P_,C,P_.hem,P_.rag,.030*SC,nrm(kn*.6+g*.4)); C=s.push(C,P_.A,[so],.008*SC,4); C=C+nrm(normals(C,P_.F))*(P_.fold*SC)[:,None]; C=s.clear(s.push(C,P_.A,[so],.0045*SC,4),so,.004*SC); C=s.cover(P_,C,so,.004*SC); sp=Solid(C,P_.F)
        # sash over the trousers, the tunic hangs over it
        S=s.rig.follow(s.sb,Xb,SC); c=S.mean(0)
        for _ in range(10): S=.5*S+.5*(s.sA@S)
        nS=normals(S,s.sF); nS*=np.sign(((S-c)*nS).sum(1).mean()); S=S+nS*((s.so+.006)*SC)[:,None]; S=s.push(S,s.sA,[so,sp],.0035*SC,5); k=np.hanning(17); k/=k.sum()
        for r in range(2):
            G=S.reshape(s.sm_,s.sn,3); G=sum(w*np.roll(G,d,1) for w,d in zip(k,range(-8,9))); u=np.linspace(0,1,s.sm_)[:,None,None]; w=.35+.65*np.maximum(sm(.55,.85,u),.6*sm(.3,.0,u)); S=(S.reshape(s.sm_,s.sn,3)*(1-w)+G*w).reshape(-1,3)
        S=s.clear(S,so,.0035*SC)
        # tunic: loose, hangs between upper arm and flank
        T=s.S['tunic']
        if not hasattr(s,'AB'): s.AB=nbr(BODY,NB)
        X1=Xb.copy()                                                  # thick cloth lies on a smoothed copy of the whole (closed) body: no nipple, navel or furrow comes through, and open edges do not shrink
        for _ in range(16): X1=.5*X1+.5*(s.AB@X1)
        for _ in range(120): X1=X1+.9*s.dense*(s.AB@X1-X1)
        X2=X1.copy()
        for _ in range(46): X2=.5*X2+.5*(s.AB@X2)
        nb_=nrm(normals(X1,BODY))
        for _ in range(8): nb_=.5*nb_+.5*(s.AB@nb_)
        nb_=nrm(nb_); d=np.maximum(((X2-X1)*nb_).sum(1),0)
        for _ in range(6): d=.5*d+.5*(s.AB@d)
        U=(X1+nb_*d[:,None])[T.ix]; n=nb_[T.ix]
        E=U.copy(); ap=T.ap[:,None]
        for _ in range(60): E=E+ap*.50*(T.A0@E-E)
        U=U+(E-U)*ap+ap*g*.004*SC; U=T.M@U; n=nrm(T.M@n); ua=np.where((T.rest[:,0]>0)[:,None],nrm(jp('l-elbow')-jp('l-shoulder'))[None],nrm(jp('r-elbow')-jp('r-shoulder'))[None]); dn=nrm(g-ua*(ua@g)[:,None]); under=np.clip((n*dn).sum(1),0,1); tz=T.rest[:,2]
        off=(.017+.012*T.low)*(1-T.up)+.010*T.up+.010*under*T.up; lag=vel[1]*(.35+.65*T.up)[:,None]*(.4+.6*under)[:,None]; U=U+n*(off*SC)[:,None]+dn*(.012*under*sm(.15,.6,T.ta)*SC)[:,None]+lag+n*(.003*np.sin(2.3*t+9*tz)*SC*T.up)[:,None]
        U=s.edge(T,U,T.cuff,T.rag*(1+1.0*under),.032*SC,nrm(ua*.75+g*.45)); U=s.edge(T,U,T.bot,T.rag,.030*SC,g); U=s.edge(T,U,T.neck,T.rag,.012*SC,-n*.0+g*.6,4); ss=Near(S,s.sF,.030*SC); U=s.push(U,T.A,[so,ss],.008*SC,4); U=U+nrm(normals(U,T.F))*(T.fold*SC)[:,None]; U=s.clear(s.push(U,T.A,[so,ss],.0045*SC,4),so,.004*SC); U=s.cover(T,U,so,.003*SC); q_=np.clip((T.M@s.dense[T.ix])*1.6,0,1)
        for _ in range(140): U=U+q_*.95*(T.A@U-U)                    # a plain membrane over navel and nipples
        U=U+n*q_*.0012*SC; 
        # wraps
        Q_=s.S['wraps']; Y=Xb[Q_.ix]; n=n0[Q_.ix]
        for _ in range(2): Y=.6*Y+.4*(Q_.A0@Y); n=.5*n+.5*(Q_.A0@n)
        Y=Q_.M@Y; n=nrm(Q_.M@n); Y=Y+n*(Q_.h*SC)[:,None]; Y=s.clear(Y,so,.0025*SC)
        # strips
        R=[]
        for i,(a,L,w_,o,sd) in enumerate(s.strip):
            p=Xb[a]+n0[a]*(o*SC); lgk=0 if i<10 else 2; r=np.random.RandomState(sd); side=nrm(np.cross(n0[a],g)+v(.01,0,0)); fl=nrm(g+n0[a]*(.25+.35*r.rand())+v(-.35,.10,0)*(.35+.30*math.sin(2.6*t+sd))+v(0,0,.12)*math.sin(4.3*t+2*sd)); u=np.linspace(0,1,s.nu)[:,None]; mid=p+(n0[a]*.10*(1-u)+fl)*u*L*SC+vel[lgk]*u**1.5*1.4+side*(.10*np.sin(5*u+3*t+sd)*u*L*SC); wd=w_*SC*(1-.55*u+.18*np.sin(9*u+sd)); q=np.linspace(-.5,.5,s.nw)[None,:,None]; R.append((mid[:,None]+side*wd[:,:,None]*q+n0[a]*(.12*w_*SC*np.cos(6.28*q))).reshape(-1,3))
        R=np.concatenate(R); R=s.clear(R,so,.004*SC); s.last=(so,sp); return [(C,P_.F),(S,s.sF),(U,T.F),(Y,Q_.F),(R,s.rF)]
