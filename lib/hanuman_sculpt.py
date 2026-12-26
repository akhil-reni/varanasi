"""Muscle relief for Hanuman: each muscle is a spine lying on the skin; smooth maximum of rounded profiles leaves creases where muscles meet."""
from hanuman_body import *
from scipy.sparse import coo_matrix
def vnormals(V,F):
    n=np.cross(V[F[:,2]]-V[F[:,0]],V[F[:,3]]-V[F[:,1]]); N=np.zeros_like(V)
    for k in range(4): np.add.at(N,F[:,k],n)
    return nrm(N)
def adj(F,n): E=edgesof(F); A=coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(n,n)).tocsr(); return A.multiply(1/np.maximum(np.asarray(A.sum(1)),1)).tocsr()
def sculpt(V,F,h):
    H=h.H; X=V/H; J={k:x/H for k,x in h.J.items()}; N=vnormals(V,F); A=adj(F,len(V)); L=X[:,0]>-.002
    def sf(x,z,s='f'):                              # torso point: nearest skin vertex to (x,z) seen from front, back or side(y,z)
        if s=='s': m=(N[:,0]>.2)&(np.abs(X[:,0])<.13)&L; d=np.hypot(X[:,1]-x,X[:,2]-z)
        else: m=((N[:,1]<-.05) if s=='f' else (N[:,1]>.05))&L; d=np.hypot(X[:,0]-x,X[:,2]-z)
        i=np.nonzero(m)[0]; return X[i[np.argmin(d[i])]]
    def lm(a,b,t,ang):                              # limb point: fraction t along the bone, angle from front (-y) toward the outside
        P0,P1=J['l-'+a],J['l-'+b]; d=nrm(P1-P0); f=nrm(v(0,-1,0)-d*(v(0,-1,0)@d)); o=np.cross(d,f); o=o if o[0]>0 or (abs(o[0])<.3 and o[2]>0) else -o
        r=X-P0; tt=r@d/np.linalg.norm(P1-P0); p=r-(r@d)[:,None]*d; R=np.linalg.norm(p,axis=1); m=(np.abs(tt-t)<.05)&(R<.09)&L; dr=f*math.cos(math.radians(ang))+o*math.sin(math.radians(ang)); i=np.nonzero(m)[0]; return X[i[np.argmax(p[i]@dr/(R[i]+1e-6)-2.*np.abs(tt[i]-t))]]
    mus=[]                                          # (spine pts, widths, height)
    def mu(pts,w,hg): mus.append((np.array(pts),np.array([w]*len(pts) if np.isscalar(w) else w,float),hg))
    # chest: fanned pectoral fibres
    ins=sf(.108,.262)
    for i,z in enumerate((.303,.284,.264,.244,.226)): mu([ins+v(0,0,(2-i)*.006),(ins+sf(.012,z))/2*v(1,1,1)+(sf(.06,(z+.262)/2)-(ins+sf(.012,z))/2),sf(.012,z)],[.012,.0165,.0135],.0062+.0008*i)
    # rectus abdominis pads
    for z,w,hh,hg in((.188,.0225,.0170,.0042),(.152,.0235,.0185,.0050),(.114,.0225,.0190,.0046),(.066,.0190,.0290,.0030)):
        c=sf(.0235,z); mus.append((c[None],np.array([w,hh]),-hg))
    # external oblique, serratus
    for (x0,z0),(x1,z1) in(((.093,.172),(.052,.145)),((.092,.150),(.050,.120)),((.088,.128),(.048,.094)),((.084,.105),(.046,.070))): mu([sf(x0,z0),sf((x0+x1)/2,(z0+z1)/2-.002),sf(x1,z1)],[.014,.0150,.010],.0036)
    for i in range(5): z=.222-.0175*i; mu([sf(.040+.0*i,z+.010,'s'),sf(.012-.002*i,z+.002,'s'),sf(-.018+.002*i,z-.006,'s')],[.0085,.0092,.006],.0058)
    for z0,z1,w in((.262,.205,.022),(.235,.165,.021),(.205,.125,.018)): mu([sf(.055,z0,'s'),sf(.045,(z0+z1)/2,'s'),sf(.050,z1-.012,'s')],[w,w*.95,w*.45],.0034)
    mu([sf(.086,.085),sf(.090,.066),sf(.070,.050)],.013,.004)                     # iliac crest
    # neck, clavicle, trapezius
    mu([sf(.012,.312),sf(.034,.316),sf(.062,.318),sf(.092,.318)],[.007,.0065,.0065,.007],.0065); mu([sf(.010,.313),sf(.022,.330),sf(.030,.346)],[.007,.009,.006],.0052)
    mu([sf(.030,.350,'b'),sf(.060,.330,'b'),sf(.105,.315,'b')],[.016,.020,.014],.006)
    # shoulder: three deltoid heads, two seams each
    sh=lambda t,a:lm('shoulder','elbow',t,a)
    for a0,a1,w in((-35,10,.017),(5,30,.016),(45,52,.017),(85,72,.016),(125,95,.017),(160,115,.017)): mu([sh(-.10,a0*.8),sh(.18,a0),sh(.38,(a0+a1)/2),sh(.60,a1)],[w*.8,w,w*.95,w*.5],.0068)
    # arm
    for a,w,hg in((-28,.0155,.0078),(12,.0155,.0082)): mu([sh(.34,a*.8),sh(.55,a),sh(.75,a),sh(.95,a*.3)],[w*.7,w,w,w*.45],hg)
    for a in(125,165,-150): mu([sh(.20,a),sh(.48,a),sh(.70,a),sh(.92,a*.99)],[.011,.0175,.016,.007],.0070)
    mu([sh(.50,75),sh(.75,70),sh(.98,55)],[.008,.012,.008],.0058)
    fo=lambda t,a:lm('elbow','hand',t,a)
    mu([sh(.82,60),fo(.10,45),fo(.35,35),fo(.65,40),fo(.92,45)],[.009,.0135,.0130,.0065,.0035],.0080)
    for a in(-75,-45,-12): mu([fo(.02,a*.8),fo(.25,a),fo(.50,a*.85),fo(.75,a*.6),fo(.97,a*.4)],[.008,.0125,.010,.0050,.0030],.0066)
    for a in(80,110,140,170): mu([fo(.04,a),fo(.28,a),fo(.52,a),fo(.78,a*.97),fo(1.,a*.93)],[.007,.0110,.0095,.0050,.0032],.0064)
    # thigh
    th=lambda t,a:lm('upper-leg','knee',t,a)
    mu([th(.12,12),th(.35,6),th(.60,2),th(.86,0)],[.012,.0215,.0200,.008],.0088)
    for a,s in((48,1.),(78,.9)): mu([th(.12,a+8),th(.40,a),th(.68,a-4),th(.90,a-14)],[.014,.0215*s,.0190*s,.009],.0080)
    mu([th(.42,-42),th(.65,-46),th(.84,-46),th(.95,-36)],[.012,.0190,.0200,.010],.0090)
    mu([sf(.080,.045),th(.22,-14),th(.48,-52),th(.75,-82),th(1.0,-92)],[.008,.0090,.0095,.0095,.007],.0052)
    for a in(-80,-112): mu([th(.10,a),th(.35,a),th(.60,a-4)],[.018,.021,.012],.0068)
    for a in(118,152,-160): mu([th(.12,a),th(.42,a),th(.72,a),th(1.0,a*.96)],[.016,.0210,.0170,.007],.0076)
    sn=lambda t,a:lm('knee','ankle',t,a)
    mu([sn(-.045,0)],.0175,.0085); mu([sn(.03,0),sn(.13,0)],[.0085,.0070],.0050); mu([sn(-.01,-60),sn(.05,-45)],.012,.0040); mu([sn(-.01,60),sn(.05,45)],.012,.0040)
    for a,e in((-135,.50),(150,.44)): mu([sn(.04,a),sn(.20,a),sn(.36,a),sn(e,a*1.02)],[.011,.0210,.0205,.010],.0088)
    mu([sn(.10,28),sn(.30,26),sn(.55,18),sn(.85,-10)],[.009,.0120,.0085,.0035],.0062); mu([sn(.08,72),sn(.32,72),sn(.60,86),sn(.92,118)],[.008,.0105,.0080,.0035],.0056)
    mu([sn(.42,-95),sn(.60,-108),sn(.80,-140)],[.009,.0095,.005],.0050); mu([sn(.52,178),sn(.80,178),sn(1.0,178)],[.009,.0050,.0060],.0060)
    # evaluate on the left side, mirrored for the right
    M=X*v(1,1,1); M[:,0]=np.abs(M[:,0]); D=np.zeros(len(X)); fib=np.zeros(len(X)); kk=1400.; acc=np.ones(len(X)); best=np.full(len(X),-1.)
    # arms and legs must not catch torso spines: keep a loose membership by nearest-surface distance only
    for P_,w,hg in mus:
        if hg<0:
            q=(M-P_[0]); a_=np.abs(q[:,0])/w[0]; b_=np.abs(q[:,2])/w[1]; r=(a_**3.2+b_**3.2)**(1/3.2); pr=np.clip(1-r**3,0,1)**1.15*(-hg)*(np.abs(q[:,1])<.03); d=q[:,0]
        else:
            bd=np.full(len(X),9.); bw=np.ones(len(X)); dd=np.zeros(len(X))
            if len(P_)==1: bd=np.linalg.norm(M-P_[0],axis=1); bw[:]=w[0]
            for i in range(len(P_)-1):
                a,b=P_[i],P_[i+1]; e=b-a; t=np.clip((M-a)@e/(e@e),0,1); dv=M-a-t[:,None]*e; dn=np.linalg.norm(dv-N*0,axis=1); ww=w[i]+(w[i+1]-w[i])*t; k=dn/ww<bd/bw; bd=np.where(k,dn,bd); bw=np.where(k,ww,bw)
            r=bd/bw; pr=hg*np.clip(1-r*r,0,1)**.6; d=bd
        k=pr>best; best=np.maximum(best,pr); fib=np.where(k&(pr>0),d,fib); acc+=np.exp(kk*pr)-1
    D=np.log(acc)/kk
    D*=1+.18*np.sin(X[:,0]*61+X[:,2]*47+1.3)*np.sin(X[:,2]*39-X[:,0]*23)   # nothing perfectly even
    # leave hands, feet, face alone
    m=1-sm(J['neck'][2]+.028,J['neck'][2]+.045,X[:,2]); w=J['l-hand']; dh=nrm(w-J['l-elbow']); m*=1-sm(-.006,.006,(M-w)@dh)*(np.linalg.norm(M-w,axis=1)<.16)*(M[:,0]>.2); m*=sm(J['l-ankle'][2]+.0,J['l-ankle'][2]+.03,X[:,2]); D*=m
    for _ in range(1): D=.6*D+.4*(A@D)
    # crease lines
    def line(pts,w,dp):
        nonlocal D
        P_=np.array(pts); bd=np.full(len(X),9.)
        for a,b in zip(P_[:-1],P_[1:]): e=b-a; t=np.clip((M-a)@e/(e@e),0,1); bd=np.minimum(bd,np.linalg.norm(M-a-t[:,None]*e,axis=1))
        D-=dp*np.exp(-(bd/w)**2)
    line([sf(0,z) for z in(.300,.27,.24,.215)],.0075,.0014); line([sf(0,z) for z in(.205,.17,.13,.09,.05)],.0065,.0013); line([sf(0,.101)],.0055,.0065) if 0 else None
    nv=sf(0,.101); D-=.008*np.exp(-(np.linalg.norm((M-nv)*[1,1,.8],axis=1)/.0050)**2)
    line([sf(.015,.217),sf(.045,.211),sf(.075,.216),sf(.098,.240)],.0055,.0050); line([sf(.040,.185),sf(.042,.14),sf(.040,.09),sf(.030,.045)],.0085,.0022)
    # nipples
    c=sf(.066,.232); r=np.linalg.norm(M-c,axis=1); D+=.0016*np.exp(-(r/.0055)**2)+.0024*np.exp(-(r/.0022)**2)
    # the skin gives a little under tight metal and swells beside it
    pr=np.zeros(len(X))
    for a_,b_,t0,hw in(('hand','elbow',.17,.105),('elbow','shoulder',.52,.055),('ankle','knee',.13,.055)):
        A_,B_=J['l-'+a_],J['l-'+b_]; e=B_-A_; L_=np.linalg.norm(e); t=(M-A_)@e/L_**2; dn=np.linalg.norm(M-A_-t[:,None]*e,axis=1); q=np.abs(t-t0)/hw; near=(dn<.075); pr+=near*(-.0016*sm(1.25,.55,q)+.0004*np.exp(-((q-1.5)/.35)**2))
    zb=J['pelvis'][2]+.040; q=np.abs(X[:,2]-zb)/.013; tor=(np.abs(X[:,0])<.125)&(M[:,2]>0); pr+=tor*(-.0030*sm(1.2,.85,q)+.0022*np.exp(-((X[:,2]-zb-.022)/.007)**2)*sm(.05,-.03,X[:,1]))
    global RELIEF; RELIEF=D*H; D=D+pr
    V2=V+N*(D*H*.80)[:,None]; cav=D-.0*D
    for _ in range(5): cav=A@cav
    cav=(D-cav)*1000; return V2,np.clip(cav,-3,3),fib
