"""Choreography. Everything is a function of seconds; returns per-frame skin transforms in metres."""
import numpy as np, math
from core import *
import bodies
SCALE={'K':150.,'H':110.,'R':1.82,'V':1.72}
def feet_root(steps,scale,p,crouch,lead,bedoff=0.,lift=.10,smooth=.35):
    """derive pelvis from planted feet: balance between feet, never over-stretch a leg"""
    F={q:footsteps(steps[q],T,lift*scale) for q in 'LR'}
    for q in 'LR':
        F[q][0][:,2]+=ground(F[q][0][:,0],F[q][0][:,1])*1.+p['ank']*scale+bedoff*sm(40,230,F[q][0][:,1])
    a,b=F['L'][0],F['R'][0]; ga=ground(a[:,0],a[:,1]); hgt=lambda f:np.clip((f[:,2]-ground(f[:,0],f[:,1])-p['ank']*scale-bedoff*sm(40,230,f[:,1]))/(.08*scale),0,1)
    wa=1-.72*hgt(a); wb=1-.72*hgt(b); xy=(a*wa[:,None]+b*wb[:,None])/(wa+wb)[:,None]; xy=gsmooth(xy,smooth)[:,:2]+lead[:,:2]
    LL=(p['hip']-.012-p['ank'])*scale*.985; nom=p['hip']*scale*crouch; z=np.full(len(T),1e9)
    for f,s in ((a,1),(b,-1)):
        low=1-hgt(f); d2=((f[:,:2]-xy)**2).sum(1); zz=f[:,2]+np.sqrt(np.clip(LL**2-d2,(.45*LL)**2,None))+.012*scale; z=np.minimum(z,np.where(low>.3,zz,1e9))
    base=np.minimum(a[:,2],b[:,2])-p['ank']*scale; z=np.minimum(z,base+nom); z[z>1e8]=(base+nom)[z>1e8]
    return F,np.concatenate([xy,gsmooth(z,.12)[:,None]],1)
def ch(keys): return pchip(keys,T)
def giants():
    out={}
    # ------------------------------------------------ steps: (t_lift,t_land,(x,y,extra z),yaw)
    K_L=[(-1,0,(12,-22,0),10),(2.55,T_FOOT2,(20,-46,0),30),(8.72,9.75,(0,2,0),50),(11.9,13.5,(-6,96,0),40),(16.0,17.6,(-14,196,0),30),(19.4,21,(-12,232,0),38),(24.2,25.6,(-10,242,0),40)]
    K_R=[(-1.0,-.95,(-24,-2,0),4),(-.55,T_FOOT,(-26,-58,0),4),(5.55,6.75,(-24,-60,0),32),(10.1,11.6,(-30,48,0),40),(13.9,15.6,(-36,148,0),40),(17.9,19.3,(-50,230,0),20),(22.0,23.4,(-48,244,0),28)]
    H_L=[(0,.01,(230,-50,0),-90),(6.2,T_LAND+.12,(78,-62,0),-50),(9.3,10.0,(42,-20,0),-110),(11.4,12.7,(40,62,0),-130),(14.7,16.2,(40,160,0),-120),(18.0,19.4,(38,226,0),-100),(23.0,24.2,(36,236,0),-104)]
    H_R=[(0,.01,(236,-10,0),-90),(6.0,T_LAND,(70,-14,0),-70),(8.05,8.62,(54,-42,29),-60),(8.75,9.15,(56,-30,0),-90),(10.2,11.3,(28,30,0),-130),(12.9,14.5,(28,112,0),-130),(16.4,17.9,(34,206,0),-100),(21.0,22.3,(28,250,0),-92)]
    sh_=lambda L:[(a,b,(x-26*float(sm(50,225,y)),y,z),w) for a,b,(x,y,z),w in L]; K_L,K_R,H_L,H_R=map(sh_,(K_L,K_R,H_L,H_R))
    pk,ph=bodies.PROP['K'],bodies.PROP['H']; z0=np.zeros(NF)
    hit=lambda t0,a,f,d: a*np.where(T>t0,np.exp(-(T-t0)*d)*np.sin((T-t0)*f),0)
    leadK=np.stack([ch([(0,2),(4,0),(6.6,-6),(7.5,-2),(8.6,2),(9.9,-10),(11.5,-4),(20,4),(30,6)]),ch([(0,-6),(1.5,-14),(2.4,-4),(6,3),(7.5,-9),(8.6,-9),(9.4,10),(12,12),(18,6),(30,4)])],1)[...,0]
    FK,rK=feet_root({'L':K_L,'R':K_R},150,pk,ch([(0,.965),(1.3,.99),(1.75,.925),(2.6,.965),(4.25,.93),(5.4,.975),(6.6,.985),(7.6,.90),(8.6,.87),(9.4,.92),(12,.93),(30,.95)])[:,0],leadK,0,.13,.42)
    leadH=np.stack([ch([(0,0),(7.2,8),(7.6,3),(8.4,4),(9.2,0),(9.8,-12),(20,-4),(30,-6)]),ch([(0,0),(7.4,0),(8.4,0),(9.8,6),(16,6),(20,2),(30,0)])],1)[...,0]
    FH,rH=feet_root({'L':H_L,'R':H_R},110,ph,ch([(0,.95),(7.3,.99),(7.72,.74),(8.25,.86),(8.6,.94),(9.2,.86),(9.9,.80),(12,.84),(20,.92),(30,.93)])[:,0],leadH,20,.12,.30)
    # leap: ballistic arc in before landing
    air=(T<T_LAND); s=np.clip((T-5.9)/(T_LAND-5.9),0,1); rH[:,2]+=np.where(air,95*s*(1-s)*1.35+18*(1-s),0); 
    for q,dz in (('L',26),('R',10)): FH[q][0][:,2]+=np.where(air,(95*s*(1-s)*1.2+dz*np.sin(np.pi*np.clip(s,0,1))),0)
    solK=Solver(bodies.skeleton(pk),150.); solH=Solver(bodies.skeleton(ph),110.)
    yK=ch([(0,6),(3,12),(4.6,16),(6.6,8),(7.6,42),(8.6,52),(9.6,46),(12,40),(20,34),(24,46),(30,40)])[:,0]; yH=ch([(0,-90),(6.6,-86),(7.6,-62),(8.6,-48),(9.6,-100),(12,-122),(20,-104),(24,-96),(30,-108)])[:,0]
    # spine (pitch,yaw,roll)
    spK=ch([(0,(8,4,-4)),(1.45,(15,8,-8)),(2.3,(5,2,-2)),(3.95,(13,-8,6)),(5.2,(-4,-14,0)),(6.5,(-15,-20,-6)),(7.35,(22,20,6)),(7.8,(24,20,8)),(8.55,(27,18,12)),(8.95,(-14,-6,-6)),(9.8,(-10,6,-4)),(12,(8,10,2)),(20,(16,12,4)),(22.5,(20,4,8)),(25,(11,14,0)),(27,(6,6,-3)),(30,(-4,0,-6))])
    spH=ch([(0,(-10,0,0)),(6.8,(-14,10,0)),(7.5,(30,-10,0)),(7.9,(20,-16,4)),(8.3,(-6,-6,2)),(8.62,(32,0,0)),(9.0,(12,8,0)),(9.7,(36,0,0)),(12,(30,0,0)),(20,(22,6,-4)),(22.5,(14,-6,-6)),(25,(26,4,2)),(30,(20,0,0))])
    hdK=ch([(0,(6,0,0)),(1.5,(16,0,0)),(3.2,(18,4,0)),(5,(4,10,0)),(6.6,(-6,16,0)),(7.5,(-4,18,0)),(8.6,(12,10,0)),(9,(-16,0,0)),(12,(0,0,0)),(20,(4,0,0)),(26.5,(2,-4,0)),(28,(-2,-26,0)),(30,(-4,-34,0))])
    hdH=ch([(0,(0,0,0)),(7,(-8,-8,0)),(7.8,(-12,6,0)),(8.6,(10,0,0)),(9.4,(-16,0,0)),(20,(-12,0,0)),(30,(-10,6,0))])
    spK+=np.stack([2.2*wob(T,1,.22)+hit(T_FOOT,5,7,2.2)+hit(T_FOOT2,5,7,2.2)+hit(T_CATCH,6,11,3),2.5*wob(T,2,.2),1.5*wob(T,3,.25)],1); spH+=np.stack([2.*wob(T,4,.4)+hit(T_LAND,8,10,3),2.5*wob(T,5,.35),1.5*wob(T,6,.3)],1)
    # ------------------------------------------------ spear: centre + direction (butt->tip), 150 m long
    spc=ch([(0,(-60,-38,62)),(1.5,(-62,-66,56)),(2.6,(-60,-62,62)),(3.6,(-60,-66,66)),(4.9,(-40,-72,112)),(6.0,(-12,-46,160)),(6.75,(-14,-38,166)),(7.35,(14,-62,124)),(T_CATCH,(18,-64,112)),(7.95,(25,-68,100)),(8.3,(30,-66,86)),(T_BREAK,(34,-64,62)),(9.4,(34,-64,60)),(30,(34,-64,60))])
    spd=nrm(ch([(0,(.12,-.10,1)),(1.5,(.16,-.02,1)),(2.6,(.12,-.08,1)),(3.6,(.18,-.10,1)),(4.9,(.80,-.25,.70)),(6.0,(1,-.22,.16)),(6.75,(1,-.10,.30)),(7.35,(1,-.10,-.34)),(T_CATCH,(1,-.06,-.36)),(7.95,(1,-.04,-.20)),(8.3,(1,0,-.06)),(T_BREAK,(1,.02,.03)),(30,(1,.02,.03))]))
    XK=np.zeros((NF,len(BN),4,4)); XH=XK.copy(); JK=[]; JH=[]
    kL=ch([(0,0),(4.1,0),(4.9,1),(8.62,1),(8.95,.0),(30,0)])[:,0]; kR=ch([(0,1),(8.8,1),(9.5,0),(30,0)])[:,0]; hG=ch([(0,0),(7.15,0),(T_CATCH,1),(8.75,1),(9.3,0),(30,0)])[:,0]; grap=sm(9.6,11.2,T)
    tail=[]
    for f in range(NF):
        t=T[f]; RK=eul(0,yK[f],0)@eul(*(spK[f]*(.35,.1,.4))); RH=eul(0,yH[f],0)@eul(*(spH[f]*(.45,.1,.4)))
        SK,PK=solK.torso(rK[f],RK,spK[f]*.65,(4,0,0),hdK[f],shr=(16*kL[f],12*sm(4.5,6,t)*kR[f]),shf=(6,6)); SH,PH=solH.torso(rH[f],RH,spH[f]*.55,(2,0,0),hdH[f],shr=(6,6),shf=(10,10))
        up=v(0,0,1); fK=RK@v(0,-1,0); fH=RH@v(0,-1,0); lK=RK@v(1,0,0); lH=RH@v(1,0,0)
        # grapple targets, arms slow-wrestle
        w1,w2=wob(t,11,.16),wob(t,12,.19); w3,w4=wob(t,13,.18),wob(t,14,.15); op=sm(26.6,28.4,t)
        gKL=PH['shoR']+SH['chest']@v(-6,-9,8+4*w1); gKR=lerp(PH['shoL']+SH['chest']@v(2,-14,-4+5*w2),PK['shoR']+SK['chest']@v(-44,8,30),op)
        gHL=PK['shoR']*1+SK['chest']@v(4,-20,-10+5*w3); gHR=PK['shoL']+SK['chest']@v(-2,-15,8+5*w4)
        idK=PK['shoL']+RK@v(26,-22,-46+3*wob(t,15,.3)); idKR=PK['shoR']+RK@v(-30,-20,-40)
        fl=sm(8.62,9.0,t)*(1-sm(9.8,11,t)); idK=idK+fl*(RK@v(18,6,52)); idKR=idKR+fl*(RK@v(-10,8,40))
        idHL=PH['shoL']+RH@v(20,-16+10*sm(9.2,9.7,t),-38+40*(1-sm(6.6,7.3,t))); idHR=PH['shoR']+RH@v(-20,-30,-20+36*(1-sm(6.6,7.3,t)))
        D=spd[f]; C=spc[f]
        gripR=C-D*(6+26*sm(4.2,5.4,t)); gripL=C+D*(-2); 
        half=.0
        tKL=lerp(lerp(idK,gripL,kL[f]),gKL,grap[f]); tKR=lerp(lerp(idKR,gripR,kR[f]),gKR,grap[f])
        gHl=C+D*14+v(0,0,1.5); gHr=C+D*50+v(0,0,1.5); a=hG[f]; tHR=lerp(lerp(idHR,gHl,a),gHL if 0 else gHR,grap[f]); tHL=lerp(lerp(idHL,gHr,a),gHL,grap[f])
        if t<8.9: tHL,tHR=lerp(idHL,gHl if D@lH<0 else gHr,a),lerp(idHR,gHr if D@lH<0 else gHl,a)
        cK=.25+.55*max(kR[f],0)*(1-grap[f])+.18*grap[f]; cL=.22+.6*kL[f]*(1-grap[f])+.18*grap[f]; cH=.25+.6*a+.15*grap[f]
        def hand(sol,S,P,q,tg,pole,c,grip,Rr,out):
            if grip>.5:       # wrap around shaft: fingers perpendicular to it, palm on it
                w=nrm(tg-P['sho'+q]); hd=nrm(w-D*np.dot(w,D)+v(0,0,.25)); pn=nrm(np.cross(D,hd)); pn=pn if pn@(up*-1+w*.2)>0 else -pn
                sol.arm(S,P,q,tg-hd*.05*sol.sc-pn*.022*sol.sc,pole,curl=c,hdir=hd,palm=pn)
            else: sol.arm(S,P,q,tg,pole,curl=c)
        hand(solK,SK,PK,'L',tKL,lK*.9-up*.55-fK*.2,cL,kL[f]*(1-grap[f]),RK,1); hand(solK,SK,PK,'R',tKR,-lK*.9-up*.55-fK*.3,cK,kR[f]*(1-grap[f]),RK,1)
        hand(solH,SH,PH,'L',tHL,lH*.9-up*.45-fH*.3,cH,a*(1-grap[f]),RH,1); hand(solH,SH,PH,'R',tHR,-lH*.9-up*.45-fH*.3,cH,a*(1-grap[f]),RH,1)
        for q,s in (('L',1),('R',-1)):
            solK.leg(SK,PK,q,FK[q][0][f],FK[q][1][f]+s*14,FK[q][2][f],eul(0,FK[q][1][f]+s*20,0)@v(0,-1,.15),toe=max(0,FK[q][2][f])*.5)
            solH.leg(SH,PH,q,FH[q][0][f],FH[q][1][f]+s*12,FH[q][2][f]+(35*np.sin(np.pi*np.clip((t-6.0)/1.4,0,1))),eul(0,FH[q][1][f]+s*18,0)@v(0,-1,.2))
        XK[f]=solK.finish(SK,PK); XH[f]=solH.finish(SH,PH); JK.append(PK); JH.append(PH)
    # belly / chest jiggle: second-order lag of the spine bone in metres (0.9 Hz for that much mass)
    out.update(XK=XK,XH=XH,JK=JK,JH=JH,FK=FK,FH=FH,rK=rK,rH=rH,spc=spc,spd=spd,solK=solK,solH=solH)
    def lag(X,b,c0,fr,dm,cl):
        c=np.einsum('fij,j->fi',X[:,BI[b],:3,:3],c0)+X[:,BI[b],:3,3]; d=np.clip(spring(c,fr,dm)-c,-cl,cl); Y=X[:,BI[b]].copy(); Y[:,:3,3]+=d; return Y
    out['belly']=lag(XK,'spine',solK.J['sp1']+v(0,-14,3),1.05,.20,7.); out['pecsK']=lag(XK,'chest',solK.J['sp2']+v(0,-10,20),1.5,.22,3.); out['pecsH']=lag(XH,'chest',solH.J['sp2']+v(0,-6,16),2.4,.25,1.2)
    # tail: verlet chain with follow-through
    n=22; J=solH.J; tj=bodies.tail_joints(bodies.skeleton(ph),n,.78)*110.; seg=np.linalg.norm(np.diff(tj,axis=0),axis=1); Xp=XH[:,BI['pelvis']]; tails=np.zeros((NF,n+1,3))
    def guide(f):
        t=T[f]; s=np.linspace(0,1,n+1); w=np.stack([26*s**1.3*np.sin(1.35*t-3.2*s+.4),0*s,14*s**1.6*np.sin(1.05*t-2.5*s)],1); L=tj-tj[0]; L=L+w+np.stack([s*0+18*s**2,0*s,26*s**2],1); return tj[0]+L
    P=np.einsum('ij,nj->ni',Xp[0,:3,:3],guide(0))+Xp[0,:3,3]; Pv=P.copy()
    for f in range(NF):
        for sub in range(4):
            g=np.einsum('ij,nj->ni',Xp[f,:3,:3],guide(f))+Xp[f,:3,3]; vel=(P-Pv)*.985; Pv=P.copy(); P=P+vel+(g-P)*(.030*(1-.72*np.linspace(0,1,n+1))**1)[:,None]+v(0,0,-9.8)*(1/96)**2*.5
            P[:2]=g[:2]
            for it in range(14):
                d=P[1:]-P[:-1]; L=np.linalg.norm(d,axis=1); e=(d/L[:,None])*((L-seg)*.5)[:,None]; P[:-1]+=e; P[1:]-=e; P[:2]=g[:2]
        P[:,2]=np.maximum(P[:,2],ground(P[:,0],P[:,1])+2); tails[f]=P
    out['tail']=tails; out['tail0']=tj
    return out
def tail_xf(tj,tails):
    n=len(tj)-1; X=np.zeros((len(tails),n,4,4)); X[:,:,3,3]=1
    for f in range(len(tails)):
        up=v(1,0,0); d=nrm(np.diff(tails[f],axis=0)); d0=nrm(np.diff(tj,axis=0)); prev=None
        for i in range(n):
            h=v(1,0,0) if prev is None else prev; h=nrm(h-d[i]*(h@d[i])); prev=h; S=align(d0[i],v(1,0,0),d[i],h); X[f,i,:3,:3]=S; X[f,i,:3,3]=tails[f,i]-S@tj[i]
    return X
def ram(target):
    """target: [F,3] point aimed at (Kumbhakarna's chest). Archery phases keyed from biomechanics, not mocap."""
    p=bodies.PROP['R']; sc=SCALE['R']; sol=Solver(bodies.skeleton(p),sc); base=v(RAM[0],RAM[1],CAUSE_Z)
    yaw=ch([(0,172),(20.6,172),(22.4,140),(23.6,98),(30,96)])[:,0]
    st=lambda a,b,ya,yb:[(0,.01,a,ya),(22.1 if ya>150 and a[0]<0 else 21.6,22.7 if a[0]<0 else 22.15,b,yb)]
    fL=footsteps([(0,.01,(-.13,.02,0),165),(21.7,22.35,(-.02,.33,0),150)],T,.07); fR=footsteps([(0,.01,(.12,-.03,0),195),(22.4,23.05,(.02,-.30,0),92)],T,.06)   # left foot forward, right foot across the line
    root=np.stack([ch([(0,-.02),(22,-.06),(22.5,0),(30,0)])[:,0],ch([(0,0),(22,-.05),(22.7,.08),(23.4,.0),(25.4,-.01),(30,-.01)])[:,0],p['hip']*sc*ch([(0,.988),(21.6,.988),(23,.962),(30,.960)])[:,0]],1)+base
    root[:,2]+=.0035*np.sin(2*np.pi*.24*T)*(1-sm(25.2,25.8,T)); breath=1.0*np.sin(2*np.pi*.24*T)*(1-sm(25.0,25.6,T))
    draw=ch([(0,0),(T_DRAW0,0),(24.2,.28),(24.9,.80),(T_DRAW1,.985),(27,1.0),(T_REL,1.0),(30,1.0)])[:,0]; post=np.where(T>=T_REL,T-T_REL,0); d_s=np.where(T<T_REL,draw,np.exp(-post*9)*np.cos(post*62)*.10*(post>0.0))
    X=np.zeros((NF,len(BN),4,4)); bow=[];nock=[];axes=[];JR=[]
    raiseb=ch([(0,0),(22.9,0),(24.1,1.04),(24.7,1),(30,1)])[:,0]; reach=ch([(0,0),(21.0,0),(21.75,1),(21.95,1),(22.75,0),(30,0)])[:,0]; hold=ch([(0,0),(21.9,0),(T_NOCK,1),(30,1)])[:,0]; rec=sm5(T_REL,T_REL+.38,T)
    for f in range(NF):
        t=T[f]; R0=eul(0,yaw[f],0); tw=sm(22.8,24.6,t)
        S,P=sol.torso(root[f],R0,(1.5+breath[f]*.5-2.5*tw,0,-2.5*tw),(2,0,0),(2-3*tw,lerp(0,84,sm(22.6,23.9,t)),0),shr=(3*tw,5*tw),shf=(0,-14*draw[f]))
        aim=nrm(target[f]-(P['shoL']*.5+P['shoR']*.5+v(0,0,.06))); up=v(0,0,1); side=nrm(np.cross(aim,up)); upb=np.cross(side,aim)
        low=P['shoL']+R0@v(.16,-.10,-.50); high=P['shoL']+aim*(.305*sc+.02)*.985; mid=P['shoL']+R0@v(.05,-.40,-.24); rb=raiseb[f]
        L=lerp(low,mid,sm(21.9,22.8,t)); L=lerp(L,high,rb); L=L+up*(-.02)*rec[f]
        ax=nrm(lerp(nrm(R0@v(.10,-.62,1.0)),nrm(upb+side*.10),sm(22.2,24.2,t))); fw=nrm(lerp(R0@v(.25,-1,-.35),aim,sm(22.2,24.0,t))); fw=nrm(fw-ax*(fw@ax))
        grip=L+fw*.085; bow.append(grip); axes.append((ax,fw))
        ns=grip-fw*(.165+.0); full=grip-aim*.70; nk=lerp(ns,ns-fw*.535,draw[f]); nock.append(nk)
        dq=P['shoR']+R0@v(.05,.15,.20); idle=P['shoR']+R0@v(-.10,-.05,-.52); h=lerp(idle,dq,reach[f]); drw=nk-fw*.075-up*.02+side*.015; h=lerp(h,drw,hold[f]); follow=P['shoR']-fw*.36+up*.02+side*.10; h=lerp(h,follow,rec[f])
        sol.arm(S,P,'L',L,nrm(-up*.9+side*.6 if rb>.3 else R0@v(.7,.6,-.4)),curl=.62,hdir=nrm(fw*.8+side*-.2-ax*.15) ,palm=nrm(side*-1. if 0 else -side*.2-ax*0+np.cross(fw,ax)*(-1)))
        pr=nrm(lerp(R0@v(-.5,.8,-.3),-fw*.8+up*.42+side*.3,sm(22.2,24,t)))
        if hold[f]>.5 and rec[f]<.9: sol.arm(S,P,'R',h,pr,curl=lerp(.60,.25,rec[f]),hdir=nrm(fw+up*.05),palm=nrm(-side*1.0+fw*0) )
        else: sol.arm(S,P,'R',h,pr,curl=.28+.3*reach[f])
        for q,F in (('L',fL),('R',fR)): sol.leg(S,P,q,base+F[0][f]+v(0,0,p['ank']*sc),F[1][f],F[2][f]*.6,eul(0,F[1][f],0)@v(0,-1,.1))
        X[f]=sol.finish(S,P); JR.append(P)
    return dict(X=X,sol=sol,bow=np.array(bow),ax=np.array([a for a,_ in axes]),fw=np.array([b for _,b in axes]),nock=np.array(nock),draw=draw,string=d_s,J=JR,hold=hold)
def shake():
    """handheld-free ground shake only on footfalls and the spear break; distance-delayed"""
    ev=[(T_FOOT+.05,1.),(T_FOOT2+.12,.55),(6.75+.15,.30),(T_LAND+.18,.55),(T_BREAK+.2,.42)]; a=np.zeros(NF)
    for t0,s in ev: a+=s*np.where(T>=t0,(1-np.exp(-(T-t0)*40))*np.exp(-(T-t0)*4.2),0)
    n=lambda s:sum(np.sin(2*np.pi*fq*T+ph)*am for fq,ph,am in zip((5.1,7.7,10.3),np.random.RandomState(s).uniform(0,6.28,3),(1,.6,.35)))
    return a,np.stack([a*n(i) for i in range(1,5)],1)
