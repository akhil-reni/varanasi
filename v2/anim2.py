"""Poses matched to the clip, in the solved camera frame."""
import numpy as np, math, core, bodies
from core import *
from cam2 import *
import anim
def ch(k): a=pchip(k,T); return a
KSC=114/150.
def giants():
    out={}; ph,pk=bodies.PROP['H'],bodies.PROP['K']; sH=Solver(bodies.skeleton(ph),110.); sK=Solver(bodies.skeleton(pk),150.); o,R,F,Up=axes(8); R=nrm(R); F=nrm(v(F[0],F[1],0)); up=v(0,0,1)
    dirn=lambda r,u,f:nrm(R*r+up*u+F*f); XH=np.zeros((NF,len(BN),4,4)); XK=XH.copy(); JH=[];JK=[]
    pel=U(7,556,312,LEN:=float(np.linalg.norm(LM['waist']-CAM[fr(7),:3]))+3)
    yaw=lambda d:math.degrees(math.atan2(d[0],-d[1]))
    y0=yaw(dirn(.93,0,-.35)); drift=sm(0,12,T)
    a=ch([(0,(0,)),(5,(.05,)),(8,(.45,)),(11,(.95,)),(14,(1,)),(30,(1,))])[:,0]
    for f in range(NF):
        t=T[f]; br=.6*math.sin(t*1.1); root=pel+R*(-1.2+2.*drift[f])+up*(1.2*drift[f]); Rp=eul(4,y0-10+4*a[f],2); tw=-34-8*a[f]
        S,P=sH.torso(root,Rp,(-6-7*a[f]+br,tw,3),(2,14,0),(-4-3*a[f],26+4*a[f],0),shr=(6+5*a[f],4),shf=(-6*a[f],-14*a[f]))
        # far arm reaches forward to screen right, fist opening into a raised palm
        eL=P['shoL']+dirn(.62,-.60,-.25)*20; wL=lerp(P['shoL']+R*27+up*(-7.5)+F*(-12),P['shoL']+R*29+up*(1.5)+F*(-10),a[f]); hd=nrm(lerp(dirn(.75,.62,-.2),dirn(.52,.85,-.1),a[f])); sH.arm(S,P,'L',wL,-up*.9+R*.25-F*.3,curl=.95-.72*a[f],hdir=hd,palm=nrm(lerp(dirn(-.4,.6,-.6),dirn(-.70,.45,-.5),a[f])))
        wR=lerp(P['shoR']+R*(-27)+up*(-14)+F*(-14),P['shoR']+R*(-34)+up*(-12)+F*(-15),a[f]); sH.arm(S,P,'R',wR,-up*.8-F*.4+R*.1,curl=.85,hdir=dirn(-.85,-.40,-.2),palm=dirn(.3,-.8,-.4))
        k=.5*math.sin(t*.35)
        hL=P['hipL']; kn=hL+dirn(.86,-.52+.03*k,-.12)*sH.len('hipL','kneL'); an=kn+dirn(-.86,-.50-.03*k,.05)*sH.len('kneL','ankL'); sH.leg(S,P,'L',an,y0,72,R*1.-up*.3,toe=22)
        hR=P['hipR']; kn=hR+dirn(-.52,-.82,-.18)*sH.len('hipR','kneR'); an=kn+dirn(-.62,-.76,.02)*sH.len('kneR','ankR'); sH.leg(S,P,'R',an,y0-12,48,R*.8-up*.5,toe=25)
        XH[f]=sH.finish(S,P); JH.append(P)
        # Kumbhakarna, local coordinates (scaled 0.76 by the parent); mid-stride with the slab overhead
        b=sm(13,30,T)[f]; st=sm(19,27,t); Rk=eul(4,6-10*b,-3+4*b); S,P=sK.torso(v(0,0,.455*150*1.0+1.5*math.sin(t*.9)),Rk,(6,-6*b,-3+5*b),(4,0,0),(8,0,0),shr=(16,16),shf=(4,4)); c=P['neck']+v(0,-10,60-3*b); tilt=math.radians(-2+16*b); sd=v(math.cos(tilt),0,-math.sin(tilt))
        for q,s in(('L',1),('R',-1)): sK.arm(S,P,q,c+sd*s*36-v(0,0,17),v(s*1.,.2,-.5),curl=.25,hdir=nrm(v(s*.1,.25,1)),palm=nrm(v(-s*.25,-.1,1)))
        sK.leg(S,P,'L',v(17+4*b,2,.050*150),12,0,v(.35,-1,.1)); sK.leg(S,P,'R',v(-20-9*b,34,24+10*b),-22,46,v(-.75,-1,.05),toe=12); XK[f]=sK.finish(S,P); JK.append(P); out.setdefault('slab',[]).append((c+v(0,0,0),tilt))
    out.update(XH=XH,XK=XK,JH=JH,JK=JK,solH=sH,solK=sK); out['belly']=XK[:,BI['spine']]; out['pecsK']=XK[:,BI['chest']]; out['pecsH']=XH[:,BI['chest']]
    tj=bodies.tail_joints(bodies.skeleton(ph),6,.78)*110.; out['tail0']=tj; out['tail']=np.repeat(tj[None],NF,0); return out
def smoothpath(p,n):
    p=np.asarray(p,float); d=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]); s=np.linspace(0,d[-1],n); m=np.zeros_like(p); m[1:-1]=(p[2:]-p[:-2])/(d[2:]-d[:-2])[:,None]; m[0]=(p[1]-p[0])/(d[1]-d[0]); m[-1]=(p[-1]-p[-2])/(d[-1]-d[-2]); i=np.clip(np.searchsorted(d,s,side='right')-1,0,len(p)-2); h=(d[i+1]-d[i])[:,None]; u=((s-d[i])[:,None])/h
    return (1+2*u)*(1-u)**2*p[i]+u*(1-u)**2*h*m[i]+u*u*(3-2*u)*p[i+1]+u*u*(u-1)*h*m[i+1]
def tails():
    """two sculpted states of the long tail, unprojected from the clip; blended with shape keys"""
    A4=[(545,205,134),(470,190,136),(400,146,136),(300,158,128),(205,215,116),(140,305,104),(108,400,96),(96,500,92)]
    L4=[(0,395,100),(60,350,106),(140,322,114),(220,306,122),(320,282,130),(430,240,138),(540,190,143)]
    R0=[(626,216,128),(690,192,126),(760,184,124),(840,190,122),(920,220,120),(1010,268,118),(1090,300,116),(1150,270,116),(1180,220,116)]
    R1=[(398,230,118),(476,230,114),(556,252,110),(626,298,107),(686,326,105),(742,328,103),(800,300,102),(838,252,101),(872,226,101),(908,224,101)]
    f=lambda t,q:np.array([U(t,x,y,d) for x,y,d in q]); return smoothpath(f(4.9,A4),90),smoothpath(f(4.2,L4),70),smoothpath(f(5,R0),150),smoothpath(f(11,R1),150)
def ram():
    core.RAM[:]=[0,0,0]; anim.RAM=core.RAM; anim.CAUSE_Z=63.05; anim.T_REL=29.95
    for k,x in dict(T_NOCK=22.8,T_DRAW0=26.4,T_DRAW1=28.2).items(): setattr(anim,k,x)
    tgt=np.repeat(v(900,330,150)[None],NF,0); return anim.ram(tgt)
