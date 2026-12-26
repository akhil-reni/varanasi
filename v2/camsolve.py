"""Solve the reference camera from hand-measured landmarks (pixels in a 960x540 frame). World: tower tip (0,0,65), +Y toward the sun."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import numpy as np, sys
sys.path.insert(0,(LANKA+'/src'))
FPX=747.
O={}
def ob(n,d): O[n]={t:p for t,p in d.items()}
ob('waist',{3:(676,20),4:(625,112),5:(586,212),6:(560,285),7:(546,300),8:(535,311),9:(511,301),10:(470,282),11:(396,226),12:(236,128),13:(66,20)})
ob('knee',{2:(850,80),3:(771,166),4:(735,262),5:(716,347),6:(703,395),7:(691,420),8:(672,421),9:(651,401),10:(605,387),11:(516,312),12:(395,240),13:(261,145),14:(35,66)})
ob('ank',{1:(760,72),2:(673,147),3:(614,231),4:(580,317),5:(564,412),6:(550,467),7:(546,487),8:(537,484)})
ob('tip',{13:(871,240),14:(727,188),15:(608,162),16:(546,158),17:(522,152),18:(527,148),19:(533,147),20:(530,142),21:(526,140),22:(520,135),23:(512,138),24:(502,140),25:(492,147),26:(483,153),27:(470,157),28:(457,150),29:(445,140)})
ob('base',{15:(590,285),16:(530,290),17:(505,290),18:(510,300),19:(515,320),20:(512,342),21:(505,385),22:(498,420)})
ob('Kf',{14:(865,245),15:(730,231),16:(660,234),17:(632,232),18:(634,238),19:(636,244),20:(638,250),21:(630,256),22:(628,263),23:(628,274),24:(628,288),25:(628,300),26:(632,316),27:(636,336),28:(630,349),29:(625,367)})
ob('Kh',{18:(632,146),20:(630,145),22:(627,147),24:(622,163),26:(622,178),28:(620,196),29:(618,216)})
ob('sun',{14:(878,198),15:(744,176),16:(674,180),17:(647,179),18:(648,181),19:(648,185),20:(645,188),21:(637,190),22:(637,196),23:(630,203)})
ob('crag',{6:(690,292),8:(680,285),9:(684,281),10:(680,270),11:(676,257),12:(560,185)})
NT=30
def proj(P,c):
    x,y,z,yw,pt=c; d=P-np.array([x,y,z]); s,k=np.sin(yw),np.cos(yw); r=d[0]*k-d[1]*s; f=d[0]*s+d[1]*k; u=d[2]; cp,sp=np.cos(pt),np.sin(pt); F=f*cp+u*sp; U=u*cp-f*sp; F=max(F,1.); return np.array([480+FPX*r/F,270-FPX*U/F])
D2R=np.pi/180
def init():
    k=np.array([(0,60,-560,20,-52,-14),(6,71,-517,30,-52,2),(12,80,-480,30,-44,1),(14,72,-424,28,-28,-3),(17,57,-335,28,-12.7,-3),(20,38,-242,33,-12,-2.4),(22,26,-168,40,-12,-2),(24,14,-90,49,-12,1),(26,8,-45,55,-11,3),(29,4.3,-20,60,-11,3.6)],float); t=np.arange(NT); C=np.stack([np.interp(t,k[:,0],k[:,i]) for i in range(1,6)],1); C[:,3:]*=D2R; return C
L0=dict(waist=(-22,-427,50),knee=(0,-415,30),ank=(-20,-410,18),tip=(0,0,65),base=(-6,0,0),Kf=(17,567,23),Kh=(17,567,135),crag=(-150,-200,90))
free=['waist','knee','ank','Kf','Kh','crag','base']; sd=dict(waist=40,knee=40,ank=40,Kf=25,Kh=25,crag=80,base=3)
SC=np.array([1,1,1,D2R*.5,D2R*.5])
sel=np.sin(4.*D2R)
def unpack(p): C=C0+p[:NT*5].reshape(NT,5)*SC; L=dict((k,np.array(v,float)) for k,v in L0.items()); q=p[NT*5:].reshape(-1,3); [L.__setitem__(k,L[k]+q[i]*2) for i,k in enumerate(free)]; return C,L
def res(p):
    C,L=unpack(p); r=[]
    for n,d in O.items():
        w={'sun':.5,'crag':.12,'Kh':.5,'base':.35}.get(n,.6)
        for t,o in d.items():
            P=C[t,:3]+np.array([0,np.cos(4*D2R),sel])*1e5 if n=='sun' else L[n]; e=(proj(P,C[t])-o)*w
            if n=='sun': e[1]*=.4
            r+=list(np.arcsinh(e/12)*12)
    dd=np.diff(C,3,axis=0)/np.array([4.,4.,1.2,2.2*D2R,2.2*D2R]); r+=list(dd.ravel()*1.5); r+=list((np.diff(C,2,axis=0)/np.array([14,14,5,9*D2R,9*D2R])).ravel())
    r+=list(((C-C0)[:, :3]/np.array([14,14,7])).ravel()*.35); r+=list(((C-C0)[:7,3]/(2*D2R)))
    for k in free: r+=list((L[k]-np.array(L0[k]))/sd[k])
    a,b,c=L['waist'],L['knee'],L['ank']; r+=[(np.linalg.norm(a-b)-32)/1.5,(np.linalg.norm(b-c)-27)/1.5]
    for t,d in {15:394,18:320,20:245,21:200,22:168,23:125,24:88,25:63,26:44,27:33,28:25,29:20.5}.items(): r.append(np.log(np.linalg.norm(L['tip']-C[t,:3])/d)/.04)
    for t,d in {4:134,6:130,8:124,10:119,12:112}.items(): r.append(np.log(np.linalg.norm(L['waist']-C[t,:3])/d)/.04)
    for t,h in {22:114.,29:114.}.items(): r.append((L['Kh'][2]-L['Kf'][2]-h)/3); r.append((L['Kh'][1]-L['Kf'][1])/4.)
    return np.array(r)
C0=init(); p=np.zeros(NT*5+3*len(free)); lam=1.; r=res(p); S=r@r
for it in range(60):
    J=np.zeros((len(r),len(p)))
    for i in range(len(p)): q=p.copy(); q[i]+=1e-3; J[:,i]=(res(q)-r)/1e-3
    A=J.T@J; g=J.T@r; ok=False
    for _ in range(8):
        dp=-np.linalg.solve(A+lam*np.diag(np.diag(A)+1e-3),g); r2=res(p+dp)
        if r2@r2<S: ok=True; break
        lam*=4
    if not ok: break
    dS=S-r2@r2; p=p+dp; r=r2; S=r2@r2; lam=max(lam/6,1e-7)
    if dS<1e-3*S: break
C,L=unpack(p); print('cost',S,'it',it)
for n,d in O.items():
    e=[np.linalg.norm(proj(C[t,:3]+np.array([0,np.cos(4*D2R),sel])*1e5 if n=='sun' else L[n],C[t])-o) for t,o in d.items()]; print(n,'mean px %.1f max %.1f'%(np.mean(e),max(e)))
for k in L: print(k,np.round(L[k],1))
for t in range(NT): print(t,np.round(C[t,:3],1),np.round(C[t,3:]/D2R,1))
np.savez('cam.npz',C=C,**{'L_'+k:v for k,v in L.items()})
