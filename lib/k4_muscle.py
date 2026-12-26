"""muscles under Kumbhakarna's skin. Every muscle is a chain of round cones (origin, belly, insertion) lying on the posed body; the skin is pushed out to the muscle surface and drawn into the grooves between
muscles. They shorten and swell with the pose and tighten with the load.  m=Muscles(h); P=m.shape(Yb, P, N, idx, load): Yb posed base skin [NB,3] metres, P points on that skin"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/')+a for a in('lib','v3','v2','src')]
import numpy as np, numba as nb
from core import v,nrm,sm; from mh import BODY,normals
NB=13380
# node: (region, along, angle, radius, how far it stands above the plain skin); angle 0 front, 90 outside, 180 back, -90 inside. regions: U upper arm, F forearm, H thigh, C lower leg, T trunk (height as fraction pelvis..neck)
A={ 'deltA':('delt',[('U',-.14,25,0.029,0.007),('U',.05,30,0.045,0.028),('U',.26,55,0.038,0.023),('U',.50,85,0.013,0.002)]),
 'deltM':('delt',[('U',-.20,90,0.027,0.011),('U',.02,90,0.052,0.037),('U',.24,90,0.043,0.030),('U',.52,90,0.013,0.003)]),
 'deltP':('delt',[('U',-.14,150,0.029,0.009),('U',.05,145,0.045,0.030),('U',.25,125,0.038,0.023),('U',.50,96,0.013,0.002)]),
 'bicL':('bic',[('U',.22,22,0.018,0.002),('U',.45,24,0.035,0.024),('U',.66,18,0.037,0.029),('U',.93,5,0.013,0.001)]),
 'bicS':('bic',[('U',.22,-22,0.018,0.002),('U',.45,-20,0.035,0.022),('U',.66,-14,0.037,0.026),('U',.93,-3,0.013,0.001)]),
 'brach':('brach',[('U',.48,68,0.013,0.004),('U',.70,62,0.022,0.013),('U',.92,48,0.014,0.005)]),
 'triLong':('triL',[('U',.02,-150,0.024,0.010),('U',.28,-155,0.046,0.041),('U',.54,-160,0.048,0.046),('U',.80,-172,0.020,0.007)]),
 'triLat':('triO',[('U',.12,140,0.022,0.010),('U',.34,142,0.044,0.041),('U',.56,146,0.042,0.036),('U',.82,168,0.017,0.005)]),
 'triMed':('triM',[('U',.55,-118,0.020,0.007),('U',.74,-128,0.029,0.017),('U',.93,-145,0.015,0.004)]),
 'olec':('olec',[('U',.95,180,.013,.006),('F',.0,180,.014,.019),('F',.09,172,.011,.006)]),
 'epiM':('olec',[('F',-.01,-95,.013,.009),('F',.03,-95,.012,.007)]),
 'brrad':('brrad',[('U',.80,72,0.017,0.007),('F',.05,72,0.033,0.029),('F',.24,64,0.040,0.039),('F',.52,48,0.021,0.013),('F',.86,42,0.009,0.000)]),
 'ext':('ext',[('F',.0,115,0.017,0.008),('F',.17,122,0.035,0.034),('F',.36,126,0.033,0.029),('F',.62,132,0.017,0.008),('F',.90,150,0.008,0.000)]),
 'extU':('extU',[('F',.08,160,0.017,0.008),('F',.26,162,0.028,0.023),('F',.48,166,0.021,0.013),('F',.86,172,0.009,0.001)]),
 'flex':('flex',[('F',.0,-72,0.021,0.010),('F',.16,-58,0.040,0.039),('F',.36,-42,0.035,0.029),('F',.64,-22,0.017,0.008),('F',.90,-5,0.008,0.001)]),
 'flexU':('flexU',[('F',.04,-118,0.019,0.010),('F',.22,-118,0.033,0.031),('F',.46,-116,0.024,0.016),('F',.84,-125,0.009,0.001)]),
 'styU':('sty',[('F',.93,160,.010,.007),('F',.97,160,.010,.006)]), 'styR':('sty',[('F',.93,20,.010,.004),('F',.98,20,.010,.004)]),
 # trunk
 'pecC':('pec',[('T',0.875,12,0.02,0.004),('T',0.85,28,0.034,0.018),('T',0.815,46,0.034,0.014),('U',0.22,-18,0.014,0)]),
 'pecS':('pec',[('T',.785,8,.0253,.0100),('T',.765,27,.0483,.0375),('T',.785,46,.0440,.0230),('U',.23,-22,.0160,0)]),
 'pecL':('pec',[('T',.690,11,0.023,0.007),('T',.680,30,0.041,0.033),('T',.725,54,0.039,0.027),('U',.25,-30,0.015,0.000)]),
 'lat1':('lat',[('T',.28,166,0.020,0.002),('T',.44,140,0.038,0.019),('T',.60,116,0.052,0.041),('T',.71,108,0.049,0.041),('U',.10,-140,0.020,0.005)]),
 'lat2':('lat',[('T',.40,166,0.020,0.004),('T',.55,142,0.040,0.024),('T',.67,124,0.052,0.041),('T',.755,118,0.045,0.036),('U',.10,-160,0.020,0.005)]),
 'teres':('teres',[('T',.655,146,.020,.010),('T',.75,132,.030,.022),('U',.06,-172,.020,.008)]),
 'infra':('infra',[('T',.79,163,.018,.006),('T',.80,148,.032,.020),('U',-.06,165,.020,.008)]),
 'scapS':('bone',[('T',.855,163,.009,.005),('T',.885,146,.010,.008),('U',-.20,130,.010,.007)]),
 'scapM':('rhom',[('T',0.86,166,0.018,0.008),('T',0.76,164,0.02,0.012),('T',0.67,156,0.018,0.01)]),
 'trapU':('trap',[('T',1.10,158,.026,.010),('T',1.035,140,.040,.034),('T',.975,122,.040,.036),('U',-.26,110,.018,.010)]),
 'trapF':('trap',[('T',1.08,122,0.022,0.004),('T',1.02,106,0.034,0.018),('T',0.965,96,0.03,0.02),('U',-0.24,78,0.014,0.006)]),
 'trapM':('trap',[('T',.965,171,.026,.012),('T',.945,155,.034,.024),('T',.915,138,.028,.018)]),
 'trapL':('trap',[('T',0.5,172,0.02,0.008),('T',0.64,169,0.028,0.016),('T',0.8,163,0.032,0.02)]),
 'erec':('erec',[('T',.10,163,.028,.014),('T',.25,162,.034,.022),('T',.42,163,.030,.018),('T',.58,166,.022,.010)]),
 'ser1':('ser1',[('T',0.702,98,0.016,0.026),('T',0.678,82,0.023,0.044),('T',0.656,66,0.018,0.036),('T',0.64,54,0.012,0.018)]),
 'ser2':('ser2',[('T',0.642,98,0.016,0.026),('T',0.618,82,0.023,0.042),('T',0.596,66,0.018,0.033),('T',0.58,54,0.012,0.018)]),
 'ser3':('ser3',[('T',0.582,100,0.016,0.026),('T',0.558,84,0.023,0.04),('T',0.536,68,0.018,0.03),('T',0.52,56,0.012,0.018)]),
 'ser4':('ser4',[('T',0.522,102,0.016,0.026),('T',0.498,86,0.023,0.038),('T',0.476,70,0.018,0.027),('T',0.46,58,0.012,0.018)]),
 'roll':('core',[('T',.115,40,.05,.030),('T',.120,75,.055,.034),('T',.130,112,.055,.032),('T',.135,148,.040,.018)]),

 'belly0':('core',[('T',0.05,0,0.085,0.034),('T',0.16,0,0.115,0.066),('T',0.31,0,0.118,0.06),('T',0.47,0,0.095,0.032),('T',0.6,0,0.05,0.008)]),
 'belly1':('core',[('T',0.05,28,0.085,0.036),('T',0.16,30,0.115,0.066),('T',0.31,30,0.118,0.06),('T',0.47,30,0.095,0.034),('T',0.6,30,0.05,0.01)]),
 'belly2':('core',[('T',0.06,62,0.078,0.03),('T',0.17,62,0.102,0.052),('T',0.32,62,0.105,0.048),('T',0.47,64,0.09,0.034),('T',0.6,66,0.06,0.016)]),
 'belly3':('core',[('T',.08,95,.070,.022),('T',.19,95,.090,.042),('T',.33,95,.095,.042),('T',.47,95,.085,.034),('T',.60,95,.06,.020)]),
 'belly4':('core',[('T',.09,128,.060,.018),('T',.20,128,.075,.032),('T',.33,128,.080,.032),('T',.47,128,.070,.024),('T',.58,125,.05,.012)]),
 'scm':('scm',[('T',.905,7,.012,.006),('T',.985,32,.017,.014),('T',1.09,72,.018,.012)]),
 'clav':('bone',[('T',0.915,10,0.01,0.005),('T',0.93,30,0.01,0.006),('T',0.925,48,0.009,0.002)]),
 'neck':('neckm',[('T',0.95,78,0.05,0.014),('T',1.04,88,0.055,0.016),('T',1.12,100,0.05,0.012),('T',1.18,110,0.04,0.004)]),
 'neckB':('neckm',[('T',.98,150,.050,.020),('T',1.07,155,.055,.030),('T',1.15,160,.045,.020)]),
 'wrA':('wrist',[('F',0.5,20,0.026,0),('F',0.74,20,0.028,0.004),('F',0.92,20,0.027,0.008),('F',1.06,20,0.022,0.006)]), 'wrB':('wrist',[('F',0.5,110,0.026,0),('F',0.74,110,0.028,0.004),('F',0.92,110,0.027,0.008),('F',1.06,110,0.022,0.006)]),
 'wrC':('wrist',[('F',0.5,-160,0.026,0),('F',0.74,-160,0.028,0.004),('F',0.92,-160,0.027,0.008),('F',1.06,-160,0.022,0.006)]), 'wrD':('wrist',[('F',0.5,-70,0.026,0),('F',0.74,-70,0.028,0.004),('F',0.92,-70,0.027,0.008),('F',1.06,-70,0.022,0.006)]),
 'anA':('ankle',[('C',0.5,50,0.036,0.002),('C',0.72,50,0.036,0.008),('C',0.9,50,0.034,0.01),('C',1.02,50,0.028,0.004)]), 'anB':('ankle',[('C',0.5,-50,0.036,0.002),('C',0.72,-50,0.036,0.008),('C',0.9,-50,0.034,0.01),('C',1.02,-50,0.028,0.004)]),
 'anC':('ankle',[('C',0.5,125,0.036,0.002),('C',0.72,125,0.036,0.008),('C',0.9,125,0.034,0.01),('C',1.02,125,0.028,0.004)]), 'anD':('ankle',[('C',0.5,-125,0.036,0.002),('C',0.72,-125,0.036,0.008),('C',0.9,-125,0.034,0.01),('C',1.02,-125,0.028,0.004)]),
 # hip and leg
 'glut':('glut',[('T',.075,140,.050,.018),('H',-.02,158,.066,.034),('H',.12,140,.050,.024),('H',.26,105,.018,.002)]),
 'glutM':('glutM',[('T',.10,95,0.0360,0.0112),('H',-.05,92,0.0440,0.0182),('H',.10,90,0.0220,0.0042)]),
 'rect':('rect',[('H',.06,8,0.0209,0.0024),('H',.34,6,0.0437,0.0168),('H',.62,3,0.0399,0.0156),('H',.88,0,0.0133,0.0012)]),
 'vlat':('vlat',[('H',.12,72,0.0247,0.0048),('H',.38,64,0.0475,0.0192),('H',.64,54,0.0418,0.0168),('H',.87,38,0.0152,0.0036)]),
 'vmed':('vmed',[('H',.36,-42,0.0228,0.0044),('H',.66,-46,0.0380,0.0143),('H',.84,-42,0.0285,0.0110),('H',.95,-30,0.0114,0.0011)]),
 'addu':('addu',[('H',.04,-85,0.0324,0.0021),('H',.26,-86,0.0432,0.0036),('H',.52,-84,0.0270,0.0015)]),
 'hamL':('hamL',[('H',.12,158,0.0228,0.0036),('H',.42,154,0.0399,0.0144),('H',.70,148,0.0304,0.0096),('H',.97,132,0.0114,0.0024)]),
 'hamM':('hamM',[('H',.12,-158,0.0228,0.0036),('H',.42,-154,0.0399,0.0132),('H',.70,-146,0.0285,0.0084),('H',.97,-130,0.0114,0.0024)]),
 'pat':('bone',[('H',.965,0,.022,.010),('C',.02,0,.020,.008),('C',.09,4,.012,.006)]),
 'gasM':('gasM',[('C',.0,-155,.016,.004),('C',.16,-148,.038,.032),('C',.33,-146,.040,.036),('C',.50,-160,.022,.012),('C',.74,178,.010,.002)]),
 'gasL':('gasL',[('C',.0,155,.016,.004),('C',.15,146,.036,.028),('C',.29,146,.036,.030),('C',.45,158,.020,.010),('C',.74,178,.010,.002)]),
 'sol':('sol',[('C',.30,102,0.021,0.009),('C',.50,112,0.029,0.018),('C',.70,140,0.017,0.006)]), 'solM':('sol',[('C',.32,-98,0.021,0.009),('C',.52,-108,0.029,0.018),('C',.70,-140,0.017,0.006)]),
 'tib':('tib',[('C',.07,28,0.018,0.009),('C',.26,34,0.034,0.024),('C',.50,26,0.023,0.012),('C',.82,5,0.010,0.002)]),
 'per':('per',[('C',.08,78,0.017,0.006),('C',.28,76,0.026,0.018),('C',.55,84,0.017,0.007)])}
LOAD={'triL':1.,'triO':1.,'triM':1.,'trap':1.,'delt':.7,'lat':.4,'rect':.5,'vlat':.5,'vmed':.5}          # who carries the stone
@nb.njit(parallel=True,fastmath=True,cache=True)
def field(P,cs,ci,SA,SB,RA,RB,G,ng,kin,kout):
    n=len(P); o=np.empty(n)
    for i in nb.prange(n):
        if cs[i+1]==cs[i]: o[i]=9.; continue
        acc=np.zeros(ng)
        for c in range(cs[i],cs[i+1]):
            s=ci[c]; ax=SB[s,0]-SA[s,0]; ay=SB[s,1]-SA[s,1]; az=SB[s,2]-SA[s,2]; px=P[i,0]-SA[s,0]; py=P[i,1]-SA[s,1]; pz=P[i,2]-SA[s,2]; u=(px*ax+py*ay+pz*az)/(ax*ax+ay*ay+az*az+1e-12); u=min(1.,max(0.,u)); dx=px-u*ax; dy=py-u*ay; dz=pz-u*az; w=u*u*(3-2*u)*.5+u*.5; d=np.sqrt(dx*dx+dy*dy+dz*dz)-(RA[s]*(1-w)+RB[s]*w); acc[G[s]]+=np.exp(-d/kin)
        t=0.
        for g in range(ng):
            if acc[g]>0: t+=np.exp(kin*np.log(acc[g])/kout)
        o[i]=-kout*np.log(t+1e-300)
    return o
def catmull(Q,m):
    """[k,3] -> k-1 spans of m pieces"""
    X=np.concatenate([2*Q[:1]-Q[1:2],Q,2*Q[-1:]-Q[-2:-1]]); o=[]
    for i in range(1,len(X)-2):
        for u in np.arange(m)/m: a,b,c,d=X[i-1:i+3]; o.append(.5*((2*b)+(-a+c)*u+(2*a-5*b+4*c-d)*u*u+(-a+3*b-3*c+d)*u**3))
    o.append(Q[-1]); return np.array(o)
class Muscles:
    def __init__(s,h,SC,m=4):
        s.h,s.SC,s.m=h,SC,m; V=h.V[:NB]; J=h.J; s.V=V; s.N=nrm(normals(V,BODY)); s.G=sorted({g for g,_ in A.values()}); W=h.W[:NB]; wt=lambda *n:sum(W[:,h.bi[k]] for k in h.names if k.startswith(n)); used=np.zeros(NB,bool); used[np.unique(BODY)]=1
        arm=wt('upperarm','lowerarm','shoulder01','wrist'); leg=wt('upperleg','lowerleg'); s.head=wt('head','jaw','eye'); s.pz,s.nz=J['pelvis'][2],J['neck'][2]; s.nodes=[]; s.mus=[]; s.reg={}
        for sg,l,q in((1,'l-','L'),(-1,'r-','R')):
            up=nrm(J[l+'elbow']-J[l+'shoulder']); fo=nrm(J[l+'hand']-J[l+'elbow']); f=nrm(fo-up*(fo@up)); lat=np.cross(up,f); lat=lat if lat[0]*sg>0 else -lat; f2=nrm(-up+fo*(up@fo)); lat2=np.cross(fo,f2); lat2=lat2 if lat2@lat>0 else -lat2; s.reg['U'+q]=(J[l+'shoulder'],J[l+'elbow'],f,lat); s.reg['F'+q]=(J[l+'elbow'],J[l+'hand'],f2,lat2)
            for r,a,b in(('H','upper-leg','knee'),('C','knee','ankle')): d=nrm(J[l+b]-J[l+a]); f=nrm(v(0,-1,0)+d*d[1]); lt=np.cross(d,f); lt=lt if lt[0]*sg>0 else -lt; s.reg[r+q]=(J[l+a],J[l+b],f,lt)
            sel={'U':arm+wt('clavicle','spine01')*.0+wt('clavicle'),'F':arm,'H':leg+wt('pelvis','root','spine05'),'C':leg}
            for nm,(g,ns) in A.items():
                ids=[]
                for r,t,an,rad,pr in ns:
                    an=np.radians(an)
                    if r=='T':
                        z=s.pz+t*(s.nz-s.pz); c=v(0,np.interp(z,[s.pz,.45,s.nz,s.nz+.1],[-.01,0,.012,.0]),z); d=v(sg*np.sin(an),-np.cos(an),0); e=V-c; al=e@d; off=np.linalg.norm(e-al[:,None]*d,axis=1); k=used&(al>0)&(arm<.45)&(s.head<.7)
                    else:
                        a,b,f,lt=s.reg[r+q]; c=a+(b-a)*t; d=f*np.cos(an)+lt*np.sin(an); e=V-c; al=e@d; off=np.linalg.norm(e-al[:,None]*d,axis=1); k=used&(al>.004)&(al<.24)&(V[:,0]*sg>-.01)&(sel[r]>.25)
                    i=np.nonzero(k)[0]; i=i[np.argsort(off[i]+.05*np.maximum(0,al[i]-.2))[:5]]; w=1/(off[i]+.004); ids.append((i,w/w.sum(),rad,pr))
                s.mus.append((nm+q,g,sg,ids))
        q=lambda c,r:np.exp(-(((V-c)/r)**2).sum(1)); so=q(v(0,-.06,s.nz+.03),v(.13,.10,.055))+q(v(0,.0,s.nz+.06),v(.13,.13,.05))+1.*np.exp(-((V[:,2]-s.pz-.050)/.048)**2)*(arm<.3)
        for l,sg,Q in(('l-',1,'L'),('r-',-1,'R')): f=s.reg['U'+Q][2]; so=so+1.3*q(J[l+'elbow']+f*.045,np.array([.060]*3))+q(J[l+'ankle']+v(0,0,.0),np.array([.075]*3))+q(J[l+'hand'],np.array([.055]*3))+1.2*q(v(sg*.182,-.085,.650),np.array([.050,.06,.055]))+q(J[l+'knee']+v(0,.07,0),np.array([.06]*3))+q(J[l+'upper-leg']+v(-sg*.05,-.05,.0),np.array([.08,.09,.07]))
        so=so+q(v(0,-.13,s.pz+.045),v(.16,.10,.05))+.8*np.exp(-(V[:,0]/.022)**2)*(V[:,2]>s.pz+.25*(s.nz-s.pz))*(s.head<.5); s.soft=np.clip(so,0,1)
        s.gi={g:k for k,g in enumerate(s.G)}; s.L0=None; a,b,ra,rb,gr,own=s.chains(V,s.N,1.,0.); s.L0=s.len_
        s.rest=(a,b,ra,rb,gr,own); s.arm=arm; s.keep=np.clip(1.-s.head*1.6,0,1)*(1-np.clip(wt('finger','metacarpal')*1.5+.6*wt('wrist'),0,1))*(1-np.clip(wt('foot','toe')*1.5-.5,0,1)); [s.__setattr__('keep',.6*s.keep+.4*(__import__('k4_cloth').nbr(BODY,NB)@s.keep)) for _ in range(6)]
    def chains(s,Y,N,scale,load):
        a=[];b=[];ra=[];rb=[];gr=[];own=[]; s.len_=[]
        for j,(nm,g,sg,ids) in enumerate(s.mus):
            p=np.array([(Y[i]*w[:,None]).sum(0) for i,w,_,_ in ids]); n=nrm(np.array([(N[i]*w[:,None]).sum(0) for i,w,_,_ in ids])); r=np.array([x[2] for x in ids]); pr=np.array([x[3] for x in ids]); L=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()/scale; s.len_.append(L); f=1.
            if s.L0 is not None: f=np.clip((s.L0[j]/max(L,1e-6))**.45,.90,1.16)
            f*=1+.06*load*LOAD.get(g,0.); bel=np.clip(pr/.012,0,1); fr=1+(f-1)*bel; c=p-n*((r*fr-pr*fr)*scale)[:,None]; q=catmull(c,s.m); R=np.interp(np.arange(len(q))/s.m,np.arange(len(r)),r*fr)*scale
            a.append(q[:-1]); b.append(q[1:]); ra.append(R[:-1]); rb.append(R[1:]); gr+= [s.gi[g]]*(len(q)-1); own+=[j]*(len(q)-1)
        return np.concatenate(a),np.concatenate(b),np.concatenate(ra),np.concatenate(rb),np.array(gr),np.array(own)
    def bind(s,V,keep):
        """which cones can touch which point, decided once on the rest body -> CSR"""
        a,b,ra,rb,gr,own=s.rest; ab=b-a; cs=[0]; ci=[]; L2=(ab**2).sum(1)+1e-12
        for i in range(0,len(V),2000):
            p=V[i:i+2000]; u=np.clip(((p[:,None]-a[None])*ab[None]).sum(2)/L2,0,1); d=np.linalg.norm(p[:,None]-a[None]-u[...,None]*ab[None],axis=2)-(ra+rb)/2; k=(d<.05)&(keep[i:i+2000,None]>.02)
            for r in k: q=np.nonzero(r)[0]; ci.append(q); cs.append(cs[-1]+len(q))
        near=np.array([1.]); return np.array(cs),np.concatenate(ci).astype(np.int64)
    def shape(s,Yb,P,N,bd,keep,load=0.,A_=None,soft=None,rounds=3,scale=None,lo=-.009,hi=.085,groove=.45):
        """P on the plain posed skin -> on the muscled skin"""
        k=s.SC if scale is None else scale; Nb=nrm(normals(Yb,BODY)); a,b,ra,rb,gr,own=s.chains(Yb,Nb,k,load); P=P.copy(); P0=P; t=np.zeros(len(P))
        for it in range(rounds):
            f=field((P0+N*t[:,None]).astype(float),bd[0],bd[1],a,b,ra,rb,gr,len(s.G),.012*k,.0085*k); f=np.where(f>5*k,0,f); t=t-np.where(f<0,f,groove*np.minimum(f,.010*k))*.9; t=np.clip(t,lo*k,hi*k)
        t*=keep
        if A_ is not None:
            for _ in range(5): t=.5*t+.5*(A_@t)
            if soft is not None:
                for _ in range(45): t=t+soft*.9*(A_@t-t)
        return P0+N*t[:,None],t

class Flesh:
    """(posed base skin, load 0..1) -> muscled base skin [NB,3] (for cloth) and muscled fine skin (once subdivided)"""
    def __init__(s,h,SC):
        import skin3_v2 as skin3; from k4_cloth import nbr
        s.S=skin3.subdiv(1); s.m=m=Muscles(h,SC); s.k0=m.keep; s.b0=m.bind(h.V[:NB],s.k0); s.A0=nbr(BODY,NB); s.s0=m.soft; V=s.S@h.V[:NB]; s.k1=np.clip(s.S@m.keep,0,1); s.b1=m.bind(V,s.k1); s.A1=nbr(s.S.F,len(V)); s.s1=np.clip(s.S@m.soft,0,1)
    def __call__(s,Y,load=.5,base=True):
        y=s.S@Y; N=normals(y,s.S.F)
        for _ in range(4): N=nrm(.5*N+.5*(s.A1@N))
        y,s.t=s.m.shape(Y,y,N,s.b1,s.k1,load,s.A1,s.s1); return y[:NB]*1.,y          # the first NB points of the subdivided mesh are the base points
