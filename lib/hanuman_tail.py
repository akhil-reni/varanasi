"""One continuous tail, unprojected from pixel paths picked in the clip (960x540). A: base -> big loop on screen left; L: back again behind the rear leg; R: out at the waist to the tuft."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
from hanuman_body import *

import os
from anim2 import smoothpath
A={60:[(520,-70),(400,-75),(310,-50),(258,0),(225,50),(195,95),(180,130),(180,160),(195,195),(225,230),(240,260),(230,300),(205,325)],
90:[(500,66),(450,60),(400,57),(340,65),(290,83),(240,112),(195,155),(155,215),(135,260),(125,300),(130,340),(145,380),(147,400)],
110:[(495,108),(440,132),(390,143),(330,140),(270,158),(210,197),(170,245),(130,310),(110,350),(98,390),(100,440)],
130:[(495,195),(450,210),(400,222),(350,219),(300,218),(250,238),(200,270),(150,325),(110,380),(85,430),(72,480),(70,530)],
150:[(455,253),(410,268),(360,277),(300,282),(250,290),(205,315),(165,350),(120,400),(85,450),(62,490),(50,540),(50,590)],
170:[(440,283),(400,288),(350,298),(290,297),(235,307),(180,335),(130,372),(98,405),(62,470),(40,530),(30,600)],
222:[(420,297),(380,300),(340,306),(290,302),(250,305),(200,322),(150,360),(100,410),(55,470),(25,540),(15,610)],
270:[(300,236),(230,237),(170,234),(115,232),(60,245),(0,275),(-55,325),(-100,390),(-130,460),(-140,540)]}
Lf={60:[(20,232),(42,212),(60,195),(100,165),(150,145),(200,138),(280,130),(350,115),(420,93),(480,65),(545,35)],
90:[(-10,352),(20,330),(70,298),(130,273),(200,256),(280,238),(340,215),(400,193),(470,165),(520,140)],
110:[(-10,405),(20,388),(60,370),(110,350),(200,325),(270,310),(330,290),(390,262),(440,235),(490,212)],
130:[(10,470),(50,450),(90,435),(160,412),(230,393),(290,375),(350,350),(405,330),(460,305)],
150:[(10,525),(60,497),(100,480),(200,455),(270,430),(330,410),(390,385),(440,362)]}
Rt={90:[(640,64),(662,50),(700,27),(740,12),(800,5),(860,7),(920,25),(960,45)],
120:[(600,188),(615,180),(640,170),(680,157),(720,151),(780,151),(830,160),(880,178),(930,203),(960,217)],
150:[(572,293),(590,285),(620,272),(660,263),(700,262),(740,264),(780,273),(830,295),(880,322),(920,338),(960,343)],
185:[(550,327),(575,320),(600,314),(640,309),(680,308),(720,314),(760,328),(800,352),(840,378),(880,393),(920,398),(960,397)],
222:[(515,325),(540,320),(580,315),(640,314),(680,322),(720,342),(760,370),(800,395),(850,411),(890,413),(925,402),(944,382),(953,355),(958,318),(966,288),(988,268),(1016,262),(1046,266)],
250:[(440,296),(462,292),(500,287),(547,285),(612,287),(677,314),(742,359),(807,387),(850,389),(880,379),(899,360),(909,330),(920,297),(944,274),(972,266),(1002,270)],
270:[(405,252),(427,249),(470,247),(520,247),(560,258),(600,282),(640,310),(680,332),(720,344),(760,346),(800,335),(825,317),(838,295),(850,265),(875,243),(900,236),(930,238)],
300:[(248,145),(270,141),(310,138),(350,139),(390,151),(430,175),(470,202),(510,228),(550,245),(590,251),(630,249),(665,234),(690,215),(702,195),(725,170),(755,160),(805,171)],
320:[(105,45),(130,39),(182,34),(260,42),(325,74),(391,117),(456,156),(508,168),(560,159),(599,130),(618,98),(651,78),(716,107)],
340:[(-40,-80),(20,-85),(85,-80),(150,-48),(217,0),(263,33),(315,65),(367,79),(419,74),(465,49),(484,20),(510,3),(540,0),(601,33)]}
NA,NK,NL,NB,NR=170,60,130,60,240; NT=NA+NK+NL+NB+NR; CACHE=(LANKA+'/lib/hanuman_tail.npz')
def _rs(p,L=None,n=100):
    p=smoothpath(p,400); return p
def solve():
    h=human(); SC=110/h.H; J=h.J; V=h.V[:13380]; back=V[np.argmax(np.where((np.abs(V[:,0])<.02)&(np.abs(V[:,2]-J['pelvis'][2]-.065)<.02),V[:,1],-9))]
    nf=400; fs=np.arange(1,nf+1); B_=np.load((LANKA+'/lib/hanuman_bones.npz'))['M']; Ms=[B_[min(f,len(B_))-1] for f in fs]; root=np.array([h.at(M,'spine05',back)*SC for M in Ms]); out=np.array([(h.at(M,'root',back+v(0,.05,0))-h.at(M,'root',back)) for M in Ms]); out=nrm(out); wd=np.array([np.linalg.norm(root[f-1]-CAM[f-1,:3]) for f in fs]); pos=root-root[149]
    un=lambda f,q,d0,d1:np.array([U((f-1)/24,x,y,wd[f-1]+d0+(d1-d0)*(i/(len(q)-1))**.8) for i,(x,y) in enumerate(q)])
    KA={}
    for f,q in A.items(): w=un(f,q,-1,-34); r=root[f-1]; KA[f]=smoothpath(np.concatenate([[r-out[f-1]*1.5,r+out[f-1]*3.5+v(0,0,-.5)],w]),NA)
    KL={f:smoothpath(un(f,q,-30,6),NL) for f,q in Lf.items()}
    full={f:un(f,q,3,-15) for f,q in Rt.items()}; ref=smoothpath(full[270],600); al=lambda p:np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]); Lt=al(ref)[-1]; KR={}
    print('R lengths',{f:round(float(al(smoothpath(p,300))[-1]),1) for f,p in full.items()})
    rs2=smoothpath(full[222],600)
    for f,p in full.items():
        p=smoothpath(p,600)
        if f<200:                                     # continue off screen with the shape seen later
            s=al(p); L=s[-1]; b=al(rs2); k=np.searchsorted(b,L*b[-1]/Lt if 0 else L); p=np.concatenate([p,rs2[k+8::6]-rs2[min(k,599)]+p[-1]])
        KR[f]=smoothpath(p[::7],NR)
    KR[60]=KR[90]+(root[59]-root[89]); KL[190]=KL[150]+(root[189]-root[149])*.8; KL[270]=KL[150]+(root[269]-root[149])*.9; KA[330]=KA[270]+(root[329]-root[269]); KR[375]=KR[340]+(root[374]-root[339])
    def tm(K): k=sorted(K); a=np.stack([K[i] for i in k]).reshape(len(k),-1); return gsmooth(np.concatenate([pchip(list(zip(k,a)),fs.astype(float))]),.22).reshape(nf,-1,3)
    a,l,r=tm(KA),tm(KL),tm(KR); X=np.zeros((nf,NT,3)); t=(fs-1)/24
    hh=lambda p,q,tp,tq,n:(lambda s:(1+2*s)*(1-s)**2*p+s*(1-s)**2*tp+s*s*(3-2*s)*q+s*s*(s-1)*tq)(np.linspace(0,1,n+2)[1:-1,None])
    g=np.exp(-.5*(np.arange(-6,7)/3.)**2); g/=g.sum()
    for i in range(nf):
        ta,tl0,tl1,tr=a[i,-1]-a[i,-6],l[i,5]-l[i,0],l[i,-1]-l[i,-6],r[i,5]-r[i,0]; d1=np.linalg.norm(l[i,0]-a[i,-1]); lk=hh(a[i,-1],l[i,0],nrm(ta)*d1*1.8,nrm(tl0)*d1*1.8,NK)
        bh=root[i]+out[i]*4.5; d2=np.linalg.norm(r[i,0]-l[i,-1]); lb=hh(l[i,-1],r[i,0],nrm(tl1)*d2*1.2,nrm(tr)*d2*1.6,NB); lb+=np.sin(np.linspace(0,np.pi,NB))[:,None]*0
        x=np.concatenate([a[i],lk,l[i],lb,r[i]]); y=np.concatenate([np.repeat(x[:1],6,0),x,np.repeat(x[-1:],6,0)]); y=np.stack([np.convolve(y[:,k],g,'valid') for k in range(3)],1); y[-3:]=x[-3:]; y[:2]=x[:2]
        s=np.arange(NT); w=np.sin(s*.022-t[i]*1.1)*.28+np.sin(s*.05-t[i]*1.7)*.10; y[:,2]+=w*sm(0,60,s); X[i]=y            # slow travelling sway
    u=np.linspace(0,1,NR); s=np.arange(NT); r_=np.interp(s,[0,18,60,120,NA+NK,NT-NR,NT],[2.0,1.05,.42,.27,.25,.56,.52]); q=(s-(NT-NR))/NR; r_=r_+.85*np.exp(-((q-.880)/.050)**2)*(q<.880)+.85*np.exp(-((q-.880)/.060)**2)*(q>=.880); r_=r_*np.where(q>.97,np.sqrt(np.clip((1.004-q)/.034,0,1)),1)
    np.savez_compressed(CACHE,X=X.astype(np.float32),r=r_.astype(np.float32)); return X,r_
_T=None
def load():
    global _T
    if _T is None: d=np.load(CACHE); _T=(d['X'].astype(float),d['r'].astype(float))
    return _T
def tail_point(frame,s):
    """point on top of the tail's skin. frame 1-based (float ok). s: 0 where the tail leaves the waist on screen right .. 1 tip; the bare, ridable part is s 0..0.72. returns position, unit tangent (toward the tip), unit up"""
    X,r=load(); f=np.clip(frame-1,0,len(X)-1.001); i=int(f); p=X[i]*(1-f+i)+X[i+1]*(f-i); p=p[NT-NR:]; rr=r[NT-NR:]
    L=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]); x=np.clip(s,0,1)*L[-1]; at=lambda q:np.array([np.interp(q,L,p[:,k]) for k in range(3)]); tg=nrm(at(min(x+.8,L[-1]))-at(max(x-.8,0))); up=nrm(v(0,0,1)-tg*tg[2]); return at(x)+up*np.interp(x,L,rr),tg,up
if __name__=='__main__': X,r=solve(); print(X.shape,np.abs(np.diff(X,axis=0)).max((1,2)).round(2)[::30])
