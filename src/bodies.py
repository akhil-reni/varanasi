"""Original character anatomy as SDF muscle groups. All coordinates are fractions of body height; characters face -Y."""
import numpy as np, math
from core import *
PROP={
 'K':dict(hip=.455,tor=.335,nk=.035,hd=.150,shw=.158,ua=.185,fa=.165,ha=.125,hipw=.072,ank=.050,sh=.200,ft=.165,shd=.018,hfwd=.030),
 'H':dict(hip=.480,tor=.318,nk=.050,hd=.135,shw=.128,ua=.180,fa=.170,ha=.115,hipw=.052,ank=.042,sh=.215,ft=.155,shd=.020,hfwd=.020),
 'R':dict(hip=.520,tor=.300,nk=.050,hd=.130,shw=.108,ua=.165,fa=.145,ha=.108,hipw=.050,ank=.042,sh=.235,ft=.145,shd=.026,hfwd=.006),
 'V':dict(hip=.455,tor=.330,nk=.040,hd=.150,shw=.115,ua=.175,fa=.165,ha=.110,hipw=.052,ank=.040,sh=.205,ft=.155,shd=.020,hfwd=.025)}
def limbs(B,J,m,lean,claw=0):
    """m: mass multiplier; lean 0 (fat) .. 1 (cut muscle: smaller blends so forms separate)"""
    k=lerp(.020,.007,lean); g=lerp(.03,.012,lean)
    for q,s in (('L',1),('R',-1)):
        S,E,W=J['sho'+q],J['elb'+q],J['wri'+q]; d=nrm(E-S); f=nrm(W-E); up=v(0,-1,0); o=nrm(np.cross(d,up))*s; o=o if o[2]>0 else -o
        B.cap(S-d*.004,E,.0345*m,.0245*m,'uarm'+q,g); R=basis(d,up)
        for off in (-.017,.002,.018): B.ell(S+d*.030+o*.013*m*(1-abs(off)*25)+v(0,off*m*1.1,0),(.052*m,.019*m,.021*m),'uarm'+q,k*1.6,R)   # deltoid heads
        R=basis(d,up)                                                                                                             # columns: along, front, side
        B.ell(S+d*.105+up*.013*m,(.055,.0235*m,.0245*m),'uarm'+q,k*1.3,R); B.ell(S+d*.092-up*.016*m+o*.004,(.062,.0235*m,.027*m),'uarm'+q,k,R)  # biceps / triceps
        B.ell(S+d*.125-up*.013*m-o*.012,(.045,.014*m,.014*m),'uarm'+q,k,R)
        B.cap(E,W,.0245*m,.0160*m,'farm'+q,g); R=basis(f,up); B.ell(E+f*.045+o*.010+up*.004,(.055,.0215*m,.0225*m),'farm'+q,k,R); B.ell(E+f*.050-o*.009-up*.004,(.058,.020*m,.020*m),'farm'+q,k,R)
        B.ell(E-up*.012*m,(.014*m,)*3,'farm'+q,k)                                                                                # olecranon
        # hand
        KN=J['kn'+q]; ha=np.linalg.norm(J['tip'+q]-W); sc=ha/.108; hm=.85+.15*m; B.ell((W+KN)/2+f*.003,(.030*sc,.0235*sc*hm,.0115*sc*hm),'hand'+q,.010,R)
        B.cap(W,W+f*.02,.0135*m,.014*m,'hand'+q,.012)
        for i,(yo,ln,r) in enumerate(((-.0175,.93,.0062),(-.006,1.04,.0066),(.0055,1.0,.0063),(.0165,.82,.0055))):
            b=KN+up*(-yo)*sc*hm*1.05; m1=b+f*.031*sc*ln; m2=m1+f*.020*sc*ln-o*.003*sc; tp=m2+f*.015*sc*ln-o*.004*sc; r=r*sc*(.75+.25*m)
            B.cap(b-f*.012,b,r*1.15,r*1.12,'hand'+q,.006); B.cap(b,m1,r*1.1,r,'f1'+q,.004); B.cap(m1,m2,r*1.02,r*.92,'f2'+q,.002); B.cap(m2,tp,r*.92,r*(.72 if not claw else .5),'f2'+q,.002)
            B.ell(b+o*.004*sc,(r*1.15,)*3,'f1'+q,.004)
            if claw: B.cap(tp+o*.002,tp+f*.012*sc*claw-o*.004,r*.55,r*.12,'f2'+q,.001)
        t0,t1=J['th0'+q],J['th1'+q]; B.cap(t0,lerp(t0,t1,.5),.0095*sc*hm,.0078*sc*hm,'thumb'+q,.010); B.cap(lerp(t0,t1,.5),t1,.0078*sc*hm,.0058*sc*hm,'thumb'+q,.003)
        # leg
        H,N,A=J['hip'+q],J['kne'+q],J['ank'+q]; d=nrm(N-H); L=np.linalg.norm(N-H); R=basis(d,v(0,-1,0)); fr=R[:,1]; o=v(s,0,0)
        B.cap(H,N,.054*m,.032*m,'thigh'+q,g*1.2)
        B.ell(H+d*L*.42+fr*.022*m,(L*.40,.030*m,.028*m),'thigh'+q,k,R); B.ell(H+d*L*.48+fr*.012*m+o*.024*m,(L*.36,.026*m,.022*m),'thigh'+q,k,R)
        B.ell(H+d*L*.66+fr*.012*m-o*.021*m,(L*.20,.022*m,.018*m),'thigh'+q,k,R); B.ell(H+d*L*.50-fr*.024*m,(L*.36,.026*m,.030*m),'thigh'+q,k,R)
        B.ell(H+d*L*.22-o*.020*m,(L*.26,.036*m,.026*m),'thigh'+q,g,R); B.ell(H+v(s*.006,.030*m,-.012),(.044*m,.040*m,.046*m),{'pelvis':0,'thigh'+q:0},g)
        B.ell(N+fr*.017*m,(.021*m,.014*m,.018*m),'shin'+q,k,R)
        d=nrm(A-N); L=np.linalg.norm(A-N); R=basis(d,v(0,-1,0)); fr=R[:,1]; B.cap(N,A,.027*m,.0165*m,'shin'+q,g)
        B.ell(N+d*L*.27-fr*.019*m+o*.011*m,(L*.25,.021*m,.018*m),'shin'+q,k,R); B.ell(N+d*L*.30-fr*.018*m-o*.012*m,(L*.27,.021*m,.018*m),'shin'+q,k,R)
        B.ell(N+d*L*.32+fr*.009*m+o*.006,(L*.32,.015*m,.014*m),'shin'+q,k,R); B.cap(N+d*L*.5-fr*.018*m,A-fr*.014*m,.010*m,.008*m,'shin'+q,.012)
        # foot
        Bl,Tq=J['ball'+q],J['toe'+q]; fs=np.linalg.norm((Tq-A)[:2])/.12; az=A[2]; fm=.8+.2*m
        B.ell(v(A[0],A[1]+.018*fs,az*.42),(.021*fm,.024*fs,az*.46),'foot'+q,.014); B.cap(A+v(0,.002,-az*.15),Bl+v(-s*.006,.01,az*.10),.0205*fm,.0125*fm,'foot'+q,.016)
        B.ell(v(Bl[0],Bl[1]+.008,az*.30),(.031*fm,.030*fs,az*.30),'foot'+q,.012)
        for i in range(5):
            r=(.0118,.0090,.0084,.0078,.0072)[i]*fm; x=Bl[0]+s*(-.021+.0115*i+.002*(i>0))*fm*1.05; y=Bl[1]-.004+.0035*i*(i>1); B.cap((x,y,r*1.1),(x+s*.001*(i-1),y-(.030,.031,.028,.024,.020)[i]*fs,r*.95),r*.95,r,'toes'+q,.003)
            if claw: B.cap((x,y-.030*fs,r*1.3),(x,y-.030*fs-.012*claw,r*.5),r*.5,r*.12,'toes'+q,.001)
def torso(B,J,m,lean,belly=0,waist=1.):
    k=lerp(.022,.0075,lean); p,a,b,n=J['pel'],J['sp1'],J['sp2'],J['neck']; w=np.linalg.norm(J['shoL']-J['shoR'])/2; hw=J['hipL'][0]
    B.ell(p+v(0,.004,-.004),(hw*1.42,.050*m,.050),'pelvis',.03); B.cap(p+v(-.02*waist,0,.02),p+v(.02*waist,0,.02),.052*m*waist,.052*m*waist,'pelvis',.03)
    B.cap(a+v(-.026*waist,.002,0),a+v(.026*waist,.002,0),.048*m*waist,.048*m*waist,'spine',.035); B.ell(lerp(a,b,.5)+v(0,0,0),(.076*m*waist,.050*m*waist,.060),'spine',.035)
    c=lerp(b,n,.38); B.ell(c+v(0,.006,0),(w*.80,.062*m,.088),'chest',.03); B.ell(lerp(b,n,.72)+v(0,.012,0),(w*.86,.050*m,.045),'chest',.03)
    for s,q in ((1,'L'),(-1,'R')):
        S=J['sho'+q]; B.ell(lerp(b,n,.60)+v(s*w*.42,-.044*m,.0),(w*.50,.022*m,.040),'chest',k*1.7,Rz(-s*.28)@Ry(s*.16))        # pectoral
        B.ell(lerp(b,n,.22)+v(s*w*.66,.026*m,.0),(w*.30,.034*m,.080),'chest',k*1.5,Ry(s*.22))                              # lat
        B.cap(n+v(s*.012,.012,.014),S+v(-s*.010,.008,.014),.026*m,.020*m,{'clav'+q:0,'chest':.006},.018)                   # trapezius
        B.ell(lerp(b,n,.62)+v(s*w*.42,.046*m,.0),(w*.34,.020*m,.045),'chest',k*1.4,Ry(-s*.3))                              # scapula
        B.cap(n+v(s*.012,-.028*m,-.018),S+v(-s*.012,-.018*m,.012),.0060,.0065,{'clav'+q:0},.010)                           # clavicle
        B.cap(a+v(s*.016,.046*m*waist,-.02),b+v(s*.018,.046*m,.05),.013*m,.016*m,'spine',.014)                             # erectors
        if not belly:
            for i in range(4): z=lerp(p[2]+.030,b[2]+.022,i/3.); B.ell((s*.0185,-.0440*m*lerp(waist,1.06,i/3.),z),(.0200,.0125*m,.0215),{'spine':0} if i else {'pelvis':0,'spine':0},.0105)
            B.ell(a+v(s*.066*waist*m,-.010,-.006),(.017,.032,.038),'spine',.012)
    if belly:
        B.ell(lerp(p,b,.62)+v(0,-.052,-.016),(.128*belly,.112*belly,.112*belly),'spine',.035); B.ell(p+v(0,-.055,.030),(.112*belly,.085*belly,.060*belly),{'pelvis':0,'spine':.004},.030)
        B.ell(lerp(p,b,.42)+v(0,-.165*belly-.004,.004),(.010,.016,.012),'spine',.012,op='sub')
        for s in (1,-1): B.ell(lerp(p,b,.35)+v(s*.100,.012,0),(.050,.070,.055),'spine',.03); B.ell(lerp(b,n,.44)+v(s*w*.42,-.070,-.012),(.058,.036,.040),'chest',.016)
        for z,r in ((.60,.004),(.18,.005)): 
            for s in (1,-1): B.cap(lerp(p,b,z)+v(s*.02,-.170*belly,0),lerp(p,b,z+.05)+v(s*.115,-.100*belly,0),r,r,'spine',.018,op='sub')     # belly folds
def head_human(B,J):
    """calm young ascetic. local frame u=head height .130, c=centre"""
    u=.130; h=J['head']; c=h+v(0,-.004,u*.52); P=lambda x,y,z:c+v(x,y,z)*u; b='head'
    B.cap(J['neck']+v(0,.004,-.012),h+v(0,.006,.016),.0275,.0255,{'neck':0},.016)
    for s in (1,-1): B.cap(P(s*.30,.16,-.18),J['neck']+v(s*.010,-.020,-.010),.0070,.0068,{'neck':0},.010)              # sternomastoid
    B.ell(J['neck']+v(0,-.024,.024),(.0075,.0075,.012),'neck',.010)
    B.ell(P(0,.08,.16),(.350*u,.440*u,.350*u),b,.01); B.ell(P(0,-.12,.10),(.290*u,.285*u,.330*u),b,.02)
    B.ell(P(0,-.13,-.16),(.255*u,.250*u,.300*u),b,.02); B.cap(P(-.17,-.05,-.31),P(0,-.285,-.405),.075*u,.082*u,b,.013); B.cap(P(.17,-.05,-.31),P(0,-.285,-.405),.075*u,.082*u,b,.013)
    B.ell(P(0,-.330,-.420),(.088*u,.070*u,.062*u),b,.010)
    for s in (1,-1):
        B.ell(P(s*.205,-.255,-.050),(.090*u,.085*u,.060*u),b,.012,Rz(s*.5)); B.ell(P(s*.150,-.300,-.155),(.080*u,.070*u,.095*u),b,.014)  # cheek
        B.cap(P(s*.075,-.385,.125),P(s*.255,-.305,.150),.036*u,.028*u,b,.010)                                            # brow
        B.ell(P(s*.150,-.420,.055),(.098*u,.070*u,.058*u),b,.012,op='sub')                                               # orbit
        B.ell(P(s*.147,-.298,.052),(.088*u,.088*u,.084*u),b,.004)                                                        # lids mass
        B.ell(P(s*.147,-.382,.043),(.071*u,.040*u,.0240*u),b,.0016,Ry(s*.10),op='sub')                                   # eye opening
        B.cap(P(s*.078,-.366,.070),P(s*.216,-.336,.066),.0125*u,.0100*u,b,.0022)                                         # upper lid fold
        B.cap(P(s*.088,-.362,.016),P(s*.210,-.334,.022),.0095*u,.0080*u,b,.0030)
        B.ell(P(s*.056,-.418,-.125),(.037*u,.046*u,.034*u),b,.005); B.ell(P(s*.034,-.436,-.160),(.018*u,.026*u,.018*u),b,.0024,op='sub')
        B.ell(P(s*.350,.035,.015),(.030*u,.075*u,.120*u),b,.004,Rz(-s*.30)@Rx(.15)); B.ell(P(s*.375,.020,.025),(.018*u,.045*u,.080*u),b,.004,Rz(-s*.30)@Rx(.15),op='sub'); B.ell(P(s*.345,.010,-.120),(.022*u,.030*u,.035*u),b,.004)
    B.cap(P(0,-.375,.105),P(0,-.480,-.100),.034*u,.040*u,b,.009); B.ell(P(0,-.488,-.112),(.043*u,.044*u,.040*u),b,.006)
    B.cap(P(0,-.452,-.165),P(0,-.418,-.215),.018*u,.022*u,b,.006); B.ell(P(0,-.462,-.198),(.012*u,.02*u,.026*u),b,.004,op='sub')
    for s in (1,-1):
        B.cap(P(s*.030,-.428,-.232),P(s*.112,-.368,-.252),.021*u,.009*u,b,.0030); B.cap(P(0,-.422,-.290),P(s*.095,-.368,-.262),.0265*u,.010*u,b,.0035)
        B.cap(P(0,-.462,-.2560),P(s*.110,-.385,-.2550),.0050*u,.0040*u,b,.0020,op='sub')
    B.ell(P(0,-.425,-.345),(.075*u,.030*u,.022*u),b,.010,op='sub')
    return dict(eyes=[(P(s*.147,-.293,.047),.084*u) for s in (1,-1)],c=c,u=u)
def head_simian(B,J,u,noble=1):
    h=J['head']; c=h+v(0,-.004,u*.50); P=lambda x,y,z:c+v(x,y,z)*u; b='head'
    B.cap(J['neck']+v(0,.010,-.010),h+v(0,.012,.016),.040*u/.135,.036*u/.135,{'neck':0},.02)
    for s in (1,-1): B.cap(P(s*.28,.16,-.12),J['neck']+v(s*.016,-.022,-.012),.012,.011,{'neck':0},.014)
    B.ell(P(0,.06,.14),(.350*u,.420*u,.340*u),b,.01); B.ell(P(0,-.10,-.02),(.300*u,.300*u,.330*u),b,.02)
    B.ell(P(0,-.300,-.190),(.225*u,.190*u,.180*u),b,.018); B.ell(P(0,-.385,-.225),(.170*u,.125*u,.115*u),b,.014)            # muzzle
    B.cap(P(-.20,-.02,-.30),P(0,-.315,-.375),.095*u,.090*u,b,.016); B.cap(P(.20,-.02,-.30),P(0,-.315,-.375),.095*u,.090*u,b,.016)
    B.cap(P(-.20,-.335,.145),P(.20,-.335,.145),.052*u,.052*u,b,.014)
    for s in (1,-1):
        B.cap(P(s*.10,-.375,.140),P(s*.27,-.300,.120),.045*u,.036*u,b,.010); B.ell(P(s*.215,-.250,-.030),(.090*u,.080*u,.075*u),b,.012)
        B.ell(P(s*.140,-.410,.045),(.085*u,.065*u,.055*u),b,.010,op='sub'); B.ell(P(s*.138,-.292,.045),(.082*u,.082*u,.078*u),b,.004)
        B.ell(P(s*.138,-.370,.038),(.064*u,.040*u,.028*u),b,.0018,op='sub')
        B.ell(P(s*.050,-.468,-.118),(.044*u,.036*u,.030*u),b,.006); B.ell(P(s*.034,-.497,-.128),(.018*u,.022*u,.014*u),b,.003,op='sub')
        B.ell(P(s*.375,.040,.030),(.035*u,.090*u,.130*u),b,.006,Rz(-s*.45)); B.ell(P(s*.405,.015,.035),(.020*u,.055*u,.090*u),b,.006,Rz(-s*.45),op='sub')
        B.cap(P(0,-.505,-.262),P(s*.165,-.385,-.250),.0075*u,.0060*u,b,.004,op='sub')
        B.cap(P(0,-.486,-.232),P(s*.130,-.410,-.232),.022*u,.014*u,b,.006); B.cap(P(0,-.476,-.292),P(s*.120,-.400,-.282),.024*u,.014*u,b,.006)
    B.cap(P(0,-.360,.08),P(0,-.450,-.095),.034*u,.040*u,b,.012)
    return dict(eyes=[(P(s*.138,-.288,.040),.078*u) for s in (1,-1)],c=c,u=u)
def head_rakshasa(B,J):
    u=.165; h=J['head']; c=h+v(0,-.012,u*.42); P=lambda x,y,z:c+v(x,y,z)*u; b='head'
    B.cap(J['neck']+v(0,.018,-.022),h+v(0,.012,.018),.068,.058,{'neck':0},.03); B.ell(J['neck']+v(0,-.040,.006),(.055,.030,.026),'neck',.02)
    B.ell(P(0,.06,.14),(.350*u,.400*u,.330*u),b,.012); B.ell(P(0,-.10,-.05),(.330*u,.300*u,.330*u),b,.02)
    B.cap(P(-.27,-.02,-.30),P(-.08,-.330,-.390),.135*u,.120*u,b,.018); B.cap(P(.27,-.02,-.30),P(.08,-.330,-.390),.135*u,.120*u,b,.018)   # massive underbite jaw
    B.ell(P(0,-.360,-.400),(.190*u,.110*u,.100*u),b,.016); B.ell(P(0,-.315,-.175),(.190*u,.130*u,.120*u),b,.016)
    B.cap(P(-.10,-.385,.120),P(-.29,-.290,.190),.070*u,.055*u,b,.012); B.cap(P(.10,-.385,.120),P(.29,-.290,.190),.070*u,.055*u,b,.012); B.ell(P(0,-.375,.115),(.070*u,.050*u,.050*u),b,.010)
    B.cap(P(0,-.370,.06),P(0,-.470,-.085),.050*u,.065*u,b,.012)
    for s in (1,-1):
        B.ell(P(s*.260,-.235,-.060),(.105*u,.095*u,.080*u),b,.014); B.ell(P(s*.155,-.405,.035),(.095*u,.070*u,.050*u),b,.012,op='sub'); B.ell(P(s*.150,-.290,.035),(.078*u,.078*u,.072*u),b,.004)
        B.ell(P(s*.150,-.362,.028),(.060*u,.040*u,.021*u),b,.0018,op='sub')
        B.ell(P(s*.085,-.445,-.105),(.062*u,.055*u,.045*u),b,.008); B.ell(P(s*.070,-.480,-.128),(.028*u,.032*u,.020*u),b,.004,op='sub')
        B.cap(P(0,-.470,-.262),P(s*.200,-.350,-.232),.013*u,.010*u,b,.006,op='sub'); B.cap(P(0,-.462,-.310),P(s*.180,-.360,-.285),.040*u,.028*u,b,.008)
        B.cap(P(s*.120,-.475,-.05),P(s*.205,-.375,-.21),.012*u,.012*u,b,.010,op='sub')                                    # nasolabial crease
        B.ell(P(s*.385,.045,-.01),(.040*u,.100*u,.170*u),b,.008,Rz(-s*.5)); B.ell(P(s*.420,.015,.0),(.024*u,.060*u,.110*u),b,.006,Rz(-s*.5),op='sub')
        for i in range(3): B.cap(P(s*.02,-.372-.006*i,.215+.055*i),P(s*.24,-.305,.235+.05*i),.010*u,.008*u,b,.010,op='sub')
    tusks=[(np.array([P(s*.130,-.435,-.300),P(s*.158,-.485,-.230),P(s*.182,-.500,-.130),P(s*.196,-.480,-.040)]),u*np.array([.036,.034,.024,.004])) for s in (1,-1)]
    tusks+=[(np.array([P(s*.055,-.462,-.305),P(s*.058,-.485,-.262),P(s*.060,-.490,-.215)]),u*np.array([.020,.018,.004])) for s in (1,-1)]
    return dict(eyes=[(P(s*.150,-.286,.030),.074*u) for s in (1,-1)],tusks=tusks,c=c,u=u)
def tail_joints(J,n,L):
    """rest tail: arcs back and down then out"""
    p=J['pel']+v(0,.045,.012); s=np.linspace(0,1,n+1); return p+np.stack([0*s,L*(.75*s),L*(-.42*s+.38*s*s)],1)
def make(which):
    p=PROP[which]; J=skeleton(p); B=Body()
    if which=='K': torso(B,J,1.38,.15,belly=1.0,waist=1.25); limbs(B,J,1.42,.35,claw=1.); F=head_rakshasa(B,J)
    if which=='H': torso(B,J,1.10,1.,waist=.90); limbs(B,J,1.10,.95); F=head_simian(B,J,.140)
    if which=='R': torso(B,J,.90,.75,waist=.86); limbs(B,J,.84,.70); F=head_human(B,J)
    if which=='V': torso(B,J,1.02,.7,waist=.92); limbs(B,J,1.02,.6); F=head_simian(B,J,.155)
    return B,J,F
