"""Valley, crags, forest, temples, fires."""
import numpy as np, math
from core import *
from cam2 import *
import world
from world import noise,fbm,ridged,box,lathe,rockmesh
CL={0:3.5,1:3,2:3,3:3.2,4:4,5:5,6:6,7:6,8:6,9:6,10:6,11:4.5,12:3.4,13:3.1,14:3.3,15:3.2,16:8,17:16}
CP=[(CK[t,0],CK[t,1],CK[t,2]-c) for t,c in CL.items()]+[(-31,-379,40),(-59,-356,38),(-34,-345,38),(-95,-385,33),(-125,-300,33),(3,-362,40),(45,-392,27),(26,-452,28),(44,-472,30),(-10,-440,22),(-40,-430,26),(110,-420,33),(120,-330,34),(0,-560,20)]
for t_,L_ in ((1,[(200,300,42),(500,240,42),(750,170,38),(930,105,30)]),(2,[(960,205,46),(700,275,55),(400,385,60),(100,475,60)]),(3,[(880,350,60),(500,490,60),(960,320,50)]),(4,[(880,350,66),(300,500,66)])):
    for a_,b_,d_ in L_: CP.append(tuple(U(t_,a_,b_,d_)))
CP=np.array(CP,float)
def height(x,y,detail=True):
    x=np.asarray(x,float); y=np.asarray(y,float); sh=x.shape; x=x.ravel(); y=y.ravel(); xa=25+.02*y
    far=.30*np.clip(y-120,0,None); lf=xa-x-(120+.10*np.clip(y+300,0,None))-far; rt=x-xa-(74+.10*np.clip(y+300,0,None))-far; n=fbm(x/70.,y/70.,4,3) if detail else 0*x
    z=135*sm(0,800,lf+50*n)+88*sm(0,250,rt+34*n)+21*sm(260,600,y)
    if detail: z=z+(2.2*n+.9*fbm(x/14.,y/14.,3,5)+.25*fbm(x/3.,y/3.,2,8))*(.35+.65*sm(0,60,np.maximum(lf,rt)))
    m=y<-270
    if m.any():
        X,Y=x[m],y[m]; w=np.zeros(len(X)); s=np.zeros(len(X))
        for a,b,c in CP: k=1/(((X-a)**2+(Y-b)**2)+30.)**1.6; w+=k; s+=k*c
        s=s/w; n1=.8*fbm(X/16.,Y/16.,3,11)+.55*ridged(X/7.,Y/7.,3,12)-.5+.12*fbm(X/1.6,Y/1.6,3,14) if detail else 0; b=sm(-352,-285,Y); z[m]=lerp(s+n1,z[m],b)
    return z.reshape(sh)
def hz(x,y): return float(height(np.array([float(x)]),np.array([float(y)]))[0])
def terrain(c,q):
    n=int(500+900*q); ax=lambda lo,hi,cn,p:world.axis(lo,hi,cn,n,p); V,Q=world.grid(ax(-2200,2200,40,2.6),ax(-760,3200,-400,2.6),height); return mk_mesh('terrain',V,Q,c)
def treemesh(seed,kind):
    """acacia / banyan: branching trunk plus flattened leaf-card clumps, unit = metres"""
    rs=np.random.RandomState(seed); H={'acacia':8.,'round':9.,'bush':3.,'hero':11.}[kind]; parts=[]; tips=[]
    def grow(p,d,L,r,lv):
        n=6; pts=[p]
        for i in range(n): d=nrm(d+rs.normal(0,.16,3)+v(0,0,.05)); pts.append(pts[-1]+d*L/n)
        parts.append(tube(np.array(pts),np.linspace(r,r*.55,n+1),6 if lv else 8)); e=pts[-1]
        if lv>=3: tips.append(e); return
        for k in range(rs.randint(2,4)+(lv==0)): a=rs.uniform(0,6.28); s=(.55 if kind!='acacia' else .85); grow(pts[-1-(k%2)],nrm(d*.7+v(math.cos(a)*s,math.sin(a)*s,.25)),L*rs.uniform(.55,.8),r*.55,lv+1)
    grow(v(0,0,-.5),v(rs.normal(0,.12),rs.normal(0,.12),1),H*.42,H*.035,0); V,Tt,Q=cat(*parts); nb=len(V); tips=np.array(tips); L=[]; flat=.42 if kind in('acacia',) else .75
    for p in tips:
        m=int(150 if kind!='bush' else 60); R=H*rs.uniform(.13,.21); u=nrm(rs.normal(0,1,(m,3)))*rs.uniform(.35,1,(m,1))**.5*R*[1.15,1.15,flat]; o=p+u; d1=nrm(rs.normal(0,1,(m,3))); d2=nrm(np.cross(d1,rs.normal(0,1,(m,3)))); s=H*.020*rs.uniform(.6,1.5,(m,1)); L.append(np.stack([o-d1*s*1.6,o+d2*s*.8,o+d1*s*1.6,o-d2*s*.8],1).reshape(-1,3))
    LV=np.concatenate(L); LQ=np.arange(len(LV)).reshape(-1,4); return np.concatenate([V,LV]),[Tt,np.concatenate([Q,LQ+nb])],nb
def treeob(seed,kind,c,M,name):
    V,F,nb=treemesh(seed,kind); ob=mk_mesh(name,V,F,c,smooth=True); ob.data.materials.append(M['bark2']); ob.data.materials.append(M['leaf']); vi=np.empty(len(ob.data.polygons),np.int32); ob.data.polygons.foreach_get('loop_start',vi); li=np.empty(len(ob.data.loops),np.int32); ob.data.loops.foreach_get('vertex_index',li); ob.data.polygons.foreach_set('material_index',(li[vi]>=nb).astype(np.int32)); return ob
def temple(s,rs,R):
    """tiered shrine on a colonnaded terrace; s = width"""
    p=[]; a=lambda c,sz:p.append(box(R@v(*c),v(*sz),R)); a((0,0,.06*s),(1.5*s,.9*s,.12*s)); a((0,0,.14*s),(1.35*s,.8*s,.05*s))
    for x in np.linspace(-.6,.6,9): a((x*s,-.34*s,.30*s),(.045*s,.045*s,.30*s)); a((x*s,.34*s,.30*s),(.045*s,.045*s,.30*s))
    a((0,0,.47*s),(1.4*s,.85*s,.05*s)); a((0,.05*s,.30*s),(.9*s,.45*s,.30*s)); z=.50*s; w=.52*s
    for k in range(5): h=.13*s*(1-.08*k); a((0,0,z+h/2),(w,w*.8,h)); a((0,0,z+h),(w*1.14,w*.94,h*.18)); z+=h*1.08; w*=.78
    p.append((lathe([(w*.5,0),(w*.55,w*.4),(w*.3,w*.8),(w*.06,w*1.0),(.01,w*1.6)],12,v(0,0,0)))); V,F=p[-1]; p[-1]=(V+R@v(0,0,z),F); return p
def crag(seed,ctr,R,hgt,res):
    """pile of weathered boulders"""
    rs=np.random.RandomState(seed); parts=[]; n=9
    for i in range(n):
        u=i/(n-1); r=R*(1-.55*u)*rs.uniform(.55,.8); V,F=rockmesh(seed*20+i,res,False,.30); V=V*np.array([r,r,r*.62])@Rz(rs.uniform(0,6.28)).T; parts.append((V+ctr+v(rs.normal(0,R*.28*(1-u)),rs.normal(0,R*.28*(1-u)),hgt*(u*.92)-r*.1),[F]))
    V,Tt,Q=cat(*parts); return V,Q
def build(M,q):
    import bpy
    c=coll('World'); lib=coll('_trees'); rs=np.random.RandomState(9); o=terrain(c,q); o.data.materials.append(M['terrain'])
    kinds=['acacia']*4+['round']*4+['bush']*3; L=[treeob(700+i,k,lib,M,'tr%02d'%i) for i,k in enumerate(kinds)]; pts=[];ix=[];rot=[];sc=[]
    def tree(p,k,s): pts.append(p); ix.append(k); rot.append((rs.normal(0,.05),rs.normal(0,.05),rs.uniform(0,6.28))); sc.append(s)
    cam=CAM[::6,:3]
    n=0
    while n<int(26000):
        u=rs.rand()
        if u<.40: x=-60-rs.rand()**1.7*840; y=-300+rs.rand()**1.35*1500
        elif u<.74: x=85+rs.rand()**1.7*620; y=-320+rs.rand()**1.35*1300
        elif u<.90: x=rs.normal(20,70); y=rs.uniform(150,560)
        else: x=rs.uniform(-120,140); y=rs.uniform(-290,150)
        xa=25+.02*y; mid=abs(x-xa)<70+.05*(y+300)
        if mid and y<60 and rs.rand()<.93: continue
        if mid and abs(x-xa)<16 and rs.rand()<.9: continue
        if fbm(np.array([x/60.]),np.array([y/60.]),3,31)[0]+(.42 if not mid else -.05)<rs.uniform(-.3,.3): continue
        z=hz(x,y); d=np.linalg.norm(cam-v(x,y,z+5),axis=1).min()
        if d<14: continue
        k=rs.randint(11) if d<500 else rs.randint(8); tree(v(x,y,z-.2),k,rs.uniform(.7,1.5)); n+=1
    # hillside trees between lens and Hanuman (lower right of the 6-10 s framing), and the ones the camera sweeps past
    for px,py,t,dd,s,k in [(835,425,7,82,1.0,5),(780,440,7,80,.8,9),(900,440,7,84,.9,4),(930,428,7,88,.9,0),(740,455,7,78,.7,6),(960,470,7,76,1.,5),(860,450,8,74,.8,7),(700,470,9,80,.8,1),(760,455,9,78,.9,2),(640,445,10,86,.8,3),(600,470,10,80,.7,8),(120,330,12,60,1.,5),(530,420,12,46,.8,0),(850,150,1.05,30,.55,8),(905,110,1.05,34,.6,1),(560,215,2.1,55,.7,9),(600,225,2.1,60,.7,5),(560,250,3,60,.8,1)]:
        p=U(t,px,py,dd); g=hz(p[0],p[1]); tree(v(p[0],p[1],max(g-.2,p[2]-6*s)),k,s)
    # ---- crags at left and mesa at right, positioned by unprojecting the reference silhouettes at t=20
    CR=[((40,120),900,170,230,1),((120,140),960,140,190,2),((215,165),1080,105,120,3),((-60,110),820,190,250,4),((880,255),1300,150,70,5),((330,222),1500,190,40,6),((420,232),1900,260,40,7),((950,235),760,90,60,8)]
    for (px,py),d,R,h,sd in CR:
        p=U(20,px,py,d); g=hz(p[0],p[1]); V,Q=crag(sd,v(p[0],p[1],p[2]-h*.35-R*.2),R,h,int(24+50*q)); o=mk_mesh('crag%d'%sd,V,Q,c,mat=M['crag']); m=o.data; N_=np.empty(len(m.vertices)*3,np.float32); m.vertices.foreach_get('normal',N_); N_=N_.reshape(-1,3); up=np.nonzero((N_[:,2]>.55)&(V[:,2]>g))[0]
        for i in rs.choice(up,min(len(up),220)): tree(V[i]-v(0,0,.5),rs.randint(8),rs.uniform(.9,2.0))
    parts=[]
    for (px,py),t,d,s in [((292,212),20,760,46),((250,238),20,700,30),((70,222),22,930,80),((20,212),22,900,74),((118,236),22,980,58),((330,236),17,1000,60),((640,248),13,520,30),((170,262),24,640,40)]:
        p=U(t,px,py,d); p=v(p[0],p[1],p[2]-s*.35); R=Rz(rs.uniform(-.4,.4)+.35); g=hz(p[0],p[1]); parts+=[(V+p,[F]) for V,F in temple(s,rs,R)]
        V,F=rockmesh(900+int(px),30,True,.12); hh=max(p[2]-g,8)+20; parts.append((V*[s*1.0,s*.75,hh/2]+v(p[0],p[1],p[2]-hh/2+1),[F]))
    V,Tt,Q=cat(*parts); mk_mesh('temples',V,[Tt,Q],c,smooth=False,mat=M['temple'])
    V,F=rockmesh(77,24,False,.35); rk=coll('_rocks'); [mk_mesh('rk%d'%i,rockmesh(780+i,int(12+20*q),False,.32)[0],F2,rk,mat=M['rock']) for i in range(6) for F2 in [rockmesh(780+i,int(12+20*q),False,.32)[1]]]
    rp=[];rx=[];rr=[];rs_=[]
    for i in range(5000):
        t=rs.uniform(0,16.5); o_=CAM[fr(t),:3]; a=rs.uniform(0,6.28); r=3+38*rs.rand()**1.3; x,y=o_[0]+r*math.cos(a),o_[1]+r*math.sin(a); s=min(.12/rs.rand()**.62,1.3)
        if np.hypot(cam[:,0]-x,cam[:,1]-y).min()<s*1.5+.8: continue
        rp.append(v(x,y,hz(x,y)-s*.2)); rx.append(rs.randint(6)); rr.append(rs.uniform(0,6.28,3)); rs_.append(s)
    scatter('ROCKS',rp,rx,rr,rs_,rk,c); scatter('TREES',pts,ix,rot,sc,lib,c); print('trees',len(pts)); return np.array(pts)
def scatter(name,p,ix,rot,sc,lib,c,face=None):
    import bpy
    from gn import G
    p=np.array(p,np.float32); me=bpy.data.meshes.new(name); me.vertices.add(len(p)); me.vertices.foreach_set('co',p.ravel()); ob=bpy.data.objects.new(name,me); c.objects.link(ob); attr(ob,'ix',np.array(ix),'INT'); attr(ob,'rot',np.array(rot),'FLOAT_VECTOR'); sc=np.array(sc,float); sc=np.repeat(sc[:,None],3,1) if sc.ndim==1 else sc; attr(ob,'sc',sc,'FLOAT_VECTOR'); g=G(name); r=g.attr('rot','FLOAT_VECTOR')
    if face is not None:
        d=g.vm('SUBTRACT',g.node('GeometryNodeObjectInfo',{'Object':face},out='Location'),g.node('GeometryNodeInputPosition')); x,y,z=g.sep(d); at=S2(g,x,y); r=g.vec(0.,0.,at)
    ci=g.node('GeometryNodeCollectionInfo',{'Collection':lib,'Separate Children':True,'Reset Children':True}); g.out(g.node('GeometryNodeInstanceOnPoints',{'Points':g.inp,'Instance':ci,'Pick Instance':True,'Instance Index':g.attr('ix','INT'),'Rotation':r,'Scale':g.attr('sc','FLOAT_VECTOR')})); g.apply(ob); return ob
def S2(g,x,y): return (y)._m('ARCTAN2',x)+math.pi/2
def firesites():
    """fire lines crossing the valley floor, (p, width, height)"""
    rs=np.random.RandomState(17); out=[]
    def line(a,b,n,w,jit=9):
        for i in range(n): u=rs.rand(); x=a[0]+(b[0]-a[0])*u+rs.normal(0,jit); y=a[1]+(b[1]-a[1])*u+rs.normal(0,jit); k=rs.uniform(.45,1.)**1.2*1.25; out.append((v(x,y,hz(x,y)-.3),w*1.25*k*rs.uniform(.8,1.5),w*1.0*k*rs.uniform(.7,1.3)))
    for a,b,n,w in [((60,-262),(95,-150),70,4.5),((95,-150),(120,-20),60,5),((-20,-215),(20,-120),70,4),((-110,-180),(-20,-90),70,4.5),((-120,-60),(-40,10),70,5),((40,-120),(60,30),50,4),((-150,60),(-30,90),50,6),((60,40),(170,90),50,6),((-60,150),(120,170),45,6),((-200,-120),(-100,-150),40,5),((130,-110),(190,-60),40,5),((0,-95),(45,-85),30,3.5),((-70,-130),(-45,-60),45,4),((55,-230),(20,-190),40,3.5)]: line(a,b,n,w)
    for px,py,t,d,w,n in [(705,235,2.1,82,2.6,7),(745,340,4,95,3.2,8),(500,390,4,72,3.0,7),(610,330,4,100,3,7),(820,300,4,100,3,5),(735,455,4.9,70,4.2,8),(385,515,5,60,3.,6),(720,400,5,85,3.,7),(540,440,5,88,3.2,7),(300,418,14.9,75,3.,5)]:
        p=U(t,px,py,d)
        for i in range(n): x,y=p[0]+rs.normal(0,w),p[1]+rs.normal(0,w); out.append((v(x,y,max(hz(x,y)-.2,p[2]-2)),w*rs.uniform(.3,.6),w*rs.uniform(.35,.8)))
    return out
