"""fires, smoke, embers and fire lamps. build(M,coll,q).
Flames and smoke are Mantaflow sims (lib/look/fire_sim2.py) in looping 8x8 atlases on camera-facing cards; places come from burning pixels in the clip cast onto the terrain (lib/look/firemap.npz).
Needs transparent_max_bounces >= 64."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import sys; sys.path[:0]=[p for p in((LANKA+'/v3/late_final2'),(LANKA+'/v3'),(LANKA+'/v2'),(LANKA+'/src')) if p not in sys.path]
import bpy, os, math, numpy as np
from core import *
from cam2 import *
import look3 as look, world2
from mats import mat
from gn import G,S
EARLY=10; FD=8; LIB=look.LIB; ATL='ABC'
def ground():
    if os.environ.get('LOOK_TERRAIN')=='v2': return world2.height
    try: import env; env.height(np.zeros(2),np.zeros(2)); return env.height
    except Exception as e: print('fx3: v2 terrain',e); return world2.height
RIB=[np.array([(16,-285),(12,-250),(-2,-209),(-10,-155),(-12,-90),(-12,-70)],float),np.array([(57,-275),(53,-240),(46,-205),(22,-150),(10,-80),(8,-65)],float)]          # centre lines of the two marching columns (crowd3), ends extended a little
# the two columns as crowd3 marches them from ~330 on (its VPATH: x, y, half width)
VP=[np.array([(34.0,-345.0,8.0),(29.0,-300.0,9.0),(21.0,-262.0,11.0),(14.0,-228.0,11.0),(6.0,-190.0,9.5),(0.0,-155.0,8.5),(-2.0,-120.0,7.0),(-5.0,-80.0,6.5),(-2.0,-45.0,7.0),(6.0,-10.0,9.0),(16.0,40.0,16.0)],float),np.array([(88.0,-330.0,9.0),(80.0,-295.0,10.0),(68.0,-260.0,11.5),(59.0,-228.0,11.5),(46.0,-192.0,9.5),(29.0,-150.0,8.0),(21.0,-120.0,7.5),(15.0,-85.0,7.5),(15.0,-50.0,8.0),(22.0,-10.0,9.0),(36.0,40.0,16.0)],float)]
VW=[np.array([(-110,-206,7),(-80,-218,7),(-50,-232,7),(-24,-243,7.5),(2,-250,7.5),(13,-232,8)],float),np.array([(45,-398,2.5),(41,-374,2.5),(35.5,-352,2.5),(37,-335,3),(41,-317,3.5),(46,-303,4),(51.5,-289,4.5),(56,-272,5.5),(60,-250,6.5)],float)]          # wing from the left, front row
def lanex(y): return .5*(np.interp(y,VP[0][:,1],VP[0][:,0]+VP[0][:,2])+np.interp(y,VP[1][:,1],VP[1][:,0]-VP[1][:,2]))
def laned(q):
    """metres outside the nearer column's edge (negative inside)"""
    q=np.asarray(q,float)[:,:2]; D=np.full(len(q),1e9)
    for L in VP+VW: s_=np.linspace(0,len(L)-1,len(L)*12); C=np.stack([np.interp(s_,np.arange(len(L)),L[:,k]) for k in range(3)],1); D=np.minimum(D,(np.hypot(q[:,None,0]-C[None,:,0],q[:,None,1]-C[None,:,1])-C[None,:,2]).min(1))
    return D
def ribdist(q):
    """metres to the nearest column centre line"""
    q=np.asarray(q,float)[:,:2]; d=np.full(len(q),1e9)
    for L in RIB:
        for a,b in zip(L[:-1],L[1:]): t=np.clip(((q-a)@(b-a))/((b-a)@(b-a)),0,1); d=np.minimum(d,np.linalg.norm(q-a-t[:,None]*(b-a),axis=1))
    return d
def sites(seed=3):
    """[(x,y,card width)] : greedy pick on the evidence map, wide overlapping cards so lines join up"""
    z=np.load(LIB+'firemap.npz'); R=z['R'].copy(); X0,Y0,C=float(z['X0']),float(z['Y0']),float(z['C']); ny,nx=R.shape; Y,X=np.mgrid[0:ny,0:nx]; x=X0+C*X; y=Y0+C*Y; early=y<-318
    road=np.exp(-((x-(25+.02*y))/16.)**2)*(y<-40)*(y>-318); R*=1-.92*road; R*=(y<240); rs=np.random.RandomState(seed); out=[]; R=R*rs.uniform(.75,1.25,R.shape); d0=np.inf*np.ones_like(R)
    thr=np.where(early,.05,.062)
    while len(out)<2200:
        i=np.argmax(np.where(R>thr,R,0)); 
        if R.flat[i]<=thr.flat[i]: break
        a,b=x.flat[i],y.flat[i]; e=early.flat[i]; s=float(np.clip(R.flat[i]/.20,.45,1.15)); w=(7.5 if e else 6.4*(1-.35*road.flat[i]))*s*rs.uniform(.8,1.2)*(1. if e else 1.+.45*np.clip((b+260)/150.,0,1)); out.append((a+rs.uniform(-1,1),b+rs.uniform(-1,1),w)); r=2.6 if e else 2.5*rs.uniform(.75,1.5); ky=1. if e else 1.+1.7*np.clip((b+260)/150.,0,1); r=r*(1.+.25*(ky-1)/2.4); R[(x-a)**2+((y-b)/ky)**2<r*r]=0        # deep rows seen edge-on: wider spacing with distance, so few cards overlap
    F=np.array(out); H=ground(); p=P(399/24.,np.c_[F[:,:2],H(F[:,0],F[:,1])]); px,py=p[:,0],p[:,1]; val_=F[:,1]>-318      # frame 400: burning lines either side of the columns, not a wall across the road
    mid=val_&(px>425)&(px<700)&(py>395)&(p[:,2]>0); line=np.abs(py-(440+(px-500)*.47))<13; keep=~mid|(line&(rs.rand(len(F))<.6)); right=val_&(px>=540)&(px<900)&(py>345)&~mid&(p[:,2]>0); keep&=~right|(rs.rand(len(F))<.8); F[mid,2]*=.8; gap=np.sin(F[:,0]*.23+np.sin(F[:,1]*.17)*2.)+np.sin(F[:,1]*.31+F[:,0]*.11); keep&=(F[:,1]<-318)|(gap>-.75)|(rs.rand(len(F))<.25); F=F[keep]          # gaps: scattered patches, not continuous rows
    j=np.nonzero(F[:,1]>-318)[0]; j=j[rs.randint(len(j),size=150)]; X=[np.c_[F[j,:2]+rs.normal(0,11,(len(j),2)),rs.uniform(2.2,4.4,len(j))]]          # single small fires strewn between
    t_=np.linspace(20,420,900)
    for (x0,y0),(x1,y1),m,sp_ in(((130,505),(335,345),46,9.),((590,358),(950,525),60,10.)):          # the two burning lanes to the tower, read off frame 440
        for u in rs.rand(m)**.8:
            a=U(439/24.,x0+(x1-x0)*u+rs.normal(0,sp_*1.6),y0+(y1-y0)*u+rs.normal(0,sp_*.6),1.)-CAM[439,:3]; q=CAM[439,:3]+a*t_[:,None]; hit=np.nonzero(q[:,2]<H(q[:,0],q[:,1]))[0]
            if len(hit): X.append(np.array([[q[hit[0],0],q[hit[0],1],rs.uniform(3.2,6.6)]]))
    for fr0,bx0,m in((619,(5,390,400,532),46),(655,(5,330,425,535),26),(531,(5,380,365,530),40)):          # burning ground at lower left, 499-690
        u=rs.rand(m); cx_=rs.uniform(bx0[0],bx0[1],7); cy_=rs.uniform(bx0[2],bx0[3],7); j_=rs.randint(7,size=m)
        for i in range(m):
            a=U((fr0-1)/24.,np.clip(cx_[j_[i]]+rs.normal(0,30),2,430),np.clip(cy_[j_[i]]+rs.normal(0,8),bx0[2],538),1.)-CAM[fr0-1,:3]; q=CAM[fr0-1,:3]+a*t_[:,None]; hit=np.nonzero(q[:,2]<H(q[:,0],q[:,1]))[0]
            if len(hit) and t_[hit[0]]>45: X.append(np.array([[q[hit[0],0],q[hit[0],1],rs.uniform(2.6,5.2)]]))
    for k,L in enumerate(RIB):          # many small fires along the outer edge of each column, a few in the lane between them
        c=np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))]; u=rs.rand(95)**1.1*c[-1]; P0=np.c_[np.interp(u,c,L[:,0]),np.interp(u,c,L[:,1])]; X.append(np.c_[P0[:,0]+(-1 if k==0 else 1)*(15.5+rs.exponential(5.,95)),P0[:,1]+rs.normal(0,2,95),rs.uniform(2.6,5.6,95)])
    y=rs.uniform(-275,-170,26); X.append(np.c_[.5*(np.interp(y,RIB[0][:,1],RIB[0][:,0])+np.interp(y,RIB[1][:,1],RIB[1][:,0]))+rs.normal(0,3,26),y,rs.uniform(1.8,3.2,26)])
    F=np.concatenate([F]+X); return F[ribdist(F)-F[:,2]*.42>10.5]          # columns stay clear: 12 m each side, card width included
def atlas(n,which,rate,smooth=False,off=97.):
    """-> (rgb of the current cell, height in card 0..1, x)"""
    x,y,z=n.sep(n.n('TexCoord',out='Object')); r=n.n('ObjectInfo',out='Random'); tm=look.val(n,'TIME',0.); u=x+.5; flip=(r*37.7).fract()>.5; u=u*(1.-flip)+(1.-u)*flip; u=u.max(.004).min(.996); w=z.max(.004).min(.996); ph=(tm*rate+r*off*7.31+.25)
    def cell(p):
        i=p.floor()._m('FLOORED_MODULO',64.); return n.vec((i._m('FLOORED_MODULO',8.)+u)/8.,((i/8.).floor()+w)/8.,0.)
    get=lambda p: look.tex(n,'fire%s.exr'%which,cell(p),'EXTEND','Linear')          # one atlas per card type, so one lookup per frame
    c=get(ph)
    if smooth: c=n.mix(ph.fract(),c,get(ph+1.))
    return c,z,x,r
def m_fire(which):
    m,n=mat('flame3'+which); c,z,x,r=atlas(n,which,24.); h=n.sep(c)[0]*n.mr((r*17.).fract(),0.,1.,.75,1.25); col=look.ramp(n,h/2.2,[(0,'000000'),(.05,'2a0600'),(.14,'a53503'),(.28,'f0730c'),(.48,'ffad2e'),(.78,'ffd267'),(1,'ffeaa6')]); D=n.n('CameraData',out='View Distance')
    e=n.n('Emission',{0:col,1:n.mr(h,0.,2.,1.0,1.7)*(D*(-1/650.)).exp()*look.dimv(n)._m('POWER',.6)}); tr=n.n('BsdfTransparent',{0:n.mix((h*.8).clamp(),(1.,1.,1.),(.25,.2,.15))}); n.out(n.n('AddShader',{0:tr,1:e})); m.cycles.emission_sampling='NONE'; return m
def m_smoke(which):
    m,n=mat('smoke3'+which); c,z,x,r=atlas(n,which,7.,True); _,d,rel=n.sep(c); tm=look.val(n,'TIME',0.); inc=n.vm('SCALE',n.n('NewGeometry',out='Incoming'),scale=-1.); col,a,e,az=look.base(n,inc); den=n.attr('dens'); den.n.attribute_type='INSTANCER'; fr0=n.attr('front'); fr0.n.attribute_type='INSTANCER'; tw0=n.attr('tower'); tw0.n.attribute_type='INSTANCER'; lt0=look.val(n,'LATE',0.); fa=n.attr('fade'); fa.n.attribute_type='INSTANCER'; den=den*fa*(1.-fr0*lt0*.64)*(1.-tw0*lt0*.92); wm=n.attr('warm'); wm.n.attribute_type='INSTANCER'
    p=n.vec(x*2.4+r*53.,z*1.7-tm*.045,r*19.+tm*.03); q=n.noise(p,2.0,5,.60,.6); foot=n.mr(z,.0,.22)*n.mr(z,.6,1.,1.,0.)*n.mr(x.abs(),.28,.5,1.,0.); al=1.-((d*n.mr(q,.34,.68,.06,1.75)*foot*den*-1.9)).exp()
    cool=n.vm('SCALE',n.vm('MULTIPLY',col,(1.05,.72,.36)),scale=n.mr(a,8.,46.,.75,.10)); hot=n.vm('SCALE',(.46,.185,.014),scale=n.mr(z,0.,.75,1.05,.13)); cc=n.mix(wm,cool,hot); cc=n.vm('SCALE',cc,scale=n.mr(rel,.2,.85,.50,1.45)*look.dimv(n)); D=n.n('CameraData',out='View Distance'); al=al*n.mr(D,10.,34.)
    n.out(n.n('MixShader',{0:al*n.n('LightPath',out='Is Camera Ray'),1:n.n('BsdfTransparent'),2:n.n('Emission',{0:cc,1:1.})})); m.cycles.emission_sampling='NONE'; return m
def m_ember():
    m,n=mat('ember3'); r=n.n('ObjectInfo',out='Random'); n.out(n.n('Emission',{0:n.mix(r,(1.,.16,.01),(1.,.45,.07)),1:n.mr(r,0.,1.,1.5,7.)*look.dimv(n)})); m.cycles.emission_sampling='NONE'; return m
def card(name,lib,m,x=.5,z0=0.,z1=1.):
    V=np.array([(-x,0,z0),(x,0,z0),(x,0,z1),(-x,0,z1)],float); return mk_mesh(name,V,np.array([[0,1,2,3]]),lib,mat=m)
def camonly(o):
    for a in('visible_diffuse','visible_glossy','visible_transmission','visible_volume_scatter','visible_shadow'): setattr(o,a,False)
def hide(c):
    def ex(lc):
        for ch in lc.children:
            if ch.collection==c: ch.exclude=True
            ex(ch)
    ex(bpy.context.view_layer.layer_collection)
def hitground(H,f,px,py,t=np.linspace(12,460,1100)):
    a=U((f-1)/24.,px,py,1.)-CAM[f-1,:3]; q=CAM[f-1,:3]+a*t[:,None]; k=np.nonzero(q[:,2]<H(q[:,0],q[:,1]))[0]; return (q[k[0]],float(t[k[0]])) if len(k) else (None,None)
def sites_late(F,H,seed=12):
    """fires from ~frame 335: separate flames of very different sizes instead of an even carpet. -> x,y,card width,card height"""
    rs=np.random.RandomState(seed); V=F[F[:,1]>-318]; V=V[rs.rand(len(V))<.46]; k=np.exp(rs.normal(-.12,.52,len(V))); k=np.where(rs.rand(len(V))<.09,k*2.0,k); w=np.clip(V[:,2]*k,1.1,9.5); out=[np.c_[V[:,:2],w,w*.5*rs.uniform(1.9,3.7,len(V))]]
    def row(f,a,b,n,w0,jx=9,jy=4):
        for u in rs.rand(n):
            p,t=hitground(H,f,a[0]+(b[0]-a[0])*u+rs.normal(0,jx),a[1]+(b[1]-a[1])*u+rs.normal(0,jy))
            if p is not None: w=w0*np.exp(rs.normal(0,.5)); out.append(np.array([[p[0],p[1],w,w*.5*rs.uniform(2.,3.6)]]))
    row(385,(535,396),(655,432),26,3.4); row(385,(755,372),(842,378),16,3.4); row(385,(415,308),(480,316),10,3.); row(385,(300,392),(420,404),12,2.6); row(415,(560,405),(640,470),18,3.2)
    for f,px,py,hpx in((385,124,528,52),(385,362,478,20),(385,16,340,16),(415,870,436,30),(430,128,482,28),(480,150,440,26),(480,60,520,34)):          # single big ones the clip shows close to the lens; hpx = flame height in 960 px
        p,t=hitground(H,f,px,py)
        if p is not None: h=hpx/747.*t/.36; out.append(np.array([[p[0],p[1],h*.85,h]]))
    for k,L in enumerate(VP):          # along the outer edge of each column, thinning outward
        y=rs.uniform(-300,-60,60); e=(-1 if k==0 else 1); x=np.interp(y,L[:,1],L[:,0])+e*(np.interp(y,L[:,1],L[:,2])+3.+rs.exponential(6.,60)); w=2.6*np.exp(rs.normal(0,.55,60)); out.append(np.c_[x,y,w,w*.5*rs.uniform(2.,3.6,60)])
    y=rs.uniform(-290,-150,14); w=1.5*np.exp(rs.normal(0,.4,14)); out.append(np.c_[lanex(y)+rs.normal(0,3,14),y,w,w*rs.uniform(1.,1.7,14)])
    L=np.concatenate(out); q=P(399/24.,np.c_[L[:,:2],H(L[:,0],L[:,1])]); dense=(q[:,2]>0)&(q[:,0]>560)&(q[:,1]>320); L=L[~dense|(rs.rand(len(L))<.55)]; return L[laned(L)-L[:,2]*.40>.8]
def m_sand():
    """sunlit gold sand of the lanes, with dark stones, ripples and trodden tracks; feathered into the terrain"""
    from mats import N
    m,n=mat('sand3'); g=n.n('NewGeometry',out='Position'); big=n.noise(g,.055,6,.62); mid=n.noise(g,.42,7,.62,.4); fin=n.noise(g,3.1,5,.65); rip=n.noise(n.vm('MULTIPLY',g,(.35,1.,1.)),1.3,4,.6,1.2); st=n.voro(n.vm('ADD',g,n.vm('SCALE',n.n('TexNoise',{'Vector':g,'Scale':.8},out=1),scale=.8)),.62); stone=n.mr(st,.10,.20,1.,0.)*n.mr(mid,.46,.60)
    c=n.mix(n.mr(mid,.32,.68),(.060,.034,.011),(.215,.132,.042)); c=n.mix(n.mr(big,.44,.60,1.,0.)*.88,c,(.018,.012,.007)); c=n.mix(n.mr(n.noise(g,.16,7,.68,1.),.50,.58)*.85,c,(.016,.012,.008)); c=n.mix(stone,c,(.012,.010,.009)); c=n.vm('SCALE',c,scale=n.mr(fin,.3,.7,.72,1.2)); s=n.pbsdf(c,n.mr(mid,.3,.7,.70,.90),n.bump(mid*1.2+rip*.5+fin*.12+stone*.8,.9,.9),Specular_IOR_Level=.10)
    al=n.mr(n.attr('edge')+(big-.5)*1.1+(mid-.5)*.6,.30,.52)*look.val(n,'LATE',0.); n.out(n.n('MixShader',{0:al,1:n.n('BsdfTransparent'),2:s})); look.wrap(m,bpy.data.node_groups['HAZE'],.85); return m
def sand(H,cl):
    """thin sheet 0.3 m over the terrain round the two columns"""
    ys=np.arange(-300,-58,1.6); xs=np.arange(-62,62,1.6); c=lanex(ys); X=c[:,None]+xs[None]; Y=np.repeat(ys[:,None],len(xs),1); Z=H(X.ravel(),Y.ravel())+.30; nx=len(xs); i=(np.arange(len(ys)-1)[:,None]*nx+np.arange(nx-1)).ravel(); Q=np.stack([i,i+1,i+nx+1,i+nx],1); o=mk_mesh('SAND3',np.c_[X.ravel(),Y.ravel(),Z],Q,cl,mat=m_sand())
    e=np.clip((62-np.abs(np.repeat(xs[None],len(ys),0)))/26.,0,1)*np.clip((ys[:,None]+300)/22.,0,1)*np.clip((-58-ys[:,None])/26.,0,1); attr(o,'edge',e.ravel()); o.visible_shadow=False; keyvis(o,323/24.,1e9); return o
def smokes(F,H,rs):
    w=F[:,2]
    # smoke: lit plumes over the burning lines, smoke in front of the giant's legs and around the lens early on
    sp=[];ss=[];sd=[];sw=[]
    def sm_(p,wd,h,de,wa): sp.append(p); ss.append((wd,1,h)); sd.append(de); sw.append(wa)
    for px,py,tt,d,wd,h,de,wa in [(420,575,6,150,70,38,0.65,0.75),(520,580,6,155,70,38,0.6,0.9),(600,530,5.5,165,56,32,0.5,1.0),(470,500,4.2,152,60,34,0.65,0.9),(620,440,4,165,56,32,0.6,1.0),(480,180,1.8,128,70,40,0.8,0.95),(330,210,1.5,120,70,40,0.55,0.6),(430,560,10.5,152,60,32,0.5,0.55),(640,250,1.0,128,60,36,0.6,1.0),(760,200,1.8,136,60,30,0.5,1.0)]: sm_(U(tt,px,min(py,535),d)-v(0,0,h*.42),wd,h,de,wa)
    # 2.4 m behind its fire: on the very same spot smoke and flame are one plane for the renderer, and the flame went missing on single frames (604, 620, 628, 638)
    lf=F[(F[:,0]<-24)&(F[:,1]>-190)&(F[:,1]<150)]          # red-orange ground haze over the burning left slope
    for i in rs.choice(len(lf),min(10,len(lf)),replace=False): s=rs.uniform(26,40); x,y=lf[i,:2]; sm_(v(x+.5,y+2.4,float(H(np.array([x]),np.array([y]))[0])+1.),s*1.9,s*.62,rs.uniform(.40,.62),1.)
    val=np.nonzero(F[:,1]>-318)[0]; big=val[np.argsort(-w[val])]
    for i in range(24): a=F[val[rs.randint(len(val))]]; s=rs.uniform(32,58); x,y=a[0]+rs.normal(0,6),a[1]+rs.normal(4,6); sm_(v(x,y,float(H(np.array([x]),np.array([y]))[0])-s*.08),s*1.5,s*.85,rs.uniform(.25,.50),rs.uniform(.65,1.))
    for i in range(9): x,y=rs.normal(10,130),rs.uniform(90,480); s=rs.uniform(90,140); sm_(v(x,y,float(H(np.array([x]),np.array([y]))[0])-s*.12),s*1.8,s*.6,rs.uniform(.25,.45),rs.uniform(.0,.25))
    A_=CAM[479,:2]; B_=np.array([-14.,0.]); ab=B_-A_; pp=np.array(sp)[:,:2]; u_=((pp-A_)@ab)/(ab@ab); lat=np.abs((pp-A_)@np.array([-ab[1],ab[0]]))/np.linalg.norm(ab); p4,p5=P(399/24.,np.array(sp)),P(479/24.,np.array(sp)); col_=((p4[:,2]>0)&(p4[:,0]>250)&(p4[:,0]<800)&(p4[:,1]>320))|((p5[:,2]>0)&(p5[:,0]>280)&(p5[:,0]<760)&(p5[:,1]>370)); sd=[d*(.35 if k else 1.) for d,k in zip(sd,col_)]; sd=[d*(.22 if .2<a<1.12 and l<34 else 1.) for d,a,l in zip(sd,u_,lat)]        # keep the view to the tower clear
    rd=ribdist(np.array(sp)); wd_=np.array(ss)[:,0]; y_=np.array(sp)[:,1]; k=~((rd-wd_*.32<12)&(y_>-300)&(y_<-55)); n_=np.arange(len(sp)); global EARLY; EARLY=int(((n_<10)&k).sum()); return [[a for a,b in zip(L,k) if b] for L in(sp,ss,sd,sw)]          # no dust over the columns
def windows(p,sz,dens=None,early=None):
    early=EARLY if early is None else early
    """first and last frame on which each card is on screen and still worth drawing (at least 2% opacity over 10 px); the hand-placed opening smoke leaves with the opening"""
    p=np.asarray(p,float); sz=np.asarray(sz,float); on=np.zeros((NF,len(p)),bool)
    for f in range(0,NF,3):
        q=P(f/24.,p); k=747./np.maximum(q[:,2],.1); w=sz[:,0]*k; h=sz[:,2]*k; o=(q[:,2]>3)&(q[:,0]+w/2>0)&(q[:,0]-w/2<960)&(q[:,1]>0)&(q[:,1]-h<540)&(w>10)
        if dens is not None: o&=1-np.exp(-np.asarray(dens)*1.1*np.clip((q[:,2]-10)/24.,0,1))>.02
        on[max(f-3,0):f+4]|=o
    if dens is not None: on[330:,:early]=False
    any_=on.any(0); return np.where(any_,on.argmax(0)+1,-9),np.where(any_,NF-on[::-1].argmax(0),-9)
KF=45
def dies(p,z_=None):
    """frame at which a fire on the left starts to die down (over KF frames). In the clip only two groups still burn there at 600-690, small ones; the rest has gone out"""
    p=np.asarray(p,float); q=P(599/24.,p); a=P(639/24.,p); left=(a[:,2]>3)&(a[:,0]<520)&(p[:,1]>40)&(p[:,1]<420); keep=(((q[:,0]-142)/58)**2+((q[:,1]-412)/26)**2<1)|(((q[:,0]-290)/62)**2+((q[:,1]-406)/26)**2<1); rk=np.random.RandomState(41); k=np.where(left&~keep,560+34*rk.rand(len(p)),1e5); print('fx3: %d fires on the left die down at 560-640, %d stay'%((k<1e4).sum(),(left&keep).sum())); return k
def cards(name,ca,p,ix,sz,dens,lib,c,lt=None,k1=None):
    """lt per card: 0 always, -1 leaves over frames 324-346, +1 arrives there"""
    p=np.array(p,np.float32); sz=np.array(sz,float); f0,f1=windows(p,sz,dens); lt=np.zeros(len(p)) if lt is None else np.asarray(lt,float); f0=np.where((lt>0)&(f0>0),np.maximum(f0,325),f0); f1=np.where((lt<0)&(f1>0),np.minimum(f1,346),f1); me=bpy.data.meshes.new(name); me.vertices.add(len(p)); me.vertices.foreach_set('co',p.ravel()); ob=bpy.data.objects.new(name,me); c.objects.link(ob); attr(ob,'ix',np.array(ix),'INT'); attr(ob,'sc',sz,'FLOAT_VECTOR'); attr(ob,'f0',f0.astype(np.float32)); attr(ob,'f1',f1.astype(np.float32)); attr(ob,'lt',lt.astype(np.float32))
    # Every card is an instance on every frame, with a fixed id. With a changing Selection the later cards were renumbered: Cycles then paired different cards for the motion vectors (false motion of hundreds of px) and each card's random look (flame phase, mirror, brightness) jumped.
    # The numbers themselves are those the cards had at frame 324.
    w0,w1=(windows(p,sz,dens)); on=(w0<=324)&(w1>=324)&(lt<=.5); rk=np.empty(len(p),int); k_=np.r_[np.nonzero(on)[0],np.nonzero(~on)[0]]; rk[k_]=np.arange(len(p)); attr(ob,'id',rk,'INT')
    # full strength while a card is on screen, FD frames of fade before and after; one file for the whole film, 1-720
    u0=np.where(f0<=1,-1e4,f0-FD); u1=np.where(f0<0,-1e4,np.where(f1>=NF,1e5,f1)); attr(ob,'u0',u0.astype(np.float32)); attr(ob,'u1',u1.astype(np.float32)); attr(ob,'k1',np.full(len(p),1e5,np.float32) if k1 is None else np.asarray(k1,np.float32))
    g=G(name); d=g.vm('SUBTRACT',g.node('GeometryNodeObjectInfo',{'Object':ca},out='Location'),g.node('GeometryNodeInputPosition')); x,y,_=g.sep(d); fr_=g.node('GeometryNodeInputSceneTime',out='Frame'); up=((fr_-g.attr('u0'))/float(FD)).clamp(); dn=((g.attr('u1')+float(FD)-fr_)/float(FD)).clamp(); ease=lambda t:t*t*(t*-2.+3.); win=ease(up)*ease(dn)*ease(((g.attr('k1')+float(KF)-fr_)/float(KF)).clamp()); ci=g.node('GeometryNodeCollectionInfo',{'Collection':lib,'Separate Children':True,'Reset Children':True})
    LT=g.node('ShaderNodeValue'); LT.n.name='LATE'; a_=g.attr('lt'); fade=(a_>.5)*LT+(a_<-.5)*(1.-LT)+(a_.abs()<.5)*1.; fade=fade*win
    if dens is None: size=fade.max(1e-4)          # flames grow and shrink
    else: size=(((fr_+1.5)>g.attr('u0'))*((fr_-1.5)<(g.attr('u1')+float(FD)))).max(1e-4)          # smoke keeps its size and fades by opacity ('fade' in m_smoke); the size only switches while it is invisible
    pts=g.node('GeometryNodeStoreNamedAttribute',{'Geometry':g.inp,'Name':'fade','Value':fade},data_type='FLOAT',domain='POINT')
    g.out(g.node('GeometryNodeInstanceOnPoints',{'Points':pts,'Instance':ci,'Pick Instance':True,'Instance Index':g.attr('ix','INT'),'Rotation':g.vec(0.,0.,y._m('ARCTAN2',x)+math.pi/2),'Scale':g.vm('SCALE',g.attr('sc','FLOAT_VECTOR'),scale=size)})); g.apply(ob); return ob
def build(M,cl,q):
    sc=bpy.context.scene; ca=sc.camera; H=ground(); rs=np.random.RandomState(8); lib=coll('_fx3cards'); lib2=coll('_fx3smoke'); lib3=coll('_fx3ember')
    [(card('c3_flame'+k,lib,m_fire(k),.47,.02,.56),card('c3_smoke'+k,lib2,m_smoke(k))) for k in ATL]; mk_mesh('c3_ember',np.array([(1,0,-.7),(-1,0,-.7),(0,1,.7),(0,-1,.7)],float),np.array([[0,1,2],[0,1,3],[2,3,0],[2,3,1]]),lib3,mat=m_ember())
    F=sites(); nr=np.array([np.hypot(CAM[:112,0]-x_,CAM[:112,1]-y_).min() for x_,y_ in F[:,:2]]); F[:,2]*=np.where((F[:,1]<-318)&(nr<42),.36,1.)          # opening: fires close to the lens were far too big
    z=H(F[:,0],F[:,1]); n=len(F); w=F[:,2]; left=(F[:,0]<-24)&(F[:,1]>-190)&(F[:,1]<210); z=z+left*rs.uniform(6.5,11.5,n); w=w*np.where(left,1.5,1.); hh=w*.5*rs.uniform(1.25,2.5,n);          # on the wooded left slope the flames stand in the crowns, or the forest would hide them
    Pf=np.stack([F[:,0],F[:,1],z-hh*.05],1)
    o=cards('FIRES3',ca,Pf,rs.randint(0,3,n),np.stack([w,0*w+1,hh],1),None,lib,cl,lt=np.where((F[:,1]>-318)&(F[:,1]<-45),-1,0),k1=dies(Pf)); camonly(o)
    r2=np.random.RandomState(77)          # own numbers: the main sequence must stay as it was, or smoke and embers before 325 would change
    B=sites_late(F,H); B=B[(B[:,1]<-45)|(B[:,2]>1e9)]; zb=H(B[:,0],B[:,1]); lb=(B[:,0]<-24)&(B[:,1]>-190); zb=zb+lb*r2.uniform(5.,9.,len(B)); o=cards('FIRES3L',ca,np.stack([B[:,0]+.2,B[:,1]+.9,zb-B[:,3]*.05],1),r2.randint(0,3,len(B)),np.stack([B[:,2],0*B[:,2]+1,B[:,3]],1),None,lib,cl,lt=np.ones(len(B)),k1=dies(np.stack([B[:,0],B[:,1],zb],1))); camonly(o); sand(H,cl)
    sp,ss,sd,sw=smokes(F,H,rs)
    qs_=P(664/24.,np.array(sp)); kr=(qs_[:,2]>3)&(qs_[:,0]>540)&(qs_[:,0]<1010)&(qs_[:,1]>330)&(qs_[:,1]<560); print('fx3: %d smoke puffs in the right middle thin out at 560-605'%kr.sum())          # wet reeds under thin golden haze there in the clip
    o=cards('SMOKE3',ca,sp,np.arange(len(sp))%3,ss,sd,lib2,cl,k1=np.where(kr,560.,1e5)); attr(o,'dens',np.array(sd)); attr(o,'warm',np.array(sw)); attr(o,'front',np.array([1. if q[1]<-45 and q[1]>-318 else 0. for q in sp]))
    tq=np.array([(-34*(1-u)**1.6+s_*24*(1-u)**1.25,0.,65.*u) for u in np.linspace(.12,1,8) for s_ in(-1,1)]); hid=np.zeros(len(sp))          # smoke cards that stand in front of the tower at 500-680
    for f_ in range(500,681,20):
        a_=P((f_-1)/24.,tq); b_=P((f_-1)/24.,np.array(sp)); k_=747./np.maximum(b_[:,2],1.); W_,H_=np.array(ss)[:,0]*k_,np.array(ss)[:,2]*k_; hid=np.maximum(hid,(b_[:,2]>1)&(b_[:,2]<a_[:,2].mean()+8)&(b_[:,0]+W_*.42>a_[:,0].min())&(b_[:,0]-W_*.42<a_[:,0].max())&(b_[:,1]>a_[:,1].min())&(b_[:,1]-H_*.9<a_[:,1].max()))
    attr(o,'tower',hid.astype(np.float32)); print('fx3: %d smoke cards kept off the tower'%hid.sum()); camonly(o)
    for nm,(c,(_,r_,fw,_u)) in look.CARDS.items():         # the two smoke banks round Hanuman
        b=mk_mesh('BANK3_'+nm,np.array([(-140,0,-98),(140,0,-98),(140,0,98),(-140,0,98)],float),np.array([[0,1,2,3]]),cl,mat=look.bank_material(nm)); b.location=c; b.rotation_euler=(0,0,math.atan2(r_[1],r_[0])); camonly(b); keyvis(b,0,340/24.)
    for i,(D_,px,wd,h_,k_) in enumerate(look.DUST):
        c=U(311/24.,px,300,D_); o_,r_,_f,_u=axes(311/24.); gz=float(np.median(H(c[0]+r_[0]*np.linspace(-wd/3,wd/3,40),c[1]+r_[1]*np.linspace(-wd/3,wd/3,40)))); b=mk_mesh('DUST3_%d'%i,np.array([(-wd/2,0,-.12*h_),(wd/2,0,-.12*h_),(wd/2,0,h_),(-wd/2,0,h_)],float),np.array([[0,1,2,3]]),cl,mat=look.dust_material(i)); b.location=(c[0],c[1],gz); b.rotation_euler=(0,0,math.atan2(r_[1],r_[0])); camonly(b); keyvis(b,254/24.,393/24.); print('dust',i,c.round(),'ground',round(gz,1))
    # embers: analytic rise and swirl
    N=1810          # fixed, whatever the build quality: the lamps below take their places from the same random sequence, so another number of sparks moved a lamp into the foot of the tower
    j=rs.randint(n,size=N); Pe=Pf[j]+np.stack([rs.normal(0,1,N)*w[j]*.28,rs.normal(0,1.5,N),0*z[j]],1); me=bpy.data.meshes.new('EMBERS3'); me.vertices.add(N); me.vertices.foreach_set('co',Pe.astype(np.float32).ravel()); eo=bpy.data.objects.new('EMBERS3',me); cl.objects.link(eo); attr(eo,'ph',rs.rand(N)); attr(eo,'sz',.035+.075*rs.rand(N)**3)
    g=G('embers3'); ph=g.attr('ph'); t=g.sec(); life=(t*.22+ph*13.7).fract(); a=ph*91.; h_=life*(9.+(ph*53.).fract()*14.); off=g.vec((a+life*9.).sin()*(.4+life*2.4)+life*3.2,(a*1.7+life*7.).cos()*(.3+life*1.8),h_+.6); pts=g.node('GeometryNodeSetPosition',{'Geometry':g.inp,'Offset':off}); ci=g.node('GeometryNodeCollectionInfo',{'Collection':lib3,'Separate Children':True,'Reset Children':True}); dc=g.vm('LENGTH',g.vm('SUBTRACT',g.node('GeometryNodeObjectInfo',{'Object':ca},out='Location'),g.node('GeometryNodeInputPosition'))); sz=g.attr('sz')*((life*-1.+.988)/.988).max(0.)*((life-.012)*12.).max(0.).min(1.)*((dc/95.).min(1.)._m('POWER',1.4))          # sparks close to the lens stay sparks. A spark has no size on the frames where it jumps from the end of its path back to the start (one frame is .0092 of its life)
    g.out(g.node('GeometryNodeInstanceOnPoints',{'Points':pts,'Instance':ci,'Pick Instance':True,'Rotation':g.vec(a,a*2.+t*5.,a*3.),'Scale':g.vec(sz,sz,sz)})); g.apply(eo); camonly(eo)
    # warm light: one flickering lamp per cluster of flames
    K=min(64,n); E_=2.0e6/w.sum(); C=F[rs.choice(n,K,replace=False),:2].copy()
    for _ in range(14):
        l=((F[:,None,:2]-C[None])**2).sum(2).argmin(1)
        for k in range(K):
            if (l==k).any(): C[k]=F[l==k,:2].mean(0)
    kd=dies(Pf)<1e4
    for k in range(K):
        s=w[l==k].sum()
        if s<=0: continue
        L=bpy.data.lights.new('FIRE%02d'%k,'POINT'); L.color=(1.,.40,.055); L.shadow_soft_size=2.5; o=bpy.data.objects.new('FIRE%02d'%k,L); cl.objects.link(o); o.location=(C[k][0],C[k][1],float(H(C[k][:1],C[k][1:])[0])+4.); f=1+.10*np.sin(T*11+k*2.1)+.08*np.sin(T*23.7+k*5.3)+.06*np.sin(T*37.1+k*1.3); bake(L,'energy',E_*s*f*np.interp(T*24+1,[682,720],[1,.35])*(1-(.62 if -318<C[k][1]<-45 else 0.)*sm(324,346,T*24+1))*(1-(w[(l==k)&kd].sum()/s)*sm(565,635,T*24+1)),'LIGHT')
    for k,y in enumerate(np.linspace(-282,-150,9)):          # fire-lit ground in the lane between the two columns
        x=float(lanex(y)); L=bpy.data.lights.new('FIRE9%d'%k,'POINT'); L.color=(1.,.47,.075); L.shadow_soft_size=2.; o=bpy.data.objects.new('FIRE9%d'%k,L); cl.objects.link(o); o.location=(x,y,float(H(np.array([x]),np.array([y]))[0])+3.6); bake(L,'energy',(1.5e4-.9e4*sm(324,346,T*24+1))*(1+.10*np.sin(T*9.+k*1.7)+.07*np.sin(T*21.+k*3.1))*np.interp(T*24+1,[330,385,520,560],[0,1,1,.3]),'LIGHT')
    for c in(lib,lib2,lib3): hide(c)
    print('fx3: %d flame cards, %d smoke cards, %d embers, %d lamps'%(n,len(sp),N,K))
