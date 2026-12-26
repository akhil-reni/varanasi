"""env.py: hills, crags, temples and forest of the v3 valley. Terrain relief is numpy, rocks and trees are Poly Haven CC0 scans, temples are Sculta models.
  height(x,y) / hz(x,y)   ground height (vectorised / scalar); the rock scans and temples stand on top of it
  build(M,coll,q)         adds everything to the scene
  libraries: tools/bl.py -P v3/env.py -- lib trees|rocks|temples   ->  lib/env_trees.blend, env_rocks.blend, env_temples.blend"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import sys,os,math,json; ROOT=(LANKA+'/'); sys.path[:0]=[p for p in(ROOT+'v3',ROOT+'v2',ROOT+'src') if p not in sys.path]
import numpy as np
from core import *
from cam2 import *
import world2
from core import sm5
from world import noise,fbm,ridged,axis,grid
PH=ROOT+'assets/ph/'; LIB=ROOT+'lib/'
# ================================================================== relief
LEDGE=np.array([(-900,420,150),(-560,350,118),(-400,322,97),(-330,300,90),(-262,285,78),(-205,282,68),(-150,300,62),(-118,325,40)],float)   # front edge of the temple terrace: x, y, top z
MOUND=[(-8,-340,44,24,17),(-40,-328,43,24,16)]                                                                     # x, y, top, radii: tree-topped hill beside Hanuman
def gb(x,y,cx,cy,rx,ry): return np.exp(-(((x-cx)/rx)**2+((y-cy)/ry)**2))
PONDS=[(58,470,30,10),(4,512,36,9),(34,548,52,9),(30,690,70,13),(-34,640,40,9),(104,585,34,9),(120,760,90,15),(-20,810,80,12),(-88,214,15,6),(74,372,17,6)]     # standing water: x, y, radii
def clearing(x,y): return sm(.06,.19,fbm(np.asarray(x,float)/62.,np.asarray(y,float)/50.,3,131))
BACK=(10.,-478.)
def backslope(x,y):
    """(weight, height) of the dark slope behind the tail"""
    x=np.asarray(x,float); y=np.asarray(y,float); dx,dy=x-BACK[0],y-BACK[1]; R_=np.hypot(dx,dy); az=np.degrees(np.arctan2(dx,dy)); n=fbm(x/31.,y/31.,4,231); cr=np.interp(az,[-128,-112,-60,-50,-43,-37],[24,47,47,45,32,20])+4.*n; return sm(56,66,R_)*sm(-36,-41,az)*sm(-132,-120,az)*sm(230,180,R_),6.+(cr-6.)*sm(60,124,R_+9*n)
def ridge(x,y,c={}):
    """dark hillside under the lens in frames 1-110: relief fitted so that its crest falls on the edge measured in the clip (lib/env_ridge.npz)"""
    if not c: z=np.load(LIB+'env_ridge.npz'); c.update(d=z['d'].astype(float),x0=float(z['x0']),y0=float(z['y0']),h=float(z['h']))
    d=c['d']; a=(x-c['x0'])/c['h']; b=(y-c['y0'])/c['h']; ok=(a>=0)&(b>=0)&(a<d.shape[0]-1)&(b<d.shape[1]-1); a=np.where(ok,a,0); b=np.where(ok,b,0); i=a.astype(int); j=b.astype(int); u=a-i; w=b-j; return np.where(ok,d[i,j]*(1-u)*(1-w)+d[i+1,j]*u*(1-w)+d[i,j+1]*(1-u)*w+d[i+1,j+1]*u*w,0.)
def _pondz(cache={}):
    if not cache: cache['z']=[float(height(np.array([a]),np.array([b]),False,False)[0])-.5 for a,b,_,_ in PONDS]
    return cache['z']
def height(x,y,detail=True,ponds=True):
    x=np.asarray(x,float); y=np.asarray(y,float); x,y=np.broadcast_arrays(x,y); sh=x.shape; x=x.ravel(); y=y.ravel(); z=world2.height(x,y,detail); n=fbm(x/60.,y/60.,4,51) if detail else 0*x; n2=fbm(x/17.,y/17.,4,57) if detail else 0*x; r=ridged(x/34.,y/34.,4,59)-.9 if detail else 0*x
    # right-hand hill, creeping toward the axis beyond the tower
    e=100-42*sm(140,360,y)+9*n; H=(9+30*sm(-300,-130,y)-4*sm(60,240,y))*(1-.45*sm(330,560,y)); R=H*sm(0,48,x-e)+.03*np.clip(x-e-40,0,400); R=R+(3.5*n+2.2*n2+3.*r)*sm(4,40,x-e); R=np.maximum(R,(30+2*n2)*np.exp(-(((x-116)/27.)**2+((y-186)/36.)**2)**2))+5*np.maximum(fbm(x/28.,y/34.,3,83),0)*sm(10,60,x-e)
    # left-hand slopes, then the terrace the temples stand on
    e=-48-30*sm(60,-250,y)-.0*y+12*n; H=20+16*sm(-60,200,y); L=H*sm(0,150,e-x)+.05*np.clip(e-x-120,0,900); L=L+(4*n+2.2*n2+3.*r)*sm(4,50,e-x)
    lx,ly,lz=LEDGE.T; fy=np.interp(x,lx,ly)+7*n+5*n2; tz=np.interp(x,lx,lz)*sm(-105,-150,x); st=sm(-9,7,y-fy); top=tz-(tz-22*sm(-104,-185,x))*sm(80,180,y-fy)+1.2*n2; L=L*(1-.42*sm(70,8,np.interp(x,lx,ly)-y)*sm(-128,-150,x)); L=L*(1-.80*sm(300,430,y)*sm(-210,-150,x)); L=np.where(x<-100,L*(1-st)+np.maximum(top,L)*st,L)
    # hazy ridges at the back of the valley
    F=np.maximum.reduce([112*gb(x,y,-370,880,150,95),86*gb(x,y,-250,930,130,80),62*gb(x,y,-130,980,130,80),40*gb(x,y,-50,1150,130,80),50*gb(x,y,-60,1050,200,110),34*gb(x,y,60,1500,900,240),40*gb(x,y,520,900,260,200)])+(15*n+7*r+5*n2+9*(ridged((x+y*.3)/46.,y/90.,5,63)-1.))*sm(520,700,y)
    for yc,h_,w_,sd in((610,30,34,1),(735,38,40,2),(890,47,52,3),(1090,57,70,4),(1360,70,110,5)):                    # receding low hills, dipping where the sun stands
        F=np.maximum(F,(h_*(.72+.42*fbm(x/130.+sd*7,y/260.+sd,4,140+sd))+4.*n+3.4*(ridged((x-y*.4)/38.,y/70.,4,150+sd)-1.)+1.6*n2)*(1-.42*np.exp(-((x-34)/(60+.10*yc))**2))*np.exp(-((y-yc-26*np.sin(x/95.+sd*2)-22*fbm(x/70.,0*x+sd,3,160+sd))/w_)**2))
    k=sm(-318,-262,y); z=np.where(y>-318,np.maximum(z,0)*0+z+k*np.maximum(np.maximum(R,0)+np.maximum(L,0),F*sm(420,640,y)),z)
    if (y<-270).any():
        z=z-9*gb(x,y,24,-362,19,17)-9*gb(x,y,2,-352,20,16)
        for px_,py_,d_,a_,r_ in((430,345,20,2.6,8),(330,360,26,3.,10),(560,300,19,1.6,6)): c_=U(59/24.,px_,py_,d_); z=z-a_*gb(x,y,c_[0],c_[1],r_,r_)
        z=z+ridge(x,y)-.7*sm(-412,-428,y)*sm(-70,-50,x); lw=sm(-52,-80,x)*sm(-282,-326,y); z=z+lw*(4.+.02*np.clip(-x-80,0,400)+1.5*n2-z); bw,bz=backslope(x,y); z=z+bw*(bz+1.6*n2+1.3*r-z)
        if detail:                                                   # tilted rock beds on the dark hillside
            w_=.6*fbm(x/5.,y/5.,3,71); u_=(x*.55+y*.835)/(2.7+.9*fbm(x/21.,y/21.,2,77))+2.4*w_; s_=u_-np.floor(u_); m_=sm(.35,.62,.5+.5*fbm(x/9.,y/9.,3,73))*sm(-398,-424,y); z=z+m_*(.80*np.where(s_<.82,s_/.82,(1-s_)/.18)-.25)
    far_=sm(-130,-230,x)*sm(60,-120,y); z=z+far_*(12+.10*np.clip(-x-200,0,300)+3*n2-z)                             # low ground at far left, behind the giant
    op=sm(420,600,y)*(1-sm(75,150,np.abs(x-34)-.10*np.clip(y-600,0,900))); cz=20+.30*np.clip(y-600,0,None)**.72; z=np.where(z>cz,z+op*(cz+.12*(z-cz)-z),z)      # keep the ground line open under the sun
    kb=np.exp(-(((x-32)/62.)**2+((y-612)/40.)**2)**2); z=z+kb*(27.4+.5*n2-z)
    cl_=clearing(x,y)*sm(-290,-240,y)*sm(700,560,y)*sm(56,74,np.abs(x-25-.02*y)); st_=3.1; k_=z/st_; z=z+cl_*.72*(st_*(np.floor(k_)+sm(.62,1.,k_-np.floor(k_)))-z)       # old field terraces in the clearings
    if ponds and (y>150).any():
        for (a_,b_,c_,d_),zp in zip(PONDS,_pondz()): m_=np.exp(-(((x-a_)/c_)**2+((y-b_)/d_)**2)**2*.55); z=z+m_*(zp-.8-z)
    return z.reshape(sh)
def mound(x,y):
    """tree-topped hill beside Hanuman, height above the ground; a separate, unmoving object; its height is a compromise between the clip at frames 130-180 and at 300"""
    n2=fbm(x/17.,y/17.,4,57); r_=ridged(x/22.,y/22.,4,61)-.9; g=height(x,y); z=g-3
    for cx,cy,t,rx,ry in MOUND: b=np.exp(-((np.abs((x-cx)/rx)**2.6+np.abs((y-cy)/ry)**2.6))); z=np.maximum(z,g-3+(t+1.6*n2+2.6*r_-g+3)*b)
    return z
SEA=24.4                                                             # level of the open water
HOLD=(36.,544.,27.2)                                                  # Kumbhakarna's one fixed foothold; level pad of 13 m radius
FARY=430.; FARX=-118.                                                 # everything beyond is rebuilt for frames 325-720
def isfar(x,y): x,y=np.asarray(x,float),np.asarray(y,float); return ((y>FARY)&(x>FARX))|((y>640)&(x>-560))                   # and the last ridge behind the left hills, or its cut end would hang in the sky
def headland(x,y,detail=True):
    n=(4.5*fbm(x/70.,y/90.,3,321)+2.0*fbm(x/19.,y/24.,3,322)) if detail else 0*x
    return (np.interp(x,[-560,-430,-330,-230,-160,-105,-70],[138,124,99,69,46,31,18])+n)*np.exp(-((y-862-18*np.sin(x/80.))/(105.+15*np.sin(x/47.)))**2)
def shore(x,y,c={}):
    if not c: z=np.load(LIB+'env_kfoot.npz'); c.update({k:z[k] for k in z.files})
    kn=c['kn']; w=np.exp(-((np.clip(x,-60,170)[:,None]-kn)/22.)**2); return (w/w.sum(1,keepdims=True))@c['c']
POOLS=[(60,474,30,8,17.6),(-24,520,34,8,22.6),(92,590,26,6,25.2),(2,618,44,6,25.4),(70,650,34,5,26.0)]                               # wet ground glinting between him and the crest: x, y, radii, level
def height2(x,y,detail=True,under=0.):
    """new far ground: flats rising to a low crest at y=690 whose skyline is the clip's, level pad under the foot, nothing behind"""
    x=np.asarray(x,float); y=np.asarray(y,float); x,y=np.broadcast_arrays(x,y); sh=x.shape; x=x.ravel(); y=y.ravel(); z=height(x,y,detail).ravel(); m=isfar(x,y)
    if m.any():
        X,Y,Z=x[m],y[m],z[m]; n=fbm(X/17.,Y/17.,4,57) if detail else 0*X; n1=fbm(X/60.,Y/60.,4,51) if detail else 0*X; zc=shore(X,Y); b=np.minimum(Z,24.); t=b+sm(455,560,Y)*(zc+(.6*n+.3*n1)*sm(690,640,Y)-b)
        for a_,b_,c_,d_,l_ in POOLS: t=t+np.exp(-(((X-a_)/c_)**2+((Y-b_)/d_)**2)**2*.55)*(l_-.6-t)
        q=np.hypot(X-HOLD[0],Y-HOLD[1]); t=t+(1-sm(13,34,q))*(HOLD[2]-t); t=t-under*3.*(1-sm(.55,.95,np.hypot((X-HOLD[0])/165.,(Y-HOLD[1])/74.))); ye=678+15*fbm(X/27.,0*X+3,3,301)+7*fbm(X/8.,0*X+5,3,302); inl=sm(.16,.34,fbm(X/21.,Y/8.,4,303))*sm(612,650,Y); t=t-inl*(t-(SEA-1.3)); bar=sm(.22,.36,fbm(X/33.,Y/7.,3,304))*sm(790,730,Y); t=np.where(Y>ye-4,t+sm(ye-4,ye+7,Y)*(SEA-1.6+bar*2.7-t),t); t=t-60.*sm(796,815,Y)*(X>-20)
        HL=headland(X,Y,detail); t=np.where(Y>690,np.maximum(t,HL),t); lft=Z+sm(640,705,Y)*(np.maximum(HL,(25.2+.9*n)*sm(1040,960,Y)-60*sm(960,1100,Y))-Z); u=sm(-128,-106,X); new=Z+sm(430,470,Y)*sm(-118,-100,X)*(t-Z); z[m]=np.where(Y>640,lft*(1-u)+t*u,new)
    return z.reshape(sh)
def hz(x,y): return float(height(np.array([float(x)]),np.array([float(y)]))[0])
# ===== end relief
# ================================================================== libraries (run once)
TREES=[('island_tree_01','island_tree_01_LOD0',9.),('island_tree_02','island_tree_02_LOD0',8.),('island_tree_03','island_tree_03_LOD0',7.),('tree_small_02','tree_small_02_LOD0',10.),('jacaranda_tree','jacaranda_tree_LOD0',13.),('searsia_burchellii','searsia_burchellii_large_LOD0',6.),('searsia_burchellii','searsia_burchellii_medium_LOD0',5.),('othonna_cerarioides','othonna_cerarioides_a',5.),('pachira_aquatica_01','pachira_aquatica_01_leaves_d',6.)]   # asset, object, height in the scene (m)
LODS=[(60000,24000),(15000,3500),(2400,500)]                                       # leaves, bark triangles
NPALM=3; NTREE=len(TREES)
CROWNS=[('rain',15.,11.5,19,.46),('umbrella',9.5,7.5,8,.22),('banyan',18.,12.,28,.62),('acacia',12.,8.5,13,.34),('thicket',3.2,3.4,6,.6)]     # composite canopies of scanned foliage: name, height, crown radius, pads, dome depth
NCROWN=len(CROWNS); NDEAD=2; NALL=NTREE+NPALM+NCROWN+NDEAD; K_PALM=NTREE; K_CROWN=NTREE+NPALM; K_DEAD=K_CROWN+NCROWN
HT=[9.,8.,7.,10.,13.,6.,5.,5.,6.,11.,11.,11.,15.,9.5,18.,12.,3.2,9.,10.]                                                       # height at scale 1, by species
CRAD=[3.6,3.4,2.6,3.2,8.,2.9,2.2,1.5,1.6,2.6,2.6,2.6,11.5,7.5,12.,8.5,3.4,2.5,2.5]                                 # crown radius at scale 1, by species
GRASS=[('grass_medium_01',4),('grass_medium_02',3),('fern_02',2),('shrub_02',2)]
ROCKS=dict(cliffA='namaqualand_cliff_01',cliffB='namaqualand_cliff_02',heap='namaqualand_boulder_02',block='namaqualand_boulder_03',dome='namaqualand_boulder_04',knob='boulder_01',face='mountainside',strataA='rock_face_01',strataB='rock_face_02')
def _gltf(i):
    import bpy
    f=[g for g in sorted(os.listdir(PH+i)) if g.endswith('.gltf')][0]; b=set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=PH+i+'/'+f); bpy.context.view_layer.update(); return [o for o in bpy.data.objects if o not in b and o.type=='MESH']
def _arr(o):
    m=o.data; m.calc_loop_triangles(); V=np.empty(len(m.vertices)*3,np.float32); m.vertices.foreach_get('co',V); V=V.reshape(-1,3); T_=np.empty(len(m.loop_triangles)*3,np.int32); m.loop_triangles.foreach_get('vertices',T_); mi=np.empty(len(m.loop_triangles),np.int32); m.loop_triangles.foreach_get('material_index',mi); W=np.array(o.matrix_world); return V@W[:3,:3].T+W[:3,3],T_.reshape(-1,3),mi
def _comps(V,F):
    """connected pieces after welding by position -> label per face"""
    q=np.round(V/1e-5).astype(np.int64); _,w=np.unique(q,axis=0,return_inverse=True); w=w.ravel(); f=w[F]; n=w.max()+1; L=np.arange(n)
    for _ in range(400):
        m=L[f].min(1); N_=L.copy(); [np.minimum.at(N_,f[:,k],m) for k in range(3)]; N_=N_[N_]
        if (N_==L).all(): break
        L=N_
    return np.unique(L[f[:,0]],return_inverse=True)[1].ravel()
def _cards(V,F,lab):
    """each leaf -> centre, long axis, cross axis (half sizes)"""
    n=lab.max()+1; vi=np.unique(np.stack([np.repeat(lab,3),F.ravel()],1),axis=0); l,i=vi[:,0],vi[:,1]; c=np.bincount(l,minlength=n).astype(float); C=np.stack([np.bincount(l,V[i,k],n)/c for k in range(3)],1); d=V[i]-C[l]; M_=np.zeros((n,3,3))
    for a in range(3):
        for b in range(3): M_[:,a,b]=np.bincount(l,d[:,a]*d[:,b],n)/c
    _,E=np.linalg.eigh(M_); A,B=E[:,:,2],E[:,:,1]; ra=np.zeros(n); rb=np.zeros(n); np.maximum.at(ra,l,np.abs((d*A[l]).sum(1))); np.maximum.at(rb,l,np.abs((d*B[l]).sum(1))); return C,A*ra[:,None],B*rb[:,None]
def lib_trees():
    import bpy; from world import palmmesh
    bpy.ops.wm.read_factory_settings(use_empty=True); mb=bpy.data.materials.new('env_bark'); ml=bpy.data.materials.new('env_leaf'); c=coll('env_trees'); done={}; rs=np.random.RandomState(4); pool=[]
    def expo(C,A,B,Q,H):
        """light reaching points Q from above through the leaves (1 = sky, 0 = under the canopy)"""
        h=max(H/26.,.12); lo=np.minimum(C.min(0),Q.min(0))-h; ij=lambda X:np.floor((X-lo)/h).astype(int); n=np.maximum(ij(C).max(0),ij(Q).max(0))+2; i=ij(C); g=np.bincount(np.ravel_multi_index(i.T,n),2*np.linalg.norm(A,axis=1)*np.linalg.norm(B,axis=1),int(np.prod(n))).reshape(n)/h**2
        for ax in(0,1): g=(np.roll(g,1,ax)+2*g+np.roll(g,-1,ax))/4
        ab=np.cumsum(g[:,:,::-1],2)[:,:,::-1]-g*.5; i=ij(Q); return np.exp(-.62*ab[i[:,0],i[:,1],i[:,2]])
    def emit(name,BV,BF,C,A,B):
        H_=float(max(C[:,2].max() if len(C) else 0,BV[:,2].max())); ex=np.concatenate([expo(C,A,B,BV,H_),np.repeat(expo(C,A,B,C,H_),4)]) if len(C) else np.ones(len(BV)); LV=np.stack([C-A,C-B-A*.12,C+A,C+B-A*.12],1) if len(C) else np.zeros((0,4,3)); LV=LV.reshape(-1,3); nb=len(BV); Q=np.arange(len(LV)).reshape(-1,4)+nb; ob=mk_mesh(name,np.concatenate([BV,LV]),[BF,Q],c); me=ob.data; me.materials.append(mb); me.materials.append(ml); me.polygons.foreach_set('material_index',(np.arange(len(me.polygons))>=len(BF)).astype(np.int32)); lv=np.concatenate([np.zeros(nb),np.repeat(rs.rand(len(C)),4)]); a=me.attributes.new('lv','FLOAT','POINT'); a.data.foreach_set('value',lv.astype(np.float32)); me.attributes.new('ex','FLOAT','POINT').data.foreach_set('value',ex.astype(np.float32)); print('LIB',name,len(BF),'bark tris',len(C),'leaves',flush=True)
    def solid(name,V,BF,LF):
        F=np.concatenate([BF,LF]); u,w=np.unique(F,return_inverse=True); ob=mk_mesh(name,V[u],w.reshape(-1,3),c); me=ob.data; me.materials.append(mb); me.materials.append(ml); me.polygons.foreach_set('material_index',(np.arange(len(F))>=len(BF)).astype(np.int32)); me.attributes.new('lv','FLOAT','POINT').data.foreach_set('value',rs.rand(len(u)).astype(np.float32)); zz=V[u][:,2]; me.attributes.new('ex','FLOAT','POINT').data.foreach_set('value',np.clip((zz/zz.max())**1.5,.08,1).astype(np.float32)); print('LIB',name,'full mesh',len(F),flush=True)
    for k,(i,on,H) in enumerate(TREES):
        if i not in done: done[i]={o.name:o for o in _gltf(i)}
        obs=[done[i][on]]+([done[i][on.replace('leaves','bark')]] if 'leaves' in on else []); Bk=[];Lf=[];nv=0;VV=[]
        for o in obs:
            V,F,mi=_arr(o); names=[m.name for m in o.data.materials]; isl=np.array(['lea' in n for n in names])[mi]; VV.append(V); Bk.append(F[~isl]+nv); Lf.append(F[isl]+nv); nv+=len(V)
        V=np.concatenate(VV); BF=np.concatenate(Bk); LF=np.concatenate(Lf); lo,hi=V.min(0),V.max(0); tz=V[np.unique(BF)] if len(BF) else V; base=tz[tz[:,2]<tz[:,2].min()+.06*(hi[2]-lo[2])].mean(0); V=(V-[base[0],base[1],tz[:,2].min()])*(H/(hi[2]-tz[:,2].min()))
        C,A,B=_cards(V,LF,_comps(V,LF)); s=np.linalg.norm(A,axis=1); print('TREE',on,'leaf pieces',len(C),'median half length %.3f'%np.median(s),flush=True)
        if len(C)<500: [solid('tree%02d_L%d'%(k,L),V,BF,LF) for L in range(3)]; continue                # few big compound leaves: keep the scan as it is
        if k in(1,3,4): hz_=C[:,2]/C[:,2].max(); sel=hz_>.30; D_=C[sel]; pool.append(((D_-D_.mean(0))/np.percentile(np.linalg.norm(D_-D_.mean(0),axis=1),92),nrm(A[sel]),nrm(B[sel]),np.linalg.norm(B[sel],axis=1)/np.maximum(np.linalg.norm(A[sel],axis=1),1e-6)))
        u,w=np.unique(BF,return_inverse=True); t=mk_mesh('tmp',V[u],w.reshape(-1,3),c)
        DB={}
        for L,(nl,nb) in enumerate(LODS):
            m=t.modifiers.new('d','DECIMATE'); m.ratio=min(1,nb/len(BF)); e=t.evaluated_get(bpy.context.evaluated_depsgraph_get()); me=bpy.data.meshes.new_from_object(e); t.modifiers.clear(); me.calc_loop_triangles(); bv=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',bv); bf=np.empty(len(me.loop_triangles)*3,np.int32); me.loop_triangles.foreach_get('vertices',bf); DB[L]=(bv.reshape(-1,3),bf.reshape(-1,3))
            n=min(nl,len(C)); p=np.minimum(s,np.percentile(s,98)); p=p/p.sum(); j=rs.choice(len(C),n,replace=False,p=p); area=(s*np.linalg.norm(B,axis=1)).sum(); have=(s*np.linalg.norm(B,axis=1))[j].sum(); g=min(math.sqrt(area/have)*(1.12,1.18,1.15)[L],6.); emit('tree%02d_L%d'%(k,L),bv.reshape(-1,3),bf.reshape(-1,3),C[j],A[j]*g,B[j]*g)
        if k in(0,3): [emit('tree%02d_L%d'%(K_DEAD+(k==3),L),*DB[L],np.zeros((0,3)),np.zeros((0,3)),np.zeros((0,3))) for L in range(3)]                      # dead, leafless twins
        bpy.data.objects.remove(t)
    for ci,(nm,H,R_,np_,dome) in enumerate(CROWNS):
        rc=np.random.RandomState(900+ci); BVs=[];Cs=[];n=0; pads=[]
        for j in range(np_):                                         # pads on a dome, golden-angle spread, a few low skirts
            u_=(j+.5)/np_; a=j*2.39996+rc.normal(0,.25); rr=R_*(.86*math.sqrt(u_))*rc.uniform(.88,1.1); zt=H*(1-dome*(rr/R_)**2)*rc.uniform(.93,1.02)-(H*.16*(rc.rand()<.22)); pr=R_*rc.uniform(.26,.44)*(1.15-.35*u_); pads.append((v(rr*math.cos(a),rr*math.sin(a),zt-pr*.45),pr))
        trunk=v(rc.normal(0,.25),rc.normal(0,.25),H*(.30 if nm!='thicket' else .06)); r0=H*.045 if nm!='thicket' else .08; P0=np.linspace([0,0,-.6],trunk,6)+rc.normal(0,.05*r0*4,(6,3)); parts=[tube(P0,r0*np.array([1.9,1.35,1.08,1.,.96,.92]),12)]
        for c0,pr in pads:                                           # limbs bow outward, then fork under each pad
            t_=np.linspace(0,1,9)[:,None]; mid=trunk*.45+c0*.55+v(0,0,-.12*H*(1-dome))+rc.normal(0,.03*H,3); L_=(1-t_)**2*trunk+2*t_*(1-t_)*mid+t_*t_*(c0-v(0,0,pr*.25)); L_[1:-1]+=rc.normal(0,.012*H,(7,3)); parts.append(tube(L_,np.linspace(r0*.55,r0*.10,9),7))
            for _ in range(5): e=c0+rc.normal(0,1,3)*[pr*.55,pr*.55,pr*.16]; m_=L_[-3]; parts.append(tube(np.stack([m_,(m_+e)/2+rc.normal(0,.05*pr,3),e]),np.array([r0*.12,r0*.07,r0*.02]),5))
        if nm=='banyan':
            for _ in range(26): c0,pr=pads[rc.randint(np_)]; x_,y_=c0[:2]*rc.uniform(.45,.85); parts.append(tube(np.linspace([x_,y_,c0[2]*.8],[x_+rc.normal(0,.3),y_+rc.normal(0,.3),-.3],6)+rc.normal(0,.06,(6,3)),np.full(6,rc.uniform(.04,.16)),5))
        bV=np.concatenate([p_[0] for p_ in parts]); off_=np.cumsum([0]+[len(p_[0]) for p_ in parts[:-1]]); fl=[np.asarray(f_)+o_ for p_,o_ in zip(parts,off_) for f_ in (p_[1] if isinstance(p_[1],(list,tuple)) else [p_[1]]) if len(f_)]; bF=np.concatenate([f_ if f_.shape[1]==3 else np.concatenate([f_[:,[0,1,2]],f_[:,[0,2,3]]]) for f_ in fl])
        for L,nl in enumerate((90000,28000,9000)):
            CC=[];AA=[];BB=[]; ar=np.array([p_[1]**2 for p_ in pads]); ls=math.sqrt(3.3*np.pi*ar.sum()/nl/1.1)
            for (c0,pr),w_ in zip(pads,ar/ar.sum()):
                D_,An,Bn,asp=pool[rc.randint(len(pool))]; m=max(int(nl*w_),20); j=rc.randint(0,len(D_),m); a=rc.uniform(0,6.28); d_=D_[j]@Rz(a).T+rc.normal(0,.05,(m,3)); d_=d_/np.maximum(np.linalg.norm(d_,axis=1,keepdims=True),1.); d_[:,2]=np.where(d_[:,2]<0,d_[:,2]*.45,d_[:,2]); lp=1+.22*np.sin(d_[:,0]*5+a)*np.cos(d_[:,1]*6-a); CC.append(c0+d_*[pr,pr,pr*.50]*lp[:,None]); sz=ls*rc.uniform(.6,1.35,m)[:,None]; AA.append(An[j]@Rz(a).T*sz); BB.append(Bn[j]@Rz(a).T*sz*np.clip(asp[j],.35,.8)[:,None])
            emit('tree%02d_L%d'%(K_CROWN+ci,L),bV,bF,np.concatenate(CC),np.concatenate(AA),np.concatenate(BB))
    for k in range(NPALM):
        V,F,top=palmmesh(610+k,1.); F=[f for f in F if len(f)]; T3=np.concatenate([f if f.shape[1]==3 else np.concatenate([f[:,[0,1,2]],f[:,[0,2,3]]]) for f in F]); lab=_comps(V,T3)
        for L in range(3):
            ob=mk_mesh('tree%02d_L%d'%(NTREE+k,L),V,T3,c); ob.data.materials.append(mb); ob.data.materials.append(ml); ce=V[T3].mean(1); trunk=(np.hypot(ce[:,0]-top[0]*(ce[:,2]/top[2]).clip(0,1)**1.8,ce[:,1]-top[1]*(ce[:,2]/top[2]).clip(0,1)**1.8)<.5)&(ce[:,2]<top[2]-.1); ob.data.polygons.foreach_set('material_index',(~trunk).astype(np.int32)); ob.data.attributes.new('lv','FLOAT','POINT').data.foreach_set('value',rs.rand(len(V)).astype(np.float32)); ob.data.attributes.new('ex','FLOAT','POINT').data.foreach_set('value',np.clip(.35+(V[:,2]-top[2])*.35+.3*np.hypot(V[:,0]-top[0],V[:,1]-top[1])/4,.05,1).astype(np.float32))
        print('LIB palm',k,len(T3),flush=True)
    _save(c,'env_trees.blend')
def _save(c,fn):
    import bpy
    for o in list(bpy.data.objects):
        if o.name not in c.objects: bpy.data.objects.remove(o)
    bpy.data.libraries.write(LIB+fn,{c},fake_user=True,compress=True); print('wrote',LIB+fn,os.path.getsize(LIB+fn)//1000000,'MB',flush=True)
def lib_grass():
    """near-ground tufts, kept as scanned (thinned to 9000 faces), 1 m tall"""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True); mb=bpy.data.materials.new('env_bark'); ml=bpy.data.materials.new('env_leaf'); c=coll('env_grass'); rs=np.random.RandomState(6); n=0
    for i,m in GRASS:
        for o in sorted(_gltf(i),key=lambda o:-len(o.data.polygons))[:m]:
            V,F,_=_arr(o); C,A,B=_cards(V,F,_comps(V,F)); lo,hi=V.min(0),V.max(0); print('GRASS',o.name,len(F),'pieces',len(C),(hi-lo).round(2),flush=True)
            if len(C)>200: j=rs.permutation(len(C))[:9000]; g=min(math.sqrt(len(C)/len(j)),1.8); A,B,C=A[j],B[j]*g,C[j]; V=np.stack([C-A,C-B,C+A,C+B],1).reshape(-1,3); F=np.arange(len(V)).reshape(-1,4)
            V=(V-[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]])/(hi[2]-lo[2]); ob=mk_mesh('grass%02d'%n,V,F,c); ob.data.materials.append(mb); ob.data.materials.append(ml); ob.data.polygons.foreach_set('material_index',np.ones(len(ob.data.polygons),np.int32)); ob.data.attributes.new('lv','FLOAT','POINT').data.foreach_set('value',np.repeat(rs.rand(len(V)//4+1),4)[:len(V)].astype(np.float32)); n+=1
    _save(c,'env_grass.blend')
DEBRIS=[('dry_branches_medium_01',3,2500),('bark_debris_01',3,1500),('dead_tree_trunk',1,5000),('dead_tree_trunk_02',1,6000),('tree_stump_01',1,5000),('tree_stump_02',1,5000),('root_cluster_01',1,7000)]
def lib_debris():
    """twigs, bark, fallen trunks, stumps, roots: decimated scans with their own textures, longest side = 1 m"""
    import bpy; from mathutils import Matrix
    bpy.ops.wm.read_factory_settings(use_empty=True); c=coll('env_debris')
    for i,m,nf in DEBRIS:
        for j,o in enumerate(sorted(_gltf(i),key=lambda o:-len(o.data.polygons))[:m]):
            o.data=o.data.copy(); o.data.transform(o.matrix_world); o.parent=None; o.matrix_world.identity(); d=o.modifiers.new('d','DECIMATE'); d.ratio=min(1,nf/len(o.data.polygons)); bpy.context.view_layer.update(); me=bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); V=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',V); V=V.reshape(-1,3); lo,hi=V.min(0),V.max(0); me.transform(Matrix.Scale(1/max(hi-lo),4)@Matrix.Translation((-(lo[0]+hi[0])/2,-(lo[1]+hi[1])/2,-lo[2]))); me.materials.clear(); n=bpy.data.objects.new('debris_%s_%d'%(i,j),me); c.objects.link(n); print('LIB',n.name,len(me.polygons),(hi-lo).round(2),flush=True)
    _save(c,'env_debris.blend')
def lib_rocks():
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True); c=coll('env_rocks')
    for k,i in ROCKS.items():
        o=_gltf(i)[0]; V,F,_=_arr(o); u=np.empty(len(o.data.loops)*2,np.float32); o.data.uv_layers[0].data.foreach_get('uv',u); lo,hi=V.min(0),V.max(0); o.data.transform(o.matrix_world); o.parent=None; o.matrix_world.identity(); from mathutils import Matrix; o.data.transform(Matrix.Translation((-(lo[0]+hi[0])/2,-(lo[1]+hi[1])/2,-lo[2]))); o.data.materials.clear(); o.name='rock_'+k; o.data.name=o.name; c.objects.link(o); print('LIB',o.name,(hi-lo).round(2),len(F),flush=True)
        if k in('heap','block','dome','knob','cliffA'):
            p=o.copy(); p.data=o.data.copy(); bpy.context.scene.collection.objects.link(p); m=p.modifiers.new('d','DECIMATE'); m.ratio=2600/len(F); bpy.context.view_layer.update(); me=bpy.data.meshes.new_from_object(p.evaluated_get(bpy.context.evaluated_depsgraph_get())); me.name='small_'+k; s=bpy.data.objects.new('small_'+k,me); me.transform(Matrix.Scale(1/max(hi-lo),4)); c.objects.link(s)
    _save(c,'env_rocks.blend')
# ================================================================== Sculta temple sources (metres, front = -Y, z0 = 0)
_f=lambda x:('%.4f'%x).rstrip('0').rstrip('.') if abs(x)>1e-6 else '0'
def rc(w,d): return '['+','.join(f'({_f(x)},{_f(y)})' for x,y in((-w/2,-d/2),(w/2,-d/2),(w/2,d/2),(-w/2,d/2)))+']'
def oc(r,n=8,a0=None): a0=math.pi/n if a0 is None else a0; return '['+','.join(f'({_f(r*math.cos(a0+2*math.pi*i/n))},{_f(r*math.sin(a0+2*math.pi*i/n))})' for i in range(n))+']'
class Tm:
    def __init__(s): s.L=[]; s.I={}; s.n=0
    def add(s,e): s.n+=1; s.L.append(f'p{s.n} = {e}')
    def loft(s,prof,shape,at=(0,0,0)): s.add('loft(['+','.join(f'({_f(z)},{shape(o)})' for z,o in prof)+'])'+(f' | move({_f(at[0])},{_f(at[1])},{_f(at[2])})' if any(at) else ''))
    def put(s,proto,at,rz=0,sc=1.): s.I.setdefault(proto,[]).append((at,rz,sc))
    def src(s):
        out=[PROTO]+s.L
        for k,v in s.I.items():
            for j in range(0,len(v),400):
                c=v[j:j+400]; out.append(f'i_{k}_{j} = inst(_{k}, at=['+','.join('(%s,%s,%s)'%tuple(map(_f,a)) for a,_,_ in c)+'], rot=['+','.join(f'(0,0,{_f(r)})' for _,r,_ in c)+'], scale=['+','.join('(%s,%s,%s)'%((_f(q),)*3 if not isinstance(q,tuple) else tuple(map(_f,q))) for _,_,q in c)+(',(1,1,1)' if 0 else '')+'])')
        return '\n'.join(out)
# prototypes. pillar: 1 m high; kudu: horseshoe gable 1 m wide; kuta: small domed shrine; sala: small barrel-roofed shrine; stupi: finial; merlon; lion bracket
PROTO='''
_pillar = union([box(0.26,0.26,0.10,z0=0), loft([(0.09,%s),(0.12,%s),(0.32,%s),(0.33,%s),(0.38,%s),(0.39,%s),(0.60,%s),(0.61,%s),(0.67,%s),(0.68,%s),(0.80,%s),(0.83,%s),(0.86,%s)]), box(0.24,0.24,0.05,z0=0.85), box(0.42,0.18,0.06,z0=0.89), box(0.30,0.24,0.07,z0=0.935)])
_pilaster = union([box(0.16,0.12,0.08,z0=0), box(0.11,0.09,0.80,z0=0.07), box(0.15,0.12,0.05,z0=0.80), box(0.20,0.12,0.06,z0=0.86), box(0.26,0.13,0.09,z0=0.91)])
_kudu = extrude2d([(-0.42,0),(0.42,0),(0.50,0.14),(0.46,0.36),(0.30,0.55),(0.10,0.66),(0.0,0.86),(-0.10,0.66),(-0.30,0.55),(-0.46,0.36),(-0.50,0.14)], -0.09, 0.09, plane="xz", holes=[[(-0.22,0.10),(0.22,0.10),(0.25,0.28),(0.0,0.46),(-0.25,0.28)]])
_niche = union([box(0.10,0.16,0.80,z0=0,at=(-0.32,0,0)), box(0.10,0.16,0.80,z0=0,at=(0.32,0,0)), box(0.90,0.22,0.09,z0=0.78), box(0.90,0.20,0.08,z0=-0.02), extrude2d([(-0.40,0.86),(0.40,0.86),(0.30,1.06),(0.10,1.16),(0,1.30),(-0.10,1.16),(-0.30,1.06)], -0.08, 0.08, plane="xz"), loft([(0.05,[(-0.13,-0.05),(0.13,-0.05),(0.13,0.07),(-0.13,0.07)]),(0.40,[(-0.09,-0.05),(0.09,-0.05),(0.09,0.07),(-0.09,0.07)]),(0.52,[(-0.15,-0.05),(0.15,-0.05),(0.15,0.07),(-0.15,0.07)]),(0.70,[(-0.06,-0.04),(0.06,-0.04),(0.06,0.06),(-0.06,0.06)])])])
_stupi = revolve([(0,0),(0.16,0),(0.10,0.07),(0.20,0.20),(0.22,0.30),(0.14,0.42),(0.06,0.48),(0.10,0.56),(0.05,0.66),(0.02,0.90),(0,1.0)],segs=10)
_kuta = union([box(0.80,0.80,0.50,z0=0), box(1.0,1.0,0.10,z0=0.46), loft([(0.55,%s),(0.66,%s),(0.82,%s),(0.98,%s),(1.10,%s)]), revolve([(0,1.05),(0.10,1.05),(0.13,1.18),(0.04,1.26),(0,1.46)],segs=8), box(0.12,0.90,0.40,z0=0.02,at=(-0.36,0,0)), box(0.12,0.90,0.40,z0=0.02,at=(0.36,0,0)), box(0.90,0.12,0.40,z0=0.02,at=(0,-0.36,0)) ])
_sala = union([box(1.7,0.70,0.50,z0=0), box(1.95,0.95,0.10,z0=0.46), extrude2d([(-0.36,0.54),(0.36,0.54),(0.44,0.68),(0.40,0.86),(0.24,1.02),(0,1.12),(-0.24,1.02),(-0.40,0.86),(-0.44,0.68)], -0.92, 0.92, plane="yz"), revolve([(0,1.08),(0.08,1.08),(0.11,1.2),(0.03,1.28),(0,1.45)],segs=8), box(0.12,0.85,0.42,z0=0.02,at=(-0.70,0,0)), box(0.12,0.85,0.42,z0=0.02,at=(0.70,0,0)), box(0.12,0.85,0.42,z0=0.02,at=(-0.25,0,0)), box(0.12,0.85,0.42,z0=0.02,at=(0.25,0,0))])
_merlon = extrude2d([(-0.36,0),(0.36,0),(0.36,0.34),(0.24,0.40),(0.30,0.60),(0.14,0.82),(0,1.0),(-0.14,0.82),(-0.30,0.60),(-0.24,0.40),(-0.36,0.34)], -0.13, 0.13, plane="xz")
_dentil = box(0.5,0.5,0.5)
_gana = union([sphere(0.17,segs=8,rings=5) | move(0,-0.06,0.80), loft([(0.0,[(-0.30,-0.10),(0.30,-0.10),(0.30,0.12),(-0.30,0.12)]),(0.30,[(-0.20,-0.16),(0.20,-0.16),(0.20,0.12),(-0.20,0.12)]),(0.52,[(-0.27,-0.13),(0.27,-0.13),(0.27,0.12),(-0.27,0.12)]),(0.70,[(-0.09,-0.08),(0.09,-0.08),(0.09,0.10),(-0.09,0.10)])]), box(0.12,0.16,0.42,z0=0.34,at=(-0.33,0,0)), box(0.12,0.16,0.42,z0=0.34,at=(0.33,0,0))])
'''%(tuple(oc(r) for r in(.115,.10,.085,.12,.12,.085,.078,.112,.112,.078,.085,.135,.15))+tuple(oc(r) for r in(.38,.50,.48,.30,.08)))
BASE=[(0,.10),(.18,.10),(.19,.04),(.34,.04),(.40,.10),(.50,.12),(.58,.06),(.60,0),(.74,0),(.75,.06),(.90,.08),(1.,.02)]     # adhisthana mouldings, unit height
KAP=[(0,.0),(.12,.35),(.20,.38),(.22,.95),(.34,1.),(.52,.93),(.72,.70),(.86,.42),(.88,.50),(1.,.50)]                       # kapota: curved overhanging cornice
def basement(t,w,d,h,z=0,at=(0,0),shape=None):
    sh=shape or (lambda o:rc(w+2*o,d+2*o)); t.loft([(z+a*h,o*h*1.1) for a,o in BASE],sh,(at[0],at[1],0))
def cornice(t,w,d,h,out,z,at=(0,0),shape=None,kud=True,step=1.6):
    if shape is None and h>.55:
        for r_,L,p in ring(w,d,at):
            n=max(int(L/(h*.62)),1)
            for i in range(n): u=(i+.5)/n*L-L/2; t.put('dentil',(*p(u,h*.13),z-h*.13),r_,(h*.55,h*.55,h*.42)); t.put('gana',(*p(u,h*.02),z-h*.62),r_,h*.50)
    sh=shape or (lambda o:rc(w+2*o,d+2*o)); t.loft([(z+a*h,o*out) for a,o in KAP],sh,(at[0],at[1],0))
    if kud and shape is None:
        for sx,L,off in((0,w,d/2),(90,d,w/2),(180,w,d/2),(270,d,w/2)):
            n=max(int(L/step),1); a=math.radians(sx)
            for i in range(n):
                u=(i+.5)/n*L-L/2; x,y=u,-(off+out*.90); t.put('kudu',(at[0]+x*math.cos(a)-y*math.sin(a),at[1]+x*math.sin(a)+y*math.cos(a),z+h*.18),sx,h*.80)
def ring(w,d,at=(0,0)):
    for sx,L,off in((0,w,d/2),(90,d,w/2),(180,w,d/2),(270,d,w/2)):
        a=math.radians(sx); yield sx,L,(lambda u,e=0.,a=a,off=off:(at[0]+u*math.cos(a)+(off+e)*math.sin(a),at[1]+u*math.sin(a)-(off+e)*math.cos(a)))
def wall(t,w,d,h,z,at=(0,0),bay=1.7,niches=True):
    t.add(f'box({_f(w)},{_f(d)},{_f(h)},z0={_f(z)},at=({_f(at[0])},{_f(at[1])},0))')
    for r,L,p in ring(w,d,at):
        n=max(2*round(L/bay/2)+1,1); b=L/n
        for i in range(n+1):
            u=-L/2+i*b; u=min(max(u,-L/2+.07*h),L/2-.07*h); t.put('pilaster',(*p(u,.02*h),z),r,h)
        if niches:
            for i in range(n):
                if i%2==0 or n<3: s=min(b*.74,h*.70); t.put('niche',(*p(-L/2+(i+.5)*b,.05*s),z+h*.08),r,(s,s,h*.62))
def tiers(t,w,d,z,n,h,shr=.84,at=(0,0),hs=.88):
    """stacked storeys, each with pilastered wall, kapota and a row of miniature shrines"""
    for k in range(n):
        wall(t,w,d,h,z,at,bay=max(h*.75,.7)); z+=h; cornice(t,w,d,h*.32,h*.26,z,at,step=max(h*.8,.9)); z+=h*.32; w2,d2=w*shr,d-(w-w*shr)
        if d2<d*.6: d2=d*.72
        s=min((w-w2)/2+h*.10,h*.62)
        for r,L,p in ring(w,d,at):
            t.put('kuta',(*p(-L/2+s*.45,-s*.42),z),r,s*.95); m=max(int((L-2*s)/(2.1*s)),1)
            for i in range(m): t.put('sala' if (m%2==0 or i%2==0) else 'kuta',(*p((i+.5)/m*(L-2.2*s)-(L-2.2*s)/2,-s*.40),z),r,s*.95)
        w,d=w2,d2; h*=hs
    return w,d,z,h
def barrel(t,w,d,h,z,at=(0,0)):
    pr=[(-.42,0),(.42,0),(.44,.10),(.52,.16),(.56,.34),(.50,.56),(.36,.76),(.18,.90),(0,1.),(-.18,.90),(-.36,.76),(-.50,.56),(-.56,.34),(-.52,.16),(-.44,.10)]
    t.add('extrude2d(['+','.join(f'({_f(a*d)},{_f(b*h)})' for a,b in pr)+f'], {_f(-w/2)}, {_f(w/2)}, plane="yz") | move({_f(at[0])},{_f(at[1])},{_f(z)})')
    for s in(-1,1): t.put('kudu',(at[0]+s*w/2,at[1],z),90,(d*1.12,d*.8,h*1.36))
    for i in range(3): t.put('kudu',(at[0]+(i-1)*w*.3,at[1]-d*.53,z+h*.08),0,h*.55); t.put('kudu',(at[0]+(i-1)*w*.3,at[1]+d*.53,z+h*.08),180,h*.55)
    n=max(int(w/(h*.45)),3)
    for i in range(n): t.put('stupi',(at[0]+(i-(n-1)/2)*w*.86/(n-1),at[1],z+h*.95),0,h*.62)
def parapet(t,w,d,z,s,at=(0,0)):
    for r,L,p in ring(w,d,at):
        n=max(int(L/(s*.95)),1)
        for i in range(n): t.put('merlon',(*p((i+.5)/n*L-L/2,-.1*s),z),r,(s,s,s*1.1))
def hall(t,w,d,h,z,nx,ny,at=(0,0),core=True,corn=.9):
    if core: t.add(f'box({_f(w*.66)},{_f(d*.46)},{_f(h)},z0={_f(z)},at=({_f(at[0])},{_f(at[1]+d*.16)},0))')
    for i in range(nx):
        for j in range(ny):
            if 0<i<nx-1 and 0<j<ny-1 and core: continue
            t.put('pillar',(at[0]+(i/(nx-1)-.5)*(w-h*.22),at[1]+(j/(ny-1)-.5)*(d-h*.22),z),0,(h*.82,h*.82,h))
    z+=h; t.add(f'box({_f(w)},{_f(d)},{_f(h*.12)},z0={_f(z-.01)},at=({_f(at[0])},{_f(at[1])},0))'); z+=h*.12-.02; cornice(t,w,d,corn,corn*1.0,z,at,step=2.2); z+=corn; return z
def gopuram():
    t=Tm(); basement(t,15,9.5,1.5); wall(t,14.6,9.1,4.2,1.5,bay=1.8); cornice(t,14.6,9.1,1.0,1.0,5.7); z=6.7; w,d,z,h=tiers(t,13.2,7.9,z,5,2.7,.865); barrel(t,w*.98,d*1.02,h*1.9,z); return t
def octo():
    t=Tm(); n=8; R=5.4; sh=lambda r0:(lambda o:oc(r0+o,16,0)); basement(t,0,0,1.6,shape=sh(R+.3)); z=1.6; h=2.9
    for k in range(6):
        t.loft([(z,0),(z+h*.8,-.10)],sh(R-.35)); m=16
        for i in range(m):
            a=2*math.pi*(i+.5)/m; r_=math.degrees(a)+90; t.put('pilaster',((R-.32)*math.cos(a),(R-.32)*math.sin(a),z),r_,h*.8); a=2*math.pi*i/m; s=R*.27
            t.put('niche',((R-.28)*math.cos(a),(R-.28)*math.sin(a),z+h*.08),math.degrees(a)+90,(s,s,h*.5))
        cornice(t,0,0,h*.22,h*.20,z+h*.78,shape=sh(R-.25))
        for i in range(m): a=2*math.pi*(i+.5)/m; t.put('kuta',((R-.45)*math.cos(a),(R-.45)*math.sin(a),z+h),math.degrees(a)+90,(R*.24,R*.24,h*.24))
        z+=h; R*=.885; h*=.90
    t.loft([(z,0),(z+.5,.05),(z+.7,.40),(z+1.0,.42),(z+1.9,.1),(z+2.9,-R*.42),(z+3.7,-R*.80)],sh(R-.1)); t.put('stupi',(0,0,z+3.5),0,2.2); return t
def vimana():
    t=Tm(); basement(t,9.6,9.6,1.4); wall(t,9.2,9.2,3.6,1.4,bay=1.6); cornice(t,9.2,9.2,.9,.9,5.0); w,d,z,h=tiers(t,8.0,8.0,5.9,3,2.3,.76); R=w*.56
    sh=lambda o:oc(R+o,8); t.loft([(z,-.25*R),(z+.9,-.25*R),(z+1.0,.20*R),(z+1.5,.28*R),(z+2.4,.18*R),(z+3.2,-.18*R),(z+3.7,-.62*R)],sh)
    for i in range(4): a=math.pi/2*i; t.put('kudu',(R*1.12*math.cos(a),R*1.12*math.sin(a),z+1.0),math.degrees(a)+90,R*1.0)
    t.put('stupi',(0,0,z+3.6),0,2.0); m=hall(t,8.5,8,3.3,1.0,4,4,(0,-8.6),core=False,corn=.7); basement(t,9.4,8.6,1.0,0,(0,-8.6)); parapet(t,9,8.4,m,.8,(0,-8.6)); return t
def mandapa():
    t=Tm(); basement(t,29,10,1.7); z=hall(t,28,9.2,5.2,1.7,9,4,corn=1.05); parapet(t,28.6,9.8,z,1.15)
    for s in(-1,1): t.put('kuta',(s*13.4,-4.0,z),0,1.7); t.put('kuta',(s*13.4,4.0,z),180,1.7)
    t.put('sala',(0,-4.0,z),0,2.0); return t
def palace():
    t=Tm(); basement(t,17,12.5,1.8); wall(t,16,11.6,4.6,1.8,bay=2.0); cornice(t,16,11.6,1.0,1.1,6.4); parapet(t,16.6,12.2,7.4,1.0); z=hall(t,12.6,8.8,3.8,7.4,6,4,corn=.9); parapet(t,12.6,8.8,z,.9); w,d,z,h=tiers(t,7.4,5.2,z,1,2.3,.8); barrel(t,w,d*.95,2.6,z)
    basement(t,16,7,1.8,0,(16,1)); z=hall(t,15.4,6.4,4.4,1.8,6,3,(16,1),corn=.9); parapet(t,15.8,6.8,z,1.0,(16,1)); return t
def terrace():
    t=Tm(); w=36; basement(t,w,7,2.0); wall(t,w-.6,6.4,5.4,2.0,bay=2.6); cornice(t,w-.6,6.4,1.0,1.0,7.4); parapet(t,w,6.8,8.4,1.1); 
    for i in range(5): t.put('kuta' if i%2 else 'sala',((i-2)*w*.23,-2.2,8.4),0,2.0)
    return t
def openhall(t,w,d,h,z,nx,ny,at=(0,0),corn=.9,horns=True):
    """pillars only, sky visible between them"""
    for i in range(nx):
        for j in range(ny): t.put('pillar',(at[0]+(i/(nx-1)-.5)*(w-h*.24),at[1]+(j/(ny-1)-.5)*(d-h*.24),z),0,(h*.74,h*.74,h))
    z+=h; t.add(f'box({_f(w)},{_f(d)},{_f(h*.10)},z0={_f(z-.01)},at=({_f(at[0])},{_f(at[1])},0))'); z+=h*.10-.02; cornice(t,w,d,corn,corn*1.1,z,at,step=2.4); z+=corn; parapet(t,w*1.01,d*1.02,z,.85,at)
    if horns:
        for a in(-1,1):
            for b in(-1,1): t.put('kuta',(at[0]+a*(w/2-.5),at[1]+b*(d/2-.5),z),0,(1.5,1.5,2.0))
    return z
def loggia():
    t=Tm(); basement(t,36,8.6,1.5,0,(8,0)); openhall(t,27,7.6,5.6,1.5,8,2,(12,0),corn=.95)
    basement(t,11,10,1.7,0,(-7,0)); wall(t,10,9,5.4,1.7,(-7,0),bay=1.9); cornice(t,10,9,1.0,1.0,7.1,(-7,0)); w,d,z,h=tiers(t,8.6,7.6,8.1,2,2.9,.90,(-7,0),hs=.95); parapet(t,w*1.08,d*1.08,z,1.0,(-7,0)); return t
def gallery():
    t=Tm(); basement(t,30,11,1.8); z=openhall(t,29,10,4.6,1.8,9,3,corn=.9,horns=False); wall(t,20,6.5,3.6,z,(-3,1),bay=1.7); cornice(t,20,6.5,.85,.9,z+3.6,(-3,1)); z2=z+4.45; parapet(t,20.4,6.8,z2,.9,(-3,1)); w,d,z3,h=tiers(t,7,5,z2,2,2.0,.8,(-6,1)); barrel(t,w,d,2.6,z3,(-6,1)); t.put('kuta',(4,1,z2),0,2.6); return t
def stairs():
    t=Tm(); n=22
    for i in range(n): t.add(f'box(7,{_f((n-i)*.62)},.36,z0={_f(i*.34)},at=(0,{_f(i*.31)},0))')
    for sx in(-1,1):
        for i in range(0,n,3): t.add(f'box(.9,2.2,{_f(i*.34+1.3)},z0=0,at=({_f(sx*3.9)},{_f(-6.4+i*.62)},0))'); t.put('kuta',(sx*3.9,-6.4+i*.62,i*.34+1.25),0,.9) if i%6==0 else None
    return t
def retwall():
    t=Tm(); w=40; t.loft([(0,.9),(5,.45),(10,0)],lambda o:rc(w+2*o,3+2*o)); cornice(t,w,3,.7,.6,10,step=3.)
    for i in range(9): x=(i-4)*4.6; t.loft([(0,.8),(6,.4),(9.6,0)],lambda o:rc(1.1+o,1.2+o),(x,-1.7,0))
    for i in range(34):
        if i%7 not in(3,4): t.put('merlon',((i-16.5)*1.17,-1.0,10.7),0,(1.0,1.0,1.1))
    return t
def jag(R_,r_,h,x,y,tilt,z0=1.3,n=9):
    """broken drum: octagonal shaft whose top ring is torn at random heights; one loft per shard ring keeps it watertight"""
    ring_=lambda q,z:'['+','.join(f'({_f(q*math.cos(2*math.pi*i/n))},{_f(q*math.sin(2*math.pi*i/n))},{_f(z if not isinstance(z,list) else z[i])})' for i in range(n))+']'
    lv=[0,h*.34,h*.36,h*.70,h*.72]; q=[r_*1.25,r_,r_*1.12,r_*.95,r_*1.06]; e=f'loft(['+','.join(f'({_f(z)},{oc(a_,n,0)})' for z,a_ in zip(lv,q))+f',({_f(h*.93)},{oc(r_*.92,n,0)})])'; parts=[e]
    for k in range(4): a_=R_.uniform(0,6.28); hh=R_.uniform(.10,.42)*h**.5; w_=r_*R_.uniform(.45,.8); parts.append(f'(loft([(0,{rc(w_,w_*.8)}),({_f(hh*.6)},{rc(w_*.8,w_*.5)}),({_f(hh)},{rc(w_*.12,w_*.2)})]) | rot({_f(R_.uniform(-14,14))},{_f(R_.uniform(-14,14))},{_f(math.degrees(a_))}) | move({_f(r_*.42*math.cos(a_))},{_f(r_*.42*math.sin(a_))},{_f(h*.90)}))')
    return [p_+f' | rot({_f(tilt[0])},{_f(tilt[1])},{_f(R_.uniform(0,40))}) | move({_f(x)},{_f(y)},{_f(z0)})' for p_ in parts]
def ruin():
    import random; R_=random.Random(5); t=Tm(); basement(t,20,9,1.3)
    for i in range(7):
        for j in range(3):
            x,y=(i-3)*2.9+R_.uniform(-.1,.1),(j-1)*3.4+R_.uniform(-.1,.1); q=R_.random()
            if q<.34: t.put('pillar',(x,y,1.3),R_.uniform(-3,3),(3.4,3.4,4.4))
            elif q<.86:
                for e in jag(R_,.36,R_.uniform(.5,3.6),x,y,(R_.uniform(-7,7),R_.uniform(-7,7))): t.add(e)
    t.add('box(8.6,1.3,.65,at=(-5.8,-3.4,6.0),rot=(0,2.4,1))'); t.add('box(3.4,1.2,.6,at=(1.2,-3.5,3.4),rot=(4,38,3))')
    for k in range(9): x0=-10+k*1.05; h=5.2*(1-k/9)**.8*R_.uniform(.72,1.18)+.3; t.add(f'box(1.12,{_f(R_.uniform(.7,.95))},{_f(h)},z0=1.25,at=({_f(x0+.5)},{_f(4.0+R_.uniform(-.06,.06))},0))'); t.add(f'box({_f(R_.uniform(.4,.8))},.7,{_f(R_.uniform(.3,.7))},at=({_f(x0+R_.uniform(.2,.8))},4.0,{_f(1.25+h)}),rot=({_f(R_.uniform(-9,9))},{_f(R_.uniform(-16,16))},{_f(R_.uniform(-12,12))}))')
    for k in range(4): t.add(f'cyl(.36,{_f(R_.uniform(1.0,3.4))},segs=9,at=({_f(R_.uniform(-8,8))},{_f(R_.choice([-6.2,-5.6,-1.6,1.7]))},{_f(.42 if k<2 else 1.68)}),rot=({_f(R_.uniform(84,96))},0,{_f(R_.uniform(0,180))}))')
    for k in range(70):                                              # tumbled ashlar and rubble
        sz=.18+.85*R_.random()**2.2; x,y=R_.uniform(-11.5,11.5),R_.choice([R_.uniform(-8,-4.2),R_.uniform(-8,-4.2),R_.uniform(-4,5.8)]); z=(1.3 if abs(x)<10 and abs(y)<4.4 else 0)+sz*.30; t.add(f'loft([(-.5,{rc(1.,.9)}),(.32,{rc(.96,1.)}),(.5,{rc(R_.uniform(.4,.8),R_.uniform(.4,.8))})]) | scale({_f(sz*R_.uniform(.8,1.7))},{_f(sz)},{_f(sz*.75)}) | rot({_f(R_.uniform(-28,28))},{_f(R_.uniform(-28,28))},{_f(R_.uniform(0,180))}) | move({_f(x)},{_f(y)},{_f(z)})')
    return t
def banner():
    t=Tm(); t.add('cyl(.09,11,segs=8,z0=0)'); t.add('cyl(.045,2.6,segs=6,at=(1.1,0,10.3),rot=(0,90,0))'); t.add('sphere(.22,segs=8,rings=6,at=(0,0,11.1))'); return t
def wheel_(t,at,rot):
    t.add(f'union([torus(.72,.075,segs=20,rings=6), cyl(.14,.34,segs=10)'+''.join(f', box(1.36,.07,.06,rot=(0,0,{k*30}))' for k in range(6))+f']) | rot({rot[0]},{rot[1]},{rot[2]}) | move({at[0]},{at[1]},{at[2]})')
def cart():
    """ox cart after the fire: loose, warped, half-burnt planks"""
    import random; R_=random.Random(11); t=Tm(); wheel_(t,(-.95,0,.74),(0,90,0)); wheel_(t,(1.5,-.7,.12),(8,4,0)); D=lambda x:.72-x*math.tan(math.radians(14))
    for i in range(9):
        x=-.68+i*.17; L=2.6*R_.choice([1,.96,.7,.42,.88]); y0=-1.3+L/2 if R_.random()<.6 else 1.3-L/2; bow=R_.uniform(-.10,.12); w=.062; pts=[(k/6-.5) for k in range(7)]
        if i==6: continue
        prof='['+','.join(f'({_f(q*L)},{_f(bow*(1-4*q*q)-.022)})' for q in pts)+','+','.join(f'({_f(q*L*(1 if abs(q)<.4 else R_.uniform(.86,1)))},{_f(bow*(1-4*q*q)+.022)})' for q in reversed(pts))+']'; t.add(f'extrude2d({prof},{_f(-w)},{_f(w)},plane="yz") | rot(0,14,{_f(R_.uniform(-4,4))}) | move({_f(x)},{_f(y0)},{_f(D(x)+R_.uniform(-.02,.05))})')
    for i in range(7):
        if i not in(4,): t.add(f'box(.07,.07,{_f(R_.uniform(.28,.78))},z0=0,at=(0,0,0)) | rot({_f(R_.uniform(-9,9))},{_f(14+R_.uniform(-6,6))},{i*2}) | move(-.80,{_f(-1.2+.4*i)},.86)')
    t.add('box(.08,1.5,.09,at=(-.66,-.5,1.52),rot=(4,14,0))'); t.add('box(.08,.8,.08,at=(-.2,1.3,.95),rot=(-38,10,8))'); t.add('box(.09,3.0,.09,at=(-.45,-2.5,.42),rot=(-12,0,3))'); t.add('box(.09,1.3,.09,at=(.55,-1.7,.32),rot=(-9,0,-12))'); t.add('box(.08,.9,.08,at=(1.0,-2.9,.06),rot=(3,0,38))'); t.add('box(1.9,.10,.10,at=(0,0,.66),rot=(0,14,0))'); t.add('box(1.9,.09,.09,at=(0,-.95,.66),rot=(0,14,2))')
    for k in range(6): t.add(f'box({_f(R_.uniform(.06,.14))},{_f(R_.uniform(.4,1.3))},.035,at=({_f(R_.uniform(-1.8,2.2))},{_f(R_.uniform(-2.4,1.9))},.04),rot=({_f(R_.uniform(-6,6))},{_f(R_.uniform(-8,8))},{_f(R_.uniform(0,180))}))')
    return t
def wheel(): t=Tm(); wheel_(t,(0,0,.1),(4,3,0)); return t
def spear(): t=Tm(); t.add('cyl(.022,2.3,segs=6,z0=-.3)'); t.add('loft([(1.98,[(-.03,-.014),(.03,-.014),(.03,.014),(-.03,.014)]),(2.10,[(-.065,-.012),(.065,-.012),(.065,.012),(-.065,.012)]),(2.42,[(-.004,-.004),(.004,-.004),(.004,.004),(-.004,.004)])])'); return t
def shield(): t=Tm(); t.add('revolve([(0,.16),(.07,.15),(.10,.09),(.30,.07),(.44,.02),(.47,.03),(.47,0),(.42,-.01),(.28,.03),(0,.06)],segs=22)'); return t
TEMPLES=dict(loggia=loggia,gallery=gallery,stairs=stairs,retwall=retwall,ruin=ruin,banner=banner,cart=cart,wheel=wheel,spear=spear,shield=shield,gopuram=gopuram,octo=octo,vimana=vimana,mandapa=mandapa,palace=palace,terrace=terrace)
def lib_temples():
    import bpy,subprocess
    bpy.ops.wm.read_factory_settings(use_empty=True); c=coll('env_temples'); d=ROOT+'v3/sculta/'; os.makedirs(d,exist_ok=True)
    for k,g in TEMPLES.items():
        s=d+'env_'+k+'.sculta'; o_=LIB+'env_'+k+'.glb'; open(s,'w').write(g().src()); subprocess.run(['node',ROOT+'tools/sculta/bin/sculta.mjs','eval','--strict','--scene','--out',o_,s],check=True,capture_output=True)
        b=set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=o_); bpy.context.view_layer.update(); new=[o for o in bpy.data.objects if o not in b and o.type=='MESH']; Vs=[];Fs=[];n=0
        for o in new: V,F,_=_arr(o); Vs.append(V); Fs.append(F+n); n+=len(V)
        V=np.concatenate(Vs); F=np.concatenate(Fs); q,ix,w=np.unique(np.round(V/1e-4).astype(np.int64),axis=0,return_index=True,return_inverse=True); ob=mk_mesh('temple_'+k,V[ix],w.ravel()[F],c,smooth=False); print('LIB',ob.name,len(F),(V.max(0)-V.min(0)).round(1),flush=True); os.remove(o_)
    _save(c,'env_temples.blend')
# ================================================================== materials
def _img(n,p,non=False):
    import bpy
    i=bpy.data.images.load(p,check_existing=True)
    if non: i.colorspace_settings.name='Non-Color'
    return i
def _tex(n,img,vec=None,box=True):
    from gn import S
    t=n.t.nodes.new('ShaderNodeTexImage'); t.image=img
    if box: t.projection='BOX'; t.projection_blend=.3
    if vec is not None: n.link(vec,t.inputs[0])
    return S(n,t.outputs[0])
AMT=dict(terrain=.95,stone=.80,leaf=.85,water=.9)                             # share of the distance haze taken by each material
def n3(p,f,s_): q=p*f; return (noise(q[:,0]+q[:,2]*.31,q[:,1],s_)+noise(q[:,1]+q[:,0]*.27,q[:,2],s_+1)+noise(q[:,2]+q[:,1]*.29,q[:,0],s_+2))/1.8
CRAG=[  # one entry per mass, read off frame 560: pixel, distance, radii in pixels; masses step down to the right and overlap
    (14,40,1880,44,44),(62,66,1865,38,36),(98,88,1855,32,26),(28,96,1870,66,44),(-66,92,1900,80,92),
    (128,134,1990,56,40),(163,132,1980,27,31),(98,168,1970,38,32),(142,170,1975,34,22),
    (196,160,2080,38,29),(224,168,2070,17,24),(176,188,2070,36,22),(210,190,2065,24,15)]
def _hash3(h,s_): n=(h[:,0]*374761393+h[:,1]*668265263+h[:,2]*1274126177+s_*1442695)&0x7fffffff; n=((n^(n>>13))*1274126177)&0x7fffffff; return ((n^(n>>16))&0xffff)/65535.
def cragmesh(res=1.5):
    """stacked, rounded, undercut boulders fused into one mass, with exfoliation joints and weathering"""
    B=Body(); T5=559/24.; o,r_,F,_=axes(T5)
    for px,py,d,rx,ry in CRAG: B.ell(U(T5,px,py,d),np.array([rx,rx*.8,ry])*d/FPX,'x',k=2.,R=np.stack([r_,nrm(v(F[0],F[1],0)),v(0,0,1)],1))
    lo=np.array([B.bb(k,q)[0] for k,q,*_ in B.p]).min(0)-12; hi=np.array([B.bb(k,q)[1] for k,q,*_ in B.p]).max(0)+12; hi[2]=min(hi[2],780.); import openvdb
    n=np.ceil((hi-lo)/res).astype(int)+1; D=np.full(n,30.,np.float32); ax=[lo[i]+res*np.arange(n[i]) for i in range(3)]
    for kind,q,bone,k,op in B.p:
        a,b=B.bb(kind,q); i0=np.clip(((a-12-lo)/res).astype(int),0,n); i1=np.clip(((b+12-lo)/res).astype(int)+2,0,n); G_=np.stack(np.meshgrid(*[ax[i][i0[i]:i1[i]] for i in range(3)],indexing='ij'),-1).astype(np.float32); d=B.dist(kind,q,G_); sl=tuple(slice(i0[i],i1[i]) for i in range(3)); e=D[sl]; g=np.clip(k-np.abs(e-d),0,None)/k; D[sl]=np.minimum(e,d)-g*g*k*.25
    g=openvdb.FloatGrid(30.); g.copyFromArray(D); g.gridClass=openvdb.GridClass.LEVEL_SET; V,Tt,Q=g.convertToPolygons(isovalue=0.0,adaptivity=0.0); V=V*res+lo; Q=Q[:,::-1].astype(np.int64)
    def nor(V): a=V[Q]; fn=np.cross(a[:,2]-a[:,0],a[:,3]-a[:,1]); N_=np.stack([np.bincount(Q.ravel(),np.repeat(fn[:,k],4),len(V)) for k in range(3)],1); return nrm(N_)
    W=V+np.stack([n3(V,1/80.,k*7+300) for k in range(3)],1)*20
    def facets(P_,size,sd,amp):
        """rock broken into blocks: every Voronoi block is planed flat along its own fracture direction"""
        q=P_/np.array([size,size,size*.72]); c=np.floor(q).astype(np.int64); best=np.full(len(P_),1e9); sec=best.copy(); off=np.zeros(len(P_))
        for i in range(-1,2):
            for j in range(-1,2):
                for k in range(-1,2):
                    h=c+[i,j,k]; u=np.stack([_hash3(h,sd+t) for t in range(6)],1); ctr=h+.5+(u[:,:3]-.5)*.85; d=q-ctr; dd=(d*d).sum(1); nn=nrm((u[:,3:]-.5)*[1.,1.,.55]); m=dd<best; sec=np.where(m,best,np.minimum(sec,dd)); off=np.where(m,-(d*nn).sum(1)+.5*(u[:,3]-.5),off); best=np.where(m,dd,best)
        return amp*off-amp*.55*np.exp(-(np.sqrt(sec)-np.sqrt(best))/.055)
    V=V+nor(V)*(15*n3(V,1/130.,11)+5*n3(V,1/55.,29))[:,None]
    for size,sd,amp in((96.,301,34.),(40.,331,15.),(16.,361,4.)): V=V+nor(V)*facets(V+np.stack([n3(V,1/(size*.9),sd+k) for k in range(3)],1)*size*.10,size,sd,amp)[:,None]
    st_=(V[:,2]+6*n3(V,1/90.,77))/34.; st_=st_-np.floor(st_); V=V+nor(V)*[1.,1.,.25]*(13.*np.where(st_<.80,1-st_/.80,(st_-.80)/.20)-6.)[:,None]; V=V+nor(V)*(1.3*n3(V,1/7.,53))[:,None]                          # bedding ledges, then grain
    return V,Q
def floodgain(m,n,y):
    v_=n.n('Value'); v_.n.name='FLOODGAIN'; f_=np.arange(1,NF+2); g_=np.where(f_<590,0.,.5*sm5(590,640,f_)); bake(m.node_tree,'nodes["FLOODGAIN"].outputs[0].default_value',g_,'NODETREE'); return 1.-n.mr(y,30.,60.)*n.mr(y,385.,420.,1.,0.)*(1.-v_)
def materials():
    import bpy
    from mats import mat,N
    O={}; H=bpy.data.node_groups.get('HAZE')
    try: import look3 as lk
    except ImportError: import look as lk
    hs=lambda n,c,sat,val:n.n('HueSaturation',{'Saturation':sat,'Value':val,'Color':c})
    # ---- ground: aerial rock scan in the valley, worn rock close to the lens
    m,n=mat('terrain'); g=n.n('NewGeometry',out='Position'); x,y,z=n.sep(g); nz=n.sep(n.n('NewGeometry',out='Normal'))[2]; big=n.noise(g,.030,8,.6); mid=n.noise(g,.5,8,.65)
    A=PH+'aerial_rocks_02/'; W=PH+'worn_rock_natural_01/'; G=PH+'rocks_ground_02/'
    ca=_tex(n,_img(n,A+'Diffuse.jpg'),n.vm('SCALE',g,scale=1/42.)); ha=_tex(n,_img(n,A+'Displacement.jpg',1),n.vm('SCALE',g,scale=1/42.)); cw=_tex(n,_img(n,W+'Diffuse.jpg'),n.vm('SCALE',g,scale=1/5.5)); hw=_tex(n,_img(n,W+'Displacement.jpg',1),n.vm('SCALE',g,scale=1/5.5)); hw2=_tex(n,_img(n,W+'Displacement.jpg',1),n.vm('SCALE',g,scale=1/1.3)); cg=_tex(n,_img(n,G+'Diffuse.jpg'),n.vm('SCALE',g,scale=1/4.)); hg=_tex(n,_img(n,G+'Displacement.jpg',1),n.vm('SCALE',g,scale=1/4.))
    val=n.mr(y,-345.,-285.); path=n.mr((x-(25.+y*.02)+(big-.5)*90.).abs(),12.,55.,1.,0.)
    fine=n.noise(g,7.,6,.7); crk=n.mr(n.voro(n.vm('ADD',g,n.vm('SCALE',n.n('TexNoise',{'Vector':g,'Scale':.7},out=1),scale=1.1)),.55,'DISTANCE_TO_EDGE'),0.,.035,1.,0.)*n.mr(mid,.45,.6)
    fg=n.mix(1.,hs(n,cw,.35,.15),(.42,1.,1.),'MULTIPLY'); fg=n.mix(n.mr(mid,.42,.62)*.7,fg,n.mix(1.,hs(n,cg,.5,.11),(.45,1.,.95),'MULTIPLY')); fg=n.mix(crk*.8,fg,(.002,.003,.004)); fg=n.mix(n.mr(x,-52.,-40.,1.,0.),fg,n.mix(1.,fg,(.16,.24,.23),'MULTIPLY')); fg=n.mix(n.mr(big,.52,.66)*n.mr(fine,.4,.6)*.6,fg,(.006,.010,.004)); fg=n.mix(n.mr(y,-430.,-398.)*n.mr(x,5.,30.)*n.mr(mid,.30,.50),fg,n.mix(1.,hs(n,cg,.7,1.15),(1.,.84,.62),'MULTIPLY'))
    soil=n.mix(.5,hs(n,ca,.9,.09),hs(n,cg,.9,.08)); grass=n.mix(n.mr(mid,.35,.65),(.004,.005,.0015),(.018,.017,.005)); vl=n.mix(n.mr(big,.40,.60),grass,soil); vl=n.mix(path*n.mr(mid,.40,.62)*.75,vl,n.mix(1.,n.mix(.5,hs(n,ca,.9,.065),hs(n,cg,.9,.065)),(1.,.66,.36),'MULTIPLY')); vl=n.mix(n.mr(fine,.5,.7)*.5,vl,(.006,.005,.003)); steep=n.mr(nz,.55,.80,1.,0.); vl=n.mix(steep*.85,vl,n.vm('SCALE',n.mix(1.,hs(n,cw,.8,.14),(1.,.82,.62),'MULTIPLY'),scale=n.mr(y,-262.,-225.,.34,1.)))
    ln=n.attr('lane')+(mid-.5)*9.+(fine-.5)*5.; lm=n.mr(ln,-2.5,1.5,1.,0.); rut=n.noise(n.vm('MULTIPLY',g,(1.5,.10,1.)),1.,6,.66); clod=n.noise(g,2.6,7,.72); wetp=n.mr(n.noise(g,.22,5,.6),.54,.64); mud=n.mix(n.mr(clod,.34,.66),(.0017,.0011,.0007),(.0072,.0038,.0017)); mud=n.mix(n.mr(rut,.52,.66)*.65,mud,(.004,.003,.002)); mud=n.mix(n.mr(n.noise(g,.55,6,.7),.56,.68)*.7,mud,(.012,.012,.004)); vl=n.mix(lm,vl,mud)
    cl=n.attr('clear'); gr=n.mix(n.mr(fine,.3,.7),(.020,.021,.006),(.115,.090,.028)); vl=n.mix(cl*n.mr(mid,.30,.52)*(1.-lm)*n.mr(nz,.70,.92),vl,n.vm('SCALE',gr,scale=n.mr(y,-110.,40.,.16,.62)))
    bn=(n.attr('burn')*1.5+(mid-.5)*1.1).clamp(); ash=n.mix(n.mr(clod,.45,.66),(.0022,.0018,.0014),(.012,.0095,.0075)); fg=n.mix(bn*.9,fg,ash); vl=n.mix(bn*.92,vl,ash); emb=n.mr(bn,.55,.95)*n.mr(n.noise(g,3.4,7,.75),.60,.72)*n.mr(n.noise(g,.5,3),.45,.6)
    pud=n.mr(ln,-3.5,-.5,1.,0.)*n.mr(n.noise(n.vm('MULTIPLY',g,(1.,.38,1.)),.34,4,.55),n.mr(y,-60.,20.,.560,.640),n.mr(y,-60.,20.,.580,.655))*n.mr(n.noise(g,1.7,5,.65),.53,.56)*val; vl=n.mix(pud,vl,(.006,.0045,.003)); ms=n.attr('marsh')*val; wet=ms*n.mr(n.noise(n.vm('MULTIPLY',g,(.55,1.35,1.)),.16,6,.62),.500,.520)*n.mr((x-(18.+y*.012)).abs(),46.,96.,1.,0.)*n.mr(y,40.,120.); vl=n.mix(ms*.75,vl,n.mix(n.mr(fine,.35,.65),(.0035,.0036,.0012),(.017,.016,.0045))); vl=n.mix(wet,vl,(.005,.004,.002)); pud=pud.max(wet)
    c=n.mix(val,fg,vl); h=n.mix(val,hw*1.6+hw2*.22+hg*.35+fine*.08-crk*.25,(ha*1.6+hw*1.3+hg*.8+mid*2.4+fine*.5)*(1.-lm)+(clod*1.5+rut*1.7+hg*.8+fine*.4)*lm)*(1.-pud*.97); h=n.sep(h)[0]; gl=n.attr('glow'); dm=lk.dimv(n)
    bp=n.bump(h,1.,.7); pud=(pud*n.mr(nz,.975,.992)*floodgain(m,n,y)).clamp(); em=(gl*n.mr(mid,.25,.7,.25,1.3)*.55+emb*5.)*dm          # a principled base mirrors the low sun at grazing angles however dark or rough it is
    c=n.vm('SCALE',c,scale=1.-.55*n.mr((x-45.).abs(),14.,30.,1.,0.)*n.mr((y+232.).abs(),38.,75.,1.,0.))          # pale strip at 354-372
    dry=n.n('BsdfDiffuse',{'Color':c,'Roughness':.9,'Normal':bp}); wt=n.pbsdf((.006,.0045,.003),n.mr(mid,.3,.7,.07,.20),bp,Specular_IOR_Level=.5); sh=n.n('MixShader',{0:pud,1:dry,2:wt}); n.out(n.n('AddShader',{0:sh,1:n.n('Emission',{0:(1.,.30,.025),1:em})})); O['terrain']=m
    # ---- scanned rocks, one material per scan
    for k,i in ROCKS.items():
        d=PH+i+'/textures/'; fs=[f for f in sorted(os.listdir(d)) if '_1k' in f]; pk=lambda w:d+next(f for f in fs if w in f); m,n=mat('env_rock_'+k); g=n.n('NewGeometry',out='Position'); nrml=n.n('NewGeometry',out='Normal'); nz=n.sep(nrml)[2]; y=n.sep(g)[1]
        c=_tex(n,_img(n,pk('diff')),box=False); nt=n.n('NormalMap',{'Strength':.6,'Color':_tex(n,_img(n,pk('nor'),1),box=False)}); f=n.noise(g,.16,8,.66); f2=n.noise(g,.9,6,.65); near=n.mr(y,-345.,-300.,1.,0.)
        W=PH+'worn_rock_natural_01/'; big=1.-near; d1=n.mix(near,_tex(n,_img(n,W+'Displacement.jpg',1),n.vm('SCALE',g,scale=1/19.)),_tex(n,_img(n,W+'Displacement.jpg',1),n.vm('SCALE',g,scale=1/2.2))); d2=_tex(n,_img(n,W+'Displacement.jpg',1),n.vm('SCALE',g,scale=1/4.7)); dc=_tex(n,_img(n,W+'Diffuse.jpg'),n.vm('SCALE',g,scale=1/7.))
        wv=n.vm('ADD',g,n.vm('SCALE',n.n('TexNoise',{'Vector':g,'Scale':.05,'Detail':4.},out=1),scale=26.)); crk=n.mr(n.voro(n.vm('MULTIPLY',wv,(1.,1.,.55)),.045,'DISTANCE_TO_EDGE'),0.,.030,1.,0.)*n.mr(f,.40,.58)*big; run=n.mr(n.noise(n.vm('MULTIPLY',g,(1.,1.,.10)),.42,6,.6),.48,.66)*n.mr(nz,.45,.05)
        c=n.mix(.45,hs(n,c,.75,.34),hs(n,dc,.7,.30)); c=n.mix(1.,c,n.mix(n.mr(f,.3,.7),(.42,.36,.30),(1.05,.86,.64)),'MULTIPLY'); c=n.mix(run*.7,c,(.010,.008,.006)); c=n.mix(crk*.9,c,(.003,.0025,.002)); veg=n.mr(nz+(f-.5)*1.7+(f2-.5)*.5,.68,.98)*big; c=n.mix(veg*.92,c,n.mix(n.mr(f2,.35,.65),(.006,.009,.002),(.038,.043,.010))); c=n.mix(near,c,n.mix(n.mr(n.sep(g)[0],-52.,-40.,1.,0.),n.mix(1.,hs(n,c,.40,.26),(.90,.88,.80),'MULTIPLY'),n.mix(1.,hs(n,c,.30,.10),(.40,.95,.95),'MULTIPLY')))
        h=n.sep(d1)[0]*n.mr(y,-345.,-300.,.05,1.5)+n.sep(d2)[0]*big*.55+f*big*1.4-crk*1.6; c=n.vm('SCALE',c,scale=1.-n.mr(y,-376.,-352.)*n.mr(y,-300.,-270.,1.,0.)*n.mr(n.sep(g)[0],70.,50.)*.66); fl_=n.mr((n.sep(g)[0]-15.).abs(),12.,24.,1.,0.)*n.mr((y+336.).abs(),10.,20.,1.,0.); c=n.vm('SCALE',c,scale=1.-fl_*.72); n.out(n.pbsdf(n.vm('SCALE',c,scale=n.mr(n.n('CameraData',out='View Distance'),900.,1500.,1.,.62)),.80,n.bump(h,n.mr(n.n('CameraData',out='View Distance'),500.,1500.,.5,.17),1.,nt),Specular_IOR_Level=(1.-fl_)*.08)); O[k]=m
    # ---- temple stone: block courses, streaks, grime under cornices
    m,n=mat('env_stone'); g=n.n('TexCoord',out='Object'); w=n.n('NewGeometry',out='Position'); nz=n.sep(n.n('NewGeometry',out='Normal'))[2]; z=n.sep(g)[2]; f=n.noise(w,.35,8,.65); f2=n.noise(g,3.,7,.65); st=n.noise(n.vm('MULTIPLY',g,(1.6,1.6,.16)),1.,6,.6); crs=n.mr(((z/.62).fract()-.5).abs(),.44,.49,0.,1.); ao=n.n('AmbientOcclusion',{'Distance':1.4},out='AO',samples=4)
    W=PH+'worn_rock_natural_01/'; ds=n.sep(_tex(n,_img(n,W+'Displacement.jpg',1),n.vm('SCALE',g,scale=1/2.6)))[0]; dc=_tex(n,_img(n,W+'Diffuse.jpg'),n.vm('SCALE',g,scale=1/3.4)); x,y,_=n.sep(g); wall=n.mr(nz.abs(),.25,.55,1.,0.)
    fig=n.voro(n.vm('MULTIPLY',g,(2.6,2.6,1.7)),1.,'SMOOTH_F1'); frz=n.mr(((z/2.3).fract()-.12).abs(),.0,.10,1.,0.)*n.mr(n.voro(n.vm('MULTIPLY',g,(5.2,5.2,3.)),1.),.10,.42,1.,0.); vj=n.mr((((x+y)*.62+(z/.62).floor()*.37).fract()-.5).abs(),.46,.492,0.,1.); joint=crs.max(vj)*wall; ck=n.mr(n.voro(n.vm('ADD',g,n.vm('SCALE',n.n('TexNoise',{'Vector':g,'Scale':.9,'Detail':4.},out=1),scale=1.5)),.42,'DISTANCE_TO_EDGE'),0.,.012,1.,0.)*n.mr(n.noise(g,.45,5,.6),.54,.62)
    c=n.mix(n.mr(f,.3,.7),(.26,.175,.10),(.50,.37,.22)); c=n.mix(.5,c,n.mix(1.,hs(n,dc,.9,1.),(.72,.50,.30),'MULTIPLY')); c=n.mix(n.mr(st,.42,.62)*.75,c,(.030,.023,.016)); c=n.mix(n.mr(f2,.5,.75)*.35,c,(.42,.33,.20)); c=n.mix(n.mr(n.noise(g,1.1,6,.7),.56,.66)*.55,c,(.16,.17,.10)); c=n.mix(n.mr(nz,.5,.95)*n.mr(f2,.35,.6)*.85,c,(.026,.034,.010)); c=n.mix((joint*.6).max(ck),c,(.012,.009,.006)); c=n.mix(1.,c,n.mr(ao,.15,.85,.10,1.),'MULTIPLY'); c=n.mix(n.mr(n.noise(g,.55,7,.7),.47,.62)*.75,c,(.020,.024,.008)); c=n.mix(1.,c,(.46,.35,.23),'MULTIPLY')
    n.out(n.pbsdf(c,.85,n.bump(ds*.9+f2*.35-joint*.35-ck*.6+(1.-fig)*.75*wall+frz*.8*wall+st*.15,.9,.11),Specular_IOR_Level=.10)); O['stone']=m
    # ---- foliage
    m,n=mat('env_leaf'); r=n.n('ObjectInfo',out='Random'); a=n.attr('lv'); ex=n.attr('ex'); e2=ex*ex; c=n.mix(r,(.016,.030,.006),(.050,.050,.010)); c=n.mix(n.mr((r*7.31).fract(),.97,.99),c,(.052,.040,.012)); c=n.mix(a,n.vm('SCALE',c,scale=.55),n.vm('SCALE',c,scale=1.45)); c=n.mix(1.,c,n.mix(n.mr(ex,.02,.85),(.10,.10,.13),(1.75,1.60,1.0)),'MULTIPLY')
    d=n.pbsdf(n.vm('SCALE',c,scale=n.mr(n.sep(n.n('NewGeometry',out='Position'))[1],-318.,-285.,.45,1.)),.55,Specular_IOR_Level=(.05+e2*.12)); ny=n.mr(n.sep(n.n('NewGeometry',out='Position'))[1],-318.,-285.,.22,1.)*n.mr(n.sep(n.n('NewGeometry',out='Position'))[0],-52.,-40.,.35,1.).max(n.mr(n.sep(n.n('NewGeometry',out='Position'))[1],-318.,-285.)); tr=n.n('BsdfTranslucent',{'Color':n.vm('SCALE',n.mix(1.,c,(4.4,3.7,1.3),'MULTIPLY'),scale=n.mr(ex,.10,.85,.12,1.15)*ny)}); n.out(n.n('MixShader',{0:.42,1:d,2:tr})); O['leaf']=m                              # undersides nearly black, sun shining through the crown edges
    m,n=mat('env_bark'); g=n.n('TexCoord',out='Object'); f=n.noise(n.vm('MULTIPLY',g,(1,1,.25)),5.,6,.65); ex=n.attr('ex'); n.out(n.pbsdf(n.vm('SCALE',n.mix(n.mr(n.noise(g,1.3,6,.7),.42,.66)*.8,n.mix(n.mr(f,.35,.65),(.008,.006,.004),(.036,.025,.016)),(.006,.007,.003)),scale=n.mr(ex,0.,.8,.25,1.)),.92,n.bump(f+n.voro(n.vm('MULTIPLY',g,(1,1,.35)),7.)*.8,1.,.10),Specular_IOR_Level=.15)); O['bark']=m
    m,n=mat('env_cloth'); w=n.n('NewGeometry',out='Position'); f=n.noise(w,1.7,6,.65); c=n.mix(n.mr(f,.35,.65),(.10,.008,.002),(.30,.035,.006)); n.out(n.n('MixShader',{0:.5,1:n.pbsdf(c,.85),2:n.n('BsdfTranslucent',{'Color':n.vm('SCALE',c,scale=1.8)})})); O['cloth']=m
    m,n=mat('env_deadleaf'); r=n.noise(n.n('NewGeometry',out='Position'),23.,2); c=n.mix(n.mr(r,.3,.7),(.030,.014,.005),(.14,.075,.022)); n.out(n.n('MixShader',{0:.3,1:n.pbsdf(c,.7),2:n.n('BsdfTranslucent',{'Color':c})})); O['deadleaf']=m
    m,n=mat('env_wood'); g=n.n('TexCoord',out='Object'); f=n.noise(n.vm('MULTIPLY',g,(6,1,6)),3.,7,.7); bu=n.mr(n.noise(g,1.3,5,.6)+(n.n('ObjectInfo',out='Random')-.5)*.5,.40,.58); c=n.mix(n.mr(f,.35,.65),(.030,.018,.010),(.13,.082,.045)); c=n.mix(bu,c,(.004,.0035,.003)); n.out(n.pbsdf(c,.8,n.bump(f+bu*n.voro(g,9.)*.8,.8,.03))); O['wood']=m
    m,n=mat('env_iron'); g=n.n('TexCoord',out='Object'); f=n.noise(g,9.,6,.7); n.out(n.pbsdf(n.mix(n.mr(f,.4,.6),(.05,.045,.04),(.10,.045,.018)),n.mr(f,.3,.7,.35,.8),n.bump(f,.5,.01),Metallic=.7)); O['iron']=m
    m,n=mat('env_water'); w=n.n('NewGeometry',out='Position'); f=n.noise(n.vm('MULTIPLY',w,(1.,.45,1.)),1.4,5,.6); f2=n.noise(w,.12,4,.6); n.out(n.n('MixShader',{0:floodgain(m,n,n.sep(w)[1]),1:n.n('BsdfDiffuse',{'Color':(.006,.005,.0025)}),2:n.pbsdf((.010,.008,.004),n.mr(f2,.35,.65,.05,.22),n.bump(f,.35,.05),Specular_IOR_Level=.8)})); O['water']=m
    for i,_,_ in DEBRIS:
        d=PH+i+'/textures/'; fs=os.listdir(d); m,n=mat('env_deb_'+i); c=_tex(n,_img(n,d+next(f for f in sorted(fs) if 'diff' in f)),box=False); nm=[f for f in sorted(fs) if 'nor' in f]; nt=n.n('NormalMap',{'Strength':1.,'Color':_tex(n,_img(n,d+nm[0],1),box=False)}) if nm else None; ch=n.mr(n.n('ObjectInfo',out='Random'),.45,.9)*.85; n.out(n.pbsdf(n.mix(ch,hs(n,c,.8,.45),(.006,.005,.004)),.8,nt)); O['deb_'+i]=m
    if H:
        for k,m in O.items():
            lk.wrap(m,H,AMT.get(k,.92)); n=N.__new__(N); n.t=m.node_tree                       # far slopes dissolve faster than the lamp-lit foreground
            if k!='stone': D=n.n('CameraData',out='View Distance'); amt=n.mr(D,450.,1000.,AMT.get(k,.92),1.45 if k in('terrain','leaf','bark') else .92); amt=amt if k=='terrain' else amt*n.mr(D,1350.,1650.,1.,.74)*n.mr(D,2080.,2380.,1.,1.55); [n.link(amt,g_.inputs['Amount']) for g_ in m.node_tree.nodes if g_.type=='GROUP' and 'Amount' in g_.inputs]
    return O
# ================================================================== assembly
def _unl(nm):
    import bpy
    return bpy.data.collections.get(nm) or bpy.data.collections.new(nm)
def _append(fn):
    import bpy
    with bpy.data.libraries.load(LIB+fn,link=False) as (a,b): b.objects=a.objects
    return {o.name.split('.')[0]:o for o in b.objects}
SINK={}
def scatter(name,p,ix,rot,sc,objs,c):
    p=np.asarray(p,float); ix=np.asarray(ix,int); rot=np.asarray(rot,float); sc=np.asarray(sc,float); o=None
    if name.startswith(('env_crag','env_mound','new_')) or not len(p): return scatter_(name,p,ix,rot,sc,objs,c)
    if name.startswith('env_forest') and os.path.exists(UNIT):
        z=np.load(UNIT); H_=np.array(HT)[ix]*sc; W_=np.array(CRAD)[ix]*sc*1.15; bad=np.zeros(len(p),bool)
        for fr_ in range(360,397,3):
            i_=int(np.searchsorted(z['frames'],fr_)); leg=P((fr_-1)/24.,z['F'][i_]); a=P((fr_-1)/24.,p+np.column_stack([0*H_,0*H_,H_])); d=np.maximum(a[:,2],1.); bad|=(a[:,2]>20)&(d<leg[2]-20)&(np.abs(a[:,0]-leg[0]-3)<W_/d*FPX+13)&(a[:,1]<leg[1]-5)&(p[:,1]>-250)
        if bad.any(): print('view to the leg: trees removed',name,int(bad.sum()),flush=True); k_=~bad; p,ix,rot,sc=p[k_],ix[k_],rot[k_],sc[k_]
    if name.startswith('env_forest'):
        q_=(p[:,0]>74)&(p[:,0]<360)&(p[:,1]>318)&(p[:,1]<540)&(p[:,2]>height(p[:,0],p[:,1])+4); k_=~q_; p,ix,rot,sc=p[k_],ix[k_],rot[k_],sc[k_]; print('trees of the old mesa removed',int(q_.sum()),flush=True)
    f=isfar(p[:,0],p[:,1]); g=np.zeros(len(p),bool)
    if name in('env_grass','env_ridge_scrub','env_scrub'): g=(p[:,0]>62)&(p[:,0]<92)&(p[:,1]>-409)&(p[:,1]<-352)&(sc>.30)
    for tag,m in(('',~f&~g),('_oldfar',f),('_lens',g)):
        if m.any(): q=scatter_(name+tag,p[m],ix[m],rot[m],sc[m],objs,c); o=q if tag=='' else o; q.parent=SINK.get(tag); print('split',name+tag,int(m.sum()),flush=True) if tag else None
    return o
def scatter_(name,p,ix,rot,sc,objs,c):
    """instances of objs[ix] on points; the library objects live in a collection that is never linked to the scene"""
    import bpy
    lib=bpy.data.collections.new(name+'_lib'); [lib.objects.link(o) for o in objs]; k=np.argsort(np.argsort([o.name for o in objs])); return world2.scatter(name,p,k[np.asarray(ix,int)],rot,sc,lib,c)
TEMPLE_SITES=[('loggia',212,9,.10,1.28,.4),('octo',150,15,.2,1.55,2),('gallery',58,12,-.10,1.15,0),('gopuram',2,46,.35,1.15,13),('mandapa',92,40,.30,1.1,9),('vimana',176,44,-.35,.95,7),('ruin',122,10,.15,1.1,0),('loggia',-60,20,.2,.85,6),('gallery',250,46,-.2,.55,2),('retwall',176,3,.08,1.0,-11.5),('retwall',96,3,-.05,1.1,-12.5),('retwall',28,4,.05,1.2,-13.),('stairs',124,-6,.0,1.25,-10.),('stairs',236,-3,.25,1.1,-8.5),('vimana',30,64,.1,1.2,16)]
def sites():
    """crags, cliff faces and temples, located by triangulating the clip"""
    T5=559/24.; u=lambda px,py,d,t=T5:U(t,px,py,d); R=[]
    def lobe(px,py,d,w,h,rz,kind='knob',flip=0): R.append((kind,u(px,py,d)-v(0,0,h*.5*(1-2*flip)),(math.pi*flip,0,rz),(w,w*.85,h),False))
    rc=np.random.RandomState(21)
    for j,(px,py,d,rx,ry) in enumerate(CRAG):
        for _ in range(7):
            th=math.radians(rc.uniform(-62,118)); w=rx*rc.choice([.22,.3,.4,.56],p=[.35,.3,.2,.15]); k=['cliffB','cliffB','cliffA','heap','cliffA','cliffB','dome'][rc.randint(7)]; sx=w*2*d/FPX; h=sx*rc.uniform(.5,.95); c_=u(px+rx*.90*math.cos(th),py-ry*.92*math.sin(th),d-rx*.30*d/FPX); R.append((k,c_-v(0,0,h*.5),(rc.normal(0,.22),rc.normal(0,.22),rc.uniform(-.7,.7) if k=='cliffA' else rc.uniform(0,6.28)),(sx,sx*.8,h),False))
    for px,py,d,w,h,rz,k in((84,206,1700,420,190,.15,'cliffA'),(30,218,1700,430,190,-.2,'cliffB'),(150,214,1800,330,150,.1,'cliffA'),(196,214,1900,250,120,.3,'cliffB'),(236,206,1950,170,90,-.1,'cliffA'),(262,210,2000,160,70,.5,'heap'),(290,216,2050,180,60,.2,'cliffB')): lobe(px,py,d,w,h,rz,k)
    ncrag=len(R); FAR_T=[('vimana',u(120,96,1960),.1,1.9),('mandapa',u(158,100,1960),-.2,1.7),('gopuram',u(206,132,2040),.2,1.7),('ruin',u(232,150,2050),.1,2.0),('mandapa',u(66,78,1840),.3,2.0),('vimana',u(84,150,1700),.3,2.6),('mandapa',u(140,204,1750),-.1,2.4),('octo',u(196,206,1850),0.,2.2)]          # shrines on the crags' own ledges
    rs=np.random.RandomState(8)
    for i in range(90): x=rs.uniform(-440,-122); yy=np.interp(x,LEDGE[:,0],LEDGE[:,1])-rs.uniform(9,30); w=min(2.2/rs.rand()**.55,13); R.append((['block','heap','knob','dome'][rs.randint(4)],v(x,yy,hz(x,yy)-w*.18),(rs.normal(0,.3),rs.normal(0,.3),rs.uniform(0,6.28)),(w,w*.8,w*.7),False))      # rubble at the cliff foot
    for x in np.arange(-430,-118,19.):                               # rock faces of the temple terrace
        yy=np.interp(x,LEDGE[:,0],LEDGE[:,1]); zz=np.interp(x,LEDGE[:,0],LEDGE[:,2]); k=['cliffA','face','strataA','cliffA','strataB','knob'][rs.randint(6)]; h=rs.uniform(30,46); w=rs.uniform(24,40); R.append((k,v(x+rs.normal(0,4),yy-3+rs.normal(0,2),zz-h+rs.uniform(-1,2.0)),(0,0,rs.normal(0,.35)),(w,w*.55,h),False))
    R+= [('block',v(190,452,30),(0,0,1.75),(74,122,60),False),('block',v(268,470,26),(0,0,.2),(150,90,58),False),('knob',v(92,372,14),(0,0,.5),(24,22,38),False),('strataA',v(140,420,26),(0,0,-.6),(40,24,34),False)]                                          # mesa and its outlier
    R+= [('dome',v(105,176,15),(0,0,2.4),(50,40,30),False),('block',v(95,160,8),(.05,-.12,1.1),(28,26,30),False),('cliffA',v(99,150,4),(0,0,-.35),(38,20,32),False),('cliffB',v(117,152,14),(0,0,.25),(46,18,24),False),('dome',v(101,170,42),(math.pi,0,.8),(46,36,13),False),('cliffA',v(133,130,16),(0,0,.4),(40,22,26),False),('block',v(107,102,4),(.1,.1,.4),(20,18,20),False),('cliffB',v(160,214,34),(0,0,-.3),(54,20,22),False),('cliffA',v(112,120,2),(0,0,-1.2),(28,16,20),False),('knob',v(150,60,40),(0,0,2.),(26,26,18),False),('cliffA',v(-128,120,12),(0,0,.9),(30,18,18),False)]
    out=[]
    for k,px,off,r,sc_,dz in TEMPLE_SITES:                           # stand on the terrace, `off` metres behind its lip, at column px of frame 560
        xs=np.linspace(-520,-120,801); q=P(T5,np.column_stack([xs,np.interp(xs,LEDGE[:,0],LEDGE[:,1])+off,0*xs+80])); x=float(xs[np.abs(q[:,0]-px).argmin()]); y=float(np.interp(x,LEDGE[:,0],LEDGE[:,1])+off); out.append((k,v(x,y,hz(x,y)-.5+dz),r,sc_))
    rb=np.random.RandomState(33)
    for i in range(74):
        th=math.radians(rb.uniform(-100,-43)); rr=rb.uniform(68,128); x,y=BACK[0]+rr*math.sin(th),BACK[1]+rr*math.cos(th); k=['cliffA','cliffB','block','strataA','cliffA','heap','face','strataB'][rb.randint(8)]; w=rb.choice([7.,11.,16.,23.],p=[.35,.32,.22,.11])*rb.uniform(.8,1.25); h=w*rb.uniform(.45,.85); R.append((k,v(x,y,hz(x,y)-h*.42),(rb.normal(0,.16),rb.normal(0,.16),-th+rb.normal(0,.5)),(w,w*.7,h),False))
    return R,out,ncrag,FAR_T
FAR_TIP={1:(760,330),60:(760,340),100:(745,392),150:(738,472),180:(785,452),235:(800,436),265:(803,420),300:(688,322),330:(591,245),370:(388,163),400:(305,150),450:(272,145),500:(258,148),560:(238,166),600:(228,180),650:(220,213),710:(192,260),720:(188,268)}   # tracked pixel of the right-hand crag tip; the solved camera and the clip disagree on its bearing, exactly as on the sky glow
def far_pivot(c):
    import bpy
    e=bpy.data.objects.new('env_far',None); c.objects.link(e); f=np.arange(NF)+1; A=U(559/24.,238,166,2070); an=[];dz=[]; ks=sorted(FAR_TIP)
    for k in ks:
        t=(k-1)/24.; o=CAM[fr(t),:3]; x,y=FAR_TIP[k]; w=U(t,x,y,1.)-o; g=A-o; az=math.atan2(w[0],w[1])-math.atan2(g[0],g[1]); an.append(-az); dz.append(math.hypot(g[0],g[1])*w[2]/math.hypot(w[0],w[1])-g[2])
    a=gsmooth(np.interp(f,ks,an)[:,None],.30)[:,0]; z=gsmooth(np.interp(f,ks,dz)[:,None],.30)[:,0]; C=CAM[:,:3]; ca,sa=np.cos(a),np.sin(a); print('far group: turn (deg)',np.degrees(an).round(1),'lift (m)',np.round(dz),flush=True)
    bake(e,'location',np.stack([C[:,0]-ca*C[:,0]+sa*C[:,1],C[:,1]-sa*C[:,0]-ca*C[:,1],z],1)); bake(e,'rotation_euler',np.stack([0*a,0*a,a],1)); return e
RIM=15.
def marsh(x,y):
    """0..1: open wet flats behind the tower, where the clip shows glinting ground and tiny soldiers"""
    n=fbm(np.asarray(x,float)/34.,np.asarray(y,float)/30.,3,171); return sm(95,170,y+30*n)*sm(760,640,y)*sm(1.12,.86,np.abs(x-(20+.03*(y-200)))/(56+.05*np.clip(y-200,0,None))+.22*n)
def glade(x,y):
    """0..1: hazy burnt clearing left of the tower, nearest to the lens at 25-28 s"""
    return sm(1.15,.75,np.hypot((x+24)/58.,(y-128)/62.)+.25*fbm(np.asarray(x,float)/24.,np.asarray(y,float)/24.,3,181))
def splitfar(t,c,O,q):
    """take the far cells out of the terrain (they sink away) and lay the new ground in their place"""
    import bpy,bmesh
    o=t.copy(); o.data=t.data.copy(); o.name='env_terrain_oldfar'; c.objects.link(o); o.parent=SINK['_oldfar']
    for ob,keep in((t,False),(o,True)):
        b=bmesh.new(); b.from_mesh(ob.data); b.faces.ensure_lookup_table(); kill=[f for f in b.faces if bool(isfar(f.calc_center_median().x,f.calc_center_median().y))!=keep]; bmesh.ops.delete(b,geom=kill,context='FACES'); b.to_mesh(ob.data); b.free()
    gx=np.concatenate([np.arange(-576,-150,5.),np.arange(-150,-20,3.),np.arange(-20,100,1.5),np.arange(100,330,3.)]); gy=np.concatenate([np.arange(414,480,3.),np.arange(480,712,1.5),np.arange(712,1220,6.)]); V,Q=grid(gx,gy,lambda a,b:height2(a,b,True,1.)); ce=V[Q].mean(1); Q=Q[(V[Q][:,:,2].max(1)>-58)&((ce[:,1]<812)|(ce[:,0]<22))]; u,w=np.unique(Q,return_inverse=True); V=V[u]; n=mk_mesh('env_shore',V,w.reshape(-1,4),c); n.parent=SINK['_new']; n.visible_shadow=False; n.data.materials.append(O['terrain'])
    attr(n,'lane',lanes(V[:,0],V[:,1])); attr(n,'clear',0*V[:,0]); attr(n,'marsh',(1-sm(560,640,V[:,1]))*sm(-90,-60,V[:,0])*sm(140,110,V[:,0])); attr(n,'burn',.55*np.exp(-((V[:,0]-HOLD[0])**2+(V[:,1]-HOLD[1])**2)/19.**2)); attr(n,'glow',0*V[:,0])
    xs=np.unique(np.concatenate([np.linspace(-900,900,37),np.linspace(-9000,9000,31)])); ys=np.unique(np.concatenate([np.linspace(628,1600,28),np.linspace(1600,14000,22)])); SV,SQ=grid(xs,ys,lambda a,b:0*a+SEA); so=mk_mesh('env_sea',SV,SQ,c); so.parent=SINK['_new']; so.visible_shadow=False
    import look3; so.data.materials.append(look3.sea() if hasattr(look3,'sea') else O['water'])
    for i,(a_,b_,c_,d_,l_) in enumerate(POOLS): p_=np.linspace(0,6.2832,49)[:-1]; W=np.concatenate([[[a_,b_,l_]],np.stack([a_+1.3*c_*np.cos(p_),b_+1.3*d_*np.sin(p_),0*p_+l_],1)]); o=mk_mesh('env_pool_%d'%i,W,np.array([[0,k+1,(k+1)%48+1] for k in range(48)]),c); o.data.materials.append(O['water']); o.parent=SINK['_new']
def stack(name,cx,cy,rx,ry,z0,z1,seed,c,mat_,tilt=0.,taper=.10,p=3.4,crack=1.):
    # free-standing rock: rounded-box plan, near-vertical jointed walls, ledges, slightly sloping broken top
    na=max(int(2*np.pi*max(rx,ry)/1.1),56); nz=max(int((z1-z0)/1.0),20); a=np.linspace(0,2*np.pi,na,endpoint=False); t=np.linspace(0,1,nz); A,T_=np.meshgrid(a,t,indexing='ij'); ca,sa=np.cos(A),np.sin(A); R0=(np.abs(ca)**p+np.abs(sa)**p)**(-1/p); ux,uy=ca*R0*rx,sa*R0*ry; Z=z0+(z1-z0)*T_
    per=(A*max(rx,ry)); n1=fbm(per/9.,Z/40.,3,seed); n2=fbm(per/2.6,Z/9.,4,seed+1); jo=1-np.minimum(np.abs(noise(per/6.5,Z/70.,seed+2))*4.5,1); lz=(Z+3*n1)/7.5; lz=lz-np.floor(lz); g_=min(1.,min(rx,ry)/16.); sc_=(1-taper*T_**.85)+(.35+.5*taper)*(1-T_)**2.2; off=g_*(3.4*n1+1.1*n2-2.4*crack*jo**2+1.0*(lz<.16)-.5); m=min(rx,ry); k=sc_+off*min(1.,m/14.)/np.maximum(np.hypot(ux,uy),1.); top=sm(.93,1.,T_); k=k-(.10+.45*(1-g_))*top**1.5; k=np.maximum(k,.06)
    lean=(1-g_)*(z1-z0)*.10*T_**1.4; X=cx+ux*k+lean; Y=cy+uy*k; Z=Z+tilt*(X-cx)*T_+1.6*n1*sm(.7,1.,T_); V=np.stack([X,Y,Z],-1).reshape(-1,3); i=(np.arange(na)[:,None]*nz+np.arange(nz-1)).ravel(); j=(((np.arange(na)+1)%na)[:,None]*nz+np.arange(nz-1)).ravel(); Q=np.stack([i,j,j+1,i+1],1); rim=np.arange(na)*nz+nz-1; caps=[]; prev=rim
    for q in (.82,.6,.36,.14): P_=V[rim]; ctr=P_.mean(0); W=ctr+(P_-ctr)*q; W[:,2]=ctr[2]+(P_[:,2]-ctr[2])*q+tilt*(W[:,0]-cx)*0+1.3*fbm(W[:,0]/8.,W[:,1]/8.,3,seed+4)+.8*(1-q); idx=len(V)+np.arange(na); V=np.concatenate([V,W]); nx=np.roll(np.arange(na),-1); caps.append(np.stack([prev,prev[nx],idx[nx],idx],1)); prev=idx
    V=np.concatenate([V,V[prev].mean(0)[None]]); fan=np.stack([prev,np.roll(prev,-1),np.full(na,len(V)-1)],1); o=mk_mesh(name,V,[fan]+[np.concatenate([Q]+caps)],c); me=o.data; li=np.empty(len(me.loops),np.int32); me.loops.foreach_get('vertex_index',li); L_=V[li]; me.uv_layers.new(name='UVMap').data.foreach_set('uv',np.stack([(L_[:,0]+L_[:,1]*.6)/26.,L_[:,2]/26.],1).astype(np.float32).ravel()); o.data.materials.append(mat_); o.visible_shadow=False
    return o,V[rim],V[caps[0][:,3]]
SKY={372:[(985,309),(1010,298),(1100,285),(1280,262)],400:[(880,311),(920,300),(940,288),(1000,272),(1100,250),(1280,228)],440:[(880,311),(920,299),(950,282),(1040,250),(1280,230)],480:[(885,324),(910,322),(950,310),(1060,288),(1280,248)],530:[(890,345),(920,338),(950,331),(1000,325),(1100,300),(1280,262)],560:[(900,369),(930,360),(960,350),(1080,335),(1280,287)],600:[(900,398),(930,391),(970,389),(1106,380),(1280,316)],640:[(880,441),(910,436),(1000,432),(1100,418),(1280,376)],680:[(900,476),(930,466),(1000,462),(1100,450),(1280,426)],716:[(900,537),(920,526),(1000,520),(1100,505),(1280,480)]}   # px of 1280x720
def rightforest(c,TR):
    rq=np.random.RandomState(81); H=np.array(HT); C_=np.array(CRAD); m=5200; x=rq.uniform(48,250,m); y=120+300*rq.rand(m)**.8; k=(x>52+.05*np.abs(y-220))&(lanes(x,y)>2.)&(np.hypot(x-103,y-146)>27)&~((x>84)&(x<285)&(y>333)); x,y=x[k],y[k]; g=height(x,y); cap=np.full(len(x),19.)
    for f_,L_ in SKY.items():
        a=P((f_-1)/24.,np.column_stack([x,y,g]))*[4/3.,4/3.,1.]; xs,ys=zip(*L_); lim=np.interp(a[:,0],xs,ys); v_=(a[:,2]>15)&(a[:,0]>xs[0]-25)&(a[:,0]<1330); cap=np.where(v_,np.minimum(cap,(a[:,1]-lim-1.)*a[:,2]/(FPX*4/3.)),cap)
        if f_<450: w_=(a[:,2]>15)&(a[:,0]<=xs[0]-25)&(a[:,0]>820); cap=np.where(w_,np.minimum(cap,(a[:,1]-326.)*a[:,2]/(FPX*4/3.)),cap)
    o=np.argsort(-cap*rq.uniform(.6,1.,len(cap))); occ=[]; P_=[];K=[];S_=[]; grid_={}
    for i in o:
        if cap[i]<2.4: continue
        h=min(cap[i]*rq.uniform(.80,1.),[17.,12.,8.,5.5][rq.choice(4,p=[.16,.30,.32,.22])]*rq.uniform(.8,1.15)); j=rq.choice([K_CROWN,K_CROWN+2,K_CROWN+3,4] if h>10 else [0,1,2,3,4,K_PALM,K_PALM+1,K_CROWN+3] if h>5 else [0,1,5,6,7,8,K_CROWN+4]); s_=h/H[j]; R_=C_[j]*s_*.72; ce=(int(x[i]//9),int(y[i]//9)); near=[q for a_ in range(-2,3) for b_ in range(-2,3) for q in grid_.get((ce[0]+a_,ce[1]+b_),())]
        if any((x[i]-q[0])**2+(y[i]-q[1])**2<(.62*(R_+q[2]))**2 for q in near): continue
        grid_.setdefault(ce,[]).append((x[i],y[i],R_)); P_.append((x[i],y[i],g[i]-.2)); K.append(j); S_.append(s_)
    n=len(P_); scatter('new_right_forest',np.array(P_),K,np.column_stack([rq.normal(0,.05,(n,2)),rq.uniform(0,6.28,n)]),S_,[TR['tree%02d_L1'%k_] for k_ in range(NALL)],c); print('right forest',n,flush=True)
def gapgrowth(c,TR):
    rq=np.random.RandomState(83); H=np.array(HT); P_=[];K=[];S_=[]
    for a,b,h in((-143.5,276.,19.),(-141.,271.,15.),(-146.5,280.,17.),(-127.5,283.,19.),(-125.,277.,15.),(-130.5,287.,17.),(-152.,296.,12.),(-149.,294.,11.),(-136.,304.,12.),(-133.,300.,11.)): j=[K_CROWN,K_CROWN+2,K_CROWN+3][rq.randint(3)]; P_.append((a,b,float(height2(np.array([a]),np.array([b]))[0])-.4)); K.append(j); S_.append(h/H[j])
    scatter('new_gap_growth',np.array(P_),K,np.column_stack([0*np.arange(10.),0*np.arange(10.),rq.uniform(0,6.28,10)]),S_,[TR['tree%02d_L1'%k_] for k_ in range(NALL)],c)
def rightcrag(c,O,TR,R):
    import bpy
    rq=np.random.RandomState(80); P_=[];K=[];S_=[]; H=np.array(HT)
    A_,r1,r2=stack('env_rcrag_main',197.,374.,82.,42.,2.,79.,401,c,O['cliffA'],tilt=.030,taper=.13,p=2.9)
    tops=[]
    for k_,(kd,x_,y_,z_,w_,d_,h_,rx_,rz_) in enumerate((('knob',99.,357.,14.,23.,20.,37.,.0,.7),('dome',95.,355.,10.,20.,18.,30.,.05,2.1),('heap',104.,352.,20.,24.,18.,16.,0.,.4),          # stump
        ('strataB',113.4,358.,36.,7.,6.,33.,.04,.2),('strataA',116.5,359.,30.,11.,9.,30.,-.05,.9),                                                                   # needle, leaning on the flank
        ('cliffA',128.,354.,20.,34.,22.,46.,.03,.25),('block',121.,350.,12.,26.,20.,34.,.06,1.2),('cliffA',150.,344.,14.,48.,24.,44.,0.,-.1),('cliffB',186.,340.,14.,66.,24.,42.,0.,.08),('heap',137.,342.,18.,34.,20.,20.,0.,2.),('cliffA',222.,338.,14.,52.,24.,46.,0.,.2))):
        me=R['rock_'+kd].data; a_=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',a_); a_=a_.reshape(-1,3); o=bpy.data.objects.new('env_rcrag_%s_%d'%(kd,k_),me); o.location=(x_,y_,z_); o.rotation_euler=(rx_,-rx_,rz_); sv=np.array([w_,d_,h_])/(a_.max(0)-a_.min(0)); o.scale=sv; o.visible_shadow=False; c.objects.link(o)
        if k_ in(0,1,2,5,7): q_=(a_*sv)@Rz(rz_).T+[x_,y_,z_]; hi_=q_[q_[:,2]>z_+h_*(.80 if k_<3 else .86)]; tops.append(hi_[rq.randint(0,len(hi_),16 if k_<2 else 9)])
    c1=np.concatenate(tops); c2=c1[:0]
    top=np.concatenate([r1,r2,r2*.6+r2.mean(0)*.4,r2*.3+r2.mean(0)*.7])
    for q in top[rq.permutation(len(top))[:270]]: P_.append(q-[0,0,.4]); j=rq.choice([0,1,3,5,7,K_CROWN+1,K_CROWN+3,K_PALM,K_PALM+1],p=[.16,.16,.10,.16,.12,.10,.08,.06,.06]); K.append(j); S_.append(rq.uniform(6.,13.)/H[j])
    for q in np.concatenate([c1,c2])[rq.permutation(len(c1))]: P_.append(q-[0,0,.4]); j=rq.choice([0,1,5,7,K_PALM]); K.append(j); S_.append(rq.uniform(2.6,6.5)/H[j])
    P_=np.array(P_); scatter('new_rcrag_trees',P_,K,np.column_stack([rq.normal(0,.08,(len(P_),2)),rq.uniform(0,6.28,len(P_))]),S_,[TR['tree%02d_L1'%k_] for k_ in range(NALL)],c)
UNIT=next((f_ for f_ in (LIB+'kumbha4_unit.npz',LIB+'kumbha3_unit.npz') if os.path.exists(f_)),LIB+'kumbha3_unit.npz')
def piece(x,y):
    # the rise he stands on, around HOLD: level 13 m pad, rim 12 m lower
    x=np.asarray(x,float); y=np.asarray(y,float); e=np.hypot((x-HOLD[0])/165.,(y-HOLD[1])/74.); q=np.hypot(x-HOLD[0],y-HOLD[1]); w=sm(13,30,q); n=fbm(x/15.,y/11.,4,281); e=e+.20*fbm(x/25.,y/18.,4,282)*w; return HOLD[2]+w*(.55*n-.9*sm(.2,.8,e)-34.*sm(.80,1.02,e))
def unit(c):
    # empty that carries piece and growth with Kumbhakarna: p' = F + s (p - HOLD)
    import bpy
    e=bpy.data.objects.new('env_unit',None); c.objects.link(e); f=np.arange(NF)+1; F=np.repeat(np.array(HOLD)[None],NF,0); s=np.ones(NF)
    if os.path.exists(UNIT):
        z=np.load(UNIT); assert np.allclose(z['HOLD'],HOLD,atol=.02),'kumbha3_unit.npz was made for another foothold'; assert z['frames'][0]<=325 and z['frames'][-1]>=720; F=np.stack([np.interp(f,z['frames'],z['F'][:,k]) for k in range(3)],1); s=np.interp(f,z['frames'],z['s'])
    L=F-s[:,None]*np.array(HOLD); up=-13.*(1-sm5(325,350,f)); L[:,2]+=up; bake(e,'location',L); bake(e,'scale',np.repeat(s[:,None],3,1)); print('unit piece: file',os.path.exists(UNIT),'F range',np.ptp(F[324:],axis=0).round(1),'s %.3f..%.3f'%(s[324:].min(),s[324:].max()),flush=True); return e
def newfar(c,O,TR,R,DB,GR,q):
    """low growth on the flats and the crest, and the wreckage round the planted foot; own random stream, so the rest of the forest keeps its places"""
    rl=np.random.RandomState(79); m=2600; x=rl.uniform(-45,112,m); y=rl.uniform(-368,-250,m); zg=np.maximum(height(x,y),mound(x,y)); C_=CAM[:470:3,:3]; k=(lanes(x,y)>1.2)&(fbm(x/9.,y/9.,3,291)>rl.uniform(-.45,.35,m))&(np.min([np.linalg.norm(np.column_stack([x,y,zg+1.])-a_,axis=1) for a_ in C_],0)>9.)&(zg<25.5); x,y,zg=x[k],y[k],zg[k]; gk=sorted(GR)
    scatter('new_slope_scrub',np.column_stack([x,y,zg-.06]),rl.randint(0,len(gk),len(x)),np.column_stack([rl.normal(0,.12,(len(x),2)),rl.uniform(0,6.28,len(x))]),rl.uniform(.6,1.9,len(x)),[GR[k_] for k_ in gk],c); print('slope scrub',len(x),flush=True)
    m=9000; x=rl.uniform(-70,112,m); y=rl.uniform(95,470,m); k=(fbm(x/7.,y/11.,3,311)>rl.uniform(-.25,.40,m))&(np.hypot(x,y)>34); x,y=x[k],y[k]; gr=[i_ for i_,g_ in enumerate(gk)][:7]
    scatter('new_flood_reeds',np.column_stack([x,y,np.where(isfar(x,y),height2(x,y),height(x,y))-.05]),rl.choice(gr,len(x)),np.column_stack([rl.normal(0,.10,(len(x),2)),rl.uniform(0,6.28,len(x))]),np.column_stack([rl.uniform(.7,1.3,len(x)),rl.uniform(.7,1.3,len(x)),rl.uniform(1.3,3.0,len(x))]),[GR[k_] for k_ in gk],c); print('flood reeds',len(x),flush=True)
    rightcrag(c,O,TR,R); gapgrowth(c,TR); rightforest(c,TR); xs,ys=np.arange(-75,118,3.),np.arange(58,372,3.); FV,FQ=grid(xs,ys,lambda a,b:np.interp(b,[60.,100.,180.,260.,330.,372.],[-.42,-.38,.0,.14,.6,1.2])); fl=mk_mesh('env_flood',FV,FQ,c); fl.data.materials.append(O['water']); fl.visible_shadow=False
    U_=unit(c); gx=np.arange(HOLD[0]-176,HOLD[0]+176.1,1.6); gy=np.arange(HOLD[1]-86,HOLD[1]+86.1,1.4); V,Q=grid(gx,gy,piece); ce=V[Q].mean(1); Q=Q[np.hypot((ce[:,0]-HOLD[0])/174.,(ce[:,1]-HOLD[1])/84.)<1]; uu,ww=np.unique(Q,return_inverse=True); V=V[uu]; pc=mk_mesh('env_kpiece',V,ww.reshape(-1,4),c); pc.parent=U_; pc.visible_shadow=False; pc.data.materials.append(O['terrain'])
    for k_,a_ in dict(lane=0*V[:,0]+99,clear=0*V[:,0],marsh=0*V[:,0]+1.,burn=.35*np.exp(-((V[:,0]-HOLD[0])**2+(V[:,1]-HOLD[1])**2)/20.**2),glow=0*V[:,0]).items(): attr(pc,k_,a_)
    ru=np.random.RandomState(78); x=HOLD[0]+ru.uniform(-168,168,5200); y=HOLD[1]+ru.uniform(-78,78,5200); e_=np.hypot((x-HOLD[0])/165.,(y-HOLD[1])/74.); k=(e_<1.0)&(piece(x,y)>HOLD[2]-16)&(np.hypot(x-HOLD[0],y-HOLD[1])>25)&(fbm(x/12.,y/12.,3,283)>ru.uniform(-.30,.50,5200)); x,y,e_=x[k],y[k],e_[k]
    fx_=HOLD[0]+ru.uniform(-16,16,46); fy_=HOLD[1]-ru.uniform(12.5,24,46); x=np.r_[x,fx_]; y=np.r_[y,fy_]; hh=np.r_[ru.uniform(.8,2.6,len(e_))+2.4*sm(.72,.92,e_)*(y[:len(e_)]<HOLD[1]+20),ru.uniform(1.8,3.6,46)]; j=ru.choice([0,1,2,5,6,7,8,K_CROWN+4],len(x)); Hh=np.array(HT); o=scatter('new_unit_growth',np.column_stack([x,y,piece(x,y)-.15]),j,np.column_stack([ru.normal(0,.06,(len(x),2)),ru.uniform(0,6.28,len(x))]),hh/Hh[j],[TR['tree%02d_L2'%k_] for k_ in range(NALL)],c); o.parent=U_; print('growth on the piece',len(x),flush=True)
    rn=np.random.RandomState(77); H=np.array(HT); P_=[];K=[];S_=[]
    x=rn.uniform(-110,240,9000); y=rn.uniform(436,686,9000); no=fbm(x/26.,y/22.,3,251); d=np.hypot(x-HOLD[0],y-HOLD[1]); dry=np.ones(len(x),bool)
    for a_,b_,c_,d_,_ in POOLS: dry&=((x-a_)/c_)**2+((y-b_)/d_)**2>1.4
    k=dry&(np.hypot((x-HOLD[0])/165.,(y-HOLD[1])/74.)>.92)&(no+.25*sm(70,130,np.abs(x-20))>rn.uniform(-.15,.55,len(x))); x,y=x[k],y[k]; cap=np.interp(y,[436,520,600,660,686],[7.5,6.,4.2,3.0,2.2])*(1+1.1*sm(105,150,x))
    for i in range(len(x)): j=rn.choice([0,1,2,3,5,6,7,8,K_CROWN+4,K_CROWN+1],p=[.13,.13,.12,.10,.12,.11,.08,.06,.10,.05]); P_.append((x[i],y[i])); K.append(j); S_.append(cap[i]*rn.uniform(.45,1.)/H[j])
    for i in range(1150): j=rn.choice([0,1,2,5,6,7,8,K_CROWN+4]); P_.append((rn.uniform(-112,235),rn.uniform(648,684))); K.append(j); S_.append(rn.uniform(.9,2.6)*(1+.9*(rn.rand()<.12))/H[j])
    P_=np.array(P_); Z=height2(P_[:,0],P_[:,1]); o=scatter('new_far_trees',np.column_stack([P_,Z-.15]),K,np.column_stack([rn.normal(0,.05,(len(P_),2)),rn.uniform(0,6.28,len(P_))]),S_,[TR['tree%02d_L2'%k_] for k_ in range(NALL)],c); o.parent=SINK['_new']; print('new far trees',len(P_),flush=True)
    x=rn.uniform(-540,-85,5200); y=rn.uniform(690,900,5200); hl=height2(x,y); k=(headland(x,y)>27)&(fbm(x/30.,y/26.,3,331)>rn.uniform(-.55,.25,5200)); x,y,hl=x[k],y[k],hl[k]; jj=rn.choice([0,1,2,3,5,6,7,8],len(x)); o=scatter('new_headland_trees',np.column_stack([x,y,hl-.2]),jj,np.column_stack([rn.normal(0,.05,(len(x),2)),rn.uniform(0,6.28,len(x))]),rn.uniform(3.2,7.5,len(x))/H[jj],[TR['tree%02d_L2'%k_] for k_ in range(NALL)],c); o.parent=SINK['_new']; print('headland trees',len(x),flush=True)
    a=rn.uniform(0,6.28,26); rr=rn.uniform(15,27,26); x=HOLD[0]+rr*np.cos(a); y=HOLD[1]+rr*np.sin(a)                                     # trees he has trodden down, thrown outward
    o=scatter('new_crushed',np.column_stack([x,y,piece(x,y)+.3]),rn.choice([0,1,2,3,K_DEAD,K_DEAD+1],26),np.column_stack([0*a,np.full(26,1.35)+rn.normal(0,.12,26),a]),rn.uniform(.55,1.1,26),[TR['tree%02d_L1'%k_] for k_ in range(NALL)],c); o.parent=U_
    dk=[k_ for k_ in sorted(DB) if 'trunk' in k_ or 'stump' in k_ or 'root' in k_]; a=rn.uniform(0,6.28,60); rr=rn.uniform(14,34,60); x=HOLD[0]+rr*np.cos(a); y=HOLD[1]+rr*np.sin(a); o=scatter('new_splinters',np.column_stack([x,y,piece(x,y)]),rn.randint(0,len(dk),60),np.column_stack([rn.normal(0,.3,(60,2)),rn.uniform(0,6.28,60)]),rn.uniform(2.,6.,60),[DB[k_] for k_ in dk],c); o.parent=U_
    sk=[k_ for k_ in R if k_.startswith('small_')]; m=260; a=rn.uniform(0,6.28,m); rr=12.2+18*rn.rand(m)**1.6; x=HOLD[0]+rr*np.cos(a); y=HOLD[1]+rr*np.sin(a); o=scatter('new_clods',np.column_stack([x,y,piece(x,y)-.1]),rn.randint(0,len(sk),m),rn.uniform(0,6.28,(m,3)),np.minimum(.5/rn.rand(m)**.5,2.6),[R[k_] for k_ in sk],c); o.parent=U_
    m=int(9000*(.4+.6*q)); x=rn.uniform(-100,150,m); y=rn.uniform(440,692,m); k=(fbm(x/12.,y/12.,3,261)>rn.uniform(-.4,.3,m))&(np.hypot(x-HOLD[0],y-HOLD[1])>12); x,y=x[k],y[k]; gk=sorted(GR); o=scatter('new_reeds',np.column_stack([x,y,height2(x,y)-.05]),rn.randint(0,len(gk)-4,len(x)),np.column_stack([rn.normal(0,.12,(len(x),2)),rn.uniform(0,6.28,len(x))]),rn.uniform(.7,1.9,len(x)),[GR[k_] for k_ in gk],c); o.parent=SINK['_new']
def firespots():
    """where fx3 burns, so the ground under the flames is charred"""
    try: import fx3; return [tuple(a) for a in fx3.sites()]
    except Exception as e: print('env: no fire map',e); return []
LANES=[([(48,-338),(34,-300),(16,-255),(8,-222),(1,-150),(-9,-90),(-14,-28)],[13,13,9,8.5,8,8,9]),([(84,-300),(66,-250),(56,-222),(37,-186),(22,-136),(10,-80),(2,-24)],[9,9,9,8.5,8,8,9]),([(-62,-262),(-50,-190),(-36,-110),(-26,-40)],[5,5,5,5]),([(108,-262),(92,-180),(66,-90),(40,-10)],[5,5,5,5]),([(36,-14),(34,90),(30,210),(24,420)],[13,16,16,14]),([(-40,0),(-24,90),(4,200)],[7,10,10]),([(30,-409),(44,-392),(50,-366),(46,-330)],[7,8,10,13]),([(64,-416),(68,-396),(66,-372),(54,-336)],[5.5,6,8,12]),([(92,-404),(88,-380),(74,-340)],[4,6,10])]     # crowd3's marching columns
def lanes(x,y):
    """signed distance (m) outside the nearest marching column"""
    out=np.full(np.shape(x),1e9); p=np.stack([x,y],-1)
    for q,w in LANES:
        q=np.array(q,float)
        for i in range(len(q)-1): d=q[i+1]-q[i]; h=np.clip(((p-q[i])@d)/(d@d),0,1); out=np.minimum(out,np.linalg.norm(p-q[i]-h[...,None]*d,axis=-1)-(w[i]+(w[i+1]-w[i])*h))
    return out
def _build(M,coll_,q):
    import bpy
    from mathutils import Matrix,Euler
    O=materials(); rs=np.random.RandomState(9); c=coll_
    fk=np.arange(NF)+1
    for tag,d_,a_,b_ in(('_oldfar',-78.,325,350),('_lens',-1.7,325,341),('_new',-13.,325,350)):      # exactly the old picture at 325, no step in speed, still from 350 on
        e_=bpy.data.objects.new('env_sink'+tag,None); c.objects.link(e_); w_=sm5(a_,b_,fk); bake(e_,'location',np.stack([0*fk,0*fk,d_*(w_ if tag!='_new' else 1-w_)],1)); SINK[tag]=e_
    c=coll_; n=int(500+900*min(q,1)); V,Q=grid(axis(-2200,2200,40,n,2.6),axis(-760,3200,-400,n,2.6),height); ctr=V[Q].mean(1); kp=np.zeros(len(Q),bool)
    for f in range(0,NF,12): a=P(f/24.,ctr); kp|=(a[:,2]>0)&(np.abs(a[:,0]-480)<640)&(np.abs(a[:,1]-270)<460)
    for a_ in CAM[::24]: kp|=np.hypot(ctr[:,0]-a_[0],ctr[:,1]-a_[1])<70
    kp|=(np.abs(ctr[:,0])<150)&(np.abs(ctr[:,1])<330); Q=Q[kp]; u_,w_=np.unique(Q,return_inverse=True); V=V[u_]; Q=w_.reshape(-1,4); t=mk_mesh('terrain',V,Q,c); t.data.materials.append(O['terrain']); t.visible_shadow=False; ln=np.full(len(V),99.); k_=(V[:,0]>-120)&(V[:,0]<160)&(V[:,1]>-430)&(V[:,1]<440); ln[k_]=lanes(V[k_,0],V[k_,1]); attr(t,'lane',ln); attr(t,'clear',clearing(V[:,0],V[:,1])*sm(-290,-240,V[:,1])*sm(760,600,V[:,1])); bv=np.zeros(len(V)); FS=firespots()
    for a_,b_,w_ in FS: j=np.nonzero((np.abs(V[:,0]-a_)<w_*1.2)&(np.abs(V[:,1]-b_)<w_*1.2))[0]; bv[j]=np.maximum(bv[j],np.exp(-((V[j,0]-a_)**2+(V[j,1]-b_)**2)/(w_*.52)**2))
    attr(t,'burn',bv); attr(t,'marsh',marsh(V[:,0],V[:,1])); splitfar(t,c,O,q)
    R=_append('env_rocks.blend'); TL=_append('env_temples.blend'); TR=_append('env_trees.blend'); rk,tp,ncrag,ft=sites(); S_=[k for k in R if k.startswith('small_')]
    for k in R:
        m=R[k].data; m.materials.clear(); m.materials.append(O[k.split('_')[1]]); m.polygons.foreach_set('material_index',np.zeros(len(m.polygons),np.int32)); m.shade_smooth()
    for k_,o in TL.items(): o.data.materials.clear(); o.data.materials.append(O[{'temple_banner':'wood','temple_cart':'wood','temple_wheel':'wood','temple_spear':'iron','temple_shield':'iron'}.get(k_,'stone')])
    for k_ in range(K_CROWN,K_CROWN+NCROWN): TR['tree%02d_L0'%k_]=TR['tree%02d_L1'%k_]
    for o in TR.values(): o.data.materials[0]=O['bark']; o.data.materials[1]=O['leaf']
    CV,CQ=cragmesh(3. if q>=.5 else 4.); R['rock_crag']=mk_mesh('rock_crag',CV,CQ); R['rock_crag'].data.uv_layers.new(name='UVMap').data.foreach_set('uv',(CV[CQ.ravel()][:,[0,2]]/150.).astype(np.float32).ravel()); R['rock_crag'].data.materials.append(O['dome']); cdm=CV.max(0)-CV.min(0); rk.insert(0,('crag',v(0,0,0),(0,0,0),tuple(cdm),False)); ncrag+=1; print('crag mesh',len(CV),flush=True)
    pts=[];ix=[];rot=[];sc=[]
    def tree(p,k,s): pts.append(p); ix.append(k); rot.append((rs.normal(0,.05),rs.normal(0,.05),rs.uniform(0,6.28))); sc.append(s)
    cache={}; far=far_pivot(c); FT=[]
    for i,(k,p,r,s,_) in enumerate(rk):
        me=R['rock_'+k].data
        if k not in cache: a=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',a); a=a.reshape(-1,3); b=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('normal',b); cache[k]=(a,b.reshape(-1,3),a.max(0)-a.min(0))
        a,b,dm=cache[k]; sv=np.array(s)/dm; o=bpy.data.objects.new('env_%s_%02d'%(k,i),me); o.location=p; o.rotation_euler=r; o.scale=sv; c.objects.link(o); o.visible_shadow=bool(p[1]<440 and i>=ncrag); o.parent=far if i<ncrag else None; M3=np.array(Euler(r).to_matrix()); W=(a*sv)@M3.T+p; N_=nrm((b/sv)@M3.T)
        if s[0]*s[1]<300: continue
        up=np.nonzero((N_[:,2]>(.30 if i<ncrag else .50))&(W[:,2]>p[2]+(0 if r[0] else .25*s[2])))[0]
        if len(up): g=height(W[up,0],W[up,1],False); up=up[W[up,2]>g+1]
        for j in rs.choice(up,min(len(up),3400 if k=='crag' else int(s[0]*s[1]/(700 if i<ncrag else 60)))) if len(up) else []: tree(W[j]-v(0,0,.4),[0,1,3,5,6,7,1,3][rs.randint(8)] if rs.rand()<.97 else NTREE,rs.uniform(.5,1.1)*(2.5 if i<ncrag else 1))
        if i<ncrag: FT.append(len(pts))
    for o_ in [o_ for o_ in c.objects if o_.type=='MESH' and o_.name.startswith(('env_block','env_knob','env_strataA')) and o_.parent!=far and 84<o_.location.x<290 and 350<o_.location.y<500]: print('old mesa part removed',o_.name,flush=True); bpy.data.objects.remove(o_)
    for i,(k,p,r,s) in enumerate(tp): o=bpy.data.objects.new('env_temple_%s_%d'%(k,i),TL['temple_'+k].data); o.location=p; o.rotation_euler=(0,0,r); o.scale=(s,)*3; c.objects.link(o)
    for i,(k,p,r,s) in enumerate(ft): o=bpy.data.objects.new('env_temple_far_%d'%i,TL['temple_'+k].data); o.location=p; o.rotation_euler=(0,0,r); o.scale=(s,)*3; c.objects.link(o); o.parent=far
    BN=[(p,r,s) for k,p,r,s in tp if k=='banner']; fV=[];fF=[]                       # torn red pennants on the poles
    for p,r_b,s_b in BN:
        gu,gv=np.meshgrid(np.linspace(0,1,19),np.linspace(0,1,7),indexing='ij'); X_=.1+2.5*(1-.35*gv)*gu; Z_=10.2-4.6*gv*(1-.25*gu)-.7*gu*gu; Y_=.35*np.sin(gu*7+gv*3)*gu; q_=np.stack([X_,Y_,Z_],-1).reshape(-1,3)*s_b@Rz(r_b).T+p; i_=(np.arange(18)[:,None]*7+np.arange(6)).ravel(); fF.append(np.stack([i_,i_+7,i_+8,i_+1],1)+len(fV)*133); fV.append(q_)
    if fV: mk_mesh('env_pennants',np.concatenate(fV),np.concatenate(fF),c).data.materials.append(O['cloth'])
    # ---- forest: darts, giant crowns first, bushes last; clearings and paths stay open, nothing where no frame looks
    cam=CAM[::8,:3]; C0=1.5; X0,Y0=-1100.,-420.; occ=np.zeros((1360,1580),bool)
    def seen(P_,m=90):
        o_=np.zeros(len(P_),bool)
        for f in range(0,NF,12): a=P(f/24.,P_+v(0,0,5)); o_|=(a[:,2]>4)&(np.abs(a[:,0]-480)<480+m)&(np.abs(a[:,1]-270)<270+m)
        return o_
    def suit(x,y):
        """0..1 wood density"""
        no=fbm(x/45.,y/45.,4,31); ln=lanes(x,y); off=np.abs(x-25-.02*y); w=np.where(y>150,1.,np.maximum(sm(40,85,off+26*no),.30+.5*no)); w=w*(1-.93*clearing(x,y)); w=np.where(ln<1.,0,np.where(ln<4,w*.5,w))
        lip=np.interp(x,LEDGE[:,0],LEDGE[:,1]); w=np.where((x<-120)&(x>-460)&(y<lip+6)&(y>lip-40),w*.22,w); w=np.where((y<-300)&(x>8),0,w); w=np.where((y<-300)&(x<=8),(ln>1.5)*(.02+.10*np.clip(no,0,1)+.80*sm(-8,-30,x)*sm(-398,-384,y)*(np.hypot(x+31,y+379)>15)+.9*(backslope(x,y)[0]>.5)),w); w=np.where(np.hypot(x,y)<34,0,w); w=w*(1-marsh(x,y)*(.97-.62*sm(.10,.34,fbm(x/19.,y/17.,3,223))))*(1-.66*glade(x,y)); w=np.where(((x-103)/25.)**2+((y-146)/30.)**2<1,0,w)               # tower foot, and the lit face of the right-hand outcrop
        for k,p,r,s in tp: hw=(19 if k in('palace','terrace','mandapa','loggia','gallery','retwall') else 3 if k=='banner' else 9)*s; w=np.where((np.abs(x-p[0]-(8 if k in('palace','loggia') else 0))<hw)&(y>p[1]-(20 if k!='banner' else 3)*s)&(y<p[1]+(9 if k!='banner' else 2)*s),0,w)
        for a_,b_,c_,d_ in PONDS: w=np.where(((x-a_)/c_)**2+((y-b_)/d_)**2<1.5,0,w)
        return w
    # (darts, species, weights, smallest and largest scale, spacing in crown radii, needed density)
    K=K_CROWN; WAVES=[(26000,[K,K+2,K+1,K+3,4],[.10,.42,.03,.10,.35],.70,1.65,.74,.62),(70000,[0,1,3,4,K+1,K+3,K],[.27,.23,.17,.22,.02,.06,.03],.60,1.75,.70,.45),(34000,[K_PALM,K_PALM+1,K_PALM+2],[.4,.3,.3],.80,1.75,.55,.55),(120000,[0,1,2,3,5,6,7,8,K+4,K_DEAD,K_DEAD+1],[.13,.13,.12,.10,.12,.10,.08,.05,.13,.02,.02],.35,.85,.72,.22)]
    dfl=lambda x,y:np.min([np.hypot(x-a,y-b) for a,b,_ in cam[::4]],0); T0=len(pts)
    for wi,(n_,ks,ws,s0,s1,gap,need) in enumerate(WAVES):
        u=rs.rand(n_); x=rs.uniform(-1050,880,n_); y=np.where(u<.62,rs.uniform(-330,620,n_),rs.uniform(-410,1850,n_)); x=np.where((u<.62)&(rs.rand(n_)<.75),rs.uniform(-480,330,n_),x)
        if wi==2: g_=rs.randint(0,220,n_); cx=rs.uniform(-420,300,220); cy=rs.uniform(-280,560,220); x=cx[g_]+rs.normal(0,11,n_); y=cy[g_]+rs.normal(0,11,n_)                       # palms stand in groves
        w=suit(x,y); m=(w>need*rs.uniform(.55,1.25,n_)); x,y=x[m],y[m]; z=height(x,y); m=seen(np.column_stack([x,y,z])); x,y,z=x[m],y[m],z[m]; ks_=rs.choice(ks,len(x),p=ws); dd=dfl(x,y); gl_=glade(x,y); ms_=marsh(x,y)
        for i in range(len(x)):
            k=ks_[i] if y[i]<760 or wi>1 else [0,1,3,4][i%4]; s=s0*(s1/s0)**rs.rand()
            if y[i]<-300: s*=.45
            elif abs(x[i]-25-.02*y[i])<60 and y[i]<150: s*=.45
            elif y[i]>330 and abs(x[i]-32)<44+.10*(y[i]-330): s*=.42+.30*float(sm(640,800,y[i]))
            elif y[i]>650: s*=1-.52*float(sm(650,820,y[i]))
            if gl_[i]>.25 or ms_[i]>.25: s*=.46
            lip=np.interp(x[i],LEDGE[:,0],LEDGE[:,1])
            if -460<x[i]<-120 and lip-46<y[i]<lip+6: s=min(s,4.5/[9,8,7,10,13,6,5,5,6,11,11,11,14,9.5,18,11,3.2,9,10][k])
            R_=CRAD[k]*s*gap; ia,ib=int((x[i]-X0)/C0),int((y[i]-Y0)/C0); n0=max(int(R_/C0),0)
            if dd[i]<14+CRAD[k]*s*.8 and y[i]<-300 or dd[i]<16+CRAD[k]*s: continue
            sl=occ[max(ia-n0,0):ia+n0+1,max(ib-n0,0):ib+n0+1]
            if sl.size==0 or sl.mean()>.10: continue
            sl[...]=True; tree(v(x[i],y[i],z[i]-.25*s),k,s)
        print('forest wave',wi,len(pts)-T0,flush=True)
    for x_,y_,dz_,k,s in((95,172,42.5,K_CROWN,.62),(111,176,43.5,K_CROWN+2,.60),(123,168,41,K_CROWN+3,.8),(104,160,43,K_CROWN+4,1.2),(116,158,42,K_CROWN+4,1.0),(89,180,41,K_CROWN+1,.62),(133,176,34,K_PALM,.8),(98,118,None,K_CROWN,.62),(112,104,None,K_CROWN+2,.66),(130,112,None,K_CROWN,.8),(100,84,None,K_CROWN+3,.85),(118,70,None,K_CROWN+2,.62),(136,84,None,K_CROWN+1,1.0),(98,50,None,K_CROWN+1,.8),(114,40,None,K_CROWN,.62),(104,20,None,K_CROWN+3,.8),(150,96,None,K_CROWN+3,1.),(98,136,None,K_CROWN+1,.7)): tree(v(x_,y_,hz(x_,y_)-.3 if dz_ is None else dz_),k,s)
    for px,py,t_,dd,k,s in[(915,80,29/24.,30,2,.40),(812,112,29/24.,34,5,.40),(845,100,29/24.,36,0,.30),(800,185,48/24.,21,1,.62),(905,160,48/24.,26,3,.55),(700,195,48/24.,27,2,.42),(560,300,56/24.,34,0,.55),(640,262,56/24.,36,5,.60),(470,330,56/24.,38,6,.50),(300,410,64/24.,42,0,.50),(380,365,64/24.,40,2,.55),(730,255,64/24.,40,1,.50),(850,300,80/24.,30,6,.45),(850,185,59/24.,95,3,.9),(500,400,299/24.,33,1,1.0),(600,380,299/24.,40,3,.9),(150,300,299/24.,75,4,.7),(40,300,299/24.,55,5,1.2),(330,310,299/24.,85,1,.8),(520,330,299/24.,80,6,.8),(100,330,299/24.,60,0,1.1),(428,300,299/24.,92,NTREE+1,.75)]:
        p=U(t_,px,py,dd); tree(v(p[0],p[1],hz(p[0],p[1])-.2),k,s)
    mg=len(pts); mV,mQ=grid(np.arange(-84,38,.8),np.arange(-372,-290,.8),mound); mo=mk_mesh('env_mound',mV,mQ,c); mo.data.materials.append(O['knob']); mo.data.uv_layers.new(name='UVMap').data.foreach_set('uv',(mV[np.array([l.vertex_index for l in mo.data.loops]),:2]/14.).astype(np.float32).ravel()); fz=np.arange(NF)+1; fz=fz
    for _ in range(5000):
        x,y=rs.uniform(-80,34),rs.uniform(-368,-294); z=float(mound(np.array([x]),np.array([y]))[0]); g=hz(x,y)
        if z<g+1.2: continue
        if len(pts)>mg and min(np.hypot(x-a[0],y-a[1]) for a in pts[mg:])<rs.uniform(1.9,3.6): continue
        tree(v(x,y,z-.2),rs.choice([0,1,2,3,4,5,6,7]),rs.uniform(.28,.62))
    m_=5200; mx=rs.uniform(-82,36,m_); my=rs.uniform(-370,-292,m_); mz=mound(mx,my); mk=(mz>height(mx,my)+.4)&(fbm(mx/7.,my/7.,3,211)>rs.uniform(-.55,.15,m_)); MS=(mx[mk],my[mk],mz[mk])
    for px,s,k in((800,.95,1),(872,.72,4),(938,.8,NTREE),(735,.7,3),(700,.6,NTREE+1),(985,.8,0)):                       # hero silhouettes along its crest at frame 150
        o_,r_,F_,_=axes(149/24.); d_=nrm(F_*FPX+r_*(px-480)); d_=nrm(v(d_[0],d_[1],0)); qv=o_+d_*np.arange(85,175,1.)[:,None]; zq=mound(qv[:,0],qv[:,1]); el=(zq-o_[2])/np.arange(85,175,1.); j=int(el.argmax()); tree(v(qv[j,0],qv[j,1],zq[j]-.2),k,s)
    mrange=(mg,len(pts)); pts=np.array(pts); ix=np.array(ix); rot=np.array(rot); sc=np.array(sc); d=np.min([np.linalg.norm(pts-a,axis=1) for a in cam],0)/np.clip(np.array(CRAD)[ix]*sc/4.,.6,2.6); L=np.where(d<(45 if q<.6 else 75),0,np.where(d<(230 if q<.6 else 300),1,2))
    fa=np.arange(len(pts))<(FT[-1] if FT else 0)
    for l in range(3):
        if (fa&(L==l)).any(): j=fa&(L==l); o=scatter('env_cragtrees_L%d'%l,pts[j],ix[j],rot[j],sc[j],[TR['tree%02d_L%d'%(k,l)] for k in range(NALL)],c); o.parent=far
    mm=np.zeros(len(pts),bool); mm[mrange[0]:mrange[1]]=True
    for l in range(3):
        if (mm&(L==l)).any(): j=mm&(L==l); o=scatter('env_moundtrees_L%d'%l,pts[j],ix[j],rot[j],sc[j],[TR['tree%02d_L%d'%(k,l)] for k in range(NALL)],c); o.parent=mo
    for sd_,l in [(a_,b_) for a_ in 'LR' for b_ in range(3)]: j=(L==l)&~fa&~mm&((pts[:,0]<20)==(sd_=='L')); j.any() and scatter('env_forest_%s%d'%(sd_,l),pts[j],ix[j],rot[j],sc[j],[TR['tree%02d_L%d'%(k,l)] for k in range(NALL)],c); print('forest L%d'%l,j.sum(),flush=True)
    # ---- loose stones and half-buried slabs on the dark hillside
    rp=[];rx=[];rr=[];rz=[]; path=CAM[::2,:3]
    for i in range(int(7000)):
        a_=CAM[fr(rs.uniform(0,17)),:3]; a=rs.uniform(0,6.28); r=2.5+42*rs.rand()**1.3; x,y=a_[0]+r*math.cos(a),a_[1]+r*math.sin(a); s=min(.16/rs.rand()**.62,2.2); g=hz(x,y)
        if (np.linalg.norm(path-v(x,y,g),axis=1)<s*1.2+1.4).any(): continue
        rp.append(v(x,y,g-s*.22)); rx.append(rs.randint(len(S_))); rr.append((rs.normal(0,.5),rs.normal(0,.5),rs.uniform(0,6.28))); rz.append(s)
    scatter('env_stones',rp,rx,rr,rz,[R[k] for k in S_],c); nsl=0
    for i in range(900):
        a_=CAM[fr(rs.uniform(0,4.6)),:3]; a=rs.uniform(0,6.28); r=5+38*rs.rand(); x,y=a_[0]+r*math.cos(a),a_[1]+r*math.sin(a); s=rs.uniform(3.5,9.); g=hz(x,y); k=['strataA','cliffB','cliffA','strataB'][rs.randint(4)]
        if nsl>115 or (np.linalg.norm(path-v(x,y,g),axis=1)<s*.75+1.6).any(): continue
        tp_=v(x,y,g+s*.42); bad=False
        for f_,rx_,ry_ in((60,(0,480,690,960),(430,335,268,198)),(75,(0,560,760,960),(470,400,330,260)),(92,(0,640,960),(500,392,340)),(35,(0,420,600,960),(400,240,190,90))):
            q_=P((f_-1)/24.,tp_); bad|=bool(q_[2]>2 and -150<q_[0]<1150 and q_[1]<np.interp(q_[0],rx_,ry_)+4)
        if bad: continue                                         # never hide the giant's legs or the skyline fires
        gx=hz(x+2,y)-hz(x-2,y); gy=hz(x,y+2)-hz(x,y-2); up=nrm(v(-gx/4,-gy/4,1)); az=rs.normal(.5,.5); X1=nrm(np.cross(v(-math.sin(az),math.cos(az),0),up)); M3=np.stack([X1,np.cross(up,X1),up],1)@Rx(-1.05); dm=cache[k][2] if k in cache else np.array(R['rock_'+k].dimensions); o=bpy.data.objects.new('env_slab_%d'%i,R['rock_'+k].data); o.matrix_world=Matrix.LocRotScale(v(x,y,g)-up*s*.24,Matrix(M3),[s/max(dm)]*3); c.objects.link(o); nsl+=1
    # ---- grass and herbs on the ground the camera skims (0-18 s), denser in hollows
    GR=_append('env_grass.blend'); gk=sorted(GR); [(GR[k].data.materials.__setitem__(0,O['bark']),GR[k].data.materials.__setitem__(1,O['leaf'])) for k in gk]; ng=len(gk)
    def tufts(name,x,y,sz,kinds): z=height(x,y); m=len(x); scatter(name,np.column_stack([x,y,z-.04]),rs.choice(kinds,m),np.column_stack([rs.normal(0,.12,(m,2)),rs.uniform(0,6.28,m)]),sz,[GR[k] for k in gk],c); print(name,m,flush=True)
    m=int(80000*(.4+.6*q)); fi=rs.randint(0,430,m); a=rs.uniform(0,6.28,m); rr_=2+46*rs.rand(m)**.75; gx=CAM[fi,0]+rr_*np.cos(a); gy=CAM[fi,1]+rr_*np.sin(a); no=fbm(gx/6.,gy/6.,4,91); k_=(no+.70*sm(-430,-405,gy)>rs.uniform(-.2,.5,m))&(lanes(gx,gy)>-2.5)&(rs.rand(m)<.55+.45*sm(-430,-395,gy)); gx,gy=gx[k_],gy[k_]; g_=height(gx,gy); p=np.column_stack([gx,gy,g_]); k_=np.min([np.linalg.norm(p-a_,axis=1) for a_ in CAM[:430:3,:3]],0)>2.; tufts('env_grass',gx[k_],gy[k_],(.20+.70*rs.rand(k_.sum())**2.2)*(1+.6*sm(-430,-405,gy[k_])),np.arange(7))
    m=len(MS[0]); o=scatter('env_mound_scrub',np.column_stack(MS)-[0,0,.05],rs.randint(0,ng,m),np.column_stack([rs.normal(0,.12,(m,2)),rs.uniform(0,6.28,m)]),.6+1.3*rs.rand(m)**1.8,[GR[k] for k in gk],c)
    m=int(5200*(.5+.5*q)); th=np.radians(rs.uniform(-102,-41,m)); rr_=rs.uniform(60,132,m); gx=BACK[0]+rr_*np.sin(th); gy=BACK[1]+rr_*np.cos(th); k_=fbm(gx/9.,gy/9.,3,241)>rs.uniform(-.45,.2,m); tufts('env_backbush',gx[k_],gy[k_],.8+2.1*rs.rand(k_.sum())**1.7,np.arange(ng))
    m=int(5200*(.4+.6*q)); gx=rs.uniform(-55,110,m); gy=rs.uniform(-425,-318,m); no=fbm(gx/8.,gy/8.,4,197); k_=(no>rs.uniform(-.25,.35,m))&(lanes(gx,gy)>1.)&(np.min([np.hypot(gx-a_,gy-b_) for a_,b_,_ in CAM[:430:4,:3]],0)>5.5); tufts('env_ridge_scrub',gx[k_],gy[k_],.6+.9*rs.rand(k_.sum())**2,np.arange(ng))
    m=int(90000*(.4+.6*q)); gx=rs.uniform(-150,190,m); gy=rs.uniform(-300,330,m); no=fbm(gx/14.,gy/14.,4,93); ln=lanes(gx,gy); k_=(no>rs.uniform(-.45,.35,m))&(ln>-1.5+4*rs.rand(m)); tufts('env_scrub',gx[k_],gy[k_],(.5+1.5*rs.rand(k_.sum())**2.2)*(1+.25*sm(-100,200,gy[k_])),np.arange(ng)); k_=(ln<2.5)&(rs.rand(m)<.55+.7*no); tufts('env_lanegrass',gx[k_],gy[k_],.18+.42*rs.rand(k_.sum())**2,np.arange(ng-4))
    m=int(26000*(.4+.6*q)); gx=rs.uniform(-130,180,m); gy=rs.uniform(-300,260,m); g_=height(gx,gy); sz=.22/rs.rand(m)**.55; sz=np.minimum(sz,3.2); k_=((lanes(gx,gy)>-2)|(sz<.7))&~((gy>30)&(lanes(gx,gy)<1.5))&(marsh(gx,gy)<.3); scatter('env_valley_stones',np.column_stack([gx,gy,g_-.2*sz])[k_],rs.randint(0,len(S_),k_.sum()),rs.uniform(-.5,.5,(k_.sum(),3))*[1,1,12],sz[k_],[R[k] for k in S_],c)
    for i,((a_,b_,c_,d_),zp) in enumerate(zip(PONDS,_pondz())): t_=np.linspace(0,6.2832,49)[:-1]; W_=np.concatenate([[[a_,b_,zp-.30]],np.stack([a_+1.25*c_*np.cos(t_),b_+1.25*d_*np.sin(t_),0*t_+zp-.30],1)]); mk_mesh('env_water_%d'%i,W_,np.array([[0,k+1,(k+1)%48+1] for k in range(48)]),c).data.materials.append(O['water']); bpy.data.objects['env_water_%d'%i].parent=SINK['_oldfar'] if isfar(a_,b_) else None
    DB=_append('env_debris.blend'); dk=sorted(DB)
    for k in dk: DB[k].data.materials.clear(); DB[k].data.materials.append(O['deb_'+k[7:-2]]); DB[k].data.polygons.foreach_set('material_index',np.zeros(len(DB[k].data.polygons),np.int32))
    def strew(name,x,y,sz,objs,kinds,tilt=.25,sink=.12): m=len(x); m and scatter(name,np.column_stack([x,y,height(x,y)-sink*sz*.3]),rs.choice(kinds,m),np.column_stack([rs.normal(0,tilt,(m,2)),rs.uniform(0,6.28,m)]),sz,objs,c)
    def near(m,rmax,p_=.8,f1=430):                                     # points around the lens path, only those some frame sees
        fi=rs.randint(0,f1,m); a=rs.uniform(-1.15,1.15,m)+CAM[fi,3]; rr_=1.6+rmax*rs.rand(m)**(1/p_); x,y=CAM[fi,0]+rr_*np.sin(a),CAM[fi,1]+rr_*np.cos(a); z=height(x,y); P_=np.column_stack([x,y,z]); k=np.min([np.linalg.norm(P_-a_,axis=1) for a_ in CAM[:f1:3,:3]],0)>1.2; return x[k],y[k]
    big_=[i for i,k in enumerate(dk) if 'trunk' in k or 'stump' in k or 'root' in k]; sml=[i for i,k in enumerate(dk) if i not in big_]; DO=[DB[k] for k in dk]; qq=.4+.6*q
    x,y=near(int(26000*qq),26,.9); strew('env_pebbles',x,y,np.minimum(.022/rs.rand(len(x))**.6,.30),[R[k] for k in S_],np.arange(len(S_)),1.5,.2)
    x,y=near(int(9000*qq),24); strew('env_twigs',x,y,rs.uniform(.12,.75,len(x)),DO,sml,.12,.02)
    x,y=near(140,40); strew('env_deadwood',x,y,rs.uniform(.9,2.6,len(x)),DO,big_,.10,.25)
    lx=np.array([(-.5,0,.02),(0,-.17,.10),(.5,0,-.02),(0,.17,.13)]); x,y=near(int(70000*qq),20); no=fbm(x/3.,y/3.,3,97); k_=no>rs.uniform(-.2,.4,len(x)); x,y=x[k_],y[k_]; m=len(x)     # dry leaves: one mesh, not instances
    a=rs.uniform(0,6.28,m); sz=rs.uniform(.035,.10,m); ti=rs.normal(0,.35,(m,2)); lv=lx[None]*sz[:,None,None]; lv=np.stack([lv[...,0]*np.cos(a)[:,None]-lv[...,1]*np.sin(a)[:,None],lv[...,0]*np.sin(a)[:,None]+lv[...,1]*np.cos(a)[:,None],lv[...,2]],-1); lv[...,2]+=lv[...,0]*ti[:,:1]+lv[...,1]*ti[:,1:]+.012; lv+=np.stack([x,y,height(x,y)],1)[:,None]; q0=np.arange(m)[:,None]*4; lf=mk_mesh('env_dryleaves',lv.reshape(-1,3),np.concatenate([q0+[0,1,2],q0+[0,2,3]]),c); lf.data.materials.append(O['deadleaf'])
    m=int(1500*qq); x=rs.uniform(-210,210,m); y=rs.uniform(-300,330,m); strew('env_valley_wood',x,y,rs.uniform(1.2,4.8,m),DO,big_,.08,.25)
    W=[]                                                              # wreckage of the battle along the columns and round the fires
    fsx=np.array(FS)[:,:2] if FS else np.array([[25.,-150.]])
    def field(m,sd): j=rs.randint(0,len(fsx),m); a=rs.rand(m)<.5; x=np.where(a,fsx[j,0]+rs.normal(0,6,m),rs.uniform(-95,130,m)); y=np.where(a,fsx[j,1]+rs.normal(0,6,m),rs.uniform(-300,240,m)); k=(lanes(x,y)>sd)&(np.hypot(x,y)>30)&(np.min([np.hypot(x-a_,y-b_) for a_,b_,_ in CAM[::6,:3]],0)>5); return x[k],y[k]
    x,y=field(110,1.5); strew('env_carts',x,y,rs.uniform(1.0,1.35,len(x))*np.where(y<-330,.5,1.),[TL['temple_cart']],[0],.09,.1)
    x,y=field(150,-.5); strew('env_wheels',x,y,rs.uniform(.9,1.2,len(x)),[TL['temple_wheel']],[0],.35,.1)
    x,y=field(1500,-1.); strew('env_spears',x,y,rs.uniform(.9,1.2,len(x)),[TL['temple_spear']],[0],.55,.2)
    x,y=field(700,-1.); strew('env_shields',x,y,rs.uniform(.9,1.3,len(x)),[TL['temple_shield']],[0],.4,.0)
    m=int(46000*qq); x=rs.uniform(-70,115,m); y=rs.uniform(-60,640,m); k_=(np.maximum(marsh(x,y),(lanes(x,y)<3)*.8)>rs.rand(m)*1.1)&(fbm(x/9.,y/9.,3,191)>rs.uniform(-.35,.3,m)); x,y=x[k_],y[k_]; tufts('env_reeds',x,y,.55+1.1*rs.rand(len(x))**2,np.arange(ng))
    newfar(c,O,TR,R,DB,GR,q)
    # ---- back-rim: warm sky glow behind the ridge, linked to this environment only
    import bpy as _b; from mathutils import Matrix as Mx
    disp=np.interp(np.arange(NF)+1,[1,682,691,700,709,715,720],[1,1,.87,.68,.44,.30,.18]); 
    def rim(nm,col,az,el,e,ang,objs,f0=180,f1=320):
        L_=_b.data.lights.new(nm,'SUN'); L_.color=col; L_.angle=ang; o_=_b.data.objects.new(nm,L_); c.objects.link(o_); d=nrm(v(math.sin(az)*math.cos(el),math.cos(az)*math.cos(el),math.sin(el))); x1=nrm(np.cross(v(0,0,1),d)); o_.rotation_mode='QUATERNION'; o_.rotation_quaternion=Mx(np.stack([x1,np.cross(d,x1),d],1)).to_quaternion(); bake(L_,'energy',e*disp**2.2*sm(f0,f1,np.arange(NF)),'LIGHT'); rc_=_b.data.collections.new(nm+'_on'); [rc_.objects.link(o) for o in objs]; o_.light_linking.receiver_collection=rc_
    MO=[o for o in c.objects if o.type=='MESH']; rock_=lambda o:o.name.startswith(('env_dome','env_knob','env_block','env_cliff','env_heap','env_face','env_strata')); Rk=[o for o in MO if rock_(o) and o.parent!=far and o.location.x>20]; Rr=[o for o in MO if o.name.startswith(('env_forest_R','new_','env_rcrag'))]; rim('ENV_RIM_RR',(1.,.45,.12),-.62,.10,5.5,.04,Rk); Lf=[o for o in MO if o.name.startswith(('env_forest_L','env_cragtrees','env_temple','env_pennants','env_scrub','env_ridge_scrub','env_reeds')) or (rock_(o) and o.parent!=far and o.location.x<=20)]
    rim('ENV_RIM_L',(1.,.52,.13),.42,.24,RIM,.05,Lf); rim('ENV_RIM_R',(1.,.58,.16),-.38,.24,RIM,.05,Rr); Fr=[o for o in MO if (o.parent==far and 'trees' not in o.name) or o.name.startswith('env_temple')]; rim('ENV_KEY_TEMPLE',(1.,.55,.18),1.75,.22,.55,.06,[o for o in MO if o.name.startswith('env_temple')]); rim('ENV_RIM_ROCK',(1.,.46,.09),.60,.16,16.,.03,Fr,95,150)
    print('env trees',len(pts),'rocks',len(rk),'temples',len(tp),'slabs',nsl,flush=True); return pts
if __name__=='__main__' and '--' in sys.argv and sys.argv[sys.argv.index('--')+1]=='lib': globals()['lib_'+sys.argv[sys.argv.index('--')+2]]()
def build(M,c,q=1.):
    r_=_build(M,c,q); earlyhill(c); return r_
def earlyhill(c):
    """340-500: the clip's crag stands further right than the solved camera puts ours, and two domes hid the giant's foot. Final place from 500 on."""
    import bpy; f=np.arange(1,NF+2)
    def smooth(K,V): a=np.interp(f,K,V); k=np.hanning(27); k/=k.sum(); return np.convolve(np.pad(a,13,mode='edge'),k,'valid')
    for tag,ob,X,Z in (('_crag',[o for o in c.objects if o.name.startswith(('env_rcrag','new_rcrag'))],smooth([345,355,372,400,440,480,498],[112,97,74,38,11,6,0]),smooth([350,372,400,440],[-8,-7,-6,0])),('_dome',[o for o in c.objects if o.name in('env_dome_210','env_dome_214')],0*f,smooth([372,402],[-11.5,0]))):
        e_=bpy.data.objects.new('env_early'+tag,None); c.objects.link(e_); bake(e_,'location',np.stack([X,0*f,Z],1))
        for o in ob:
            if o.parent is None: o.parent=e_
        print('early hill',tag,len(ob),[o.name for o in ob if o.parent!=e_],flush=True)
