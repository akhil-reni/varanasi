"""Kumbhakarna carrying the stone, standing foot planted (caches lib/kumbha3_*, solved by lib/k3_plant.py + lib/k3_bake.py; unit transform lib/kumbha3_unit.npz, shared with the ground piece in env.py).
 build(M,coll,q). Rest body lib/kumbha_body.py, hands on the stone lib/kumbha_grip.py, lift pose lib/kumbha_lift.py, cloth lib/kumbha_cloth.py; all shapes are baked to lib/kumbha2_* by
python3 lib/kumbha_bake.py (chain: blender python lib/kumbha_slab.py; kumbha_grip.py out.png; kumbha_lift.py fit; kumbha_bake.py). Cached frames 325..720."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import sys,os; sys.path[:0]=[(LANKA+'/v3'),(LANKA+'/v2'),(LANKA+'/src'),(LANKA+'/lib')]
import numpy as np,math; from mh import *; from core import *; from core import bake as bake_
import skin3_v2 as skin3, vhead_v2 as vhead; from kumbha_kit import cached,cached_mesh,split
LIB=(LANKA+'/lib/'); BASE=LIB+'kumbha3_'; UNIT=os.environ.get('KUMBHA_UNIT',LIB+'kumbha3_unit.npz'); F0,F1=325,720; SC=float(np.load(LIB+'kumbha_grip.npz')['SC'])
# KUMBHA_UNIT=.../kumbha3_unit_static.npz gives the fixed foothold (version B)
NS,NP=24000,10                                                                   # most strands on the head (hair + beard + brows) and points per strand
def light(fn,ns,wide=1.,shape=None):
    """run a skin3 groom call with a hard budget: thin the strands at random, resample every strand to NP points, thicker strands keep the coverage"""
    o=skin3._curves
    def g(name,parts,*a,**k):
        n=sum(len(p['Q']) for p in parts); f=min(1.,ns/max(n,1)); rs=np.random.RandomState(3); out=[]; w=wide*min(2.6,f**-.42)
        for p in parts:
            m=len(p['Q']); i=np.nonzero(rs.rand(m)<f)[0]; j=np.unique(np.round(np.linspace(0,p['Q'].shape[1]-1,NP)).astype(int)); rd=np.asarray(p['r']); rd=np.broadcast_to(rd,(m,p['Q'].shape[1]))[i][:,j]*w
            q_=p['Q'][i][:,j]
            if shape is not None and len(i): q_=shape(q_,np.asarray(p['rnd'])[i],np.asarray(p['clr'])[i])
            if len(i): out.append({**{k_:np.asarray(p[k_])[i] for k_ in('T','a','b','rnd','clr')},'Q':q_,'r':rd})
        return o(name,out,*a,**k)
    skin3._curves=g
    try: return fn()
    finally: skin3._curves=o
FURN=9000
def human():
    from k3_body import body
    return body()
def veil(m,look):
    """sun glare in front of a far backlit figure: amber, thicker toward the feet (camera rays only)"""
    from mats import N; from gn import S; t=m.node_tree; o=next(x for x in t.nodes if x.type=='OUTPUT_MATERIAL'); src=o.inputs[0].links[0].from_socket; n=N.__new__(N); n.t=t
    ge=n.n('NewGeometry',out='Position'); d=n.vm('SCALE',n.n('NewGeometry',out='Incoming'),scale=-1.); c,a,e,az=look.base(n,d); z=n.sep(ge)[2]; D=n.n('CameraData',out='View Distance'); f=(n.mr(z,28.,95.,.40,.03)+n.mr(a,1.5,7.,.30,0.))*n.mr(D,150.,420.)*n.n('LightPath',out='Is Camera Ray')
    em=n.n('Emission',{0:n.vm('MULTIPLY',c,(.80,.55,.20)),1:look.dimv(n)*.9}); mx=n.n('MixShader',{0:f.clamp()}); t.links.new(src,mx.n.inputs[1]); t.links.new(em.k,mx.n.inputs[2]); t.links.new(mx.k,o.inputs[0])
def eye(look,g,haze):
    """dark brown iris, dull bloodshot white; little mirror shine so nothing reads as bands from afar"""
    from mats import mat
    m,n=mat('kk_eye2'); t=n.attr('th','Fac')+0.; p=n.n('TexCoord',out='Object'); iris=n.mix(n.mr(t,.12,.29),(.050,.017,.006),(.014,.005,.002)); c=n.mix(n.mr(t,.10,.12),(.0015,.001,.001),iris); wh=n.mix(n.mr(t,.36,.85),(.27,.20,.14),(.26,.085,.055)); wh=n.mix(n.mr(n.noise(p,1.6,5,.7),.55,.75)*.5,wh,(.24,.045,.03)); c=n.mix(n.mr(t,.30,.325),c,wh); n.out(n.pbsdf(c,.55,None,Specular_IOR_Level=.2,Coat_Weight=.30,Coat_Roughness=.12)); look.wrap(m,g,haze); return m
def materials(M,haze=1.):
    import bpy,mats; from mats import mat,N; import look3 as look; g=bpy.data.node_groups['HAZE']; O={}
    m,n=mat('kk_cloth'); p=n.attr('rest','Vector'); a=n.noise(p,9.,6,.65); x,y,z=n.sep(p); st=n.noise(n.vm('MULTIPLY',p,(1.,1.,.15)),60.,5,.6); c=n.mix(n.mr(a,.3,.7),(.050,.018,.009),(.13,.052,.022)); c=n.mix(n.mr(st,.5,.75)*.5,c,(.018,.010,.007)); pr=n.pbsdf(c,.9,n.bump(st*.8+a*.5,.7,.35),Specular_IOR_Level=.15); tr=n.n('BsdfTranslucent',{'Color':c}); n.out(n.n('MixShader',{0:.18,1:pr,2:tr})); O['cloth']=m
    m2=m.copy(); m2.name='kk_sash'; O['sash']=m2
    for nd in m2.node_tree.nodes:
        if nd.type=='MIX' and nd.data_type=='RGBA':
            for i_ in nd.inputs:
                if i_.type=='RGBA' and not i_.is_linked: c_=i_.default_value; i_.default_value=(c_[0]*1.25,c_[1]*1.75,c_[2]*1.55,1.)
    m,n=mat('kk_slab'); tc=n.n('TexCoord',out='Object'); PH=(LANKA+'/assets/ph/worn_rock_natural_01/')
    def tex(fn,sc,cs): im=bpy.data.images.load(PH+fn,check_existing=True); im.colorspace_settings.name=cs; nd=n.n('TexImage',{'Vector':n.vm('SCALE',tc,scale=sc)},projection='BOX',projection_blend=.25); nd.n.image=im; return nd
    d1=tex('Diffuse.jpg',1/17.,'sRGB'); h1=n.sep(tex('Displacement.jpg',1/17.,'Non-Color'))[0]; h2=n.sep(tex('Displacement.jpg',1/5.3,'Non-Color'))[0]; a=n.noise(tc,.09,6,.65); pt=n.n('NewGeometry',out='Pointiness'); c=n.vm('MULTIPLY',d1,(.55,.42,.29)); c=n.mix(n.mr(a,.35,.68)*.65,c,(.030,.022,.015)); c=n.mix(n.mr(pt,.52,.60)*.5,c,(.26,.19,.11)); n.out(n.pbsdf(c,.88,n.bump(h1*1.+h2*.35,.8,.7),Specular_IOR_Level=.2)); O['slab']=m
    for k,m in O.items(): veil(m,look); look.wrap(m,g,haze)
    O['skin']=skin3.body_material(M,'kumbha',unit=SC,wet=.10,haze=haze,name='kk_skin2'); O['teeth']=vhead.teeth_material(M,haze); O['eye']=eye(look,g,haze); veil(O['skin'],look)
    return O
def rigid(o,M):
    """key an object whose mesh is in rest metres (h.V*SC) with a bone's world matrices"""
    R=M[:,:3,:3]/SC; o.rotation_mode='QUATERNION'; q=mat2quat(R)
    for i in range(1,len(q)):
        if q[i]@q[i-1]<0: q[i]*=-1
    bake_(o,'location',M[:,:3,3],f0=F0); bake_(o,'rotation_quaternion',q,f0=F0)
def build(M,coll,q=1.,haze=.5,hair=True):
    """adds K_* objects in world space, animated over frames F0..F1, hidden before. q: 0.15 preview .. 1 final"""
    import bpy; O=materials(M,haze); obs=[]; h=human(); S=skin3.subdiv(1); lv=0 if q<.3 else 1; V=S@h.V[:13380]; V=V+normals(V,S.F)*skin3.detail(h,'kumbha',S,grip=1.)[:,None]; PZ=np.load(BASE+'pose.npz'); W=PZ['W']; bi=h.bi
    b=mk_mesh('K_body',V*SC,S.F,coll); b.data.materials.append(O['skin']); skin3.attach(b,h,'kumbha',S); cached(b,BASE+'body.pc2',F0)
    if lv: s=b.modifiers.new('sub','SUBSURF'); s.levels=0; s.render_levels=lv
    e=vhead.add_eyes(h,coll,M,SC,'K_eyes'); rigid(e,W[:,bi['head']]); obs+=[b,e]
    TV,TF,ta=vhead.teeth(h); TF=np.asarray(TF)
    for nm,lo in(('K_teeth_up',0),('K_teeth_low',1)):
        k=ta['jaw'][TF[:,0]]==lo; ix,f=np.unique(TF[k],return_inverse=True); o=mk_mesh(nm,TV[ix]*SC,f.reshape(-1,4),coll,mat=O['teeth']); attr(o,'tooth',ta['tooth'][ix]); rigid(o,W[:,bi['jaw' if lo else 'head']]); obs.append(o)
    C=np.load(BASE+'cloth.npz')
    for nm,r,f,mt,th in(('pants','pr','pF','cloth',.0022),('sash','sr','sF','sash',.0030),('panel','lr','lF','cloth',.0018)):
        o=cached_mesh('K_'+nm,C[r]*SC if nm!='panel' else C[r],C[f],coll,[O[mt]],BASE+nm+'.pc2',F0,rest=C[r]*(1. if nm!='panel' else .2),levels=0); s=o.modifiers.new('thick','SOLIDIFY'); s.thickness=th*SC; s.offset=1.; s.use_rim=True; obs.append(o)
        if lv: s=o.modifiers.new('sub','SUBSURF'); s.levels=0; s.render_levels=1
    if hair:                                                                     # budget: about 25k strands of head hair and beard, no motion copies
        import k3_groom as KG; col_=KG.collider(h,np.load(BASE+'base.npy',mmap_mode='r'),W,SC,F0); r=light(lambda:skin3.hair(b,h,'kumbha',M,S=S,unit=SC,density=.14,coll=coll,hlen=2.,blen=1.3,wind=.35),int(NS*min(1.,.4+.6*q)),shape=lambda Q,a,c:KG.fall(Q,a,c,col_,h)); obs+=r
        for o in r: o.cycles.use_motion_blur=False; print('kumbha hair',o.name,len(o.data.curves),'strands',len(o.data.points),'points')
        pz=h.J['pelvis'][2]; z=h.V[:13380,2]; m=np.where((z<pz+.13)&(np.abs(h.V[:13380,0])<.36)&(z>h.J['l-knee'][2]),0.,1.)
        if FURN:
            f=light(lambda:skin3.fur(b,h,'kumbha',M,density=.05,coll=coll,S=S,unit=SC,mask=m,wind=.3,tier=('guard',)),int(FURN*q))
            if f: f.cycles.use_motion_blur=False; obs.append(f); print('kumbha fur',len(f.data.curves),'strands')
    D=np.load(LIB+('kumbha_slab_lo.npz' if q<.9 else 'kumbha_slab.npz')); sl=mk_mesh('K_slab',D['V'],[D['Q']],coll,mat=O['slab']); sl.rotation_mode='QUATERNION'; bake_(sl,'location',PZ['SP'],f0=F0); bake_(sl,'rotation_quaternion',mat2quat(PZ['SR']),f0=F0); obs.append(sl)
    # his own form light: warm bounce from the burning valley, only on him (light linking), dimmed with the scene
    from mathutils import Vector
    disp=np.interp(np.arange(NF)+1,[1,682,691,700,709,715,720],[1,1,.87,.68,.44,.30,.18])**2.2
    for nm,d_,col_,en in(('K_BOUNCE',v(-.55,-.60,-.35),(1.,.50,.16),1.15),('K_RIM',v(.80,.52,.45),(1.,.66,.26),2.6)):
        L=bpy.data.lights.new(nm,'SUN'); L.color=col_; L.angle=.35; bake_(L,'energy',en*disp,'LIGHT'); lo=bpy.data.objects.new(nm,L); coll.objects.link(lo); lo.rotation_mode='QUATERNION'; lo.rotation_quaternion=Vector(d_).to_track_quat('Z','Y'); lo.light_linking.receiver_collection=coll
    # he and his piece of ground are one unit: caches are in the space of that piece (sole at the origin), the empty carries both
    U_=np.load(UNIT); e_=bpy.data.objects.new('K_UNIT',None); coll.objects.link(e_); i_=int(F0-U_['frames'][0]); bake_(e_,'location',U_['F'][i_:],f0=F0); bake_(e_,'scale',np.repeat(U_['s'][i_:,None],3,1),f0=F0)
    for o in obs: o.parent=e_
    for o in obs: keyvis(o,(F0-1)/24,1e9)
    return obs
