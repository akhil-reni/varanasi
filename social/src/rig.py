"""Skeleton + clay pictures from the baked rigs of the film. blender -b -P rig.py -- who f0 f1 step"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import bpy,sys,os,math
R=(LANKA+'/'); 
for p in('src','v2','v3','lib','v3/film_src_b'): sys.path.insert(0,R+p)
import numpy as np, mh
who,f0,f1,st=sys.argv[sys.argv.index('--')+1:][:4]; f0,f1,st=int(f0),int(f1),int(st); L=R+'lib/'
pc=lambda n:(lambda h:np.memmap(L+n+'.pc2',np.float32,'r',offset=32).reshape(h,-1,3))(int(np.fromfile(L+n+'.pc2',np.int32,1,offset=28)[0]))
BF=np.load(L+'hanuman_open_rest.npz')['F']
sc=bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
if who=='hanuman':
    import hanuman_body as hb; h=hb.human() if hasattr(hb,'human') else mh.hanuman(); d=np.load(L+'hanuman_open_bones.npz'); M,SC=d['M'],float(d['SC']); S0=1
    P=[('hanuman_open_body',BF,(.72,.66,.60)),('hanuman_open_cloth',np.load(L+'hanuman_open_cloth.npz')['F'],(.62,.30,.20)),('hanuman_open_tail',np.load(L+'hanuman_open_tailmesh.npz')['F'],(.72,.66,.60)),('hanuman_open_mala',np.load(L+'hanuman_open_mala.npz')['F'],(.45,.25,.15)),('hanuman_open_thread',np.load(L+'hanuman_open_thread.npz')['F'],(.8,.6,.3))]
elif who=='kumbha':
    import kumbha as K; h=K.human(); d=np.load(L+'kumbha4_pose_pad.npz'); M,SC=d['W'],K.SC; S0=324; c=np.load(L+'kumbha4_cloth.npz')
    P=[('kumbha4_body',BF,(.72,.66,.60))]+[('kumbha4_'+k,c['f_'+k],col) for k,col in(('pants',(.45,.30,.22)),('sash',(.6,.25,.15)),('tunic',(.55,.42,.32)),('wraps',(.5,.38,.28)),('rags',(.45,.3,.22)))]; sl=np.load(L+'kumbha4_slab_lo.npz')
else:
    h=mh.ram(); d=np.load(L+'ram_pose.npz'); M,SC=d['B'],float(np.load(L+'ram_fit.npz')['SC']); S0=540; m=np.load(L+'ram_mesh.npz'); s=np.load(L+'ram_skin.npz')
    P=[('ram_fine',s['FF'],(.72,.66,.60)),('ram_dhoti',m['DF'],(.80,.74,.62)),('ram_sash',m['SF'],(.65,.18,.12)),('ram_gear',s['GF'],(.70,.48,.20))]
P=[(pc(n),F,c,n) for n,F,c in P]
bi=h.bi; H0=np.array([h.head0[n] for n in h.names]); face=('levator','oris','orbic','oculi','risor','special','tempor','tongue','breast','eye','jaw')
E=[(bi[mh.RIG[n]['parent']],bi[n]) for n in h.names if mh.RIG[n]['parent'] and not any(k in n for k in face)]
def joints(f): m=M[f-S0]; return (np.einsum('bij,bj->bi',m[:,:3,:3],H0)+m[:,:3,3])
b=P[0][0][f0-S0]; j=joints(f0); print('body box',b.min(0),b.max(0)); print('joint box',j.min(0),j.max(0),'SC',SC,'H',h.H)
if np.ptp(b,0)[2]>3*np.ptp(j,0)[2]: jn=joints; joints=lambda f:jn(f)*SC
elif who=='ram': pass
size=float(np.ptp(b,0).max())
def mk(name,V,F,col,smooth=True):
    me=bpy.data.meshes.new(name); me.from_pydata([],[],[]); F=np.asarray(F); me.vertices.add(len(V)); me.vertices.foreach_set('co',np.asarray(V,np.float32).ravel()); k=F.shape[1]; me.loops.add(F.size); me.loops.foreach_set('vertex_index',F.astype(np.int32).ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start',np.arange(0,F.size,k,dtype=np.int32)); me.update(calc_edges=True); me.polygons.foreach_set('use_smooth',np.full(len(F),smooth))
    o=bpy.data.objects.new(name,me); sc.collection.objects.link(o); o.color=(*col,1); return o
def setv(o,V): o.data.vertices.foreach_set('co',np.asarray(V,np.float32).ravel()); o.data.update()
def bones(J):
    VV=[];r0=size*.0085
    for a,c in E:
        p,q=J[a],J[c]; l=np.linalg.norm(q-p); ax=(q-p)/max(l,1e-6); u=np.cross(ax,(0,0,1) if abs(ax[2])<.9 else (1,0,0)); u/=np.linalg.norm(u); w=np.cross(ax,u); r=min(r0,max(l*.2,r0*.18)); m=p+ax*l*.18
        VV+=[p,m+u*r,m+w*r,m-u*r,m-w*r,q]
    big=[]
    for k,q in enumerate(J):
        r=r0*(.32 if any(t in h.names[k] for t in('finger','toe','metac')) else .75)
        if any(t in h.names[k] for t in face): r=0
        big+=[q+r*np.array(x) for x in((0,0,1),(1,0,0),(0,1,0),(-1,0,0),(0,-1,0),(0,0,-1))]
    return np.array(VV),np.array(big)
O8=np.array([(0,1,2),(0,2,3),(0,3,4),(0,4,1),(5,2,1),(5,3,2),(5,4,3),(5,1,4)])
obs=[mk(n,a[f0-S0],F,c) for a,F,c,n in P]; bv,sv=bones(joints(f0)); ob=mk('bones',bv,np.concatenate([O8[:,::-1]+6*i for i in range(len(E))]),(1.,.62,.10),False); os_=mk('joints',sv,np.concatenate([O8+6*i for i in range(len(h.names))]),(.15,.85,1.),True)
if who=='kumbha':
    from mathutils import Matrix; o=mk('slab',sl['V'],sl['Q'],(.45,.43,.42)); W=np.eye(4); W[:3,:3]=d['SR'][f0-S0]; W[:3,3]=d['SP'][f0-S0]; o.matrix_world=Matrix(W); obs.append(o)
cd=bpy.data.cameras.new('c'); cam=bpy.data.objects.new('c',cd); sc.collection.objects.link(cam); sc.camera=cam; cd.clip_start=size/500; cd.clip_end=size*100; from mathutils import Matrix,Vector
film=(who=='hanuman' and f1>f0)
if film:
    import importlib.util as iu; sp=iu.spec_from_file_location('c2',R+'v2/cam2_smooth.py'); c2=iu.module_from_spec(sp); sp.loader.exec_module(c2); cd.sensor_width=36; cd.lens=36*c2.FPX/960
def setcam(f):
    if film: o,r,fw,u=c2.axes((f-1)/24.)
    else:
        al=np.concatenate([a[f-S0] for a,*_ in P[:2]]+([ (sl['V']@d['SR'][f-S0].T+d['SP'][f-S0])] if who=='kumbha' else [])); mid=(al.min(0)+al.max(0))/2; az=math.radians({'hanuman':35,'kumbha':25,'ram':-60}[who] if len(sys.argv)<1 else float(os.environ.get('AZ',{'hanuman':35,'kumbha':25,'ram':-60}[who]))); fw=np.array([math.sin(az),math.cos(az),-.06]); fw/=np.linalg.norm(fw); r=np.cross(fw,(0,0,1)); r/=np.linalg.norm(r); u=np.cross(r,fw); cd.lens=80; q=al-mid; need=max(np.abs(q@u).max(),np.abs(q@r).max()*(sc.render.resolution_y/sc.render.resolution_x)); o=mid-fw*need*1.10*2*80/36*(sc.render.resolution_x/sc.render.resolution_y if sc.render.resolution_x>=sc.render.resolution_y else 1)
    m=np.eye(4); m[:3,0]=r; m[:3,1]=u; m[:3,2]=-fw; m[:3,3]=o; cam.matrix_world=Matrix(m)
r=sc.render; r.engine='BLENDER_WORKBENCH'; r.resolution_x,r.resolution_y=(1280,720) if film else (1200,1200); r.resolution_percentage=100; r.film_transparent=True; r.image_settings.file_format='PNG'; r.image_settings.color_mode='RGBA'; sc.display.render_aa='16'; s=sc.display.shading; s.light='STUDIO'; s.color_type='OBJECT'; s.show_cavity=True; s.cavity_type='BOTH'; s.show_shadows=True; s.shadow_intensity=.35; sc.view_settings.view_transform='Standard'
D=R+'cache3/rig/'
for f in range(f0,f1+1,st):
    for o,(a,*_) in zip(obs,P): setv(o,a[f-S0])
    bv,sv=bones(joints(f)); setv(ob,bv); setv(os_,sv); setcam(f)
    for tag,vis in(('clay',False),('bone',True)):
        for o in obs: o.hide_render=vis
        ob.hide_render=os_.hide_render=not vis; r.filepath=D+f'{who}_{tag}_{f:04d}.png'; bpy.ops.render.render(write_still=True)
print('DONE')
