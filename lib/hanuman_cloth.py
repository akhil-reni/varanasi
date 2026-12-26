"""tools/bl.py -P lib/hanuman_cloth.py : drapes the loincloth on the posed hips (human units), writes lib/hanuman_cloth.npz in metres"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/')+a for a in('v3','v2','src','lib')]
import bpy,numpy as np,time; from core import *
L=(LANKA+'/lib/hanuman_'); d=np.load(L+'cage.npz'); SC=float(np.load(L+'rest.npz')['SC']); bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; c0=d['V'].mean(0)
b=mk_mesh('B',d['B']-c0,d['BF']); m=b.modifiers.new('c','COLLISION'); b.collision.thickness_outer=.006; b.collision.cloth_friction=18
V=d['V']-c0; rs=np.random.RandomState(1); V=V+.0012*np.sin(V@rs.normal(size=(3,3))*60)
o=mk_mesh('C',V,d['F']); g=o.vertex_groups.new(name='pin'); p=d['pin']
for i in np.nonzero(p>.02)[0]: g.add([int(i)],float(min(p[i],1)),'REPLACE')
m=o.modifiers.new('cl','CLOTH'); s=m.settings; s.quality=10; s.mass=.35; s.tension_stiffness=s.compression_stiffness=25; s.shear_stiffness=6; s.bending_stiffness=1.6; s.vertex_group_mass='pin'; s.shrink_min=-.07; s.air_damping=2.5; m.collision_settings.collision_quality=3; m.collision_settings.distance_min=.004; m.collision_settings.use_self_collision=True; m.collision_settings.self_distance_min=.003; m.point_cache.frame_end=70; sc.frame_end=70
f=o; t=time.time()
for k in range(1,56): sc.frame_set(k)
e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data; X=np.empty(len(e.vertices)*3,np.float32); e.vertices.foreach_get('co',X); X=X.reshape(-1,3)+c0; print('sim %.0fs'%(time.time()-t),'moved',np.abs(X-d['V']).max())
np.savez(L+'cloth.npz',V=(X*SC).astype(np.float32),F=d['F'],free=np.where(np.arange(len(p))<int(d['nwrap']),.12,1.).astype(np.float32)*np.clip(1-p,0,1).astype(np.float32))
