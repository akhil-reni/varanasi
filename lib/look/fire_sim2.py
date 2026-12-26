"""Mantaflow burning line, long in X. args: seed frames cachedir res"""
import bpy,sys,os,random,time
sd,N,root,res=sys.argv[sys.argv.index('--')+1:]; sd=int(sd); N=int(N); os.makedirs(root,exist_ok=True); random.seed(sd)
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; sc.render.fps=24; sc.frame_end=N; X,Y,H=8.,2.2,4.
bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,H/2)); d=bpy.context.object; d.scale=(X,Y,H); bpy.ops.object.transform_apply(scale=True); m=d.modifiers.new('f','FLUID'); m.fluid_type='DOMAIN'; s=m.domain_settings
s.domain_type='GAS'; s.resolution_max=int(res); s.cache_directory=root; s.cache_type='ALL'; s.cache_frame_start=1; s.cache_frame_end=N; s.cache_data_format='OPENVDB'
s.vorticity=float(os.environ.get("VO",".06")); s.alpha=.5; s.beta=float(os.environ.get("BE","6")); s.use_dissolve_smoke=True; s.dissolve_speed=50; s.use_adaptive_domain=False; s.use_noise=False; s.use_adaptive_timesteps=True; s.cfl_condition=1.5; s.timesteps_max=8; s.timesteps_min=3
for b in ('front','back','left','right','top'): setattr(s,f'use_collision_border_{b}',False)
s.burning_rate=float(os.environ.get("BR",".3")); s.flame_smoke=.8; s.flame_vorticity=float(os.environ.get("FV",".15")); s.flame_max_temp=2.8; s.flame_ignition=1.3
x=-3.3
while x<3.3:
    r=random.uniform(.10,.27); big=random.random()<.35
    if random.random()<.06: x+=random.uniform(.2,.5)      # gaps
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16,ring_count=8,radius=r,location=(x,random.uniform(-.75,.75),random.uniform(.04,.22))); o=bpy.context.object; o.scale=(1.3,.8,.5); fm=o.modifiers.new('f','FLUID'); fm.fluid_type='FLOW'; q=fm.flow_settings; q.flow_type='FIRE'; q.flow_behavior='INFLOW'; q.density=.6; q.temperature=1.5; q.surface_distance=.6; q.use_initial_velocity=True; q.velocity_coord[2]=.9
    t=bpy.data.textures.new('t','CLOUDS'); t.noise_scale=.3; q.use_texture=True; q.noise_texture=t; q.texture_size=.7; b0=random.uniform(.9,1.5) if big else random.uniform(.35,.8)
    for f in range(1,N,7): q.texture_offset=random.uniform(0,30); q.keyframe_insert('texture_offset',frame=f); q.fuel_amount=b0*random.uniform(.5,1.35); q.keyframe_insert('fuel_amount',frame=f)
    x+=r*random.uniform(.55,1.5)
bpy.ops.object.effector_add(type='WIND',location=(-4,0,2),rotation=(0,1.5708,0)); bpy.context.object.field.strength=.25
bpy.ops.object.effector_add(type='TURBULENCE',location=(0,0,1)); w=bpy.context.object; w.field.strength=float(os.environ.get("TU",".8")); w.field.size=1.2; w.field.flow=.0; w.location=(0,0,0); w.keyframe_insert("location",frame=1); w.location=(5,3,N*.11); w.keyframe_insert("location",frame=N); [setattr(k,"interpolation","LINEAR") for fc in (w.animation_data.action.layers[0].strips[0].channelbags[0].fcurves) for k in fc.keyframe_points]
bpy.context.view_layer.objects.active=d; d.select_set(True); t0=time.time(); bpy.ops.fluid.bake_all(); fs=[os.path.join(a,b) for a,_,c in os.walk(root) for b in c if b.endswith('.vdb')]; print('baked',len(fs),sum(map(os.path.getsize,fs))/1e6,'MB',time.time()-t0,sorted(fs)[:1])
