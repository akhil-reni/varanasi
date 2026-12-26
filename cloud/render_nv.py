"""blender -b x.blend -P render3.py -- prefix frames pct spp thresh [exr]"""
import bpy,sys,time,os; A=sys.argv[sys.argv.index('--')+1:]; sc=bpy.context.scene; out,fr,pct,spp,th=A[0],A[1],int(A[2]),int(A[3]),float(A[4])
if ':' in fr: a,b,s=map(int,fr.split(':')); fr=list(range(a,b+1,s))
else: fr=[int(x) for x in fr.split(',')]
p=bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type=os.environ.get('DEV','OPTIX'); p.get_devices()
for d in p.devices: d.use=d.type==p.compute_device_type
sc.render.engine='CYCLES'; c=sc.cycles; c.device='GPU'; c.samples=spp; c.use_adaptive_sampling=True; c.adaptive_threshold=th; c.use_denoising=True; c.denoiser='OPENIMAGEDENOISE'; c.denoising_input_passes='RGB_ALBEDO_NORMAL'; c.denoising_use_gpu=True; c.max_bounces=3; c.diffuse_bounces=1; c.glossy_bounces=1; c.transmission_bounces=2; c.transparent_max_bounces=96; c.caustics_reflective=c.caustics_refractive=False; c.sample_clamp_indirect=3.; c.sample_clamp_direct=30.; c.use_auto_tile=False
sc.render.resolution_percentage=pct; sc.render.use_persistent_data=True; sc.view_settings.view_transform='Standard'; sc.view_settings.look='None'; sc.render.hair_type='STRIP'
im=sc.render.image_settings; im.file_format='OPEN_EXR'; im.color_depth='16'; im.exr_codec='DWAA'; im.color_mode='RGB'
for m_ in bpy.data.materials: m_.cycles.emission_sampling='NONE'
sc.render.use_motion_blur=os.environ.get('MB','1')=='1'
if os.environ.get('VEC')=='1':                   # sharp frame + motion vectors and depth; v3/vblur.py adds the blur afterwards (3x faster)
    sc.render.use_motion_blur=False; vl=sc.view_layers[0]; vl.use_pass_vector=True; vl.use_pass_z=True
    if hasattr(im,'media_type'): im.media_type='MULTI_LAYER_IMAGE'
    im.file_format='OPEN_EXR_MULTILAYER'; im.color_depth='32' if os.environ.get('D32') else '16'; im.exr_codec='ZIP'
for f in fr:
    fp=f'{out}{f:04d}.exr'
    if os.path.exists(fp) and os.path.getsize(fp)>5000 and os.environ.get('SKIP','1')=='1': continue
    sc.frame_set(f); sc.render.filepath=fp; t=time.time(); bpy.ops.render.render(write_still=True); print(f'FRAME {f} {time.time()-t:.1f}s',flush=True)
