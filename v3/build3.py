"""assemble. tools/bl.py --heavy -P v3/build3.py -- quality out.blend [parts=env,fx,props,hanuman,kumbha,ram,crowd] 
A missing or failing part is reported at the end (exit code 3), never silently dropped."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys,time,traceback,math; sys.path[:0]=[(LANKA+'/v3'),(LANKA+'/v2'),(LANKA+'/src')]
import bpy,numpy as np,importlib
A=sys.argv[sys.argv.index('--')+1:]; q=float(A[0]); out=A[1]; parts=next((a[6:] for a in A if a.startswith('parts=')),'env,fx3,hanuman,kumbha,ram,crowd3').split(',')
qs={x[2:].split(':')[0]:float(x.split(':')[1]) for x in A if x.startswith('q.')}      # q.env:.5 sets the quality of one part
t0=time.time(); log=lambda *a:print('[%.0fs]'%(time.time()-t0),*a,flush=True)
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; sc.render.fps=24; sc.frame_start,sc.frame_end=1,720; sc.render.resolution_x,sc.render.resolution_y=1280,720
from core import *
if 'cam=smooth' in A:                          # smoothed camera takes the place of cam2 for every module
    import importlib.util as _iu; _sp=_iu.spec_from_file_location('cam2',(LANKA+'/v2/cam2_smooth.py')); _m=_iu.module_from_spec(_sp); sys.modules['cam2']=_m; _sp.loader.exec_module(_m)
from cam2 import *; log('CAMERA',sys.modules['cam2'].__file__)
for x in A:                                    # path=DIR: modules in DIR replace the ones in v3; mod.hanuman=hanuman_open uses another module for a part
    if x.startswith('path='): sys.path.insert(0,x[5:])
import importlib.util,glob,os
PD=next((x[5:] for x in A if x.startswith('path=')),None)
if PD:                                         # load them by file, before anything else can change the search order
    names=[os.path.basename(f)[:-3] for f in glob.glob(PD+'/*.py')]
    for n_ in sorted(names,key=lambda n:['look3','fx3'].index(n) if n in('look3','fx3') else 9):
        if n_ in('post3','test_look'): continue
        sp=importlib.util.spec_from_file_location(n_,PD+'/%s.py'%n_); m_=importlib.util.module_from_spec(sp); sys.modules[n_]=m_; sp.loader.exec_module(m_)
mods=dict(x[4:].split('=') for x in A if x.startswith('mod.'))
import look3 as look
import vhead_v2,skin3_v2; sys.modules['vhead']=vhead_v2; sys.modules['skin3']=skin3_v2      # every part gets the approved, frozen skin and heads, whatever name it imports
M=look.materials(); look.world(sc)
cd=bpy.data.cameras.new('CAM'); ca=bpy.data.objects.new('CAM',cd); coll('Camera').objects.link(ca); sc.camera=ca; cd.sensor_width=36; cd.lens=36*FPX/960; cd.clip_start=.1; cd.clip_end=20000
bake(ca,'location',CAM[:,:3]); bake(ca,'rotation_euler',np.stack([math.pi/2+CAM[:,4],0*T,-CAM[:,3]],1)); bad=[]
for p in parts:
    n0=len(bpy.data.objects)
    try: importlib.import_module(mods.get(p,p)).build(M,coll(p.upper()),qs.get(p,q)); log(p,sys.modules[mods.get(p,p)].__file__.split('lanka/')[-1],'q',qs.get(p,q),len(bpy.data.objects)-n0,'objects')
    except Exception: traceback.print_exc(); bad.append(p); log('FAILED',p)
if PD:
    for n_ in names:
        if n_ in sys.modules: log('MODULE',n_,sys.modules[n_].__file__); assert sys.modules[n_].__file__.startswith(PD),'wrong file used for '+n_
look.key(sc); sc.render.use_motion_blur=True; sc.render.motion_blur_shutter=.5
for lib in bpy.data.libraries: log('library',lib.filepath)
bpy.ops.wm.save_as_mainfile(filepath=out,compress=False); log('saved',out,'failed parts:',bad or 'none'); sys.exit(3 if bad else 0)
