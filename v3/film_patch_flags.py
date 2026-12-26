"""Changes only the two tall flags on the right (PENNANT_15, PENNANT_16; in view about 322-380) in the finished scene:
the cloth hangs down from the pole all the time and only moves in the wind, translucent with darker folds, 55 px (of 1280) further right;
olive-gold at first, turning red over 354-370; the emblem comes in softly from 362 and stays weak. The flags leave the picture on the right; from 383 on both are switched off and the scene is exactly the old one.
use: blender -b scene.blend -P film_patch_flags.py -P render_nv.py -- ...      (needs nothing but Blender; saves nothing)"""
import bpy,math,numpy as np
from mathutils import Vector
PX=55.; OPACITY=.84; END=382
F=np.arange(1,721); ez=lambda a,b:(lambda u:u*u*u*(u*(6*u-15)+10))(np.clip((F-a)/(b-a),0.,1.))
HANG=np.ones(720); WARM=.55+.45*ez(344,362); RED=ez(354,370); EMBLEM=.42*ez(362,374)
def key(tree,node,vals):
    tree.nodes[node].outputs[0].default_value=float(vals[0]); p='nodes["%s"].outputs[0].default_value'%node; tree.nodes[node].outputs[0].keyframe_insert('default_value',frame=1)
    fc=curves(tree,p)[0]; fill(fc,vals)
def curves(idb,path):
    a=idb.animation_data; act=a.action; out=[]
    for lay in act.layers:
        for st in lay.strips:
            for bag in st.channelbags:
                if a.action_slot is None or bag.slot_handle==a.action_slot.handle: out+=[f for f in bag.fcurves if f.data_path==path]
    assert out,(idb.name,path); return sorted(out,key=lambda f:f.array_index)
def fill(fc,vals):
    fc.keyframe_points.clear(); fc.keyframe_points.add(len(vals)); co=np.empty(2*len(vals)); co[0::2]=F; co[1::2]=vals; fc.keyframe_points.foreach_set('co',co)
    for k in fc.keyframe_points: k.interpolation='LINEAR'
    fc.update()
def droop():
    """hoist stays on the pole and gets longer, the fly sinks and swings in; folds run from the pole top downwards"""
    g=bpy.data.node_groups.new('FLAG_HANG','GeometryNodeTree'); g.interface.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry'); N=g.nodes; L=g.links.new; i=N.new('NodeGroupInput'); o=N.new('NodeGroupOutput'); h=N.new('ShaderNodeValue'); h.name='HANG'; h=h.outputs[0]
    def m(op,*a):
        n=N.new('ShaderNodeMath'); n.operation=op
        for s,x in zip(n.inputs,a): L(x,s) if hasattr(x,'links') else setattr(s,'default_value',x)
        return n.outputs[0]
    p=N.new('GeometryNodeInputPosition'); s=N.new('ShaderNodeSeparateXYZ'); L(p.outputs[0],s.inputs[0]); x,y,z=s.outputs; u=m('MAXIMUM',m('MULTIPLY',x,-1.),0.); t=N.new('GeometryNodeInputSceneTime').outputs['Seconds']
    top=m('SUBTRACT',6.80,z); wave=m('SINE',m('ADD',m('ADD',m('MULTIPLY',u,3.1),m('MULTIPLY',top,2.2)),m('MULTIPLY',t,2.4)))
    X=m('MULTIPLY',x,m('SUBTRACT',1.,m('MULTIPLY',h,.16))); Y=m('ADD',m('MULTIPLY',y,m('SUBTRACT',1.,m('MULTIPLY',h,.35))),m('MULTIPLY',m('MULTIPLY',wave,.13),m('MULTIPLY',h,m('MINIMUM',u,1.))))
    Z=m('SUBTRACT',m('SUBTRACT',z,m('MULTIPLY',m('MULTIPLY',top,.42),h)),m('MULTIPLY',h,m('ADD',m('MULTIPLY',u,.56),m('MULTIPLY',m('MULTIPLY',u,m('ADD',wave,1.)),.05))))
    c=N.new('ShaderNodeCombineXYZ'); [L(a,b) for a,b in zip((X,Y,Z),c.inputs)]; sp=N.new('GeometryNodeSetPosition'); L(i.outputs[0],sp.inputs['Geometry']); L(c.outputs[0],sp.inputs['Position']); L(sp.outputs[0],o.inputs[0]); key(g,'HANG',HANG); return g
def look(mat):
    """the new cloth in front of the haze group; the old shader stays in the file unused"""
    t=mat.node_tree; N=t.nodes; L=t.links.new
    hz=next(n for n in N if n.type=='GROUP' and n.inputs and n.inputs[0].links and n.inputs[0].links[0].from_socket.type=='SHADER'); old=hz.inputs[0].links[0].from_socket
    al=next(n for n in N if n.type=='MIX_SHADER' and n.inputs[1].links and n.inputs[1].links[0].from_node.type=='BSDF_TRANSPARENT'); f=al.inputs[0].links[0].from_socket if al.inputs[0].links else None
    if f is not None and f.node.type=='MATH' and f.node.operation=='MULTIPLY' and f.node.inputs[0].links: f=f.node.inputs[0].links[0].from_socket          # cut-outs and frayed edges, without the old thinning
    def m(op,*a):
        n=N.new('ShaderNodeMath'); n.operation=op
        for s,x in zip(n.inputs,a): L(x,s) if hasattr(x,'links') else setattr(s,'default_value',x)
        return n.outputs[0]
    def mix(fac,a,b):
        n=N.new('ShaderNodeMix'); n.data_type='RGBA'; L(fac,n.inputs[0]) if hasattr(fac,'links') else setattr(n.inputs[0],'default_value',fac)
        for s,x in((n.inputs[6],a),(n.inputs[7],b)): L(x,s) if hasattr(x,'links') else setattr(s,'default_value',(*x,1.))
        return n.outputs[2]
    for nm in('WARM','RED','EMBLEM'): N.new('ShaderNodeValue').name=nm
    at=N.new('ShaderNodeAttribute'); at.attribute_name='fuv'; s=N.new('ShaderNodeSeparateXYZ'); L(at.outputs['Vector'],s.inputs[0]); X,Y=s.outputs[0],s.outputs[1]
    nz=N.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value=1.7; nz.inputs['Detail'].default_value=3.; L(at.outputs['Vector'],nz.inputs['Vector']); nz=nz.outputs[0]
    fold=m('MULTIPLY_ADD',m('SINE',m('ADD',m('ADD',m('MULTIPLY',X,4.2),m('MULTIPLY',Y,5.5)),m('MULTIPLY',nz,7.))),.5,.5); lw=N.new('ShaderNodeLayerWeight'); lw.inputs[0].default_value=.45; edge=m('POWER',m('DIVIDE',m('ABSOLUTE',Y),m('MAXIMUM',m('MULTIPLY',m('SUBTRACT',1.,m('MULTIPLY',X,.308)),.775),.05)),5.)
    dark=m('SUBTRACT',1.,m('MINIMUM',m('ADD',m('ADD',m('MULTIPLY',fold,.38),m('MULTIPLY',lw.outputs['Facing'],.22)),m('MULTIPLY',m('MINIMUM',edge,1.),.32)),.80))
    patch=m('MULTIPLY',m('MULTIPLY_ADD',m('SUBTRACT',nz,.44),5.,0.),1.); patch.node.use_clamp=True; col=mix(m('MULTIPLY',patch,N['WARM'].outputs[0]),mix(N['RED'].outputs[0],(.125,.050,.0030),(.135,.010,.0016)),mix(N['RED'].outputs[0],(.52,.074,.0040),(.40,.030,.0030)))
    ex=m('SUBTRACT',X,.94); rr=m('SQRT',m('ADD',m('MULTIPLY',ex,ex),m('MULTIPLY',Y,Y))); ray=m('POWER',m('MULTIPLY_ADD',m('COSINE',m('MULTIPLY',m('ARCTAN2',Y,ex),12.)),.5,.5),.6); disc=m('MULTIPLY',m('SUBTRACT',m('MULTIPLY_ADD',ray,.105,.335),rr),25.); disc.node.use_clamp=True; col=mix(m('MULTIPLY',disc,N['EMBLEM'].outputs[0]),col,(.035,.008,.002))
    em=N.new('ShaderNodeEmission'); L(col,em.inputs[0]); L(dark,em.inputs[1]); tr=N.new('ShaderNodeBsdfTransparent'); a=N.new('ShaderNodeMixShader'); L(m('MULTIPLY',f,OPACITY) if f is not None else m('ADD',OPACITY,0.),a.inputs[0]); L(tr.outputs[0],a.inputs[1]); L(em.outputs[0],a.inputs[2])
    L(a.outputs[0],hz.inputs[0]); key(t,'WARM',WARM); key(t,'RED',RED); key(t,'EMBLEM',EMBLEM)
sc=bpy.context.scene
if not sc.get('flags_patched'):
    sc['flags_patched']=1; cam=sc.camera; cf=sc.frame_current; roots=[bpy.data.objects['PENNANT_%02d'%k] for k in(15,16)]; C=[]
    for f in range(300,END+1): sc.frame_set(f); M=cam.matrix_world.copy(); C.append((M.translation.copy(),(M.to_3x3()@Vector((1,0,0))).normalized(),[r.matrix_world.translation.copy() for r in roots]))
    FPX=cam.data.lens/cam.data.sensor_width*1280.
    for q,r in enumerate(roots):
        fcs=curves(r,'location'); off=np.zeros((720,3)); base=[np.array([fc.evaluate(float(x)) for x in F]) for fc in fcs]
        for i in range(720):
            c=C[min(max(F[i]-300,0),END-300)]; d=(c[2][q]-c[0]).length; off[i]=np.array(c[1])*PX*d/FPX*HANG[i]
        for a_ in range(3):
            pts=fcs[a_].keyframe_points
            for k in pts:
                i=int(round(k.co[0]))-1
                if 0<=i<END: k.co[1]=base[a_][i]+off[i,a_]
            fcs[a_].update()
        cl=[o for o in r.children_recursive if o.type=='MESH' and any(m and '_sunlit' in m.name for m in o.data.materials)]; assert len(cl)==1,(r.name,len(cl)); o=cl[0]; md=o.modifiers.new('hang','NODES'); md.node_group=droop(); o.modifiers.move(len(o.modifiers)-1,next((i for i,x in enumerate(o.modifiers) if x.type=='SUBSURF'),len(o.modifiers)-1))
        for m_ in {m for m in o.data.materials if m}: look(m_)
        print('film_patch_flags:',r.name,o.name,[x.name for x in o.modifiers],[m.name for m in o.data.materials])
    sc.frame_set(cf)
