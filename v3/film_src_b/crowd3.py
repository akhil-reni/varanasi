"""CROWD v3: vanara army, living tower, war flags.
build(M,coll,q)  M = look.materials() dict, coll = collection to fill, q = .1 (fast) .. 1 (final). Needs lib/crowd.blend (lib/crowd/build.py)."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import sys,os,math; ROOT=LANKA
for p_ in (ROOT+'/src',ROOT+'/v2',ROOT+'/v3'):
    if p_ not in sys.path: sys.path.insert(0,p_)
import bpy, numpy as np
from core import *
from cam2 import CAM,axes,U,P,fr,FPX
import importlib.util as _iu; _sp=_iu.spec_from_file_location('cam2_layout',ROOT+'/v2/cam2.py'); LAY=_iu.module_from_spec(_sp); _sp.loader.exec_module(LAY)          # who stands where is always worked out with the original camera, so a refined camera cannot reshuffle the army; lens flags and leapers follow the camera of the scene
from gn import G, S
from mats import N, mat
LIB=LIB0=ROOT+'/lib/crowd.blend'
# ------------------------------------------------------------------ materials
def _mat(name,fn,amt=1.):
    m=bpy.data.materials.get(name)
    if m and m.get('crowd'): return m
    if m is None: m=bpy.data.materials.new(name)
    m.use_nodes=True; n=N(m.node_tree); fn(m,n); m['crowd']=1; h=bpy.data.node_groups.get('HAZE')
    if h:
        try: import look3 as lk
        except Exception: import look as lk
        lk.wrap(m,h,amt)
    m.cycles.emission_sampling='NONE'; return m
KIND5=('black','blond','red','elder','curly')
def _cd(n):
    """cd = (fur cover, position along strand, code): code = tone + 10*people + 100*head hair"""
    a=n.attr('cd','Vector'); f,t,k=n.sep(a); m=k._m('MODULO',100.); idx=(m/10.).floor(); return f,t,m._m('MODULO',10.),idx,None,k._m('GREATER_THAN',50.)
def _by(n,idx,cols):
    c=cols[0]
    for i in range(1,5): c=n.mix(idx._m('GREATER_THAN',i-.5),c,cols[i])
    return c
def _furcol(n,f,tone,idx,_,mane):
    import skin3_v2 as skin3; K=[skin3.KIND[k] for k in KIND5]; mixc=lambda k,x:tuple(a*(1-x)+b*x for a,b in zip(k['hair'][0],k['hair'][1])); r=n.n('ObjectInfo',out='Random'); r2=(r*7.31).fract(); p=n.attr('rest','Vector'); big=n.noise(p,6.,4,.6); c=n.mix(r2,_by(n,idx,[mixc(k,.30) for k in K]),_by(n,idx,[mixc(k,.62) for k in K])); c=n.mix(n.mr(big,.35,.7)*.45,c,n.vm('SCALE',c,scale=.50)); c=n.mix(mane*.45,c,_by(n,idx,[mixc(k,.12) for k in K])); return n.vm('SCALE',c,scale=tone*n.mr(r,0.,1.,.8,1.25)),p,r
def _skincol(n,idx,x):
    import skin3_v2 as skin3; K=[skin3.KIND[k]['skin'] for k in KIND5]; K[0]=(K[0][0],(.085,.062,.048),(.150,.115,.092),K[0][3]); return n.mix(x,_by(n,idx,[k[1] for k in K]),_by(n,idx,[k[2] for k in K]))
def _fur(m,n):
    """short sleek pelt painted on the skin: fine streaks, soft rim"""
    f,t,tone,old,yng,mane=_cd(n); c,p,r=_furcol(n,f,tone,old,yng,mane); st=n.noise(n.vm('MULTIPLY',p,(150.,150.,20.)),1.3,4,.65); md=n.noise(n.vm('MULTIPLY',p,(40.,40.,11.)),1.2,4,.6); fine=n.noise(p,130.,4,.65); sk=_skincol(n,old,n.mr(n.noise(p,22.,4),.35,.65)*.6); k=n.mr(f+(md-.5)*.55,.28,.72); c=n.mix(k,sk,n.vm('SCALE',c,scale=n.mr(st,.3,.72,.45,1.75)*n.mr(md,.3,.7,.70,1.30))); h=(st*.7+md*.5)*k+fine*(1.-k)*.35
    n.out(n.pbsdf(c,n.mr(k,0.,1.,.46,.60),n.bump(h,.55,.007),Specular_IOR_Level=n.mr(k,0.,1.,.42,.30),Sheen_Weight=k*n.mr(st,.35,.70,.18,.80),Sheen_Roughness=.36,Sheen_Tint=(1.,.52,.24,1.)))
def _tuft(m,n):
    f,t,tone,old,yng,mane=_cd(n); c,p,r=_furcol(n,f,tone,old,yng,mane); st=n.noise(n.vm('MULTIPLY',p,(170.,170.,30.)),1.3,4,.7); c=n.vm('SCALE',c,scale=n.mr(t,0.,1.,.60,1.35)*n.mr(st,.3,.7,.7,1.3)); a=n.pbsdf(c,.46,n.bump(st,.4,.004),Specular_IOR_Level=.34); b=n.n('BsdfTranslucent',{'Color':n.vm('SCALE',c,scale=1.5)}); n.out(n.n('MixShader',{0:.22,1:a,2:b}))
def _cloth(m,n):
    """thin cotton: faded vegetable dyes, uneven, sun-bleached on the folds, dirty hems; about one in six is block printed"""
    f,t,k,*_=_cd(n); r=n.n('ObjectInfo',out='Random'); q=(r*13.7).fract(); p=n.attr('rest','Vector'); a=n.noise(p,9.,5,.65); w=n.noise(n.vm('MULTIPLY',p,(75.,75.,7.)),2.,5,.65); wv=(n.sep(p)[2]*2600.).sin()*.5+((n.sep(p)[0]+n.sep(p)[1])*2600.).sin()*.5; c=(.115,.016,.010)
    for i,cc in enumerate(((.150,.064,.018),(.075,.030,.015),(.230,.170,.105),(.045,.040,.048),(.170,.085,.045),(.055,.010,.012))): c=n.mix(n.mr(q,.16+.14*i,.17+.14*i),c,cc)
    c=n.vm('SCALE',c,scale=n.mr(k,.6,1.25,.40,1.30)); v_=n.voro(n.vm('MULTIPLY',p,(1.,1.,1.)),62.); pr_=n.mr(v_,.18,.22,1.,0.)*n.mr((r*29.3).fract(),.82,.84); c=n.mix(pr_*.75,c,(.26,.11,.04)); c=n.mix(n.mr(a,.42,.72)*.55,c,n.vm('SCALE',c,scale=.40)); c=n.mix(n.mr(w,.55,.8)*.30,c,n.vm('SCALE',c,scale=1.7)); hem=n.mr(t,.93,.95)*n.mr(t,.985,.995,1.,0.); c=n.mix(hem*.35,c,(.20,.12,.05)); c=n.mix(n.mr(t+(a-.5)*.5,.75,1.05)*.45,c,(.055,.036,.020)); b=n.bump(w*.9+wv*.10,.6,.006); pr=n.pbsdf(c,.90,b,Specular_IOR_Level=.10,Sheen_Weight=.10,Sheen_Tint=(1.,.6,.35,1.)); tr=n.n('BsdfTranslucent',{'Color':n.vm('SCALE',c,scale=1.4)}); n.out(n.n('MixShader',{0:.24,1:pr,2:tr}))
def _leath(m,n): p=n.attr('rest','Vector'); a=n.noise(p,40.,5,.65); c=n.mix(n.mr(a,.35,.7),(.018,.009,.005),(.075,.034,.014)); n.out(n.pbsdf(c,.55,n.bump(a,.5,.006),Specular_IOR_Level=.4))
def _metal(m,n): p=n.attr('rest','Vector'); a=n.noise(p,30.,5,.65); c=n.mix(n.mr(a,.40,.66),(.42,.25,.09),(.10,.065,.030)); n.out(n.pbsdf(c,n.mr(a,.35,.7,.28,.55),n.bump(a,.35,.004),Metallic=.9))
def _wood(m,n): p=n.attr('rest','Vector'); a=n.noise(n.vm('MULTIPLY',p,(30.,30.,30.)),1.5,5,.6); c=n.mix(n.mr(a,.35,.7),(.022,.012,.006),(.085,.050,.024)); n.out(n.pbsdf(c,.75,n.bump(a,.6,.006)))
def _bead(m,n): r=n.n('ObjectInfo',out='Random'); p=n.attr('rest','Vector'); a=n.noise(p,240.,4,.7); w=n.voro(p,520.); c=n.mix(n.mr(a,.35,.7),(.050,.016,.008),(.190,.075,.032)); c=n.mix(n.mr(r,.70,.74),c,(.022,.014,.010)); c=n.vm('SCALE',c,scale=n.sep(n.attr('cd','Vector'))[2].min(1.6)); n.out(n.pbsdf(c,.42,n.bump(w*.7+a*.5,.7,.0012),Specular_IOR_Level=.45))
def _eye(m,n):
    a=n.sep(n.attr('cd','Vector'))[0]; c=n.mix(n.mr(a,.33,.36),(.17,.075,.016),(.020,.010,.006)); c=n.mix(n.mr(a,.36,.40),c,(.42,.34,.27)); c=n.mix(n.mr(a,.155,.175,1.,0.),c,(.002,.002,.002)); n.out(n.pbsdf(c,.10,Coat_Weight=.5))
def flagshader(n,x,y):
    """burnt red pennant, dark hem, plain ring; x along the fly, y up the hoist"""
    r=n.vm('LENGTH',n.vec((x-.30)*2.0,(y-.5)*(1.-x*.97),0.)); ring=n.mr(r,.150,.160,1.,0.)*n.mr(r,.088,.098); dot=n.mr(r,.030,.038,1.,0.); ed=((y-.5).abs()*2.); hem=n.mr(ed,.86,.89).max(n.mr(x,.022,.030,1.,0.)); f=n.noise(n.vec(x*4.,y*2.5,0.),5.,5,.65); thr=n.noise(n.vec(x*260.,y*140.,0.),1.,2); c=n.mix(n.mr(f,.3,.7),(.120,.011,.003),(.235,.032,.006)); c=n.mix(n.mr(f,.58,.72)*.45,c,(.050,.009,.004)); c=n.mix(ring.max(dot)*.90,c,(.030,.012,.006)); c=n.mix(hem*.72,c,(.055,.014,.006)); b=n.bump(thr*.4+f,.25,.01); p=n.pbsdf(c,.85,b,Specular_IOR_Level=.15,Sheen_Weight=.12,Sheen_Tint=(1.,.5,.25,1.)); t=n.n('BsdfTranslucent',{'Color':n.vm('SCALE',c,scale=1.35)}); n.out(n.n('MixShader',{0:.5,1:p,2:t}))
def _flag(m,n): x,y,_=n.sep(n.attr('cd','Vector')); flagshader(n,x,y)
MATF=dict(VC_fur=_fur,VC_tuft=_tuft,VC_cloth=_cloth,VC_leather=_leath,VC_metal=_metal,VC_wood=_wood,VC_eye=_eye,VC_flag=_flag,VC_bead=_bead)
def materials(): return {k:_mat(k,f) for k,f in MATF.items()}
# ------------------------------------------------------------------ library
def loopgroup(K):
    """position = mean + sum a_k cos(k w) + b_k sin(k w), w = 2 pi (Rate t + Phase)"""
    nm='VC_loop%d'%K; t=bpy.data.node_groups.get(nm)
    if t: return t
    g=G(nm); I=g.t.interface; [I.new_socket(a,in_out='INPUT',socket_type='NodeSocketFloat') for a in('Phase','Rate')]; I.new_socket('Fur',in_out='INPUT',socket_type='NodeSocketObject'); gi=next(n for n in g.t.nodes if n.type=='GROUP_INPUT'); o=lambda n:S(g,next(x for x in gi.outputs if x.name==n)); w=(g.sec()*o('Rate')+o('Phase'))*(2*math.pi); off=None
    for k in range(1,K+1):
        for a,s in(('a',(w*float(k)).cos()),('b',(w*float(k)).sin())): x=g.vm('SCALE',g.attr('%s%d'%(a,k),'FLOAT_VECTOR'),scale=s); off=x if off is None else g.vm('ADD',off,x)
    oi=g.node('GeometryNodeObjectInfo',{'Object':o('Fur')},out='Geometry'); jn=g.t.nodes.new('GeometryNodeJoinGeometry'); g.t.links.new(oi.k,jn.inputs[0]); g.t.links.new(g.inp.k,jn.inputs[0]); g.out(g.node('GeometryNodeSetPosition',{'Geometry':S(g,jn.outputs[0]),'Offset':off})); return g.t
def hidden(name):
    """library collection: linked under the scene but excluded from view, read only by instancers"""
    c=bpy.data.collections.get(name)
    if c: return c
    c=bpy.data.collections.new(name); bpy.context.scene.collection.children.link(c); c.hide_render=True; return c
def exclude():
    def ex(lc):
        for ch in lc.children:
            if ch.name.startswith('_VC'): ch.exclude=True
            ex(ch)
    ex(bpy.context.view_layer.layer_collection)
def libfile(prefix):
    """lib/crowd_<family>.blend, families T1 T2 C1 R0 R1 R2. A missing family is an error, never replaced by an older library"""
    if LIB!=LIB0: return LIB                                                  # a test library was asked for by name
    f=ROOT+'/lib/crowd_%s.blend'%prefix[:2]
    if not os.path.exists(f): raise FileNotFoundError('crowd3: %s is missing. Bake it: python3 tools/bl.py -P lib/crowd/build.py -- only=%s'%(f,prefix[:2]))
    return f
def load(prefixes):
    with bpy.data.libraries.load(libfile(prefixes[0]),link=False) as (a,b): b.objects=[n for n in a.objects if n.startswith(tuple(prefixes))]
    src=[o for o in b.objects if o]; mt=materials()
    for o in src:
        for i,s in enumerate(o.data.materials):
            k=s.name.split('.')[0] if s else None
            if k in mt: o.data.materials[i]=mt[k]
            elif k and k.startswith(('S3S_','s3_')): import skin3_v2 as skin3; q=k.split('_')[-1]; o.data.materials[i]=(tint_black(skin3.body_material(None,q,tilak=.85)) if q=='black' else skin3.body_material(None,q,tilak=.85)) if k.startswith('S3S_') else (tint(skin3.hair_material(None,q,name=k),(1.35,1.0,.78)) if q=='black' else skin3.hair_material(None,q,name=k,bright=.7 if 'brow' in k else 1.))
    return sorted([o for o in src if o.type=='MESH'],key=lambda o:o.name),{o.name.split('.')[0]:o for o in src if o.type!='MESH'}
def tint(m,k):
    """multiply every surface colour of a material by k (rgb)"""
    if m.get('tinted'): return m
    t=m.node_tree; m['tinted']=1
    for nd in [x for x in t.nodes if x.type in('BSDF_PRINCIPLED','BSDF_TRANSLUCENT','BSDF_HAIR_PRINCIPLED')]:
        q=nd.inputs.get('Base Color') or nd.inputs['Color']; x=t.nodes.new('ShaderNodeMix'); x.data_type='RGBA'; x.blend_type='MULTIPLY'; x.inputs[0].default_value=1.; x.inputs[7].default_value=(*k,1)
        if q.links: t.links.new(q.links[0].from_socket,x.inputs[6])
        else: x.inputs[6].default_value=q.default_value
        t.links.new(x.outputs[2],q)
    return m
def tint_black(m):
    """the gorilla-like people: brown-black hide, clearly lighter warm grey face, palms, soles and chest"""
    if m.get('tinted'): return m
    m=tint(m,(1,1,1)); t=m.node_tree; n=N.__new__(N); n.t=t; sp=lambda a:n.sep(n.attr(a,'Vector')); pal=sp('s3_a')[2]; _,hd,so=sp('s3_d'); be=sp('s3_e')[2]; k=(n.attr('vh_mask')*n.mr(hd,.4,.8)).max(pal).max(so).max(be*.35).clamp(); c=n.mix(k,(.60,.43,.33),(3.0,2.35,1.95))
    for x in [q for q in t.nodes if q.type=='MIX' and q.blend_type=='MULTIPLY' and tuple(round(z,3) for z in q.inputs[7].default_value)==(1,1,1,1) and not q.inputs[7].links and q.outputs[2].links and q.outputs[2].links[0].to_node.type=='BSDF_PRINCIPLED']: t.links.new(c.k,x.inputs[7])
    for nd in [q for q in t.nodes if q.type=='BSDF_PRINCIPLED']:             # dry hide under fur, not wet rubber
        ro=nd.inputs['Roughness']; ad=t.nodes.new('ShaderNodeMath'); ad.operation='ADD'; ad.use_clamp=True; ad.inputs[1].default_value=.20
        if ro.links: t.links.new(ro.links[0].from_socket,ad.inputs[0])
        else: ad.inputs[0].default_value=ro.default_value
        t.links.new(ad.outputs[0],ro); cw=nd.inputs['Coat Weight']; [t.links.remove(l) for l in list(cw.links)]; cw.default_value=0.; nd.inputs['Specular IOR Level'].default_value=.22
    return m
def ridegroup():
    """strands stored relative to body triangles (t0 t1 t2, ba, bb) are put back on the evaluated body; long hair also trails and bounces"""
    t=bpy.data.node_groups.get('VC_ride')
    if t: return t
    g=G('VC_ride'); I=g.t.interface; I.new_socket('Body',in_out='INPUT',socket_type='NodeSocketObject'); [I.new_socket(a,in_out='INPUT',socket_type='NodeSocketFloat') for a in('Phase','Rate','Wind')]; gi=next(n for n in g.t.nodes if n.type=='GROUP_INPUT'); o=lambda n:S(g,next(x for x in gi.outputs if x.name==n)); oi=g.node('GeometryNodeObjectInfo',{'Object':o('Body')},out='Geometry'); pos=g.node('GeometryNodeInputPosition'); cv=lambda k,ty='FLOAT':g.node('GeometryNodeFieldOnDomain',{'Value':g.attr(k,ty)},data_type=ty,domain='CURVE')
    P_=[g.node('GeometryNodeSampleIndex',{'Geometry':oi,'Value':pos,'Index':cv('t%d'%i,'INT')},data_type='FLOAT_VECTOR',domain='POINT') for i in range(3)]; e1,e2=g.vm('SUBTRACT',P_[1],P_[0]),g.vm('SUBTRACT',P_[2],P_[0]); e=g.vm('NORMALIZE',e1); nn=g.vm('NORMALIZE',g.vm('CROSS_PRODUCT',e,e2)); bt=g.vm('CROSS_PRODUCT',nn,e); x,y,z=g.sep(pos); q=g.vm('ADD',g.vm('ADD',P_[0],g.vm('SCALE',e1,scale=cv('ba'))),g.vm('SCALE',e2,scale=cv('bb'))); q=g.vm('ADD',q,g.vm('ADD',g.vm('ADD',g.vm('SCALE',e,scale=x),g.vm('SCALE',bt,scale=y)),g.vm('SCALE',nn,scale=z)))
    ln=g.vm('LENGTH',pos); far=((ln-.035)/.12).max(0.).min(1.6); w=(g.sec()*o('Rate')+o('Phase'))*(4*math.pi); q=g.vm('ADD',q,g.vm('SCALE',g.vec((g.sec()*5.1+ln*22.).sin()*.014+.012,.026+(w-ln*9.).cos()*.010,(w-1.2-ln*8.).sin()*.017),scale=far*far.min(1.)*o('Wind'))); g.out(g.node('GeometryNodeSetPosition',{'Geometry':g.inp,'Position':q})); return g.t
def ride(cu,body,c,name,phase,rate,wind=1.):
    n=bpy.data.objects.new(name,cu); c.objects.link(n); m=n.modifiers.new('ride','NODES'); t=ridegroup(); m.node_group=t; ids={i.name:i.identifier for i in t.interface.items_tree if i.in_out=='INPUT'}; setin(m,ids['Body'],body); setin(m,ids['Phase'],float(phase)); setin(m,ids['Rate'],float(rate)); setin(m,ids['Wind'],float(wind)); return n
def setin(m,k,x):
    try: getattr(m.properties.inputs,k).value=x                                # Blender 5.2
    except AttributeError: m[k]=x
def mount(o,fur,c,name,phase,rate=None,furon=True):
    n=bpy.data.objects.new(name,o.data); c.objects.link(n); t=loopgroup(int(o['K'])); m=n.modifiers.new('loop','NODES'); m.node_group=t; ids={i.name:i.identifier for i in t.interface.items_tree if i.in_out=='INPUT'}; setin(m,ids['Phase'],float(phase)); setin(m,ids['Rate'],float(o.get('rate',1.7) if rate is None else rate))
    if furon and o.get('fur') in fur: setin(m,ids['Fur'],fur[o['fur']])
    return n
TEMPO=lambda j,n:1. if n==1 else (.87+.31*((j*5)%n if n%5 else (j*3)%n)/(n-1))
def dryhide(t):
    """dull every surface: rougher, no coat, weak highlight"""
    for nd in [q for q in t.nodes if q.type=='BSDF_PRINCIPLED']:
        ro=nd.inputs['Roughness']; ad=t.nodes.new('ShaderNodeMath'); ad.operation='ADD'; ad.use_clamp=True; ad.inputs[1].default_value=.22
        if ro.links: t.links.new(ro.links[0].from_socket,ad.inputs[0])
        else: ad.inputs[0].default_value=ro.default_value
        t.links.new(ad.outputs[0],ro)
        for nm,x in(('Coat Weight',0.),('Specular IOR Level',.14),('Sheen Weight',.04)): q=nd.inputs[nm]; [t.links.remove(l) for l in list(q.links)]; q.default_value=x
def shade(c,k,skip=(),dry=False):
    """private, darker copies of every surface used in a library collection (the packed tower sees far less sky than a lone runner)"""
    done={}
    for o in c.all_objects:
        for i,m in enumerate(o.data.materials):
            if m is None or m.name.endswith('_dk') or any(q in m.name.lower() for q in skip): continue
            if m.name not in done:
                d=m.copy(); d.name=m.name+'_dk'; done[m.name]=d; t=d.node_tree
                if dry: dryhide(t)
                for nd in [x for x in t.nodes if x.type in('BSDF_PRINCIPLED','BSDF_TRANSLUCENT','BSDF_HAIR_PRINCIPLED')]:
                    q=nd.inputs.get('Base Color') or nd.inputs['Color']; x=t.nodes.new('ShaderNodeMix'); x.data_type='RGBA'; x.blend_type='MULTIPLY'; x.inputs[0].default_value=1.; x.inputs[7].default_value=(k,k*.92,k*.82,1)
                    if q.links: src=q.links[0].from_socket; t.links.new(src,x.inputs[6])
                    else: x.inputs[6].default_value=q.default_value
                    t.links.new(x.outputs[2],q)
            o.data.materials[i]=done[m.name]
def towervary(c,lo=.30,hi=.70,k0=.42,rim=.030):
    """from frame ~400 on every climber gets his own brightness (lo..hi of the library instead of k0 for all), one in eleven slightly redder, and a faint warm light on upward edges: heads and shoulders stay apart down to the foot of the tower. Before 400 nothing changes"""
    F_=np.arange(1,NF+1); amt=np.clip((F_-400)/70.,0,1)
    for m in {m for o in c.all_objects for m in o.data.materials if m and m.node_tree}:
        t=m.node_tree; new=t.nodes.new; L=t.links.new
        def mth(op,a,b):
            n=new('ShaderNodeMath'); n.operation=op
            for i,x in enumerate((a,b)):
                if isinstance(x,(int,float)): n.inputs[i].default_value=x
                else: L(x,n.inputs[i])
            return n.outputs[0]
        am=new('ShaderNodeValue'); am.name='TOWERVAR'; bake(t,'nodes["TOWERVAR"].outputs[0].default_value',amt,'NODETREE'); am=am.outputs[0]; rn=new('ShaderNodeObjectInfo').outputs['Random']; r2=mth('FRACT',mth('MULTIPLY',rn,7.31),0.); red=mth('MULTIPLY',mth('LESS_THAN',r2,.09),am)
        fac=mth('ADD',mth('MULTIPLY',mth('SUBTRACT',mth('ADD',mth('MULTIPLY',rn,(hi-lo)/k0),lo/k0),1.),am),1.)
        for b in [x for x in t.nodes if x.type in('BSDF_PRINCIPLED','BSDF_TRANSLUCENT','BSDF_HAIR_PRINCIPLED')]:
            q=b.inputs.get('Base Color') or b.inputs['Color']; x=q.links[0].from_node if q.links else None
            if x is None or x.type!='MIX' or x.inputs[7].links: continue
            k=x.inputs[7].default_value[:]; cc=new('ShaderNodeCombineColor')
            for i,w in enumerate((.30,-.10,-.12)): L(mth('MULTIPLY',mth('MULTIPLY',fac,k[i]),mth('ADD',mth('MULTIPLY',red,w),1.)),cc.inputs[i])
            L(cc.outputs[0],x.inputs[7])
            if b.type=='BSDF_PRINCIPLED' and not b.inputs['Emission Strength'].links and b.inputs['Emission Strength'].default_value==0:
                lw=new('ShaderNodeLayerWeight'); lw.inputs[0].default_value=.5; ge=new('ShaderNodeNewGeometry'); sp=new('ShaderNodeSeparateXYZ'); L(ge.outputs['Normal'],sp.inputs[0]); up=mth('MAXIMUM',mth('ADD',mth('MULTIPLY',sp.outputs[2],.75),.25),0.); b.inputs['Emission Color'].default_value=(1.,.40,.09,1); L(mth('MULTIPLY',mth('MULTIPLY',mth('POWER',lw.outputs['Facing'],2.5),up),mth('MULTIPLY',am,rim)),b.inputs['Emission Strength'])
def library(cname,prefix,nph,furon=True,tempo=False,slow=1.):
    """nph copies of every loop matching prefix, each at its own phase (and tempo). returns collection and [dict per source loop]; instance index = base + copy"""
    c=hidden(cname); src,fur=load([prefix]); info=[]; k=0
    for i,o in enumerate(src):
        n=o.name.split('.')[0]; cus=[f for q,f in sorted(fur.items()) if q.startswith(n+'_cu')] if furon else []
        for j in range(nph):
            nm='%s_%04d'%(cname,k); r=o['rate']*(TEMPO(j,nph) if tempo else 1.)*slow; k+=1
            if not cus and not any(q.startswith(prefix) and '_cu' in q for q in fur): mount(o,fur,c,nm,PHASE(i,j,nph),r,furon=furon); continue
            sub=bpy.data.collections.new(nm); c.children.link(sub); body=mount(o,fur,sub,nm+'_a',PHASE(i,j,nph),r); [ride(f.data,body,sub,nm+'_h%d'%q,PHASE(i,j,nph),r,1. if o['speed'] else .5) for q,f in enumerate(cus)]
        info.append(dict(name=n,key=n.split('_')[1],base=i*nph,rate=o['rate'],speed=o['speed'],act=o.get('act','s'),tempo=[(TEMPO(j,nph) if tempo else 1.)*slow for j in range(nph)],sole=list(o.get('sole',[0,0,0])),flag=o.get('flag',0),hand=list(o.get('hand',[-.25,-.45,1.1]))))
    assert info,'no loops '+prefix; return c,info
STAGE_FROM=285.
EASE=lambda x:x*x*x*(x*(x*6.-15.)+10.)                  # starts and stops with zero speed and zero acceleration; works on numbers and on node sockets
def snapto(g,gr,x,y,dx,dy,w=1.,r=(-2.4,-1.6,-.8,0.,.8,1.6,2.4),wt=(1.,3.,6.,7.,6.,3.,1.)):
    """ground height: exact under (x,y) for w=0, a weighted mean along the way for w=1. The exact surface has corners every 1.5 m that throw a runner up or down within one frame"""
    ob=g.node('GeometryNodeObjectInfo',{'Object':gr},out='Geometry'); Z=[]
    for q in r:
        rc=g.t.nodes.new('GeometryNodeRaycast'); rc.data_type='FLOAT'; I=lambda n:next(i for i in rc.inputs if i.name==n); g.link(ob,rc.inputs[0]); g.link(g.vec(x+dx*q,y+dy*q,400.),I('Source Position')); g.link((0,0,-1),I('Ray Direction')); g.link(900.,I('Ray Length')); Z.append(g.sep(S(g,next(o for o in rc.outputs if o.name=='Hit Position')))[2])
    m=Z[0]*wt[0]
    for z,k in zip(Z[1:],wt[1:]): m=m+z*k
    m=m/sum(wt); return Z[len(Z)//2]*(1.-w)+m*w if not isinstance(w,float) else m
def instancer(name,c,lib,p,ix,rot,sc,offs=None,ground=None,extra=None,lift=0.,stage=None,sink=False):
    """points -> instances. offs(g) optional position-offset field; ground = object to drop onto"""
    p=np.asarray(p,np.float32); me=bpy.data.meshes.new(name); me.vertices.add(len(p)); me.vertices.foreach_set('co',p.ravel()); ob=bpy.data.objects.new(name,me); c.objects.link(ob); attr(ob,'ix',np.asarray(ix),'INT'); attr(ob,'rot',np.asarray(rot),'FLOAT_VECTOR'); sc=np.asarray(sc,float); sc=np.repeat(sc[:,None],3,1) if sc.ndim==1 else sc; attr(ob,'sc',sc,'FLOAT_VECTOR'); [attr(ob,k,d,t) for k,(d,t) in (extra or {}).items()]; scale_=None
    if stage is not None: attr(ob,'st_off',stage[0],'FLOAT_VECTOR'); attr(ob,'st_sc',stage[1]); attr(ob,'st_end',stage[2])
    g=G(name); geo=g.inp; pos=g.node('GeometryNodeInputPosition'); 
    if offs: pos=g.vm('ADD',pos,offs(g))
    if ground:
        x,y,z=g.sep(pos)
        if stage is not None:
            f_=g.frame()+1.; w=EASE(((f_-STAGE_FROM)/(g.attr('st_end')-STAGE_FROM)).clamp()); sx,sy,_=g.sep(g.attr('st_off','FLOAT_VECTOR')); x=x+sx*w; y=y+sy*w; vx,vy,_=g.sep(g.attr('vel','FLOAT_VECTOR')); l_=(vx*vx+vy*vy+.01)._m('SQRT'); hz=snapto(g,ground,x,y,vx/l_,vy/l_); scale_=g.vm('SCALE',g.attr('sc','FLOAT_VECTOR'),scale=1.+(g.attr('st_sc')-1.)*w)
        else:
            rc=g.t.nodes.new('GeometryNodeRaycast'); rc.data_type='FLOAT'; I=lambda n:next(i for i in rc.inputs if i.name==n); g.link(g.node('GeometryNodeObjectInfo',{'Object':ground},out='Geometry'),rc.inputs[0]); g.link(g.vec(x,y,400.),I('Source Position')); g.link((0,0,-1),I('Ray Direction')); g.link(900.,I('Ray Length')); hz=g.sep(S(g,next(o for o in rc.outputs if o.name=='Hit Position')))[2]
        pos=g.vec(x,y,hz-.03+lift-(EASE(((g.frame()+1.-156.)/24.).clamp())*9. if sink else 0.))
    if offs or ground: geo=g.node('GeometryNodeSetPosition',{'Geometry':geo,'Position':pos})
    ci=g.node('GeometryNodeCollectionInfo',{'Collection':lib,'Separate Children':True,'Reset Children':True}); g.out(g.node('GeometryNodeInstanceOnPoints',{'Points':geo,'Instance':ci,'Pick Instance':True,'Instance Index':g.attr('ix','INT'),'Rotation':g.attr('rot','FLOAT_VECTOR'),'Scale':g.attr('sc','FLOAT_VECTOR') if scale_ is None else scale_})); g.apply(ob); return ob
def envheight():
    try: import env; return env.height
    except Exception as e: print('crowd3: v3/env.py not usable (%r), standing on v2/world2'%e); import world2; return world2.height
# ------------------------------------------------------------------ living tower
FEET_Z=63.10                                          # height of Ram's soles measured in the clip (frames 440-700) through the solved camera
PK=[0,1.5,3,6,9,12,18,24,31,41,52,66]; PW=[.38,.50,1.08,1.78,2.34,3.36,5.35,7.6,11.0,13.4,18.8,23.0]; PC=[-.08,-.15,-.70,-1.45,-2.05,-2.55,-5.3,-8.4,-13.1,-17.6,-23.9,-29.6]; PY=[0,0,0,-.1,-.2,-.3,-.95,-1.95,-3.4,-5.5,-7.3,-8.]
TW=lambda d:np.interp(d,PK,PW); TC=lambda d:np.interp(d,PK,PC); TY=lambda d:np.interp(d,PK,PY)
FEET_OVERRIDE=None                                    # list [R,L] of (xyz,yaw): lets lib/crowd/outline.py work with a contact that v3/ram.py does not return yet
def feet():
    """Ram's soles [R,L] as (xyz, yaw) from v3/ram.py. Only a missing file may fall back to the clip measurement; anything else raises."""
    if FEET_OVERRIDE is not None: return FEET_OVERRIDE
    if not os.path.exists(ROOT+'/v3/ram.py'): print('\n*** crowd3 WARNING: v3/ram.py is missing, tower built for guessed soles ***\n'); return [(np.array([-.04,-.31,FEET_Z+.3]),1.45),(np.array([.37,.44,FEET_Z+.45]),2.43)]
    import ram; f=ram.feet(700); g=ram.feet(600); assert np.allclose(f['L'][0],g['L'][0],atol=.02) and np.allclose(f['R'][0],g['R'][0],atol=.02),'Ram steps between 600 and 700: the bearers are built for planted feet'
    return [(np.array(f[k][0],float),float(f[k][1])) for k in 'RL']
TOPFACE=(3.0,-.12)                                    # bearers' facing; lib/crowd/build.py bakes their grip for these angles
def toplist(info):
    """the summit, hand placed: two shoulder bearers under the soles, then rings of 3, 5 and 7 bodies. info: name -> dict(sole). -> [(loop name, position, facing, up, scale, mirrored)]"""
    # base is fixed: the pile stays where its outline was fitted to the clip, only the two holders follow Ram's feet
    rs=np.random.RandomState(12); Fp=feet(); base=np.array([.378,1.0185,62.916]) if abs(Fp[0][0][2]-62.844)<.3 else np.mean([f[0] for f in Fp],0); T_=[]; out=lambda a:v(math.cos(a),math.sin(a),0); s=1.14; zf=[]; R_=[n for n in info if '_ram' in n]
    for i,((f,yaw),n) in enumerate(zip(Fp,R_)):
        y=out(TOPFACE[i]); z=v(0,0,1); x=np.cross(y,z); p=f-np.stack([x,y,z],1)@(np.array(info[n]['sole'])*s)-v(0,0,.004); T_.append((n,p,y,z,s,False)); zf.append(p[2]-.80*s)
    by=lambda k:[n for n in info if k in n]; j=0
    for lv,(zz,L_) in enumerate(((zf[0]-.26*s,((.46,.34,'top'),(-.40,-.36,'top'),(-.18,.40,'climb'),(.30,-.42,'hug'),(.02,-.06,'back'))),(zf[0]-.98*s,((.62,.12,'climb'),(.02,-.62,'back'),(-.68,-.26,'hug'),(-.42,.52,'twist'),(.34,.60,'climb'))),(zf[0]-1.72*s,((.86,-.30,'twist'),(.22,-.90,'climb'),(-.52,-.80,'hug'),(-1.05,-.10,'climb'),(-.70,.72,'back'),(.15,.95,'hug'),(.80,.52,'back'))))):
        for x,y,k in L_: a=math.atan2(y,x); g=by(k); n=g[j%len(g)]; j+=1; T_.append((n,v(base[0]+x+.08+float(TC(base[2]-zz)),base[1]+y,zz+rs.uniform(-.16,.16)),out(a+rs.normal(0,.25)),nrm(v(-.05*x-.05,-.05*y,1)+rs.normal(0,.06,3)),rs.uniform(1.04,1.18),bool(rs.rand()<.5)))
    return base,T_
_TM={}
def top_meshes(frame,n=15):
    """posed summit figures at a frame, for effects that crawl over them: list of dict(name, V [n,3] world, F tris/quads list, tail [k,3] polyline root to tip, bearer bool). First two are the bearers."""
    if not _TM:
        with bpy.data.libraries.load(libfile('T2_'),link=False) as (a,b): b.objects=[x for x in a.objects if x.startswith('T2_') and '_cu' not in x and not x.endswith('_fur')]
        for o in b.objects:
            m=o.data; k=len(m.vertices); rd=lambda at:np.array(at,np.float32).reshape(-1,3); P_=np.empty(k*3,np.float32); m.vertices.foreach_get('co',P_); C=[P_.reshape(-1,3)]
            for h in range(1,int(o['K'])+1):
                for q in 'ab': d=np.empty(k*3,np.float32); m.attributes['%s%d'%(q,h)].data.foreach_get('vector',d); C.append(d.reshape(-1,3))
            lv=np.empty(len(m.loops),np.int32); m.loops.foreach_get('vertex_index',lv); st=np.empty(len(m.polygons),np.int32); m.polygons.foreach_get('loop_start',st); tt=np.empty(len(m.polygons),np.int32); m.polygons.foreach_get('loop_total',tt); _TM[o.name.split('.')[0]]=dict(C=C,F=[lv[st[tt==j][:,None]+np.arange(j)] for j in(3,4)],rate=o['rate'],tail=list(o['tail']),sole=list(o.get('sole',[0,0,0]))); bpy.data.objects.remove(o); bpy.data.meshes.remove(m)
    names=sorted(_TM); _,L_=toplist({k:_TM[k] for k in names}); out=[]; t=(frame-1)/24
    for i,(nm,p,y,z,s,mir) in enumerate(L_[:n]):
        d=_TM[nm]; w=2*math.pi*(d['rate']*t+PHASE(names.index(nm),0)); X=d['C'][0].copy()
        for h in range(1,len(d['C'])//2+1): X+=d['C'][2*h-1]*math.cos(h*w)+d['C'][2*h]*math.sin(h*w)
        y=nrm(y-z*(y@z)); R=np.stack([np.cross(y,z),y,z],1); V=(X*[-s if mir else s,s,s])@R.T+p; a,k,m_=d['tail']; out.append(dict(name=nm,V=V,F=d['F'],tail=V[a:a+k*m_].reshape(k,m_,3).mean(1),bearer=i<2))
    return out
PHASE=lambda i,j,n=2:((j+.37*i)/n)%1.
def surf(d,a,k=1.):
    r=TW(d)*k; return np.array([TC(d)+math.cos(a)*r,TY(d)+math.sin(a)*r*.9,-d])
def BUMP(d,a):
    """slow lumps in the pile so that its edges are never straight"""
    k=np.clip((d-3)/14,0,1); return k*(.38*np.sin(d*.62+3*np.sin(a))*np.sin(a*3+d*.21)+.30*np.sin(d*1.31+a*5.)+.22*np.sin(d*2.3-a*7+1.))
TOWER_ON=270                                            # it enters the picture at the right edge around 298
def tower(c,q):
    from mathutils import Matrix
    nph=3 if q<.4 else 5; mid,im=library('_VCmid','T1_',nph); clm,ic=library('_VCclimb','C1_',8 if q>.4 else 4); her,ih=library('_VCtop','T2_',2,furon=q>.25)
    [shade(x,.42,dry=True) for x in(mid,clm,her)]; [towervary(x) for x in(mid,clm)]; rs=np.random.RandomState(4); hn={i['name']:i for i in ih}; base,TL=toplist(hn); top=base[2]; by=lambda I,s:[i for i in I if s in i['name']]; B={k:([],[],[],[]) for k in('m','c','h')}; up0=[]
    def put(k,info,p,y,z,s,mir=None):
        z=nrm(z); y=nrm(y-z*np.dot(y,z)); x=np.cross(y,z); e=Matrix(np.stack([x,y,z],1)).to_euler(); P_,I_,R_,S_=B[k]; n=dict(m=nph,c=8 if q>.4 else 4,h=2)[k]; P_.append(p); I_.append(info['base']+(0 if info.get('first') else rs.randint(n))); R_.append(tuple(e)); m=(rs.rand()<.5) if mir is None else mir; S_.append((-s if m else s,s,s))
        if k=='c': up0.append(z*info['speed']*s)
    out=lambda a:v(math.cos(a),math.sin(a),0)
    for n,p,y,z,s,mir in TL: put('h',dict(hn[n],first=1),p,y,z,s,mir)
    n_=0; d=3.7; row=0; dens=.62+.38*min(q*1.6,1)
    wf=dict(climb=.36,hug=.22,twist=.13,back=.17,squat=.07,hang=.05); fams=list(wf); grp={f:by(im,f) for f in fams}; pw=np.array([wf[f] for f in fams]); pw/=pw.sum()
    while d<top-1:
        ds=.70 if d<30 else .80
        for lay,(k,lat) in enumerate(((1.,.60),(0,.95))):
            
            r=float(TW(d))-(0 if lay==0 else .62); per=2*np.pi*max(r,.3)*.95; n=max(int(per/lat*dens),3)
            for i in range(n):
                a=2*np.pi*(i+.5*(row%2)+rs.uniform(-.32,.32))/n; dd=d+rs.uniform(-.30,.30); S0=surf(dd,a,r/float(TW(d))); Tu=surf(dd-.6,a)-surf(dd+.6,a); Ta=surf(dd,a+.05)-surf(dd,a-.05); N_=nrm(np.cross(Ta,Tu)); N_=N_ if N_@out(a)>0 else -N_; f=fams[rs.choice(len(fams),p=pw)] if lay==0 else ('climb','hug','back')[rs.randint(3)]
                b=rs.uniform(.30,.62) if f in('back','squat','twist') else rs.uniform(.10,.35); z=nrm(nrm(Tu)*(1-b)+v(0,0,1)*b)+rs.normal(0,.10,3); u_=rs.rand(); out1=((rs.uniform(.25,.50) if f in('climb','twist','hug') else rs.uniform(.05,.18)) if u_<.13 and d>6 else rs.uniform(.12,.30) if u_<.38 else rs.uniform(-.28,.10)); s=rs.uniform(.92,1.18)*(1.12 if u_>.90 else 1); p=S0+base+N_*min(out1-.18*(d<8)+float(BUMP(dd,a)),.55 if f in('climb','twist','hug') else .28); y=N_+rs.normal(0,.13,3)
                if lay==0 and rs.rand()<.030 and d>7: put('c',ic[rs.randint(len(ic))],p+N_*.16,y,nrm(Tu),s); continue
                if lay==0 and d<7.5 and rs.rand()<.55: g=by(ih,('climb','hug','twist','back')[rs.randint(4)]); put('h',g[rs.randint(len(g))],p,y,z,s); continue
                put('m',grp[f][rs.randint(len(grp[f]))],p,y,z,s)
        d+=ds; row+=1
    for k,lib,nm in(('m',mid,'TOWER'),('h',her,'TOWER_top')): P_,I_,R_,S_=B[k]; ob=instancer(nm,c,lib,P_,I_,R_,S_); n_+=len(P_); _show(ob,TOWER_ON)
    P_,I_,R_,S_=B['c']; ob=instancer('TOWER_climbers',c,clm,P_,I_,R_,S_,offs=lambda g:g.vm('SCALE',g.attr('up','FLOAT_VECTOR'),scale=(g.sec()-25.)),extra=dict(up=(np.array(up0),'FLOAT_VECTOR'))); n_+=len(P_); _show(ob,TOWER_ON)
    dl=np.concatenate([np.linspace(1.9,12,24),np.linspace(12.6,top,50)]); an=np.linspace(0,2*np.pi,40,endpoint=False); V=np.concatenate([np.stack([surf(x,a,max(1-(.62 if x>12 else .34)/float(TW(x)),.50)) for a in an]) for x in dl])+base; V=V+rs.normal(0,.05,V.shape); m=len(an); i=np.arange(len(dl)-1)[:,None]*m; j=np.arange(m); V=np.concatenate([V,[surf(1.6,0,0)+base]]); core=mk_mesh('TOWER_core',V,[np.stack([i+j,i+m+j,i+m+(j+1)%m,i+(j+1)%m],-1).reshape(-1,4),np.stack([(j+1)%m,j,np.full(m,len(V)-1)][::-1],1)],c,mat=_mat('VC_core',lambda m_,n:n.out(n.pbsdf((.010,.005,.003),.9)))); _show(core,TOWER_ON); print('crowd3: tower',n_,'figures'); return n_
def _show(ob,f0,f1=NF):
    """render only between frames f0..f1; the modifier sleeps too, so hidden parts cost nothing"""
    f=np.arange(1,NF+1); on=(f>=f0)&(f<=f1); b=bag(ob)
    for p in('hide_render','hide_viewport'):
        fc=b.fcurves.new(p,index=0)
        for i in [0]+[i for i in range(1,NF) if on[i]!=on[i-1]]: k=fc.keyframe_points.insert(int(f[i]),float(not on[i])); k.interpolation='CONSTANT'
# ------------------------------------------------------------------ army
def hit(H,f,px,py):
    """ground point under pixel (1280x720) of frame f"""
    t=(f-1)/24; o,r,w,u=LAY.axes(t); d=nrm(w*FPX+r*(px*.75-480)+u*(270-py*.75)); s=np.concatenate([np.linspace(1,60,240),np.linspace(60.3,700,900)]); p=o+d*s[:,None]; k=np.nonzero(p[:,2]<H(p[:,0],p[:,1]))[0]; return p[k[0]] if len(k) else None
# ridge warriors that come close to the lens or run chest-deep through the tall grass between 325 and 360: led onto the open ground, away from the camera path. (object, index): (dx, dy, size factor, last frame of the move, where it stands at t0); the move starts at STAGE_FROM
STAGE={('ARMY_2_2',28):(2.6,-.6,.92,344),
 ('ARMY_2_2',32):(3.0,-.4,.92,344),
 ('ARMY_2_2',38):(1.6,0,.95,342),
 ('ARMY_2_2',29):(1.6,0,.95,342),
 ('ARMY_2_2',34):(2.6,.8,.95,350),
 ('ARMY_2_2',31):(-2.3,.6,.92,345),
 ('ARMY_2_1',257):(-2.4,0,.95,344),
 ('ARMY_2_1',259):(-1.8,.4,1.,345),
 ('ARMY_2_1',260):(-2.2,0,1.,352),
 ('ARMY_2_1',266):(-1.6,1.6,1.,354),
 ('ARMY_2_2',36):(-2.8,.6,.95,332),
 ('ARMY_2_2',35):(2.4,.6,.95,332)}
STAGE_AT={('ARMY_2_2',28):(72.40,-401.99),('ARMY_2_2',32):(72.98,-401.61),('ARMY_2_2',38):(73.82,-415.93),('ARMY_2_2',29):(73.79,-403.77),('ARMY_2_2',34):(71.06,-389.39),('ARMY_2_2',31):(71.42,-401.21),('ARMY_2_1',257):(70.99,-401.92),('ARMY_2_1',259):(69.86,-400.46),('ARMY_2_1',260):(69.11,-389.17),('ARMY_2_1',266):(69.16,-384.84),('ARMY_2_2',36):(74.61,-417.75),('ARMY_2_2',35):(75.23,-415.65)}          # where each of them stands at its own t0, to notice a changed layout
OPENING_OFF=182                                          # the opening army has left the picture by then; the last heads at the lower edge sink out of it from 156 on
def staging(name,p):
    o=np.zeros((len(p),3)); k=np.ones(len(p)); e=np.full(len(p),350.)
    if name=='ARMY_2_1' or name=='ARMY_2_2':
        for (n,i),(dx,dy,sf,fe) in STAGE.items():
            if n==name: assert np.hypot(*(p[i,:2]-STAGE_AT[n,i]))<.05,('the ridge layout has changed, STAGE must be redone',n,i,p[i]); o[i,:2]=dx,dy; k[i]=sf; e[i]=fe
    return o,k,e
# more warriors running with the camera along the lower edge, 330-372. World x, y at frame f, turn in degrees, size; straight on in both directions of time. Lanes searched so that nobody comes within 1 m of another ridge warrior
FRONT=[(71.45,-404.75,331,-4.1,1.03),(75.05,-405.20,329,-6.8,1.03),(74.36,-396.22,339,-0.5,1.03),(73.30,-400.05,337,-5.9,1.00),(69.82,-394.57,342,1.7,1.06),(72.63,-392.77,343,6.1,1.02),(67.35,-394.49,344,1.4,1.02),(70.73,-391.07,346,3.6,1.05),(72.98,-389.11,348,3.7,1.05),(71.29,-388.98,349,-5.0,1.06),(69.09,-385.20,354,-3.8,1.03),(71.51,-384.23,355,-2.0,1.04),(64.31,-377.79,357,3.3,1.14),(69.51,-376.26,358,-6.1,1.12),(71.40,-368.49,360,3.6,1.18),(64.88,-366.41,362,2.4,1.18),(73.13,-363.86,363,6.4,1.16),(67.11,-363.23,365,5.8,1.20),(69.91,-358.61,367,6.9,1.18),(71.68,-355.37,370,6.9,1.20)]
FRONT_LOOPS=['s08', 's00', 's06', 's08', 's04', 's02', 's00', 's06', 's08', 's04', 's08', 's00', 's06', 's02', 's08', 's04']
def front(c,lib,info,nph,gr):
    by={i['key']:i for i in info}; F=np.array(FRONT); pk=[by[FRONT_LOOPS[k%len(FRONT_LOOPS)]] for k in range(len(F))]; j=[int(np.argmax(a['tempo'])) for a in pk]; s=F[:,4]; v_=np.array([a['speed']*a['tempo'][i] for a,i in zip(pk,j)])*s; a=np.radians(F[:,3]); d0=np.array([-.2,1.])/math.hypot(.2,1); D=np.stack([d0[0]*np.cos(a)-d0[1]*np.sin(a),d0[0]*np.sin(a)+d0[1]*np.cos(a)],1); z=0*s; n=len(F); mir=np.where(np.arange(n)%3==1,-1,1)
    run=lambda g:g.vm('SCALE',g.attr('vel','FLOAT_VECTOR'),scale=g.sec()-g.attr('t0'))
    ob=instancer('ARMY_2_F',c,lib,np.c_[F[:,:2],z],[i['base']+q for i,q in zip(pk,j)],np.stack([z+.06,z,np.arctan2(D[:,0],-D[:,1])],1),np.stack([s*mir,s,s],1),offs=run,ground=gr,stage=(np.zeros((n,3)),np.ones(n),np.full(n,350.)),extra=dict(vel=(np.c_[D*v_[:,None],z],'FLOAT_VECTOR'),t0=((F[:,2]-1)/24.,'FLOAT'))); _show(ob,207,445); print('crowd3: front runners',n)
def army(c,q,H):
    rs=np.random.RandomState(33); xs=np.arange(-130,215,1.5); ys=np.arange(-500,520,1.5); X,Y=np.meshgrid(xs,ys,indexing='ij'); Z=H(X.ravel(),Y.ravel()); nx,ny=X.shape; i=(np.arange(nx-1)[:,None]*ny+np.arange(ny-1)).ravel(); lc=hidden('_VCsrc'); gr=mk_mesh('_crowd_ground',np.stack([X.ravel(),Y.ravel(),Z],1),np.stack([i,i+ny,i+ny+1,i+1],1),lc)
    nph={2:2 if q<.4 else 3,1:5 if q<.4 else 9,0:7 if q<.4 else 12}; L={2:library('_VCr2','R2_',nph[2],furon=q>.25,tempo=True),1:library('_VCr1','R1_',nph[1],tempo=True),0:library('_VCr0','R0_',nph[0],tempo=True)}; by={k:{i['key']:i for i in L[k][1]} for k in L}; [shade(L[k][0],.42) for k in L]                                     # the clip's soldiers are dark shapes with bright rims

    G_=[]                                                                        # x, y at time t0, heading, t0, flag chance, group
    def add(x,y,dx,dy,t0,fl,g,want=None,sz=None): G_.append((x,y,dx,dy,t0,fl,g,-1 if want is None else want,sz or rs.uniform(1.0,1.22)*(1.12+.33*float(sm(-212,-250,y)) if g==1 else 1.1 if g==3 else 1)))
    def lane(pts,w,n,t0,fl,g,den=1.):
        pts=np.array(pts,float); l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        for _ in range(int(n*den)):
            s=rs.rand()*l[-1]; x=np.interp(s,l,pts[:,0]); y=np.interp(s,l,pts[:,1]); d=nrm(np.array([np.interp(s+4,l,pts[:,0])-np.interp(s-4,l,pts[:,0]),np.interp(s+4,l,pts[:,1])-np.interp(s-4,l,pts[:,1])])+1e-9); o=np.clip(rs.normal(0,.55),-1.5,1.5)*(1+.22*math.sin(s*.11+x*.07)+.16*math.sin(s*.31))*np.interp(s,l,w); a=rs.normal(0,.07); add(x-d[1]*o,y+d[0]*o,d[0]*math.cos(a)-d[1]*math.sin(a),d[0]*math.sin(a)+d[1]*math.cos(a),t0,fl,g)
    k=.35+.65*q
    # valley floor: two columns converging on the tower (positions read from frames 380-480), then the mass beyond it
    # centre lines and widths read from frame 430: two ribbons with a lit lane of about 20 m between them that closes at the tower
    lane([(34,-338),(24,-300),(12,-250),(-2,-209),(-10,-155),(-12,-90),(-14,-28)],[6,6,6.3,5.5,5,5,6],26000*k,17.9,.10,1)
    lane([(84,-300),(66,-262),(53,-240),(46,-205),(22,-150),(10,-80),(2,-24)],[7,7.5,7.7,6.5,5,5,6],26000*k,17.9,.09,1)
    # loose rank on the slope, frame 372: enlarged with distance so that it reads as in the clip, where the ridge reaches further out
    rk=np.array([(40.3,-349.6),(40.6,-342.),(40.5,-332.),(43.,-319.),(44.,-284.),(52.5,-278.)]); rd_=np.array([40.,46,55,66,100,104.])
    for _ in range(78): u_=rs.rand()**.8*5; j_=min(int(u_),4); w_=u_-j_; q_=rk[j_]*(1-w_)+rk[j_+1]*w_; add(q_[0]+rs.normal(0,2.2),q_[1]+rs.normal(0,2.6),-.12+rs.normal(0,.12),1,371/24,.09,4,None,float(np.clip((rd_[j_]*(1-w_)+rd_[j_+1]*w_)/34.,1.,2.)*rs.uniform(.92,1.08)))
    lane([(-62,-262),(-50,-190),(-36,-110),(-26,-40)],[5,6,6,6],2200*k,17.9,.05,1); lane([(108,-262),(92,-180),(66,-90),(40,-10)],[5,6,6,6],2200*k,17.9,.03,1)
    lane([(36,-14),(34,90),(30,210),(24,420)],[16,24,34,46],9000*k,25.,.03,3); lane([(-40,0),(-24,90),(4,200)],[9,14,20],2600*k,25.,.03,3)
    for _ in range(46):                                                       # loose bands between the trees on both flanks
        sd=rs.choice([-1,1]); cx,cy=(rs.uniform(-125,-48) if sd<0 else rs.uniform(98,150)),rs.uniform(-255,-20); m=rs.randint(14,46); [add(cx+rs.normal(0,4.5),cy+rs.normal(0,8),.12*-sd+rs.normal(0,.1),1,17.9,.07,1) for _ in range(int(m*k)+3)]
    # ridge crossed by the camera 12-16 s
    lane([(30,-409),(44,-392),(50,-366),(46,-330)],[7,8,10,13],230*k+45,12.6,.022,2); lane([(64,-416),(68,-396),(66,-372),(54,-336)],[5.5,6,8,12],130*k+25,13.2,.022,2); lane([(92,-404),(88,-380),(74,-340)],[4,6,10],55*k+10,14.3,.022,2)
    # silhouettes against the fires, 1-4 s
    def far(f,px,dist): o,r,w,u=LAY.axes((f-1)/24); d=w*FPX+r*(px*.75-480); return o[:2]+nrm(d[:2])*dist
    for f,x0,x1,d0,d1,n in((48,800,1275,83,97,60),(62,770,1275,82,97,95),(78,720,1275,82,98,80),(94,760,1275,78,96,95),(94,1000,1275,52,66,26),(110,700,1275,82,92,85),(110,780,1275,40,58,30)):
        for _ in range(n): p=far(f,rs.uniform(x0,x1),rs.uniform(d0,d1)); add(p[0],p[1],.8+rs.normal(0,.25),.75+rs.normal(0,.2),(f-1)/24,.07,0)
    AIR={}
    # named foreground warriors, standing where the clip shows them (frames 300, 330, 366-380): NM = loop wanted
    NM=[]
    for f,px,py,w,z_,hx in ((330,300,712,'s08',1.2,0),(330,640,722,'s08',1.0,0),(330,1000,605,'s00',1.05,0),(330,1112,640,'s08',1.02,0),(330,1225,650,'s03',1.0,0),(330,885,615,'s01',1.0,0),(330,745,560,'j01',1.1,0),(330,415,580,'s07',1.12,.2),(330,840,588,'s07',1.05,.05),(330,935,592,'j01',1.15,0),(330,1058,596,'s04',1.12,-.05),(330,800,574,'s00',1.1,.05),(345,1010,625,'j01',1.15,0),(345,860,600,'s07',1.05,0),(300,1145,680,'s00',1.2,0),(300,1032,715,'s08',1.2,0),(380,1095,672,'l00',1.30,.75),(380,866,690,'l01',1.2,.35),(368,640,650,'l00',1.15,.1),(368,760,610,'l01',1.1,.3),(374,560,600,'q00',1.2,0),(352,900,640,'q01',1.2,.1),(270,980,700,'s05',1.1,0),(270,700,715,'s01',1.1,.1),(285,1230,690,'s00',1.15,0)):
        p=hit(H,f,px,py)
        if p is not None: add(p[0],p[1],hx-.05,1,(f-1)/24,0,4,len(NM),z_); NM.append(w)
    G_=np.array(G_); n=len(G_); D=nrm(G_[:,2:4]); t0=G_[:,4]; P0=G_[:,:2]; grp=G_[:,6].astype(int); named=G_[:,7]>=0; vis={0:(0,6.),1:(14.,30.),2:(8.6,18.5),3:(17.,30.),4:(8.6,19.)}
    K0=by[0]; acts={}; [acts.setdefault(i['act'],[]).append(k) for k,i in K0.items() if not i['flag']]; fk=[k for k,i in K0.items() if i['flag']]; aw={'s':.72,'j':.14,'l':.065,'q':.045,'w':.03,'g':.0}; al=[a for a in acts if a in aw]; pr=np.array([aw[a] for a in al]); pr/=pr.sum(); fl=rs.rand(n)<G_[:,5]
    key=np.array([NM[int(G_[i,7])] if named[i] and NM[int(G_[i,7])] in K0 else fk[rs.randint(len(fk))] if fl[i] and fk else (lambda q:q[rs.randint(len(q))])(acts[al[rs.choice(len(al),p=pr)]]) for i in range(n)]); sp0=np.array([K0[k]['speed'] for k in key])*G_[:,8]
    # thin out crowding per group, named ones first
    keep=np.zeros(n,bool); cell={}
    for i in np.argsort(~named,kind='stable'):
        cw=(.62,.80) if grp[i] in(1,3) else (.95,1.2); k_=(grp[i] if grp[i]!=4 else 2,int(P0[i,0]//cw[0]),int(P0[i,1]//cw[1]))
        if named[i] or k_ not in cell: cell[k_]=1; keep[i]=True
    slope=(grp==1)&(P0[:,1]<-262); rank=np.sin(P0[:,1]*.55+1.6*np.sin(P0[:,0]*.13))+.7*np.sin(P0[:,0]*.21+P0[:,1]*.09); keep&=~slope|(rank>.95)&(rs.rand(n)<.30)
    fc={}
    for i in np.nonzero(fl&keep)[0]:
        fs_=3.6 if grp[i]==1 else 5.; k_=(grp[i],int(P0[i,0]//fs_),int(P0[i,1]//fs_))
        if any((k_[0],k_[1]+a,k_[2]+b) in fc for a in(-1,0,1) for b in(-1,0,1)): fl[i]=False; key[i]=acts['s'][rs.randint(len(acts['s']))]
        else: fc[k_]=1
    sp0=np.array([K0[k]['speed'] for k in key])*G_[:,8]; dm=np.full(n,1e9)
    for f in range(0,NF,4):
        p=P0+D*(sp0*(T[f]-t0))[:,None]; on=np.array([vis[g][0]<=T[f]<=vis[g][1] for g in grp]); d=np.hypot(np.hypot(p[:,0]-LAY.CAM[f,0],p[:,1]-LAY.CAM[f,1]),np.maximum(LAY.CAM[f,2]-1.7-H(p[:,0],p[:,1],False),0)); dm=np.where(on,np.minimum(dm,d),dm)
    keep&=np.where(grp==2,(dm>6.5)&((dm>16.)|(rs.rand(n)<.28)),dm>6.)|(named&(dm>1.5)); lev=np.where(dm<17,2,np.where(dm<85,1,0)); lev=np.where((lev==2)&~np.isin(key,list(by[2])),1,lev); tot=0; dust=[]; FL=[]
    for g in range(4):
        for lv in(0,1,2):
            m=np.nonzero(keep&((grp==g)|((grp==4)&(g==2)))&(lev==lv))[0]
            if not len(m): continue
            lib=L[lv][0]; pk=[by[lv][k] for k in key[m]]; j=(3*np.floor(P0[m,0]/1.6).astype(int)+5*np.floor(P0[m,1]/1.9).astype(int)+rs.randint(0,2,len(m)))%nph[lv];                          # neighbours never share a phase
            for q_,i in enumerate(m):
                if named[i] and int(G_[i,7]) in AIR: a=pk[q_]; u_=np.array([(a['rate']*a['tempo'][x]*(AIR[int(G_[i,7])]-1)/24+PHASE(L[lv][1].index(a),x,nph[lv]))%1 for x in range(nph[lv])]); j[q_]=int(np.argmin(np.abs(u_-.38)))
            s=G_[m,8]; sp=np.array([a['speed']*a['tempo'][q_] for a,q_ in zip(pk,j)])*s; wv=np.where(sp>1,rs.uniform(.12,.55,len(m)),0); pd=np.stack([-D[m,1]*wv,D[m,0]*wv,0*wv],1); ph=rs.uniform(0,6.283,len(m)); om=2*np.pi/rs.uniform(2.6,5.,len(m))
            # weave: sideways sine that is zero at t0, so that everybody still passes the point read from the clip
            weave=lambda g_:g_.vm('ADD',g_.vm('SCALE',g_.attr('vel','FLOAT_VECTOR'),scale=g_.sec()-g_.attr('t0')),g_.vm('SCALE',g_.attr('side','FLOAT_VECTOR'),scale=((g_.sec()-g_.attr('t0'))*g_.attr('om')+g_.attr('wp')).sin()-g_.attr('wp').sin()))
            ob=instancer('ARMY_%d_%d'%(g,lv),c,lib,np.concatenate([P0[m],0*P0[m,:1]],1),[a['base']+q_ for a,q_ in zip(pk,j)],np.stack([0*s,0*s,np.arctan2(D[m,0],-D[m,1])],1),np.stack([s*rs.uniform(.94,1.08,len(m))*np.where((rs.rand(len(m))<.5)&~np.array([bool(a['flag']) for a in pk]),-1,1),s,s],1),offs=weave,ground=gr,stage=staging('ARMY_%d_%d'%(g,lv),np.concatenate([P0[m],0*P0[m,:1]],1)),sink=g==0,extra=dict(vel=(np.concatenate([D[m]*sp[:,None],0*sp[:,None]],1),'FLOAT_VECTOR'),t0=(t0[m],'FLOAT'),side=(pd,'FLOAT_VECTOR'),wp=(ph,'FLOAT'),om=(om,'FLOAT'))); f0,f1=int(vis[g][0]*24)+1,min(int(vis[g][1]*24)+1,NF) if g else OPENING_OFF; _show(ob,f0,f1); tot+=len(m)
            for q_,a in enumerate(pk):
                if a['flag']: i=m[q_]; hx_,hy_,hz_=a['hand']; y_=math.atan2(D[i,0],-D[i,1]); FL.append((g,P0[i]+s[q_]*np.array([hx_*math.cos(y_)-hy_*math.sin(y_),hx_*math.sin(y_)+hy_*math.cos(y_)]),D[i]*sp[q_],pd[q_],t0[i],ph[q_],om[q_]))
            if g in(1,2): i_=np.nonzero((sp>1)&(rs.rand(len(m))<{0:.10,1:.55,2:.9}[lv]))[0]; dust.append((P0[m][i_],D[m][i_]*sp[i_][:,None],t0[m][i_],s[i_],np.full(len(i_),g)))
    front(c,L[2][0],L[2][1],nph[2],gr)
    if FL:
        import props; fl_=hidden('_VCflags')
        for i in range(12): sub=bpy.data.collections.new('_VCflag_%02d'%i); fl_.children.link(sub); sundisc(props); props.flag(i%6,phase=i*53.+11*(i//6),carried=True,coll=sub,lo=True,step=6.5+.35*(i%5))
        for g in range(4):
            Q=[f for f in FL if f[0]==g]; k_=len(Q)
            if not k_: continue
            w3=lambda j_:np.array([[*f[j_],0.] for f in Q]); sz=rs.uniform(.74,1.0,k_) if g in(1,3) else rs.uniform(.50,.72,k_); ob=instancer('ARMY_flags_%d'%g,c,fl_,w3(1),rs.permutation(np.arange(k_)%12),np.stack([rs.normal(0,.07,k_),rs.normal(0,.09,k_),rs.normal(-.10,.22,k_)],1),sz,offs=weave,ground=gr,sink=g==0,stage=staging('flags',w3(1)),lift=.42,extra=dict(vel=(w3(2),'FLOAT_VECTOR'),side=(np.array([f[3] for f in Q]),'FLOAT_VECTOR'),t0=(np.array([f[4] for f in Q]),'FLOAT'),wp=(np.array([f[5] for f in Q]),'FLOAT'),om=(np.array([f[6] for f in Q]),'FLOAT'))); _show(ob,int(vis[g][0]*24)+1,min(int(vis[g][1]*24)+1,NF) if g else OPENING_OFF)
        print('crowd3: army flags',len(FL))
    if q>.15 and dust: dusty(c,gr,*[np.concatenate(x) for x in zip(*dust)],rs)
    print('crowd3: army',tot,'agents; sprint/jog/leap/quad/stand',[int((keep&np.char.startswith(key.astype(str),a)).sum()) for a in 'sjlqw'],'levels',[int((keep&(lev==l)).sum()) for l in(0,1,2)]); return tot
def valleyflags(k):
    """second set of the crowd flags with cloth and ribbon at k times the brightness; own mesh data, so the ridge flags and the lens pennants keep their colours"""
    c=bpy.data.collections.get('_VCflags_v')
    if c: return c
    import props; c=hidden('_VCflags_v')
    for i in range(12): sub=bpy.data.collections.new('_VCflagv_%02d'%i); c.children.link(sub); sundisc(props); props.flag(i%6,phase=i*53.+11*(i//6),carried=True,coll=sub,lo=True,step=6.5+.35*(i%5))
    for o in c.all_objects:
        if o.type=='MESH': o.data=o.data.copy()
    shade(c,k,dry=True,skip={m.name.lower() for o in c.all_objects for m in o.data.materials if m and not any(w in m.name for w in('flagcloth','ribbon'))}); shade(c,.15,dry=True)
    for m in {m for o in c.all_objects for m in o.data.materials if m}: m.name=m.name.split('_dk')[0]+'_valley'          # own names: shade() goes by names, and the lens pennants need theirs free
    return c
# ------------------------------------------------------------------ the valley shot, visible from 245, before the camera turns to it
# centre lines and half widths read from the clip at 385, 400, 415, 440 and 480 through the solved camera; they lie inside env.LANES. x, y, half width
VPATH=dict(L=[(34,-345,8),(29,-300,9),(21,-262,11),(14,-228,11),(6,-190,9.5),(0,-155,8.5),(-2,-120,7),(-5,-80,6.5),(-2,-45,7),(6,-10,9),(16,40,16),(20,130,26),(18,300,34),(18,470,40)],
           R=[(88,-330,9),(80,-295,10),(68,-260,11.5),(59,-228,11.5),(46,-192,9.5),(29,-150,8),(21,-120,7.5),(15,-85,7.5),(15,-50,8),(22,-10,9),(36,40,16),(44,130,26),(40,300,34),(36,470,40)],
           W=[(-110,-206,7),(-80,-218,7),(-50,-232,7),(-24,-243,7.5),(2,-250,7.5),(13,-232,8),(6,-190,8),(0,-155,7),(-2,-120,6)],
           F=[(45,-398,2.5),(41,-374,2.5),(35.5,-352,2.5),(37,-335,3),(41,-317,3.5),(46,-303,4),(51.5,-289,4.5),(56,-272,5.5),(60,-250,6.5),(56,-224,7),(45,-190,7),(29,-150,6)],
           M=[(47,-285,11),(42,-262,11.5),(36,-228,10.5),(26,-190,9.5),(15.5,-150,7),(9.5,-120,5.5),(5,-85,5.5),(6,-50,6),(14,-10,9),(26,40,16),(32,130,26),(30,300,34),(28,470,40)])
VT0=(400-1)/24.
def valley(c,q,H,gr,seed=512):
    """two loose columns of large, near-black runners on curved paths, the wing that joins from the left and the row in the foreground. Own random numbers: nothing before frame 336 depends on this"""
    rs=np.random.RandomState(seed); nph={1:5 if q<.4 else 9,0:6 if q<.4 else 10}; slow=.85
    L={1:library('_VVr1','R1_',nph[1],tempo=True,slow=slow),0:library('_VVr0','R0_',nph[0],tempo=True,slow=slow)}; [shade(L[k][0],VDARK,dry=True) for k in L]; by={k:{i['key']:i for i in L[k][1]} for k in L}
    # paths as one curve object, a spline each; the radius carries the half width
    cu=bpy.data.curves.new('_VVpaths','CURVE'); cu.dimensions='3D'; po=bpy.data.objects.new('_VVpaths',cu); hidden('_VCsrc').objects.link(po); PT={}
    for n_,k in enumerate(VPATH):
        a=np.array(VPATH[k],float); l=np.r_[0,np.cumsum(np.hypot(*np.diff(a[:,:2],axis=0).T))]; s=np.arange(0,l[-1],2.); X=np.stack([gsmooth(np.interp(s,l,a[:,i]),7./48.) for i in range(3)],1); sp=cu.splines.new('POLY'); sp.points.add(len(X)-1); sp.points.foreach_set('co',np.c_[X[:,:2],0*s,0*s+1].astype(np.float32).ravel()); sp.points.foreach_set('radius',X[:,2].astype(np.float32)); PT[k]=(n_,np.r_[0,np.cumsum(np.hypot(*np.diff(X[:,:2],axis=0).T))],X)
    A=[]                                                                         # path, s at VT0, lateral -1..1, scale, flag, lean
    def noise2(x,y): return np.sin(x*.31+1.7*np.sin(y*.17))+np.sin(y*.23+1.3*np.sin(x*.21+2.))+.6*np.sin(x*.77-y*.53)
    taken={}
    def where(a):
        n_=int(a[0]); l,X=n_l[n_],X_l[n_]; s,o=a[1],a[2]; x,y,w=[np.interp(s,l,X[:,i]) for i in range(3)]; t_=np.array([np.interp(s+2,l,X[:,i])-np.interp(s-2,l,X[:,i]) for i in(0,1)]); t_/=np.hypot(*t_)+1e-9; return np.array([x-t_[1]*o*w,y+t_[0]*o*w])
    n_l=[PT[k][1] for k in PT]; X_l=[PT[k][2] for k in PT]
    def fill(k,s0,s1,gap,size,cut,fgap,lean=0.,lat=None,every=1.):
        """dart throwing along a path: gap(y) = least distance between two bodies, size(y), clumps with holes where the noise is under cut"""
        n_,l,X=PT[k]; got=[]; cells={}; G_=lambda p,g:(int(p[0]//g),int(p[1]//g)); fl_=[]; m=0; gmin=2.4
        for _ in range(int(70000*every*(s1-s0)/600)):
            s=rs.uniform(s0,s1); o=np.clip(rs.normal(0,.60),-1.35,1.35) if lat is None else lat(); x,y,w=[np.interp(s,l,X[:,i]) for i in range(3)]; t_=np.array([np.interp(s+2,l,X[:,i])-np.interp(s-2,l,X[:,i]) for i in(0,1)]); t_/=np.hypot(*t_)+1e-9; p=np.array([x-t_[1]*o*w,y+t_[0]*o*w]); g=gap(y)
            if noise2(*p)<cut-.9*max(0,1-abs(o)*1.2): continue
            ce=G_(p,gmin); R_=int(np.ceil(g/gmin))
            if any(np.hypot(*(p-b))<g for i in range(-R_,R_+1) for j in range(-R_,R_+1) for b in cells.get((ce[0]+i,ce[1]+j),())): continue
            if taken and any(np.hypot(*(p-b))<2.3 for i in(-1,0,1) for j in(-1,0,1) for b in taken.get((ce[0]+i,ce[1]+j),())): continue
            cells.setdefault(ce,[]).append(p); fg=fgap(y); f=fg<900 and (y>-214 or np.sin(p[0]*.33+1.9*np.sin(p[1]*.21+1.))+np.sin(p[1]*.29+n_*2.)>.05) and all(np.hypot(*(p-b))>fg for b in fl_)
            if f: fl_.append(p)
            A.append((n_,s,o,size(y)*rs.uniform(.88,1.12),f,lean)); m+=1
        print('crowd3: valley',k,m,'figures',len(fl_),'flags')
    Sof=lambda k,y:float(PT[k][1][np.argmin(np.abs(PT[k][2][:,1]-y))])
    size=lambda y:np.interp(y,[-262,-228,-204,-150,-90,0,400],[2.75,2.6,1.95,1.65,1.5,1.65,2.5]); gap=lambda y:np.interp(y,[-262,-228,-204,-150,-60,0,150,400],[3.3,3.2,2.6,2.4,2.8,4.4,7.,11.])
    fgap=dict(L=lambda y:np.interp(y,[-262,-218,-210,-150,-60,100,400],[3.5,3.6,15.,24.,45.,90.,90.]),R=lambda y:np.interp(y,[-262,-218,-210,-150,-60,100,400],[4.6,4.8,17.,28.,50.,90.,90.]))
    for k,y_ in(('L',-277),('R',-270)): fill(k,Sof(k,y_),PT[k][1][-1]-12,gap,size,-.05,fgap[k])
    fill('W',float(np.interp(-36,PT['W'][2][:,0],PT['W'][1])),float(PT['W'][1][np.argmin(PT['W'][2][:,1])])+8,lambda y:2.8,lambda y:2.3,-.3,lambda y:4.2)
    i0=lambda y:float(PT['F'][1][np.argmin(np.abs(PT['F'][2][:,1]-y))]); fill('F',i0(-312),i0(-262),lambda y:np.interp(y,[-310,-280],[4.7,4.3]),lambda y:np.interp(y,[-330,-300,-275,-255],[2.8,3.1,3.1,2.7]),-.7,lambda y:999.,.16)
    def populate(A,tag):
      nonlocal rs
      A=np.array(A); n=len(A); K=by[0]; act={}; [act.setdefault(i['act'],[]).append(k) for k,i in K.items() if not i['flag'] and k in by[1]]; fk=[k for k,i in K.items() if i['flag'] and k in by[1]]
      w={'s':.80,'j':.10,'l':.07,'q':.03}; al=[a for a in w if a in act]; pr=np.array([w[a] for a in al]); pr/=pr.sum(); NARROW=[k for k in act['s'] if k in('s00','s02','s04','s06','s07','s08')]; near=A[:,1]<np.array([Sof(list(PT)[int(i)],-195) if int(i)<2 else 1e9 for i in A[:,0]])      # seen large from behind, wide poses look like dancing
      key=np.array([fk[rs.randint(len(fk))] if a[4] else NARROW[rs.randint(len(NARROW))] if nr else (lambda z:z[rs.randint(len(z))])(act[al[rs.choice(len(al),p=pr)]]) for a,nr in zip(A,near)])
      keyL=list(PT); n_l=[PT[k][1] for k in keyL]; X_l=[PT[k][2] for k in keyL]
      # detail level by the tallest a figure ever gets on screen
      sp0=np.array([K[k]['speed'] for k in key])*slow*A[:,3]; tall=np.zeros(n)
      for f in range(340,NF,6):
          s=A[:,1]+sp0*((f-1)/24-VT0); p=np.zeros((n,3))
          for i in range(len(keyL)):
              m=A[:,0]==i; p[m,0],p[m,1]=[np.interp(s[m],n_l[i],X_l[i][:,j]) for j in(0,1)]
          p[:,2]=H(p[:,0],p[:,1],False)+1.; a=LAY.P((f-1)/24,p); on=(a[:,2]>1)&(a[:,0]>-80)&(a[:,0]<1040)&(a[:,1]<640); tall=np.where(on,np.maximum(tall,1.7*A[:,3]*FPX*4/3/np.maximum(a[:,2],1)),tall)
      lev=np.where(tall>26,1,0); FL=[]
      # nobody is switched on or climbs into place: the whole army is running from 245 on, before the valley comes into view
      f0=np.zeros(n); GS=(A[:,0]==3).astype(float)
      for i in range(len(keyL)): m=np.nonzero(A[:,0]==i)[0]; GS[m]=np.where(np.interp(A[m,1]+sp0[m]*(290/24.-VT0),n_l[i],X_l[i][:,1])<-332,1.,GS[m])          # whoever is still on the ridge at 290 is as tall as the ridge warriors until 285, full size at 365
      # front row at 385, x 480-620 of 1280: four bodies fewer. They stay under the ground, so that all later random numbers and everybody else remain the same
      s=A[:,1]+sp0*(384/24.-VT0); j=np.nonzero(A[:,0]==3)[0]; x,y,w=[np.interp(s[j],n_l[3],X_l[3][:,i]) for i in range(3)]; tx,ty=[np.interp(s[j]+1,n_l[3],X_l[3][:,i])-np.interp(s[j]-1,n_l[3],X_l[3][:,i]) for i in(0,1)]; l_=np.hypot(tx,ty)+1e-9; x,y=x-ty/l_*A[j,2]*w,y+tx/l_*A[j,2]*w; px=LAY.P(384/24.,np.stack([x,y,H(x,y,False)],1))[:,0]*4/3; j=j[(px>470)&(px<630)][np.argsort(px[(px>470)&(px<630)])]; print('crowd3: valley, front row at x 470-630 in 385:',len(j),'of which taken out:',len(j[1::2][:4])); f0[j[1::2][:4]]=1e6
      def path(g,hand=None):
          """moving position on the path: s, side step, slow weave; returns position, heading"""
          t=g.sec()-VT0; s=g.attr('s0')+g.attr('v')*t; cv=g.node('GeometryNodeObjectInfo',{'Object':po},out='Geometry'); sc_=g.t.nodes.new('GeometryNodeSampleCurve'); sc_.mode='LENGTH'; sc_.data_type='FLOAT'; I=lambda nm:next(i for i in sc_.inputs if i.name==nm and i.enabled)
          g.link(cv,sc_.inputs[0]); g.link(g.node('GeometryNodeInputRadius'),I('Value')); g.link(s,I('Length')); g.link(g.attr('pi','INT'),I('Curve Index')); O=lambda nm:S(g,next(o for o in sc_.outputs if o.name==nm and o.enabled))
          x,y,_=g.sep(O('Position')); tx,ty,_=g.sep(O('Tangent')); before=s.min(0.); x=x+tx*before; y=y+ty*before; gone=((s-g.attr('sl')+16.)/14.).clamp(); wv=((g.sec()-VT0)*g.attr('om')+g.attr('wp')).sin()-g.attr('wp').sin(); off=g.attr('o')*O('Value')+wv*g.attr('wa'); yaw=tx._m('ARCTAN2',ty*-1.)+g.attr('dy'); x=x-ty*off; y=y+tx*off
          if hand: hx,hy=g.attr('hx'),g.attr('hy'); cy,sy=yaw.cos(),yaw.sin(); x=x+hx*cy-hy*sy; y=y+hx*sy+hy*cy; x=x+g.attr('ox'); y=y+g.attr('oy')
          hz=snapto(g,gr,x,y,tx,ty)-EASE(gone)*12.; return x,y,hz,yaw
      def place(name,lib,A_,extra,hand=None):
          m_=len(A_['s0']); me=bpy.data.meshes.new(name); me.vertices.add(m_); ob=bpy.data.objects.new(name,me); c.objects.link(ob); [attr(ob,k_,np.asarray(d),'INT' if k_ in('ix','pi') else 'FLOAT_VECTOR' if k_=='sc' else 'FLOAT') for k_,d in {**A_,**extra}.items()]
          g=G(name); x,y,hz,yaw=path(g,hand); geo=g.node('GeometryNodeSetPosition',{'Geometry':g.inp,'Position':g.vec(x,y,hz+g.attr('dz')-g.attr('sk')*(g.attr('f0')>0.)*10.)}); rot=g.vec(g.attr('rx'),g.attr('ry'),g.attr('ro') if hand else yaw); ci=g.node('GeometryNodeCollectionInfo',{'Collection':lib,'Separate Children':True,'Reset Children':True})
          g.out(g.node('GeometryNodeInstanceOnPoints',{'Points':geo,'Instance':ci,'Pick Instance':True,'Instance Index':g.attr('ix','INT'),'Rotation':rot,'Scale':g.vm('SCALE',g.attr('sc','FLOAT_VECTOR'),scale=1.-g.attr('gs')*.55*(1.-EASE(((g.frame()+1.-285.)/80.).clamp())))})); g.apply(ob); _show(ob,VALLEY_ON,NF); return ob
      for lv in(0,1):
          m=np.nonzero(lev==lv)[0]
          if not len(m): continue
          pk=[by[lv][k] for k in key[m]]; j=rs.randint(0,nph[lv],len(m)); s=A[m,3]; tm=np.array([a['tempo'][x] for a,x in zip(pk,j)]); v_=np.array([a['speed'] for a in pk])*tm*s; fl=A[m,4]>0; mir=np.where((rs.rand(len(m))<.5)&~fl,-1,1)
          at=dict(pi=A[m,0].astype(int),s0=A[m,1],o=A[m,2],v=v_,wa=rs.uniform(.1,.5,len(m)),wp=rs.uniform(0,6.283,len(m)),om=2*np.pi/rs.uniform(2.8,5.,len(m)),dy=rs.normal(0,.10,len(m)),sl=np.array([n_l[int(i)][-1] for i in A[m,0]]),f0=f0[m],sk=2.8*s,gs=GS[m])
          place('VALLEY_%d'%lv+tag,L[lv][0],at,dict(ix=[a['base']+x for a,x in zip(pk,j)],sc=np.stack([s*rs.uniform(1.,1.15,len(m))*mir,s,s],1),dz=.20-.035*s,rx=A[m,5]+rs.normal(.10,.03,len(m)),ry=0*s))
          for a,i in zip(pk,np.arange(len(m))):
              if a['flag']: FL.append([at[k_][i] for k_ in('pi','s0','o','v','wa','wp','om','dy','f0','sk','sl')]+[a['hand'][0]*s[i],a['hand'][1]*s[i],s[i]])
      if FL:
          # cloth about one body height wide, tip at 1.4-1.7 body heights: the lower pole end is under the ground; slanted poles still pass through the hand
          F_=np.array(FL); m=len(F_); at={k_:F_[:,i] for i,k_ in enumerate(('pi','s0','o','v','wa','wp','om','dy','f0','sk','sl'))}; at['pi']=at['pi'].astype(int); B_=F_[:,13]; sz=B_*rs.uniform(.36,.54,m); top=B_*rs.uniform(2.05,2.55,m); rx,ry=rs.normal(-.16,.20,m),rs.normal(.05,.22,m); dz=top-6.78*sz*np.cos(rx)*np.cos(ry); d_=1.05*B_-dz
          place('VALLEY_flags'+tag,valleyflags(VFLAG),at,dict(ix=rs.permutation(np.arange(m)%12),sc=np.stack([sz]*3,1),dz=dz,rx=rx,ry=ry,ro=rs.normal(-.10,.30,m),hx=F_[:,11],hy=F_[:,12],ox=-np.tan(ry)*d_,oy=np.tan(rx)*d_),hand=True)
      print('crowd3: valley',n,'figures, levels',[int((lev==l).sum()) for l in(0,1)],'flags',len(FL)); return n
    n=populate(A,'')
    for a in A: p=where(a); taken.setdefault((int(p[0]//2.4),int(p[1]//2.4)),[]).append(p)
    rs=np.random.RandomState(seed+1); A=[]; none=lambda y:999.
    loose=lambda y:np.interp(y,[-285,-200,-150,-60,0,150,400],[4.2,3.9,3.6,4.2,6.,9.,14.]); fill('M',0.,PT['M'][1][-1]-12,loose,size,1.25,lambda y:np.interp(y,[-262,-218,-210,-100],[14.,15.,30.,60.]),lat=lambda:rs.choice([-1,1])*rs.uniform(.30,1.2)**.6,every=.35)
    for k,y_ in(('L',-277),('R',-270)): fill(k,Sof(k,y_),PT[k][1][-1]-12,loose,size,.55,none,lat=lambda:rs.choice([-1,1])*(1.15+abs(rs.normal(0,.38))),every=.4)
    return n+populate(A,'b')
VALLEY_ON=238; VDARK=.085; VFLAG=.60                                      # brightness of the bodies and of the flag cloth, relative to the library; the cloth is measured against the clip's reds

def drop_far(c):
    """the old small figures of the valley (groups 1 and 3): army() still lays them out so that the ridge and the storm keep their random numbers, then they are replaced by valley()"""
    for o in list(c.all_objects):
        if o.name.split('.')[0] in('ARMY_dust1','ARMY_flags_1','ARMY_flags_3') or o.name.startswith(('ARMY_1_','ARMY_3_')): me=o.data; bpy.data.objects.remove(o); me.users or bpy.data.meshes.remove(me)
LEAP=[('R1_s00',1.25,.42,.42,-.55,1,[(344,1044,690,46.),(348,1040,590,42.),(351,1038,535,39.),(354,1038,500,36.),(358,1040,482,31.),(363,1031,502,26.),(368,1027,530,21.8),(372,1035,552,19.6),(376,1066,590,16.),(380,1134,672,12.6),(383,1200,760,10.6),(386,1290,880,9.),(389,1420,1040,7.6)]),
      ('R1_s04',1.2,.90,.42,-.30,-1,[(346,908,700,56.),(350,905,610,51.),(354,902,555,47.),(359,898,530,41.),(364,892,545,36.),(368,885,555,33.4),(372,874,572,31.),(376,880,606,26.5),(379,868,660,22.),(382,874,780,18.),(385,890,960,15.)]),
      ('R1_s00',1.2,.93,.42,-.15,1,[(345,846,720,49.),(349,840,632,44.),(353,834,582,40.),(357,828,562,36.),(364,820,588,29.),(372,800,620,24.),(376,784,668,21.),(380,750,728,18.),(384,700,820,15.),(388,630,960,12.5)])]
def leapers(c):
    """the three seen in mid air against the haze at frames 356-388, feet on the track read from the clip: (frame, foot px, py in 1280x720, distance)"""
    src,fur=load(['R1_']); L={o.name.split('.')[0]:o for o in src}; shade(type('C',(),dict(all_objects=[L[k[0]] for k in LEAP]))(),VDARK,dry=True)
    for k,(nm,s,u0,rate,yaw,mir,tr) in enumerate(LEAP):
        t0=371/24; o=mount(L[nm],fur,c,'LEAPER_%d'%k,u0-rate*t0,rate); hz=float(np.array([x for x in _means(L[nm],u0)])[2]); a=np.array(tr,float); fs=np.arange(int(a[0,0]),int(a[-1,0])+1); x,y,d=[_curve(fs,a[:,[0,i]],.08) for i in(1,2,3)]
        W=np.array([U((f-1)/24,x_*.75,y_*.75,d_) for f,x_,y_,d_ in zip(fs,x,y,d)]); W[:,2]-=hz*s; W=np.concatenate([np.repeat(W[:1],fs[0]-1,0),W,np.repeat(W[-1:],NF-fs[-1],0)]); bake(o,'location',W); o.scale=(s*mir,s,s); o.rotation_euler=(.10,0,math.pi+yaw); _show(o,int(fs[0]),int(fs[-1]))
def _means(o,u):
    """lowest point of a loop at phase u"""
    n=len(o.data.vertices); r=lambda a:(lambda x:(a.data.foreach_get('vector',x),x.reshape(-1,3))[1])(np.empty(n*3,np.float32)); X=np.empty(n*3,np.float32); o.data.vertices.foreach_get('co',X); X=X.reshape(-1,3).copy()
    for k in range(1,int(o['K'])+1): X+=r(o.data.attributes['a%d'%k])*math.cos(2*math.pi*k*u)+r(o.data.attributes['b%d'%k])*math.sin(2*math.pi*k*u)
    return X.min(0)
def _dustmat(m,n):
    tc=n.n('TexCoord',out='Object'); x,_,z=n.sep(tc); r=n.n('ObjectInfo',out='Random'); ag=n.attr('age'); ag.n.attribute_type='INSTANCER'; p=n.vec(x*1.5+r*61.,z*1.5+r*37.,ag*.6+r*11.); nz=n.noise(p,1.7,6,.62,.5); rr=(x*x+z*z)._m('SQRT'); al=(n.mr(rr,.12,.50,1.,0.)*n.mr(nz,.34,.68)*n.mr(ag,0.,.10)*n.mr(ag,.25,1.,1.,0.)*.42).clamp(); c=(.36,.23,.11); sh=n.n('MixShader',{0:.75,1:n.n('BsdfDiffuse',{'Color':c}),2:n.n('BsdfTranslucent',{'Color':c})}); n.out(n.n('MixShader',{0:al,1:n.n('BsdfTransparent'),2:sh}))
def dusty(c,gr,P0,V,t0,s,g,rs,life=1.15,per=3):
    """puffs thrown up behind running feet, left where they were kicked, carried by the storm wind toward world -X"""
    m=_mat('VC_dust',_dustmat); lib=hidden('_VCdust'); mk_mesh('_VCpuff',np.array([(-.5,0,-.5),(.5,0,-.5),(.5,0,.5),(-.5,0,.5)],float),np.array([[0,1,2,3]]),lib,mat=m)
    for k,f0,f1 in((1,336,640),(2,206,445)):
        i=np.repeat(np.nonzero(g==k)[0],per); n=len(i)
        if not n: continue
        off=(np.tile(np.arange(per),n//per)/per+rs.rand(n)*.3); me=bpy.data.meshes.new('DUST'); me.vertices.add(n); me.vertices.foreach_set('co',np.concatenate([P0[i],0*P0[i,:1]],1).astype(np.float32).ravel()); ob=bpy.data.objects.new('ARMY_dust%d'%k,me); c.objects.link(ob); attr(ob,'vel',np.concatenate([V[i],0*V[i,:1]],1),'FLOAT_VECTOR'); attr(ob,'t0',t0[i]); attr(ob,'o',off); attr(ob,'sz',s[i]*rs.uniform(.55,1.25,n)); attr(ob,'jx',rs.normal(0,.22,n)); attr(ob,'jy',rs.normal(0,.30,n))
        gg=G('dust%d'%k); t=gg.sec(); u=t/life+gg.attr('o'); age=u.fract(); tb=t-age*life; sd=u.floor()*1.7+gg.attr('jx')*40.; pos=gg.vm('ADD',gg.node('GeometryNodeInputPosition'),gg.vm('SCALE',gg.attr('vel','FLOAT_VECTOR'),scale=tb-gg.attr('t0'))); x,y,_=gg.sep(pos); x=x+gg.attr('jx')+sd.sin()*.15-age*age*1.5; y=y+gg.attr('jy')+age*.4; rc=gg.t.nodes.new('GeometryNodeRaycast'); rc.data_type='FLOAT'; I=lambda n_:next(q for q in rc.inputs if q.name==n_); gg.link(gg.node('GeometryNodeObjectInfo',{'Object':gr},out='Geometry'),rc.inputs[0]); gg.link(gg.vec(x,y,400.),I('Source Position')); gg.link((0,0,-1),I('Ray Direction')); gg.link(900.,I('Ray Length')); hz=gg.sep(S(gg,next(q for q in rc.outputs if q.name=='Hit Position')))[2]
        size=gg.attr('sz')*(.35+age._m('SQRT')*1.55); cam=gg.node('GeometryNodeObjectInfo',{'Object':bpy.context.scene.camera},out='Location') if bpy.context.scene.camera else gg.vec(0.,-1000.,0.); cx,cy,_=gg.sep(cam); yaw=(cy-y)._m('ARCTAN2',cx-x)+math.pi/2; geo=gg.node('GeometryNodeSetPosition',{'Geometry':gg.inp,'Position':gg.vec(x,y,hz+size*.30+age*.35)}); st=gg.t.nodes.new('GeometryNodeStoreNamedAttribute'); st.data_type='FLOAT'; st.domain='INSTANCE'; ins=gg.node('GeometryNodeInstanceOnPoints',{'Points':geo,'Instance':gg.node('GeometryNodeCollectionInfo',{'Collection':lib}),'Rotation':gg.vec(0.,0.,yaw),'Scale':gg.vec(size*1.25,size,size)})
        cp=gg.node('GeometryNodeCaptureAttribute',{'Geometry':geo}) if False else None; geo2=gg.t.nodes.new('GeometryNodeStoreNamedAttribute'); geo2.data_type='FLOAT'; geo2.domain='POINT'; next(q for q in geo2.inputs if q.name=='Name').default_value='age'; gg.link(geo,geo2.inputs[0]); gg.link(age,next(q for q in geo2.inputs if q.name=='Value' and q.enabled)); gg.link(S(gg,geo2.outputs[0]),ins.n.inputs[0]); gg.t.nodes.remove(st); gg.out(ins); gg.apply(ob); ob.visible_shadow=False; _show(ob,f0,f1)
# ------------------------------------------------------------------ big flags crossing the lens
TRACK=[  # keys (frame, pole-top x, y, width of the cloth on screen) read from the clip in 1280x720, then the fly length in metres. First and last key of every track lie outside the picture: no flag may appear or vanish in view
 ([(213,1420,615,62),(220,1310,608,66),(223,1275,605,70),(226,1240,600,72),(229,1205,598,75),(232,1170,592,78),(235,1135,585,82),(238,1092,580,88),(241,1045,565,92),(245,978,558,100),(250,868,540,112),(255,735,525,135),(260,555,480,160),(265,250,440,215),(268,-20,420,250),(270,-240,400,280)],2.4),
 ([(205,1480,628,60),(210,1400,625,66),(214,1330,622,74),(217,1270,616,80),(220,1222,605,83),(223,1170,600,86),(226,1122,590,90),(229,1058,580,96),(232,998,570,102),(235,920,558,110),(238,838,545,118),(241,745,530,126),(245,580,510,140),(250,300,470,175),(253,90,430,205),(255,-80,405,230),(257,-300,380,260)],2.3),
 ([(210,1470,652,72),(215,1345,642,78),(220,1242,632,82),(223,1188,638,84),(226,1138,628,87),(229,1072,622,92),(232,1002,610,97),(235,925,605,104),(238,838,602,112),(241,735,590,120),(245,560,575,135),(250,240,545,170),(253,10,520,200),(255,-160,500,225),(256,-260,490,240)],2.3),
 ([(204,1620,648,158),(207,1452,645,162),(209,1352,642,165),(211,1256,636,167),(213,1168,632,168),(215,1072,628,168),(217,968,622,168),(220,800,612,168),(223,590,600,170),(226,322,580,178),(228,115,565,190),(230,-100,550,205),(231,-215,540,215)],1.55),
 ([(208,1600,652,150),(211,1420,646,152),(213,1320,642,154),(215,1218,640,155),(217,1128,638,157),(220,1000,632,162),(223,842,620,175),(226,642,610,190),(229,385,592,210),(232,100,575,235),(234,-110,560,255),(235,-225,552,265)],1.8),
 ([(210,1560,665,100),(213,1430,658,105),(215,1350,652,108),(217,1254,648,112),(220,1130,622,120),(223,1000,612,128),(226,840,598,140),(229,632,575,155),(232,348,548,180),(234,120,525,205),(236,-120,500,230),(237,-250,490,245)],1.65),
 ([(240,1420,592,50),(245,1355,585,54),(250,1300,575,58),(255,1238,560,62),(260,1175,530,64),(265,1125,505,66),(270,1068,475,68),(275,1015,466,70),(280,945,445,75),(285,868,410,85),(290,770,365,100),(295,610,315,125),(300,400,250,165),(303,230,205,200),(306,20,150,240),(309,-250,90,290)],2.4),
 ([(238,1420,598,58),(245,1335,588,64),(250,1270,578,68),(255,1213,566,72),(260,1145,537,76),(265,1075,520,82),(270,990,482,92),(275,885,455,108),(280,745,405,135),(285,520,340,175),(290,200,250,240),(292,40,205,275),(295,-260,130,330)],2.4),
 ([(260,1335,605,28),(270,1258,576,32),(280,1180,540,38),(285,1138,526,42),(290,1095,502,46),(295,1048,475,55),(300,992,445,70),(305,930,425,86),(311,848,375,98),(317,740,345,115),(323,615,300,140),(329,455,235,175),(334,280,155,215),(338,90,75,265),(342,-180,-20,330)],2.2),
 ([(256,1385,640,30),(266,1318,620,34),(274,1262,595,37),(280,1215,570,40),(285,1178,556,43),(290,1140,540,46),(295,1102,520,48),(300,1062,502,52),(305,1022,485,56),(311,970,460,60),(317,912,435,63),(323,845,400,70),(329,768,370,76),(335,675,335,86),(341,553,300,102),(347,400,250,130),(351,270,200,155),(356,70,140,195),(361,-220,60,250)],2.5),
 ([(27,1490,-85,70),(31,1360,-28,70),(35,1235,20,70),(40,1100,90,70),(43,1018,132,70),(46,935,175,68),(49,852,218,60),(52,770,262,55),(56,660,315,54),(60,550,365,54),(66,390,440,56),(72,230,510,60),(78,60,590,64),(83,-90,650,68)],1.8),
 ([(262,1385,690,26),(272,1330,660,28),(285,1230,620,31),(300,1120,572,34),(311,1035,530,37),(317,985,505,39),(323,933,482,42),(329,880,465,45),(335,818,440,48),(341,752,425,51),(347,682,412,54),(353,607,402,57),(358,540,402,60),(363,462,405,65),(368,372,405,76),(372,273,430,95),(376,135,462,118),(380,-60,510,140),(382,-190,540,150)],2.5),
 ([(268,1385,692,25),(278,1330,660,27),(288,1230,626,30),(300,1125,588,33),(311,1040,545,36),(317,995,515,38),(323,945,495,40),(329,893,478,42),(335,840,455,44),(341,780,442,46),(347,712,434,49),(353,645,430,51),(358,583,436,53),(363,515,438,55),(368,440,448,58),(372,370,455,62),(376,281,482,72),(380,150,508,85),(384,0,540,95),(387,-130,570,105)],2.3),
 ([(270,1390,680,23),(280,1330,648,25),(290,1240,612,28),(305,1120,572,31),(320,1000,532,35),(329,930,508,38),(335,880,495,41),(341,825,481,44),(347,768,472,46),(353,708,462,49),(358,658,464,51),(363,605,469,53),(368,560,475,55),(372,521,483,57),(376,477,502,62),(380,427,527,68),(385,350,575,80),(390,222,660,100),(394,80,745,115),(397,-60,820,130)],2.4),
 ([(274,1395,650,20),(285,1330,614,22),(290,1285,600,23),(305,1170,566,26),(320,1060,537,29),(335,950,508,31),(341,900,497,33),(347,848,486,34),(353,790,478,35),(358,745,478,35),(363,712,484,34),(368,696,491,33),(372,680,498,33),(376,653,512,35),(380,627,533,37),(385,592,573,45),(390,550,632,55),(395,462,700,64),(400,340,790,74)],2.3),
 ([(312,1440,470,46),(318,1345,430,52),(323,1272,405,56),(329,1222,380,60),(335,1172,362,64),(341,1128,338,68),(347,1088,310,74),(353,1064,280,82),(360,1065,245,96),(363,1082,215,106),(366,1122,200,118),(369,1205,200,135),(372,1290,215,155),(375,1430,250,175),(377,1570,290,190),(380,1840,360,215)],1.02),
 ([(316,1450,440,46),(322,1345,410,52),(329,1266,385,58),(335,1226,345,62),(341,1188,322,66),(347,1152,300,70),(353,1136,280,75),(360,1140,262,84),(366,1170,258,97),(369,1235,250,108),(372,1290,255,122),(375,1375,285,142),(379,1540,340,170),(382,1790,420,205)],1.05),
 ([(272,1395,650,18),(283,1340,612,20),(290,1268,598,21),(305,1145,563,23),(320,1030,532,25),(335,915,500,27),(347,815,480,28),(353,768,473,28),(358,725,472,28),(363,690,478,29),(368,667,484,30),(372,645,485,30),(376,615,494,33),(380,588,508,36),(385,554,532,40),(390,515,570,48),(395,465,628,60),(400,390,715,72),(404,310,800,82)],2.4),
 ([(212,1420,650,64),(217,1290,640,70),(220,1202,634,73),(223,1145,640,76),(226,1080,628,80),(229,1010,620,86),(232,925,610,92),(235,845,605,100),(238,745,590,108),(241,615,575,118),(245,395,555,140),(248,180,535,165),(251,-60,515,190),(253,-240,500,210)],2.3),
 ([(236,1400,610,56),(245,1250,596,62),(250,1175,585,66),(255,1090,570,70),(260,1010,548,76),(265,930,520,84),(270,830,482,94),(275,745,455,106),(279,645,428,120),(284,470,390,150),(289,240,340,195),(293,10,295,240),(296,-240,260,280)],2.4),
 ([(249,1345,680,29),(255,1310,665,30),(270,1230,632,32),(285,1150,597,35),(300,1062,556,38),(305,1022,537,39),(311,968,508,41),(317,918,482,43),(323,868,458,45),(329,808,440,47),(335,742,412,49),(341,662,392,52),(347,570,380,57),(353,465,368,61),(358,354,362,66),(363,205,356,78),(367,60,350,90),(371,-130,345,105)],2.4),
 ([(238,1345,690,28),(255,1215,658,31),(270,1130,628,33),(285,1050,592,35),(300,942,548,37),(305,900,522,38),(311,853,498,39),(317,802,475,41),(323,747,450,42),(329,686,432,44),(335,622,405,46),(341,537,382,47),(347,442,366,51),(353,335,352,56),(358,232,345,65),(363,105,337,76),(366,-20,332,84),(369,-130,328,92)],2.4),
 ([(31,1390,-230,190),(34,1200,-150,185),(37,1030,-70,175),(40,865,10,165),(43,705,100,138),(46,550,195,115),(49,440,290,104),(52,345,370,100),(56,210,470,104),(60,70,565,110),(65,-150,680,120)],2.0)]
SUNLIT=(15,16)                                          # the two tall flags on the right, 312-382: thin, pale yellow-green against the sun; from 354 on they turn into the red of the others, as in the clip
def _clothparts(m):
    """colour inputs of the cloth's shaders and the mix that cuts out holes and frayed edges"""
    t=m.node_tree; C_=[]; alpha=None
    for nd in t.nodes:
        if nd.type in('BSDF_PRINCIPLED','BSDF_TRANSLUCENT'): C_.append(nd.inputs.get('Base Color') or nd.inputs['Color'])
        if nd.type=='MIX_SHADER' and nd.inputs[1].links and nd.inputs[1].links[0].from_node.type=='BSDF_TRANSPARENT': alpha=nd
    return t,C_,alpha
def _nd(t):
    """small helper: maths and colour mixes in an existing material"""
    L=t.links.new
    def put(x,s): L(x,s) if hasattr(x,'links') and not isinstance(x,(int,float,tuple)) else setattr(s,'default_value',x)
    def M(op,a,b=0.,c=0.,clamp=False):
        n=t.nodes.new('ShaderNodeMath'); n.operation=op; n.use_clamp=clamp; [put(x,s) for x,s in zip((a,b,c),n.inputs)]; return n.outputs[0]
    def mix(f,a,b):
        n=t.nodes.new('ShaderNodeMix'); n.data_type='RGBA'; put(f,n.inputs[0]); put(a,n.inputs[6]); put(b,n.inputs[7]); return n.outputs[2]
    return M,mix
def sundisc(props):
    """our own emblem on every flag: a plain dark sun, disc with twelve blunt rays and a lighter ring, large enough to read when the flag is 50 px wide"""
    if not bpy.data.materials.get('P_flagcloth'): props.materials() if hasattr(props,'materials') else None
    m=bpy.data.materials.get('P_flagcloth')
    if m is None or m.get('sundisc'): return
    m['sundisc']=1; t,C_,_=_clothparts(m); M,mix=_nd(t); a=t.nodes.new('ShaderNodeAttribute'); a.attribute_name='fuv'; s=t.nodes.new('ShaderNodeSeparateXYZ'); t.links.new(a.outputs['Vector'],s.inputs[0]); x=M('SUBTRACT',s.outputs[0],.94); y=s.outputs[1]; r=M('SQRT',M('ADD',M('MULTIPLY',x,x),M('MULTIPLY',y,y))); th=M('ARCTAN2',y,x); wave=M('MULTIPLY_ADD',M('COSINE',M('MULTIPLY',th,12.)),.5,.5)
    step=lambda v_,e,w=.012:M('MULTIPLY',M('SUBTRACT',v_,e-w),1./(2*w),clamp=True)
    edge=M('MULTIPLY_ADD',M('POWER',wave,.6),.105,.335); body=M('MULTIPLY',M('SUBTRACT',edge,r),40.,clamp=True); ring=M('MULTIPLY',step(r,.235),M('SUBTRACT',1.,step(r,.275))); eye=M('SUBTRACT',1.,step(r,.075)); f=M('MULTIPLY',M('MULTIPLY',body,M('SUBTRACT',1.,M('MULTIPLY',ring,.8))),M('SUBTRACT',1.,M('MULTIPLY',eye,.8))); f=M('MULTIPLY',f,.93)
    for q in C_:
        src=q.links[0].from_socket if q.links else q.default_value[:]; t.links.new(mix(f,src,(.010,.0045,.003,1.)),q)
def sunlit(fam):
    """private cloth for the tall flags on the right"""
    F_=np.arange(1,NF+1); g=1.-sm(354,370,F_); done={}
    for o in fam:
        if o.type!='MESH' or not any(m and m.name.split('.')[0] in('P_flagcloth','P_ribbon') for m in o.data.materials): continue
        o.data=o.data.copy()
        for i,m in enumerate(o.data.materials):
            if not m or m.name.split('.')[0] not in('P_flagcloth','P_ribbon'): continue
            if m.name not in done:
                d=m.copy(); d.name=m.name.split('.')[0]+'_sunlit'; done[m.name]=d; t,C_,al=_clothparts(d); M,mix=_nd(t); v_=t.nodes.new('ShaderNodeValue'); v_.name='SUNLIT'; bake(t,'nodes["SUNLIT"].outputs[0].default_value',g,'NODETREE'); w=v_.outputs[0]
                for q in C_:
                    src=q.links[0].from_socket if q.links else q.default_value[:]; n=t.nodes.new('ShaderNodeMix'); n.data_type='RGBA'; n.blend_type='MULTIPLY'; n.inputs[0].default_value=1.; (t.links.new(src,n.inputs[6]) if hasattr(src,'links') else None); n.inputs[7].default_value=(3.2,12.,5.,1.); t.links.new(mix(M('MULTIPLY',w,.85),src,n.outputs[2]),q)
                    if q.node.type=='BSDF_PRINCIPLED': q.node.inputs['Emission Color'].default_value=(.62,.40,.055,1.); t.links.new(M('MULTIPLY',w,.22),q.node.inputs['Emission Strength'])
                if al is not None: f=al.inputs[0].links[0].from_socket; t.links.new(M('MULTIPLY',f,M('SUBTRACT',1.,M('MULTIPLY',w,.45))),al.inputs[0])
            o.data.materials[i]=done[m.name]
def _curve(fs,a,sig=.11):
    """through the keys without corners: cubic between them, then a light smoothing"""
    t,y=a[:,0],a[:,1]; h=np.diff(t); m=np.diff(y)/h; g=np.r_[m[0],(m[:-1]*h[1:]+m[1:]*h[:-1])/(h[:-1]+h[1:]),m[-1]]; i=np.clip(np.searchsorted(t,fs,'right')-1,0,len(h)-1); u=(fs-t[i])/h[i]; v_=y[i]*(1+2*u)*(1-u)**2+y[i+1]*u*u*(3-2*u)+h[i]*(g[i]*u*(1-u)**2-g[i+1]*u*u*(1-u)); n=12
    v_=np.r_[v_[0]+(np.arange(-n,0))*g[0],v_,v_[-1]+np.arange(1,n+1)*g[-1]]; return gsmooth(v_,sig)[n:-n]
def pennants(c,H):
    """storm flags of the props agent carried along the pole-top tracks read from the clip"""
    import props; from mathutils import Euler; rs=np.random.RandomState(3); sundisc(props)
    for k,(tr,fly) in enumerate(TRACK):
        a=np.array(tr,float); fs=np.arange(int(a[0,0]),int(a[-1,0])+1); px,py=[_curve(fs,a[:,[0,i]]) for i in(1,2)]; d=.90*fly*FPX*4/3/np.exp(_curve(fs,np.c_[a[:,0],np.log(a[:,3])],.16)); s=1.12*fly/3.1
        W=np.array([U((f-1)/24,x*.75,y*.75,d_) for f,x,y,d_ in zip(fs,px,py,d)]); L=np.concatenate([np.repeat(W[:1],fs[0]-1,0),W,np.repeat(W[-1:],NF-fs[-1],0)])
        rx,ry=rs.uniform(-.10,.10),rs.uniform(-.13,.13); mid=int(fs[len(fs)//2]); yaw=-CAM[mid-1,3]*.93+rs.uniform(-.14,.14); up=np.array(Euler((rx,ry,yaw)).to_matrix())@v(0,0,6.78*s); ph_=(120-mid)%240+rs.uniform(-12,12); r=props.flag(k%6,phase=ph_,carried=True,coll=c,step=7.+.5*(k%4)); r.name='PENNANT_%02d'%k; r.scale=(s,)*3; r.rotation_euler=(rx,ry,yaw); bake(r,'location',L-up)
        fam=[r]+list(r.children_recursive); shade(type('C',(),dict(all_objects=[o for o in fam if o.type=='MESH']))(),.13,('cloth','ribbon'),dry=True)
        if k in SUNLIT: sunlit(fam)
        for o in fam: _show(o,int(fs[0]),int(fs[-1]))
def build(M,coll_,q,parts='tower,army,flags'):
    H=envheight(); materials()
    if 'tower' in parts: tower(coll_,q)
    if 'army' in parts: army(coll_,q,H); drop_far(coll_); valley(coll_,q,H,bpy.data.objects['_crowd_ground']); leapers(coll_)
    if 'flags' in parts: pennants(coll_,H)
    exclude()
