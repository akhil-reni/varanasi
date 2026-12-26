"""PROPS library: lib/props.blend, one collection per item, every name is final (geometry is refined in place).

name           size (local units)                              origin / axes
-------------- ----------------------------------------------- -------------------------------------------------------
Hanuman jewellery: UNIT pieces, inner radius 1, limb axis = Z, FRONT (big ornament) = -Y. Scale by limb radius (x,y,z may differ).
P_cuff         inner r 1, outer ~1.30, z -.62..+.62            limb axis; +Z = toward the elbow, hand at -Z
P_armband      inner r 1, outer ~1.28, z -.30..+.30 (crest +.85) +Z = toward the shoulder; crest points up at -Y
P_belt         ellipse 1.0 (x) by 0.72 (y), z -.20..+.20       waist centre; convex clasp r .58 at the front, y -.74..-1.32; hanging parts are
                                                               separate objects 'P_belt.hang.N' with origin at the hang point, down = -Z, to z -1.4
P_anklet       inner r 1, outer ~1.16, z -.28..+.28            two polished rings + bead row; +Z = toward the knee
P_circlet      inner r 1, outer ~1.10, z -.12..+.12 (front crest +.42)  head axis, front = -Y
P_neck         inner r 1, outer 1.75, z 0 at the neck down to -.62 front pendant to -1.05; sloped collar, front = -Y
P_earring      1.0 long, .60 wide, .25 deep                    hang point (ear hole) at origin, down = -Z, faces -Y and +Y alike; one piece, use twice
P_thread       sacred thread, three cords + knot               rest space of mh.hanuman() (h.V): left shoulder to right hip, copy nearest body weights
Vanara kit (metres; *_lo = crowd version, under 2k faces, same origin and size)
P_gada(_lo)    length 1.20, head r .16                         grip centre at origin, head toward +Z (z -.22..+.98)
P_spear(_lo)   length 2.40                                     grip centre at origin, point toward +Z (z -1.05..+1.35)
P_shield(_lo)  radius .36                                      hand grip at origin, face toward -Y (boss at y -.13)
P_sword(_lo)   length .92, curved                              grip centre at origin, blade toward +Z, edge toward +X (z -.10..+.82)
P_harness(_lo) full set: belt, baldric, pauldrons, bracers     rest space of mh.vanara() (h.V): same units, copy nearest body weights
P_pauldron(_lo) left shoulder armour alone                     same rest space (left = +X); mirror X for the right
P_bracer(_lo)  pair of forearm guards alone                    same rest space
P_mala1/2/3(_lo) rudraksha malas, drop .15 / .27 / .44 m       rest space of mh.vanara(): round the neck, catenary on the chest; 2 and 3 have a guru bead + tassel.
               under the neck joint, bead r .009/.0105/.012            Other chest or pose: props.beads(curve[n,3],bead_radius,name,coll,lo) or props.drape(human,drop,r) for a curve
P_neckcord(_lo) thin twisted cord, drop .205, leaf amulet       rest space of mh.vanara()
P_wristwrap(_lo) five bead rows; UNIT inner r 1, outer ~1.24, z -.57..+.57   limb axis Z
P_hairtie(_lo) two bead rows for a topknot; UNIT inner r 1, outer ~1.3, z -.3..+.3, cord ends at +Y (hero only, to z -1.1)
P_earhoop(_lo) gold hoop, .036 tall, thick at the bottom       metres; hang point (ear hole) at origin, ring in the XZ plane, down -Z
P_earbell(_lo) gold bell on a wire, .048 long                  metres; hang point (ear hole) at origin, down -Z
Ram (metres)
P_bow          height 1.70, limbs along +-Z                    grip at origin, arrow flies +X, string plane XZ. Shape key 'draw' 0..1 on both
                                                               bow and string: string middle goes x -.20 -> -.72
P_arrow        length .86                                      nock at origin, point at +X
P_quiver       length .66, r .075, arrows stick out to +.52    body centre at origin, mouth toward +Z, strap side = +Y
Sets
P_chariot(_lo) ~5.9 long (x -1.6..+4.3), 1.7 wide, 3.4 high    root empty 'P_chariot' at ground contact under the axle, travels +X, metres
P_flag0..5(_lo) pole 7.0 high, cloth 1.55 hoist by 3.1 fly     pole foot at origin, cloth flies toward -X; six storm simulations, each loops every 240 frames

USE (inside Blender, after look.materials() so the HAZE group exists):
  import props
  ob=props.get('P_cuff',coll)            # one joined-per-item copy: list of new objects sharing mesh data, linked into coll
  c =props.collection('P_gada_lo')       # the library collection itself (unlinked), for instancing
  V,F,at=props.mesh('P_cuff')            # numpy verts, [faces..], attributes; for fitting to a limb by hand
  root=props.chariot(coll,lo=True); props.follow(root,pos,tangent,up,scale)   # arrays per frame, wheels and hooves touch pos
   f=props.flag(1,at=(x,y,z),carried=True,coll=coll)   # see flag(); lo=True for the crowd
After scaling a unit jewel to body size call props.rescale(ob,s) (or multiply the 'bsc' attribute from props.mesh by s) so its relief scales too.
Materials: P_gold P_bronze P_steel P_wood P_leather P_cloth P_gem ... are wrapped once with HAZE when that group exists.
Build: python3 tools/bl.py -P v3/props.py -- --build all | P_cuff,P_belt,...   (updates lib/props.blend in place)
"""
import sys,os,math,json,subprocess,tempfile
_H=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(_H)
for _p in (ROOT+'/src',ROOT+'/v2',_H):
    if _p not in sys.path: sys.path.insert(0,_p)
import bpy, numpy as np
from core import *
LIB=ROOT+'/lib/props.blend'
JEWEL=['P_cuff','P_armband','P_belt','P_anklet','P_circlet','P_neck','P_earring','P_thread']; KIT=['P_gada','P_spear','P_shield','P_sword','P_harness','P_pauldron','P_bracer','P_mala1','P_mala2','P_mala3','P_neckcord','P_wristwrap','P_hairtie','P_earhoop','P_earbell']
NAMES=JEWEL+[a+b for a in KIT for b in('','_lo')]+['P_bow','P_arrow','P_quiver','P_chariot','P_chariot_lo']+[f'P_flag{i}'+b for i in range(6) for b in('','_lo')]
# ------------------------------------------------------------------ use
def _wrap(m,amt=1.):
    g=bpy.data.node_groups.get('HAZE')
    if g is None or m is None or not m.node_tree or m.get('hazed'): return
    import look; look.wrap(m,g,amt); m['hazed']=1
def collection(name,haze=1.):
    c=bpy.data.collections.get(name)
    if c is None or not c.get('props'):
        have={m.name:m for m in bpy.data.materials if m.name.startswith('P_')}
        with bpy.data.libraries.load(LIB,link=False) as (a,b): b.collections=[name]
        c=b.collections[0]
        if c is None: raise KeyError(f'{name} is not in lib/props.blend yet')
        c['props']=1
        for o in c.all_objects:
            for s in o.material_slots:
                m=s.material
                if m and m.name.split('.')[0] in have and m.name not in have: s.material=have[m.name.split('.')[0]]
    for o in c.all_objects:
        for s in o.material_slots: _wrap(s.material,haze)
    return c
def _dup(c,coll,anim=True):
    """copy a whole hierarchy, sharing mesh data; animation (actions) is shared too"""
    mp={}
    for o in c.all_objects: n=o.copy(); mp[o]=n; coll.objects.link(n)
    for o,n in mp.items():
        if o.parent in mp: n.parent=mp[o.parent]; n.matrix_parent_inverse=o.matrix_parent_inverse
        for m in n.modifiers:
            if m.type=='ARMATURE' and m.object in mp: m.object=mp[m.object]
    return mp
def get(name,coll=None,haze=1.):
    c=collection(name,haze); return list(_dup(c,coll or bpy.context.scene.collection).values())
def rescale(ob,s):
    """call once after giving a piece a new size (s = new world size of one local unit): keeps hammering, grain and pits in proportion"""
    a=ob.data.attributes.get('bsc'); x=np.empty(len(a.data),np.float32); a.data.foreach_get('value',x); a.data.foreach_set('value',x*s)
def chariot(coll=None,haze=1.,lo=False):
    """root empty at ground contact, facing +X, animated for every frame (cyclic curves). Move, rotate or scale the root only."""
    c=collection('P_chariot_lo' if lo else 'P_chariot',haze); mp=_dup(c,coll or bpy.context.scene.collection); return next(n for o,n in mp.items() if o.parent is None)
def follow(root,pos,tan,up,scale=1.,f0=1):
    """key the chariot root along a path: per-frame arrays [F,3] of contact point, travel direction and up. e.g. from tail_point(frame,s)"""
    X=nrm(np.asarray(tan,float)); U_=np.asarray(up,float); Y=nrm(np.cross(U_,X)); Z=np.cross(X,Y); root.rotation_mode='QUATERNION'; bake(root,'location',np.asarray(pos,float),f0=f0); bake(root,'rotation_quaternion',mat2quat(np.stack([X,Y,Z],-1)),f0=f0); root.scale=(scale,)*3
def wind_phase(x,y=0.,jitter=0.):
    """frame offset for a flag standing at world x,y: gust fronts run along -X at 10 m/s, so neighbours answer the same gust one after the other"""
    return (x*2.4+y*.5+jitter)%240.
def flag(i,phase=None,carried=False,coll=None,at=None,lo=False,haze=1.,step=8.5,seed=None):
    """storm flag, six different 240-frame cloth simulations (i % 6). Returns the pole object: place or animate it, the cloth is its child; fly = local -X.
    at=(x,y,z) puts the foot there and, without an explicit phase, derives the phase from the shared wind. carried=True: 2-6 degrees of pole flex, bounce every
    `step` frames and a bend that whips down the cloth. lo=True: crowd version (~320 faces), same motion."""
    r=np.random.RandomState(i*7+1 if seed is None else seed); 
    if hasattr(phase,'objects'): coll,phase=phase,None                          # old order flag(i,coll)
    if phase is None: phase=wind_phase(at[0],at[1],r.uniform(-7,7)) if at is not None else i*40.+r.uniform(0,9)
    c=collection(f'P_flag{i%6}'+('_lo' if lo else ''),haze); mp=_dup(c,coll or bpy.context.scene.collection); root=next(n for o,n in mp.items() if o.parent is None)
    for n in mp.values():
        for m in n.modifiers:
            if m.type!='NODES' or not m.node_group: continue
            ids={s.name:s.identifier for s in m.node_group.interface.items_tree}; val=dict(Phase=phase,Carried=float(carried),Step=step)
            for k,x in val.items():
                if k in ids: getattr(m.properties.inputs,ids[k]).value=float(x)
        n.update_tag()
    if at is not None: root.location=at
    return root
def mesh(name,obj=None):
    """numpy copy of an item (all its mesh objects, object transforms applied): V, [quads/tris arrays], dict of point attributes + 'mat' per face"""
    c=collection(name); Vs=[];Fs={3:[],4:[]};A={};mats=[];o0=0;mi={3:[],4:[]}
    for o in c.all_objects:
        if o.type!='MESH' or (obj and o.name.split('.')[:len(obj.split('.'))]!=obj.split('.')): continue
        me=o.data; n=len(me.vertices); X=np.empty(n*3,np.float32); me.vertices.foreach_get('co',X); X=X.reshape(-1,3); M=np.array(o.matrix_basis); Vs.append(X@M[:3,:3].T+M[:3,3])
        lv=np.empty(len(me.loops),np.int32); me.loops.foreach_get('vertex_index',lv); st=np.empty(len(me.polygons),np.int32); me.polygons.foreach_get('loop_start',st); tt=np.empty(len(me.polygons),np.int32); me.polygons.foreach_get('loop_total',tt); m_=np.empty(len(me.polygons),np.int32); me.polygons.foreach_get('material_index',m_)
        loc=[]
        for m in me.materials:
            if m not in mats: mats.append(m)
            loc.append(mats.index(m))
        loc=np.array(loc or [0])
        for k in(3,4):
            s=tt==k
            if s.any(): Fs[k].append(lv[st[s][:,None]+np.arange(k)]+o0); mi[k].append(loc[np.minimum(m_[s],len(loc)-1)])
        for nm,dim in(('rest',3),('cav',1),('edge',1),('bsc',1)):
            a=me.attributes.get(nm); d=np.zeros(n*dim,np.float32)
            if a: a.data.foreach_get('vector' if dim==3 else 'value',d)
            A.setdefault(nm,[]).append(d.reshape(-1,dim) if dim==3 else d)
        o0+=n
    F=[np.concatenate(Fs[k]) for k in(3,4) if Fs[k]]; A={k:np.concatenate(x) for k,x in A.items()}; A['mat']=[np.concatenate(mi[k]) for k in(3,4) if mi[k]]; A['mats']=mats; return np.concatenate(Vs),F,A
# ================================================================== build side (never needed by users of the library)
SC=_H+'/sculta/'; TMP=os.environ.get('PROPS_TMP') or tempfile.gettempdir()
def P_mats():
    from mats import mat,N
    R={}
    def have(n): return bpy.data.materials.get(n)
    def base(n): return n.attr('rest','Vector'),n.attr('cav'),n.attr('edge')
    def metal(name,dark,mid,hi,ro,sc=1.):
        if have(name): return
        m,n=mat(name); p,cv,ed=base(n); a=n.noise(p,2.6*sc,7,.62,.4); f=n.noise(p,17.*sc,6,.65); fi=n.noise(p,70.*sc,3,.6); pit=n.voro(p,42.*sc); sx=n.noise(n.vm('MULTIPLY',p,(9.,9.,1.2)),9.*sc,4,.7)
        crud=(n.mr(cv,.38,.93,1.,0.)*.95+n.mr(a,.46,.66)*.55+n.mr(f,.54,.70)*.35).clamp(); wear=(n.mr(ed,.10,.60)*n.mr(f,.30,.60,.35,1.)).clamp()
        c=n.mix(n.mr(a,.30,.70),mid,tuple(x*.62 for x in mid)); c=n.mix(wear*.85,c,hi); pat=n.mix(n.mr(f,.40,.62),dark,(dark[0]*.7,dark[1]*1.25,dark[2]*1.5)); c=n.mix(crud,c,pat)
        r=n.mr(f,.3,.7,ro-.07,ro+.12)+crud*.38-wear*.08+(sx-.5)*.18; h=f*.35+fi*.15+n.mr(pit,0.,.22)*.22-crud*.25+a*.5
        n.out(n.pbsdf(c,r.max(.14).min(.95),n.bump(h,.32,.02/sc),Metallic=1.-crud*.62)); R[name]=m
    metal('P_gold',(.011,.008,.0045),(.235,.112,.030),(.66,.39,.135),.36); metal('P_bronze',(.007,.0055,.004),(.085,.040,.014),(.36,.19,.07),.44); metal('P_steel',(.030,.022,.016),(.21,.20,.19),(.52,.50,.46),.34)
    if not have('P_wood'):
        m,n=mat('P_wood'); p,cv,ed=base(n); g=n.noise(n.vm('MULTIPLY',p,(5.,5.,.35)),6.,7,.65,.8); a=n.noise(p,1.6,4); c=n.mix(n.mr(g,.32,.68),(.016,.0075,.0035),(.078,.034,.013)); c=n.mix(n.mr(a,.45,.7)*.5,c,(.05,.026,.012)); c=n.mix(n.mr(ed,.15,.6)*.6,c,(.21,.12,.055)); c=n.mix(n.mr(cv,.3,.85,.85,0.),c,(.007,.005,.003)); n.out(n.pbsdf(c,n.mr(g,.3,.7,.62,.42),n.bump(g*.8+n.mr(g,.36,.42)*.5,.5,.02),Coat_Weight=.22,Coat_Roughness=.30))
    if not have('P_leather'):
        m,n=mat('P_leather'); p,cv,ed=base(n); v1=n.voro(p,46.,'DISTANCE_TO_EDGE'); a=n.noise(p,3.2,6,.6); f=n.noise(p,30.,4); c=n.mix(n.mr(a,.33,.68),(.013,.006,.003),(.062,.026,.011)); c=n.mix(n.mr(ed,.12,.55)*n.mr(f,.3,.6),c,(.105,.052,.024)); c=n.mix(n.mr(cv,.3,.85,.8,0.),c,(.005,.003,.002)); n.out(n.pbsdf(c,n.mr(a,.3,.7,.72,.42),n.bump(n.mr(v1,0.,.10)*.5+f*.4+a*.6,.45,.012),Specular_IOR_Level=.45))
    def fab(name,c0,c1,tr=.25):
        if have(name): return
        m,n=mat(name); p,cv,ed=base(n); a=n.noise(p,2.4,6,.6); st=n.noise(n.vm('MULTIPLY',p,(8.,8.,.8)),12.,4); c=n.mix(n.mr(a,.3,.7),c0,c1); c=n.mix(n.mr(st,.45,.75)*.45,c,tuple(x*.35 for x in c0)); c=n.mix(n.mr(cv,.2,.8,.75,0.),c,(.008,.004,.002)); b=n.bump(st*.7+a*.4,.5,.02); n.out(n.n('MixShader',{0:tr,1:n.pbsdf(c,.88,b,Sheen_Weight=.35,Sheen_Roughness=.4,Specular_IOR_Level=.2),2:n.n('BsdfTranslucent',{'Color':n.vm('SCALE',c,scale=1.5),'Normal':b})}))
    if not have('P_rudra'):
        m,n=mat('P_rudra'); p,cv,ed=base(n); a=n.noise(p,7.,4,.6); f=n.noise(p,60.,5,.65); c=n.mix(n.mr(a,.30,.70),(.017,.0045,.0022),(.056,.0145,.0058)); c=n.mix(n.mr(ed,.30,.85)*n.mr(f,.3,.6,.4,1.)*.40,c,(.095,.031,.012)); c=n.mix(n.mr(cv,.30,.92,1.,0.)*.92,c,(.012,.005,.003)); n.out(n.pbsdf(c,n.mr(f,.3,.7,.38,.62)-n.mr(ed,.3,.8)*.08,n.bump(f*.6+a*.2,.4,.008),Specular_IOR_Level=.38,Coat_Weight=.12,Coat_Roughness=.26))
    fab('P_thread',(.085,.012,.006),(.19,.030,.010)); fab('P_cloth',(.16,.022,.006),(.33,.060,.012),.35); fab('P_cotton',(.34,.24,.12),(.56,.43,.25),.3); fab('P_cloth2',(.20,.13,.055),(.38,.27,.13),.35); fab('P_feather',(.16,.13,.09),(.36,.31,.23),.3); fab('P_mane',(.007,.005,.004),(.028,.018,.011),.15)
    if not have('P_gem'):
        m,n=mat('P_gem'); p,cv,ed=base(n); a=n.noise(p,9.,4); n.out(n.pbsdf(n.mix(n.mr(a,.3,.7),(.020,.002,.002),(.10,.012,.006)),.14,n.bump(a,.15,.02),Transmission_Weight=.25,Coat_Weight=.5,Coat_Roughness=.08,Specular_IOR_Level=.6))
    if not have('P_horse'):
        m,n=mat('P_horse'); p,cv,ed=base(n); a=n.noise(p,2.,5,.55); f=n.noise(n.vm('MULTIPLY',p,(3.,7.,7.)),22.,4,.6); _,_,z=n.sep(p); c=n.mix(n.mr(a,.32,.68),(.026,.0095,.0035),(.085,.032,.011)); dap=n.voro(p,9.,'SMOOTH_F1'); c=n.mix(n.mr(dap,.1,.6,.35,0.)*n.mr(a,.4,.6),c,(.12,.060,.026)); c=n.mix(n.mr(z,.35,.85,.90,0.),c,(.011,.007,.005)); c=n.vm('MULTIPLY',c,n.n('ObjectInfo',out='Color')); c=n.mix(n.mr(cv,.35,.9,.6,0.),c,(.010,.006,.004)); du=(n.mr(z,.05,1.15,1.,0.)*n.mr(n.noise(p,6.,6,.65),.36,.66)*.75+n.mr(a,.52,.72)*n.mr(f,.35,.6)*.28).clamp(); c=n.mix(du,c,(.165,.105,.055)); n.out(n.pbsdf(c,n.mr(f,.3,.7,.36,.54)+du*.28,n.bump(f*.35+a*.6+n.noise(n.vm('MULTIPLY',p,(2.,9.,9.)),70.,2)*.3,.4,.010),Coat_Weight=.10,Coat_Roughness=.42,Sheen_Weight=.10))
    if not have('P_hoof'):
        m,n=mat('P_hoof'); p,cv,ed=base(n); _,_,z=n.sep(p); g=n.noise(n.vm('MULTIPLY',p,(1.,1.,14.)),12.,4); c=n.mix(n.mr(g,.3,.7),(.012,.009,.007),(.055,.040,.028)); n.out(n.pbsdf(c,.42,n.bump(g,.4,.006)))
    if not have('P_eye'):
        m,n=mat('P_eye'); n.out(n.pbsdf((.006,.003,.002),.06,Coat_Weight=1.,Coat_Roughness=.03))
    if not have('P_skin'):
        m,n=mat('P_skin'); p,cv,ed=base(n); a=n.noise(p,3.,6,.6); c=n.mix(n.mr(a,.3,.7),(.105,.045,.020),(.19,.088,.040)); c=n.mix(n.mr(cv,.3,.85,.7,0.),c,(.03,.012,.006)); n.out(n.pbsdf(c,.50,n.bump(a,.3,.01)))
    if not have('P_flagcloth'):
        m,n=mat('P_flagcloth'); u=n.attr('fuv','Vector'); X,Y,K=n.sep(u); rnd=n.n('ObjectInfo',out='Random'); q=n.vm('ADD',n.vec(X,Y,0.),n.vec(K*13.1+rnd*57.,K*7.7+rnd*31.,K)); qx,qy,_=n.sep(q); VD=n.n('CameraData',out='View Distance'); near=n.mr(VD,5.,26.,1.,0.); N_=lambda sx,sy,sc,d=5,ro=.6:n.noise(n.vec(qx*sx,qy*sy,K),sc,d,ro)
        a=N_(1,1,1.5,7,.62); f=N_(1,1,13.); hw=.775*(1.-X/3.1*.955); fe=hw-Y.abs(); tipd=3.1-X; ed=fe.min(X)
        slx=N_(.05,1.,330.,3); sly=N_(1.,.05,330.,3); slub=(slx+sly)-1.; weave=((qx*2415.).sin()*(qy*2415.).sin())                                # coarse cotton: slubs always, thread grid only near
        dash=lambda t,p=.013:n.mr((t/p).fract(),.30,.38)*n.mr((t/p).fract(),.86,.94,1.,0.); ln=lambda x,w_:n.mr(x.abs(),w_*.6,w_,1.,0.)
        sm=ln(Y-.262,.005).max(ln(Y+.262,.005)).max(ln(X-1.70,.005)); stS=((ln(Y-.274,.0026).max(ln(Y-.250,.0026)).max(ln(Y+.274,.0026)).max(ln(Y+.250,.0026)))*dash(X)).max((ln(X-1.712,.0026).max(ln(X-1.688,.0026)))*dash(Y)); hem=n.mr(ed,.046,.050,1.,0.); stH=((ln(fe-.041,.0026).max(ln(fe-.012,.0026)))*dash(X)).max((ln(X-.066,.003).max(ln(X-.020,.003)))*dash(Y)); sleeve=n.mr(X,.068,.074,1.,0.); pan=(Y>.262)*.10+(Y<-.262)*-.12+(X>1.70)*.08
        dx=X-.86; r=(dx*dx+Y*Y)._m('SQRT'); th=dx._m('ARCTAN2',Y); wob=N_(1,1,8.,3); rr=r+(wob-.5)*.020; k=(th/(2*math.pi)+.5)*16.; tri=(k.fract()-.5).abs()*2.; alt=(k.floor()/2.).fract()*2.; tip=.305+alt*.075; ray=((tip-rr)-(tri*(.15+alt*.05)))
        rays=n.mr(ray,-.005,.008)*n.mr(rr,.186,.192); ring=n.mr(rr,.135,.141)*n.mr(rr,.168,.174,1.,0.); disc=n.mr(rr,.092,.098,1.,0.); eye=n.mr(rr,.034,.040); em=(rays.max(ring).max(disc*eye)).clamp()
        ck=n.voro(n.vm('ADD',q,n.vm('SCALE',n.n('TexNoise',{'Vector':q,'Scale':9.},out=1),scale=.05)),21.,'DISTANCE_TO_EDGE'); ck2=n.voro(q,58.,'DISTANCE_TO_EDGE'); wearp=N_(1,1,4.5,7,.7); brush=N_(.6,6.,9.,4); paint=em*n.mr(ck,.010,.030)*(1.-n.mr(ck2,.02,.05,1.,0.)*n.mr(wearp,.46,.62))*n.mr(wearp+(f-.5)*.35,.60,.70,1.,.12)*n.mr(brush,.25,.55,.70,1.); trim=n.mr(ed,.082,.086)*n.mr(ed,.104,.108,1.,0.)*n.mr(wearp,.36,.56,1.,.25)
        c=n.mix(n.mr(a,.30,.72),(.100,.0100,.0045),(.235,.028,.0085)); c=n.vm('SCALE',c,scale=(pan+1.)*(rnd*.30+.85)); fade=n.mr(N_(.8,1.4,1.7,6),.50,.72)*n.mr(Y+(a-.5)*.8,-.35,.55); c=n.mix(fade*.60,c,(.350,.092,.034)); streak=N_(7.,.7,1.8,5); c=n.mix(n.mr(streak,.52,.74)*.45,c,(.070,.012,.005)); c=n.vm('SCALE',c,scale=(slub*.55+1.).max(.4))
        soot=(n.mr(a+(f-.5)*.4,.50,.74)*n.mr(X,.4,3.0,.35,1.)+n.mr(tipd,.1,.9,.55,0.)+n.mr(ed,.0,.20,.35,0.)).clamp(); c=n.mix(soot*.66,c,(.024,.010,.006)); mv=n.voro(n.vm('ADD',q,n.vm('SCALE',n.n('TexNoise',{'Vector':q,'Scale':30.},out=1),scale=.02)),13.); mud=n.mr(mv,.04,.26,.8,0.)*n.mr(N_(1,1,2.3,3),.48,.68)+n.mr(N_(1,1,2.6,8,.72)+Y*-.30+(f-.5)*.16,.50,.86); mud=(mud*n.mr(Y,-.1,.45,1.,.15)).clamp(); c=n.mix(mud*.70,c,n.mix(f,(.022,.0085,.004),(.060,.022,.009)))
        c=n.mix((paint*.95).max(trim*.72),c,n.mix(f,(.012,.006,.004),(.040,.017,.009))); c=n.mix(hem*.45,c,n.vm('SCALE',c,scale=.55)); c=n.mix(sm*.8,c,(.020,.006,.003)); c=n.mix(stS.max(stH)*.85,c,(.30,.17,.075))
        qh=n.vm('ADD',n.vec(qx*.62+qy*.25,qy*1.25-qx*.18,K),n.vm('SCALE',n.n('TexNoise',{'Vector':q,'Scale':5.5,'Detail':5.},out=1),scale=.16)); hv=n.voro(qh,2.3); hc=n.n('TexVoronoi',{'Vector':qh,'Scale':2.3},out='Color'); hr_,_,_=n.sep(hc); hd=hv+(N_(1,1,16.,6,.7)-.5)*.17+(N_(1.5,40.,4.,3)-.5)*.10; hR=(hr_-.70)*.30; hole=n.mr(hd-hR,-.004,.004).max(hr_<.70); char=n.mr(hd-hR+(f-.5)*.08,.0,.17,1.,0.)*(hr_>.70); c=n.mix((char*1.5).clamp()*.94,c,(.006,.0035,.003)); c=n.mix(n.mr(hd-hR,.10,.28,1.,0.)*(hr_>.70)*.5,c,(.055,.022,.008))
        teeth=N_(1.6,46.,3.,4,.7); thr=N_(5.,1.5,14.,4,.7); fray=n.mr(fe-n.mr(thr,.44,.74,0.,.060),-.0015,.0015)*n.mr(tipd-n.mr(teeth,.36,.72,.0,.62),-.004,.004); sl=N_(1.05,8.5,2.6,3,.55); tear=n.mr(sl,.665,.670)*n.mr(fe.min(tipd*.30),.13,.30,1.,0.); bite=n.mr(N_(1.,1.,3.1,3)-n.mr(fe,0.,.16,0.,.34),.700,.705,1.,0.); al=(hole*fray*(1.-tear)*bite).clamp()
        wr=N_(1.1,4.0,2.4,5); wr2=N_(5.,1.2,3.4,4); b=n.bump(wr*.016+wr2*.010*n.mr(X,0.,.5,1.,.3)+slub*.0016+weave*.00055*near+paint*.0010+hem*.0020-sm*.0025+stS.max(stH)*.0014,1.,1.); thick=((hem+sleeve)*.45+paint*.55+mud*.35+sm*.5).clamp()
        sh_=n.n('MixShader',{0:n.mr(thick,0.,1.,.68,.20),1:n.pbsdf(c,n.mr(paint,0.,1.,.88,.62),b,Sheen_Weight=.25,Specular_IOR_Level=.22),2:n.n('BsdfTranslucent',{'Color':n.vm('SCALE',c,scale=1.40),'Normal':b})}); n.out(n.n('MixShader',{0:al,1:n.n('BsdfTransparent'),2:sh_}))
    if not have('P_ribbon'):
        m,n=mat('P_ribbon'); u=n.attr('fuv','Vector'); X,Y,K=n.sep(u); q=n.vec(X,Y,K*3.); a=n.noise(q,5.,5); sl=n.noise(n.vec(X*3.,Y*160.,K),3.,3); c=n.mix(n.mr(a,.3,.7),n.mix(K-1.,(.17,.018,.006),(.26,.105,.022)),n.mix(K-1.,(.07,.009,.004),(.10,.040,.012))); st=n.mr((Y.abs()-.030).abs(),.0015,.003,1.,0.); c=n.mix(st*.7,c,(.34,.20,.07)); al=n.mr(1.35-X-n.mr(sl,.35,.7,0.,.22),-.003,.003); al=al*n.mr(n.noise(q,7.,3),.70,.71,1.,0.); n.out(n.n('MixShader',{0:al,1:n.n('BsdfTransparent'),2:n.n('MixShader',{0:.45,1:n.pbsdf(c,.8,Sheen_Weight=.3),2:n.n('BsdfTranslucent',{'Color':c})})}))
    for m in bpy.data.materials:
        if not m.name.startswith('P_') or m.name=='P_placeholder': continue
        m.use_fake_user=True; t=m.node_tree
        if m.name in('P_flagcloth','P_ribbon') or t.nodes.get('BSC'): continue
        a=t.nodes.new('ShaderNodeAttribute'); a.attribute_name='bsc'; a.name='BSC'               # surface relief depth follows the real size of the piece
        for nd in [x for x in t.nodes if x.type=='BUMP']: k=t.nodes.new('ShaderNodeMath'); k.operation='MULTIPLY'; k.inputs[1].default_value=nd.inputs['Distance'].default_value; t.links.new(a.outputs['Fac'],k.inputs[0]); t.links.new(k.outputs[0],nd.inputs['Distance'])
MATOF=dict(gold='P_gold',bronze='P_bronze',gem='P_gem',steel='P_steel',wood='P_wood',leather='P_leather',thread='P_thread',cloth='P_cloth',feather='P_feather')
def sculta(name):
    """run Sculta, import the glb, return [(part name, V, tris, material name)]"""
    src=TMP+f'/{name}.full.sculta'; out=TMP+f'/{name}.glb'; open(src,'w').write(open(SC+'_lib.sculta').read()+'\n'+open(SC+name+'.sculta').read())
    r=subprocess.run(['node',ROOT+'/tools/sculta/bin/sculta.mjs','eval','--no-strict','--scene','--out',out,src],capture_output=True,text=True)
    if not os.path.exists(out) or 'ERR: line' in r.stdout+r.stderr: raise RuntimeError(r.stdout+r.stderr)
    b4=set(bpy.data.objects); mb=set(bpy.data.materials); bpy.ops.import_scene.gltf(filepath=out); new=[o for o in bpy.data.objects if o not in b4]; bpy.context.view_layer.update(); L=[]
    for o in new:
        if o.type!='MESH': continue
        me=o.data; me.calc_loop_triangles(); V=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',V); T_=np.empty(len(me.loop_triangles)*3,np.int32); me.loop_triangles.foreach_get('vertices',T_); M=np.array(o.matrix_world); L.append((o.name,V.reshape(-1,3)@M[:3,:3].T+M[:3,3],T_.reshape(-1,3),me.materials[0].name.split('.')[0]))
    for o in new: bpy.data.objects.remove(o)
    for m in [m for m in bpy.data.materials if m not in mb]: bpy.data.materials.remove(m)
    os.remove(src); return L
def jitter(parts,amt=1.,seed=3,small=.42,drop=.02):
    """hand-made irregularity: every small ornament gets its own size, tilt and seating; a few beads are missing"""
    r=np.random.RandomState(seed); out=[]
    for n,V,F,m in parts:
        c=V.mean(0); e=np.ptp(V,axis=0).max()
        if e<small:
            if e<.07 and m=='gold' and r.rand()<drop: continue
            A=r.normal(size=3)*np.array([.07,.07,.05])*amt; R_=Rx(A[0])@Ry(A[1])@Rz(A[2]); d=nrm(c*[1,1,0]+1e-9); V=(V-c)*(1+r.normal(size=3)*.055*amt)@R_.T+c+d*r.normal()*.045*e*amt+r.normal(size=3)*.022*e*amt
        out.append((n,V,F,m))
    return out
def batter(bm,sc,amt,seed=0):
    """hammered surface, dents and chipped rims, in rest units"""
    from mathutils import noise,Vector
    from mathutils.kdtree import KDTree
    r=np.random.RandomState(seed+9); vs=list(bm.verts); n=len(vs); kd=KDTree(n); [kd.insert(x.co,i) for i,x in enumerate(vs)]; kd.balance(); D=np.zeros(n)
    for _ in range(int(min(400,sum(f.calc_area() for f in bm.faces)*sc*sc*4.5*amt))):
        q=vs[r.randint(n)].co; rad=r.uniform(.035,.13)/sc; dp=r.uniform(.06,.17)*rad
        for co,i,ds in kd.find_range(q,rad): D[i]-=dp*(1-(ds/rad)**2)**2
    bm.normal_update()
    mv=[]
    for i,x in enumerate(vs):
        p=x.co*sc; ex=0.; l=0
        for e in x.link_edges: w=e.other_vert(x).co-x.co; ex-=w.dot(x.normal)/max(w.length,1e-9); l+=1
        ex=max(0.,ex/max(l,1)); h=noise.fractal(p*4.2,1.,2.,3)*.0085+noise.noise(p*15.)*.0040; ch=max(0.,noise.noise(p*11.+Vector((7,3,1)))-.18)*ex*.075; ch=min(ch,.22*sc*sum(e.calc_length() for e in x.link_edges)/max(l,1))
        mv.append(x.normal*((h-ch)*amt/sc+D[i]))
    for x,d in zip(vs,mv): x.co+=d
def finish(name,parts,coll,sc=1.,merge=1e-5,angle=42.,fine=.06,ao=.14,rays=28,bake_cav=True,age=0.):
    """parts [(name,V,faces,mat)] -> one object: welded, refined where faces are big, smooth by angle, with rest/cav/edge attributes. sc: rest units per local unit"""
    import bmesh
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    mats=[]; Vs=[];Ts=[];Qs=[];mt=[];mq=[];o=0
    for _,V,F,m in parts:
        m=MATOF.get(m,m); 
        if m not in mats: mats.append(m)
        F=F if isinstance(F,(list,tuple)) else [F]
        for f in F:
            if not len(f): continue
            if f.shape[1]==3: Ts.append(f+o); mt.append(np.full(len(f),mats.index(m)))
            else: Qs.append(f+o); mq.append(np.full(len(f),mats.index(m)))
        Vs.append(V); o+=len(V)
    V=np.concatenate(Vs); fl=([np.concatenate(Ts)] if Ts else [])+([np.concatenate(Qs)] if Qs else []); mi=np.concatenate(mt+mq); ob=mk_mesh(name,V,fl,coll); me=ob.data
    if len(mi)==len(me.polygons): me.polygons.foreach_set('material_index',mi.astype(np.int32))
    else: raise RuntimeError(f'{name}: validate dropped faces {len(mi)} {len(me.polygons)}')
    for m in mats: me.materials.append(bpy.data.materials[m])
    bm=bmesh.new(); bm.from_mesh(me); bmesh.ops.remove_doubles(bm,verts=bm.verts,dist=merge); bmesh.ops.dissolve_degenerate(bm,edges=bm.edges,dist=merge*.5)
    if fine:
        bmesh.ops.join_triangles(bm,faces=[f for f in bm.faces if len(f.verts)==3],angle_face_threshold=.25,angle_shape_threshold=.7,cmp_materials=True)
        for _ in range(4):
            es=[e for e in bm.edges if e.calc_length()>fine]
            if not es or len(bm.verts)>260000: break
            bmesh.ops.subdivide_edges(bm,edges=es,cuts=1,use_grid_fill=True)
        bmesh.ops.triangulate(bm,faces=[f for f in bm.faces if len(f.verts)>4])
    bmesh.ops.recalc_face_normals(bm,faces=bm.faces)
    if age: batter(bm,sc,age,len(name))
    ca=math.radians(angle)
    for e in bm.edges: e.smooth=not(len(e.link_faces)==2 and e.calc_face_angle(0.)>ca)
    for f in bm.faces: f.smooth=True
    bm.normal_update(); N_=len(bm.verts); X=np.array([v_.co[:] for v_ in bm.verts],np.float32); cav=np.ones(N_,np.float32); edge=np.zeros(N_,np.float32)
    if bake_cav:
        tr=BVHTree.FromBMesh(bm); r=np.random.RandomState(1); D=r.normal(size=(rays,3)); D/=np.linalg.norm(D,axis=1,keepdims=True); D=[Vector(d) for d in D]; d1=ao/sc*1.
        for i,v_ in enumerate(bm.verts):
            n=v_.normal; p=v_.co+n*(2e-3/sc); s=0.
            for d in D:
                q=(d+n*1.05); 
                if q.length<1e-3: continue
                h=tr.ray_cast(p,q.normalized(),d1)
                if h[0] is not None: s+=1.-.6*h[3]/d1
            cav[i]=1.-s/rays
            k=0.;l=0
            for e in v_.link_edges: w=e.other_vert(v_).co-v_.co; L_=w.length; k-= (w.dot(n)/L_ if L_>0 else 0.); l+=1
            edge[i]=max(0.,k/max(l,1))*1.6
    bm.to_mesh(me); bm.free(); attr(ob,'rest',X*sc,'FLOAT_VECTOR'); attr(ob,'cav',cav); attr(ob,'edge',np.minimum(edge,1.)); attr(ob,'bsc',np.full(N_,1/sc)); return ob
def ellipse(p):
    n,V,F,m=p; k=n.lower().lstrip('_').split('.')[0]
    if k[:7] in('flat_hb','flat_hr','flat_hs','flat_ht','flat_hg'): return n,(V-[np.sign(V[:,0].mean()),0,0])*[1.25,1.2,1.2]+[np.sign(V[:,0].mean()),0,0],F,m   # hip bosses
    if k.startswith('flat'):                                                                         # great clasp: proud and convex at the front
        X=(V-[0,-.70,0])*[1.28,1.35,1.28]; r=np.hypot(X[:,0],X[:,2]); X[:,1]-=.20*np.clip(1-(r/.60)**2,0,1); return n,X+[0,-.74,0],F,m
    r=np.hypot(V[:,0],V[:,1]); a=np.arctan2(V[:,0],-V[:,1]); d=r-1.; return n,np.stack([np.sin(a)*(1+d),-np.cos(a)*(.72+d),V[:,2]],1),F,m
def lathe(prof,n=8,at=(0,0,0),ax='z',mat='P_bronze',sq=(1,1)):
    a=np.linspace(0,2*np.pi,n,endpoint=False); P=np.array(prof,float); V=np.concatenate([np.stack([r*np.cos(a)*sq[0],r*np.sin(a)*sq[1],0*a+z],1) for r,z in P]); i=np.arange(n); j=(i+1)%n; m=len(P); Q=np.concatenate([np.stack([k*n+i,k*n+j,(k+1)*n+j,(k+1)*n+i],1) for k in range(m-1)])
    if ax=='-y': V=V[:,[0,2,1]]*np.array([1,-1,1])
    if ax=='x': V=V[:,[2,0,1]]
    keep=np.array([len(set(map(tuple,np.round(V[q],6))))>2 for q in Q]); return ('l',V+np.array(at),[Q[keep]],mat)
B={}
def item(f): B[f.__name__]=f; return f
def _jewel(name,**k):
    def f(c): q=k.get('sc',1.); finish(name+'.body',jitter(sculta(name),k.get('age',1.),small=.42/q),c,**k)
    B[name]=f
for _n in('P_cuff','P_armband','P_anklet','P_circlet','P_neck'): _jewel(_n,age=1.,fine=.045)
_jewel('P_earring',sc=2.4,age=.55,fine=.03)
@item
def P_belt(c):
    finish('P_belt.body',jitter([ellipse(p) for p in sculta('P_belt')],small=.3),c,age=1.,fine=.045); A=finish('P_belt.hangA',jitter(sculta('P_belt_hangA'),.6,drop=0),c,age=.6,fine=.04); H=finish('P_belt.hangB',jitter(sculta('P_belt_hangB'),.8,drop=0),c,age=.6,fine=.04); k=0
    for i in range(12):
        if i==0: continue
        a=2*np.pi*i/12; o=bpy.data.objects.new(f'P_belt.hang.{k}',(A if i%2 else H).data); c.objects.link(o); o.location=(1.095*math.sin(a),-.815*math.cos(a),-.235); o.rotation_euler=(0,0,a); s=1. if i%2 else .92; o.scale=(s,)*3; k+=1
    for i,(dx,s) in enumerate(((-.17,.92),(0,1.05),(.17,.92))): o=bpy.data.objects.new(f'P_belt.hang.{k}',(H if i==1 else A).data); c.objects.link(o); o.location=(dx,-.90,-.50+abs(dx)*.35); o.scale=(s*.9,)*3; k+=1
    for o in(A,H): bpy.data.objects.remove(o)
for _n in('P_gada','P_shield','P_sword','P_quiver','P_spear'):
    if _n!='P_quiver': _jewel(_n,sc=5.,merge=2e-6,fine=.02,age=.55)
def turnx(L): return [(n,V[:,[2,0,1]],F,m) for n,V,F,m in L]
@item
def P_arrow(c): finish('P_arrow.body',turnx(sculta('P_arrow')),c,sc=8.,merge=2e-6,fine=.03)
@item
def P_quiver(c):
    L=sculta('P_quiver'); A=sculta('P_arrow'); r=np.random.RandomState(4)
    for i in range(11):
        a=i*2.4; q=.047*math.sqrt((i+.5)/11); R=Rx(r.uniform(-.045,.045))@Ry(r.uniform(-.045,.045))@Rz(r.uniform(0,6.28)); z=r.uniform(-.03,.03)
        for n,V,F,m in A: V=V*[1,1,-1]+[0,0,.86]; L.append((n,V@R.T+v(q*math.cos(a),q*math.sin(a),-.265+z),F[:,::-1],m))      # points down, feathers out of the mouth
    finish('P_quiver.body',L,c,sc=6.,merge=2e-6,fine=.03)
@item
def P_gada_lo(c): finish('P_gada_lo.body',[lathe([(0,-.235),(.034,-.20),(.022,-.165),(.032,-.142),(.02,-.12)],8),lathe([(.024,-.12),(.024,.11)],8,mat='P_leather'),lathe([(.033,.12),(.033,.14),(.02,.155)],8),lathe([(.019,.14),(.019,.54)],8,mat='P_wood'),lathe([(.024,.52),(.034,.54),(.026,.6),(.06,.655)],8)]+[('h',(lambda q:q[1]*np.concatenate([np.where(np.arange(len(q[1]))[:,None]%2,.9,1.03)*np.ones((1,2)),np.ones((len(q[1]),1))],1))(q),q[2],q[3]) for q in[lathe([(.05,.655),(.11,.69),(.148,.735),(.158,.785),(.148,.835),(.11,.88),(.06,.91)],20,mat='P_gold')]]+[lathe([(.163,.777),(.169,.785),(.163,.793)],20),lathe([(.072,.89),(.066,.908),(.04,.925),(.02,.95),(0,.985)],10)],c,sc=5.,fine=0,rays=12)
@item
def P_spear_lo(c): finish('P_spear_lo.body',[lathe([(0,-1.055),(.02,-.97),(.018,-.90)],6),lathe([(.0145,-.95),(.0145,.95)],6,mat='P_wood'),lathe([(.021,-.12),(.021,.12)],6,mat='P_leather'),lathe([(.02,.90),(.029,1.0),(.014,1.08)],6),lathe([(.018,.72),(.036,.74),(.030,.84),(.018,.90)],7,mat='P_cloth'),lathe([(.012,1.05),(.043,1.11),(.044,1.15),(.023,1.26),(0,1.35)],4,mat='P_steel',sq=(1,.2))],c,sc=5.,fine=0,rays=12)
@item
def P_shield_lo(c): finish('P_shield_lo.body',[lathe([(0,.112),(.20,.094),(.345,.040),(.345,.028),(.20,.08),(0,.10)],28,ax='-y',mat='P_leather'),lathe([(.338,.044),(.352,.050),(.360,.037),(.352,.024),(.338,.030)],28,ax='-y'),lathe([(.218,.094),(.225,.101),(.232,.090)],28,ax='-y'),lathe([(.155,.102),(.12,.114),(.092,.120)],20,ax='-y',mat='P_gold'),lathe([(.098,.108),(.07,.126),(.04,.155),(0,.168)],16,ax='-y')]+[lathe([(.013,.0),(.009,.009),(0,.011)],5,at=(.31*math.sin(a),-.056,.31*math.cos(a)),ax='-y') for a in np.arange(12)*np.pi/6]+[lathe([(.014,-.065),(.014,.065)],6,mat='P_wood')],c,sc=5.,fine=0,rays=12)
@item
def P_sword_lo(c):
    b=np.linspace(0,1,13); w=np.maximum(.0015,(.0185+.0125*np.sin(np.pi*np.clip((b-.35)/.85,0,1)))*(1-np.clip((b-.72)/.28,0,1)**1.7)); cx=.030*np.sin(np.pi*b*.9)-.16*np.clip(b-.35,0,None)**2; z=.07+.75*b; h=.004*(1-.7*b); V=np.concatenate([np.stack([cx+w,0*b,z],1),np.stack([cx-w*.5,h,z],1),np.stack([cx-w*.8,0*b,z],1),np.stack([cx-w*.5,-h,z],1)]); i=np.arange(12); Q=np.concatenate([np.stack([k*13+i,k*13+i+1,((k+1)%4)*13+i+1,((k+1)%4)*13+i],1) for k in range(4)])
    g=tube(np.array([[-.055,0,.06],[-.045,0,.074],[-.02,0,.066],[.02,0,.066],[.05,0,.074],[.066,0,.056]]),.0075,6); finish('P_sword_lo.body',[('b',V,[Q],'P_steel'),('g',g[0],g[1],'P_bronze'),lathe([(.016,-.055),(.016,.06)],8,mat='P_leather',sq=(1.2,.9)),lathe([(0,-.098),(.022,-.08),(.012,-.056)],8),lathe([(.02,.054),(.026,.066),(.012,.095)],8)],c,sc=5.,fine=0,rays=12)
# ------------------------------------------------------------------ body-fitted pieces
def leafm(L_,w,h,nu=9,nt=7):
    u=np.linspace(0,1,nu); t=np.linspace(-1,1,nt); W=w*np.maximum(.04,(.55+1.6*u*(1-u))*(1-u**2.6)); X=h*(1-t[None]**8)*(.62+.38*np.cos(2*np.pi*t[None]))*(.45+.55*np.sin(np.pi*(.1+.8*u)))[:,None]; V=np.stack([X,W[:,None]*t[None],np.repeat((u*L_)[:,None],nt,1)],-1).reshape(-1,3); i=(np.arange(nu-1)[:,None]*nt+np.arange(nt-1)).ravel(); return V,np.stack([i,i+1,i+nt+1,i+nt],1)
def rosm(R_,n,h,m=6):
    """lotus boss, normal +X"""
    a=np.arange(n*m)*2*np.pi/(n*m); c=np.abs(np.cos(n*a/2))**.7; q=np.linspace(.1,1,8)[:,None]; r=R_*(.88+.12*c)*q; x=h*(.35+.65*np.sin(np.pi*(.12+.88*q)))*(.45+.55*c)*(1-q**7); V=np.stack([x,r*np.sin(a),r*np.cos(a)],-1).reshape(-1,3); k=n*m; i=np.arange(7)[:,None]*k; j=np.arange(k); V=np.concatenate([V,[[h*.7,0,0]]]); return V,[np.stack([i+j,i+(j+1)%k,i+k+(j+1)%k,i+k+j],-1).reshape(-1,4),np.stack([(j+1)%k,j,np.full(k,len(V)-1)],1)]
class Fit:
    """straps and plates that hug a mh body in its rest pose"""
    def __init__(s,h,lo=False):
        import mh; from mathutils.bvhtree import BVHTree
        nb=mh.BODY.max()+1; s.h=h; s.lo=lo; s.L=[]; s.bv=BVHTree.FromPolygons([tuple(x) for x in h.V[:nb]],[tuple(int(q) for q in f) for f in mh.BODY])
    def add(s,V,F,mat): s.L.append(('p',V,F if isinstance(F,list) else [F],mat))
    def put(s,M,p,d,up,mat,sc=1.):
        """ornament with local X = outward, Z = up"""
        V,F=M; d=nrm(d); up=nrm(up-d*np.dot(up,d)); s.add(p+(V*sc)@np.stack([d,np.cross(up,d),up]),F,mat)
    def strap(s,cen,ax,up0,wd,mat,off=.007,th=.006,n=64,a0=0.,a1=2*np.pi,sm_=3,rim='P_bronze',studs=0,m=5,flare=0.,bulge=0.,rr_=.0042,scal=0.):
        from mathutils import Vector
        lo=s.lo; 
        if lo: n=max(8,n//4); m=2 if not bulge else 3
        ax=nrm(ax); u=nrm(up0-ax*np.dot(up0,ax)); w=np.cross(ax,u); full=a1-a0>6.2; A=np.linspace(a0,a1,n,endpoint=not full); sv=np.linspace(-.5,.5,m); G=np.zeros((n,m,3)); R=np.zeros((n,m)); D=u*np.cos(A)[:,None]+w*np.sin(A)[:,None]
        for j,q in enumerate(sv):
            for i in range(n): o=cen+ax*q*wd; h_=s.bv.ray_cast(Vector(o),Vector(D[i]),.6); R[i,j]=h_[3] if h_[0] is not None else np.nan
        for j in range(m): x=R[:,j]; b=np.isnan(x); x[b]=np.interp(A[b],A[~b],x[~b]) if (~b).any() else .1
        for _ in range(sm_): Q_=np.maximum(R,(np.roll(R,1,0)+np.roll(R,-1,0))/2) if full else R; R=.5*R+.5*Q_; R=.6*R+.4*R.mean(1,keepdims=True)
        for j,q in enumerate(sv): wv=q*wd+(scal*wd*(np.abs(np.sin(A*6))-.5) if j==0 else 0.); G[:,j]=cen+ax*(np.ones(n)*wv)[:,None]+D*(R[:,j]+off+flare*(.5+q)+bulge*(1-4*q*q))[:,None]
        O=G+D[:,None]*th; k=n if full else n-1; i=np.arange(k)[:,None]; i2=(i+1)%n; j=np.arange(m-1); q=lambda b:np.stack([b+i*m+j,b+i2*m+j,b+i2*m+j+1,b+i*m+j+1],-1).reshape(-1,4); nn=n*m; F=[q(0)[:,::-1],q(nn)]; e_=np.arange(k)
        for e in(0,m-1): F.append(np.stack([e_*m+e,((e_+1)%n)*m+e,((e_+1)%n)*m+e+nn,e_*m+e+nn],1))
        if not full:
            for e in(0,(n-1)*m): F.append(np.stack([e+j,e+j+1,e+j+1+nn,e+j+nn],1))
        s.add(np.concatenate([G.reshape(-1,3),O.reshape(-1,3)]),[np.concatenate(F)],mat)
        if rim:
            ed=[O[:,0],O[:,-1]] if full or lo else [np.concatenate([O[:,0],O[-1,1:],O[::-1,-1][1:],O[0,::-1][1:]])]
            for P in ed: P=P-th*.3*nrm(P-cen); P=np.concatenate([P,P[:1]]) if full else P; t=tube(P,rr_,3 if lo else 8,cap=not full); s.add(t[0],t[1],rim)
        if studs and not lo:
            for i_ in range(0,k,max(1,k//studs)):
                q_=lathe([(.0075,-.001),(.0072,.002),(.005,.0045),(0,.006)],9); s.put((q_[1][:,[2,0,1]],q_[2]),O[i_,m//2],D[i_],ax,'P_gold')
        s.O=O; s.D=D; s.ax=ax; return O,D
def _pauldron(f):
    h=f.h; J=h.J; lo=f.lo; E,Sh=J['l-elbow'],J['l-shoulder']; ax=nrm(E-Sh); up=nrm(v(.35,0,1)); a_=1.45
    f.strap(Sh+ax*.055,ax,up,.165,'P_leather',off=.008,th=.005,n=40,a0=-a_,a1=a_,m=8,rim=None,sm_=1)
    ls=((.118,.050,.016),(.082,.052,.022),(.044,.054,.028),(.002,.060,.036))
    for k,(p,wd,off) in enumerate(ls if not lo else ls[1::2]):
        O,D=f.strap(Sh+ax*p,-ax,up,wd,'P_bronze' if k%2 else 'P_leather',off=off,th=.0045,n=48,a0=-a_+.06*k,a1=a_-.06*k,m=6,sm_=1,flare=-.007,bulge=.004,rr_=.0036,scal=.22 if not lo else 0.)
        if lo: continue
        for i in range(3,45,5 if k%2 else 7):
            if k%2: f.put(leafm(.034,.011,.0045),O[i,1]-D[i]*.001,D[i],ax*-1.,'P_gold',1.)
            else: q_=lathe([(.006,-.001),(.0055,.002),(0,.005)],8); f.put((q_[1][:,[2,0,1]],q_[2]),O[i,2],D[i],ax,'P_gold')
    O,D=f.O,f.D; i=len(O)//2; p=O[i].mean(0); d=nrm(D[i]-ax*.35)
    if lo: q_=lathe([(.034,-.003),(.026,.010),(0,.018)],9); f.put((q_[1][:,[2,0,1]],q_[2]),p,d,ax,'P_gold')
    else:
        q_=lathe([(.040,-.006),(.043,.001),(.040,.006),(.034,.005)],32); f.put((q_[1][:,[2,0,1]],q_[2]),p,d,ax,'P_bronze'); f.put(rosm(.036,12,.014),p+d*.002,d,ax,'P_gold'); f.put(rosm(.021,8,.012),p+d*.010,d,ax,'P_gold'); q_=lathe([(.009,0),(.007,.006),(0,.009)],12); f.put((q_[1][:,[2,0,1]],q_[2]),p+d*.018,d,ax,'P_gem')
        for sg in(1,-1):                                                       # tie thongs under the arm
            j=0 if sg<0 else -1; a=O[j,2]; b=Sh+ax*.02-up*.075; t=np.linspace(0,1,14)[:,None]; g=tube(a*(1-t)+b*t+v(0,sg*.02,0)*np.sin(np.pi*t),.0035,6); f.add(g[0],g[1],'P_leather')
def _bracer(f,side):
    J=f.h.J; lo=f.lo; E,W=J[side+'-elbow'],J[side+'-hand']; ax=nrm(E-W); L_=np.linalg.norm(E-W); up=nrm(v(0,-.2,1)); c=W+ax*L_*.40; wd=L_*.56
    f.strap(c,ax,up,wd,'P_leather',off=.004,th=.005,n=44,m=9,flare=.006,sm_=1,rr_=.0046)
    for k,q in enumerate((-.40,.40)): f.strap(c+ax*wd*q,ax,up,.018,'P_bronze',off=.010+.004*k,th=.004,n=44,m=3,rim=None,sm_=1,studs=14)
    if lo: f.strap(c,ax,up,wd*.62,'P_bronze',off=.012,th=.004,n=28,a0=-1.,a1=1.,m=2,rim=None); return
    for k,a in enumerate((-1.30,-.78,-.26,.26,.78,1.30)):                       # splints on the outer side
        O,D=f.strap(c,ax,up,wd*(.70-.05*abs(k-2.5)),'P_bronze',off=.011,th=.004,n=7,a0=a-.20,a1=a+.20,m=9,rim='P_bronze',sm_=0,rr_=.0021,bulge=.002)
        for q in(1,4): f.put(leafm(.040,.0095,.004),O[3,q],D[3],ax,'P_gold')
        q_=lathe([(.005,-.001),(.0045,.002),(0,.004)],8); [f.put((q_[1][:,[2,0,1]],q_[2]),O[3,q],D[3],ax,'P_gold') for q in(0,8)]
    for sg in(1,-1):                                                           # cross lacing on the inner side
        t=np.linspace(-.36,.36,60); P=[]
        for x in t: 
            from mathutils import Vector
            o=c+ax*x*wd; a=math.pi+sg*.38*math.sin(x*26); d=up*math.cos(a)+np.cross(ax,up)*math.sin(a); r=f.bv.ray_cast(Vector(o),Vector(d),.4); P.append(o+d*((r[3] or .04)+.0125))
        g=tube(np.array(P),.0028,6); f.add(g[0],g[1],'P_cloth2')
def _belts(f,tabs=True):
    J=f.h.J; lo=f.lo; pv=J['pelvis']; cb=v(0,.015,pv[2]+.085); f.strap(cb,v(0,0,1),v(0,-1,0),.088,'P_leather',off=.005,sm_=5,n=80,rim=None); O,D=f.strap(cb,v(0,0,1),v(0,-1,0),.056,'P_leather',off=.011,studs=22,sm_=5,n=80); p,d=O[0].mean(0),D[0]
    if lo: q_=lathe([(.046,-.004),(.040,.008),(.024,.013),(0,.019)],10); f.put((q_[1][:,[2,0,1]],q_[2]),p,d,v(0,0,1),'P_gold')
    else:
        q_=lathe([(.050,-.006),(.054,.0),(.050,.007),(.042,.006)],36); f.put((q_[1][:,[2,0,1]],q_[2]),p,d,v(0,0,1),'P_bronze'); f.put(rosm(.045,12,.016),p+d*.002,d,v(0,0,1),'P_gold'); f.put(rosm(.026,8,.014),p+d*.012,d,v(0,0,1),'P_gold')
        for i in range(5,76,10): f.put(rosm(.018,8,.007),O[i].mean(0),D[i],v(0,0,1),'P_bronze')
        for i in((3,6,9,71,74,77) if tabs else()):                                               # hanging leather tabs with bronze ends
            a=O[i,0]-D[i]*.006; t=np.linspace(0,1,8); w=.017*(1-.25*t); T_=nrm(np.cross(v(0,0,1),D[i])); P=np.stack([a+D[i]*(.012*math.sin(x*2.2))-v(0,0,1)*x*.135+T_*y*wv for x,wv in zip(t,w) for y in(-1,-.4,.4,1)]); k=(np.arange(7)[:,None]*4+np.arange(3)).ravel(); q=np.stack([k,k+1,k+5,k+4],1); f.add(np.concatenate([P,P+D[i]*.004]),[np.concatenate([q[:,::-1],q+32])],'P_leather'); f.put(leafm(.045,.013,.004),P[-3:-1].mean(0)+D[i]*.005+v(0,0,.040),D[i],v(0,0,-1),'P_bronze'); q_=lathe([(.006,-.001),(.0055,.002),(0,.005)],8); f.put((q_[1][:,[2,0,1]],q_[2]),P[9:11].mean(0)+D[i]*.005,D[i],v(0,0,1),'P_gold')
    sh=J['l-shoulder']; a=v(.115,0,sh[2]+.02); b=v(-.10,0,pv[2]+.10); ax=nrm(np.cross(nrm(a-b),v(0,1,0))); O,D=f.strap((a+b)/2+v(0,.02,0),ax,v(0,-1,0),.046,'P_leather',studs=30,sm_=6,n=90)
    if not lo: q_=lathe([(.030,-.004),(.032,.001),(.028,.005),(.022,.004)],24); f.put((q_[1][:,[2,0,1]],q_[2]),O[0].mean(0),D[0],ax,'P_bronze'); f.put(rosm(.026,10,.010),O[0].mean(0),D[0],ax,'P_gold')
def _kit(name,lo,fns):
    def g(c):
        import mh; h=mh.vanara()
        for part,fn in fns:
            f=Fit(h,lo); fn(f); L=f.L
            if part=='pauldronR': L=[(n,V*[-1,1,1],[q[:,::-1] for q in F],m) for n,V,F,m in L]
            finish(name+('_lo' if lo else '')+'.'+part,L if lo else jitter(L,.5,small=.05,drop=0),c,sc=5.,merge=1e-6,fine=0 if lo else .02,rays=12 if lo else 24,ao=.10,age=0. if lo else .45)
    B[name+('_lo' if lo else '')]=g
_br=lambda f:(_bracer(f,'l'),_bracer(f,'r'))
for _l in(False,True): _kit('P_harness',_l,[('body',_belts),('pauldron',_pauldron),('pauldronR',_pauldron),('bracer',_br)]); _kit('P_pauldron',_l,[('body',_pauldron)]); _kit('P_bracer',_l,[('body',_br)])
@item
def P_thread(c):
    import mh; h=mh.hanuman(); J=h.J; f=Fit(h); pv=J['pelvis']; sh=J['l-shoulder']; nk=J['neck']; a=v(sh[0]*.62,0,sh[2]+.05); b=v(-sh[0]*.72,0,pv[2]+.12); ax=nrm(np.cross(nrm(a-b),v(0,1,0))); O,D=f.strap((a+b)/2+v(0,.02,0),ax,v(0,-1,0),.020,'P_cloth2',off=.004,sm_=8,n=160,rim=None); f.L=[]; C=O.mean(1); n=len(C); T_=nrm(np.roll(C,-1,0)-np.roll(C,1,0)); r=np.random.RandomState(1)
    for k in range(3):                                                         # three cords, each a two-ply twist, lying side by side and crossing a little
        off=(k-1)*.0052+.0032*np.sin(np.arange(n)*2*np.pi/n*(2+k)+k*2); ce=C+ax*off[:,None]+D*.0015*np.sin(np.arange(n)*2*np.pi/n*(3+k)+k)[:,None]
        s_=np.linspace(0,n,n*8+1); i0=s_.astype(int)%n; fr_=(s_-s_.astype(int))[:,None]; P=ce[i0]*(1-fr_)+ce[(i0+1)%n]*fr_; Dn=nrm(D[i0]*(1-fr_)+D[(i0+1)%n]*fr_)
        for q in(0,np.pi): w=s_*2*np.pi*130/n+q; g=tube(P+Dn*(.0012*np.cos(w))[:,None]+ax*(.0012*np.sin(w))[:,None],.00155,5,cap=False); f.add(g[0],g[1],'P_cotton')
    i=int(n*.10); p,d,t=C[i],D[i],T_[i]; s_=np.linspace(0,1,150); K=p+d*.004+(t[None]*(.011*np.sin(4*np.pi*s_))[:,None]+ax*(.009*np.sin(6*np.pi*s_+.5))[:,None]+d*(.0045*np.cos(10*np.pi*s_))[:,None]); g=tube(K,.0026,7); f.add(g[0],g[1],'P_cotton')
    for k in range(3): u=np.linspace(0,1,20)[:,None]; g=tube(p+d*.006+ax*(k-1)*.004+v(0,0,-1)*u*(.055+.01*k)+d*.004*np.sin(u*3)+t*(k-1)*.010*u,np.interp(u[:,0],[0,.8,1],[.0016,.0017,.0028]),6); f.add(g[0],g[1],'P_cotton')
    finish('P_thread.body',f.L,c,sc=8.,merge=1e-7,fine=0,rays=10,ao=.12)
# ------------------------------------------------------------------ rudraksha beads and small ornaments
def rudra(seed,nu=26,nv=17,lo=False):
    """one bead, radius 1, string hole along Z: five clefts, warty ridges, sunken poles"""
    r=np.random.RandomState(seed)
    if lo: nu,nv=4,3
    a=np.arange(nu)*2*np.pi/nu; b=np.linspace(.16 if not lo else .30,np.pi-(.16 if not lo else .30),nv); A,B_=np.meshgrid(a,b); D=np.stack([np.sin(B_)*np.cos(A),np.sin(B_)*np.sin(A),np.cos(B_)],-1); R=np.ones(A.shape)
    if lo: R*=r.uniform(.90,1.08,A.shape)
    else:
        f=r.choice([5,5,5,6,4]); w=A*f/2+r.uniform(0,6)+.16*np.sin(B_*2+r.uniform(0,6)); cl=np.abs(np.sin(w)); R-=.27*np.exp(-(cl/.15)**2)*np.sin(B_)**.5                      # clefts
        C=r.normal(size=(95,3)); C/=np.linalg.norm(C,axis=1,keepdims=True); d=np.sort(np.arccos(np.clip(D@C.T,-1,1)),-1); R+=.135*np.clip(1-d[...,0]/.21,0,1)**.8-.075*np.clip(1-(d[...,1]-d[...,0])/.05,0,1); R*=1+.05*np.sin(A+r.uniform(0,6))*np.sin(B_)
        R*=1-.22*np.exp(-(np.minimum(B_,np.pi-B_)/.30)**2)
    V=(D*R[...,None]*[1,1,r.uniform(.86,1.0)]).reshape(-1,3); i=np.arange(nv-1)[:,None]*nu; j=np.arange(nu); Q=np.stack([i+j,i+nu+j,i+nu+(j+1)%nu,i+(j+1)%nu],-1).reshape(-1,4); V=np.concatenate([V,[[0,0,V[:nu,2].mean()-.06*(not lo)],[0,0,V[-nu:,2].mean()+.06*(not lo)]]]); k=nu*nv
    return V,[Q,np.concatenate([np.stack([j,(j+1)%nu,np.full(nu,k)],1),np.stack([k-nu+(j+1)%nu,k-nu+j,np.full(nu,k+1)],1)])]
def bead_parts(P,rad,lo=False,seed=0,closed=True,irr=.13,gap=.16,skip=None,cord='P_thread',gold=0,res=(38,25),mat='P_rudra'):
    """irregular beads threaded on a visible cord along a curve P [n,3]; returns parts for finish()"""
    r=np.random.RandomState(seed); P=np.asarray(P,float); Pc=np.concatenate([P,P[:1]]) if closed else P; s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(Pc,axis=0),axis=1))]); at=lambda x:np.stack([np.interp(x,s,Pc[:,k]) for k in range(3)],-1); L=[]; pr=[rudra(k,*res,lo=lo) for k in range(3 if lo else 9)]
    n=max(3,int(round(s[-1]/(2*rad*(1+gap/2))))); g=r.uniform(1-irr,1+irr,n); g*=s[-1]/g.sum()/2; c=np.cumsum(2*g)-g
    for i in range(n):
        if skip is not None and skip(c[i]/s[-1]): continue
        p=at(c[i]); t=nrm(at(min(c[i]+g[i]*.5,s[-1]))-at(max(c[i]-g[i]*.5,0))); q=nrm(np.cross(t,r.normal(size=3))); R_=np.stack([q,np.cross(t,q),t],1); rr_=g[i]/(1+gap/2)*r.uniform(.97,1.03)
        if gold and i%gold==gold//2: m=lathe([(0,-.8),(.55,-.75),(.95,-.35),(1.,0),(.95,.35),(.55,.75),(0,.8)],6 if lo else 18); L.append(('g',(m[1]*rr_*.8)@R_.T+p,m[2],'P_gold')); continue
        V,F=pr[r.randint(len(pr))]; L.append(('b',(V*rr_)@R_.T+p+r.normal(size=3)*rad*.05,F,mat))
    m_=len(P) if not lo else max(8,len(P)//6); u=np.linspace(0,s[-1],m_ if not closed else m_+1); q=tube(at(u),rad*(.16 if not lo else .2),3 if lo else 6,cap=not closed); L.append(('c',q[0],q[1],cord)); return L
def beads(P,rad,name='mala',coll=None,lo=False,seed=0,closed=True,**k):
    """PUBLIC: string rudraksha beads on any curve you computed yourself, e.g. on a different chest. Returns the object (rest pose of your curve)"""
    collection('P_mala1'); ob=finish(name,bead_parts(P,rad,lo,seed,closed,**k),coll or bpy.context.scene.collection,sc=9.,merge=1e-7,fine=0,rays=10 if lo else 16,ao=.12,angle=179)
    for s in ob.material_slots: _wrap(s.material)
    return ob
def drape(h,drop,rad,W=.092,n=260,dx=0.,fr=.62):
    """closed loop round the neck of a mh body in rest pose, hanging to `drop` metres under the neck joint, lying on the skin"""
    from mathutils import Vector
    f=Fit(h); ne=h.J['neck']; c=v(0,ne[1]+.012,0); b0=math.pi*fr*.5; H=[]
    ray=lambda o,d:f.bv.ray_cast(Vector(o),Vector(d),1.)
    for b in np.linspace(np.pi,b0,40):                                         # back of the neck -> over the trapezius
        x,y=W*math.sin(b),-W*math.cos(b)*(1. if b<np.pi/2 else .82); r_=ray((x,c[1]+y,ne[2]+.075),(0,0,-1)); H.append(np.array(r_[0] if r_[0] is not None and r_[0].z>ne[2]-.075 else f.bv.find_nearest(Vector((x,c[1]+y,ne[2]-.01)))[0]))
    H=np.array(H); t0=H[-1]; zb=ne[2]-drop; u=np.linspace(1,0,120)[1:]; k=2.6; X=t0[0]*np.sign(u)*np.abs(u)**.92; Z=zb+(t0[2]-zb)*(np.cosh(k*u)-1)/(math.cosh(k)-1); F_=[]
    for x,z in zip(X,Z): r_=ray((x,-1.,z),(0,1,0)); F_.append(r_[0][1] if r_[0] is not None else np.nan)
    F_=np.array(F_); b=np.isnan(F_); F_[b]=np.interp(np.nonzero(b)[0],np.nonzero(~b)[0],F_[~b])
    y=np.concatenate([H[:,1][-12:],F_]); 
    s_=np.concatenate([Z]); hull=F_.copy()                                      # a hanging string spans hollows: convex envelope in the (z,y) plane
    for i in range(len(F_)):
        for j in(20,40,70):
            a_,b_=max(0,i-j),min(len(F_)-1,i+j); 
            if b_>a_: w=(i-a_)/(b_-a_); hull[i]=min(hull[i],F_[a_]*(1-w)+F_[b_]*w)
    half=np.concatenate([H,np.stack([X,hull,Z],1)]); full=np.concatenate([half,half[::-1][1:-1]*[-1,1,1]]); full[:,0]+=dx*np.clip((ne[2]-full[:,2])/max(drop,.01),0,1)
    s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(np.concatenate([full,full[:1]]),axis=0),axis=1))]); q=np.linspace(0,s[-1],n,endpoint=False); Pc=np.concatenate([full,full[:1]]); P=np.stack([np.interp(q,s,Pc[:,k]) for k in range(3)],1)
    for _ in range(6): P=.5*P+.25*(np.roll(P,1,0)+np.roll(P,-1,0))
    for _ in range(3):                                                         # sit on the skin, one bead radius out
        for i in range(n):
            r_=f.bv.find_nearest(Vector(P[i])); no=np.array(r_[1]); d=(P[i]-np.array(r_[0]))@no
            if d<rad*.97: P[i]+=no*(rad*.97-d)
        P=.7*P+.15*(np.roll(P,1,0)+np.roll(P,-1,0))
    return P
def _tassel(p,L_,r_,lo,seed=0,up=v(0,0,1),mat='P_thread'):
    r=np.random.RandomState(seed); L=[]
    if lo: q=lathe([(r_*.5,0),(r_*.9,-L_*.25),(r_*1.2,-L_),(0,-L_)],5,mat=mat); return [('t',q[1]+p,q[2],mat)]
    q=lathe([(0,.002),(r_*.55,0),(r_*.75,-.10*L_),(r_*.6,-.2*L_),(0,-.2*L_)],14,mat='P_gold'); L.append(('c',q[1]+p,q[2],'P_gold'))
    for i in range(34): a=r.uniform(0,6.28); d=v(math.cos(a),math.sin(a),0)*r_*math.sqrt(r.rand())*.55; u=np.linspace(0,1,9)[:,None]; q=tube(p+d+v(0,0,-1)*u*L_*r.uniform(.8,1.05)+d*u*1.1+v(math.sin(i),math.cos(i*2),0)*r_*.12*np.sin(u*5+i),r_*.075,5); L.append(('t',q[0],q[1],mat))
    return L
def _malas(k,lo):
    drop,rad,W,seed=((.15,.0088,.080,1),(.27,.0105,.092,2),(.44,.0122,.104,3))[k]
    def g(c):
        import mh; h=mh.vanara(); P=drape(h,drop,rad,W,dx=(.004,-.008,.012)[k]); i=int(np.argmin(P[:,2])); L=bead_parts(P,rad,lo,seed,gold=0 if k else 9)
        if k:                                                                  # guru bead and cord tassel at the lowest point
            V,F=rudra(40,lo=lo); q=P[i]+v(0,-rad*.35,-rad*1.75); L.append(('g',V*rad*1.35+q,F,'P_rudra')); L+=_tassel(q-v(0,0,rad*1.25),rad*4.6,rad*.95,lo,k)
        n=f'P_mala{k+1}'+('_lo' if lo else ''); finish(n+'.body',L,c,sc=9.,merge=1e-7,fine=0,rays=8 if lo else 18,ao=.12,angle=179)
    B[f'P_mala{k+1}'+('_lo' if lo else '')]=g
def circ(R,n=200,z=0.,wz=0.,k=3,ph=0.): a=np.linspace(0,2*np.pi,n,endpoint=False); return np.stack([R*np.sin(a),-R*np.cos(a),z+wz*np.sin(k*a+ph)],1)
def _small(lo):
    e='_lo' if lo else ''
    def wrist(c):
        L=[]; rows=5; rb=.128
        for i in range(rows): L+=bead_parts(circ(1.105+.02*math.sin(i*2.1),z=(i-2)*.222,wz=.022,k=2+i%2,ph=i*1.7)@Rz(i*.115).T,rb if not lo else .205,lo,10+i,irr=.09,gap=.05,res=(26,17))
        finish('P_wristwrap'+e+'.body',L,c,sc=.9,merge=1e-6,fine=0,rays=8 if lo else 16,ao=.14,angle=179)
    def tie(c):
        L=bead_parts(circ(1.13,z=.15,wz=.03),.150 if not lo else .20,lo,21,irr=.10,gap=.06)+bead_parts(circ(1.15,z=-.15,wz=.035,ph=1.)@Rz(.1).T,.155 if not lo else .20,lo,22,irr=.10,gap=.06)
        if not lo:
            r=np.random.RandomState(4)                                          # knot with two loose cord ends, at the back (+Y)
            u=np.linspace(0,1,90)[:,None]; q=tube(v(0,1.30,0)+np.concatenate([.13*np.sin(4*np.pi*u),.07*np.cos(10*np.pi*u),.14*np.sin(6*np.pi*u+.6)],1),.030,7); L.append(('k',q[0],q[1],'P_thread'))
            for sg in(1,-1): u=np.linspace(0,1,24)[:,None]; q=tube(np.concatenate([sg*(.05+.22*u)+.04*np.sin(u*6),1.32+.16*np.sin(u*2.6),-.95*u**1.15],1),.026,7); L.append(('e',q[0],q[1],'P_thread')); V,F=rudra(60+sg); L.append(('b',V*.085+[sg*.27+.04*math.sin(6),1.32+.16*math.sin(2.6),-1.0],F,'P_rudra'))
        finish('P_hairtie'+e+'.body',L,c,sc=.9,merge=1e-6,fine=0,rays=8 if lo else 16,ao=.14,angle=179)
    def hoop(c):
        R_=.0150; n=16 if lo else 96; a=np.linspace(0,2*np.pi,n+1)[:-1]; th=.0011+.0017*(.5-.5*np.cos(a))**1.5; C=np.stack([R_*np.sin(a),0*a,-R_+R_*np.cos(a)],1); P=np.concatenate([C,C[:1]]); q=tube(P,np.concatenate([th,th[:1]]),5 if lo else 18,cap=False); L=[('h',q[0],q[1],'P_gold')]
        if not lo:
            for x in np.linspace(-1.05,1.05,13): m=lathe([(0,-.0011),(.0009,-.0007),(.0012,0),(.0009,.0007),(0,.0011)],10); aa=np.pi+x; ro=R_+.0011+.0017*(.5-.5*math.cos(aa))**1.5+.0007; L.append(('b',m[1]+[ro*math.sin(aa),0,-R_+ro*math.cos(aa)],m[2],'P_gold'))
            for x in(-1.3,1.3):
                aa=np.pi+x; o=np.array([R_*math.sin(aa),0,-R_+R_*math.cos(aa)]); d=v(math.cos(aa),0,-math.sin(aa))
                for y in(-.0011,0,.0011): b_=np.linspace(0,2*np.pi,25); e1=nrm(o-v(0,0,-R_)); q=tube(o+d*y+np.outer(np.cos(b_),e1)*.0027+np.outer(np.sin(b_),v(0,1,0))*.0027,.00042,6); L.append(('w',q[0],q[1],'P_bronze'))
        finish('P_earhoop'+e+'.body',L,c,sc=30.,merge=1e-8,fine=0,rays=8 if lo else 18)
    def bell(c):
        ns=6 if lo else 32; L=[]; b_=np.linspace(-.6,np.pi*1.55,9 if lo else 40); q=tube(np.stack([0*b_,.0038*np.sin(b_)*1.,-.0038+.0038*np.cos(b_)],1),.00045,3 if lo else 8); L.append(('hook',q[0],q[1],'P_gold')); t=np.linspace(0,1,3 if lo else 12)[:,None]; q=tube(np.concatenate([0*t+.0004*np.sin(t*4),0*t,-.0076-.0185*t],1),.00036,3 if lo else 8); L.append(('wire',q[0],q[1],'P_gold'))
        pf=[(0,-.0255),(.0010,-.0258),(.0016,-.0268),(.0011,-.0278),(.0030,-.0290),(.0052,-.0312),(.0062,-.0345),(.0066,-.0385),(.0078,-.0415),(.0088,-.0426),(.0088,-.0434),(.0076,-.0432),(.0058,-.0390),(.0050,-.0330),(0,-.0300)]; q=lathe(pf if not lo else [pf[0],pf[2],pf[4],pf[6],pf[9],(0,-.040)],ns); L.append(('bell',q[1],q[2],'P_gold'))
        if not lo:
            for z,r_ in((-.0352,.0064),(-.0372,.0066),(-.0410,.0076)): q=tube(circ(r_,48,z)[list(range(48))+[0]],.00028,6,cap=False); L.append(('r',q[0],q[1],'P_gold'))
            for a in np.arange(14)*2*np.pi/14: X_,F=leafm(.0042,.0011,.0005,6,5); d=v(math.sin(a),-math.cos(a),0); w_=v(0,0,1); L.append(('l',X_@np.stack([nrm(d+w_*.35),np.cross(w_,d),nrm(-w_+d*.22)])+d*.0050+[0,0,-.0308],[F],'P_gold'))
        q=lathe([(0,-.0400),(.0006,-.0405),(.0006,-.0440),(.0017,-.0455),(.0017,-.0470),(0,-.0482)],5 if lo else 14); L.append(('cl',q[1],q[2],'P_bronze')); finish('P_earbell'+e+'.body',L,c,sc=30.,merge=1e-8,fine=0,rays=8 if lo else 18)
    def cord(c):
        import mh; h=mh.vanara(); P=drape(h,.205,.0024,.076,n=60 if lo else 420); i=int(np.argmin(P[:,2])); n=len(P); T_=nrm(np.roll(P,-1,0)-np.roll(P,1,0)); N1=nrm(np.cross(T_,v(0,.3,1))); N2=np.cross(T_,N1); L=[]
        if lo: q=tube(np.concatenate([P,P[:1]]),.0024,3,cap=False); L.append(('c',q[0],q[1],'P_leather'))
        else:
            m=n*6; s_=np.arange(m+1)/6.; k=s_.astype(int)%n; f=(s_-s_.astype(int))[:,None]; I=lambda X:X[k]*(1-f)+X[(k+1)%n]*f
            for ph in np.arange(3)*2*np.pi/3: w=(s_*2*np.pi*150/n+ph)[:,None]; q=tube(I(P)+I(N1)*np.cos(w)*.00095+I(N2)*np.sin(w)*.00095,.00105,5,cap=False); L.append(('c',q[0],q[1],'P_leather'))
        p=P[i]+v(0,-.004,-.002); sc_=.030; X_,F=leafm(sc_*1.25,sc_*.42,.0040,14 if not lo else 5,11 if not lo else 4); R_=np.stack([v(0,-1,0),v(1,0,0),v(0,0,-1)]); L.append(('p',X_@R_+p+v(0,-.003,-.008),[F],'P_gold')); L.append(('p2',(X_*[-.5,1,1])@R_+p+v(0,-.003,-.008),[F[:,::-1]],'P_bronze'))
        if not lo:
            b_=np.linspace(0,2*np.pi,33); q=tube(p+np.stack([0*b_,.0042*np.cos(b_),-.003+.0042*np.sin(b_)],1),.0011,8); L.append(('ring',q[0],q[1],'P_gold')); g_=rosm(.0085,8,.0035); L.append(('ros',g_[0]@R_+p+v(0,-.0062,-.022),g_[1],'P_gold')); q=lathe([(.0032,-.001),(.0028,.001),(0,.0026)],14); L.append(('gem',q[1][:,[0,2,1]]*[1,-1,1]+p+v(0,-.0090,-.022),q[2],'P_gem'))
            for z in np.linspace(.12,.9,12): m=lathe([(0,-.0012),(.0009,-.0008),(.0012,0),(.0009,.0008),(0,.0012)],8); w=sc_*.42*max(.04,(.55+1.6*z*(1-z))*(1-z**2.6)); [L.append(('b',m[1]+p+v(sg*w,-.0035,-.008-z*sc_*1.25),m[2],'P_gold')) for sg in(1,-1)]
        for d in((-9,-6,6,9) if not lo else()): V,F=rudra(70+d); j=(i+d)%n; L.append(('b',V*.0052+P[j]+v(0,-.0025,0),F,'P_rudra'))
        finish('P_neckcord'+e+'.body',L,c,sc=9.,merge=1e-7,fine=0,rays=8 if lo else 16,ao=.10)
    B.update({'P_wristwrap'+e:wrist,'P_hairtie'+e:tie,'P_earhoop'+e:hoop,'P_earbell'+e:bell,'P_neckcord'+e:cord})
for _l in(False,True):
    for _k in range(3): _malas(_k,_l)
    _small(_l)
# ------------------------------------------------------------------ bow
@item
def P_bow(c):
    """slim recurve; limb bend is an arc-length preserving curvature change so 'draw' looks right"""
    n=61; s=np.linspace(0,1,n); Ls=.93; ds=Ls/(n-1)
    def limb(k):
        cu=np.where(s<.10,0.,1.)*(1.13+.59*k)*(1-sm(.62,.80,s))-3.9*sm(.70,.92,s)*(1-.18*k); th=np.concatenate([[0],np.cumsum((cu[1:]+cu[:-1])/2*ds)])-.10; P=np.zeros((n,3)); P[1:,0]=np.cumsum(-np.sin((th[1:]+th[:-1])/2)*ds); P[1:,2]=np.cumsum(np.cos((th[1:]+th[:-1])/2)*ds); return P,th
    def geo(k):
        P,th=limb(k); T_=np.stack([-np.sin(th),0*th,np.cos(th)],1); Nf=np.stack([np.cos(th),0*th,np.sin(th)],1); W=np.interp(s,[0,.07,.13,.5,.8,.95,1.],[.0125,.0125,.021,.0185,.0125,.0085,.0055]); D_=np.interp(s,[0,.07,.13,.5,.8,.95,1.],[.0165,.0165,.0115,.0085,.0070,.0062,.0040]); a=np.linspace(0,2*np.pi,20,endpoint=False); ca,sa=np.sign(np.cos(a))*np.abs(np.cos(a))**.7,np.sign(np.sin(a))*np.abs(np.sin(a))**.7
        V=P[:,None]+Nf[:,None]*(D_[:,None]*ca)[...,None]+v(0,1,0)*(W[:,None]*sa)[...,None]; return P,T_,Nf,V.reshape(-1,3)
    m=20; i=np.arange(n-1)[:,None]*m; j=np.arange(m); Q=np.stack([i+j,i+(j+1)%m,i+m+(j+1)%m,i+m+j],-1).reshape(-1,4); cap=np.stack([(n-1)*m+np.arange(1,m-1),(n-1)*m+np.arange(2,m),np.full(m-2,(n-1)*m)],1)
    # parts that ride on the limb: (station, local mesh); carried by the local frame at each shape
    orn=[]
    def ring(z0,prof,mat,n_=20,sq=(1.,1.)): orn.append((z0,lathe(prof,n_,mat=mat,sq=sq)))
    ri=lambda r,h:[(r*.8,-h),(r,-h*.6),(r*1.06,0),(r,h*.6),(r*.8,h)]
    for st_,r,h,mt in((.098,.0215,.010,'P_gold'),(.125,.0205,.005,'P_bronze'),(.150,.0200,.004,'P_gold'),(.70,.0140,.006,'P_gold'),(.725,.0135,.0035,'P_bronze'),(.93,.0098,.006,'P_gold')): ring(st_,ri(r,h),mt,sq=(.82,1.12))
    ring(1.0,[(.0055,-.006),(.0085,.0),(.0105,.010),(.0080,.020),(.0035,.034),(0,.042)],'P_gold',14)
    r_=lambda q,F:[f+q for f in F]
    def leaf(L_,w,h):
        u=np.linspace(0,1,9); t=np.linspace(-1,1,7); W=w*np.maximum(.04,(.55+1.6*u*(1-u))*(1-u**2.6)); X=h*(1-t[None]**8)*(.62+.38*np.cos(2*np.pi*t[None]))*(.45+.55*np.sin(np.pi*(.1+.8*u)))[:,None]; V=np.stack([X,W[:,None]*t[None],np.repeat((u*L_)[:,None],7,1)],-1).reshape(-1,3); i=(np.arange(8)[:,None]*7+np.arange(6)).ravel(); return V,np.stack([i,i+1,i+8,i+7],1)
    LV,LQ=leaf(.075,.0135,.0045); SV,SQ=leaf(.045,.009,.004)
    def build(k,lower):
        P,T_,Nf,V=geo(k); L=[('limb',V,[Q,cap],'P_wood')]
        def put(X,s0,off): x=s0*(n-1); a=int(min(x,n-2)); f=x-a; p=P[a]*(1-f)+P[a+1]*f; t=nrm(T_[a]*(1-f)+T_[a+1]*f); nf=nrm(Nf[a]*(1-f)+Nf[a+1]*f); return p+X[:,:1]*nf+off*nf+X[:,1:2]*v(0,1,0)+X[:,2:]*t
        for s0,(_,X,F,mt) in orn: L.append(('o',put(X,s0,0),F,mt))
        for s0,sg in((.155,1),(.235,1),(.315,1),(.395,1),(.475,1)): L.append(('lf',put(LV,s0,np.interp(s0,[.13,.5],[.0112,.0082])),[LQ],'P_gold'))
        for s0 in(.195,.275,.355,.435): L.append(('lf',put(LV*[1,.7,.8],s0,np.interp(s0,[.13,.5],[.0100,.0072])),[LQ],'P_bronze'))
        for s0 in(.76,.81,.86): L.append(('lf',put(SV,s0,.0058),[SQ],'P_gold'))
        bl=lathe([(0,-.0030),(.0026,-.0018),(.0034,.0),(.0026,.0018),(0,.0030)],8); ge=lathe([(.0075,-.001),(.0070,.0025),(.0045,.0048),(0,.0058)],14); gz=(ge[1][:,[2,0,1]],ge[2])
        for s0 in np.linspace(.515,.69,12): L.append(('bd',put(bl[1],s0,np.interp(s0,[.5,.8],[.0095,.0078])),bl[2],'P_gold'))                       # bead row up the back
        for s0,sc_,mt in((.1115,1.,'P_gem'),(.142,.62,'P_gem'),(.7125,.60,'P_gem'),(.90,.55,'P_gem')): L.append(('gm',put(gz[0]*sc_,s0,np.interp(s0,[.1,.15,.7,.9],[.0185,.0165,.0098,.0072])),gz[1],mt))
        for sg in(1,-1):                                                       # gold wire inlay along both edges, side leaves
            ks=np.arange(9,int(.90*(n-1))); wd_=np.interp(s,[0,.07,.13,.5,.8,.95,1.],[.0125,.0125,.021,.0185,.0125,.0085,.0055]); g=tube(P[ks]+v(0,1,0)*(sg*wd_[ks])[:,None],.0014,6); L.append(('w',g[0],g[1],'P_gold'))
            for s0 in(.165,.245,.325,.405,.485,.565): Y=LV[:,[1,0,2]]*[.55,sg*1.,.62]; w0=np.interp(s0,[.13,.5,.8],[.0205,.0182,.0125]); L.append(('sl',put(Y+[0,sg*w0,0],s0,0.),[LQ if sg<0 else LQ[:,::-1]],'P_bronze'))
        for s0 in(.27,.44,.61,.955,.965):                                      # cord bindings
            for q in range(4): i_=s0+q*.0042; a=np.linspace(0,2*np.pi,17); w_,d_=np.interp(i_,[.13,.5,.8,.95],[.0215,.0190,.0130,.0092]),np.interp(i_,[.13,.5,.8,.95],[.0120,.0090,.0076,.0070]); g=tube(np.stack([d_*np.cos(a),w_*np.sin(a),0*a],1),.0011,5); L.append(('cb',put(g[0],i_,0.),g[1],'P_cotton' if s0>.9 else 'P_thread'))
        if lower: L=[(a,X*[1,1,-1],[f[:,::-1] for f in F],m_) for a,X,F,m_ in L]
        nk=P[int((n-1)*.955)]+Nf[int((n-1)*.955)]*-.005; return L,nk*[1,1,-1 if lower else 1]
    gr=[lathe([(.0165+.0016*(q%2),-.085+q*.17/34) for q in range(35)],20,mat='P_leather',sq=(1.05,.86)),lathe([(.012,-.105),(.012,.105)],16,mat='P_wood'),lathe(ri(.021,.007),20,at=(0,0,.088),mat='P_gold'),lathe(ri(.021,.007),20,at=(0,0,-.088),mat='P_gold')]
    def whole(k): U_,n1=build(k,False); D_,n0=build(k,True); return U_+D_+gr,n1,n0
    A,n1,n0=whole(0.); Z,m1,m0=whole(1.); VA=np.concatenate([p[1] for p in A]); VZ=np.concatenate([p[1] for p in Z]); ob=finish('P_bow.body',A,c,sc=6.,merge=1e-7,fine=0,ao=.10)
    # vertices may be reordered or welded by finish(): match by position
    from mathutils.kdtree import KDTree
    kd=KDTree(len(VA)); [kd.insert(x,i) for i,x in enumerate(VA)]; kd.balance(); idx=np.array([kd.find(q.co)[1] for q in ob.data.vertices]); ob.shape_key_add(name='Basis'); kb=ob.shape_key_add(name='draw'); kb.data.foreach_set('co',VZ[idx].astype(np.float32).ravel()); kb.slider_max=1.
    # string: its length is fixed, so the drawn nock point follows from the tip distance
    ns=41; half=np.linalg.norm(n1-v(n1[0],0,0)); Ln=abs(n1[2])*1.0; xd=m1[0]-math.sqrt(max(Ln**2-m1[2]**2,0)); print('BOW string rest x',n1[0],'tips z',n1[2],'drawn tips',m1,'drawn nock x',xd)
    def strp(nock,a,b): t=np.linspace(0,1,ns)[:,None]; return np.where(t<.5,a+(nock-a)*t*2,nock+(b-nock)*(t*2-1))
    S0=strp(v(n1[0],0,0),n0,n1); S1=strp(v(xd,0,0),m0,m1); rs=np.full(ns,.0015); rs[16:25]=.0026; rs[:3]=rs[-3:]=.0028; q0=tube(S0,rs,7); so=finish('P_bow.string',[('s',q0[0],q0[1],'P_cloth2')],c,sc=6.,merge=1e-8,fine=0,bake_cav=False); so.shape_key_add(name='Basis'); kb=so.shape_key_add(name='draw'); kb.data.foreach_set('co',tube(S1,rs,7)[0].astype(np.float32).ravel()); c['nock_rest']=float(n1[0]); c['nock_drawn']=float(xd)
# ------------------------------------------------------------------ horse
HB=['root','body','croup','neck1','neck2','head','mane','tail1','tail2','tail3','tail4']+[a+q for q in 'LR' for a in('scap','fore','knee','past','thigh','gask','cann','hpas')]
def XZ(x,z,y=0.): return v(x,y,z)
HJ=dict(root=XZ(0,1.1),body=XZ(-.10,1.18),croup=XZ(-.45,1.25),neck1=XZ(.42,1.24),neck2=XZ(.74,1.58),head=XZ(1.00,1.86),mane=XZ(.70,1.72),tail1=XZ(-.90,1.35),tail2=XZ(-1.12,1.41),tail3=XZ(-1.40,1.33),tail4=XZ(-1.68,1.14))
for _q,_s in(('L',1),('R',-1)): HJ.update({'scap'+_q:XZ(.20,1.44,_s*.10),'fore'+_q:XZ(.31,.91,_s*.155),'knee'+_q:XZ(.355,.53,_s*.145),'past'+_q:XZ(.350,.225,_s*.145),'thigh'+_q:XZ(-.60,1.13,_s*.14),'gask'+_q:XZ(-.42,.90,_s*.17),'cann'+_q:XZ(-.80,.575,_s*.15),'hpas'+_q:XZ(-.765,.235,_s*.15)})
def horse_sdf():
    b=Body(); J=HJ; e,c=b.ell,b.cap
    e(XZ(-.12,1.13),(.56,.285,.30),'body',.06); e(XZ(.20,1.12),(.36,.235,.335),'body',.10); e(XZ(-.36,1.10),(.30,.255,.245),'body',.08); e(XZ(-.56,1.24),(.35,.245,.235),'croup',.10); e(XZ(-.30,1.37),(.40,.10,.07),'body',.10); e(XZ(.20,1.43),(.26,.062,.105),'body',.10); e(XZ(-.80,1.25),(.13,.12,.16),'croup',.08); e(XZ(.46,1.09),(.17,.17,.20),'body',.08)
    c(XZ(.36,1.40),XZ(.72,1.76),.085,.060,'neck1',.10); c(XZ(.70,1.74),XZ(.95,1.93),.058,.052,'neck2',.05); c(XZ(.48,1.20),XZ(.74,1.52),.150,.096,'neck1',.10); c(XZ(.74,1.52),XZ(.95,1.78),.096,.076,'neck2',.05); c(XZ(.42,1.30),XZ(.74,1.64),.125,.082,'neck1',.08); c(XZ(.74,1.64),XZ(.97,1.86),.082,.068,'neck2',.05)
    hd=nrm(XZ(.46,-.40)); up=nrm(XZ(.40,.46)); H=J['head']; h=lambda a,u=0.,y=0.:H+hd*a+up*u+v(0,y,0)
    c(h(.00,.0),h(.24,.005),.092,.076,'head',.04); c(h(.24,.012),h(.52,.0),.066,.046,'head',.05); e(h(.53,-.012),(.056,.050,.056),'head',.035); e(h(.575,.012),(.030,.040,.030),'head',.02); e(h(.49,-.052),(.040,.028,.022),'head',.02); c(h(.20,.05),h(.46,.038),.026,.022,'head',.03)
    for s in(1,-1):
        e(h(.12,-.055,s*.040),(.105,.034,.082),'head',.035,Ry(math.atan2(.40,.46))); e(h(.145,.038,s*.066),(.030,.018,.022),'head',.022); e(h(.10,.052,s*.050),(.05,.022,.018),'head',.02); e(h(.560,.022,s*.030),(.018,.014,.014),'head',.012); c(h(-.045,.070,s*.045),h(-.115,.165,s*.062),.026,.009,'head',.02)
        q='L' if s>0 else 'R'; y=lambda p,d=0.:p+v(0,s*d,0)
        c(XZ(.24,1.36,s*.13),XZ(.44,1.05,s*.150),.085,.095,'scap'+q,.07); e(XZ(.26,1.03,s*.175),(.145,.070,.150),'scap'+q,.06); e(XZ(.40,1.00,s*.155),(.10,.075,.12),'scap'+q,.06)
        F,K,P=J['fore'+q],J['knee'+q],J['past'+q]; c(F+v(-.01,0,.03),F+(K-F)*.55,.090,.055,'fore'+q,.05); c(F+(K-F)*.45,K+v(0,0,.03),.056,.044,'fore'+q,.03); e(F+v(.035,s*.012,-.09),(.050,.042,.12),'fore'+q,.03); e(F+v(-.055,0,.02),(.045,.035,.05),'fore'+q,.03)
        e(K+v(.006,0,0),(.050,.046,.060),'knee'+q,.02); c(K,P,.036,.031,'knee'+q,.02); c(K+v(-.026,0,-.03),P+v(-.024,0,.02),.020,.020,'knee'+q,.015); e(P,(.043,.041,.045),'past'+q,.015); Z=P+v(.075,0,-.120); c(P,Z,.034,.037,'past'+q,.02); c(Z+v(.004,0,.012),Z+v(.040,0,-.072),.046,.062,'past'+q,.012)
        T,G,C,Q=J['thigh'+q],J['gask'+q],J['cann'+q],J['hpas'+q]; e(XZ(-.66,1.17,s*.13),(.19,.115,.20),'thigh'+q,.08); e(XZ(-.56,1.02,s*.165),(.185,.088,.21),'thigh'+q,.06); e(XZ(-.76,1.02,s*.13),(.105,.082,.21),'thigh'+q,.07); e(G+v(-.01,0,.02),(.085,.062,.085),'thigh'+q,.05)
        c(G+v(-.05,-s*.01,-.01),G+(C-G)*.6,.098,.056,'gask'+q,.05); c(G+(C-G)*.5,C+v(.01,0,.02),.055,.040,'gask'+q,.03); c(G+v(-.20,0,.0),C+v(-.035,0,.055),.040,.017,'gask'+q,.03)
        e(C+v(.004,0,-.01),(.056,.043,.070),'cann'+q,.025); e(C+v(-.045,0,.045),(.026,.022,.034),'cann'+q,.02); c(C,Q,.040,.033,'cann'+q,.02); c(C+v(-.035,0,-.03),Q+v(-.026,0,.02),.022,.021,'cann'+q,.015); e(Q,(.044,.042,.046),'hpas'+q,.015); Z=Q+v(.075,0,-.125); c(Q,Z,.035,.037,'hpas'+q,.02); c(Z+v(.004,0,.012),Z+v(.036,0,-.078),.045,.060,'hpas'+q,.012)
    for s in(1,-1):                                                            # muscle relief, eye sockets, nostrils, jaw and mouth lines
        q='L' if s>0 else 'R'
        e(XZ(.16,1.08,s*.205),(.055,.045,.15),'scap'+q,.022,Ry(-.55)); e(XZ(.30,1.24,s*.165),(.040,.045,.17),'scap'+q,.022,Ry(.45)); e(XZ(.20,1.27,s*.150),(.045,.050,.17),'scap'+q,.022,Ry(.40)); e(XZ(.47,1.02,s*.095),(.075,.075,.13),'body',.022); e(XZ(-.50,1.30,s*.150),(.17,.075,.10),'croup',.030,Ry(.25)); e(XZ(-.78,1.10,s*.155),(.050,.060,.21),'thigh'+q,.022,Ry(.10)); e(XZ(-.66,1.12,s*.190),(.055,.060,.21),'thigh'+q,.022,Ry(-.12)); e(XZ(-.50,1.06,s*.195),(.075,.055,.17),'thigh'+q,.024,Ry(-.45)); e(XZ(-.30,1.00,s*.185),(.13,.050,.10),'body',.030)
        c(XZ(.46,1.12,s*.085),XZ(.90,1.70,s*.045),.052,.030,'neck1',.020); c(XZ(.40,1.34,s*.075),XZ(.80,1.72,s*.040),.050,.030,'neck1',.020)
        for i in range(5): x=-.06-.085*i; c(XZ(x+.03,1.28,s*(.262-.004*i)),XZ(x-.03,1.00,s*(.262-.004*i)),.018,.014,'body',.020)
        e(h(.150,.030,s*.088),(.020,.016,.015),'head',.010,op='sub'); e(h(.572,.020,s*.044),(.013,.012,.010),'head',.008,op='sub'); c(h(.44,-.040,s*.058),h(.58,-.030,s*.040),.007,.006,'head',.006,op='sub'); c(h(.17,-.010,s*.062),h(.40,.004,s*.048),.012,.009,'head',.012); c(h(-.060,.095,s*.057),h(-.105,.150,s*.065),.014,.006,'head',.008,op='sub')
    b.h=h; b.hd=hd; b.up=up; return b
def pcub(K,u):
    """periodic cubic through [(u,a,b..)]"""
    K=np.array(K,float); x=np.concatenate([K[:,0]-1,K[:,0],K[:,0]+1]); Y=np.tile(K[:,1:],(3,1)); m=(np.roll(Y,-1,0)-np.roll(Y,1,0)); d=(np.roll(x,-1)-np.roll(x,1)); m[1:-1]/=d[1:-1,None]; u=u%1.; i=np.searchsorted(x,u,side='right')-1; h=x[i+1]-x[i]; s=(u-x[i])/h
    return (1+2*s)*(1-s)**2*Y[i]+s*(1-s)**2*h*m[i]+s*s*(3-2*s)*Y[i+1]+s*s*(s-1)*h*m[i+1]
FK=[(0,.44,.25,-8),(.12,.02,.165,-32),(.24,-.42,.27,12),(.36,-.44,.60,62),(.52,-.04,.80,74),(.70,.38,.84,48),(.86,.62,.58,6)]
HK=[(0,.48,.24,-8),(.12,.0,.165,-30),(.24,-.60,.31,14),(.36,-.70,.64,58),(.52,-.18,.68,62),(.70,.36,.52,38),(.86,.62,.36,4)]
def gallop(p,lead=1):
    """rigid transforms [bones,4,4] at phase p"""
    J=HJ; X={}; ry=lambda a:Ry(-a); an=lambda d:math.atan2(d[2],d[0]); w=2*math.pi
    def rig(a,pr,pq): R=ry(a); M=np.eye(4); M[:3,:3]=R; M[:3,3]=pq-R@pr; return M
    ap=lambda M,q:M[:3,:3]@q+M[:3,3]
    th=math.radians(5.)*math.cos(w*(p-.12)); z=.045*math.cos(w*(p-.84))-.035; X['root']=np.eye(4); X['body']=rig(th,J['body'],J['body']+v(0,0,z)); X['croup']=rig(th-math.radians(7)*math.cos(w*(p-.90)),J['croup'],ap(X['body'],J['croup']))
    n=th*.2-math.radians(17)+math.radians(7)*math.cos(w*(p-.05)); X['neck1']=rig(n,J['neck1'],ap(X['body'],J['neck1'])); n2=n-math.radians(4)+math.radians(3)*math.cos(w*(p-.10)); X['neck2']=rig(n2,J['neck2'],ap(X['neck1'],J['neck2'])); X['head']=rig(n2+math.radians(17)-math.radians(5)*math.cos(w*(p-.15)),J['head'],ap(X['neck2'],J['head'])); X['mane']=rig(n+math.radians(14)*math.sin(w*(p-.1)),J['mane'],ap(X['neck1'],J['mane']))
    pr='croup'; a=th
    for i in range(1,5): a+=math.radians(5+3*i)*math.sin(w*(p-.12*i)); X[f'tail{i}']=rig(a,J[f'tail{i}'],ap(X[pr],J[f'tail{i}'])); pr=f'tail{i}'
    st=dict(thighL=.0,thighR=.11,scapL=.33,scapR=.47) if lead>0 else dict(thighR=.0,thighL=.11,scapR=.33,scapL=.47)
    for q in 'LR':
        x,zz,rho=pcub(FK,p-st['scap'+q]); s=X['scap'+q]=rig(th+.24*x/.45,J['scap'+q],ap(X['body'],J['scap'+q])); E=ap(s,J['fore'+q]); F0,K0,P0=J['fore'+q],J['knee'+q],J['past'+q]; tg=v(F0[0]+x,E[1],zz); k,f=two_bone(E,tg,np.linalg.norm(K0-F0),np.linalg.norm(P0-K0),v(1,0,.15)); k[1]=f[1]=E[1]
        X['fore'+q]=rig(an(k-E)-an(K0-F0),F0,E); a2=an(f-k)-an(P0-K0); X['knee'+q]=rig(a2,K0,k); X['past'+q]=rig(a2-math.radians(rho),P0,f)
        x,zz,rho=pcub(HK,p-st['thigh'+q]); T0,G0,C0,Q0=(J[n_+q] for n_ in('thigh','gask','cann','hpas')); H=ap(X['croup'],T0); L=(G0-T0)+(Q0-C0); L[1]=0; g=C0-G0; tg=v(T0[0]+x,H[1],zz); k,f=two_bone(H,tg,np.linalg.norm(L),math.hypot(g[0],g[2]),v(1,0,.1)); a1=an(k-H)-an(L); a2=an(f-k)-an(g)
        X['thigh'+q]=rig(a1,T0,H); G=ap(X['thigh'+q],G0); X['gask'+q]=rig(a2,G0,G); C=ap(X['gask'+q],C0); X['cann'+q]=rig(a1,C0,C); X['hpas'+q]=rig(a1-math.radians(rho),Q0,ap(X['cann'+q],Q0))
    return np.stack([X[n] for n in HB])
def cyc(ob):
    ch=bag(ob)
    for f in ch.fcurves: f.modifiers.new('CYCLES')
def horse_rig(name,c,ph,period=12,lead=1):
    arm=bpy.data.armatures.new(name); ob=bpy.data.objects.new(name,arm); c.objects.link(ob); bpy.context.view_layer.objects.active=ob; bpy.ops.object.mode_set(mode='EDIT')
    for n in HB: e=arm.edit_bones.new(n); e.head=HJ[n]; e.tail=HJ[n]+v(0,0,.12)
    bpy.ops.object.mode_set(mode='OBJECT'); xf=np.stack([gallop(i/period+ph,lead) for i in range(period+1)])
    for i,n in enumerate(HB):
        M0=np.array(arm.bones[n].matrix_local); Bm=np.linalg.inv(M0)@xf[:,i]@M0; pb=ob.pose.bones[n]; pb.rotation_mode='QUATERNION'; bake(ob,f'pose.bones["{n}"].location',Bm[:,:3,3]); bake(ob,f'pose.bones["{n}"].rotation_quaternion',mat2quat(Bm[:,:3,:3]))
    cyc(ob); return ob
def strands(roots,dirs,n,L,w,seed,side=v(0,1,0),grav=.35,wave=.05):
    """flat tapered hair clumps. returns V,F,param"""
    r=np.random.RandomState(seed); Vs=[];Fs=[];Ps=[];o=0
    for i,(p,d) in enumerate(zip(roots,dirs)):
        l=L[i]*r.uniform(.75,1.2); t=np.linspace(0,1,n); f=r.uniform(0,6.28); d=nrm(d+r.normal(size=3)*.12); P=p+d*(t*l)[:,None]+v(0,0,-1)*(grav*l*t**2)[:,None]+side*(np.sin(t*5+f)*wave*t*l*2)[:,None]+v(0,0,1)*(np.sin(t*7+f*2)*wave*t*l)[:,None]; q=tube(P,np.maximum(w*(1-t**2.2)*r.uniform(.7,1.2),.0012),5); Vs.append(q[0]); Fs+= [f_+o for f_ in q[1]]; Ps.append(np.concatenate([np.repeat(t,5),[0,1]])); o+=len(q[0])
    return np.concatenate(Vs),Fs,np.concatenate(Ps)
def _wt(ob,W): 
    for j,n in enumerate(HB):
        w=W[:,j]; nz=np.nonzero(w>.004)[0]
        if len(nz):
            g=ob.vertex_groups.new(name=n); qv=np.round(w[nz]*60).astype(int)
            for q in np.unique(qv):
                if q>0: g.add(nz[qv==q].tolist(),q/60,'REPLACE')
def _co(ob): x=np.empty(len(ob.data.vertices)*3,np.float32); ob.data.vertices.foreach_get('co',x); return x.reshape(-1,3).astype(float)
def horse_mesh(c):
    b=horse_sdf(); V,T_,Q=b.mesh(.0095); E=edges_of(Q,T_); lowz=V[:,2]<.012; V[lowz,2]=.012+(V[lowz,2]-.012)*.05; 
    for _ in range(2): V=V+.5*(avg(V,E)-V)
    hoof=np.zeros(len(V),bool)
    hf=[V[F][:,:,2].mean(1)<.088 for F in(Q,T_)]; ob=finish('horse.body',[('b',V,[F[~m] for F,m in zip((Q,T_),hf) if len(F)],'P_horse'),('hoof',V,[F[m] for F,m in zip((Q,T_),hf) if len(F)],'P_hoof')]+[('eye',lathe([(0,-.021)]+[(.021*math.cos(a),.021*math.sin(a)) for a in np.linspace(-1.4,1.4,9)]+[(0,.021)],16)[1]+b.h(.150,.031,sg*.071),lathe([(0,-.021)]+[(.021*math.cos(a),.021*math.sin(a)) for a in np.linspace(-1.4,1.4,9)]+[(0,.021)],16)[2],'P_eye') for sg in(1,-1)],c,merge=1e-6,fine=0,angle=70,rays=20,ao=.16); X=_co(ob); W=b.weights(X,.020,HB); W=smooth_weights(W,np.array([e.vertices[:] for e in ob.data.edges]),10); _wt(ob,W); parts=[ob]
    # mane, forelock, tail
    r=np.random.RandomState(2); n=260; s=np.linspace(0,1,n); crest=np.stack([np.interp(s,[0,.5,1],[.34,.72,1.0]),0*s,np.interp(s,[0,.5,1],[1.485,1.815,1.985])],1); D=np.stack([-.85+0*s,r.normal(size=n)*.35+.25,.42+0*s],1); mv,mf,mt=strands(crest+r.normal(size=(n,3))*[.01,.012,.006]-[0,0,.02],D,14,np.full(n,.30),.0085,5,grav=.55); fl=b.h(-.04,.09)+r.normal(size=(12,3))*.012; fv,ff,ft=strands(fl,np.tile(nrm(b.hd*.8+b.up*.35),(12,1)),7,np.full(12,.17),.010,6,grav=.2)
    tp=np.array([HJ[f'tail{i}'] for i in range(1,5)]+[XZ(-1.95,.86)]); ts_=np.linspace(0,4,241); tq=np.stack([np.interp(ts_,np.arange(5),tp[:,k]) for k in range(3)],1); tq=np.concatenate([np.repeat(tq[:1],40,0)-(tq[1]-tq[0])*np.arange(40,0,-1)[:,None],tq,np.repeat(tq[-1:],40,0)+(tq[-1]-tq[-2])*np.arange(1,41)[:,None]]); kr=np.hanning(75); kr/=kr.sum(); tq=np.stack([np.convolve(tq[:,k],kr,'same') for k in range(3)],1)[40:-40]; nt=190; Vt=[];Ft=[];o=0
    for i in range(nt):
        a=r.uniform(0,6.28); q=math.sqrt(r.rand()); t=np.linspace(0,r.uniform(.72,1.08),26); C=np.stack([np.interp(t*240,np.arange(241),tq[:,k]) for k in range(3)],1); sp=.030+.115*np.sin(np.pi*np.clip(t*.80,0,1))**1.2; P=C+np.stack([0*t,math.cos(a)*q*sp+.045*np.sin(t*6+a*3+i)*t,math.sin(a)*q*sp+.05*np.sin(t*7+a*2+i*1.7)*t],1); g=tube(P,np.maximum(+.0105*(1-t**3*.9),.0012),5); Vt.append(g[0]); Ft+=[x+o for x in g[1]]; o+=len(g[0])
    Vt=np.concatenate(Vt); hair=finish('horse.hair',[('m',mv,mf,'P_mane'),('f',fv,ff,'P_mane'),('t',Vt,Ft,'P_mane')],c,merge=1e-7,fine=0,rays=8,ao=.08,angle=179); X=_co(hair); W=np.zeros((len(X),len(HB))); ix=HB.index
    from mathutils.kdtree import KDTree
    allp=np.concatenate([mv,fv,Vt]); kd=KDTree(len(allp)); [kd.insert(x,i) for i,x in enumerate(allp)]; kd.balance(); id_=np.array([kd.find(x)[1] for x in X]); m1=id_<len(mv); m2=(id_>=len(mv))&(id_<len(mv)+len(fv)); m3=~(m1|m2)
    tt=mt[id_[m1]]; xx=X[m1,0]+.2*tt; k=sm(.60,.86,xx); W[m1,ix('neck1')]=(1-k)*(1-tt*.75); W[m1,ix('neck2')]=k*(1-tt*.75); W[m1,ix('mane')]=tt*.75; W[m2,ix('head')]=1
    d=np.stack([np.abs(X[m3,0]-x) for x in(-.95,-1.26,-1.54,-1.82)],1); w=np.exp(-(d/.16)**2)+1e-6; w/=w.sum(1,keepdims=True); W[m3,ix('tail1'):ix('tail4')+1]=w; _wt(hair,W); parts.append(hair)
    # tack hugging the body
    L=[]; box=lambda P,lo_,hi_:np.max(np.maximum(np.array(lo_)-P,P-np.array(hi_)),-1)
    def sh(off,th,reg,lo_,hi_,mat,h_=.011,rnd=.004): X_,F=b.shell(h_,off,th,reg,lo_,hi_,rnd=rnd); L.append(('s',X_,[f for f in F if len(f)],mat))
    sh(.013,.006,lambda P:box(P,(-.42,-1,1.02),(.13,1,2)),(-.46,-.40,.98),(.17,.40,1.62),'P_cloth'); sh(.020,.007,lambda P:np.abs(box(P,(-.40,-1,1.04),(.11,1,2)))-.012,(-.46,-.40,.98),(.17,.40,1.62),'P_gold'); sh(.022,.007,lambda P:np.abs(P[...,0]-.03)-.032,(-.03,-.42,.70),(.09,.42,1.60),'P_leather')
    nn=nrm(XZ(.80,.62)); sh(.014,.008,lambda P:np.abs((P-XZ(.40,1.22))@nn)-.034,(.05,-.32,.75),(.85,.32,1.66),'P_leather'); sh(.022,.006,lambda P:np.abs((P-XZ(.40,1.22))@nn)-.012,(.05,-.32,.75),(.85,.32,1.66),'P_gold')
    H=HJ['head']; hd,up=b.hd,b.up; lo_,hi_=H-.30,H+v(.55,.30,.30); lo_[2]-=.35
    for a,wd in((.40,.012),(.055,.012)): sh(.008,.006,lambda P,a=a,wd=wd:np.maximum(np.abs((P-H)@hd-a)-wd,-((P-H)@up+.14)),lo_,hi_,'P_leather',.009,.003)
    sh(.008,.006,lambda P:np.maximum(np.maximum(np.abs((P-H)@up+.005)-.011,np.abs((P-H)@hd-.23)-.18),.03-np.abs(P[...,1])),lo_,hi_,'P_leather',.009,.003)
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    bv=BVHTree.FromPolygons([tuple(x) for x in V],[tuple(int(k) for k in f) for f in(Q if len(Q) else T_)]); ax=nn; u0=nrm(v(0,1,0)); w0=np.cross(ax,u0); cc=XZ(.40,1.22)
    def pc(M,p,d,up,mat): X_,F=M; d=nrm(d); up=nrm(up-d*np.dot(up,d)); L.append(('o',p+X_@np.stack([d,np.cross(up,d),up]),F if isinstance(F,list) else [F],mat))
    drop=lathe([(0,.012),(.006,.004),(.005,-.012),(.013,-.030),(.016,-.045),(.010,-.055)],10); tas=lathe([(.010,-.050),(.015,-.075),(.017,-.12),(.0,-.122)],8)
    def hang(p,s_=1.): L.append(('d',drop[1]*s_+p,drop[2],'P_gold')); L.append(('d',tas[1]*s_+p,tas[2],'P_thread'))
    for a in np.arange(26)*2*np.pi/26:
        d=u0*math.cos(a)+w0*math.sin(a); r_=bv.ray_cast(Vector(cc+d*.8),Vector(-d),.8); 
        if r_[0] is None: continue
        p=np.array(r_[0])+d*.027; pc(rosm(.027,8,.012,4),p,d,ax,'P_gold')
        if (cc+d)[2]<1.38: hang(p-ax*.036+d*.008)
    for sg in(1,-1):
        for x in np.linspace(-.40,.10,11):
            r_=bv.ray_cast(Vector((x,sg*.8,1.045)),Vector((0,-sg,0)),.8)
            if r_[0] is not None: hang(np.array(r_[0])+v(0,sg*.030,.010),1.05)
        for x,z in((-.14,1.24),(-.30,1.20),(.02,1.18)):
            r_=bv.ray_cast(Vector((x,sg*.8,z)),Vector((0,-sg,0)),.8); 
            if r_[0] is not None: pc(rosm(.055 if x==-.14 else .032,10,.014,4),np.array(r_[0])+np.array(r_[1])*.020,np.array(r_[1]),v(0,0,1),'P_gold')
        pc(rosm(.022,8,.010,4),b.h(.055,.012,sg*.092),v(0,sg,0),b.up,'P_gold'); pc(rosm(.016,8,.008,4),b.h(.40,.0,sg*.066),v(0,sg,0),b.up,'P_gold')
    pc(rosm(.030,8,.012,4),b.h(.12,.088),b.up,b.hd,'P_gold'); q_=leafm(.12,.022,.007); pc(q_,b.h(.16,.080),b.up,b.hd,'P_gold')
    ob=finish('horse.tack',L,c,merge=1e-7,fine=0,angle=60,rays=12,sc=2.); X=_co(ob); _wt(ob,smooth_weights(b.weights(X,.020,HB),np.array([e.vertices[:] for e in ob.data.edges]),4)); parts.append(ob)
    # plume, chest pendant and bit rings: rigid pieces
    pr=[]; pl=b.h(-.05,.115); R_=align(v(0,0,1),v(1,0,0),nrm(b.up*.8-b.hd*.5),b.hd)
    pv,pf,_=strands(np.tile(pl+R_@v(0,0,.05),(26,1)),(np.random.RandomState(8).normal(size=(26,3))*.34+nrm(b.up*.9-b.hd*.4)),8,np.full(26,.24),.010,9,grav=.35); pr.append(('p',pv,pf,'P_cloth')); q=lathe([(0,-.02),(.022,-.01),(.028,.02),(.016,.045),(.024,.06),(0,.075)],14,mat='P_gold'); pr.append(('c',q[1]@R_.T+pl,q[2],'P_gold'))
    for s_ in(1,-1): a=np.linspace(0,2*np.pi,17); q=tube(b.h(.43,-.035,s_*.056)+np.stack([.03*np.cos(a),0*a,.03*np.sin(a)],1),.005,6); pr.append(('r',q[0],q[1],'P_bronze'))
    ob=finish('horse.plume',pr,c,merge=1e-7,fine=0,rays=8); W=np.zeros((len(ob.data.vertices),len(HB))); W[:,ix('head')]=1; _wt(ob,W); parts.append(ob); return parts,b
def edges_of(Q,T_):
    E=[]
    for F in(Q,T_):
        for k in range(F.shape[1] if len(F) else 0): E.append(F[:,[k,(k+1)%F.shape[1]]])
    return np.unique(np.sort(np.concatenate(E),1),axis=0)
def avg(V,E): n=len(V); d=np.bincount(E.ravel(),minlength=n)[:,None]+1e-9; return np.stack([np.bincount(E[:,0],V[E[:,1],i],n)+np.bincount(E[:,1],V[E[:,0],i],n) for i in range(3)],1)/d
def driver(c,par):
    import mh
    h=mh.ram(); p=mh.neutral(h); p['Rp']=eul(12,0,0); p['Rc']=eul(24,-12,0); p['Rh']=eul(4,0,0); I=np.eye(3)
    p['armL']=(v(.22,-.72,-.55),v(-.10,-1,.02),v(-.05,-1,.05),v(-.8,0,-.3),.85,0); p['armR']=(v(-.72,-.05,.45),v(-.10,.30,1.),v(.15,.1,1),v(.5,-.8,0),.9,0); p['clavR']=(18,0); p['legL']=(v(.22,-.62,-.80),v(.03,.30,-.95),eul(0,12,0),0); p['legR']=(v(-.26,.28,-.92),v(-.05,.42,-.90),eul(0,-20,0),0)
    M=h.pose(p); X=h.deform(M); nb=mh.BODY.max()+1; ft=X[:nb,2].min(); off=v(0.05,0,.825-ft); Rr=Rz(math.pi/2); tr=lambda A:A@Rr.T+off; J=h.J; z0=h.V[mh.BODY].mean(1); hid=(z0[:,2]<J['pelvis'][2]+.03)&(z0[:,2]>J['l-knee'][2]-.12)&(np.abs(z0[:,0])<.34); L=[('b',tr(X[:nb]),[mh.BODY[~hid]],'P_skin')]
    from mathutils.kdtree import KDTree
    kd=KDTree(nb); [kd.insert(q,i) for i,q in enumerate(h.V[:nb])]; kd.balance()
    def dress(parts,mats=None):
        """rest-space pieces follow the body: weights of the nearest skin point"""
        for n_,V_,F_,m_ in parts: ix=np.array([kd.find(q)[1] for q in V_]); L.append((n_,tr(h.deform(M,V_,h.W[ix])),F_,m_))
    f=Fit(h); _belts(f,False); _bracer(f,'l'); _bracer(f,'r'); _pauldron(f); n0=len(f.L); dress(f.L); g_=Fit(h); _pauldron(g_); dress([(n_,V_*[-1,1,1],[q[:,::-1] for q in F_],m_) for n_,V_,F_,m_ in g_.L])
    ne=J['neck']; f=Fit(h)                                                     # collar: rows of gold leaves on a bronze band
    a_=np.linspace(0,2*np.pi,49)[:-1]
    from mathutils import Vector
    for r_,(rad,L_,w_,mt) in enumerate(((.105,.050,.010,'P_gold'),(.085,.036,.009,'P_bronze'),(.068,.026,.008,'P_gold'))):
        for a in a_:
            q=v(math.sin(a)*rad*1.15,-math.cos(a)*rad+.01,ne[2]+.30); hit=f.bv.ray_cast(Vector(q),Vector((0,0,-1)),.6)
            if hit[0] is not None and hit[0].z>ne[2]-.16: nn_=np.array(hit[1]); out=v(math.sin(a),-math.cos(a),0); f.put(leafm(L_,w_,.004,6,5),np.array(hit[0])+nn_*(.004+.003*r_),nn_,out-nn_*np.dot(out,nn_),mt)
    dress(f.L)
    na,nz=220,44; a=np.linspace(0,2*np.pi,na,endpoint=False)[None]; d=np.linspace(0,1,nz)[:,None]; r=np.random.RandomState(6)      # pleated dhoti
    pl=np.abs(np.sin(a*9+1.6*np.sin(a*2+1)+d*.7))**.7+.45*np.abs(np.sin(a*17+2*np.sin(a*3)+d*1.3)); rx=.170+.105*d**.8+.030*pl*d**.7*(1+.3*np.sin(a*4)); ry=.128+.120*d**.8+.030*pl*d**.7; z=.075-.80*d*(1+.05*np.sin(a*3+1)); X_=np.stack([rx*np.sin(a),-ry*np.cos(a)+.10*d**1.7+.018*np.sin(a*3+d*6)*d-.05*d*(np.cos(a)>0)*np.cos(a)**2,z*np.ones_like(a)],-1).reshape(-1,3); q_=np.arange(nz-1)[:,None]*na; j_=np.arange(na); F_=np.stack([q_+j_,q_+na+j_,q_+na+(j_+1)%na,q_+(j_+1)%na],-1).reshape(-1,4); Mp=M[h.bi['pelvis.L']]; sway=Rx(math.radians(-9)); base=h.at(M,'pelvis.L',J['pelvis']); L.append(('sk',tr(X_@(Mp[:3,:3]@sway).T+base),[F_],'P_cloth2'))
    for k,(sg,ln) in enumerate(((1,.62),(-1,.50))):                             # sash ends fluttering behind
        u=np.linspace(0,1,34)[:,None]; w=np.linspace(-1,1,9)[None]; G=np.stack([sg*.10+w*(.045+.03*u)+.05*np.sin(u*7+k)*u,.12+u*ln+.0*w,.05-u*.30+.07*np.sin(u*8+k*2)*u+.018*np.sin(w*4+u*6)],-1); i_=(np.arange(33)[:,None]*9+np.arange(8)).ravel(); L.append(('sash',tr(G.reshape(-1,3)@Mp[:3,:3].T+base),[np.stack([i_,i_+1,i_+10,i_+9],1)],'P_cloth'))
    top=h.V[:nb,2].max(); capv=np.nonzero(h.V[:nb,2]>top-.10)[0]; Rh=p['Rh']; cen=X[capv].mean(0)+Rh@v(0,.012,.040)
    tb=lathe([(.094,-.060),(.108,-.045),(.112,-.02),(.104,.015),(.088,.045),(.070,.062),(.052,.070),(.056,.082),(.048,.096),(.030,.108),(.034,.120),(.022,.138),(.008,.175),(0,.185)],40,mat='P_bronze',sq=(.86,1.06)); L.append(('hat',tr(tb[1]@Rh.T+cen),tb[2],'P_bronze'))
    for q_ in(lathe([(.106,-.062),(.122,-.055),(.122,-.040),(.106,-.034)],40,sq=(.86,1.06)),): L.append(('hat2',tr(q_[1]@Rh.T+cen),q_[2],'P_gold'))
    for a in np.arange(14)*2*np.pi/14:
        d=v(math.sin(a)*.86,-math.cos(a)*1.06,0); q=d*.113+v(0,0,-.040); lf,lq=leafm(.075 if a==0 else .048,.017,.007); dd=nrm(d); up=v(0,0,1); L.append(('lf',tr((q+lf@np.stack([dd,np.cross(up,dd),up]))@Rh.T+cen),[lq],'P_gold'))
    r=np.random.RandomState(3); nk=h.at(M,'head',h.J['neck'])
    hv,hf,_=strands(cen+r.normal(size=(60,3))*[.045,.012,.03]+[0,.075,-.125],np.tile(v(0,1,-.15),(60,1))+r.normal(size=(60,3))*.2,8,np.full(60,.30),.008,4,side=v(1,0,0),grav=.5); L.append(('hair',tr(hv),hf,'P_mane'))
    u=np.linspace(0,1,40); w=np.linspace(-.5,.5,12); G=np.zeros((40,12,3)); a0=nk+v(0,.10,-.02)
    for i,s in enumerate(u): G[i]=a0+v(0,1,0)*s*1.25+v(0,0,1)*(-.35*s**1.3+.09*math.sin(s*8+.6)*s**.5)+np.stack([w*(.46-.10*s)*(1+.0*s)+.10*math.sin(s*6)*s,0*w,.06*np.sin(w*9+s*7)*(.3+s)],1)
    i=(np.arange(39)[:,None]*12+np.arange(11)).ravel(); L.append(('shawl',tr(G.reshape(-1,3)),[np.stack([i,i+1,i+13,i+12],1)],'P_cloth'))
    wh=h.at(M,'wrist.R',h.J['r-hand']+(h.J['r-finger-3-1']-h.J['r-hand'])*.9); wt=np.linspace(0,1,22)[:,None]; wp=wh+v(.0,-.22,.10)*0-v(0,0,.10)+v(-.05,-.35,1.)*.75*wt+v(0,1,0)*.55*np.clip(wt-.6,0,1)**1.4*2.2+v(0,0,-1)*.7*np.clip(wt-.6,0,1)**1.6; q=tube(wp,np.interp(wt[:,0],[0,.1,.6,1],[.013,.011,.006,.003]),7); L.append(('whip',tr(q[0]),q[1],'P_leather'))
    ob=finish('driver.body',L,c,merge=1e-7,fine=0,rays=14,angle=70,sc=1.5); s=ob.modifiers.new('s','SUBSURF'); s.levels=0; s.render_levels=1; ob.parent=par; hl=tr(h.at(M,'wrist.L',(h.J['l-hand']+h.J['l-finger-3-1'])/2)[None])[0]; return ob,hl
@item
def P_chariot(c,lo=False):
    root=bpy.data.objects.new('P_chariot',None); root.empty_display_size=.5; c.objects.link(root); car=bpy.data.objects.new('chariot.car',None); car.empty_display_size=.2; c.objects.link(car); car.parent=root; t=np.arange(13)/12*2*np.pi
    bake(car,'location',np.stack([.012*np.sin(t),.006*np.sin(t+1),.016*np.sin(2*t)+.012*np.sin(3*t+1)],1)); bake(car,'rotation_euler',np.stack([.010*np.sin(t+.5),.014*np.sin(2*t+.8),.006*np.sin(t)],1)); cyc(car)
    sp_=sculta('P_spear'); ex=[(n_,V_@(Ry(a_)@Rx(b_)).T+v(-.40,-.40+.07*k,1.86),F_,m_) for k,(a_,b_) in enumerate(((-.10,.05),(-.16,-.03),(-.05,.02))) for n_,V_,F_,m_ in sp_]; b=finish('chariot.body',jitter(sculta('P_car'),.5,small=.2,drop=0)+ex,c,sc=2.,merge=1e-5,fine=.05,age=.35); b.parent=car; W=finish('chariot.wheel',jitter(sculta('P_wheel'),.4,small=.12,drop=0),c,sc=2.,merge=1e-5,fine=.05,age=.25); wl=[W]; W2=bpy.data.objects.new('chariot.wheel2',W.data); c.objects.link(W2)
    for o,y in((W,-.76),(W2,.76)):
        o.parent=root; o.location=(0,y,.62); o.rotation_mode='YXZ' if False else 'XYZ'; fl=0. if y<0 else math.pi; n=720; sg=1. if y<0 else -1.
        o.rotation_euler=(0,0,fl); bag(o); ch=bag(o); f=ch.fcurves.new('rotation_euler',index=1); k=.36/.62
        # rotation order XYZ applies X, then Y, then Z: the flip about Z comes last, so the spin sign flips with it
        for fr_ in(1,721): kp=f.keyframe_points.insert(fr_,sg*k*(fr_-1)); kp.interpolation='LINEAR'
        f.extrapolation='LINEAR'
    D,hl=driver(c,car); parts,bd=horse_mesh(c); rigs=[]
    for i,(y,ph,ld) in enumerate(((-.48,0.,1),(.48,.42,-1))):
        r=horse_rig(f'chariot.horse{i}',c,ph,lead=ld); r.parent=root; r.location=(2.70+.34*i,y,0); rigs.append(r)
        for p in parts:
            o=p if i==0 else bpy.data.objects.new(p.name+'1',p.data)
            if i: c.objects.link(o)
            o.color=(1.,1.,1.,1.) if i==0 else (2.1,1.75,1.45,1.); m=o.modifiers.new('rig','ARMATURE'); m.object=r; o.parent=r
        L=[]
        for s in(1,-1):                                                             # reins: from the bit to the driver's hand
            a=bd.h(.43,-.035,s*.070); e=hl-np.array(r.location)+v(0,s*.015,0); u=np.linspace(0,1,40)[:,None]; P=a*(1-u)+e*u+v(0,0,-1)*.16*np.sin(np.pi*u)+v(0,s*.20,0)*np.sin(np.pi*np.clip(u*1.6,0,1))**2+v(0,0,.12)*np.sin(np.pi*np.clip(u*1.5,0,1))**2; L.append(tube(P,.0085,5))
        V=np.concatenate([L[0][0],L[1][0]]); F=[q for q in L[0][1]]+[q+len(L[0][0]) for q in L[1][1]]; o=mk_mesh('chariot.reins'+str(i),V,[f for f in F if len(f)],c,mat=bpy.data.materials['P_leather']); attr(o,'rest',V*3,'FLOAT_VECTOR'); attr(o,'cav',np.ones(len(V))); attr(o,'edge',np.zeros(len(V))); uu=np.tile(np.concatenate([np.repeat(np.linspace(0,1,40),5),[0,1]]),2); Wt=np.zeros((len(V),len(HB))); h_=1-sm(0.,.75,uu); Wt[:,HB.index('head')]=h_; Wt[:,0]=1-h_; _wt(o,Wt); m=o.modifiers.new('rig','ARMATURE'); m.object=r; o.parent=r
    # pennant on the mast: the flag cache, small
    pc=flagcloth(c,'chariot.pennant',1,lo=lo,phase=11.,ribbons=False); pc.parent=car; pc.location=(-.46,.38,2.84-6.0*.34); pc.scale=(.34,)*3
LOFACES={'chariot.body':10000,'chariot.wheel':3600,'driver.body':9000,'horse.body':6500,'horse.hair':5200,'horse.tack':4200,'horse.plume':500}
@item
def P_chariot_lo(c):
    """same build, same rigs and curves, each mesh collapsed; shared meshes stay shared"""
    P_chariot(c,lo=True); done={}
    for o in [o for o in c.all_objects if o.type=='MESH']:
        for m in [m for m in o.modifiers if m.type=='SUBSURF']: o.modifiers.remove(m)
        k=next((k for k in LOFACES if o.data.name.startswith(k)),None)
        if k is None: continue
        if o.data not in done:
            src=o.data; ng=len(o.vertex_groups); t=bpy.data.objects.new('_t',src.copy()); c.objects.link(t); m=t.modifiers.new('tri','TRIANGULATE'); m=t.modifiers.new('d','DECIMATE'); src.calc_loop_triangles(); m.ratio=min(1.,LOFACES[k]/len(src.loop_triangles)); dg=bpy.context.evaluated_depsgraph_get(); dg.update(); me=bpy.data.meshes.new_from_object(t.evaluated_get(dg),preserve_all_data_layers=True,depsgraph=dg); me.name=k+'_lo'; done[src]=me; bpy.data.objects.remove(t); print('LO',k,len(src.loop_triangles),'->',len(me.polygons),'groups',ng,flush=True)
        names=[g.name for g in o.vertex_groups]; o.data=done[o.data]
        if [g.name for g in o.vertex_groups]!=names: raise RuntimeError(f'{o.name}: vertex groups lost')
    r=next(o for o in c.all_objects if o.parent is None); r.name='P_chariot_lo'
# ------------------------------------------------------------------ flags (cloth motion: props_flagsim.py)
from props_flagsim import FN,FM,FL,FH,LOOP,RN,RM,grid as storm_grid
NFLAG=6
def _storm(i):
    f=TMP+f'/storm{i}.npy'
    if not os.path.exists(f): import props_flagsim as pf; np.save(f,pf.sim(i,30))
    return np.load(f)
def _sock(g,name): return next(s.identifier for s in g.interface.items_tree if s.name==name)
def stormgroup(i):
    from gn import G,S
    gn_=f'P_storm{i}'; g=bpy.data.node_groups.get(gn_)
    if g and not os.environ.get('RESTORM'): return g
    if g: g.name='old_'+gn_
    A=_storm(i); me=bpy.data.meshes.new(gn_); me.vertices.add(A.shape[0]*A.shape[1]); me.vertices.foreach_set('co',A.ravel()); me.update(); co=bpy.data.objects.new(gn_,me); q=G(gn_); t=q.t; t.interface.new_socket('Phase',in_out='INPUT',socket_type='NodeSocketFloat'); inp=next(n for n in t.nodes if n.type=='GROUP_INPUT')
    fr_=(q.node('GeometryNodeInputSceneTime',out='Frame')+S(q,inp.outputs['Phase']))._m('FLOORED_MODULO',float(LOOP)); a=fr_.floor(); f=fr_-a; b=(a+1.)._m('FLOORED_MODULO',float(LOOP)); ix=q.attr('ci'); ob_=q.node('GeometryNodeObjectInfo',{'Object':co},out='Geometry'); ps=q.node('GeometryNodeInputPosition'); n=float(A.shape[1]); smp=lambda k:q.node('GeometryNodeSampleIndex',{'Geometry':ob_,'Value':ps,'Index':(k*n+ix+.25).floor()},data_type='FLOAT_VECTOR',domain='POINT')
    q.out(q.node('GeometryNodeSetPosition',{'Geometry':q.inp,'Position':q.vm('ADD',q.vm('SCALE',smp(a),scale=1.-f),q.vm('SCALE',smp(b),scale=f))}))
    if g: g.user_remap(t); bpy.data.node_groups.remove(g)
    return t
def flexgroup():
    """pole flex and bearer bounce; the bend travels down the cloth with a delay, so it whips"""
    from gn import G,S
    g=bpy.data.node_groups.get('P_flagflex')
    if g and not os.environ.get('RESTORM'): return g
    if g: g.name='old_flex'
    q=G('P_flagflex'); t=q.t
    for n,d in(('Phase',0.),('Carried',0.),('Step',8.5)): s=t.interface.new_socket(n,in_out='INPUT',socket_type='NodeSocketFloat'); s.default_value=d
    inp=next(n for n in t.nodes if n.type=='GROUP_INPUT'); ph,ca,st=(S(q,inp.outputs[n]) for n in('Phase','Carried','Step')); d=q.sep(q.attr('fuv','FLOAT_VECTOR'))[0]; fr_=q.node('GeometryNodeInputSceneTime',out='Frame')+ph*3.7; tl=fr_-d*(24/5.2); ps=q.node('GeometryNodeInputPosition'); z=q.sep(ps)[2]; h=(z/7.).max(0.); prof=h*h*(1.5-h*.5); w=tl*(2*math.pi)/st; whip=d*(.5/3.1)+1.
    a1=(tl*.23).sin()*.010+(tl*.097+1.).sin()*.008+.014; a2=(tl*.17+2.).sin()*.010
    b1=(w.sin()*.030+(w*.5+.8).sin()*.014+(tl*.071).sin()*.012)*whip+.066; b2=((w*.5).sin()*.038+(w*.25+2.).sin()*.018)*whip; bz=((w+.9).sin()*.050+(w*2.+.3).sin()*.012)*whip
    tx=a1*(1.-ca)+b1*ca; ty=a2*(1.-ca)+b2*ca; L=7*.667; dx=tx*prof*(-L); dy=ty*prof*L; dz=bz*ca-(tx*tx+ty*ty)*prof*2.
    q.out(q.node('GeometryNodeSetPosition',{'Geometry':q.inp,'Offset':q.vec(dx,dy,dz)}))
    if g: g.user_remap(t); bpy.data.node_groups.remove(g)
    return t
def _flex(o,**k):
    m=o.modifiers.new('flex','NODES'); m.node_group=flexgroup(); return m
def flagcloth(c,name,i,lo=False,phase=0.,ribbons=True):
    P,Q,U_=storm_grid(); n0=FN*FM; cols=np.arange(0,FN,4) if lo else np.arange(FN); rows=np.arange(0,FM,5) if lo else np.arange(FM); ci=[(cols[:,None]*FM+rows).ravel()]; F=[]; o=0; mt=[]
    qd=lambda n,m:(lambda i_:np.stack([i_,i_+1,i_+m+1,i_+m],1))((np.arange(n-1)[:,None]*m+np.arange(m-1)).ravel()); F.append(qd(len(cols),len(rows))); mt.append(np.zeros(len(F[0]),int)); o=len(ci[0])
    if ribbons:
        rc=np.arange(0,RN,5) if lo else np.arange(RN); rr_=np.array([0,RM-1]) if lo else np.arange(RM)
        for k in(0,1): ci.append((n0+k*RN*RM+rc[:,None]*RM+rr_).ravel()); f=qd(len(rc),len(rr_)); F.append(f+o); mt.append(np.ones(len(f),int)); o+=len(ci[-1])
    ci=np.concatenate(ci); F=np.concatenate(F); X=P[ci]; U2=U_[ci].copy(); U2[:,2]=np.where(ci<n0,i,U_[ci][:,2]); ob=mk_mesh(name,X,F,c,mat=bpy.data.materials['P_flagcloth']); ob.data.materials.append(bpy.data.materials['P_ribbon']); ob.data.polygons.foreach_set('material_index',np.concatenate(mt).astype(np.int32)); attr(ob,'fuv',U2,'FLOAT_VECTOR'); attr(ob,'ci',ci.astype(np.float32)); attr(ob,'rest',U2,'FLOAT_VECTOR')
    for k,x in(('cav',1.),('edge',0.),('bsc',1.)): attr(ob,k,np.full(len(X),x))
    m=ob.modifiers.new('storm','NODES'); g=stormgroup(i); m.node_group=g; getattr(m.properties.inputs,_sock(g,'Phase')).value=float(phase); return ob
def _flag(i,lo):
    nm=f'P_flag{i}'+('_lo' if lo else '')
    def f(c):
        r=np.random.RandomState(i); L=[]
        if lo:
            L=[lathe([(.048,0),(.045,2.),(.041,4.5),(.034,6.72)],5,mat='P_wood'),lathe([(.052,-.02),(.060,.1),(.05,.2)],5),lathe([(.036,6.62),(.066,6.80),(.022,6.91)],5),lathe([(.016,6.88),(.062,6.97),(.004,7.18)],4,mat='P_gold',sq=(1,.22))]; ln=[np.zeros(len(p[1])) for p in L]
        else:
            L=[p for p in jitter(sculta('P_pole'),.4,small=.2,drop=0) if not p[0].lower().lstrip('_').startswith(('tie','cord'))]; ln=[np.zeros(len(p[1])) for p in L]
            def add(q,m,d=None): L.append(('x',q[0],[f_ for f_ in q[1] if len(f_)],m)); ln.append(np.zeros(len(q[0])) if d is None else d)
            for k in np.linspace(0,FM-1,7):                                    # rope ties through the hoist, each with a knot and loose ends
                z=6.+FH*(k/(FM-1)-.5); a=np.linspace(0,2*np.pi*2.15,60); add(tube(np.stack([-.012+.050*np.cos(a),.047*np.sin(a),z+.012*(a/6.28-1)+.004*np.sin(a*2+k)],1),.0062,7),'P_cotton'); u=np.linspace(0,1,50)[:,None]; add(tube(np.concatenate([-.060+.014*np.sin(4*np.pi*u),.016*np.cos(6*np.pi*u),z+.016*np.sin(6*np.pi*u+.7)],1),.0058,6),'P_cotton'); b_=np.linspace(0,2*np.pi,25); add(tube(np.stack([-.078+.0*b_,.0*b_,0*b_+z],1)+np.stack([.014*np.cos(b_),0*b_,.014*np.sin(b_)],1),.0035,6),'P_bronze')
                for sg in(1,-1): l=r.uniform(.08,.19); u=np.linspace(0,1,16)[:,None]; add(tube(np.concatenate([-.055-.35*l*u**1.3,sg*(.012+.10*l*u)+.012*np.sin(u*7+k),z-l*u*(.75+.2*u)],1),.0050*(1-.0*u[:,0]),6),'P_cotton',d=np.concatenate([np.repeat(u[:,0]*l,6),[0,l]]))
            for z0,z1,mt_ in((.95,1.42,'P_leather'),(2.62,2.72,'P_cotton'),(4.05,4.17,'P_cotton'),(6.50,6.61,'P_thread')):          # grip and bindings
                nt=int((z1-z0)/.0125); a=np.linspace(0,2*np.pi*nt,nt*14); add(tube(np.stack([.0465*np.cos(a),.0465*np.sin(a),z0+(z1-z0)*a/a[-1]],1)*np.array([1-.10*(z0>4)-.13*(z0>6),1-.10*(z0>4)-.13*(z0>6),1]),.0070,6),mt_)
            tv,tf,tp=strands(np.stack([.040*np.cos(np.arange(150)*2.4),.040*np.sin(np.arange(150)*2.4),6.60+.05*r.rand(150)],1),np.stack([-.75+.35*r.normal(size=150),.45*r.normal(size=150),-.35+.35*r.normal(size=150)],1),12,np.full(150,.42),.0070,i+3,grav=.45,wave=.06); L.append(('tuft',tv,[q for q in tf if len(q)],'P_thread')); ln.append(tp*.45)
        d=np.concatenate(ln); X0=np.concatenate([p[1] for p in L]); o=finish(nm,L,c,sc=3.,fine=0 if lo else .15,rays=8 if lo else 16,merge=1e-6)
        from mathutils.kdtree import KDTree
        kd=KDTree(len(X0)); [kd.insert(x,k) for k,x in enumerate(X0)]; kd.balance(); X=_co(o); near=[kd.find(x) for x in X]; dd=np.array([d[n[1]] if n[2]<.02 else 0. for n in near]); cr=.020*np.sin(X[:,2]*1.1+i)+.010*np.sin(X[:,2]*2.7+i*2); X[:,0]+=(cr-cr[np.argmin(np.abs(X[:,2]-6.))])*np.clip((5.1-X[:,2])/2.,0,1); o.data.vertices.foreach_set('co',X.astype(np.float32).ravel()); o.data.update(); attr(o,'fuv',np.stack([dd,0*dd,0*dd],1),'FLOAT_VECTOR'); _flex(o)
        k=flagcloth(c,nm+'.cloth',i,lo); k.parent=o; _flex(k)
        if not lo: s=k.modifiers.new('sub','SUBSURF'); s.levels=0; s.render_levels=1
    B[nm]=f
for _i in range(NFLAG): _flag(_i,False); _flag(_i,True)
# ------------------------------------------------------------------ save / main
def build_items(names):
    os.makedirs(os.path.dirname(LIB),exist_ok=True); import time
    for nm in names:                                      # each item is saved as soon as it is ready
        t=time.time(); bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.wm.open_mainfile(filepath=LIB) if os.path.exists(LIB) else None; sc=bpy.context.scene; have0={x.name for x in bpy.data.collections}
        if os.environ.get('NEWMATS'): 
            for m in bpy.data.materials: 
                if m.name.startswith('P_') and m.name!='P_placeholder': m.name='old_'+m.name
        P_mats(); 
        for m in [m for m in bpy.data.materials if m.name.startswith('old_')]: 
            m.user_remap(bpy.data.materials[m.name[4:]]); bpy.data.materials.remove(m)
        if nm!='mats':
            old=bpy.data.collections.get(nm)
            if old:
                for o in list(old.all_objects): bpy.data.objects.remove(o,do_unlink=True)
                bpy.data.collections.remove(old)
            c=bpy.data.collections.new(nm); sc.collection.children.link(c); B[nm](c); print('BUILT',nm,{o.name:len(o.data.polygons) for o in c.all_objects if o.type=='MESH'},f'{time.time()-t:.0f}s',flush=True)
        for _ in range(3): bpy.ops.outliner.orphans_purge(do_recursive=True)
        t_=LIB+f'.{os.getpid()}.tmp.blend'; want={x.name for x in sc.collection.children}; bpy.ops.wm.save_as_mainfile(filepath=t_,copy=True,compress=True)
        with bpy.data.libraries.load(t_,link=True) as (a_,_): got=set(a_.collections)
        miss=sorted((want|have0|({nm}-{'mats'}))-got)
        if miss: raise RuntimeError(f'library not replaced, missing after save: {miss}')
        os.replace(t_,LIB); print('SAVED',nm,len([n_ for n_ in NAMES if n_ in got]),'of',len(NAMES),'collections',flush=True)
if __name__=='__main__' and '--build' in sys.argv:
    a=sys.argv[sys.argv.index('--build')+1]; build_items([n for n in NAMES if n in B] if a=='all' else a.split(','))
