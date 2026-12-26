"""Sky and aerial haze share one colour model, fitted to colours sampled from the clip by direction. Everything is display-linear."""
import bpy, math, numpy as np
from core import *
import mats
from mats import N, mat, lin, simple
from gn import S
SUN=nrm(v(0,math.cos(math.radians(3.6)),math.sin(math.radians(3.6))))
def ramp(n,x,stops,k=1.):
    nd=n.t.nodes.new('ShaderNodeValToRGB'); e=nd.color_ramp.elements; n.link(x,nd.inputs[0])
    while len(e)>1: e.remove(e[-1])
    for i,(p,c) in enumerate(stops):
        el=e[0] if i==0 else e.new(p); el.position=p; el.color=(*[a*k for a in lin(c)],1)
    return S(n,nd.outputs[0])
LOW=[(0,'fff6cc'),(5,'ffe996'),(9,'ffcb58'),(14,'f7ad2c'),(20,'d38c06'),(28,'9e6403'),(36,'784702'),(46,'643701'),(58,'452402'),(72,'1c1004'),(90,'070504'),(180,'040404')]
HIGH=[(0,'d79a08'),(14,'c08a02'),(21,'a47603'),(28,'7a5a03'),(36,'58500e'),(44,'3a4212'),(54,'20280a'),(66,'161c0a'),(90,'101208'),(180,'060606')]
TOP=[(0,'20240a'),(30,'242e0c'),(42,'2a4418'),(52,'224426'),(64,'162e14'),(80,'101a0e'),(180,'080a08')]
def base(n,d):
    """d: direction. returns (colour without clouds, angle/180, elevation)"""
    c=n.vm('DOT_PRODUCT',d,tuple(SUN)); a=c.min(1.).max(-1.)._m('ARCCOSINE')/math.pi; e=n.sep(d)[2]; st=lambda L:[(p/180,h) for p,h in L]
    col=n.mix(n.mr(e,.09,.27),ramp(n,a,st(LOW)),ramp(n,a,st(HIGH))); return n.mix(n.mr(e,.27,.60),col,ramp(n,a,st(TOP))),a,e
def dimv(n): d=n.n('Value'); d.n.name='DIM'; d.n.outputs[0].default_value=1.; return d
def fog_group():
    g=bpy.data.node_groups.new('HAZE','ShaderNodeTree'); si=g.interface.new_socket('Shader',in_out='INPUT',socket_type='NodeSocketShader'); k=g.interface.new_socket('Amount',in_out='INPUT',socket_type='NodeSocketFloat'); k.default_value=1.; g.interface.new_socket('Shader',in_out='OUTPUT',socket_type='NodeSocketShader'); n=N(g); I=g.nodes.new('NodeGroupInput'); O=g.nodes.new('NodeGroupOutput')
    ge=n.n('NewGeometry',out='Position'); inc=n.n('NewGeometry',out='Incoming'); d=n.vm('SCALE',inc,scale=-1.); col,a,e=base(n,d); D=n.n('CameraData',out='View Distance'); z=n.sep(ge)[2]; tm=n.n('Value'); tm.n.name='TIME'
    q=n.vm('ADD',ge,n.vec(tm*-3.,tm*1.5,tm*-1.)); n1=n.noise(q,.012,5,.6); n2=n.noise(q,.05,4,.6); low=n.mr(z,-2.,46.,1.,0.); dens=(.55+low*1.25)*(n.mr(n1,.30,.72,.45,1.75))*(n.mr(n2,.3,.7,.8,1.2)); tau=(D-14.).max(0.)*dens/980.; f=1.-(tau*-1.).exp()
    warm=n.mix(low*n.mr(D,40.,300.)*.40,n.vm('SCALE',col,scale=n.mr(e,-.22,.015,.34,1.)),(.26,.075,.004),'MIX'); warm=n.vm('SCALE',warm,scale=dimv(n)*.86)
    em=n.n('Emission',{0:warm,1:1.}); cam=n.n('LightPath',out='Is Camera Ray'); mx=n.t.nodes.new('ShaderNodeMixShader'); n.link((f*cam*S(n,I.outputs['Amount'])).clamp(),mx.inputs[0]); g.links.new(I.outputs['Shader'],mx.inputs[1]); g.links.new(em.k,mx.inputs[2]); g.links.new(mx.outputs[0],O.inputs[0]); return g
def wrap(m,g,amt=1.):
    t=m.node_tree
    for o in [x for x in t.nodes if x.type=='OUTPUT_MATERIAL']:
        if not o.inputs[0].links: continue
        src=o.inputs[0].links[0].from_socket; gn=t.nodes.new('ShaderNodeGroup'); gn.node_tree=g; gn.inputs['Amount'].default_value=amt; t.links.new(src,gn.inputs['Shader']); t.links.new(gn.outputs[0],o.inputs[0])
def world(sc):
    w=bpy.data.worlds.new('sky'); sc.world=w; w.use_nodes=True; n=N(w.node_tree); d=n.vm('NORMALIZE',n.n('TexCoord',out='Generated')); col,a,e=base(n,d); x,y,_=n.sep(d); den=e.max(0.)+.16; tm=n.n('Value'); tm.n.name='TIME'; near=n.mr(a,.03,.22,1.,0.)
    p=n.vec(x/den*1.0+tm*.012,y/den*.62+tm*.004,tm*.01); w1=n.n('TexNoise',{'Vector':p,'Scale':1.4,'Detail':3.},out=1); p2=n.vm('ADD',p,n.vm('SCALE',w1,scale=.55)); q1=n.noise(p2,1.25,10,.60,.25); q2=n.noise(n.vm('ADD',p2,(.03,.10,0)),1.25,10,.60,.25); fine=n.noise(p2,5.,8,.62)
    cov=n.mr(q1,.40,.62); lit=((q1-q2)*7.+.45+(fine-.5)*.9).clamp(); hi=n.mr(e,.02,.40); shade=n.mr(lit,0.,1.,.40,1.55); k=n.mix(cov*n.mr(e,.01,.12)*n.mr(near,0.,1.,.95,.55),(1.,1.,1.),n.vm('SCALE',(1.,1.,1.),scale=shade)); col=n.mix(1.,col,k,'MULTIPLY')
    teal=n.mr(e,.17,.42)*n.mr(a,.16,.30); edge=n.mr(lit,.52,.95)*cov*teal; col=n.mix(edge*.42*n.mr(a,.34,.46,1.,.12),col,(.075,.165,.110)); dk=n.mr(fine*.4+q1*.6,.50,.68)*n.mr(e,.24,.46); col=n.mix(dk*.62,col,(.010,.018,.013))
    grn=n.mr(n.noise(n.vec(x/den*5.,y/den*.7,0.),1.1,5,.6),.52,.72)*n.mr(e,.22,.42)*n.mr(a,.0,.30,1.,0.); col=n.mix(grn*.55,col,(.045,.17,.012))
    lt=n.n('Value'); lt.n.name='LIGHTNING'; lc=nrm(v(-.70,.55,.60)); lb=n.vm('DOT_PRODUCT',d,tuple(lc)); lm=n.mr(lb,.86,.998)*n.mr(q1,.36,.66,.15,1.4); bolt=n.mr(n.voro(n.vec(x*9.+(fine-.5)*2.4,e*7.+(q1-.5)*3.,0.),1.1,'DISTANCE_TO_EDGE'),0.,.012,1.,0.)*n.mr(lb,.93,.985)*n.mr(q1,.46,.56); col=n.vm('ADD',col,n.vm('SCALE',(.30,.66,.52),scale=lt*(lm*.62+bolt*1.6)))
    ang=a*180.; dsc=n.n('Value'); dsc.n.name='DISC'; disc=(n.mr(ang,.55,.95,1.,0.)*7.+(ang*-.55).exp()*1.2)*dsc; col=n.vm('ADD',col,n.vm('SCALE',(1.,.86,.48),scale=disc)); dm=dimv(n); cam=n.n('LightPath',out='Is Camera Ray'); bc=n.n('Background',{0:col,1:dm}); fill=n.mix(n.mr(a,.0,.45,1.,0.),(.002,.010,.014),(.20,.085,.010)); fill=n.mix(n.mr(e,.1,.7),fill,(.003,.013,.013)); bf=n.n('Background',{0:fill,1:dm*1.5}); o=n.t.nodes.new('ShaderNodeOutputWorld'); m=n.n('MixShader',{0:cam,1:bf,2:bc}); n.t.links.new(m.k,o.inputs[0]); w.cycles.sampling_method='AUTOMATIC'
def terrain():
    m,n=mat('terrain'); g=n.n('NewGeometry',out='Position'); x,y,z=n.sep(g); nz=n.sep(n.n('NewGeometry',out='Normal'))[2]; a=n.noise(g,.035,8,.6); f=n.noise(g,.9,8,.68); fi=n.noise(g,9.,6,.7); rk=n.mix(n.mr(f,.32,.7),(.006,.010,.013),(.034,.050,.058)); sand=n.mix(n.mr(f,.3,.7),(.05,.026,.008),(.32,.175,.055)); gr=n.mix(n.mr(f,.3,.7),(.006,.008,.002),(.034,.032,.008)); val=n.mr(y,-335.,-270.); path=n.mr((x-(25.+y*.02)+(a-.5)*90.).abs(),14.,52.,1.,0.); soil=n.mix(path.max(n.mr(a,.55,.66)*.6),gr,sand); c=n.mix(val,rk,soil); c=n.mix(n.mr(nz,.55,.8,1.,0.)*.8,c,(.030,.022,.014)); v1=n.voro(n.vm('ADD',g,n.vm('SCALE',n.n('TexNoise',{'Vector':g,'Scale':.4},out=1),scale=2.)),.45,'DISTANCE_TO_EDGE'); h=f*.9+fi*.10+n.mr(v1,0.,.2)*.35; gl=n.attr('glow'); dm=dimv(n)
    n.out(n.pbsdf(c,n.mr(f,.3,.7,.62,.92),n.bump(h,.8,.7),Specular_IOR_Level=.14,Emission_Color=(1.,.30,.025),Emission_Strength=gl*n.mr(f,.25,.7,.25,1.3)*dm*.55)); return m
def leaf():
    m,n=mat('leaf'); r=n.n('ObjectInfo',out='Random'); q=n.noise(n.n('TexCoord',out='Object'),1.1,3); c=n.mix(r,(.022,.034,.006),(.085,.080,.014)); c=n.mix(n.mr(q,.35,.7),n.vm('SCALE',c,scale=.45),c); d=n.pbsdf(c,.6); tr=n.n('BsdfTranslucent',{'Color':n.vm('SCALE',c,scale=1.9)}); n.out(n.n('MixShader',{0:.42,1:d,2:tr})); return m
def fire():
    m,n=mat('flame'); tc=n.n('TexCoord',out='Object'); x,y,z=n.sep(tc); r=n.n('ObjectInfo',out='Random'); tm=n.n('Value'); tm.n.name='TIME'; b=r*97.
    wx=x+(n.noise(n.vec(x*2.+b,z*2.2-tm*1.5,b),1.8,3)-.5)*.42*z; n1=n.noise(n.vec(wx*4.2+b,z*1.9-tm*1.9,tm*.5+b),1.3,6,.62); tong=n.noise(n.vec(wx*3.1+b*2.,tm*.9,b),1.7,3,.6); hgt=n.mr(tong,.36,.80,.04,1.05,False); fl=(1.-z/hgt)*.95+(n1-.5)*1.9; sidef=n.mr(x.abs(),.26,.50,1.,0.); al=n.mr(fl*sidef,.10,.42)*n.mr(z,.86,1.,1.,0.)*n.mr(z,0.,.05); hot=n.mr(fl*sidef,.18,1.0); c=ramp(n,hot,[(0,'7a1c00'),(.28,'d84a02'),(.58,'ff8a18'),(.85,'ffc85a'),(1,'fff0b0')]); em=n.n('Emission',{0:c,1:n.mr(hot,0.,1.,.6,1.55)*dimv(n).max(.35)}); n.out(n.n('MixShader',{0:al,1:n.n('BsdfTransparent'),2:em})); m.cycles.emission_sampling='NONE'; return m
def smoke():
    m,n=mat('smoke'); tc=n.n('TexCoord',out='Object'); x,y,z=n.sep(tc); r=n.n('ObjectInfo',out='Random'); tm=n.n('Value'); tm.n.name='TIME'; b=r*53.; inc=n.vm('SCALE',n.n('NewGeometry',out='Incoming'),scale=-1.); col,a,e=base(n,inc)
    p=n.vec(x*1.7+b+tm*.03,z*1.9-tm*.085+b*2.,tm*.05+b); w=n.n('TexNoise',{'Vector':p,'Scale':1.1,'Detail':3.},out=1); q=n.noise(n.vm('ADD',p,n.vm('SCALE',w,scale=.6)),1.5,8,.58); rad=(x*x+(z-.5)*(z-.5))._m('SQRT'); fall=n.mr(rad,.10,.49,1.,0.); den=n.attr('dens'); den.n.attribute_type='INSTANCER'; wm=n.attr('warm'); wm.n.attribute_type='INSTANCER'; al=(n.mr(q,.27,.62)*fall*den*1.35).clamp(); c=n.mix(wm*n.mr(e,-.10,.34,1.,.0),n.vm('SCALE',col,scale=n.mr(e,-.2,.03,.45,.85)),(.42,.135,.008)); c=n.vm('SCALE',c,scale=n.mr(q,.40,.72,.55,1.15)*dimv(n)); D=n.n('CameraData',out='View Distance'); al=al*n.mr(D,8.,30.); n.out(n.n('MixShader',{0:al*n.n('LightPath',out='Is Camera Ray'),1:n.n('BsdfTransparent'),2:n.n('Emission',{0:c,1:1.})})); m.cycles.emission_sampling='NONE'; return m
def flag():
    m,n=mat('flag'); u=n.attr('fuv','Vector'); x,y,_=n.sep(u); r=n.vm('LENGTH',n.vec((x-.27)*1.7,(y-.5)*(1.-x*.9)*1.,0.)); ring=n.mr(r,.13,.15,1.,0.)*n.mr(r,.055,.075); f=n.noise(n.vec(x*3.,y*2.,0.),6.,4); c=n.mix(n.mr(f,.3,.7),(.20,.018,.003),(.34,.042,.005)); c=n.mix(ring*.9,c,(.03,.014,.006)); p=n.pbsdf(c,.8); t=n.n('BsdfTranslucent',{'Color':n.vm('SCALE',c,scale=1.25)}); n.out(n.n('MixShader',{0:.55,1:p,2:t})); return m
def materials():
    M=mats.make(); M['hskin']=mats.skin('hskin2',((.050,.018,.006),(.105,.040,.012),(.17,.070,.022)),1,1.,pore=.4,wet=-.25,rough=.72,dist=.30,sss=.0); M['khair']=simple('khair2',(.012,.008,.005),.7,.5,2.); M['terrain']=terrain(); M['leaf']=leaf(); M['flame']=fire(); M['smoke']=smoke(); M['flag']=flag()
    M['crag']=simple('crag',(.050,.036,.020),.75,1.,.035,9.,c2=(.012,.011,.006)); M['rock']=simple('rock2',(.017,.024,.028),.5,1.,1.4,.2,c2=(.004,.006,.008)); M['bark2']=simple('bark2',(.030,.020,.012),.8,.6,3.,.05); M['temple']=simple('temple',(.24,.155,.065),.7,1.,.4,.8,c2=(.09,.055,.025)); M['slab']=simple('slab',(.060,.045,.028),.8,1.,.12,2.5,c2=(.022,.016,.010)); g=fog_group(); amt=dict(kskin=.58,kcloth=.58,bronze=.58,khair2=.7,slab=.6,ivory=.6,leather=.6,arrowhead=0,bow=0,rskin=0,strand=0)
    for m in list(bpy.data.materials):
        if m.name in('flame','smoke','drop','ember','spiral') or not m.node_tree: continue
        wrap(m,g,amt.get(m.name,1.))
    for nd in M['hskin'].node_tree.nodes:
        if nd.type=='BSDF_PRINCIPLED':
            for nm,vv in(('Specular IOR Level',.10),('Coat Weight',0.)):
                k=nd.inputs[nm]; [M['hskin'].node_tree.links.remove(l) for l in list(k.links)]; k.default_value=vv
    return M
