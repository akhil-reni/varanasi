"""Procedural Cycles materials + sky. Palette: shadows 040808, storm 1F351C, amber 7B4D0B, haze B07D29, fire 8C4804"""
import bpy, math, numpy as np
from core import *
from gn import S
SUN_AZ=18.; SUN_EL=5.
def sundir(): a,e=math.radians(SUN_AZ),math.radians(SUN_EL); return v(math.sin(a)*math.cos(e),math.cos(a)*math.cos(e),math.sin(e))
def lin(h): c=[int(h[i:i+2],16)/255 for i in(0,2,4)]; return tuple(x/12.92 if x<.04045 else ((x+.055)/1.055)**2.4 for x in c)
class N:
    def __init__(s,t): s.t=t; t.nodes.clear()
    def link(s,x,sock):
        if isinstance(x,S): s.t.links.new(x.k,sock)
        elif isinstance(x,(tuple,list)) and sock.type=='RGBA' and len(x)==3: sock.default_value=(*x,1)
        else: sock.default_value=x
    def n(s,typ,inp={},out=0,**pr):
        nd=s.t.nodes.new('ShaderNode'+typ)
        for k,x in pr.items(): setattr(nd,k,x)
        for k,x in inp.items(): s.link(x,nd.inputs[k] if isinstance(k,int) else next(i for i in nd.inputs if i.name==k and i.enabled))
        outs=[o for o in nd.outputs if o.enabled]; r=S(s,next(o for o in nd.outputs if o.name in((out,'Factor') if out=='Fac' else (out,))) if isinstance(out,str) else outs[out]); r.n=nd; return r
    def attr(s,name,out='Fac'): return s.n('Attribute',out=out,attribute_name=name)
    def noise(s,vec,sc,det=6,ro=.55,dist=0.,lac=2.): return s.n('TexNoise',{'Vector':vec,'Scale':sc,'Detail':det,'Roughness':ro,'Distortion':dist,'Lacunarity':lac})
    def voro(s,vec,sc,feat='F1',out=0): return s.n('TexVoronoi',{'Vector':vec,'Scale':sc},out=out,feature=feat)
    def mr(s,x,a,b,c=0.,d=1.,smooth=True): 
        nd=s.t.nodes.new('ShaderNodeMapRange'); nd.interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR'
        for i,q in enumerate((x,a,b,c,d)): s.link(q,nd.inputs[i])
        return S(s,nd.outputs[0])
    def mix(s,f,a,b,mode='MIX'):
        nd=s.t.nodes.new('ShaderNodeMix'); nd.data_type='RGBA'; nd.blend_type=mode; s.link(f,nd.inputs[0]); s.link(a,nd.inputs[6]); s.link(b,nd.inputs[7]); return S(s,nd.outputs[2])
    def vm(s,op,a,b=None,scale=None):
        nd=s.t.nodes.new('ShaderNodeVectorMath'); nd.operation=op; s.link(a,nd.inputs[0])
        if b is not None: s.link(b,nd.inputs[1])
        if scale is not None: s.link(scale,nd.inputs['Scale'])
        return S(s,nd.outputs['Value' if op in('LENGTH','DOT_PRODUCT','DISTANCE') else 'Vector'])
    def vec(s,x,y,z): return s.n('CombineXYZ',{0:x,1:y,2:z})
    def sep(s,a): nd=s.n('SeparateXYZ',{0:a}).n; return [S(s,o) for o in nd.outputs]
    def bump(s,h,st=.5,d=1.,nrm=None): i={'Height':h,'Strength':st,'Distance':d}; i.update({'Normal':nrm} if nrm else {}); return s.n('Bump',i)
    def pbsdf(s,col,rough=.5,nrm=None,**k):
        i={'Base Color':col,'Roughness':rough}; i.update({'Normal':nrm} if nrm else {}); i.update({a.replace('_',' '):b for a,b in k.items()}); return s.n('BsdfPrincipled',i)
    def out(s,sh=None,vol=None):
        o=s.t.nodes.new('ShaderNodeOutputMaterial'); 
        if sh: s.t.links.new(sh.k,o.inputs[0])
        if vol: s.t.links.new(vol.k,o.inputs[1])
def mat(name):
    m=bpy.data.materials.new(name); m.use_nodes=True; return m,N(m.node_tree)
def skin(name,cols,coord,sc,crack=0.,pore=.5,wet=.35,sss=.0,rough=.5,dist=1.,veins=0.):
    """cols: dark,mid,light; coord scaled so 1 unit = body height"""
    m,n=mat(name); p=n.attr('rest','Vector'); big=n.noise(p,7*sc,5,.6); mid=n.noise(p,38*sc,6,.62,.6); fine=n.noise(p,260*sc,4,.6); po=n.voro(p,420*sc); wr=n.noise(n.vm('MULTIPLY',p,(1,1,2.6)),60*sc,5,.65,1.2)
    c=n.mix(n.mr(big,.32,.68),cols[0],cols[1]); c=n.mix(n.mr(mid,.45,.75)*.7,c,cols[2]); h=mid*.55+fine*.18*pore+po*.12*pore+wr*.35; ro=n.mr(mid,.3,.7,rough+.12,rough-.10); 
    if crack:
        wp=n.vm('ADD',p,n.vm('SCALE',n.n('TexNoise',{'Vector':p,'Scale':22.*sc,'Detail':3.},out=1),scale=.035/sc)); e1=n.voro(wp,17*sc,'DISTANCE_TO_EDGE'); e2=n.voro(wp,58*sc,'DISTANCE_TO_EDGE'); pr=n.mr(big,.35,.60); k1=n.mr(e1,.0,.055,0.,1.); k2=n.mr(e2,0.,.08,0.,1.); k2=k2*pr+(1.-pr); h=h*.6+k1*crack+k2*crack*.45; c=n.mix((1.-k1)*.85,c,tuple(x*.18 for x in cols[0])); c=n.mix((1.-k2)*.6,c,tuple(x*.3 for x in cols[0])); 
        sc_=n.voro(n.vm('MULTIPLY',p,(1,1,.22)),9*sc,'DISTANCE_TO_EDGE'); scar=n.mr(sc_,0,.012,1.,0.)*n.mr(n.noise(p,5.*sc),.56,.62); c=n.mix(scar*.7,c,cols[2]); h=h+scar*.3
    _,_,z=n.sep(n.n('NewGeometry',out='Position')); wetm=n.mr(z,3.,22.,1.,0.)*.8+wet; b=n.bump(h,.55,dist); ro=ro*(1.-wetm.clamp()*.45)
    kw=dict(Coat_Weight=(wetm*.6).clamp(),Coat_Roughness=.16,Specular_IOR_Level=.45)
    if sss: kw.update(Subsurface_Weight=sss,Subsurface_Radius=(1.,.35,.15),Subsurface_Scale=dist*.6)
    n.out(n.pbsdf(c,ro,b,**kw)); return m
def metal(name,c0,c1,pat,sc,rough=.32,coord='rest',dist=.5):
    m,n=mat(name); p=n.attr('rest','Vector') if coord=='rest' else n.n('TexCoord',out='Object'); a=n.noise(p,9*sc,6,.65,.4); f=n.noise(p,90*sc,5,.6); vd=n.voro(p,46*sc,'SMOOTH_F1'); pt=n.mr(a,.48,.66); c=n.mix(n.mr(f,.3,.7),c0,c1); c=n.mix(pt*.75,c,pat); h=vd*.8+f*.25+pt*.1; n.out(n.pbsdf(c,n.mr(f,.3,.7,rough-.08,rough+.18)+pt*.25,n.bump(h,.5,dist),Metallic=1.-pt*.6)); return m
def cloth(name,c0,c1,sc,trans=.35,coord='rest',weave=900.,dist=.01,wetz=None):
    m,n=mat(name); p=n.attr('rest','Vector') if coord=='rest' else n.n('TexCoord',out='Object'); a=n.noise(p,14*sc,6,.65); x,y,z=n.sep(p); w=(z*weave*sc).sin()*.5+((x+y)*weave*sc).sin()*.5; c=n.mix(n.mr(a,.3,.72),c0,c1); st=n.noise(n.vm('MULTIPLY',p,(1,1,.12)),70*sc,4); c=n.mix(n.mr(st,.45,.75)*.4,c,tuple(q*.4 for q in c0)); b=n.bump(w*.3+st*.8+a*.5,.5,dist)
    pr=n.pbsdf(c,.85,b,Sheen_Weight=.35,Sheen_Roughness=.4,Specular_IOR_Level=.2); tr=n.n('BsdfTranslucent',{'Color':c,'Normal':b}); n.out(n.n('MixShader',{0:trans,1:pr,2:tr})); return m
def simple(name,c,rough=.5,noise=0.,nsc=8.,dist=.05,metallic=0.,stretch=(1,1,1),c2=None,**k):
    m,n=mat(name); p=n.vm('MULTIPLY',n.n('TexCoord',out='Object'),stretch); a=n.noise(p,nsc,7,.65,.3); f=n.noise(p,nsc*6,4,.6); n.out(n.pbsdf(n.mix(n.mr(a,.3,.7),c,c2 or tuple(x*.45 for x in c)),n.mr(f,.3,.7,rough-.08,rough+.12),n.bump(a+f*.35,min(noise,1.),dist),Metallic=metallic,**k)); return m
def eye(name,iris,glow=0.):
    m,n=mat(name); a=n.attr('iris'); c=n.mix(n.mr(a,24.,27.),iris,(.62,.56,.48)); c=n.mix(n.mr(a,25.,31.,1.,0.)*n.mr(a,20.,25.),c,(.01,.008,.006)); c=n.mix(n.mr(a,10.,12.),(.002,.002,.002),c); c=n.mix(n.mr(a,45.,85.),c,(.35,.12,.08)); n.out(n.pbsdf(c,.12,Coat_Weight=1.,Coat_Roughness=.02,Emission_Color=iris,Emission_Strength=glow)); return m
def emis(name,c,st): m,n=mat(name); n.out(n.n('Emission',{0:c,1:st})); return m
def make():
    M={}; M['kskin']=skin('kskin',((.012,.012,.013),(.034,.032,.031),(.085,.078,.072)),1,1.,crack=1.,pore=.6,wet=.30,rough=.56,dist=.75,sss=.03)
    M['hskin']=skin('hskin',((.10,.040,.014),(.20,.085,.028),(.32,.15,.055)),1,1.,pore=.4,wet=.15,rough=.6,dist=.30,sss=.06)
    M['rskin']=skin('rskin',((.050,.088,.150),(.082,.135,.215),(.13,.185,.265)),1,1.,pore=.8,wet=.28,rough=.44,dist=.0016,sss=.12)
    M['afur']=afur(); M['keye']=eye('keye',(.55,.16,.01),.5); M['heye']=eye('heye',(.42,.20,.03),.1); M['reye']=eye('reye',(.045,.022,.010)); M['ivory']=skin('ivory',((.36,.27,.15),(.58,.49,.34),(.70,.62,.48)),1,1.,pore=.1,wet=.4,rough=.35,dist=.1)
    M['bronze']=metal('bronze',(.30,.155,.050),(.48,.27,.095),(.045,.075,.060),1.,.36,dist=.9); M['gold']=metal('gold',(.80,.48,.13),(.95,.64,.22),(.45,.24,.06),1.,.22,dist=.25); M['iron']=metal('iron',(.10,.10,.105),(.20,.195,.19),(.11,.045,.018),.02,.42,'obj',.6)
    M['leather']=cloth('leather',(.045,.022,.011),(.10,.052,.024),1.,.0,dist=.004); M['kcloth']=cloth('kcloth',(.050,.020,.012),(.12,.045,.022),1.,.25,weave=260.,dist=.5); M['saffron']=cloth('saffron',(.62,.17,.012),(.82,.29,.030),1.,.45,weave=300.,dist=.25)
    M['bark']=cloth('bark',(.17,.098,.050),(.30,.19,.10),1.,.22,weave=640.,dist=.0012); M['yellow']=cloth('yellow',(.50,.33,.10),(.68,.49,.19),1.,.35,weave=1100.,dist=.0009)
    M['seed']=simple('seed',(.09,.028,.012),.4,.8,300,.001); M['wood']=simple('wood',(.11,.058,.027),.62,.9,.9,.4,stretch=(1,1,.10)); M['woodraw']=simple('woodraw',(.50,.31,.15),.75,1.,1.6,.25,stretch=(1,1,.10)); M['bow']=simple('bow',(.16,.075,.030),.34,.4,30,.001,stretch=(1,1,.12),Coat_Weight=.5); M['string']=simple('string',(.55,.47,.34),.7); M['fletch']=simple('fletch',(.42,.30,.18),.7,.3,60,.0008,c2=(.10,.06,.035))
    M['stone']=stone(); M['rock']=simple('rock',(.030,.029,.029),.42,1.,1.7,.12,c2=(.012,.012,.013),Coat_Weight=.35,Coat_Roughness=.2); M['palm']=simple('palm',(.040,.050,.014),.6,.5,3,.04,c2=(.016,.014,.007)); M['city']=city(); M['terrain']=terrain(); M['water']=water()
    m,n=mat('khair'); lk=n.attr('lk'); q=n.noise(n.n('TexCoord',out='Object'),1.2,6,.7); n.out(n.pbsdf(n.mix(q,(.010,.008,.007),(.045,.032,.024)),.62,n.bump(q,1.,.8),Sheen_Weight=.3)); M['khair']=m
    m,n=mat('rhair'); p=n.attr('rest','Vector'); q=n.noise(p,420,4,.7); n.out(n.pbsdf((.010,.0075,.006),.38,n.bump(q,.7,.0016),Sheen_Weight=.25)); M['rhair']=m
    m,n=mat('strand'); n.out(n.n('BsdfHairPrincipled',{'Color':(.012,.008,.006),'Roughness':.28,'Radial Roughness':.35},parametrization='COLOR')); M['strand']=m
    m,n=mat('fur'); t=n.n('HairInfo',out='Intercept'); r=n.n('HairInfo',out='Random'); c=n.mix(t,(.13,.042,.013),(.56,.285,.095)); c=n.mix(r*.5,c,(.30,.12,.035)); n.out(n.n('BsdfHairPrincipled',{'Color':c,'Roughness':.34,'Radial Roughness':.45,'Random Roughness':.2},parametrization='COLOR')); M['fur']=m
    m,n=mat('arrowhead'); g=n.n('Value'); g.n.name=g.n.label='GLOW'; n.out(n.pbsdf((.75,.70,.60),.18,Metallic=1.,Emission_Color=(1.,.80,.46),Emission_Strength=g)); M['arrowhead']=m
    m,n=mat('drop'); n.out(n.n('MixShader',{0:.45,1:n.n('BsdfTranslucent',{0:(.75,.74,.70)}),2:n.n('BsdfGlass',{0:(.95,.95,.93),1:.12,2:1.33})})); M['drop']=m
    M['sandp']=simple('sandp',(.028,.026,.024),.6); m,n=mat('ember'); h=n.attr('heat'); n.out(n.n('Emission',{0:n.mix(h,(1.,.13,.012),(1.,.42,.09)),1:n.mr(h,0.,1.,3.,42.,False)})); M['ember']=m
    m,n=mat('spiral'); h=n.attr('heat'); n.out(n.n('MixShader',{0:n.mr(h,.15,.9),1:n.pbsdf((.20,.15,.10),.6),2:n.n('Emission',{0:n.mix(h,(1.,.40,.10),(1.,.86,.58)),1:h*26.})})); M['spiral']=m
    return M
def afur():
    m,n=mat('afur'); o=n.n('ObjectInfo',out='Random'); p=n.n('TexCoord',out='Object'); a=n.noise(p,9,5,.7); f=n.noise(n.vm('MULTIPLY',p,(1,1,.25)),160,3,.7); c=n.mix(o,(.055,.026,.011),(.19,.095,.040)); c=n.mix(n.mr(a,.35,.7)*.6,c,(.030,.016,.009)); c=n.mix(f*.45,c,(.26,.14,.06)); n.out(n.pbsdf(c,.72,n.bump(f+a*.6,.9,.014),Sheen_Weight=.9,Sheen_Roughness=.35,Sheen_Tint=(1.,.62,.28),Specular_IOR_Level=.25)); return m
def stone():
    m,n=mat('stone'); g=n.n('NewGeometry',out='Position'); r=n.n('ObjectInfo',out='Random'); q=n.vm('ADD',g,n.vm('SCALE',(3.,7.,5.),scale=r*9.)); a=n.noise(q,1.3,9,.62,.3); f=n.noise(q,16.,8,.68); pit=n.voro(q,22.); x,y,z=n.sep(g); c=n.mix(n.mr(a,.3,.72),(.013,.013,.0135),(.052,.047,.041)); c=n.mix(n.mr(f,.55,.8)*.5,c,(.085,.072,.055)); c=n.mix(n.mr(z,.3,1.7,1.,0.)*.8,c,(.012,.017,.010)); pud=n.mr(n.noise(q,.55,4,.5),.47,.56)
    dry=f*.5+a*.8+n.mr(pit,0.,.35)*.12; b=n.bump(dry*(1.-pud*.85),.9,.05); n.out(n.pbsdf(n.mix(pud*.55,c,(.008,.008,.009)),n.mr(f,.3,.7,.30,.52)*(1.-pud)+pud*.045,b,Coat_Weight=.5,Coat_Roughness=.10)); return m
def terrain():
    m,n=mat('terrain'); g=n.n('NewGeometry',out='Position'); x,y,z=n.sep(g); nz=n.sep(n.n('NewGeometry',out='Normal'))[2]; a=n.noise(g,.10,8,.6); f=n.noise(g,6.,7,.7); gr=n.noise(g,160.,3,.7); rip=(y*7.5+n.noise(g,.45,4)*9.+x*.8).sin(); swash=n.mr(z+(a-.5)*1.1,.30,1.75,1.,0.); pud=n.mr(n.noise(n.vm('MULTIPLY',g,(.35,1.,1.)),.16,5,.55),.50,.58)*n.mr(z,1.2,3.4,1.,0.); wet=swash.max(pud)
    sand=n.mix(n.mr(f,.3,.7),(.0075,.0075,.0080),(.024,.022,.020)); sand=n.mix(n.mr(z,2.5,16.),sand,(.040,.030,.020)); rk=n.noise(n.vm('MULTIPLY',g,(1.,1.,.35)),.12,10,.66,.5); ridge=n.voro(n.vm('MULTIPLY',g,(1.,1.,.3)),.09,'DISTANCE_TO_EDGE'); rock=n.mix(n.mr(rk,.35,.7),(.010,.010,.010),(.062,.048,.032)); green=n.mr(n.noise(g,.045,6,.65),.48,.62)*n.mr(nz,.45,.85); rock=n.mix(green*.85,rock,(.022,.030,.009)); cl=n.mr(nz,.70,.90,1.,0.).max(n.mr(z,9.,24.)); c=n.mix(cl,sand,rock); wet=wet*(1.-cl)
    foam=n.mr(n.voro(n.vm('ADD',n.vm('MULTIPLY',g,(1.,1.7,1.)),n.vm('SCALE',g,scale=0.)),1.5,'DISTANCE_TO_EDGE'),0.,.05,1.,0.)*n.mr(z+(a-.5)*1.4,.05,.40,1.,0.)*n.mr(f,.42,.6); c=n.mix(foam*.8,c,(.42,.41,.38)); h=(rip*.022+f*.05+gr*.006)*(1.-wet*.80); b=n.bump(h+cl*(rk*3.5+n.mr(ridge,0,.12)*.9),1.,1.); ro=n.mr(f,.3,.7,.42,.66)*(1.-wet)+wet*(.05+foam*.4); n.out(n.pbsdf(c,ro,b,Specular_IOR_Level=.5,Coat_Weight=wet*.8,Coat_Roughness=.035)); return m
def city():
    m,n=mat('city'); g=n.n('NewGeometry',out='Position'); x,y,z=n.sep(g); a=n.noise(g,.12,8,.65); br=n.n('TexBrick',{'Vector':n.vec(x+y,z,0.),'Scale':.35,'Mortar Size':.03},out='Fac'); f=n.noise(g,1.1,6,.7); wn=((x+y)*.9).sin()*((z*.75).sin()); win=n.mr(wn,.86,.90)*n.mr(n.noise(g,.06,2),.53,.60); c=n.mix(n.mr(a,.3,.7),(.46,.25,.070),(.72,.43,.13)); c=n.mix(n.mr(f,.5,.75)*.6,c,(.12,.07,.03)); n.out(n.pbsdf(c,.40,n.bump(f*.3-br*.35,.8,.6),Metallic=.55,Emission_Color=(1.,.45,.11),Emission_Strength=win*2.2)); return m
def water():
    m,n=mat('water'); g=n.n('NewGeometry',out='Position'); fo=n.attr('foam'); d=n.n('CameraData',out='View Distance'); w=n.noise(g,.9,8,.62,.3); w2=n.noise(g,5.5,5,.6); lace=n.mr(n.voro(n.vm('ADD',g,n.vm('SCALE',n.n('TexNoise',{'Vector':g,'Scale':.7},out=1),scale=1.6)),.8,'DISTANCE_TO_EDGE'),0.,.13,1.,0.); lace2=n.mr(n.voro(g,3.1,'DISTANCE_TO_EDGE'),0.,.11,1.,0.); fm=((fo*1.6-.25)+(lace*.65+lace2*.35)*fo*1.3+(w-.5)*fo).clamp(); fm=n.mr(fm,.25,.85)
    b=n.bump(w*.30+w2*.05,n.mr(d,10.,500.,.8,.22),1.); wt=n.pbsdf((.0035,.0105,.0100),.055,b,IOR=1.333,Specular_IOR_Level=.5); fs=n.pbsdf((.50,.49,.45),.75,n.bump(w2+lace*.4,.6,.12),Subsurface_Weight=.0); n.out(n.n('MixShader',{0:fm*.92,1:wt,2:fs})); return m
def fire_vol(name,dens,flame,col=(.055,.045,.040),temp=True,scat=.5,den_attr='density',emscol=None):
    m,n=mat(name); d=n.attr(den_attr); 
    if flame: f=n.attr('flame'); c=n.mix(n.mr(f,.1,.9),(1.,.13,.012),(1.,.46,.11)); e=(f**1.6)*flame
    i={'Color':col,'Density':d*dens,'Anisotropy':scat}; 
    if flame: i.update({'Emission Color':c,'Emission Strength':e})
    n.out(vol=n.n('VolumePrincipled',{**i,'Density Attribute':'','Temperature Attribute':''})); return m
def world(sc):
    w=bpy.data.worlds.new('sky'); sc.world=w; w.use_nodes=True; t=w.node_tree; n=N(t); d=n.vm('NORMALIZE',n.n('TexCoord',out='Generated')); s=sundir(); c=n.vm('DOT_PRODUCT',d,tuple(s)); x,y,e=n.sep(d); cp=c.max(0.)
    haz=lin('B07D29'); amb=lin('7B4D0B'); st=lin('1F351C'); sh=lin('040808'); near=n.mr(c,-.35,.96)
    lo=n.mix(near,tuple(k*.30 for k in amb),tuple(k*1.55 for k in haz)); md=n.mix(near,tuple(k*.55 for k in st),tuple(k*1.35 for k in amb)); hi=n.mix(near,tuple(k*.35 for k in st),tuple(k*1.15 for k in st)); e2=e+(c-.5)*-.05
    col=n.mix(n.mr(e2,.0,.20),lo,md); col=n.mix(n.mr(e2,.20,.46),col,hi); col=n.mix(n.mr(e2,.55,1.),col,tuple(k*.8 for k in st))
    den=(e.max(0.)+.10); tm=n.n('Value'); tm.n.name='CLOUDT'; pr=n.vec(x/den+tm*.6,y/den,tm); q1=n.noise(pr,.62,9,.60,.7); q2=n.noise(n.vm('ADD',pr,(.05,.11,0)),.62,9,.60,.7); cov=n.mr(q1,.43,.68)*n.mr(e,.015,.16); lit=((q1-q2)*6.+.35).clamp(); dark=n.mix(near,tuple(k*.16+.0006 for k in st),(.045,.030,.009)); br=n.mix(near,tuple(k*.9 for k in st),(1.05,.62,.16)); cl=n.mix(lit,dark,br); col=n.mix(cov*.86,col,cl)
    lt=n.n('Value'); lt.n.name='LIGHTNING'; lb=n.vm('DOT_PRODUCT',d,tuple(nrm(v(.05,.80,.62)))); lm=n.mr(lb,.80,.995)*((q1-.36)*3.2).clamp(); bolt=n.mr(n.voro(n.vec(x/den*1.6,y/den*1.6+q1*1.2,.3),1.15,'DISTANCE_TO_EDGE'),0.,.010,1.,0.)*n.mr(lb,.955,.99)
    glow=(cp**7.)*.42+(cp**38.)*1.5+(cp**420.)*7.+n.mr(c,math.cos(math.radians(.62)),math.cos(math.radians(.42)))*95.; gc=n.mix(n.mr(cp**420.,0.,.8),(1.,.56,.13),(1.,.78,.40)); glow=glow*(1.-cov*.42)
    A=n.mix(1.,col,n.vm('SCALE',gc,scale=glow),'ADD'); A.n if 0 else None; A=n.vm('ADD',A,n.vm('SCALE',(.55,.95,.80),scale=lt*(lm*1.6+bolt*9.))); lp=n.n('LightPath',out='Is Camera Ray'); bg=n.n('Background',{0:A,1:lp*.0+1.}); o=t.nodes.new('ShaderNodeOutputWorld'); t.links.new(bg.k,o.inputs[0]); w.cycles.sampling_method='MANUAL'; w.cycles.sample_map_resolution=1024; return w,tm.n,lt.n
