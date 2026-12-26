"""Sky, aerial haze, smoke banks and surface materials. Same API as v2/look.py: materials(), world(sc), wrap, fog_group; plus key(sc,nock=None).
Sky = colour lookup fitted to the clip (angle from the glow x elevation) x cloud structure from CC0 Poly Haven skies. The HAZE group shares that colour lookup.
Values TIME, DIM, LIGHTNING, DISC, GAZ and GEL (glow azimuth, elevation, rad), ERA (0 storm palette, 1 sunset), HALO, TOPDIM, BANK, FIREGLOW, LEGGLOW, THIGHGLOW, SHINHAZE, HEADHAZE, EMBERGLOW, VEIL, BOLTPICK are keyed per frame by key(). Colours are display-linear."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import sys; sys.path[:0]=[p for p in((LANKA+'/v3/late_final2'),(LANKA+'/v3'),(LANKA+'/v2'),(LANKA+'/src')) if p not in sys.path]
import bpy, math, os, numpy as np
from core import *
from cam2 import CAM,U,P,axes,fr
import mats
from mats import N, mat, lin, simple
from gn import S
def ramp(n,x,stops,k=1.):
    nd=n.t.nodes.new('ShaderNodeValToRGB'); e=nd.color_ramp.elements; n.link(x,nd.inputs[0])
    while len(e)>1: e.remove(e[-1])
    for i,(p,c) in enumerate(stops):
        el=e[0] if i==0 else e.new(p); el.position=p; el.color=(*[a*k for a in lin(c)],1)
    return S(n,nd.outputs[0])
LIB=(LANKA+'/lib/look/')
SUN=nrm(v(0,math.cos(math.radians(3.6)),math.sin(math.radians(3.6))))
GAZ=([1,60,110,150,200,270,300,330,350,370,720],[-26,-25,-23,-20,-18,-15,-11,-6,-2,0,0])     # clip's sky glow wanders in the solved camera frame
def img(name,cs='Non-Color'):
    im=bpy.data.images.get(name) or bpy.data.images.load(LIB+name); im.name=name; im.colorspace_settings.name=cs; return im
def tex(n,name,vec,ext='EXTEND',interp='Linear',out=0):
    t=n.n('TexImage',{'Vector':vec},out=out); t.n.image=img(name); t.n.extension=ext; t.n.interpolation=interp; return t
def val(n,name,x=1.): d=n.n('Value'); d.n.name=name; d.n.outputs[0].default_value=x; return d
dimv=lambda n:val(n,'DIM')
def base(n,d):
    """d: direction -> (fitted colour without clouds, angle to glow in degrees, elevation in degrees, azimuth in degrees)"""
    x,y,z=n.sep(d); g=val(n,'GAZ',0.); ge=val(n,'GEL',math.radians(3.6)); ce=ge.cos(); s=n.vec(g.sin()*ce,g.cos()*ce,ge.sin())
    c=n.vm('DOT_PRODUCT',d,s); a=c.min(1.).max(-1.)._m('ARCCOSINE')*(180/math.pi); e=z.min(1.).max(-1.)._m('ARCSINE')*(180/math.pi); az=x._m('ARCTAN2',y)*(180/math.pi)
    u=(a/2.+.5)/64.; w=((e.max(-16.).min(78.)+16.)/2.+.5)/96.; return n.vm('MULTIPLY',n.mix(val(n,'ERA',1.),n.vm('SCALE',n.vm('MULTIPLY',tex(n,'lut.exr',n.vec(u,w,0.)),n.mix(n.mr(a,14.,32.),(1.,1.13,.55),(.70,.90,1.70))),scale=n.mr(a,8.,34.,1.35,1.)),tex(n,'lut.exr',n.vec(u,w+.5,0.))),(1.02,.98,.42)),a,e,az
BOLT=nrm(U(221/24.,540,116,1.)-CAM[221,:3])          # where the clip's lightning sits
BOLT2=nrm(U(212/24.,235,75,1.)-CAM[212,:3])
# ---- smoke banks round the giant at 1-13 s: two large world-fixed cards built by fx3 (one in front of him, one behind), not part of HAZE: a ray meets each once
#      (frame, px, py in 960x540, radius m, optical depth)
FRONT=[(222,5,300,30.,3.2),(222,85,480,26.,2.4),(222,40,80,36.,1.7),(150,410,425,13.,1.0),(222,215,560,17.,.6),(222,50,515,13.,2.6),(170,60,515,12.,2.2)]
LEGS=[(150,330,535,15.,1.3),(150,455,540,13.5,1.25),(150,575,550,11.,1.0),(150,235,530,14.,.75),(150,395,480,9.,.5),(95,215,430,15.,.45),(101,490,485,12.,1.5),(101,350,495,13.,1.3),(61,640,300,12.,.9)]
VEIL=[(6,190,60,30.,1.0),(6,420,20,22.,.38),(60,70,110,24.,.95),(60,250,60,17.,.30),(60,110,320,18.,.75),(95,60,180,23.,.80),(81,110,330,22.,.95),(108,120,250,25.,1.0)]          # dark, faintly warm smoke over sky and tail at 1-110
BACK=[(50,590,110,30.,1.3),(75,600,250,26.,1.0),(107,560,455,28.,1.3),(107,400,480,26.,1.1),(60,640,215,28.,1.3),(150,500,540,26.,1.1),(216,430,570,20.,.6)]
# the front card stands at 72 m, nearer than the tail loop (77-100 m)
SMOKE_L=[(63,50,70,34.,.95),(63,230,40,24.,.55),(100,70,110,36.,1.0),(100,300,60,24.,.6)]          # violet-grey smoke over the sky at upper left, 45-117
MIST=[(24,440,140,17.,.34),(24,300,60,20.,.22),(63,150,200,24.,.30),(63,330,300,18.,.22)]          # thin violet-grey mist in the hollow
GOLD=[(24,400,25,20.,.75),(3,470,15,20.,.8),(3,800,40,30.,1.5),(24,560,20,24.,1.5),(24,760,60,30.,2.4),(24,930,50,28.,2.2),(60,700,190,30.,1.2),(60,900,120,26.,1.0),(45,430,150,24.,.7)]          # opening: glowing haze behind the legs only, upper right
WISP=[(330,262,13.,2.3,1),(385,305,11.,2.0,1),(432,232,7.5,1.9,0),(405,165,6.,.9,0)]          # frame 213: dense olive-black smoke that swallows the far arm, back and left half of the chest at 190-245 (px, py, radius m, depth, 1 = kept below the sky). It ends at the middle of the torso (WISPX follows it on the card): abs, belt and front arm stay clear
CARDS=dict(front=(U(7.,430,270,72),axes(7.)),back=(U(6.,470,300,168),axes(6.)))
def oncard(which,f,px,py):
    """where the ray through a clip pixel meets the card, in card metres (right, up)"""
    c,(_,r,fw,u)=CARDS[which]; n_=-nrm(v(fw[0],fw[1],0)); o=CAM[f-1,:3]; d=U((f-1)/24.,px,py,1.)-o; q=o+d*(((c-o)@n_)/(d@n_)); return float((q-c)@r),float(q[2]-c[2])
def bank_material(which):
    m,n=mat('bank_'+which); X,_,Z=n.sep(n.n('TexCoord',out='Object')); tm=val(n,'TIME',0.); p=n.vec(X-tm*2.2,tm*.9,Z-tm*1.7)
    w=n.vm('SUBTRACT',n.n('TexNoise',{'Vector':p,'Scale':.02,'Detail':2.},out=1),(.5,.5,.5)); n1=n.noise(n.vm('ADD',p,n.vm('SCALE',w,scale=42.)),.026,6,.57)
    def tot(L,wh):
        t=None
        for f,px,py,r,k in L: a,b=oncard(wh,f,px,py); r=r*(.82 if wh=='front' else 1.); x_=X-a; z_=Z-b; g=((x_*x_+z_*z_)*(-1./(r*r))).exp()*k; t=g if t is None else t+g
        return t
    rel=n.mr(n1,.34,.66,.55,1.5)
    if which=='front':
        a=tot(FRONT,'front')*n.mr(n1,.30,.70,.55,1.45)*val(n,'BANK')*(1.-(val(n,'LIGHT2',0.)*.5+val(n,'LIGHTNING',0.)*.35)*n.mr(Z,0.,34.)); n2=n.noise(n.vm('ADD',p,n.vm('SCALE',w,scale=26.)),.075,5,.55); b=tot(LEGS,'front')*n.mr(n1*.55+n2*.45,.36,.64,.12,1.75)*val(n,'LEGGLOW')
        z=n.mr(Z,-30.,30.); col=n.mix(z,(.0095,.0065,.0006),(.0125,.0140,.0010)); col=n.mix(b/(a+b+.0001),col,n.vm('SCALE',(.155,.047,.0005),scale=n.mr(n2,.34,.66,.40,1.45))); vl=tot(VEIL,'front')*.82*n.mr(n1*.6+n2*.4,.34,.66,.45,1.5)*val(n,'VEIL',0.)*(1.-val(n,'VEILCUT',0.))+tot(MIST,'front')*n.mr(n1,.34,.66,.4,1.5)*val(n,'OPEN',0.)+tot(SMOKE_L,'front')*n.mr(n1,.32,.68,.55,1.4)*val(n,'SMOKEL',0.); a=a*(1.-val(n,'OPEN',0.)*.85); col=n.mix(vl/(a+b+vl+.0001),col,n.mix(val(n,'OPEN',0.),n.mix(n.mr(Z,-34.,16.),(.0165,.0105,.0080),(.0088,.0076,.0068)),(.0118,.0089,.0092))); tau=a+b+vl
        n3=n.noise(n.vm('ADD',n.vec(X-tm*1.6,tm*.6,(Z-tm*.7)*1.5),n.vm('SCALE',w,scale=20.)),.075,6,.58); mx=val(n,'WISPX',0.); zl,zh=oncard('front',213,400,158)[1],oncard('front',213,400,212)[1]; x0_=oncard('front',213,492,230)[0]; ws=None
        for px,py,r_,k_,low_ in WISP: a_,b_=oncard('front',213,px,py); u_=X-mx-(a_-x0_); v_=Z-b_; g_=((u_*u_+v_*v_)*(-1./(r_*r_))).exp()*k_; g_=g_*n.mr(Z,zh,zl,1.,0.) if low_ else g_; ws=g_ if ws is None else ws+g_
        ws=ws*n.mr(n3,.33,.67,.42,1.5)*n.mr(X-mx+(n3-.5)*5.,-7.,-.4,1.,0.)*val(n,'WISP',0.); col=n.mix(ws/(tau+ws+.0001),col,n.vm('SCALE',n.mix(n.mr(Z,-16.,3.),(.0230,.0130,.0008),(.0088,.0092,.0007)),scale=n.mr(n3,.33,.67,.65,1.45))); tau=tau+ws
    else:
        op=val(n,'OPEN',0.); tau=(tot(BACK,'back')*val(n,'FIREGLOW')*(1.-op*.5)+tot(GOLD,'back')*op)*n.mr(n1,.32,.68,.35,1.6); col=n.mix(op,n.vm('SCALE',(.46,.140,.0015),scale=n.mr(Z,-30.,34.,1.1,.5)),(.86,.365,.007))
    edge=n.mr(X.abs(),105.,140.,1.,0.)*n.mr(Z.abs(),75.,98.,1.,0.); al=(1.-(tau*-1.).exp())*edge*n.n('LightPath',out='Is Camera Ray')*n.mr(n.n('CameraData',out='View Distance'),12.,40.)
    n.out(n.n('MixShader',{0:al,1:n.n('BsdfTransparent'),2:n.n('Emission',{0:n.vm('SCALE',col,scale=rel*dimv(n)),1:1.})})); m.cycles.emission_sampling='NONE'; return m
# ---- golden dust between ground, trees and army at 270-390: three wide, low upright layers (distance from the lens at frame 312, screen x, metres wide, high, density)
DUST=[(38.,560,130.,11.,.80),(85.,560,260.,19.,.85),(190.,600,520.,40.,.95)]
def dust_material(i):
    D_,px,wd,h,k=DUST[i]; m,n=mat('dust3_%d'%i); X,_,Z=n.sep(n.n('TexCoord',out='Object')); tm=val(n,'TIME',0.); sc=30./D_**.8; p=n.vec(X+tm*1.1+i*77.,tm*.5,Z*2.2-tm*.35); q=n.noise(p,sc*.09,6,.58,.8); inc=n.vm('SCALE',n.n('NewGeometry',out='Incoming'),scale=-1.); _c,a,e,az=base(n,inc)
    t=((Z/(h*.52))*(Z/(h*.52))*-1.).exp()*n.mr(q,.32,.68,.15,1.7)*n.mr(X.abs(),wd*.32,wd*.5,1.,0.)*n.mr(Z,h*.7,h*.98,1.,0.)*k*val(n,'DUST',0.); dk_=val(n,'DUSK',0.); wx=n.sep(n.n('NewGeometry',out='Position'))[0]; t=t*(1.-dk_*(n.mr(wx,38.,82.) if i==2 else .92))*(1.-dk_*.30)          # 330-430: the dust lies only in the valley behind the crest, not over the foreground and not on the right slope
    al=(1.-(t*-1.).exp())*n.n('LightPath',out='Is Camera Ray')*n.mr(n.n('CameraData',out='View Distance'),9.,26.)
    col=n.vm('SCALE',(.215,.068,.003),scale=n.mr(a,4.,50.,1.9,.50)*n.mr(q,.3,.7,.7,1.25)*dimv(n)); n.out(n.n('MixShader',{0:al,1:n.n('BsdfTransparent'),2:n.n('Emission',{0:col,1:1.})})); m.cycles.emission_sampling='NONE'; return m
EMBERS=[((-50.,-85.,8.),46.,.62),((-72.,0.,8.),46.,.55),((-92.,85.,14.),48.,.50),((-115.,150.,20.),44.,.45)]          # red-orange glow over the burning lower-left slope at 480-700
SHIN=[(U(100/24.,590,215,109),15.,.42),(U(60/24.,820,60,109),17.,.36)]          # amber haze that calms knee and shin at 40-130
HEAD=[(U(149/24.,500,30,117),30.,1.05),(U(149/24.,440,115,117),31.,.62),(U(149/24.,370,125,117),28.,.60)]; THIGH=[(U(149/24.,618,362,110),12.,.50),(U(149/24.,440,410,116),15.,.35)]          # local haze on the giant's own surfaces: green-black head and chest, amber thighs
def firelit(n,p):
    """smoothed firelight on the valley floor, from the same map fx3 places its fires with"""
    x,y,_=n.sep(p); t=tex(n,'firelight.exr',n.vec((x+300.)/600.,(y+470.)/800.,0.),'CLIP'); return n.sep(t)[0]
def fog_group():
    g=bpy.data.node_groups.get('HAZE')
    if g: return g
    g=bpy.data.node_groups.new('HAZE','ShaderNodeTree'); g.interface.new_socket('Shader',in_out='INPUT',socket_type='NodeSocketShader'); k=g.interface.new_socket('Amount',in_out='INPUT',socket_type='NodeSocketFloat'); k.default_value=1.; g.interface.new_socket('Shader',in_out='OUTPUT',socket_type='NodeSocketShader'); n=N(g); I=g.nodes.new('NodeGroupInput'); O=g.nodes.new('NodeGroupOutput')
    ge=n.n('NewGeometry',out='Position'); inc=n.n('NewGeometry',out='Incoming'); d=n.vm('SCALE',inc,scale=-1.); D=n.n('CameraData',out='View Distance'); col,a,e,az=base(n,n.vm('MULTIPLY',d,(1.,1.,1.))); z=n.sep(ge)[2]; tm=val(n,'TIME',0.); amt=S(n,I.outputs['Amount'])
    n1=n.noise(n.vm('ADD',ge,n.vec(tm*-3.,tm*1.5,tm*-1.)),.013,4,.62); low=n.mr(z,-4.,52.,1.,0.); fl=firelit(n,ge)*n.mr(z,0.,40.,1.,.25); gx,gy,_=n.sep(ge)
    dens=(.42+low*n.mr(n1,.33,.67,.30,1.65)*(1.+fl*1.2))*(1.-((gx+12.)*(gx+12.)*(-1/1600.)+gy*gy*(-1/2500.)).exp()*.62); tau=(D-18.).max(0.)*dens/900.; band=n.mr(D,330.,560.)*((e+.9)*(e+.9)*-.45).exp()*n.mr(a,4.,24.,1.,0.)*.72; f=1.-(tau*-1.).exp()*(1.-band)      # thinner round the tower; bright ground haze at Kumbhakarna's feet
    late=val(n,'LATE',0.); tw=1.-(((gx+31.)*(gx+31.)*(-1/900.)+gy*gy*(-1/900.)).exp()+((gx+6.)*(gx+6.)*(-1/500.)+gy*gy*(-1/500.)).exp()).min(1.)*n.mr(z,3.,22.)*late          # 0 on the living tower above its foot: no haze of any kind lies on the climbers
    clear=(n.mr(gy,-75.,-20.,1.,0.)*n.mr(gx,-150.,-95.)).max(n.mr(gx,58.,100.)*n.mr(gy,170.,290.,1.,0.)); dens_=1.-late*clear*.66*val(n,'CLEARK')          # from ~340 on: clear air between lens and tower and on the right hill; haze stays at the tower's foot and behind the cliff
    rh=n.mr(gx,62.,105.)*n.mr(gy,190.,300.,1.,0.)*n.mr(gy,-300.,-250.); tau=tau*(.42+tw*.58)*dens_*(1.-late*rh*.55)*(1.+late*n.mr(gx,-60.,-110.)*n.mr(gy,150.,350.,1.,0.)*n.mr(n1,.40,.62)*1.3); dk_=val(n,'DUSK',0.); tau=tau*(1.-dk_*n.mr(D,60.,170.,1.,0.)*.75)*(1.-dk_*n.mr(gx,60.,92.)*n.mr(gy,240.,380.,1.,0.)*.88)*(1.-dk_*(((gx-41.)*(gx-41.)+(gy-544.)*(gy-544.))*(-1./4900.)).exp()*.55); f=1.-(tau*-1.).exp()*(1.-band*(1.-dk_*(((gx-41.)*(gx-41.)+(gy-544.)*(gy-544.))*(-1./4900.)).exp()*.6))          # DUSK: clear foreground and right slope, darker giant
    c=n.vm('SCALE',col,scale=n.mr(a,5.,34.,1.,.09)*n.mr(e,-14.,1.,.34,1.)); c=n.mix(n.mr(e,-7.,1.5,.95,0.),c,n.vm('MULTIPLY',c,(1.08,.78,.30)))                # forward scattering: bright toward the glow, dark away from it
    c=n.vm('ADD',c,n.vm('SCALE',(.50,.200,.006),scale=fl*n.mr(n1,.32,.68,.35,1.25)*1.0))
    def loc(L):
        t=None
        for p_,r,k in L: q=n.vm('SUBTRACT',ge,tuple(p_)); g_=(n.vm('DOT_PRODUCT',q,q)*(-1./(r*r))).exp()*k; t=g_ if t is None else t+g_
        return t
    h=loc(HEAD)*val(n,'HEADHAZE',0.); th=loc(THIGH)*val(n,'THIGHGLOW',0.)+loc(SHIN)*val(n,'SHINHAZE',0.); s_=h+th; fh=1.-(s_*-1.).exp(); f=f.clamp(); fo=f+fh*(1.-f); c=n.mix(fh*(1.-f)/(fo+.0001),c,n.mix(th/(s_+.0001),(.0050,.0165,.0003),(.20,.066,.0008)))
    og=tw*late*n.mr(gy,-140.,-60.,.55,1.)*n.mr(gy,40.,120.,1.,0.)*(1.-val(n,'CLEARK'))*n.mr(n1,.34,.64,.25,1.3)*n.mr(z,6.,44.,1.,.3)*.86; fn=fo+og*(1.-fo); c=n.mix(og*(1.-fo*.6)/(fn+.0001),c,(.215,.066,.0025)); fo=fn          # orange fire haze lying in the valley from ~460 on
    sh_=late*(rh*.72); fn=fo+sh_*(1.-fo); c=n.mix(sh_*(1.-fo*.6)/(fn+.0001),c,(.0075,.0042,.0009)); fo=fn          # the wooded flanks lie in their own shadow
    ge_=1.-((loc(EMBERS)*val(n,'EMBERGLOW',0.)*tw*n.mr(n1,.30,.70,.35,1.7))*-1.).exp(); fn=fo+ge_*(1.-fo); c=n.mix(ge_*(1.-fo*.5)/(fn+.0001),c,(.30,.073,.0028)); fo=fn
    em=n.n('Emission',{0:n.vm('SCALE',c,scale=dimv(n)*.9),1:1.}); cam=n.n('LightPath',out='Is Camera Ray'); mx=n.t.nodes.new('ShaderNodeMixShader'); n.link((fo*amt).clamp(),mx.inputs[0]); g.links.new(I.outputs['Shader'],mx.inputs[1]); g.links.new(em.k,mx.inputs[2])
    ou=n.t.nodes.new('ShaderNodeMixShader'); n.link(cam,ou.inputs[0]); g.links.new(I.outputs['Shader'],ou.inputs[1]); g.links.new(mx.outputs[0],ou.inputs[2]); g.links.new(ou.outputs[0],O.inputs[0]); return g          # outer switch: shadow and bounce rays skip the whole haze, noise and textures included
def wrap(m,g,amt=1.):
    t=m.node_tree; m.cycles.emission_sampling='NONE'          # haze is emission: without this Cycles treats every wrapped mesh as a lamp
    for o in [x for x in t.nodes if x.type=='OUTPUT_MATERIAL']:
        if not o.inputs[0].links: continue
        src=o.inputs[0].links[0].from_socket
        if src.node.type=='GROUP' and src.node.node_tree==g: continue
        gn=t.nodes.new('ShaderNodeGroup'); gn.node_tree=g; gn.inputs['Amount'].default_value=amt; t.links.new(src,gn.inputs['Shader']); t.links.new(gn.outputs[0],o.inputs[0])
def sea():
    """open water behind the giant, for a flat mesh out to the horizon. Pure emission worked out from the view direction: mirrored sky, the sun's broad reflection, calm streaks, a horizon that melts into the sky. Noise lives in (bearing, log distance), so it keeps one size on screen, never gets finer than a pixel and can't flicker. Not to be put through wrap()"""
    m=bpy.data.materials.get('look_sea')
    if m: return m
    m,n=mat('look_sea'); g=n.n('NewGeometry',out='Position'); d=n.vm('SCALE',n.n('NewGeometry',out='Incoming'),scale=-1.); x,y,z=n.sep(d); gx,gy,_=n.sep(g); tm=val(n,'TIME',0.)
    lg=(gy.max(60.)/100.)._m('LOGARITHM',math.e); be=gx/gy.max(60.); dn=(z*-1.).max(0.); el=dn._m('ARCSINE')*(180/math.pi); st=(n.noise(n.vec(be*6.,lg*4.2-tm*.01,tm*.04),1.6,2.5,.55)-.5)*n.mr(el,.25,1.6)+.5; br=n.noise(n.vec(be*1.6,lg*3.2,tm*.03+7.),1.3,3,.55)
    col,a,e,az=base(n,n.vm('NORMALIZE',n.vec(x,y,dn+(st-.5)*.05*(dn*14.).min(1.)))); hz,_a,_e,_z=base(n,n.vm('NORMALIZE',n.vec(x,y,.004)))
    halo=val(n,'HALO'); gl=lambda c_,a_:n.vm('ADD',c_,n.vm('ADD',n.vm('SCALE',(1.,.76,.17),scale=(a_*-.30).exp()*.85*halo),n.vm('SCALE',(1.,.56,.040),scale=(a_*-.085).exp()*.26*halo))); col,hz=gl(col,a),gl(hz,_a)          # the same glow round the sun as in world(), or the water would be darker than the sky it mirrors
    rp=(n.noise(n.vec(be*13.,lg*11.-tm*.03,tm*.06+3.),1.6,1.5,.5)-.5)*n.mr(el,1.1,2.6)+.5          # fine ripple bands, only where they are several pixels high
    c=n.vm('MULTIPLY',n.vm('SCALE',col,scale=n.mr(st,.34,.66,.52,.92)*n.mr(br,.35,.65,.84,1.04)*n.mr(rp,.36,.64,.74,1.10)),(1.,.94,.74)); da=az-val(n,'GAZ',0.)*(180/math.pi); wd=el*.40+2.7; path=(da*da/(wd*wd)*-1.).exp()*n.mr(st+(da*da/(wd*wd)*-.5).exp()*.32,.50,.74,.10,1.)*(el*-.16).exp()*n.mr(rp,.38,.62,.45,1.25)
    c=n.mix((el*-1.1).exp()*.96,c,hz); wh=val(n,'SEAWHITE',0.); c=n.vm('ADD',c,n.vm('SCALE',n.mix(wh,(1.,.68,.055),(1.,.84,.44)),scale=path*val(n,'SEASUN',0.)*n.mr(el,0.,.9,.35,1.)));          # the reflection reaches up to the horizon
    k=n.vm('SCALE',c,scale=val(n,'DIM')*(1.+val(n,'SKYUP',0.)*n.mr(a,5.,48.,1.,0.)))
    n.out(n.n('Emission',{0:k,1:1.})); m.cycles.emission_sampling='NONE'; return m
def world(sc):
    w=bpy.data.worlds.new('sky'); sc.world=w; w.use_nodes=True; n=N(w.node_tree); d=n.vm('NORMALIZE',n.n('TexCoord',out='Generated')); col,a,e,az=base(n,d); tm=val(n,'TIME',0.); x,y,z=n.sep(d)
    wn=n.vm('SUBTRACT',n.n('TexNoise',{'Vector':n.vm('ADD',n.vm('SCALE',d,scale=5.),n.vec(0.,0.,tm*.035)),'Scale':1.,'Detail':3.},out=1),(.5,.5,.5)); uv=n.vm('ADD',n.vec(az/360.+.5+tm*.00035,e/90.,0.),n.vm('MULTIPLY',wn,(.022,.030,0.)))
    s1,s2,s3=n.sep(tex(n,'cloud.exr',uv,'REPEAT')); b1,b2,b3=n.sep(tex(n,'cloud.exr',n.vm('ADD',uv,(.0022,.0075,0.)),'REPEAT'))          # linear: Cycles' cubic filter is a blurring B-spline
    uf=n.vm('ADD',n.vm('MULTIPLY',uv,(1.9,1.35,1.)),(.37,.02,0.)); _,g2,g3=n.sep(tex(n,'cloud.exr',uf,'REPEAT')); _,h2,h3=n.sep(tex(n,'cloud.exr',n.vm('ADD',uf,(.0025,.009,0.)),'REPEAT')); late=val(n,'ERA',1.); s1=s1*(1.-late*.55)+(g2*.55+g3*.45)*late*.75; b1=b1*(1.-late*.55)+(h2*.55+h3*.45)*late*.75          # sunset: smaller, crisper clouds
    storm=n.mr(a,20.,38.)*n.mr(e,8.,20.); fine=n.noise(n.vm('MULTIPLY',d,(1.,1.,1.7)),26.,8,.66)-.5
    s=s1*(1.-storm*.75)+s2*(.35+storm*.75)+fine*1.5; ed=((s1-b1)*(1.-storm)+(s2-b2)*(.4+storm))._m('TANH')*1.2     # thickness, and which side faces up/sunward
    lt_=val(n,'LATE',0.); sh_=n.noise(n.vm('ADD',n.vm('MULTIPLY',d,(1.,1.,2.1)),n.vm('SCALE',wn,scale=.06)),62.,6,.60)-.5; s=s*(1.-lt_*.12)+sh_*lt_*(1.3+(s*s*-.8).exp()*1.8)          # small crisp edges, strongest where a cloud thins out
    s=s+ed*.8; top=val(n,'TOPDIM',0.); amp=n.mr(e,.5,9.,.10,1.)*n.mr(a,2.,16.,.30,1.)*(1.-top*.6*n.mr(e,8.,17.)); k=((s*amp*(.36+storm*.12)/1.05)._m('TANH')*1.05).exp(); c=n.vm('SCALE',col,scale=k)
    dark=n.mr(s*-1.,.35,1.9)*n.mr(e,9.,20.)*amp; c=n.mix(dark*(.70-storm*.25),c,n.mix(storm,n.vm('SCALE',n.vm('MULTIPLY',col,(1.,.96,.6)),scale=.36),(.0055,.0112,.0040)))
    litc=(1.-((s-.35).max(0.)*(s-.35).max(0.)*-.42).exp())*amp; c=n.mix(litc*(1.-storm)*.55,c,n.vm('MULTIPLY',col,(1.60,1.66,1.5))); c=n.vm('ADD',c,n.vm('SCALE',(.021,.034,.015),scale=litc*storm*(1.+fine*1.6)))
    c=n.mix(n.mr(e,10.,20.)*n.mr(a,6.,18.)*(1.-val(n,'ERA',1.))*.84,c,n.vm('SCALE',n.mix(n.mr(a,16.,34.),(.050,.069,.024),(.032,.056,.038)),scale=k))          # storm frames: teal-grey above, gold only low
    st=n.noise(n.vec(az*.11+wn_x(n,wn)*2.,e*.075+wn_x(n,wn)*1.5,tm*.03),1.,4,.52); grn=n.mr(st,.40,.66)*n.mr(e,12.5,18.)*n.mr(az+6.,-24.,-9.)*n.mr(az+6.,9.,22.,1.,0.)*n.mr(val(n,'TIME',0.),19.,22.)*val(n,'ERA',1.); c=n.mix(grn*.78,c,(.030,.150,.006))         # green streaks high above the glow
    lt=val(n,'LIGHTNING',0.); r=nrm(np.cross(BOLT,v(0,0,1))); up=np.cross(r,BOLT); bx=n.vm('DOT_PRODUCT',d,tuple(r)); by=n.vm('DOT_PRODUCT',d,tuple(up)); fr_=(lt*7.3).fract(); f_=n.n('Value'); f_.n.name='BOLTPICK'; f_.n.outputs[0].default_value=0.
    bt=n.sep(tex(n,'bolt.exr',n.vec(bx/.95+.5,by/.475+.5,0.),'CLIP')); pick=bt[0]*(f_<.5)+bt[1]*(f_>.5)*(f_<1.5)+bt[2]*(f_>1.5); veil=n.mr(s2+fine*2.,-.7,.7,1.,.0)
    rad=(bx*bx*.8+by*by*2.2); glow=(rad*-34.).exp()*1.7*((s+fine*2.4)*.75-.25).exp().min(3.)+(rad*-5.).exp()*n.mr(s+fine,-.9,1.8,.04,.40)*lt+(rad*-150.).exp()*1.1*lt; front=n.mr(n.vm('DOT_PRODUCT',d,tuple(BOLT)),0.,.2)
    c=n.vm('ADD',c,n.vm('SCALE',(.31,.61,.58),scale=lt*glow*front*1.10)); c=n.vm('ADD',c,n.vm('SCALE',(.62,1.,.86),scale=lt*pick*veil*front*2.0*val(n,'BOLTON')))
    l2=val(n,'LIGHT2',0.); r2=nrm(np.cross(BOLT2,v(0,0,1))); u2=np.cross(r2,BOLT2); cx=n.vm('DOT_PRODUCT',d,tuple(r2)); cy=n.vm('DOT_PRODUCT',d,tuple(u2)); ra2=cx*cx+cy*cy*1.8; f2=n.mr(n.vm('DOT_PRODUCT',d,tuple(BOLT2)),0.,.2)          # second flash, far left: glow inside the cloud and a few hair-thin branches
    b2=n.sep(tex(n,'bolt.exr',n.vec(cx/.62+.47,cy/.31+.42,0.),'CLIP')); c=n.vm('ADD',c,n.vm('SCALE',(.35,.65,.62),scale=l2*f2*((ra2*-60.).exp()*n.mr(s+fine*2.,-1.2,2.2,.10,1.7)*1.3+(ra2*-9.).exp()*.10))); c=n.vm('ADD',c,n.vm('SCALE',(.70,1.,.85),scale=(l2+lt*.35)*f2*(b2[1]+b2[2]*.7)*n.mr(s2+fine*2.,-.6,.9,1.,.05)*1.5))
    dsc=val(n,'DISC'); halo=val(n,'HALO'); c=n.vm('ADD',c,n.vm('ADD',n.vm('SCALE',(1.,.84,.40),scale=(a*a*-.55).exp()*5.*dsc),n.vm('SCALE',n.mix(val(n,'DUSK',0.),(1.,.76,.17),(1.12,.70,.20)),scale=(a*-.30).exp()*.85*halo))); c=n.vm('ADD',c,n.vm('SCALE',n.mix(val(n,'DUSK',0.),(1.,.56,.040),(1.05,.46,.030)),scale=(a*-.085).exp()*.26*halo*n.mr(e,6.,20.,1.,.08))); dm=dimv(n); c=n.vm('SCALE',c,scale=dm*(1.-top*n.mr(e,9.,21.)*n.mr(a,8.,16.,.2,1.)*.74)*(1.+val(n,'SKYUP',0.)*n.mr(a,5.,48.,1.,0.)))          # SKYUP: while the arrow charges the scene goes dark, but the low sky round the sun keeps a broad warm glow with its clouds
    cam=n.n('LightPath',out='Is Camera Ray'); bcg=n.n('Background',{0:c,1:1.}); fill=n.mix(n.mr(a,0.,80.,1.,0.),(.002,.010,.014),(.20,.085,.010)); fill=n.mix(n.mr(z,.1,.7),fill,(.003,.013,.013)); bfl=n.n('Background',{0:fill,1:dm*1.5}); o=n.t.nodes.new('ShaderNodeOutputWorld'); m=n.n('MixShader',{0:cam,1:bfl,2:bcg}); n.t.links.new(m.k,o.inputs[0]); w.cycles.sampling_method='AUTOMATIC'
def wn_x(n,w): return n.sep(w)[0]
# ---------------------------------------------------------------- keys and lights
def bv(ob,frames,vals,smooth=0):
    a=np.interp(np.arange(NF)+1,frames,vals); return gsmooth(a[:,None],smooth)[:,0] if smooth else a
def key(sc,nock=None):
    """key every TIME/DIM/LIGHTNING/DISC/GAZ/CAM? value and the lamps over 720 frames. nock: (720,3) world path of the arrow head (default: measured from the clip)."""
    from mathutils import Matrix
    lc=coll('Light'); F_=np.arange(NF)+1; dim=np.interp(F_,[1,680,688,692,697,700,704,708,712,715,718,720],[1,1,.97,.90,.76,.66,.50,.36,.20,.12,.07,.05]); hz_=lambda s,a,f:a*np.sin(T*f+s)
    def lamp(name,typ,col,e,**k):
        L=bpy.data.lights.new(name,typ); L.color=col; [setattr(L,a,b) for a,b in k.items()]; o=bpy.data.objects.new(name,L); lc.objects.link(o); bake(L,'energy',e,'LIGHT'); return o
    def aim(o,d): o.rotation_mode='QUATERNION'; z=nrm(d); x=nrm(np.cross(v(0,0,1),z)); o.rotation_quaternion=Matrix(np.stack([x,np.cross(z,x),z],1)).to_quaternion()
    aim(lamp('SUN','SUN',(1.,.53,.13),(6.5+5.5*sm(14,18,T))*dim,angle=math.radians(1.6)),v(0,math.cos(.15),math.sin(.15)))
    o=lamp('FILL','SUN',(.22,.62,1.),.42*dim*(1-.6*sm(15,18,T))*(1-.42*sm(324,338,F_)*(1-sm(366,388,F_))),angle=.6); o.rotation_euler=(math.radians(38),0,math.radians(35))
    k_=(sm(.3,2.4,T)*(1-sm(12,14,T)))*(1+hz_(1,.10,9.)+hz_(4,.07,23.))
    for i,(px,py,d_,en,rad) in enumerate(((560,560,150,3.2e4,9),(420,560,155,2.6e4,9),(690,500,150,2.0e4,7))): lamp('GLOW%d'%i,'POINT',(1.,.52,.12),en*k_,shadow_soft_size=rad).location=U(7,px,py,d_)
    # flash strength read off the clip's upper sky frame by frame (1 = frame 224), and the separate flash far left
    li=np.interp(F_,[212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,232,235,245,246,247,248,249,250,251,252,253,254,255,256,257,258,260],[0,.22,.09,.09,.10,.15,.20,.25,.29,.33,.38,1.,1.,.82,.58,.35,.18,.06,.035,.015,0,0,.36,.36,.24,.19,.17,.12,.07,.07,.13,.14,.125,.075,.03,0]); l2=np.interp(F_,[212,213,214,215,216,217,221,222,223,224,225,226,227,228,230],[0,1.,.42,.22,.07,.03,.07,.11,.42,.50,.39,.25,.15,.08,0])
    lamp('FLASH','SUN',(.22,1.,.58),1.8*li,angle=.9); aim(bpy.data.objects['FLASH'],BOLT)
    # form light on the two giants only (light linking, nothing else casts shadows on it): golden rim from the sun side, soft amber fill
    az=lambda a_,e_:v(math.sin(math.radians(a_))*math.cos(math.radians(e_)),math.cos(math.radians(a_))*math.cos(math.radians(e_)),math.sin(math.radians(e_)))
    for nm,cn,dr,col_,en in(('LOOK_HFLASH','HANUMAN',az(-20,42),(.16,1.,.50),1.0*li),('LOOK_HRIM','HANUMAN',az(-16,10),(1.,.62,.17),10.*np.interp(F_,[1,50,90,290,340],[.5,.8,1,1,.7])),('LOOK_HFILL','HANUMAN',az(58,6),(1.,.47,.095),1.5*np.interp(F_,[1,40,80,120,250,285],[.1,.7,1.1,1,1,0])*np.interp(F_,[174,198,238,258],[1,2.1,2.1,1])),('LOOK_KFILL','KUMBHA',az(200,4),(1.,.46,.10),1.1*np.interp(F_,[1,440,480,690,706],[0,.6,1,1,0]))):
        c_=bpy.data.collections.get(cn)
        if c_ is None: continue
        o=lamp(nm,'SUN',col_,en,angle=.12 if 'RIM' in nm else .5); aim(o,dr); o.light_linking.receiver_collection=c_; o.light_linking.blocker_collection=c_
    rc=bpy.data.collections.get('env_rim_receivers')          # narrow golden light on the cliff ledges that face the sun
    if rc is not None: o=lamp('LOOK_CLIFF','SUN',(1.,.58,.14),32.*dim*sm(324,346,F_)*(1-.35*sm(560,640,F_)),angle=.03); aim(o,az(98,14)); o.light_linking.receiver_collection=rc; o.light_linking.blocker_collection=rc
    bl=np.interp(F_,[683,686,692,700,706,713,720],[0,.06,.20,.42,.68,.88,1.])
    own=False
    if nock is None:
        try: import ram; nock=np.asarray(ram.nock()); own=True                      # Ram's module supplies the arrow head and lights the figures itself
        except Exception as e: print('look3: no ram.nock(), using the flare position measured in the clip:',e)
    if nock is None: nock=np.array([U(t,x,y,85*(1-(f-684)/200.)) for t,f,(x,y) in zip(T,F_,flare_xy())])
    if not own: o=lamp('BLUE','POINT',(.03,.42,1.),2600*bl,shadow_soft_size=.05); bake(o,'location',np.asarray(nock))
    hc=bpy.data.collections.get('HANUMAN')          # ground fires light the valley, not his skin: from 100 m they only made it red and blotchy
    if hc is not None:
        xc=bpy.data.collections.get('LOOK_NOT_HANUMAN') or bpy.data.collections.new('LOOK_NOT_HANUMAN')
        if hc.name not in xc.children: xc.children.link(hc)
        for cl_ in xc.collection_children: cl_.light_linking.link_state='EXCLUDE'
        for o in bpy.data.objects:
            if o.type=='LIGHT' and o.name.startswith(('FIRE','GLOW')): o.light_linking.receiver_collection=xc
    SN=np.load(LIB+'sun.npz')          # glow direction follows the clip's sun (lib/look/sun_track.py)
    if hc is not None:          # opening: hard teal light grazing the rock face and the slope, never on Hanuman
        o=lamp('LOOK_OPEN','SUN',(.09,.72,.90),3.2*(1-sm(92,117,F_)),angle=.07); aim(o,az(232,16)); rk=bpy.data.collections.get('LOOK_ROCK') or bpy.data.collections.new('LOOK_ROCK')          # bare rock and soil only: leaves turned pale blue in it
        for q_ in bpy.data.objects:
            nl=q_.name.lower()
            if q_.type=='MESH' and (nl.startswith(('terrain','rk')) or (nl.startswith('env') and not any(t_ in nl for t_ in('tree','leaf','grass','scrub','tuft','forest','bush','palm','shrub','vine','cloth','flag')))) and q_.name not in rk.objects: rk.objects.link(q_)
        print('look3: opening light on',sorted({q_.name.split('.')[0] for q_ in rk.objects})[:40]); o.light_linking.receiver_collection=rk
    xm_=np.interp(F_,[184,200,213,236,250],[oncard('front',f_,p_,230)[0] for f_,p_ in((184,505),(200,500),(213,492),(236,465),(250,450))]); vals=dict(WISPX=gsmooth(xm_,.25),WISP=np.interp(F_,[184,202,232,250],[0,1.,1.,0]),SEAWHITE=np.interp(F_,[430,560,620,690,708],[.3,.7,1,1,0]),SEASUN=np.interp(F_,[430,560,625,690,706,714,720],[1.5,3.,4.6,4.2,2.0,2.4,3.6]),EMBERGLOW=np.interp(F_,[455,497,540,610,660,695,715],[0,.8,1.,.65,.38,.14,0]),VEIL=np.interp(F_,[1,72,95,125,155],[1.,1.,.9,.62,0]),SHINHAZE=np.interp(F_,[1,35,60,115,165],[0,.6,1.,1.,0]),BANK=np.interp(F_,[1,60,105,150,200,285,335],[.30,.50,.65,.95,1.1,1.1,.5]),LEGGLOW=np.interp(F_,[1,50,105,150,190,222,270,310],[0,.20,.34,.80,.60,.32,.08,0]),BOLTON=(F_<=232).astype(float),LATE=sm(324,346,F_),OPEN=1-sm(92,117,F_),SMOKEL=np.interp(F_,[1,40,60,98,117],[0,.1,1.,.9,0]),VEILCUT=np.interp(F_,[1,45,82,100,117],[.72,.66,.34,.14,0]),CLEARK=np.interp(F_,[1,418,450,490,560,720],[1.,1.,.68,.32,.28,.28]),DUST=np.interp(F_,[250,280,316,325,345,368,392],[0,.85,1.2,1.0914,.72,.24,0]),THIGHGLOW=np.interp(F_,[1,60,110,222,262,288],[0,.3,1.,.9,.25,0]),FIREGLOW=np.interp(F_,[1,20,42,105,150,200,240,300],[.08,.3,1.1,1.0,.55,.28,.12,0]),HEADHAZE=np.interp(F_,[1,95,130,285,320],[0,.25,1.,1.,0]),TIME=T,DIM=dim,LIGHTNING=li,LIGHT2=l2,DISC=np.interp(F_,[1,334,346,520,575,720],[0,0,1,1,0,0]),TOPDIM=np.interp(F_,[1,530,640,720],[0,0,1,1]),SKYUP=np.interp(F_,[704,708,712,715,718,720],[0,.25,.8,1.3,2.1,2.6]),DUSK=sm(325,341,F_)*(1-sm(398,440,F_)),HALO=np.interp(F_,[1,280,325,341,380,410,440,560,695,706,712,718,720],[.95,.6,.5625,1.10,1.25,1.12,1.,1.,1.,1.2,1.7,2.6,3.2]),ERA=sm(11.7,13.3,T),GAZ=np.radians(SN['az']),GEL=np.radians(SN['el']),BOLTPICK=np.where(F_<219,0,np.where(F_<240,1,2)).astype(float))
    for t in [w.node_tree for w in bpy.data.worlds if w.node_tree]+list(bpy.data.node_groups)+[m.node_tree for m in bpy.data.materials if m.node_tree]:
        if not hasattr(t,'nodes'): continue
        for nd in t.nodes:
            nm=nd.name.split('.')[0]
            if nd.type=='VALUE' and nm in vals: bake(t,f'nodes["{nd.name}"].outputs[0].default_value',vals[nm],'NODETREE')
    np.savez(LIB+'fx.npz',ah=np.array([P(t,p) for t,p in zip(T,np.asarray(nock))]),bl=bl,dim=dim,sun=np.array([P(t,CAM[fr(t),:3]+SUN*1e5) for t in T]))
def flare_xy():
    p=LIB+'flare.npy'; return np.load(p) if os.path.exists(p) else np.tile([460.,150.],(NF,1))
# ---------------------------------------------------------------- surface materials (v2 set, minus the noise flames)
def terrain():
    m,n=mat('terrain'); g=n.n('NewGeometry',out='Position'); x,y,z=n.sep(g); nz=n.sep(n.n('NewGeometry',out='Normal'))[2]; a=n.noise(g,.035,8,.6); f=n.noise(g,.9,8,.68); fi=n.noise(g,9.,6,.7); rk=n.mix(n.mr(f,.32,.7),(.006,.010,.013),(.034,.050,.058)); sand=n.mix(n.mr(f,.3,.7),(.05,.026,.008),(.32,.175,.055)); gr=n.mix(n.mr(f,.3,.7),(.006,.008,.002),(.034,.032,.008)); val=n.mr(y,-335.,-270.); path=n.mr((x-(25.+y*.02)+(a-.5)*90.).abs(),14.,52.,1.,0.); soil=n.mix(path.max(n.mr(a,.55,.66)*.6),gr,sand); c=n.mix(val,rk,soil); c=n.mix(n.mr(nz,.55,.8,1.,0.)*.8,c,(.030,.022,.014)); v1=n.voro(n.vm('ADD',g,n.vm('SCALE',n.n('TexNoise',{'Vector':g,'Scale':.4},out=1),scale=2.)),.45,'DISTANCE_TO_EDGE'); h=f*.9+fi*.10+n.mr(v1,0.,.2)*.35; gl=n.attr('glow'); dm=dimv(n); fl=firelit(n,g)
    n.out(n.pbsdf(c,n.mr(f,.3,.7,.62,.92),n.bump(h,.8,.7),Specular_IOR_Level=.14,Emission_Color=(1.,.30,.025),Emission_Strength=0.)); return m
def leaf():
    m,n=mat('leaf'); r=n.n('ObjectInfo',out='Random'); q=n.noise(n.n('TexCoord',out='Object'),1.1,3); c=n.mix(r,(.022,.034,.006),(.085,.080,.014)); c=n.mix(n.mr(q,.35,.7),n.vm('SCALE',c,scale=.45),c); d=n.pbsdf(c,.6); tr=n.n('BsdfTranslucent',{'Color':n.vm('SCALE',c,scale=1.9)}); n.out(n.n('MixShader',{0:.42,1:d,2:tr})); return m
def flag():
    m,n=mat('flag'); u=n.attr('fuv','Vector'); x,y,_=n.sep(u); r=n.vm('LENGTH',n.vec((x-.27)*1.7,(y-.5)*(1.-x*.9)*1.,0.)); ring=n.mr(r,.13,.15,1.,0.)*n.mr(r,.055,.075); f=n.noise(n.vec(x*3.,y*2.,0.),6.,4); c=n.mix(n.mr(f,.3,.7),(.20,.018,.003),(.34,.042,.005)); c=n.mix(ring*.9,c,(.03,.014,.006)); p=n.pbsdf(c,.8); t=n.n('BsdfTranslucent',{'Color':n.vm('SCALE',c,scale=1.25)}); n.out(n.n('MixShader',{0:.55,1:p,2:t})); return m
def materials():
    M=mats.make(); M['hskin']=mats.skin('hskin2',((.050,.018,.006),(.105,.040,.012),(.17,.070,.022)),1,1.,pore=.4,wet=-.25,rough=.72,dist=.30,sss=.0); M['khair']=simple('khair2',(.012,.008,.005),.7,.5,2.); M['terrain']=terrain(); M['leaf']=leaf(); M['flag']=flag()
    M['crag']=simple('crag',(.050,.036,.020),.75,1.,.035,9.,c2=(.012,.011,.006)); M['rock']=simple('rock2',(.017,.024,.028),.5,1.,1.4,.2,c2=(.004,.006,.008)); M['bark2']=simple('bark2',(.030,.020,.012),.8,.6,3.,.05); M['temple']=simple('temple',(.24,.155,.065),.7,1.,.4,.8,c2=(.09,.055,.025)); M['slab']=simple('slab',(.060,.045,.028),.8,1.,.12,2.5,c2=(.022,.016,.010)); g=fog_group(); amt=dict(kskin=.58,kcloth=.58,bronze=.58,khair2=.7,slab=.6,ivory=.6,leather=.6,arrowhead=0,bow=0,rskin=0,strand=0)
    for m in list(bpy.data.materials):
        if m.name in('drop','ember','spiral') or not m.node_tree: continue
        wrap(m,g,amt.get(m.name,1.))
    for nd in M['hskin'].node_tree.nodes:
        if nd.type=='BSDF_PRINCIPLED':
            for nm,vv in(('Specular IOR Level',.10),('Coat Weight',0.)):
                k=nd.inputs[nm]; [M['hskin'].node_tree.links.remove(l) for l in list(k.links)]; k.default_value=vv
    return M
