"""Finishing: linear EXR -> graded PNG. Run with Blender's python (has OpenImageIO) or any python with ffmpeg on the path.
  post3.py IN OUTDIR FRAMES [nograde] [nograin]     IN = prefix ('/x/r_' -> /x/r_0480.exr) or a directory; FRAMES = a:b[:s] or list
  post3.py fit IN FRAMES                            fit grade.npz (or the file in GRADE=path) so the render's colours follow the clip at the same frames
NP=4 processes. Steps: softness, bloom, sun glow and shafts, shoulder, fitted colour curves, arrow flare, vignette, grain."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import numpy as np, sys, os, subprocess
H=(LANKA+'/v3'); L=(LANKA+'/'); REF=L+'ref/frames/%04d.png'; GR=os.environ.get('GRADE',H+'/late/grade_final.npz')
SM='_smooth' if os.environ.get('CAM')=='smooth' else ''          # CAM=smooth: data for v2/cam2_smooth.py (lib/look/smooth_track.py)
FX=dict(np.load(L+'lib/look/fx_smooth.npz')) if SM else dict(np.load(L+'lib/look/fx.npz')) if os.path.exists(L+'lib/look/fx.npz') else dict(np.load(L+'v2/fx.npz'))
try: import OpenImageIO as oi
except ImportError: oi=None
def rd(p):
    if oi: i=oi.ImageInput.open(p); assert i,p; a=i.read_image('float'); i.close(); return a[...,:3]
    w,h=map(int,subprocess.run(['ffprobe','-v','error','-show_entries','stream=width,height','-of','csv=p=0',p],capture_output=True,text=True,check=True).stdout.strip().split(',')[:2]); g=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',p,'-f','rawvideo','-pix_fmt','gbrpf32le','-'],capture_output=True,check=True).stdout,np.float32).reshape(3,h,w); return np.stack([g[2],g[0],g[1]],-1)
def wr(p,a): subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{a.shape[1]}x{a.shape[0]}','-i','-',p],input=a.tobytes(),check=True)
def ref(f,w=320,h=180): return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',REF%f,'-vf',f'scale={w}:{h}:flags=area,format=rgb24','-f','rawvideo','-'],capture_output=True,check=True).stdout,np.uint8).reshape(h,w,3)/255.
def blur(a,s):
    """gaussian in frequency space with edge padding"""
    p=int(min(s*3,a.shape[0]//2)); b=np.pad(a,((p,p),(p,p),(0,0)),'edge'); fy=np.fft.fftfreq(b.shape[0])[:,None]; fx=np.fft.rfftfreq(b.shape[1])[None]; k=np.exp(-2*(np.pi*s)**2*(fx*fx+fy*fy)); c=np.fft.irfft2(np.fft.rfft2(b,axes=(0,1))*k[...,None],s=b.shape[:2],axes=(0,1)); return c[p:p+a.shape[0],p:p+a.shape[1]].astype(np.float32)
enc=lambda x:np.where(x<.0031308,12.92*x,1.055*np.clip(x,1e-6,None)**(1/2.4)-.055)
SOFT=float(os.environ.get('SOFT','1.'))          # the lens softness is measured in output pixels and doesn't grow with the picture: at 1920 it stays as fine as at 1280. Glow, shafts, vignette etc. scale
def finish(f,a):
    """linear render -> display 0..1 before the fitted curves"""
    a=np.clip(np.nan_to_num(a),0,30); h,w,_=a.shape; s=w/1280.; Y,X=np.mgrid[0:h,0:w].astype(np.float32); i=f-1
    sq=LT(f); sf=min(s,SOFT); a=blur(a,(.55-.15*sq)*sf)*(.7+.18*sq)+blur(a,1.5*sf)*(.3-.18*sq)                                      # the clip is never pixel sharp
    hi=np.clip(a-.42,0,4); bl=blur(hi,4*s)*.16+blur(hi,14*s)*.16+(blur(hi,48*s)*.13+blur(hi,130*s)*.045*(1-.5*LT(f)))*np.array([1.,.72,.30]); a=a+bl*np.array([1.05,.88,.62]); a=a*.90+blur(a,2.4*sf)*.10
    sx,sy,sz=FX['sun'][i]; dim=float(FX['dim'][i])
    if SN is not None: w_=float(np.interp(f,[312,336,556,616],[0,1,1,0])); w_=w_*w_*(3-2*w_); sx,sy=sx+(SN['px'][i]-sx)*w_,sy+(SN['py'][i]-sy)*w_          # glides from the modelled sun to the clip's and back, no switch
    ew=float(np.clip((1482-sx)/64.,0,1)); ew=ew*ew*(3-2*ew)          # sun leaving at the right edge: fades out, no switch (it was a step at 137/138 and 260/261)
    if sz>0 and -500<sx and ew>0:                                                 # haze glow round the sun, and soft shafts that the silhouettes cut
        cx,cy=sx*w/960,sy*h/540; r=np.hypot(X-cx,Y-cy)/s; src=np.clip(a.mean(-1,keepdims=True)-.36,0,1.4)*np.array([1.,.60,.14]); acc=np.zeros_like(a); n=40
        for k in range(n): q=1-.72*k/n; xi=np.clip(cx+(X-cx)*q,0,w-1).astype(int); yi=np.clip(cy+(Y-cy)*q,0,h-1).astype(int); acc+=src[yi,xi]*(1-k/n)**1.3
        a=a+blur((acc/n).astype(np.float32),2.5*s)*.22*ew; a=a+ew*((np.exp(-r/190.)*.12*(1-.45*LT(f))+np.exp(-r/55.)*.16)*dim)[...,None]*np.array([1.,.46,.03])
    return warmgold(f,clip1(a))
def clip1(a):
    """shoulder that keeps the hue: brightest channel rolls off and the others follow, so orange stays gold instead of turning lemon; far over 1 it goes warm white"""
    m=np.maximum(a.max(-1,keepdims=True),1e-6); f=np.where(m>.80,.80+.20*(1-np.exp(-(m-.80)/.42)),m); b=a*f/m; w=np.clip((m-1.15)/3.2,0,1)**.8; b=b*(1-w)+w*np.where(a[...,2:]>a[...,:1],np.array([.80,.96,1.]),np.array([1.,.93,.66])); return np.clip(enc(b),0,1)
def again(d,a0,a):
    """encode a after light was added to a0=dec(d). Where nothing was added the picture comes back exactly as it was: clip1 alone would roll the highlights off a second time, a visible step on the first frame of an effect"""
    return np.clip(clip1(a)*(d+1e-4)/(clip1(a0)+1e-4),0,1)
dec=lambda d:np.where(d<=.04045,d/12.92,((np.clip(d,0,1)+.055)/1.055)**2.4)
CH=dict(np.load(L+'lib/look/ram_charge_smooth.npz')) if SM else dict(np.load(L+'lib/ram_charge.npz')) if os.path.exists(L+'lib/ram_charge.npz') else None
# measured on the clip (1280 px): frame, half width of the saturated blue, radius of the teal tint in the sky
AR=np.array([(684,0,0),(686,2,0),(688,4,0),(692,13,0),(696,22,22),(700,33,55),(702,40,80),(706,64,165),(709,79,225),(712,90,275),(716,99,335),(720,125,395)],float)
STORM=lambda f:float(np.interp(f,[96,118,296,324],[0,1,1,0]))
def storm(f,d):
    """118-324, blended in from 96 and out to 324: near-black shadows that lean charcoal-violet at the far left instead of olive, and a saturated green sky behind his head"""
    k=STORM(f)
    if k<=0: return d
    h,w,_=d.shape; X=(np.arange(w)[None,:]+.5)/w; Y=(np.arange(h)[:,None]+.5)/h; sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); m=d.max(-1); l=d@np.array([.3,.59,.11],np.float32); R,G,B=d[...,0],d[...,1],d[...,2]; o=d.copy(); g=float(np.interp(f,[118,240,275],[1,1,0]))*k
    sh=(1-sm(.055,.135,l))*(1-sm(.42,.66,X))*g; o*=(1-.17*sh)[...,None]                                    # deepest 10% of the left half
    fl=(1-sm(.03,.24,X))*(1-sm(.12,.30,m))*k; o[...,2]+=fl*(.55*o[...,0]-o[...,2]).clip(0)          # far left: a breath of blue-violet
    md=(1-sm(.30,.50,X))*(1-sm(.10,.26,m))*sm(.35,.6,Y)*g; o[...,1]*=1-.13*md; o[...,2]+=md*.12*o[...,0]                    # lower left: brown-charcoal, not olive
    gs=sm(.10,.24,X)*(1-sm(.40,.58,X))*(1-sm(.20,.44,Y))*sm(.93,1.10,G/np.maximum(R,.004))*k; o[...,0]*=1-.12*gs; o[...,2]*=1-.50*gs; o[...,1]*=1+.05*gs
    return np.clip(o,0,1)
# strength of the two lightning flashes per frame (same keys as LIGHTNING+LIGHT2 in look3.py)
FLK=(np.array([212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,232,233,245,246,247,248,249,250,251,252,253,254,255,256,257,258,259],float),np.array([0,1.22,.51,.31,.17,.18,.20,.26,.32,.40,.49,1.42,1.5,1.21,.83,.50,.26,.1,.035,.015,0,0,.36,.36,.24,.19,.17,.12,.07,.07,.13,.14,.125,.075,.03,0]))
GAIN=.65
def flash(f,d):
    """213-232 and 246-258: clouds lit by the flash go to the clip's white-mint; storm()'s green stays in shadows and midtones. Left of his head only; every other frame passes through untouched"""
    E=float(np.clip(np.interp(f,*FLK)/.17,0,1))
    if E<=0: return d
    h,w,_=d.shape; s=w/1280.; X=(np.arange(w)[None,:]+.5)/w; Y=(np.arange(h)[:,None]+.5)/h; sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
    G=d[...,1]; g=blur(G[...,None],2.5*s)[...,0]; e=blur(d,5*s); cool=sm(1.02,1.22,e[...,1]/np.maximum(e[...,0],.004)); reg=(1-sm(.42,.54,X))*(1-sm(.40,.56,Y))*cool*E; W=reg*sm(.17,.33,g)
    P=max(float(np.percentile(g[:int(.45*h),int(.06*w):int(.46*w)],98)),.2); A=float(np.interp(f,[212,213,215,217],[0,1,.9,0])); n=np.clip(G,0,.96)
    if A>0:          # 213-216: lift with a wide ramp, keep the cloud structure, and roll off softly instead of clipping
        q=G*(1+A*reg*GAIN*sm(.55,1.30,g/P))*np.clip(G/np.maximum(blur(G[...,None],18*s)[...,0],.02),.6,1.6)**(.95*A*reg*sm(.30,.55,g)); n=n+(np.where(q>.52,.52+.46*(1-np.exp(-(q-.52)/.46)),q)-n)*np.clip(A*reg*3,0,1)
    t=np.stack([n*np.interp(n,[.2,.5,.62,.93],[.54,.63,.70,.82]),n,n*np.interp(n,[.2,.5,.62,.93],[.61,.67,.74,.88])],-1); o=d*(n/np.maximum(G,1e-4))[...,None]; o=np.clip(o+(t-o)*W[...,None],0,1)
    return np.clip(o,0,1)
def warmgold(f,d):
    """the clip has almost no blue in anything warm (sky glow, skin, dust) except near white; storm teal is left alone. Up to ~frame 260 dark warm tones lean olive, not red"""
    R,G,B=d[...,0],d[...,1],d[...,2]; m=np.maximum(d.max(-1),1e-4); sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); w=sm(.04,.26,(R-G)/m); hi=sm(.86,.97,m); e=1-sm(248,280,float(f)); o=d.copy(); o[...,2]=B*(1-.72*w*(1-hi)); dk=1-sm(.30,.62,m); o[...,0]=R*(1-.17*e*w*dk); o[...,1]=G*(1+.07*e*w*dk+.035*w*(1-hi)*(1-dk)*(1-sm(280,320,float(f)))); return np.clip(o,0,1)
CAMP=np.load(L+'lib/look/campitch%s.npy'%SM)
SN=dict(np.load(L+'lib/look/sun%s.npz'%SM))
LT=lambda f:float((lambda t:t*t*(3-2*t))(np.clip((f-324)/22.,0,1)))
def opening(f,d):
    """1-300: flags orange-red and darker instead of pink"""
    k=float(1-(lambda t:t*t*(3-2*t))(np.clip((f-296)/28.,0,1)))
    if k<=0: return d
    R,G,B=d[...,0],d[...,1],d[...,2]; m=np.maximum(d.max(-1),1e-3); w=np.clip(((R-np.maximum(G,B))/m-.48)/.18,0,1)*np.clip((m-.12)/.15,0,1)*np.clip((B/np.maximum(G,1e-3)-.35)/.5,0,1)*k; o=d.copy(); o[...,0]=R*(1-.34*w); o[...,1]=G*(1-w)+w*R*.27; o[...,2]=B*(1-w)+w*R*.03
    R,G,B=o[...,0],o[...,1],o[...,2]; mx=np.maximum(o.max(-1),1e-3); fw=np.clip((.36-G/np.maximum(R,1e-3))/.05,0,1)*np.clip((mx-.16)/.14,0,1)*np.clip((R-B)/mx/.5-.8,0,1)*k; o[...,1]=G+fw*(np.maximum(G,R*.345)-G); o[...,0]=R*(1-.15*fw); o[...,2]=B*(1-.6*fw)          # small flags: the clip's orange (110,42,1), not crimson
    kw=float(np.interp(f,[96,117],[1,0]))          # opening: everything warm is golden orange, never pink; smoke at the left is charcoal with a hint of violet
    if kw>0:
        mm=np.maximum(o.max(-1),1e-3); wm=np.clip(((o[...,0]-o[...,1])/mm-.06)/.14,0,1)*np.clip((mm-.16)/.12,0,1)*kw; o[...,1]=o[...,1]+wm*(np.maximum(o[...,1],o[...,0]*.56)-o[...,1])*np.clip((mm-.30)/.3,0,1)*.7; o[...,2]=o[...,2]+wm*(np.minimum(o[...,2],o[...,1]*(.16+.55*np.clip((mm-.93)/.07,0,1)))-o[...,2])
        h,w_,_=d.shape; X=(np.arange(w_)[None,:]+.5)/w_; Y=(np.arange(h)[:,None]+.5)/h; e=blur(o,12*w_/1280.); l=e@np.array([.3,.59,.11],np.float32); u=np.clip((.40-X)/.22,0,1); lf=u*u*(3-2*u)*np.clip((.42-l)/.18,0,1)*np.clip((l-.05)/.05,0,1)*np.clip((.92-Y)/.3,0,1)*float(np.interp(f,[30,52,100,117],[0,1,.8,0])); lo=o@np.array([.3,.59,.11],np.float32); o=o+(np.stack([lo*1.22,lo*1.05,lo*.80],-1)-o)*(lf*.80)[...,None]          # neutral warm grey (29,25,17)
    k2=float(np.interp(f,[92,117],[1,0]))          # opening: unlit ground and rock sink, only the lit streaks stay teal
    if k2>0: c=np.clip((B-R*.8)/(m*.35+.004),0,1)*k2; t=np.clip((m-.045)/.13,0,1); o*=(1-c*.22*(1-t*t*(3-2*t)))[...,None]
    return o
def valley(f,d):
    """from ~340: local contrast below the horizon, so deep shadows sit next to lit sand and fires instead of under one veil; the overall tone stays with the curves"""
    k=LT(f)*float(np.interp(f,[325,345,385,600,690],[.25,.30,1,1,.35]))
    if k<=0: return d
    h,w,_=d.shape; s=w/1280.; l=d@np.array([.30,.59,.11],np.float32); lo=blur(l[...,None],34*s)[...,0]; md=blur(l[...,None],7*s)[...,0]; y=np.arange(h)[:,None]/h; hz=.5-np.tan(CAMP[f-1])*747/540; m=np.clip((y-hz-.03)/.10,0,1); g=(1.05*(md-lo)+.45*(l-md))*k*m; g=np.where(g<0,.72*g*np.clip(l/.13,0,1),g*np.clip((1-l)/.5,0,1)); n=np.clip(l+g,.004,1); o=np.clip(d*(n/np.maximum(l,.004))[...,None],0,1); w_=(np.clip((.17-n)/.13,0,1)*m*k)[...,None]; return np.clip(o*(1-w_*np.array([.06,.13,0.]))+w_*np.array([0.,0.,.019]),0,1)          # deepest shadows blue-black, not green
def dusk(f,d):
    """330-400, measured against the clip: warm haze over the mountain at the left, foreground shadows open and grey-violet instead of black, sky round the sun orange instead of pale"""
    k=float(np.interp(f,[325,345,368,415],[0,1,1,0])); kg=float(np.interp(f,[324,336,366,392],[0,1,1,0])); k,kg=k*k*(3-2*k),kg*kg*(3-2*kg)
    if k<=0 and kg<=0 and not 325<f<440: return d
    h,w,_=d.shape; X=(np.arange(w)[None,:]+.5)/w; Y=(np.arange(h)[:,None]+.5)/h; sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); l=d@np.array([.30,.59,.11],np.float32); o=d.copy()
    v=k*.42*(1-sm(.22,.58,X))*(1-sm(.34,.62,Y))*(1-sm(.20,.45,l)); o=o+(np.array([.47,.27,.006])-o)*v[...,None]
    g=kg*sm(.70,.90,Y)*(1-sm(.10,.26,l))*(1-.5*sm(.5,.9,X)); o=o+np.array([.052,.044,.040])*g[...,None]
    m=o.max(-1); c=k*sm(.55,.80,X)*(1-sm(.40,.55,Y))*sm(.66,.82,m)*(1-sm(.90,1.,o[...,1])); o[...,2]*=1-.50*c; o[...,0]*=1+.03*c
    o=np.clip(o,0,1); q=float(np.interp(f,[325,342,398,440],[0,1,1,0])); q=q*q*(3-2*q)          # 325-440, measured in regions against the clip: sun and sky round it nearly white-gold, sky orange rather than lemon, warm hills without blue, ground blue-black
    if q>0:
        lo=o@np.array([.30,.59,.11],np.float32); s_=w/1280.; Yp,Xp=np.mgrid[0:h,0:w].astype(np.float32); rs=np.hypot(Xp-SN['px'][f-1]*w/960,Yp-SN['py'][f-1]*h/540)/s_
        near=np.exp(-(rs/150.)**2); dk=q*near*np.clip((blur(lo[...,None],26*s_)[...,0]-lo-.03)/.22,0,1); o=o*(1-dk[...,None]*np.array([.30,.40,.62]))          # the giant: a dark brown shape in front of the sun
        cl=blur(np.clip((o[...,:1]-o[...,1:2])/np.maximum(o[...,:1],.05),0,1),1.2*s_)[...,0]; gl=q*sm(.55,.80,lo)*np.exp(-(rs/125.)**2)*(1-dk)*(1-sm(.36,.48,cl));          # not on flags
        a0=dec(o); a=a0+(gl*.55)[...,None]*np.array([1.,.80,.26]); o=again(o,a0,a)
        lem=q*sm(.30,.55,lo)*(1-sm(.80,.95,lo))*(1-sm(.50,.70,Y)); o[...,1]*=1-.028*lem          # lemon -> orange
        nb=q*sm(.30,.40,Y)*(1-sm(.70,.80,Y))*(1-sm(.45,.75,lo))*sm(.02,.12,o[...,0]-o[...,2]); o[...,2]*=1-.80*nb          # hills and valley: no blue veil
        rt=q*sm(.80,.92,X)*sm(.36,.46,Y)*(1-sm(.64,.76,Y))*float(np.interp(f,[338,350,376,392],[0,1,1,0])); o*=(1-.24*rt*(1-sm(.45,.7,lo)))[...,None]
        gr=q*sm(.68,.86,Y)*(1-sm(.10,.32,lo)); l3=lo[...,None]; tg=np.stack([lo*1.12,lo*.93,lo*.95],-1); o=o+(tg-o)*(gr*.42)[...,None]
    return np.clip(o,0,1)
def sundisc(f,d,raw):
    """the clip's small near-white sun, blooming over whatever edge it touches; hidden when something close (a flag) covers that part of the sky"""
    if SN is None or SN['s'][f-1]<=0: return d
    h,w,_=d.shape; s=w/1280.; Y,X=np.mgrid[0:h,0:w].astype(np.float32); r=np.hypot(X-SN['px'][f-1]*w/960,Y-SN['py'][f-1]*h/540)/s; e_=float(np.clip((f-335.)/12.,0,1)); k=float(SN['s'][f-1])*(e_*e_*(3-2*e_)); R=float(SN['r'][f-1]); ring=d.max(-1)[(r>22)&(r<70)]; k*=np.clip((np.percentile(ring,75)-.45)/.25,0,1) if ring.size else 0
    flag=np.clip(((raw[...,0]-raw[...,1])/np.maximum(raw[...,0],.01)-.72)/.12,0,1)*np.clip((raw[...,0]-.015)/.03,0,1)*(r<90); op=1-blur(flag[...,None].astype(np.float32),2.2*s)[...,0]; near=r<R*1.6; k*=float(op[near].mean())**1.5 if near.any() else 1; k=k*op[...,None]          # a flag in front of the sun hides it
    a0=dec(d); a=a0+k*((np.exp(-(r/(R*1.12))**4)*1.25)[...,None]*np.array([1.,.95,.74])+(np.exp(-r/(R*1.9))*.42)[...,None]*np.array([1.,.80,.36])+(np.exp(-r/(R*3.4))*.36)[...,None]*np.array([1.,.80,.40])+(np.exp(-r/(R*10.))*.11)[...,None]*np.array([1.,.56,.13])); return again(d,a0,a)
def teal(d,t,f=1):
    """opening: the clip's unlit hillside is teal-black (1,6,8 .. 0,16,19). The hue is judged on a blurred picture, so no blotches with hard borders; the very darkest tones always lean teal"""
    e=blur(d,9*d.shape[1]/1280.); R,B,m=e[...,0],e[...,2],e.max(-1); sm=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1)); cool=sm(-.10,.45,(B-R)/(m+.012))*(1-sm(.20,.36,m)); deep=(1-sm(.030,.085,m))*.97; h,w=m.shape; Xn=(np.arange(w)[None,:]+.5)/w; Yn=(np.arange(h)[:,None]+.5)/h; deep=deep*(1-float(np.interp(f,[38,55],[0,.95]))*(1-sm(.36,.50,Xn))*(1-sm(.72,.86,Yn))); up=float(np.interp(f,[1,24,50],[.45,.80,.80]))*(1-sm(.22,.46,Yn))*(1-sm(.55,.75,Xn)); c=np.maximum(cool,deep)*t*(1-up)          # dark gaps in the smoke at the left are smoke, not hillside
    l=d@np.array([.30,.59,.11],np.float32); tgt=np.stack([l*.10,l*1.18,l*1.52],-1); o=d+(tgt-d)*(c*.92)[...,None]; lk=float(np.interp(f,[1,30,55],[1,.75,0]))*t; ln=o@np.array([.30,.59,.11],np.float32); gu=up/.8*t*(1-sm(.16,.30,ln)); o=o+(np.stack([ln*1.12,ln*1.,ln*.90],-1)-o)*(gu*.75*lk)[...,None]; return np.clip(o*(1+float(np.interp(f,[1,24,50],[.42,.08,0]))*t*(1-sm(.05,.16,ln)))[...,None]+(np.array([.016,.012,.009])*lk*gu[...,None]),0,1)          # frames 1-50: mid shadows as open as the clip's, neutral mist at the top
def arrow(f,d):
    """arrow energy, added after the fitted curves so they can't recolour it. Ram's module supplies position and growth (lib/ram_charge.npz)."""
    i=f-1; h,w,_=d.shape; s=w/1280.; g=float(CH['grow'][i]) if CH is not None else float(FX['bl'][i])
    if g<=0 or f<685: return d
    Y,X=np.mgrid[0:h,0:w].astype(np.float32); a0=dec(d); a=a0; sx,sy,_=FX['sun'][i]; x,y=(CH['px'][i] if CH is not None else FX['ah'][i][:2]); ev=lambda j:float(mono(np.array([float(np.clip(f,AR[0,0],AR[-1,0]))]),AR[:,0],AR[:,j])[0]); hw,wr_=ev(1),ev(2)
    dx,dy=(X-x*w/960)/s+7-float(np.interp(f,[690,698,703,710],[0,7,7,0])),(Y-y*h/540)/s;          # at 696-704 the clip's glow is a flat ellipse lying to the right of the bow
    r=np.hypot(dx,dy); an=np.arctan2(dy,dx); el=float(np.interp(f,[700,704,709],[1.75,1.6,1.06])); ell=np.hypot(dx/el**.5,dy*el**.5); C=np.array([0.,.39,1.]); fl=1+.004*np.sin(f*2.1)          # the clip's glow grows evenly; a stronger flicker showed as jumps of 20 levels
    hal=2.*np.exp(-(ell/(.74*hw*fl+.6))**1.4); core=np.exp(-((np.hypot((dx+6*np.clip((f-703)/5.,0,1))/1.35,dy))/(1.2+(.105-.035*np.clip((f-703)/7.,0,1))*hw))**1.5)*(1.+.8*g); big=np.clip((g-.5)/.4,0,1); star=np.zeros_like(r); rr=np.random.RandomState(11)
    for k in range(24):                                                       # soft uneven rays, longest sideways
        t0=(0. if k%2 else np.pi)+rr.normal(0,.20) if k%3==0 else rr.uniform(-np.pi,np.pi); ln=hw*rr.uniform(.25,.62)*(.45+.75*abs(np.cos(t0)))*(1+.05*np.sin(f*.45+k)); d_=np.abs(np.angle(np.exp(1j*(an-t0)))); star+=np.exp(-(d_*np.maximum(r,3)/(2.6+.075*r))**2)*np.exp(-r/(ln+3))*rr.uniform(.13,.42)
    st=np.exp(-np.abs(dy)/(1.2+2.2*g))*np.exp(-(np.abs(dx)/(6+.60*hw))**1.4)*.30*g          # the clip has hardly any horizontal line
    keep=np.clip((a[...,2]-a[...,0]*1.3)*14,0,1)                              # figures Ram's lamps already lit stay readable
    lum=a.mean(-1,keepdims=True); up=1/(1+np.exp((dy-110)/55.)); wash=np.maximum(np.exp(-(r/(1.12*wr_+1))**2.6)*up*.92,np.exp(-(np.hypot(dx*.62,dy)/(1.5*wr_+1))**2)*up*.62*np.clip((f-704)/6.,0,1)*(.22+.78/(1+np.exp(np.clip((dx-150)/45.,-30,30))))); a=a*(1-wash*(1-keep))[...,None]+(lum*.60+.0155+.075*np.exp(-r/(.42*wr_+1))[...,None])*(wash*(1-.6*keep))[...,None]*np.array([.01,.60,1.])
    dk=np.clip((f-704)/14.,0,1); rs_=np.hypot(X-sx*w/960,(Y-sy*h/540)*1.25)/s; a=a*(1-.40*dk*(1-np.exp(-(rs_/290.)**2)))[...,None]; warm=(dk*np.exp(-(rs_/430.)**2))[...,None]*(1-wash)[...,None]; a=a*(1-warm*np.array([0.,.06,.80])); a=a+(np.exp(-rs_/210.)*.22*dk)[...,None]*np.array([1.,.58,.0])*np.clip(a.mean(-1,keepdims=True)/.022,.2,1)*(1-wash)[...,None]          # the rest goes dark, the horizon at the sun keeps its gold
    beam=0.
    if f>=715:          # read off the clip (960 px): top and bottom of the beam, slim and pointed at both ends, always at x = 453; at 719-720 it leaves the picture
        t_=float(np.interp(f,[715,716,717,718,719,720],[163,117,87,52,-60,-260])); b_=float(np.interp(f,[715,716,717,718,719,720],[277,335,402,472,560,760])); yy=Y*540/h; q=np.clip((yy-t_)/(b_-t_),0,1); tip=np.clip(q/.10,0,1)**.7*np.clip((1-q)/.62,0,1)**.62*((yy>t_)&(yy<b_)); wd=np.interp(f,[715,717,718,719,720],[3.4,6.0,9.0,12.0,14.5]); bx=(X-453*w/960)/s; W_=np.maximum(wd*tip,.35); beam=(np.exp(-(bx/W_)**2)+np.exp(-np.abs(bx)/(W_*2.2))*.14)*np.clip(tip*4,0,1)*np.interp(f,[715,717,718,720],[.60,.85,.97,1.])
    a=a*(1-np.clip(hal,0,.97)*(1-.45*keep))[...,None]+(hal*.86+star*big*(1-.45*np.clip((f-703)/7.,0,1))+st)[...,None]*C+(np.exp(-(ell/(.55*hw+1))**2)*.30)[...,None]*np.array([0.,1.,.2])+core[...,None]*np.array([.50,.86,1.])
    if f>=715: bm=np.clip(beam,0,1)[...,None]*(1-np.clip((a[...,:1]*(a[...,2:]>.5)-.02)/.16,0,1)); a=a*(1-.93*bm)+bm*np.maximum(a[...,2:],1.05)*C          # the beam covers what is behind it in pure blue, it doesn't whiten
    return again(d,a0,a)
def curves(f,CV):
    t=float(f); k=int(np.clip(np.searchsorted(CV['f'],t)-1,0,max(len(CV['f'])-2,0)))
    if len(CV['f'])==1: return CV['c'][0]
    u=np.clip((t-CV['f'][k])/(CV['f'][k+1]-CV['f'][k]),0,1); u=u*u*(3-2*u); return CV['c'][k]*(1-u)+CV['c'][k+1]*u
def mono(x,xp,fp):
    """monotone cubic (Fritsch-Carlson) so curves have no kinks -> no banding"""
    h=np.diff(xp); d=np.diff(fp)/h; m=np.concatenate([[d[0]],np.where(d[1:]*d[:-1]>0,2*d[1:]*d[:-1]/np.where(d[1:]+d[:-1]==0,1,d[1:]+d[:-1]),0),[d[-1]]]); i=np.clip(np.searchsorted(xp,x)-1,0,len(h)-1); s=(x-xp[i])/h[i]; H_=h[i]; return (1+2*s)*(1-s)**2*fp[i]+s*(1-s)**2*H_*m[i]+s*s*(3-2*s)*fp[i+1]+s*s*(s-1)*H_*m[i+1]
KN=np.array([0,.03,.07,.13,.21,.32,.45,.60,.76,.90,1.])
def gmat(f,CV):
    if 'm' not in CV: return np.eye(3)
    return np.stack([np.interp(f,CV['f'],CV['m'][:,i,j]) for i in range(3) for j in range(3)]).reshape(3,3)
def mix(d,M): return np.clip(d@M,0,1).astype(np.float32)
def matfit(d,r,m,lam=.05,n=(18,32)):
    """hue correction: 3x3 matrix, pulled toward identity, from blocks at the same place in clip and render; blocks that show different things are down-weighted"""
    h,w=d.shape[0]//n[0],d.shape[1]//n[1]; b=lambda a:a[:h*n[0],:w*n[1]].reshape(n[0],h,n[1],w,-1).mean((1,3)).reshape(n[0]*n[1],-1); A,B=b(d),b(r); ok=b(m[...,None].astype(float))[:,0]>.99; A,B=A[ok],B[ok]; M=np.eye(3)
    for _ in range(12):
        e=np.abs(A@M-B).max(1); lum=np.abs(A.mean(1)-B.mean(1)); W=(1/(1+(lum/.10)**2)/(1+(e/.15)**2))[:,None]; W=W/W.sum(); M=np.linalg.solve(A.T@(W*A)+lam*np.eye(3)*(W*A*A).sum(),A.T@(W*B)+lam*np.eye(3)*(W*A*A).sum())
    return M
def grade(d,c): return np.stack([mono(d[...,j],KN,c[j]) for j in range(3)],-1)
def vig(h,w): Y,X=np.mgrid[0:h,0:w].astype(np.float32); return (1-.20*np.clip(((X/w-.5)**2*1.3+(Y/h-.5)**2*1.3)/.5,0,1)**1.4)[...,None]
def process(f,src,dst,CV,grain=True):
    raw=rd(src); d=finish(f,raw); h,w,_=d.shape; s=w/1280.; Y,X=np.mgrid[0:h,0:w].astype(np.float32)
    if CV is not None: d=np.clip(grade(mix(d,gmat(f,CV)),curves(f,CV)),0,1); d[...,2]=np.minimum(d[...,2],1.55*d[...,1]+.35*d[...,0]+.012)          # night ground stays teal-black, never violet; the storm keeps its charcoal
    if CV is not None: d=flash(f,storm(f,d))
    t_=float(np.interp(f,[85,125],[1,0])); d=teal(d,t_,f) if t_>0 else d
    d=arrow(f,sundisc(f,dusk(f,valley(f,opening(f,d))),raw))
    d=d*vig(h,w); rs=np.random.RandomState(f)
    if grain and w>1280:          # above 1280: grain made at the output size, same strength and same apparent size (no enlarged pixels)
        gn=blur(rs.normal(0,1,(h,w,1)).astype(np.float32),.6*s)[...,0]; gn/=gn.std(); lu=d.mean(-1); d=d+(gn*.0023*(1-.5*lu)*np.clip(lu/.02,.2,1))[...,None]
    elif grain:          # made at 1280x720 and averaged down, so it is the same grain at every size; the clip is nearly clean
        gn=blur(rs.normal(0,1,(720,1280,1)).astype(np.float32),.6)[...,0]; gn/=gn.std(); k=1280//w if w<1280 and 1280%w==0 and 720%h==0 else 1; gn=gn.reshape(720//k,k,1280//k,k).mean((1,3)); gn=gn if gn.shape==(h,w) else gn[np.arange(h)*gn.shape[0]//h][:,np.arange(w)*gn.shape[1]//w]; lu=d.mean(-1); d=d+(gn*.0023*(1-.5*lu)*np.clip(lu/.02,.2,1))[...,None]
    d=d+(rs.rand(h,w,3)-.5)/255; wr(dst,(np.clip(d,0,1)*255+.5).astype(np.uint8))
STR=float(os.environ.get('STR','.45'))          # pull toward identity; larger = gentler grade
def fit(prefix,frames,sig=20.):
    """per-channel curves by quantile matching, held close to identity and capped in slope, smoothed over ~1 s so nothing pumps"""
    frames=sorted(f for f in frames if f<=702);          # after that the last curves are held: DIM and arrow() do the darkening
    C=[]; Ms=[]; LOW=float(os.environ.get('LOW','0')); q=np.linspace(.01,.99,99) if LOW<=0 else np.concatenate([np.linspace(.004,.25,75),np.linspace(.26,.99,60)])          # LOW=1: shadows count more and may be lifted or sunk further
    for f in frames:
        d=finish(f,rd(prefix+'%04d.exr'%f)); h,w,_=d.shape; k=max(1,w//320); d=d[:h//k*k,:w//k*k].reshape(h//k,k,w//k,k,3).mean((1,3)); r=np.clip(ref(f,d.shape[1],d.shape[0])/vig(*d.shape[:2]),0,1);          # the vignette comes after the curves
        m=np.ones(d.shape[:2],bool)
        if f>684: yy,xx=np.mgrid[0:m.shape[0],0:m.shape[1]]; m&=np.hypot(xx/m.shape[1]*960-CH['px'][f-1][0],yy/m.shape[0]*540-CH['px'][f-1][1])>95      # the arrow's glow is added later
        if f<=101: m[int(.77*m.shape[0]):int(.93*m.shape[0]),int(.38*m.shape[1]):int(.62*m.shape[1])]=False      # title card
        M=matfit(d,r,m,float(os.environ.get('LAM','.03'))); Ms.append(M); d=mix(d,M); c=np.zeros((3,len(KN)))
        for j in range(3):
            sw=STR*(1-.8*LOW*(KN<.14))*(1+7*np.clip((KN-np.quantile(d[m][:,j],.97))/.12,0,1))          # tones the frame hardly contains stay near identity
            a,b=np.quantile(d[m][:,j],q),np.quantile(r[m][:,j],q); B=np.stack([np.interp(a,KN,np.eye(len(KN))[i]) for i in range(len(KN))],1); lap=np.zeros((len(KN)-2,len(KN)))
            for i in range(len(KN)-2): h0,h1=KN[i+1]-KN[i],KN[i+2]-KN[i+1]; lap[i,i:i+3]=[1/h0,-1/h0-1/h1,1/h1]
            A_=np.concatenate([B,lap*.12,np.eye(len(KN))*sw[:,None],np.eye(len(KN))[:1]*30,np.eye(len(KN))[-2:]*np.array([[1.2],[8.]])]); y=np.concatenate([b,0*lap[:,0],KN*sw,[0],KN[-2:]*np.array([1.2,8.])]); x=np.linalg.lstsq(A_,y,rcond=None)[0]; x[0]=0; sl=np.clip(np.diff(x)/np.diff(KN),.45-.2*LOW,np.where(KN[1:]<.14,1.8+1.4*LOW,1.8)); c[j]=np.clip(np.concatenate([[0],np.cumsum(sl*np.diff(KN))]),0,1.)
        C.append(c); print('fit',f,'mean err before %.3f'%np.abs(np.quantile(d[m],q,0)-np.quantile(r[m],q,0)).mean(),'after %.3f'%np.abs(np.quantile(grade(d,c)[m],q,0)-np.quantile(r[m],q,0)).mean(),flush=True)
    C=np.array(C); F_=np.array(frames,float); W=np.exp(-.5*((F_[:,None]-F_[None])/sig)**2); W=W/W.sum(1,keepdims=True); C=np.einsum('ij,jkl->ikl',W,C); Ms=np.einsum('ij,jkl->ikl',W,np.array(Ms)); K0=float(os.environ.get('KEEP','0'))
    if K0>0: o=dict(np.load(os.environ.get('OLD',H+'/grade.npz'))); T0=float(os.environ.get('TILL','9999')); a_,b_,c_=o['f']<=K0,(F_>K0)&(F_<T0),o['f']>=T0; F_=np.r_[o['f'][a_],F_[b_],o['f'][c_]]; C=np.concatenate([o['c'][a_],C[b_],o['c'][c_]]); Ms=np.concatenate([o['m'][a_],Ms[b_],o['m'][c_]])          # KEEP=a TILL=b: only knots between a and b are replaced
    np.savez(GR,f=F_,c=C,m=Ms); print('saved',GR)
def flist(s): return list(range(*[int(x)+(k==1) for k,x in enumerate(s.split(':'))])) if ':' in s else [int(x) for x in s.split(',')]
def pref(p): return os.path.join(p,'') if os.path.isdir(p) else p
def par(fn,fr):
    nt=int(os.environ.get('NP','4')); pids=[]
    if nt<2 or len(fr)<2: return [fn(f) for f in fr]
    for k in range(min(nt,len(fr))):
        p=os.fork()
        if p==0:
            try: [fn(f) for f in fr[k::nt]]; os._exit(0)
            except BaseException as e: print('post3',e,flush=True); os._exit(1)
        pids.append(p)
    if any([os.waitpid(p,0)[1] for p in pids]): sys.exit('post3 failed')
if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='fit': fit(pref(a[1]),flist(a[2]))
    else:
        src,out,fr=pref(a[0]),a[1],flist(a[2]); os.makedirs(out,exist_ok=True); CV=dict(np.load(GR)) if os.path.exists(GR) and 'nograde' not in a else None; par(lambda f:process(f,src+'%04d.exr'%f,os.path.join(out,'%04d.png'%f),CV,'nograin' not in a),fr)
