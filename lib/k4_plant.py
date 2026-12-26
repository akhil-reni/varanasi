"""plants Kumbhakarna's standing foot. Everything is solved in the picture-true space of the old fit, then expressed in the space of the ground piece he stands on: origin = middle of the sole, ground z=0.
 unit transform (lib/kumbha4_unit.npz): world = F(f) + s(f)*local.  A: follows the clip.  B (kumbha4_unit_static.npz): F = HOLD, s = 1
 python3 lib/k4_plant.py  -> writes both transform files and prints speeds"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/lib')]
from k4_lift import *; from cam2 import CAM; from rigfix import align
HOLD=v(36.,544.,27.2); F0,F1=325,720; S_=4/3.; YAW=20.; SINK=.30
# clip: contact read from 7x enlargements, as correction in px (1280) to the old sole: sole = ground edge at the shin + 5 px
DY=[(325,-3),(345,-3),(372,-4),(400,-3),(440,0),(480,3),(530,3),(560,5),(585,8),(600,11),(620,14),(640,14.5),(660,13),(680,12),(700,8),(716,7),(720,7)]; DX=[(325,0),(360,-.5),(400,-1.5),(440,-2),(480,0),(530,0),(560,.5),(640,.5),(700,2),(720,1.5)]
HIP=[(325,0),(480,.1),(530,.5),(560,1.),(600,2.4),(640,4.),(660,3.),(680,1.),(690,.4),(715,1.),(720,1.)]          # how far the clip's crotch line lies below the old one, m: the hip may sink that much, no more
def smooth(a,s): r=int(4*s); k=np.exp(-.5*(np.arange(-r,r+1)/s)**2); k/=k.sum(); a=np.asarray(a,float); b=a.reshape(len(a),-1); return np.stack([np.convolve(np.pad(b[:,j],r,mode='reflect',reflect_type='odd'),k,'valid') for j in range(b.shape[1])],1).reshape(a.shape)
def geom():
    h=body(); J=h.J; fv=np.nonzero(h.W[:NB,[h.bi[n] for n in h.names if n.endswith('.L') and n.startswith(('foot','toe'))]].sum(1)>.5)[0]; V=h.V[fv]; lo=V[:,2].min(); so=V[V[:,2]<lo+.012]; mid=v((so[:,0].min()+so[:,0].max())/2,(so[:,1].min()+so[:,1].max())/2,lo); return dict(fv=fv,mid=mid,ank=J['l-ankle'],off=(J['l-ankle']-mid)*SC)
def target():
    """old sole path in pixels + correction, smooth; -> middle of the sole in the old space [F,3]"""
    Z=np.load(LIB+'kumbha2_pose.npz'); import kumbha_body as KB; hb=KB.body(); J=hb.J; g=geom(); fs=np.arange(F0,F1+1); lo=hb.V[:NB][hb.W[:NB,hb.bi['foot.L']]>.5][:,2].min(); W=Z['W'][:,hb.bi['foot.L']]; Rf=eul(0,YAW,0); an=np.einsum('fij,j->fi',W[:,:3,:3],J['l-ankle'])+W[:,:3,3]; m=an-(Rf@v(g['off'][0],g['off'][1],0))-v(0,0,(J['l-ankle'][2]-lo)*SC)
    dx=pchip([(a,(b,)) for a,b in DX],fs.astype(float))[:,0]; dy=pchip([(a,(b,)) for a,b in DY],fs.astype(float))[:,0]; px=np.array([P((f-1)/24,p) for f,p in zip(fs,m)]); px[:,0]+=dx/S_; px[:,1]+=dy/S_; px=smooth(px,7.); return fs,np.array([U((f-1)/24,x,y,1.)-CAM[f-1,:3] for f,(x,y,_) in zip(fs,px)]),px
def unit(fs,d,px):
    """d unit rays; the old depth keeps his size; -> sole middle in the old space, F, s"""
    C=CAM[fs-1,:3]; fw=np.array([axes((f-1)/24)[2] for f in fs]); L=px[:,2]/(d*fw).sum(1); Pm=C+d*L[:,None]; k=(HOLD[1]-C[:,1])/d[:,1]; return Pm,C+d*k[:,None],k/L
SPD={'root':1.,'pelvis.L':1.,'pelvis.R':1.,'spine05':.86,'spine04':.58,'spine03':.28,'spine02':.08}
def legR(Rside,t0,s0,t_,s_,xax): Rs=align(s0,np.cross(v(1,0,0),s0),s_,np.cross(xax,s_)); return align(t0,np.cross(v(1,0,0),t0),t_,np.cross(Rs@v(1,0,0),t_)),Rs
def setb(W,i,R,J,p,ax=None,k=1.):
    A=R*SC if ax is None else R@(np.eye(3)+(k-1)*np.outer(ax,ax))*SC; W[i][:3,:3]=A; W[i][:3,3]=p-A@J
KR=1.      # both legs keep the new length, the raised one is solved to the clip
def plant(M,Sr,c,pm,drop,down,only=False):
    """M of lift(); pm sole middle; drop: pelvis lowered against the chest (spine takes it), down: whole upper body and stone lowered. metres, old space -> W, stone centre, info"""
    h=body(); J=h.J; bi=h.bi; W=world(M); g=geom_(); l=np.linalg.norm; Rf=eul(0,YAW,0); at=lambda b,p:W[bi[b]][:3,:3]@p+W[bi[b]][:3,3]; hR0=at('upperleg01.R',J['r-upper-leg']).copy(); kR=hR0+(at('lowerleg01.R',J['r-knee'])-hR0)*KR; a1=at('foot.R',J['r-ankle']).copy(); aR=kR+(a1-at('lowerleg01.R',J['r-knee']))*KR; legs=('upperleg','lowerleg','foot','toe')
    for n in h.names: W[bi[n]][:3,3]-=v(0,0,down+drop*(1. if n.startswith(legs) else SPD.get(n,0.)))
    c=c-v(0,0,down); hp=at('upperleg01.L',J['l-upper-leg']); an=pm+Rf@g['off']-v(0,0,SINK); l1,l2=l(J['l-knee']-J['l-upper-leg'])*SC,l(J['l-ankle']-J['l-knee'])*SC; need=l(an-hp)/(l1+l2)
    if only: return hp,an,l1+l2
    fw=Rf@v(.45,-1,0); e,w=two_bone(hp,an,l1,l2,fw); t_,s_=nrm(e-hp),nrm(w-e); t0,s0=nrm(J['l-knee']-J['l-upper-leg']),nrm(J['l-ankle']-J['l-knee']); ax=nrm(an-hp); po=nrm(fw-ax*(fw@ax)); xax=nrm(np.cross(ax,po)); xax=xax if xax[0]>0 else -xax; Rt,Rs=legR('L',t0,s0,t_,s_,xax)
    for n in(1,2): setb(W,bi[f'upperleg0{n}.L'],Rt,J['l-upper-leg'],hp); setb(W,bi[f'lowerleg0{n}.L'],Rs,J['l-knee'],e)
    old=W[bi['foot.L']].copy(); setb(W,bi['foot.L'],Rf,J['l-ankle'],w); foot=W[bi['foot.L']]
    for n in h.names:
        if n.startswith('toe') and n.endswith('.L'): i=int(n[3]); hd=h.head0[n]; sp=(3-i)*2.6*RAD if '-1' in n else (3-i)*2.6*RAD; Rn=Rf@Rz(-sp*1.); W[bi[n]][:3,:3]=Rn*SC; W[bi[n]][:3,3]=(foot[:3,:3]@hd+foot[:3,3])-Rn@hd*SC if '-1' in n else W[bi[f'toe{i}-1.L']][:3,:3]@hd+W[bi[f'toe{i}-1.L']][:3,3]-Rn@hd*SC
    # raised leg: the foot keeps its place, the knee gives way to the lower hip
    hp2=at('upperleg01.R',J['r-upper-leg']); L1,L2=l(J['r-knee']-J['r-upper-leg'])*SC*KR,l(J['r-ankle']-J['r-knee'])*SC*KR; e2,w2=two_bone(hp2,aR,L1,L2,kR-(hR0+aR)/2); t1,s1=nrm(e2-hp2),nrm(w2-e2); T0,S0=nrm(J['r-knee']-J['r-upper-leg']),nrm(J['r-ankle']-J['r-knee']); xx=nrm(np.cross(t1,s1)); xo=W[bi['lowerleg01.R']][:3,0]; xx=xx if xx@xo>0 else -xx; RT,RS=legR('R',T0,S0,t1,s1,xx)
    dv=v(0,0,down+drop)*1.
    for n in(1,2): setb(W,bi[f'upperleg0{n}.R'],RT,J['r-upper-leg'],hp2,T0,KR); setb(W,bi[f'lowerleg0{n}.R'],RS,J['r-knee'],e2,S0,KR)
    for n in h.names:
        if n.endswith('.R') and n.startswith(('foot','toe')): W[bi[n]][:3,3]+=w2-a1+dv
    return W,c,dict(reach=need,knee=math.degrees(math.acos(np.clip(t_@s_,-1,1))),miss=l(w-an),footR=l(w2-aR))
_G=None
def geom_():
    global _G
    if _G is None: _G=geom()
    return _G
def lower(fs,X,Pm,goal=.988):
    """the hip sinks no further than the clip shows; what is then still missing is taken off the depth of the contact point. -> drop, up (lift of the contact), m"""
    al=pchip([(a,(b,)) for a,b in HIP],fs.astype(float))[:,0]; up=np.zeros(len(fs)); D=np.zeros(len(fs))
    for i,f in enumerate(fs):
        M,Sr,c,_=lift(X[i],f/24); hp,an,L=plant(M,Sr,c,Pm[i],0.,0.,only=True); q=hp-an; h_=math.sqrt(max((goal*L)**2-q[0]**2-q[1]**2,1.)); n=max(0.,q[2]-h_); D[i]=min(n,al[i]); up[i]=n-D[i]
    mx=lambda a:np.array([a[max(0,i-6):i+7].max() for i in range(len(a))]); drop=np.minimum(smooth(mx(D),7.),al+.3); up=smooth(mx(up),9.); return drop,up
def write():
    import k4_bake as KB
    fs,d,px=target(); Pm,F,s=unit(fs,d,px); X=KB.params()[1]; drop,up=lower(fs,X,Pm); px=px.copy()
    q=np.array([P((f-1)/24,p+v(0,0,u)) for f,p,u in zip(fs,Pm,up)]); px[:,:2]=smooth(q[:,:2],5.); d=np.array([U((f-1)/24,x,y,1.)-CAM[f-1,:3] for f,(x,y,_) in zip(fs,px)]); Pm,F,s=unit(fs,d,px); np.savez(LIB+'kumbha4_lower.npz',drop=drop,up=up); np.savez(LIB+'kumbha4_unit.npz',frames=fs,F=F,s=s,HOLD=HOLD); np.savez(LIB+'kumbha4_unit_static.npz',frames=fs,F=np.repeat(HOLD[None],len(fs),0),s=np.ones(len(fs)),HOLD=HOLD); return fs,Pm,F,s
def locked():
    """the proven foothold of the frozen version: same unit transform, same contact point on every ray. -> fs, Pm, F, s"""
    z=np.load(LIB+'kumbha3_unit.npz'); fs=z['frames']; C=CAM[fs-1,:3]; return fs,C+(z['F']-C)/z['s'][:,None],z['F'],z['s']
if __name__=='__main__':
    np.set_printoptions(precision=2,suppress=True,linewidth=200); fs,Pm,F,s=write(); v1=np.diff(F,axis=0); a1=np.diff(F,2,axis=0)
    for f in(335,345,360,372,386,400,420,440,480,520,560,600,640,680,700,716,720): i=f-F0; j=min(i,len(v1)-1); print(f,'F',F[i],'s %.3f'%s[i],'speed m/frame',v1[j],'growth per frame in percent',round(float(100*(s[min(i+1,len(s)-1)]/s[i]-1)),3))
    print('largest speed %.2f at %d, acceleration %.3f at %d, change of acceleration %.4f'%(np.linalg.norm(v1,axis=1).max(),fs[np.linalg.norm(v1,axis=1).argmax()],np.linalg.norm(a1,axis=1).max(),fs[1+np.linalg.norm(a1,axis=1).argmax()],np.linalg.norm(np.diff(F,3,axis=0),axis=1).max()))
