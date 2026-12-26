"""Hanuman's own MakeHuman target set (numpy only)."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/v3')]
import mh
from mh import *
from cam2 import *
o,Rr,F,Up=axes(8); Rr=nrm(Rr); F=nrm(v(F[0],F[1],0)); UPV=v(0,0,1)
D=lambda r,u,f:nrm(Rr*r+UPV*u+F*f)
yaw0=math.degrees(math.atan2(Rr[0],-Rr[1])); face=lambda r,f:(lambda d:math.degrees(math.atan2(d[0],-d[1])))(D(r,0,f))
N=['pos','Rp','Rc','Rh','clL','clR','uL','fL','uR','fR','tL','sL','tR','sR']; DM=[3,3,3,3,2,2,3,3,3,3,3,3,3,3]; OFF=np.cumsum([0]+DM); NP=OFF[-1]
yp=face(.86,-.5); yc=face(.62,-.80); yh=face(1.,-.12)
def topose(x,f=185,SC=67.7):
    """x: fitted vector at 1-based frame f -> mh pose dict (human units). Hands, feet and toes are keyed here."""
    q={n:x[OFF[i]:OFF[i+1]] for i,n in enumerate(N)}; k=lambda *kv:pchip([(a,b) for a,b in kv],np.array([float(f)]))[0]; t=(f-1)/24
    br=math.sin(2*math.pi*t/5.2); sw=math.sin(2*math.pi*t/9.+1.)
    p=dict(pos=q['pos']*10/SC,Rp=eul(*(q['Rp']*20)),Rc=eul(*(q['Rc']*20+[-1.2*br,.8*sw,0])),Rh=eul(*(q['Rh']*20+[1.*br,2.5*sw-1.,0])),clavL=(q['clL'][0]*20+1.5*br,max(2.2,q['clL'][1]*20+1.2)),clavR=(q['clR'][0]*20+1.5*br,0.))
    fL=nrm(q['fL']); hd=nrm(k((90,D(.95,.0,-.25)),(120,D(.93,.20,-.25)),(150,D(.90,.24,-.28)),(185,D(.66,.72,-.2)),(222,D(.52,.84,-.15)),(270,D(.60,.78,.10)),(300,D(.74,.66,.1))))
    pn=nrm(k((90,D(-.05,.75,-.65)),(120,D(-.1,.7,-.7)),(150,D(-.3,.55,-.8)),(185,D(-.62,.42,-.66)),(222,D(-.72,.45,-.52)),(270,D(-.75,.55,-.35)),(300,D(-.62,.75,-.3))))
    cu=k((100,(.85,.98,1.,1.,1.)),(130,(.82,.99,1.,1.,1.)),(150,(.74,.96,.99,1.,1.)),(185,(.22,.58,.62,.66,.70)),(222,(.05,.24,.30,.36,.42)),(270,(.05,.12,.17,.24,.30)),(300,(.04,.10,.16,.24,.32)))
    p['armL']=(q['uL'],fL,hd,pn,list(cu),float(k((130,(0.,)),(185,(.7,)),(222,(1.1,)),(300,(1.2,)))[0]))
    fR=nrm(q['fR']); hR=nrm(fR*.45+D(-.85,-.22,-.35)); p['armR']=(q['uR'],fR,hR,nrm(np.cross(UPV,hR)),[.72,.86,.88,.90,.92],0)      # fist around the trunk, thumb up
    p['legL']=(q['tL'],q['sL'],eul(74,yp,0),-4); p['legR']=(q['tR'],q['sR'],eul(68,yp-66,0),8); return p
_X=None
def pose(f,SC=67.7):
    global _X
    if _X is None:
        d=np.load((LANKA+'/lib/hanuman_pose.npz')); K,X=d['K'],d['X']; _X=gsmooth(pchip(list(zip(K,X)),np.arange(1,721.)),.25)
    return topose(_X[int(f)-1],f,SC)
NOD=gsmooth(pchip([(1,(9.,0,2.)),(150,(10.,.2,3.3)),(185,(11.,.7,4.2)),(222,(6.,1.,3.0)),(270,(6.,.8,2.6)),(300,(6.,.8,2.6))],np.arange(1,721.)),.3)    # head pitch (deg), metres right, metres up: from lib/hanuman_profile.py
HS=None
OFFS=dict(R=(-3.0,-.2,0),L=(1.5,.3,0))
def spread(h,M,SC):
    """joint spacing the clip needs beyond the rig's: rear leg set out from the pelvis, forward shoulder set out from the chest (metres in screen axes)"""
    a=(Rr*OFFS['R'][0]+UPV*OFFS['R'][1])/SC; b=(Rr*OFFS['L'][0]+UPV*OFFS['L'][1])/SC
    for i,n in enumerate(h.names):
        if n.endswith('.R') and n.startswith(('upperleg','lowerleg','foot','toe')): M[i][:3,3]+=a
        elif n=='pelvis.R': M[i][:3,3]+=a*.6
        elif n.endswith('.L') and n.startswith(('upperarm','lowerarm','wrist','finger','metacarpal')): M[i][:3,3]+=b
        elif n=='shoulder01.L': M[i][:3,3]+=b*.7
        elif n=='clavicle.L': M[i][:3,3]+=b*.3
    return M
_RG={}
def rig(h):
    """shared joint fix (v3/rigfix.py): built once per human after all sculpting"""
    if id(h) not in _RG: import rigfix_v11; _RG[id(h)]=rigfix_v11.Rig(h)
    return _RG[id(h)]
def posed(h,f,SC=None,M0=None):
    """skin matrices at 1-based frame f, with the head set where the clip has it"""
    global HS
    SC=SC or 110/h.H; M=spread(h,(M0.copy() if M0 is not None else rig(h).pose(pose(f,SC))[0]),SC)
    if HS is None:
        try: d=np.load((LANKA+'/lib/hanuman_headset.npz')); HS=gsmooth(pchip(list(zip(d['K'],d['D'])),np.arange(1,721.)),.3)
        except FileNotFoundError: HS=np.zeros((720,3))
    d=(HS[int(f)-1]+NOD[int(f)-1,1]*axes((f-1)/24)[1]+NOD[int(f)-1,2]*UPV)/SC; a=math.radians(NOD[int(f)-1,0]); i0=h.bi['head']; R0=M[i0][:3,:3].copy(); p0=h.at(M,'neck03',h.head0['head']); turn=lambda k:R0@Rx(a*k)@R0.T
    for i,n in enumerate(h.names):
        k=dict(neck01=.50,neck02=.72,neck03=.90,spine01=.18).get(n) or (.22 if n.startswith('clavicle') else .14 if n.startswith('shoulder01') else 0); hd=n in('head','jaw') or n.startswith(('eye','tongue','levator','oculi','oris','orbic','risor','special','tempor'))
        if k or hd:
            q=turn(1. if hd else (k*k*.6 if n.startswith('neck') else 0.)); M[i][:3,3]=q@(M[i][:3,3]-p0)+p0+d*(k or 1.); M[i][:3,:3]=q@M[i][:3,:3]
    return M
def human():
    t={CAUC:1.,T_+'maxmuscle-averageweight':.75,T_+'maxmuscle-maxweight':.25,P_+'maxmuscle-averageweight-idealproportions':.9,'torso/torso-vshape-incr':.5,'torso/torso-muscle-dorsi-incr':.35,'torso/torso-muscle-pectoral-incr':.6,'*arms/?-upperarm-shoulder-muscle-incr':.8,'*arms/?-upperarm-muscle-incr':.6,'*arms/?-lowerarm-muscle-incr':.8,'*legs/?-upperleg-muscle-incr':.8,'*legs/?-lowerleg-muscle-incr':.5,'stomach/stomach-tone-incr':.45,'neck/neck-scale-horiz-incr':1.,'neck/neck-scale-depth-incr':1.,'neck/neck-scale-vert-decr':.6,'*hands/?-hand-scale-incr':.1,'*feet/?-foot-scale-incr':.3,'nose/nose-width2-incr':.8,'nose/nose-flaring-incr':.6,'nose/nose-scale-vert-decr':.6,'nose/nose-greek-decr':.7,'mouth/mouth-scale-horiz-incr':.5,'chin/chin-width-incr':.6,'chin/chin-prominent-incr':.3,'mouth/mouth-philtrum-volume-incr':.6,'head/head-square':.4}
    return Human(t,shape,amp=.35)
TUNE=dict(hip=.24,thigh=.10,calf=.20)
def shape(V,s):
    """proportions the clip needs: larger head, heavier knees, forearms and ankles"""
    import vhead_v2 as vhead; V=vhead.sculpt('hanuman',scale=1.17,neck=1.15)(V,s); J=s.J
    # trapezius: a wide slope from the skull base to the shoulders, thick short neck
    n0=J['neck']; ax_=np.abs(V[:,0]); top_=(V[:,2]>n0[2]-.10)&(ax_<.20); V=V.copy()
    for cx,cy,cz,rx,ry,rz,dz,dx_ in((.060,.035,-.015,.048,.060,.062,.056,.004),(.105,.030,-.030,.050,.055,.050,.028,0.),(.035,.045,.045,.034,.045,.060,.014,.024)): w=np.exp(-(((ax_-cx)/rx)**2+((V[:,1]-n0[1]-cy)/ry)**2+((V[:,2]-n0[2]-cz)/rz)**2))*top_; V[:,2]+=w*dz; V[:,0]+=np.sign(V[:,0])*w*dx_
    w=sm(n0[2]-.045,n0[2]+.01,V[:,2])*sm(n0[2]+.105,n0[2]+.045,V[:,2]+.45*(V[:,1]-n0[1]))*(ax_<.12); c_=n0+v(0,.012,0); V[:,0]+=(V[:,0]-c_[0])*.16*w; V[:,1]+=(V[:,1]-c_[1])*.13*w
    # broad hips and seat: both legs move out with their joints
    dx=TUNE['hip']*J['l-upper-leg'][0]; zc=J['pelvis'][2]; w=sm(zc+.13,zc-.02,V[:,2])*np.where(np.abs(V[:,0])>.36*0+.40,0,1)*sm(0,.05,np.abs(V[:,0])); arm=(np.linalg.norm(V-J['l-hand'],axis=1)<.36)|(np.linalg.norm(V-J['r-hand'],axis=1)<.36)|((np.abs(V[:,0])>.27)&(V[:,2]>zc-.05)); w=np.where(arm,0,w); V[:,0]+=np.sign(V[:,0])*w*dx
    for q,sg in(('l',1),('r',-1)):
        for k in J:
            if k.startswith(q+'-') and k[2:].startswith(('upper-leg','knee','ankle','foot','toe')): J[k]=J[k]+v(sg*dx,0,0)
    g_=np.exp(-((V[:,2]-zc+.03)/.09)**2)*sm(.0,.06,V[:,1])*(np.abs(V[:,0])<.26); V[:,1]+=.10*g_*V[:,1]
    z0=J['pelvis'][2]; w=sm(z0+.02,z0+.09,V[:,2])*sm(z0+.27,z0+.16,V[:,2])*(np.abs(V[:,0])<.22); V[:,0]*=1+.06*w; V[:,1]*=1+.06*w     # heavier waist
    for q,sg in(('l',1),('r',-1)):                  # big hands, thick fingers
        wr=J[q+'-hand']; d=nrm(wr-J[q+'-elbow']); near=(np.linalg.norm(V-wr,axis=1)<.33)&(np.sign(V[:,0])==sg); w=sm(-.03,.03,(V-wr)@d)*near
        X=V.copy()
        fb=np.full(len(V),9.); fv=np.zeros_like(V)
        for i in range(1,6):
            for j in range(1,4):
                A,B=J[f'{q}-finger-{i}-{j}'],J[f'{q}-finger-{i}-{j+1}']; e_=B-A; t=np.clip((V-A)@e_/(e_@e_),0,1); r=V-A-t[:,None]*e_; dn=np.linalg.norm(r,axis=1); k=dn<fb; fb=np.where(k,dn,fb); fv[k]=r[k]
        V=V+fv*(.24*sm(.030,.016,fb)*near)[:,None]; V=V+(V-wr)*(w*-.06)[:,None]
        for k in J:
            if k.startswith(q+'-finger') or k in(q+'-hand-2',q+'-hand-3'): J[k]=J[k]+(J[k]-wr)*-.06
    for q in 'lr':
        for a,b,t0,t1,g in(('upper-leg','knee',.62,1.3,.14),('upper-leg','knee',.10,1.,TUNE['thigh']),('elbow','hand',.05,.95,.13),('shoulder','elbow',.10,1.,.16),('knee','ankle',.0,.55,TUNE['calf']),('knee','ankle',.75,1.0,.12)):
            A,B=J[q+'-'+a],J[q+'-'+b]; d=B-A; L=d@d; t=(V-A)@d/L; r=V-A-t[:,None]*d; near=np.linalg.norm(r,axis=1)<.17; k=sm(t0-.12,t0+.12,t)*sm(t1+.12,t1-.12,t)*near*(np.sign(V[:,0])==np.sign(A[0])); V=V+r*(k*g)[:,None]
    E=s.E; n=BODY.max()+1; m=np.zeros(n)                                             # no steps where the hand, forearm and thigh edits meet
    for q in 'lr':
        for k,r_ in(('hand',.040),('knee',.075)): m=np.maximum(m,np.exp(-(np.linalg.norm(V[:n]-J[q+'-'+k],axis=1)/r_)**4)*(.9 if k=='hand' else .45))
    for _ in range(9): V[:n]=V[:n]+m[:,None]*(lap(V[:n],E,1,1.)-V[:n])*.5
    return V
def catmull(F,n):
    """sparse Catmull-Clark matrix for quads (tris repeat their last index) -> S, new quads"""
    from scipy.sparse import coo_matrix,vstack,diags
    E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]]]); fid=np.tile(np.arange(len(F)),4); ok=E[:,0]!=E[:,1]; key=np.sort(E,1); K=key[:,0].astype(np.int64)*n+key[:,1]; K[~ok]=-1; u,inv=np.unique(K,return_inverse=True)
    if u[0]==-1: u=u[1:]; inv=inv-1
    m=len(u); a,b=u//n,u%n; tri=F[:,2]==F[:,3]; fv=np.where(tri,3,4)
    rf=np.repeat(np.arange(len(F)),4); cf=F.ravel(); wf=np.repeat(1/fv,4); wf=np.where(np.tile([0,0,0,1],len(F)).astype(bool)&np.repeat(tri,4),0,wf); SF=coo_matrix((wf,(rf,cf)),(len(F),n)).tocsr()
    nf=np.bincount(inv[ok],minlength=m); mid=coo_matrix((np.full(2*m,.5),(np.r_[np.arange(m)]*1 if 0 else np.r_[np.arange(m),np.arange(m)],np.r_[a,b])),(m,n)).tocsr(); EF=coo_matrix((np.ones(ok.sum()),(inv[ok],fid[ok])),(m,len(F))).tocsr(); bd=nf<2
    SE=diags(np.where(bd,1.,.5))@mid+diags(np.where(bd,0,.5/np.maximum(nf,1)))@EF@SF
    VF=coo_matrix((np.where(wf>0,1.,0),(cf,rf)),(n,len(F))).tocsr(); val=np.asarray(VF.sum(1)).ravel(); VE=coo_matrix((np.ones(2*m),(np.r_[a,b],np.r_[np.arange(m),np.arange(m)])),(n,m)).tocsr(); ne=np.asarray(VE.sum(1)).ravel(); bv=np.bincount(np.r_[a[bd],b[bd]],minlength=n)>0; VB=coo_matrix((np.ones(2*bd.sum()),(np.r_[a[bd],b[bd]],np.r_[np.nonzero(bd)[0],np.nonzero(bd)[0]])),(n,m)).tocsr(); iv=1/np.maximum(ne,1)
    I=diags(np.ones(n)); SV=diags((~bv)*iv/np.maximum(val,1))@VF@SF+diags((~bv)*2*iv/np.maximum(ne,1))@VE@mid+diags(np.where(bv,.5,np.maximum(ne-3,0)*iv+(ne==0)))@I+diags(bv*.25)@VB@mid
    N_=[]; e=inv.reshape(4,-1)
    for i in range(4):
        g=~((i==2)&tri)&~((i==3)&tri); q=np.stack([F[:,i],n+e[i],n+m+np.arange(len(F)),n+e[(i-1)%4]],1)
        if i==3: q=q[~tri]
        elif i==0: q=np.where(tri[:,None],np.stack([F[:,0],n+e[0],n+m+np.arange(len(F)),n+e[3]],1),q)
        elif i==2: q=np.where(tri[:,None],np.stack([F[:,2],n+e[3],n+m+np.arange(len(F)),n+e[1]],1),q)
        N_.append(q)
    return vstack([SV,SE,SF]).tocsr(),np.concatenate(N_)
def quat(R):
    w=np.sqrt(np.maximum(0,1+R[:,0,0]+R[:,1,1]+R[:,2,2]))/2; x=np.sqrt(np.maximum(0,1+R[:,0,0]-R[:,1,1]-R[:,2,2]))/2; y=np.sqrt(np.maximum(0,1-R[:,0,0]+R[:,1,1]-R[:,2,2]))/2; z=np.sqrt(np.maximum(0,1-R[:,0,0]-R[:,1,1]+R[:,2,2]))/2
    x=np.copysign(x,R[:,2,1]-R[:,1,2]); y=np.copysign(y,R[:,0,2]-R[:,2,0]); z=np.copysign(z,R[:,1,0]-R[:,0,1]); return np.stack([w,x,y,z],1)
def qm(a,b): w,x,y,z=a.T; W,X,Y,Z=b.T; return np.stack([w*W-x*X-y*Y-z*Z,w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W],1)
def weights(h):
    """smoother skin weights than the rig's: wide falloff at shoulders, hips, elbows and knees, untouched on hands, feet and head"""
    W=h.W.astype(float).copy(); n=BODY.max()+1; E=h.E; J=h.J; V=h.V; m=np.zeros(len(V))
    for q in 'lr':
        for j,r in(('shoulder',.20),('upper-leg',.24),('elbow',.13),('knee',.20),('hand',.06)): m=np.maximum(m,np.exp(-(np.linalg.norm(V-J[q+'-'+j],axis=1)/r)**4))
    Ws=W[:n].copy(); deg=np.bincount(E.ravel(),minlength=n)[:,None]
    from scipy.sparse import coo_matrix
    A=coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(n,n)).tocsr()
    for _ in range(7): Ws=Ws+.5*m[:n,None]*(A@Ws/deg-Ws)
    W[:n]=Ws; return W/W.sum(1,keepdims=True)
def skin(M,V,W,k=.80):
    """blend of dual-quaternion and linear skinning: joints keep their volume"""
    A=np.einsum('vb,bij->vij',W,M[:,:3]); L=np.einsum('vij,vj->vi',A[:,:,:3],V)+A[:,:,3]; q=quat(M[:,:3,:3]); q*=np.where((q@q[0])<0,-1,1)[:,None]; d=.5*qm(np.concatenate([0*M[:,:1,3],M[:,:3,3]],1),q)
    pv=q[W.argmax(1)]; sg=np.where(pv@q.T<0,-1,1)*W; r=sg@q; e=sg@d; l=np.linalg.norm(r,axis=1,keepdims=True); r/=l; e/=l; cj=r*[1,-1,-1,-1]; t=2*qm(e,cj)[:,1:]; x=np.concatenate([0*V[:,:1],V],1); D_=qm(qm(r,x),cj)[:,1:]+t; return L*(1-k)+D_*k

class Mush:
    """smooths the skinned surface near the big joints and puts the rest-pose relief back along the new normals"""
    def __init__(m,V,F,h,it=26):
        from scipy.sparse import coo_matrix
        n=len(V); E=edgesof(F); A=coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(n,n)).tocsr(); m.A=A.multiply(1/np.maximum(np.asarray(A.sum(1)),1)).tocsr(); w=np.zeros(n)
        for q in 'lr':
            for j,r in(('shoulder',.17),('upper-leg',.19),('elbow',.10),('knee',.15),('hand',.05),('ankle',.05)): w=np.maximum(w,np.exp(-(np.linalg.norm(V-h.J[q+'-'+j],axis=1)/r)**4))
        m.w=w[:,None]; m.F=F; m.it=it; S=m.sm(V); m.d=((V-S)*normals(S,F)).sum(1,keepdims=True)
    def sm(m,V):
        for _ in range(m.it): V=V+m.w*.7*(m.A@V-V)
        return V
    def __call__(m,V): S=m.sm(V); return S+normals(S,m.F)*m.d*m.w+(V-V)*0
