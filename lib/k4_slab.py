"""the stone: signed distance (metres, slab space: X long axis, Z thickness) as a function, so hands can be solved against it.  mesh: <blender python3.13> lib/k4_slab.py"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/')+a for a in('lib','v3','v2','src')]
import numpy as np; from core import v,nrm
import os; LIB=os.environ.get('KUMBHA_DATA',(LANKA+'/lib/'))      # own data folder for trial runs
SLX,SLZ=64.5,20.5; DEP=(41.,25.); HY={'L':-1.,'R':-1.}      # HY: where along the depth each hand holds
BN={'L':nrm(v(.74,0,-.68)),'R':nrm(v(-.74,0,-.68))}; BP={'L':v(29.05,0,-6.7),'R':v(-29.05,0,-6.7)}                    # broken lower corners: plane normal and a point on it
SKIP=(7,13)          # breaks that cut a notch into the upper edge
def nz(P,f,seed,o=3):
    X,Y,Z=P; r=np.random.RandomState(seed); out=np.zeros(X.shape,np.float32); a=1.
    for k in range(o):
        for j in range(2): d=nrm(r.normal(size=3))*f*6.283; e=nrm(r.normal(size=3))*f*5.; out+=a*.5*np.sin(X*d[0]+Y*d[1]+Z*d[2]+r.uniform(0,6.28)+1.6*np.sin(X*e[0]+Y*e[1]+Z*e[2]+r.uniform(0,6.28)))
        a*=.5; f*=2.1
    return out
def sdf(X,Y,Z,fine=True):
    P=(X,Y,Z); rs=np.random.RandomState(8); big=nz(P,.035,1,3); hy=2.+(DEP[0]+DEP[1])/4-(DEP[0]-DEP[1])/2*X/SLX
    D=np.maximum(np.maximum(np.abs(X+.6*big)-SLX/2,np.abs(Y+.8*big)-hy),np.where(Z>0,Z-1.8*(1-(X/32.2)**2),-Z+1.2*np.clip(1-(X/25.)**2,0,1)-.9*np.abs(nz(P,.05,12,3)))+.7*nz(P,.022,2,2)-SLZ/2-1.6)
    nzc=nz(P,.05,31,2)
    hand=np.exp(-((np.abs(X)-29.)/7.)**2)*np.exp(-((Y+1.)/12.)**2)*(Z<4)                       # leave the places of the hands to the grip below
    D=D+(1-hand)*(1.0*np.clip(nz(P,.055,41,2)+.10,0,1.)*np.clip(Z/8.,0,1)+(.9*np.abs(nz(P,.10,42,3))+.45*np.abs(nz(P,.22,43,2)))*np.clip(-Z/8.,0,1)+.6*np.abs(nz(P,.085,44,3))+2.0*np.clip((X-27.5)/4.,0,1)+1.0*np.clip((-X-29.)/3.,0,1))          # uneven skyline, ragged underside
    rb=np.random.RandomState(21)                                                               # large breaks: whole corners and pieces of the edges are gone
    for k in range(15):
        top=k%3!=2; sx=rb.choice([-1,1]); x0=rb.uniform(-1,1)*SLX/2; y0=rb.choice([-1,1])*rb.uniform(.3,1.)*(17. if x0<0 else 13.); p=v(x0,y0,(1 if top else -1)*SLZ/2) if k>4 else v(sx*SLX/2,y0,(1 if k%2 else -1)*SLZ/2*(1 if k%2 else .3)); nn=nrm(v(rb.normal(0,.55) if k>4 else sx*rb.uniform(.5,1.2),np.sign(y0)*rb.uniform(.1,1.),(1 if p[2]>0 else -1)*rb.uniform(.5,1.4))); dep=rb.uniform(.9,2.8); w=rb.uniform(4,10); c=p-nn*dep; rr=np.sqrt((X-p[0])**2+(Y-p[1])**2+(Z-p[2])**2); D=D if (k in SKIP) else np.maximum(D,(X-c[0])*nn[0]+(Y-c[1])*nn[1]+(Z-c[2])*nn[2]-np.clip(rr+2.*nzc-w,0,None)*.8-hand*9.)
    for k in range(64):
        a=rs.randint(3); s=rs.choice([-1,1],3); p=v(s[0]*SLX/2,0,s[2]*SLZ/2); p[1]=s[1]*(DEP[0]+DEP[1])/4*(1-.24*p[0]/32.2); q=rs.uniform(-1,1)
        if a==0: p[0]=q*SLX/2; p[1]=s[1]*((DEP[0]+DEP[1])/4-(DEP[0]-DEP[1])/2*p[0]/SLX); nn=v(rs.normal(0,.35),s[1],s[2]*rs.uniform(.35,2.2))
        elif a==1: p[1]*=q; nn=v(s[0],rs.normal(0,.35),s[2]*rs.uniform(.35,2.))
        else: p[2]*=q; nn=v(s[0],s[1]*rs.uniform(.4,2.),rs.normal(0,.35))
        nn=nrm(nn).astype(np.float32); dep=.25+2.6*rs.rand()**2.6; c=(p-nn*dep).astype(np.float32); w=3.+13.*rs.rand()**1.6; r2=np.sqrt((X-p[0])**2+(Y-p[1])**2+(Z-p[2])**2); pl=(X-c[0])*nn[0]+(Y-c[1])*nn[1]+(Z-c[2])*nn[2]; D=np.maximum(D,pl-np.clip(r2+2.2*nzc-w,0,None)*.75)
    for q,sg in(('L',1),('R',-1)):                                             # broken corners the palms press against, and a chipped ledge for the fingertips
        n,c=BN[q],BP[q]; y=Y-HY[q]; w=np.clip((np.abs(y+.5*nz(P,.09,20,2))-8.)/3.,0,None)**2; D=np.maximum(D,(X-c[0])*n[0]+(Z-c[2])*n[2]+.18*nz(P,.16,21,2)-w*3.)
        k=np.clip(1-.30*np.clip(np.abs(y-1.0+1.3*nz(P,.10,33,2))-7.0,0,None),.05,1.)*(1+.16*nz(P,.13,34,3)); y=y-1.3; lz=(1.5 if sg<0 else 1.2)-.06*y-.055*y*y-(.30 if sg<0 else .85)*np.clip(y-1.2,0,3.0)-(0 if sg<0 else .35)+.25*nz(P,.12,22,2); D=np.maximum(D,(1-np.sqrt(((X-32.45*sg)/(5.6*k))**2+((Z-lz)/(2.75*k))**2+1e-6))*2.75*k-3.*np.clip(np.abs(y-1.0)-8.4,0,None))
    fl=nz(P,.05,5,2); D=D+.55*np.clip(np.abs(nz(P,.045,3,2))-.35,0,1)
    if fine: D=D+.10*nz(P,.33,4,3)*np.clip(fl+.3,0,1)+.035*nz(P,1.1,7,2)
    return D
def at(p,fine=False): p=np.asarray(p,np.float32); return sdf(p[...,0],p[...,1],p[...,2],fine)
def grad(p,e=.15): return nrm(np.stack([at(p+np.eye(3)[k]*e)-at(p-np.eye(3)[k]*e) for k in range(3)],-1))
def bake(h_=.21,tag=''):
    import openvdb
    lo=v(-38,-25,-15.); n=np.ceil(np.array([76,50,30])/h_).astype(int); ax=[(lo[i]+h_*np.arange(n[i])).astype(np.float32) for i in range(3)]; D=np.empty(tuple(n),np.float32)
    for i in range(0,n[0],24): D[i:i+24]=sdf(*np.meshgrid(ax[0][i:i+24],ax[1],ax[2],indexing='ij'))
    g=openvdb.FloatGrid(1.); g.copyFromArray(np.clip(D,-1.,1.)); g.gridClass=openvdb.GridClass.LEVEL_SET; V,T3,Q=g.convertToPolygons(isovalue=0.,adaptivity=0.); np.savez_compressed(LIB+'kumbha4_slab%s.npz'%tag,V=(V*h_+lo).astype(np.float32),Q=Q[:,::-1]); print('slab',len(V))
if __name__=='__main__': bake(); bake(.34,'_lo')
