"""Skin relief of the bare face in cylinder coordinates (azimuth, height) of the canonical 'hanuman' head -> lib/vhead_relief.png (16 bit RGB: R relief, G age wrinkles, B colour variation).
Heights: value .5 = 0, full scale +-1.2 mm. python3 lib/vhead_relief.py"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/lib')]
import numpy as np, math
from numba import njit,prange
from scipy.ndimage import gaussian_filter
PH=78.; Z0,Z1=-118.,48.; FC=-25.; W,H=3072,2600; AMP=1.2
def build():
    import vhead_sdf as Q; P=Q.params('hanuman'); ph=np.radians(np.linspace(-PH,PH,313)); z=np.linspace(Z0,Z1,333); A,B=np.meshgrid(ph,z); p=Q.cyl(A.ravel(),B.ravel(),P); r=np.hypot(p[:,0],p[:,1]-FC).reshape(A.shape); u=np.linspace(-PH,PH,W); zz=np.linspace(Z0,Z1,H); from scipy.interpolate import RegularGridInterpolator as RI
    G=np.stack(np.meshgrid(zz,np.radians(u),indexing='ij'),-1); R=RI((z,ph),r)(G); X=R*np.sin(G[:,:,1]); F=FC+R*np.cos(G[:,:,1]); Z=G[:,:,0]; S=(R*G[:,:,1]).astype(np.float32); Z=Z.astype(np.float32)   # S: arc length
    rs=np.random.RandomState(3)
    def nz(s): a=gaussian_filter(rs.normal(size=(H,W)).astype(np.float32),s,mode='wrap'); return a/a.std()
    wob=nz(26)*.5; wob2=nz(26)*.5; brk=np.clip(.72+.34*nz(34),.15,1.2)
    def surf(x,z): p=Q.front(x,z,P); a=np.arctan2(x,p-FC); return np.hypot(x,p-FC)*a
    def line(D,pts,w,d,sym=True,taper=.25,raised=.35):
        from scipy.interpolate import CubicSpline
        q=np.array(pts,float); t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; t/=t[-1]; c=CubicSpline(t,q)(np.linspace(0,1,60)); s=surf(c[:,0],c[:,1]); tt=np.linspace(0,1,60); e=np.clip(np.minimum(tt,1-tt)/taper,0,1)**.7
        for sg in((1,-1) if sym else (1,)): _line(D,S+wob,Z+wob2,brk,s*sg,c[:,1],e,w,d,raised)
    R1=np.zeros((H,W),np.float32); AG=np.zeros((H,W),np.float32)
    # soft fold from the nose wing round the muzzle, with finer companions
    line(R1,[(19,-29),(28,-36),(35,-47),(40,-60),(42,-73)],2.6,.13); line(R1,[(23,-25),(33,-33),(41,-46),(46,-60),(47,-74)],2.0,.05); line(AG,[(23,-25),(33,-33),(41,-46),(46,-60),(47,-74)],2.3,.38); line(AG,[(28,-23),(39,-31),(47,-45),(52,-60)],1.9,.28)
    for k in range(6): x=11+k*2.2; line(R1,[(x-1.5,-8-k*1.6),(x+3.,-13-k*1.9),(x+5.,-20-k*2.1)],.7,.15); line(AG,[(x-1.5,-7-k*1.6),(x+3.5,-13-k*1.9),(x+7.,-21-k*2.1)],1.1,.20)
    # under the eyes, crow's feet
    for k in range(4): d=k*2.7; line(R1,[(15-.4*k,-8.5-d*.7),(24,-12.-d),(34,-12.6-d),(44,-9.5-d*.8)],.75,.17-.02*k); line(AG,[(14,-9.5-d*.7),(24,-13.2-d),(34,-13.8-d),(46,-10.-d*.8)],.95,.45)
    for a in(-24,-8,8,24): c,s=math.cos(math.radians(a)),math.sin(math.radians(a)); line(R1,[(50,1+s*2),(54,1+s*6),(58,1+s*11)],.65,.12); line(AG,[(49.5,1+s*2),(54,1+s*7),(59,1+s*13)],.85,.45)
    # forehead and frown
    for k in range(4): z=21+k*5.2; line(R1,[(-40+2*k,z-3),(-20,z+1.2),(0,z-.3),(20,z+1.2),(40-2*k,z-3)],.95,.13,False); line(AG,[(-42+2*k,z-3),(-20,z+1.4),(0,z-.5),(20,z+1.4),(42-2*k,z-3)],1.3,.62,False)
    line(R1,[(4.6,6),(4.2,12),(5.4,19)],1.,.26); line(AG,[(5.4,4),(4.8,12),(6.4,21)],1.2,.55); line(R1,[(0,-44),(0,-52),(0,-62)],1.6,.20,False)
    for k in range(5): line(R1,[(-12+k,4.-k*2.6),(0,3.-k*2.9),(12-k,4.-k*2.6)],.7,.10,False); line(AG,[(-13+k,4.-k*2.6),(0,2.8-k*2.9),(13-k,4.-k*2.6)],.9,.35,False)
    # chin and below the lip
    line(R1,[(-20,-87.5),(0,-89.5),(20,-87.5)],1.6,.20,False); [line(AG,[(24+k*4,-70-k),(27+k*4,-80-k),(25+k*3,-92)],1.1,.45) for k in range(4)]
    # lips: fine vertical lines near the mouth line; whisker pits in rows on the upper lip; pores
    ml=-69.8+P['smile']*np.clip(np.abs(X)/33.,0,1.1)**2; lip=np.exp(-((Z-ml)/4.2)**2)*np.clip((38-np.abs(X))/5,0,1); st=gaussian_filter(rs.normal(size=(H,W)).astype(np.float32),(60,3.2),mode='wrap'); st/=st.std(); R1+=lip*(-.12*np.abs(st)+.06)
    for i in range(6):
        for k in range(12):
            for sg in(1,-1): x=8+k*2.5+1.2*(i%2)+rs.normal()*.6; z=-49-i*2.9+.006*x*x+rs.normal()*.6; s=surf(np.array([x]),np.array([z]))[0]*sg; _dot(R1,S,Z,s,z,.48,-.085,.05)
    pore=nz(3.2); cell=gaussian_filter(np.clip(-pore-.8,0,3),1.); big=nz(14); R1+=-.055*cell+.022*nz(7)+.018*big
    var=np.clip(.5+.16*nz(60)+.10*nz(20)+.06*nz(6),0,1); lim=lambda a:np.clip(.5+a/(2*AMP),0,1); O=np.stack([lim(R1),lim(AG),var],-1)[::-1]; return O
@njit(parallel=True,cache=True)
def _line(D,S,Z,B,ps,pz,e,w,d,rz):
    x0,x1=ps.min()-w*7,ps.max()+w*7; z0,z1=pz.min()-w*7,pz.max()+w*7
    for i in prange(D.shape[0]):
        for j in range(D.shape[1]):
            s,z=S[i,j],Z[i,j]
            if s<x0 or s>x1 or z<z0 or z>z1: continue
            b=1e9; k=0
            for m in range(len(ps)):
                q=(s-ps[m])**2+(z-pz[m])**2
                if q<b: b=q; k=m
            t=np.sqrt(b)/w; D[i,j]+=d*e[k]*B[i,j]*(-np.exp(-t*t)+rz*np.exp(-((t-2.1)/1.1)**2))
@njit(cache=True)
def _dot(D,S,Z,s,z,w,d,rz):
    for i in range(D.shape[0]):
        if abs(Z[i,0]-z)>w*5: continue
        for j in range(D.shape[1]):
            t=((S[i,j]-s)**2+(Z[i,j]-z)**2)**.5/w
            if t<5: D[i,j]+=d*np.exp(-t*t)-0*rz+rz*np.exp(-((t-2.)/1.)**2)
def write(O,fn):
    import struct,zlib
    a=(np.clip(O,0,1)*65535+.5).astype('>u2'); h,w,_=a.shape; raw=b''.join(b'\0'+a[i].tobytes() for i in range(h)); ch=lambda t,d:struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d)); open(fn,'wb').write(b'\x89PNG\r\n\x1a\n'+ch(b'IHDR',struct.pack('>IIBBBBB',w,h,16,2,0,0,0))+ch(b'IDAT',zlib.compress(raw,6))+ch(b'IEND',b''))
if __name__=='__main__':
    O=build(); fn=(LANKA+'/lib/vhead_relief'); write(O,fn+'.png'); np.save(fn+'.npy',((O[::2,::2,:2]-.5)*2*AMP).astype(np.float16)); print(O.shape)
    if len(sys.argv)>1: from PIL import Image; Image.fromarray((np.clip((O[::3,::3]-.5)*3+.5,0,1)*255).astype(np.uint8)).save(sys.argv[1])
