"""Beach, causeway, cliffs, golden city, palms, rocks, sea."""
import numpy as np, math
from core import *
def _h(ix,iy,s): 
    n=(ix.astype(np.int64)*374761393+iy.astype(np.int64)*668265263+s*1442695)&0x7fffffff; n=((n^(n>>13))*1274126177)&0x7fffffff; return ((n^(n>>16))&0xffff)/65535.
def noise(x,y,s=0):
    ix=np.floor(x);iy=np.floor(y);fx=x-ix;fy=y-iy;u=fx*fx*fx*(fx*(fx*6-15)+10);w=fy*fy*fy*(fy*(fy*6-15)+10); a=_h(ix,iy,s);b=_h(ix+1,iy,s);c=_h(ix,iy+1,s);d=_h(ix+1,iy+1,s); return (a+(b-a)*u+(c-a)*w+(a-b-c+d)*u*w)*2-1
def fbm(x,y,o=5,s=0,g=.5): return sum(noise(x*2**i,y*2**i,s+i*17)*g**i for i in range(o))
def ridged(x,y,o=5,s=0): return sum((1-np.abs(noise(x*2**i,y*2**i,s+i*31)))**2*.5**i for i in range(o))
def cliff_edge(y): return -205+22*np.sin(y/90.)+12*np.sin(y/37.+1)-.00035*(np.asarray(y)-40)**2*0
def height(x,y):
    z=ground(x,y); wet=np.exp(-((y+75)/60.)**2); z=z+.10*fbm(x/9.,y/5.,4,3)*(y<20)+.018*np.sin(y*3.1+2.2*noise(x/3.,y/4.,5))*np.clip((-62-y)/30,0,1)+.6*np.clip(fbm(x/45.,y/45.,3,9),0,1)*np.clip((-110-y)/60,0,1)
    n=fbm(x/60.,y/60.,5,21); r=ridged(x/40.,y/40.,6,40); d=cliff_edge(y)+16*n-x; H=(105+38*fbm(x/150.,y/150.,3,77)); c=sm(0,34,d+8*r)*.62+sm(38,85,d+14*r)*.38; z=z+c*(H+9*r-6)*np.where(d>-30,1,0)
    d2=(-400+26*fbm(x/70.,y/70.,4,60))-y; z=z+sm(0,60,d2+8*r)*(60+40*fbm(x/120.,y/120.,3,8)+8*r)
    d3=x-(420+40*fbm(x/80.,y/80.,4,90)); z=z+sm(0,90,d3+10*r)*(75+30*r)
    return z
def axis(lo,hi,c,n,p):
    u=np.linspace(-1,1,n); t=np.sign(u)*np.abs(u)**p; return np.where(t<0,c+t*(c-lo),c+t*(hi-c))
def grid(xs,ys,zf):
    X,Y=np.meshgrid(xs,ys,indexing='ij'); Z=zf(X,Y); V=np.stack([X,Y,Z],-1).reshape(-1,3); n,m=len(xs),len(ys); i=np.arange(n-1)[:,None]*m+np.arange(m-1); i=i.ravel(); return V,np.stack([i,i+m,i+m+1,i+1],1)
def terrain(c,q):
    n=int(420+900*q); V,Q=grid(axis(-900,900,-25,n,2.1),axis(-800,300,-105,n,1.9),height); return mk_mesh('terrain',V,Q,c)
def rockmesh(seed,res,box=False,amp=.18):
    """cube-sphere, noise displaced"""
    rs=np.random.RandomState(seed); u=np.linspace(-1,1,res); a,b=np.meshgrid(u,u,indexing='ij'); F=[];o=np.ones_like(a); faces=[]; i=(np.arange(res-1)[:,None]*res+np.arange(res-1)).ravel(); q=np.stack([i,i+res,i+res+1,i+1],1)
    for k in range(6):
        ax=k//2; s=1 if k%2 else -1; P=np.zeros(a.shape+(3,)); P[...,ax]=s; P[...,(ax+1)%3]=a*s; P[...,(ax+2)%3]=b; F.append(P.reshape(-1,3)); faces.append(q+k*res*res)
    V=np.concatenate(F); S=V/np.linalg.norm(V,axis=1,keepdims=True)
    if box: p=9.; V=V/((np.abs(V)**p).sum(1)**(1/p))[:,None]
    else: V=S*1.
    for k in range(5):
        fr=(1.1,2.3,4.7,9.5,19.)[k]; ph=rs.uniform(-50,50,6); d=(noise(V[:,0]*fr+ph[0],V[:,1]*fr+ph[1],seed)+noise(V[:,1]*fr+ph[2],V[:,2]*fr+ph[3],seed+1)+noise(V[:,2]*fr+ph[4],V[:,0]*fr+ph[5],seed+2))/2; V=V+S*(d*amp*.55**k)[:,None]
    return V,np.concatenate(faces)
def place(me,name,c,loc,rot=(0,0,0),sc=(1,1,1)):
    import bpy
    o=bpy.data.objects.new(name,me); o.location=loc; o.rotation_euler=rot; o.scale=sc; c.objects.link(o); return o
def causeway(c,q):
    rs=np.random.RandomState(7); hi=[];lo=[]; hid=coll('_lib')
    for i in range(9): 
        for L,res,tag in ((hi,int(14+80*q),'H'),(lo,int(8+10*q),'L')):
            V,F=rockmesh(100+i,res,True,.085); o=mk_mesh(f'stone{tag}{i}',V*.5,F,hid); L.append(o.data)
    y=-86.
    while y<300:
        near=abs(y-60)<26; row=rs.uniform(1.7,2.7); x=-6.2+rs.uniform(-.7,.5); cx=float(causeway_x(y))
        while x<5.9:
            w=rs.uniform(1.6,3.3); hh=rs.uniform(1.5,2.2); top=CAUSE_Z+rs.normal(0,.035)-(.25*rs.rand() if abs(x+w/2)>5 else 0)-.9*sm(-72,-86,y); me=(hi if near else lo)[rs.randint(9)]
            sx=1 if rs.rand()<.5 else -1; place(me,'cs',c,(cx+x+w/2,y+row/2,top-hh/2*.985),(rs.normal(0,.012),rs.normal(0,.012),rs.normal(0,.05)+(math.pi if sx<0 else 0)),(w*.985,row*.985,hh)); x+=w
        y+=row
    for i in range(int(420)):                                                  # rubble armour along both flanks
        yy=rs.uniform(-80,300); s=rs.choice([-1,1]); r=rs.uniform(.8,2.3); place(lo[rs.randint(9)],'cr',c,(float(causeway_x(yy))+s*(6.6+rs.uniform(0,2.6)),yy,rs.uniform(-.4,1.5)),tuple(rs.uniform(0,6.28,3)),(r*1.2,r,r*.9))
def rocks(c,q):
    rs=np.random.RandomState(3); L=[mk_mesh(f'rock{i}',*rockmesh(300+i,int(12+34*q),False,.30),coll('_lib')).data for i in range(8)]
    for i in range(900):
        x=rs.uniform(-190,330); y=-60-abs(rs.normal(0,70))+rs.uniform(-6,18); r=min(.12*(1/rs.rand())**.75,3.4); d=min(np.hypot(x-a,y-b) for a,b in CAMXY)
        if d<1.3+r*1.6 or abs(x-float(causeway_x(y)))<7: continue
        z=float(height(np.array([x]),np.array([y]))[0]); place(L[rs.randint(8)],'rk',c,(x,y,z-r*.15),tuple(rs.uniform(0,6.28,3)),(r*1.2,r,r*.75))
CAMXY=[(0,-160)]
def box(c0,s,R=None):
    p=np.array([[x,y,z] for x in(-.5,.5) for y in(-.5,.5) for z in(-.5,.5)])*s; p=p@R.T if R is not None else p; return p+c0,np.array([[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]])
def lathe(prof,n,c0): 
    prof=np.array(prof,float); a=np.linspace(0,2*np.pi,n,endpoint=False); V=np.stack([prof[:,0:1]*np.cos(a),prof[:,0:1]*np.sin(a),np.repeat(prof[:,1:2],n,1)],-1).reshape(-1,3)+c0; m=len(prof); i=np.arange(m-1)[:,None]*n; j=np.arange(n); k=(j+1)%n; return V,np.stack([i+j,i+k,i+n+k,i+n+j],-1).reshape(-1,4)
def city(c,q):
    rs=np.random.RandomState(12); parts=[]; ys=np.arange(-520,330,11.); 
    def top(x,y): return float(height(np.array([x]),np.array([y]))[0])
    line=[(float(cliff_edge(y))-62+6*math.sin(y/23.),y) for y in ys]; zs=np.array([top(x,y) for x,y in line]); zs=gsmooth(zs,.06)
    for i in range(len(ys)-1):
        a,b=np.array(line[i]),np.array(line[i+1]); m=(a+b)/2; z=(zs[i]+zs[i+1])/2; L=np.linalg.norm(b-a); R=Rz(math.atan2(b[1]-a[1],b[0]-a[0])); parts.append(box(v(m[0],m[1],z+6),(L*1.02,5,44),R)); parts.append(box(v(m[0],m[1],z+27.6),(L*1.02,6.4,1.6),R))
        for k in range(4): parts.append(box(v(m[0],m[1],z+30)+R@v((k-1.5)*L/4,2.4,0),(L/7,1.2,3.4),R))
        if i%4==0: 
            r=7+2*rs.rand(); h=40+16*rs.rand(); parts.append(lathe([(r*1.25,-34),(r,0),(r,h*.80),(r*1.22,h*.83),(r*1.22,h*.90),(r*.9,h*.90),(r*.98,h*.98),(r*.8,h*1.10),(r*.35,h*1.22),(r*.12,h*1.30),(.02,h*1.48)],22,v(a[0],a[1],zs[i])))
    for i in range(120):                                                         # palaces: stepped, tapering towers behind the wall
        y=rs.uniform(-500,310); x=float(cliff_edge(y))-rs.uniform(85,270); z=top(x,y); w=rs.uniform(12,30); H=rs.uniform(22,64)*(1+.9*(rs.rand()<.16)); n=rs.randint(3,7); zz=z-10
        for k in range(n): s=w*(1-k/n)**.72; h=H/n*(1.25-.5*k/n); parts.append(box(v(x,y,zz+h/2),(s,s,h))); parts.append(box(v(x,y,zz+h),(s*1.10,s*1.10,h*.10))); zz+=h
        s=w*.26; parts.append(lathe([(s,0),(s*1.12,s*.5),(s*.95,s*1.1),(s*.4,s*1.7),(s*.1,s*2.1),(.02,s*3.2)],16,v(x,y,zz)))
    V,Tt,Q=cat(*[(a,[b]) for a,b in parts]); return mk_mesh('city',V,[Q],c,smooth=False)
def palmmesh(seed,q,charred=False):
    rs=np.random.RandomState(seed); H=rs.uniform(9,15); s=np.linspace(0,1,14); lean=rs.uniform(1,4); a=rs.uniform(0,6.28); P=np.stack([lean*s**1.8*math.cos(a),lean*s**1.8*math.sin(a),H*s],1); parts=[tube(P,.26-.12*s+.10*np.exp(-s*14),8)]; wd=[len(parts[0][0])]; top=P[-1]
    for i in range(int(17)):
        b=i*2.4+rs.uniform(-.2,.2); el=rs.uniform(-.35,1.05); L=rs.uniform(3.2,4.8); t=np.linspace(0,1,12); r=L*t*math.cos(el*.8); z=L*(t*math.sin(el)-(.62+.3*rs.rand())*t*t); C=top+np.stack([r*math.cos(b),r*math.sin(b),z],1); d=nrm(np.gradient(C,axis=0)); sd=nrm(np.cross(d,v(0,0,1))); V=[];F=[]
        m=int(12+22*q)
        for k in range(m):
            u=.08+.92*k/(m-1); j=min(int(u*11),10); f=u*11-j; p=C[j]*(1-f)+C[j+1]*f; ln=.95*math.sin(math.pi*min(u*.9+.10,1))**.7
            for sg in(1,-1):
                if rs.rand()<(.35 if charred else .06): continue
                e=p+sd[j]*sg*ln*.75+d[j]*ln*.5+v(0,0,-ln*(.45+.3*rs.rand())); w=d[j]*.055; o=len(V); V+=[p-w,p+w,(p+e)/2+w*1.1+v(0,0,.05),(p+e)/2-w*1.1+v(0,0,.05),e]; F+=[(o,o+1,o+2),(o,o+2,o+3),(o+3,o+2,o+4)]
        parts.append((np.array(V),[np.array(F)])); parts.append(tube(C,.035*(1-.8*t),4))
    V,Tt,Q=cat(*parts); return V,[Tt,Q],top
FIRES=[]
def palms(c,q):
    rs=np.random.RandomState(5); lib=[]
    for i in range(7): V,F,top=palmmesh(500+i,q,i>=4); lib.append((mk_mesh(f'palm{i}',V,F,coll('_lib')).data,top))
    n=0
    while n<260:
        side=rs.rand(); 
        if side<.42: x=rs.uniform(-195,-105); y=rs.uniform(-330,-66)
        elif side<.85: x=rs.uniform(95,420); y=rs.uniform(-330,-68)
        else: x=rs.uniform(-100,100); y=rs.uniform(-380,-225)
        z=float(height(np.array([x]),np.array([y]))[0])
        if z>26 or min(np.hypot(x-a,y-b) for a,b in CAMXY)<9: continue
        i=rs.randint(7); s=rs.uniform(.85,1.45); r=rs.uniform(0,6.28); place(lib[i][0],'palm',c,(x,y,z-.3),(0,0,r),(s,s,s)); n+=1
        if i>=4 and rs.rand()<.65: FIRES.append((v(x,y,z)+Rz(r)@lib[i][1]*s,rs.uniform(3.5,6.5)))
