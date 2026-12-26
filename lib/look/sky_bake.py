"""fit sky colour LUT (glow angle x elevation) from clip sky regions; make cloud-structure and lightning maps. System python (PIL, scipy)."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import sys; sys.path[:0]=[(LANKA+'/v2')]
from cam2 import *; from PIL import Image,ImageDraw; from scipy.ndimage import gaussian_filter as GF, gaussian_filter1d as G1
O=(LANKA+'/cache/look/'); R=(LANKA+'/ref/frames/%04d.png')
GAZ=([1,60,110,150,200,270,300,330,350,370,720],[-26,-25,-23,-20,-18,-15,-11,-6,-2,0,0]); GEL=([1,200,270,300,345,720],[12,12,9,7,3.6,3.6])
dl=lambda x:np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
PO={60:[[(1190,0),(1280,0),(1280,100),(1200,180),(1150,190)]],110:[[(1010,0),(1280,0),(1280,150),(1130,120),(1010,100)],[(1000,180),(1130,160),(1280,235),(1280,300),(1100,370),(1000,400)]],
130:[[(960,0),(1280,0),(1280,160),(1000,140)],[(1010,230),(1280,330),(1280,360),(1010,400)]],150:[[(790,0),(1280,0),(1280,420),(1100,330),(1000,310),(1000,210),(850,180)],[(980,420),(1080,380),(1270,470),(1270,500),(990,470)]],
175:[[(770,0),(1280,0),(1280,440),(1000,340),(980,170),(860,190),(760,140)]],200:[[(760,0),(1280,0),(1280,500),(1030,400),(1000,170),(860,200),(750,130)]],270:[[(650,0),(1280,0),(1280,300),(1090,420),(1000,330),(860,260),(850,130),(660,120)]],
300:[[(660,0),(1280,0),(1280,190),(900,240),(780,190)],[(1010,240),(1280,240),(1280,390),(1050,360)]],330:[[(900,0),(1280,0),(1280,260),(1140,300),(900,320),(780,250),(900,110)]],350:[[(560,40),(1080,20),(1080,300),(800,300),(640,200)]],
370:[[(560,0),(920,0),(920,250),(840,200),(800,300),(640,210)],[(1040,0),(1230,0),(1230,120),(1040,220)]],410:[[(420,0),(790,0),(790,230),(700,190),(620,290),(430,230)],[(890,0),(1280,0),(1280,200),(950,270),(890,200)]]}
for f in (440,480,510,540): PO[f]=[[(420,0),(790,0),(790,220),(700,170),(620,270),(430,230)],[(900,0),(1280,0),(1280,210),(960,280),(900,250)]]
for f in (570,600,630,660): PO[f]=[[(300,0),(770,0),(770,370),(700,370),(690,180),(600,180),(560,300),(380,280)],[(910,0),(1280,0),(1280,300),(940,390),(910,300)]]
X=[];C=[];FR=[]
for f,pl in PO.items():
    I=dl(np.asarray(Image.open(R%f).convert('RGB').resize((640,360),Image.BOX),float)/255); m=Image.new('L',(640,360)); [ImageDraw.Draw(m).polygon([(a/2,b/2) for a,b in p],fill=1) for p in pl]; m=np.asarray(m)>0
    y,x=np.nonzero(m); k=np.arange(0,len(x),7); y,x=y[k],x[k]; o,r,fw,u=axes((f-1)/24); d=nrm(fw*747+r*(x[:,None]*1.5-480)+u*(270-y[:,None]*1.5)); g=np.radians(np.interp(f,*GAZ)); gl=np.interp(f,*GEL); s=np.array([np.sin(g)*np.cos(np.radians(gl)),np.cos(g)*np.cos(np.radians(gl)),np.sin(np.radians(gl))])
    X.append(np.stack([np.degrees(np.arccos(np.clip(d@s,-1,1))),np.degrees(np.arcsin(d[:,2]))],1)); C.append(I[y,x]); FR.append(np.full(len(x),f))
X=np.concatenate(X); C=np.concatenate(C); FR=np.concatenate(FR); print('samples',len(X),X.min(0),X.max(0))
# two LUTs, 64 (angle 0..128) x 48 (el -16..80): storm (f<=300) and sunset (f>=330)
A=np.arange(64)*2.; E=np.arange(48)*2.-16
def lut(sel,gain):
    x_,c_=X[sel],C[sel]; H=np.zeros((48,64,3)); W=np.zeros((48,64)); ia=np.clip((x_[:,0]/2).round().astype(int),0,63); ie=np.clip(((x_[:,1]+16)/2).round().astype(int),0,47); np.add.at(W,(ie,ia),1); np.add.at(H,(ie,ia),(c_+.002)**.5)
    def pri(a0,a1,e0,e1,c,w=.35):
        m=(E[:,None]>=e0)&(E[:,None]<=e1)&(A[None]>=a0)&(A[None]<=a1); W[m]+=w; H[m]+=w*(np.array(c)+.002)**.5
    pri(0,128,52,80,(.012,.026,.017)); pri(62,128,12,50,(.010,.014,.008)); pri(70,128,0,10,(.018,.013,.005)); pri(0,8,-6,-4,(.75,.33,.024)); pri(0,8,-16,-12,(.24,.085,.005)); pri(20,30,-16,-6,(.18,.066,.005)); pri(40,128,-16,-4,(.045,.018,.003))
    if gain>1.1: pri(38,62,6,50,(.022,.015,.003)); pri(0,34,30,50,(.034,.030,.004))
    N=0;D=0
    for s,w in((1.2,.3),(2.6,.5),(6,.002),(14,1e-5),(30,1e-8)): N=N+w*np.stack([GF(H[...,c],s,mode='nearest') for c in range(3)],-1); D=D+w*GF(W,s,mode='nearest')
    L=(N/D[...,None])**2-.002; return np.clip(np.stack([GF(L[...,c],1.4,mode='nearest') for c in range(3)],-1),0,None)*gain
L=np.concatenate([lut(FR<=300,1.05),lut(FR>=330,1.12)]); np.save(O+'lut.npy',L[::-1].copy())
Image.fromarray((np.clip(L[::-1],0,1)**(1/2.2)*255).astype(np.uint8)).resize((640,960)).save(O+'lut.png')
# cloud structure: log-luminance high-pass, local std normalised; 2048x512, el 0..90 (row 0 = zenith)
def struct(n,sh,s0=26,flip=False,p=1):
    a=np.load(O+n+'.npy').astype(np.float32); l=np.log(a@np.array([.3,.55,.15],np.float32)+1e-3); l=np.roll(l,int(sh/360*4096),1); l=l[:,::-1] if flip else l
    b=lambda x,s:GF(x,(s*4096/360*.6,s*4096/360),mode=('nearest','wrap')); h=l-b(l,s0/2.355); sd=np.sqrt(b(h*h,s0/1.6)); h=h/(sd+.35*sd.mean()); f=l-b(l,5/2.355); fs=np.sqrt(b(f*f,8.)); h=h*.80+.62*f/(fs+.5*fs.mean());          # full 4096x1024: 11 px per degree; small-scale band added for crisp edges
    return np.where(h>0,1.7*np.tanh(h/1.7),2.6*np.tanh(h/2.6))          # soft shoulder: no flat cut-out highlights
S=np.stack([struct('overca',-60),struct('citrus',150),struct('evenin',-60)],-1); np.save(O+'cloud.npy',S); Image.fromarray(np.concatenate([np.clip(S[...,k]*45+128,0,255) for k in range(3)]).astype(np.uint8)).save(O+'cloud.png')
# forked lightning, 3 variants (channels), 1024x512 patch
rs=np.random.RandomState(5); B=[]
def bolt(D,x,y,an,L,w,lv):
    pts=[(x,y)]; n=int(L/5); a=an
    for i in range(n):
        a=an+rs.normal(0,.55)+(a-an)*.45; x+=5*math.cos(a); y+=5*math.sin(a); pts.append((x,y))
        if lv<3 and rs.rand()<.10: bolt(D,x,y,a+rs.choice([-1,1])*rs.uniform(.5,1.1),L*rs.uniform(.25,.6),w*.55,lv+1)
    D.append((pts,w))
for k in range(3):
    im=np.zeros((1024,2048),np.float32)
    for j in range(7):
        D=[]; bolt(D,rs.uniform(300,1750),rs.uniform(150,620),rs.choice([.2,2.9,1.3,1.8])+rs.normal(0,.4),rs.uniform(110,330),rs.uniform(1.0,2.0),0)
        for p,w in D: t=Image.new('L',(2048,1024)); ImageDraw.Draw(t).line(p,fill=255,width=max(1,int(round(w)))); im=np.maximum(im,np.asarray(t)/255.*min(1,w/1.8)*.9)
    im=GF(im,.75)*1.25+GF(im,4)*.7+GF(im,18)*.8; B.append(im.reshape(512,2,1024,2).mean((1,3)))
np.save(O+'bolt.npy',np.stack(B,-1)); Image.fromarray((np.clip(np.concatenate(B,1),0,1)*255).astype(np.uint8)).save(O+'bolt.png')
import subprocess; T=(LANKA+'/lib/look/'); subprocess.run(['/Applications/Blender.app/Contents/Resources/5.2/python/bin/python3.13',T+'exr.py',O+'lut.npy',T+'lut.exr',O+'cloud.npy',T+'cloud.exr',O+'bolt.npy',T+'bolt.exr'])
