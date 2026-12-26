"""rasteriser checks of the planted version (no Blender): iou | foot out.png | bare out.png | table"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/lib')]
import numpy as np, struct, os; from kumbha_view import *; import kumbha_mask as KM; from vhead_ras import _ras; from k4_body import body,NB,BODY; from cam2 import P,U,axes,CAM; from core import *
LIB=(LANKA+'/lib/'); SL_=np.load(LIB+'kumbha4_slab_lo.npz')
class Ver:
    def __init__(s,tag,unit=None):
        s.p=LIB+tag; s.B=np.load(s.p+'base.npy',mmap_mode='r'); s.Z=np.load(s.p+'pose.npz'); s.U=np.load(unit) if unit else None; s.C=np.load(s.p+'cloth.npz') if os.path.exists(s.p+'cloth.npz') else None
    def w(s,f,X): X=np.asarray(X,float); return X if s.U is None else s.U['F'][f-int(s.U['frames'][0])]+s.U['s'][f-int(s.U['frames'][0])]*X
    def body(s,f): return s.w(f,s.B[f-325])
    def slab(s,f): return s.w(f,SL_['V'].astype(float)@s.Z['SR'][f-325].T+s.Z['SP'][f-325])
    def cloth(s,f):
        if s.C is None: return []
        o=[]
        for nm in[k[2:] for k in s.C.files if k[:2]=='v_']: n=len(s.C['v_'+nm]); o.append((s.w(f,(lambda k:np.memmap(s.p+nm+'.pc2','<f4','r',32,(k,n,3))[f-(324 if k==398 else 325)])((os.path.getsize(s.p+nm+'.pc2')-32)//(12*n))),s.C['f_'+nm]))
        return o
    def meshes(s,f,cloth=True): return [(s.body(f),BODY),(s.slab(f),SL_['Q'])]+(s.cloth(f) if cloth else [])
def sil(f,ms,box,sz,k):
    m=np.zeros((sz[1]*k,sz[0]*k),bool)
    for V,F in ms: q=P((f-1)/24,V); m|=_ras((q[:,:2]-np.array(box))*k,-q[:,2],np.zeros((len(V),1)),tri(q4(F)),sz[0]*k,sz[1]*k)[2]>=0
    return m
def iou(v,cloth=True):
    r={}
    for f in sorted(KM.MASK): o=KM.BOX[f]; b=sil(f,v.meshes(f,cloth),o,KM.SZ,KM.K); b[int((KM.FOOT[f]-o[1])*KM.K):]=False; r[f]=round(float(KM.iou(KM.clip(f),b)),3)
    return r
def edge(m): return m&~(np.roll(m,1,0)&np.roll(m,-1,0)&np.roll(m,1,1)&np.roll(m,-1,1))
def foot(vs,out,fr=(372,440,560,640,700,716),k=6,w=110,h=100):
    rows=[]
    for f in fr:
        q=P((f-1)/24,vs[-1].w(f,np.zeros((1,3))))[0,:2]*4/3; x0,y0=int(q[0]-w*.62),int(q[1]-h*.78); a=np.asarray(Image.open((LANKA+'/ref/frames/%04d.png')%f).convert('RGB').resize((1280,720)).crop((x0,y0,x0+w,y0+h)),float); lo,hi=np.percentile(a,1,(0,1)),np.percentile(a,99,(0,1)); I=np.asarray(Image.fromarray((np.clip((a-lo)/(hi-lo+1),0,1)*255).astype(np.uint8)).resize((w*k,h*k),Image.LANCZOS)).copy(); J=[I.copy()]
        for v,c in zip(vs,((255,40,40),(0,70,255))): e=edge(sil(f,v.meshes(f),np.array([x0,y0])*.75,(int(w*.75+1),int(h*.75+1)),8)); e=np.asarray(Image.fromarray(e.astype(np.uint8)*255).resize((int(e.shape[1]*k/8/.75),int(e.shape[0]*k/8/.75))))[:h*k,:w*k]>60; G=I.copy(); G[:e.shape[0],:e.shape[1]][e]=c; J.append(G)
        im=Image.fromarray(np.concatenate(J,1)); ImageDraw.Draw(im).text((6,4),'%d'%f,fill=(0,0,0)); rows.append(np.asarray(im))
    n=2; Image.fromarray(np.concatenate([np.concatenate(rows[i:i+n],1) for i in range(0,len(rows),n)],0)).save(out)
def bare(v,out,fr=(372,440,560,640,716)):
    rows=[]
    for f in fr:
        X=np.asarray(v.B[f-325],float); c=X.mean(0)*[1,1,0]+[0,0,52]; g=np.array([[-70,-70,0],[70,-70,0],[70,70,0],[-70,70,0]],float); gr=(g,np.array([[0,1,2,3]]),(.45,.5,.42)); ps=[(X,BODY,SK)]; rows.append([panel(ps+[gr],a,2,c,4.2,420,520,'%d az %d'%(f,a)) for a in(0,90,-90)]+[panel(ps+[gr],a,8,[0,-2,14],14,420,520,'leg') for a in(20,100)])
    grid(rows,out)
if __name__=='__main__':
    a=sys.argv[1]; new=lambda:Ver('kumbha4_',LIB+'kumbha4_unit.npz'); old=lambda:Ver('kumbha2_')
    if a=='iou': print('old',iou(old())); print('new',iou(new()),'(cloth %s)'%('yes' if new().C is not None else 'NOT YET'))
    if a=='foot': foot([old(),new()],sys.argv[2])
    if a=='bare': bare(new(),sys.argv[2])
