"""CMU mocap (BVH) -> looped in-place clips retargeted to the vanara skeleton."""
import numpy as np, glob, os
from core import *
import bodies
KPH=16
def bvh(path):
    tok=open(path).read().split('MOTION'); L=tok[0].split('\n'); J=[];st=[];cur=None;end=False
    for l in L:
        w=l.split()
        if not w: continue
        if w[0] in('ROOT','JOINT'): J.append([w[1],st[-1] if st else -1,None,0]); cur=len(J)-1; end=False
        elif w[0]=='End': end=True
        elif w[0]=='{': st.append(cur if not end else -9)
        elif w[0]=='}': st.pop(); end=False
        elif w[0]=='OFFSET' and not end: J[cur][2]=np.array(w[1:4],float)
        elif w[0]=='CHANNELS': J[cur][3]=int(w[1])
    rows=tok[1].strip().split('\n'); M=np.array([list(map(float,r.split())) for r in rows[2:] if r.strip()]); n=len(M); c=0; R={};P={}; d=np.pi/180
    def rot(ax,a):
        c_,s_=np.cos(a),np.sin(a); m=np.zeros((n,3,3)); i,j=[(1,2),(2,0),(0,1)][ax]; m[:,ax,ax]=1; m[:,i,i]=c_; m[:,j,j]=c_; m[:,i,j]=-s_; m[:,j,i]=s_; return m
    for i,(nm,p,o,nc) in enumerate(J):
        t=np.zeros((n,3))+o
        if nc==6: t=t+M[:,c:c+3]; c+=3
        r=rot(2,M[:,c]*d)@rot(1,M[:,c+1]*d)@rot(0,M[:,c+2]*d); c+=3
        if p<0: R[i]=r;P[i]=t
        else: R[i]=R[p]@r; P[i]=P[p]+np.einsum('nij,nj->ni',R[p],t)
    return {J[i][0]:np.stack([P[i][:,0],-P[i][:,2],P[i][:,1]],1) for i in range(len(J))}
MAP={'pel':'Hips','neck':'Neck','head':'Head','hipL':'LeftUpLeg','kneL':'LeftLeg','ankL':'LeftFoot','ballL':'LeftToeBase','shoL':'LeftArm','elbL':'LeftForeArm','wriL':'LeftHand','hipR':'RightUpLeg','kneR':'RightLeg','ankR':'RightFoot','ballR':'RightToeBase','shoR':'RightArm','elbR':'RightForeArm','wriR':'RightHand','sp2':'Spine'}
def loops(folder,want=16):
    out=[]
    for f in sorted(glob.glob(folder+'/*.bvh')):
        P=bvh(f); Q={k:P[m]*.056444 for k,m in MAP.items()}; n=len(Q['pel']); 
        if n<90: continue
        leg=np.linalg.norm(Q['hipL'][5]-Q['kneL'][5])+np.linalg.norm(Q['kneL'][5]-Q['ankL'][5]); keys=list(Q); A=np.stack([Q[k]-Q['pel']*[1,1,0] for k in keys],1); vel=np.gradient(A,axis=0)*8; best=None
        for s in range(3,n-65,3):
            for L in range(64,min(150,n-s-2),3):
                dx=np.linalg.norm((Q['pel'][s+L]-Q['pel'][s])[:2]); sp=dx/(L/120.)
                if sp<2.2: continue
                e=np.abs(A[s+L]-A[s]).mean()+.6*np.abs(vel[s+L]-vel[s]).mean()+.0006*L
                swing=np.ptp(Q['ankL'][s:s+L,2])
                if best is None or e<best[0]: best=(e,s,L,sp,swing)
        if best is None: continue
        e,s,L,sp,sw=best; out.append((e,os.path.basename(f)[:-4],s,L,sp,sw,A,Q,leg))
    out.sort(key=lambda o:o[0]); return out[:want]
def poses(clip,scale):
    e,name,s,L,sp,sw,A,Q,leg=clip; keys=list(MAP); hd=nrm(np.append((Q['pel'][s+L]-Q['pel'][s])[:2],0)); ang=np.arctan2(hd[0],-hd[1]); Rm=Rz(-ang); B,J,F=_V; sol=Solver(J,scale); X=[]
    k=(sol.len('hipL','kneL')+sol.len('kneL','ankL'))/leg; fl=min(A[s:s+L,keys.index('ankL'),2].min(),A[s:s+L,keys.index('ankR'),2].min()); drift=(Q['pel'][s+L]-Q['pel'][s])[:2]
    for i in range(KPH):
        u=i/KPH; f=s+u*L; f0=int(f); a=A[f0]*(1-(f-f0))+A[f0+1]*(f-f0); w=sm(.72,1.,u); g=max(f0-L,0)
        if f0-L>=0: a=a*(1-w)+A[f0-L]*w
        else: a=a+(A[s]-A[s+L])*u                                             # distribute residual so the cycle closes
        p={kk:Rm@a[j] for j,kk in enumerate(keys)}; S={};P={}
        lat=nrm(p['hipL']-p['hipR']); upv=nrm(p['neck']-(p['hipL']+p['hipR'])/2); Rp=basis(lat,upv)@basis(v(1,0,0),v(0,0,1)).T; ls=nrm(p['shoL']-p['shoR']); Rc=basis(ls,upv)@basis(v(1,0,0),v(0,0,1)).T
        root=v(p['pel'][0]*k,p['pel'][1]*k,(p['pel'][2]-fl)*k+bodies.PROP['V']['ank']*scale)
        S['pelvis']=Rp; S['spine']=Rp; S['chest']=Rc; S['neck']=Rc@eul(-8,0,0); S['head']=S['neck']@eul(-14,0,0); P['pel']=root; JJ=sol.J
        for b,a0,c0 in BONES[:5]: P[c0]=P[a0]+S[b]@(JJ[c0]-JJ[a0])
        for q in 'LR':
            S['clav'+q]=Rc; P['clav'+q]=P['sp2']+Rc@(JJ['clav'+q]-JJ['sp2']); P['sho'+q]=P['clav'+q]+Rc@(JJ['sho'+q]-JJ['clav'+q]); P['hip'+q]=root+Rp@(JJ['hip'+q]-JJ['pel'])
            la=sol.len('sho'+q,'elb'+q)+sol.len('elb'+q,'wri'+q); lm=np.linalg.norm(p['elb'+q]-p['sho'+q])+np.linalg.norm(p['wri'+q]-p['elb'+q])
            sol.arm(S,P,q,P['sho'+q]+(p['wri'+q]-p['sho'+q])*la/lm,p['elb'+q]-(p['sho'+q]+p['wri'+q])/2,curl=.75)
            fd=nrm(p['ball'+q]-p['ank'+q]); yaw=np.degrees(np.arctan2(fd[0],-fd[1])); rest=np.degrees(np.arcsin(np.clip(-nrm(JJ['ball'+q]-JJ['ank'+q])[2],-1,1))); pit=np.degrees(np.arcsin(np.clip(-fd[2],-1,1)))-rest+0
            sol.leg(S,P,q,P['hip'+q]+(p['ank'+q]-p['hip'+q])*k,yaw,pit,p['kne'+q]-(p['hip'+q]+p['ank'+q])/2)
        X.append((S,P,sol))
    return X,sp*k,120./L
_V=bodies.make('V')
