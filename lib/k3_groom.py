"""lets Kumbhakarna's long hair hang: strands from skin3.hair() leave the scalp as groomed, then fall with gravity of the lowered head and rest on neck, shoulders and chest of the lift pose. numpy only"""
import numpy as np
from core import v,nrm,sm
def collider(h,base,W,sc,f0,f=690):
    """body of the lift pose seen from the rest frame of the head (human metres): points, normals, gravity direction there"""
    from mh import BODY,normals
    X=np.asarray(base[f-f0],float); m=W[f-f0][h.bi['head']]; R=m[:3,:3]/sc; Y=((X-m[:3,3])/sc)@R; N=normals(Y,BODY); c=h.J['head']; k=np.linalg.norm(Y-c,axis=1)<.42; w=h.W[:len(Y),[h.bi[n] for n in h.names if n.startswith(('lowerarm','wrist','finger','metacarpal'))]].sum(1)<.3; k&=w; return Y[k],N[k],nrm(R.T@v(0,0,-1.)),nrm(R.T@v(0,-1.,0))
def fall(Q,rnd,clr,col,h,seed=5):
    """Q [n,K,3] strands, rest frame of the head -> same strands hanging"""
    Y,N,g,fw=col; n,K=Q.shape[:2]; seg=np.linalg.norm(np.diff(Q,axis=1),axis=2); L=seg.sum(1); lg=(L>.075)&(Q[:,0,2]>h.J['l-eye'][2]-.012)                                     # head hair only, the beard keeps its own groom
    if not lg.any(): return Q
    q=Q[lg]; s=seg[lg]; cl=clr[lg]; rs=np.random.RandomState(seed); O=(h.J['l-eye']+h.J['r-eye'])/2*v(0,1,1); c=O+v(0,.065,.010); r=q[:,0]-c; sd=np.where(np.abs(r[:,0])>.004,np.sign(r[:,0]),np.sign(rs.rand(len(r))-.5)); d0=nrm(np.diff(q,axis=1)); ph=np.sin(cl*97.)*.5+.5; front=(ph>.42)&(r[:,1]<.06)            # part of the locks comes forward over the shoulders onto the chest
    u=np.cumsum(s,1)/np.maximum(s.sum(1,keepdims=True),1e-9); len_=np.clip(.21+.17*np.modf(cl*31.7)[0]+.03*rs.rand(len(r)),0,1); k=(len_/s.sum(1))[:,None]; s=s*np.minimum(k,1.6); P=q.copy(); x=np.array([1.,0,0]); up=-g
    out=x[None]*sd[:,None]
    for j in range(K-1):
        a=float(sm(0.,.30,u[:,j].mean())); w=(.94*sm(.02,.34,u[:,j]))[:,None]; side=(np.clip(.085-np.abs(P[:,j]-c)[:,0],0,.085)/.085)[:,None]; d=nrm(d0[:,j]*(1-w)+w*(g+out*(.55*side*(1-u[:,j:j+1])+.05)+np.where(front,1.,-.55)[:,None]*fw*(.30*(1-sm(.35,.9,u[:,j])))[:,None])); d=nrm(d+rs.normal(0,.035,d.shape)); p=P[:,j]+d*s[:,j:j+1]
        for it in range(3):                                                           # keep outside skin; skull as an ellipsoid with hair thickness
            i=np.empty(len(p),int)
            for b in range(0,len(p),3000): i[b:b+3000]=((p[b:b+3000]**2).sum(1)[:,None]+(Y**2).sum(1)[None]-2*p[b:b+3000]@Y.T).argmin(1)
            hgt=((p-Y[i])*N[i]).sum(1); near=np.linalg.norm(p-Y[i],axis=1)<.06; th=.006+.016*np.modf(cl*13.3)[0]; b=near&(hgt<th); p[b]+=N[i][b]*(th-hgt)[b][:,None]; e=(p-c)/np.array([.092,.108,.118]); m=np.linalg.norm(e,axis=1); face=(p[:,1]<c[1]-.055)&(np.abs(p[:,0])<.071)&(p[:,2]>c[2]-.14); p[face,0]=sd[face]*(.071+.008*rs.rand(face.sum()))
            z=P[:,j]+nrm(p-P[:,j])*s[:,j:j+1]; p=z
        P[:,j+1]=p
    o=Q.copy(); o[lg]=P; return o
