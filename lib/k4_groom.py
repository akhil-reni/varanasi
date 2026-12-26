"""lets Kumbhakarna's long hair hang: strands from skin3.hair() leave the scalp as groomed, then fall with gravity of the lowered head and rest on neck, shoulders and chest of the lift pose. numpy only"""
import numpy as np
from core import v,nrm,sm
def collider(h,base,W,sc,f0,f=690):
    """body of the lift pose seen from the rest frame of the head (human metres): points, normals, gravity direction there"""
    from mh import BODY,normals
    X=np.asarray(base[f-f0],float); m=W[f-f0][h.bi['head']]; R=m[:3,:3]/sc; Y=((X-m[:3,3])/sc)@R; N=normals(Y,BODY); c=h.J['head']; k=np.linalg.norm(Y-c,axis=1)<.42; w=h.W[:len(Y),[h.bi[n] for n in h.names if n.startswith(('lowerarm','wrist','finger','metacarpal'))]].sum(1)<.3; k&=w; return Y[k],N[k],nrm(R.T@v(0,0,-1.)),nrm(R.T@v(0,-1.,0))
def fall(Q,rnd,clr,col,h,seed=5):
    """Q [n,K,3] strands, rest frame of the head -> same strands hanging"""
    Y,N,g,fw=col; n,K=Q.shape[:2]; seg=np.linalg.norm(np.diff(Q,axis=1),axis=2); L=seg.sum(1); lg=(L>.075)&((Q[:,0,2]>h.J['l-eye'][2]-.012)|(Q[:,0,1]>h.J['l-eye'][1]+.075))                                     # head hair only, the beard keeps its own groom
    # moustache: the short strands of the upper lip grow long, sweep outwards and droop past the corners of the mouth; the beard gets longer and heavier
    e_=(h.J['l-eye']+h.J['r-eye'])/2; r0=Q[:,0]-e_; mo=(~lg)&(np.abs(r0[:,0])<.046)&(r0[:,2]<-.040)&(r0[:,2]>-.074)&(r0[:,1]<.02); be=(~lg)&(r0[:,2]<-.070)&(r0[:,1]<.075)&(L<.075)&~mo; stray=(~lg)&(L>.075)&~mo; Q=Q.copy(); u_=np.linspace(0,1,K)[None,:,None]
    if mo.any(): q=Q[mo]; s_=np.where(np.abs(q[:,0,0])>.002,np.sign(q[:,0,0]),np.sign(np.sin(clr[mo]*77.)))[:,None]; far=np.abs(q[:,:1,0])/.046; Lm=(.034+.030*np.modf(clr[mo]*17.3)[0])[:,None]; tg=np.stack([s_*(1-.55*u_[:,:,0]*(.4+far)),-.30*(1-u_[:,:,0])*np.ones_like(s_),-(.25+1.25*u_[:,:,0]**1.3)*np.ones_like(s_)],2); st=nrm(tg)*(Lm/(K-1))[:,:,None]; Q[mo]=q[:,:1]+v(0,-.004,0)*u_**.5+np.concatenate([np.zeros((mo.sum(),1,3)),np.cumsum(st[:,1:],1)],1)
    if be.any(): q=Q[be]; k_=1.45+.7*np.modf(clr[be]*23.1)[0]; Q[be]=q[:,:1]+(q-q[:,:1])*k_[:,None,None]+g*(.022*u_**2)
    if stray.any(): Q[stray]=Q[stray][:,:1]+(Q[stray]-Q[stray][:,:1])*.25          # long strands low on the neck stay short
    if not lg.any(): return Q
    q=Q[lg]; s=seg[lg]; cl=clr[lg]; rs=np.random.RandomState(seed); O=(h.J['l-eye']+h.J['r-eye'])/2*v(0,1,1); c=O+v(0,.065,.010); r=q[:,0]-c; sd=np.where(np.abs(r[:,0])>.004,np.sign(r[:,0]),np.sign(rs.rand(len(r))-.5)); d0=nrm(np.diff(q,axis=1)); ph=np.sin(cl*97.)*.5+.5; front=(ph>.42)&(r[:,1]<.06)            # part of the locks comes forward over the shoulders onto the chest
    u=np.cumsum(s,1)/np.maximum(s.sum(1,keepdims=True),1e-9); len_=np.clip(.20+.13*np.modf(cl*31.7)[0]+.03*rs.rand(len(r)),0,1); k=(len_/s.sum(1))[:,None]; s=s*np.minimum(k,1.6); P=q.copy(); x=np.array([1.,0,0]); up=-g
    hood=1.; bk=np.where(r[:,1]>.02,.15+1.0*rs.rand(len(r))**1.5,1.)[:,None]; loose=((np.modf(cl*53.1)[0]<.05)&(sd>0))[:,None]*1.; out=x[None]*sd[:,None]          # a hood that widens to the shoulders; a few loose locks on his left (screen-right)
    for j in range(K-1):
        a=float(sm(0.,.30,u[:,j].mean())); w=(.94*sm(.02,.34,u[:,j]))[:,None]; side=(np.clip(.085-np.abs(P[:,j]-c)[:,0],0,.085)/.085)[:,None]; d=nrm(d0[:,j]*(1-w)+w*(g+out*((.55*side*(1-u[:,j:j+1])+.05)*(1-hood)+hood*(.38*side+.17+.20*u[:,j:j+1])+loose*.40)*np.clip((.150-np.abs(P[:,j]-c)[:,:1])/.045,-.9,1.)*bk+np.where(front,1.,-.55)[:,None]*fw*(.30*(1-sm(.35,.9,u[:,j])))[:,None])); d=nrm(d+rs.normal(0,.035,d.shape)); p=P[:,j]+d*s[:,j:j+1]
        for it in range(3):                                                           # keep outside skin; skull as an ellipsoid with hair thickness
            i=np.empty(len(p),int)
            for b in range(0,len(p),3000): i[b:b+3000]=((p[b:b+3000]**2).sum(1)[:,None]+(Y**2).sum(1)[None]-2*p[b:b+3000]@Y.T).argmin(1)
            hgt=((p-Y[i])*N[i]).sum(1); near=np.linalg.norm(p-Y[i],axis=1)<.06; th=.006+.016*np.modf(cl*13.3)[0]; b=near&(hgt<th); p[b]+=N[i][b]*(th-hgt)[b][:,None]; e=(p-c)/np.array([.092,.108,.118]); m=np.linalg.norm(e,axis=1); face=(p[:,1]<c[1]-.055)&(np.abs(p[:,0])<.071)&(p[:,2]>c[2]-.14); p[face,0]=sd[face]*(.071+.008*rs.rand(face.sum()))
            z=P[:,j]+nrm(p-P[:,j])*s[:,j:j+1]; p=z
        P[:,j+1]=p
    x_=np.abs(P-c)[:,:,0]; over=x_>.180; has=over.any(1)                       # strands that slide over the shoulder are cut there, so they never fan out beside the arms
    if has.any():
        q=P[has]; n1=np.maximum(over[has].argmax(1)-1,2)[:,None]; w=np.linspace(0,1,K)[None]*n1; i0=np.minimum(w.astype(int),K-2); f_=(w-i0)[:,:,None]; r_=np.arange(len(q))[:,None]; P[has]=q[r_,i0]*(1-f_)+q[r_,i0+1]*f_
    o=Q.copy(); o[lg]=P; return o

def preview(h,W,base,sc,f0,ns=9000):
    """strands without Blender (for outline checks): [n,K,3] in head rest space, radii"""
    import types,sys; import skin3_v2 as sk; T=sys.modules.get('bpy'); sys.modules.setdefault('bpy',types.ModuleType('bpy')); out=[]; S=sk.subdiv(1); V=S@h.V[:13380]; col=collider(h,base,W,sc,f0)
    keep=(sk._curves,sk._bed,sk.hair_material); sk._curves=lambda name,parts,*a,**k:out.append((name,parts)); sk._bed=lambda ob,h_,S_,unit,seed:sk.Bed(V,sk._tri(S.F),seed); sk.hair_material=lambda *a,**k:None
    try: sk.hair(types.SimpleNamespace(name='x'),h,'kumbha',None,S=S,unit=sc,density=.03,hlen=2.,blen=1.3)
    finally: sk._curves,sk._bed,sk.hair_material=keep
    rs=np.random.RandomState(3); R=[]
    for nm,ps in out:
        if 'brow' in nm: continue
        for q in ps:
            n=len(q['Q']); j=np.unique(np.round(np.linspace(0,q['Q'].shape[1]-1,10)).astype(int)); Q=q['Q'][:,j]; R.append(fall(Q,np.asarray(q['rnd']),np.asarray(q['clr']),col,h))
    return R
def ribbons(R,M,sc,r=.0012):
    """strands -> thin quads facing the camera, for the silhouette rasteriser"""
    ms=[]
    for Q in R:
        X=Q.reshape(-1,3)@M[:3,:3].T+M[:3,3]; X=X.reshape(Q.shape); n,k=Q.shape[:2]; w=v(1,0,0)*r*sc; V=np.stack([X-w,X+w],2).reshape(-1,3); a=(np.arange(n)[:,None]*k+np.arange(k-1)).ravel()*2; ms.append((V,np.stack([a,a+1,a+3,a+2],1)))
    return ms
