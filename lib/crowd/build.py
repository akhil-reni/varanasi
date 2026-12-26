"""Bake the crowd library -> lib/crowd.blend.  tools/bl.py -P lib/crowd/build.py [-- only=prefix out=path]
Each object is one warrior in one looping action. Vertex motion is stored as Fourier terms (a1,b1..aK,bK about the mean), so any phase and any
subframe can be evaluated by one node group: smooth limbs, real motion blur, tiny file. Hero levels carry hair curves with the same attributes."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import sys,os,time,pickle; ROOT=LANKA; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[HERE,ROOT+'/v3']
import bpy,numpy as np,math
from char import *
from motion import sprint,dash,leap,quad,shout
A=dict(a.split('=') for a in sys.argv[sys.argv.index('--')+1:]) if '--' in sys.argv else {}
OUT=A.get('out',ROOT+'/lib/crowd_%s.blend'); ONLY=[x for x in A.get('only','').split(',') if x]; t0=time.time(); log=lambda *a:print('[%.0fs]'%(time.time()-t0),*a,flush=True)
if __name__=='__main__': bpy.ops.wm.read_factory_settings(use_empty=True)
mats=[bpy.data.materials.get(n) or bpy.data.materials.new(n) for n in MATS]
# ------------------------------------------------------------------ weapons: from the props library when it is there
def mapmat(n):
    n=n.lower()
    for k,i in(('wood',WOOD),('leather',LEATH),('cloth',CLOTH),('rope',LEATH),('fur',TUFT)):
        if k in n: return i
    return METAL
def lod(parts,maxf):
    n=sum(len(tri(f)) for V,F,m in parts for f in F)
    if n<=maxf: return parts
    out=[]
    for V,F,m in parts:
        T3=np.concatenate([tri(np.asarray(f)) for f in F]); T3=T3[(T3[:,0]!=T3[:,1])&(T3[:,1]!=T3[:,2])&(T3[:,0]!=T3[:,2])]; o=mk_mesh('_w',V,[T3]); d=o.modifiers.new('d','DECIMATE'); d.ratio=maxf/n; e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); Vv=np.array([x.co for x in e.vertices]); Fv=np.array([tuple(p.vertices) for p in e.polygons]); bpy.data.objects.remove(o,do_unlink=True)
        if len(Fv): out.append((Vv,[Fv],m))
    return out
WP=basic_weapons()
try:
    import props
    for a in('gada','spear','sword','shield','harness','gada_lo','spear_lo','sword_lo','shield_lo','harness_lo'):
        V,F,at=props.mesh('P_%s'%a); parts=[]
        for mi,m in enumerate(at['mats']):
            Fs=[f[x==mi] for f,x in zip(F,at['mat'])]
            if sum(map(len,Fs)): idx=np.unique(np.concatenate([f.ravel() for f in Fs])); rm=np.zeros(len(V),int); rm[idx]=np.arange(len(idx)); parts.append((V[idx],[rm[f] for f in Fs if len(f)],mapmat(m.name)))
        WP[a]=parts; log('props',a,len(V))
except Exception as e: print('PROPS NOT USED:',repr(e))
WP.setdefault('sword',WP['axe'])
# ------------------------------------------------------------------ kits
CH={}
def char(kind):
    if kind not in CH: CH[kind]=Char(kind)
    c=CH[kind]; c.parts=[]; c.dyn=[]; return c
def tailparts(c,lv,rs,L=1.28):
    """slim smooth tail; only the last few centimetres carry a small brush"""
    n,m={2:(40,10),1:(22,6),0:(10,3)}[lv]; s=np.linspace(0,1,n); r=np.interp(s,[0,.06,.5,.93,1],[.030,.021,.0145,.0095,.005]); J=c.J; h=c.bvh.ray_cast(Vector((0,.0,J['pelvis'][2]+.050)),Vector((0,1,0)),.5)[0]; root=np.array(h)-v(0,.02,0); nt={2:90,1:16,0:3}[lv]; u=rs.uniform(.90,.995,nt); an=np.arange(nt)*2.4; l=rs.uniform(.045,.085,nt); w=np.full(nt,{2:.0028,1:.0065,0:.014}[lv])
    def geo(M,ph,shape):
        Rp=M[c.h.bi['root']][:3,:3]; p0=c.h.at(M,'root',root); C=shape(p0,Rp,s,ph,L); V,F=tube(C,r,m); tg=nrm(np.gradient(C,axis=0)); q=u*(n-1); i=np.minimum(q.astype(int),n-2); f=(q-i)[:,None]; P=C[i]*(1-f)+C[i+1]*f; t=nrm(tg[i]*(1-f)+tg[i+1]*f); a=nrm(np.cross(t,v(.31,.2,.93))); b=np.cross(t,a); o=a*np.cos(an)[:,None]+b*np.sin(an)[:,None]; sd=np.cross(t,o); rr=np.interp(u,s,r)[:,None]*.6; tp=P+o*rr+t*l[:,None]+o*l[:,None]*.13; T_=np.stack([P+o*rr-sd*w[:,None],P+o*rr+sd*w[:,None],tp],1).reshape(-1,3); return np.concatenate([V,T_]),F,len(V)
    c.tail=(geo,nt,rs.uniform(.6,1.2,nt),s)
def flagdyn(c,lv,rs,size=1.):
    nx,ny={2:(26,11),1:(18,7),0:(8,3)}[lv]; x,y=np.meshgrid(np.linspace(0,1,nx),np.linspace(0,1,ny),indexing='ij'); x,y=x.ravel(),y.ravel(); i=(np.arange(nx-1)[:,None]*ny+np.arange(ny-1)).ravel(); Q=np.stack([i,i+ny,i+ny+1,i+1],1); se=rs.uniform(0,6.28); top=2.35*size+.2; ho=.78*size; fl=1.55*size
    def geo(M,ph):
        o,ac,hd,pn=c.grip('R'); o=c.h.at(M,'wrist.R',o); ax=nrm(v(.05*math.sin(ph),.10+.03*math.sin(2*ph),1)); e1=nrm(v(1,.16,0)-ax*ax[0]); e2=np.cross(ax,e1); P,Fp=tube(np.stack([o+ax*z for z in(-.95,0,1.2,top+.10)]),np.array([.017,.018,.016,.010]),{2:10,1:6,0:3}[lv]); w=x*(.13*np.sin(9*x-2*ph+se)+.05*np.sin(17*x+3*y-3*ph)); hang=-.16*x**2+.05*x*np.sin(6*x-2*ph+1+se); V=o+ax*(top-ho*(.5+(.5-y)*(1-.97*x)))[:,None]+ax*(hang*size)[:,None]+e1*(x*fl*(1-.03*math.sin(2*ph)))[:,None]+e2*(w*size)[:,None]; return np.concatenate([P,V]),Fp,len(P)
    c.flag=(geo,Q,np.stack([x,y,0*x+1],1))
def kit(kind,lv,style='dhoti',arm=1,weapon=None,left=None,seed=0,flag=False,strap=True,bald=0):
    rs=np.random.RandomState(1000+seed); c=char(kind); c.strand=None; c.curves=[]; c.flag=None
    hs=STY[kind] if seed%3 or kind not in('blond','black','elder') else 1          # a third of the short haired ones wear a topknot
    c.hs=hs
    if lv==2: c.body(); c.eyes(32,40); c.cap(.0035,.55)
    elif lv==1: c.decimate(.34); c.hair(1,rs,hs); c.fuzz(2600,rs)
    else: c.decimate(.040); c.hair(0,rs,hs)
    if lv: c.cloth(style,rs,lv); (c.straps(rs,seed%5==0) if strap and arm<2 else None); c.armour(rs,arm,seed%3==0 and hs!=1 or seed%5==1,arm>1 and 'harness' in WP)
    else:
        P,D_=c.ring(v(0,0,c.J['pelvis'][2]+.07),v(0,0,1),v(0,-1,0),10); Vv=np.concatenate([P+D_*.020,P+D_*.045+v(0,0,-.14),P+D_*.060+v(0,0,-.29)]); j=np.arange(10); F=np.concatenate([np.stack([j,(j+1)%10,(j+1)%10+10,j+10],1)+10*k for k in(0,1)]); c.add(Vv,[F],CLOTH)
        if strap: c.band(v(0,.01,c.J['spine-2'][2]+.07),v(.72,0,.69),v(0,-1,0),.022,.010,LEATH,8,prof=((-1,.3),(1,.3)))
    hi=lambda w:WP[w+'_lo'] if lv<2 and w+'_lo' in WP else WP[w]
    if lv and arm>1 and 'harness' in WP: [c.refit(V,F,m) for V,F,m in hi('harness')]
    if weapon: c.weapon(lod(hi(weapon),{0:150,1:1200,2:16000}[lv]),'R',{'gada':.72,'branch':.80,'spear':1.0}.get(weapon,1.0))
    if left=='shield':
        o,ac,hd,pn=c.grip('L'); o=o-hd*.13-pn*.035; y=pn; z=ac; x=np.cross(y,z); R=np.stack([x,y,z],1)
        for V,F,m in lod(hi('shield'),{0:90,1:1200,2:16000}[lv]): c.parts.append(Part(o+np.asarray(V)@R.T,F,c.rigid(len(V),'wrist.L'),m,(0,.5,1.)))
    if lv:
        if arm<2 or seed%2: c.mala(rs,lv,.30,.0092); (c.mala(rs,lv,.22,.0078,.095) if seed%3!=1 else None)
        c.mala(rs,lv,.075,.0052,.082)
        if arm==0 or arm==1 and seed%2: c.wristbeads('r',rs,lv)
        if arm==0: c.wristbeads('l',rs,lv,4)
        if seed%4!=3: c.earrings(rs,lv,seed%4==1)
        if hs==1: kc,kr,ka=S3.knot(c.h); t_=np.arange(17)/17*2*np.pi; e1=nrm(np.cross(ka,v(1,0,0))); e2=np.cross(ka,e1); c.beads(kc+(kr+.0035)*(np.cos(t_)[:,None]*e1+np.sin(t_)[:,None]*e2),c.rigid(17,'head'),.0044,lv,(0,.5,1.2))
    if lv==2: hero_hair(c,rs)
    tailparts(c,lv,rs,(1.62,1.45)[seed-60] if seed in(60,61) else 1.28 if weapon or flag or lv==2 else 1.0)
    return c
BUDGET=int(A.get('budget',60000))                                                                 # points of hair and fur per hero mesh and motion phase
def frames_(X,T): a,b,c=(X[T[:,i]] for i in range(3)); e=nrm(b-a); n=nrm(np.cross(e,c-a)); return a,b-a,c-a,np.stack([e,np.cross(n,e),n],2)
def lock(cu,X,nl,tight,curl,seed=3):
    """gather strands into nl separate locks in rest space: drawn to the lock's middle toward the tips, the lock itself winding as a loose corkscrew"""
    nc=len(cu.curves); npt=len(cu.points)//nc; P=np.empty(nc*npt*3,np.float32); cu.attributes['position'].data.foreach_get('vector',P); P=P.reshape(nc,npt,3).astype(float); g=lambda a,t:(lambda x:(cu.attributes[a].data.foreach_get('value',x),x)[1])(np.empty(nc,t)); T_=np.stack([g('t%d'%i,np.int32) for i in range(3)],1); A_,E1,E2,Rf=frames_(X,T_); root=A_+E1*g('ba',np.float32)[:,None]+E2*g('bb',np.float32)[:,None]; Q=root[:,None]+np.einsum('nij,nkj->nki',Rf,P); rs=np.random.RandomState(seed); L=np.linalg.norm(np.diff(Q,axis=1),axis=2).sum(1); long=np.nonzero(L>.055)[0]
    if len(long)<nl: return cu
    k=rs.choice(long,nl,False); own=((root[long][:,None]-root[k][None])**2).sum(2).argmin(1); u=np.linspace(0,1,npt)[None,:,None]; ph=rs.uniform(0,6.283,nl); clr=g('clr',np.float32)
    for j in range(nl):
        i=long[own==j]
        if not len(i): continue
        M_=Q[i].mean(0); M_=np.where(np.arange(npt)[:,None]>0,.35*M_+.65*Q[k[j]],M_); tg=nrm(np.gradient(M_,axis=0)); e1=nrm(np.cross(tg,v(.3,.9,.2))); e2=np.cross(tg,e1); w=ph[j]+u[0]*L[k[j]]/.052*6.283; M_=M_+curl*np.minimum(u[0]*4,1)*(e1*np.cos(w)+e2*np.sin(w)); Q[i]=M_[None]+(Q[i]-M_[None])*(1-tight*np.minimum(u*2.2,1)**.7); clr[i]=(ph[j]/6.283)
    Q[:,0]=root; P=np.einsum('nji,nkj->nki',Rf,Q-root[:,None]); cu.attributes['position'].data.foreach_set('vector',P.astype(np.float32).ravel()); cu.attributes['clr'].data.foreach_set('value',clr); return cu
def thin(cu,npts,nmax,widen):
    """keep at most nmax strands, resample each to npts points, widen them to keep the same cover"""
    nc,np_=len(cu.curves),len(cu.points); P=np.empty(np_*3,np.float32); cu.attributes['position'].data.foreach_get('vector',P); P=P.reshape(-1,3); R=np.empty(np_,np.float32); cu.attributes['radius'].data.foreach_get('value',R); st=np.empty(nc,np.int32); cu.curves.foreach_get('first_point_index',st); ln=np.empty(nc,np.int32); cu.curves.foreach_get('points_length',ln); rs=np.random.RandomState(5); k=np.sort(rs.choice(nc,min(nc,nmax),False)); cut=np.where(rs.rand(len(k))<.38,rs.uniform(.50,1.,len(k)),1.)[:,None]; u=np.linspace(0,1,npts)[None]*(ln[k][:,None]-1)*cut; i=np.minimum(u.astype(int),ln[k][:,None]-2); f=(u-i)[...,None]; j=st[k][:,None]+i; Q=P[j]*(1-f)+P[j+1]*f; W=(R[j]*(1-f[...,0])+R[j+1]*f[...,0])*widen*math.sqrt(nc/len(k))
    new=bpy.data.hair_curves.new(cu.name); new.add_curves([npts]*len(k)); new.attributes['position'].data.foreach_set('vector',Q.astype(np.float32).ravel()); r=new.attributes.get('radius') or new.attributes.new('radius','FLOAT','POINT'); r.data.foreach_set('value',W.astype(np.float32).ravel())
    for a,t in(('t0','INT'),('t1','INT'),('t2','INT'),('ba','FLOAT'),('bb','FLOAT'),('rnd','FLOAT'),('clr','FLOAT')): x=np.empty(nc,np.int32 if t=='INT' else np.float32); cu.attributes[a].data.foreach_get('value',x); new.attributes.new(a,t,'CURVE').data.foreach_set('value',x[k])
    new.materials.append(cu.materials[0]); bpy.data.hair_curves.remove(cu); return new
def hero_hair(c,rs):
    """skin3 pelt, hair and brows grown on the rest body; strands are stored relative to body triangles, whose indices survive in the baked mesh"""
    b=c.parts[0]; T_=np.concatenate([tri(f) for f in b.full]); o=mk_mesh('_rest',b.R,[T_]); S=c.S; cov=np.zeros(c.nb); cov[:]=c.cov[:c.nb]; k=c.kind; b0=S3.base(); reg=np.clip(.34+b0['uarm']+b0['farm']+b0['shin']+.5*np.exp(-((np.abs(b0['X'][:,0])-.17)/.07)**2)*(b0['X'][:,2]>.40),0,1); L=[S3.fur(o,c.h,k,density=.022*max(1,BUDGET/60000),length=1.30,seed=c.idx,S=S,mask=(1-cov)*reg)]+list(S3.hair(o,c.h,k,style={0:'mane',1:'topknot',2:'combed',3:'mane',4:'curls'}[c.hs],hlen={0:.85,2:1.45,3:.70}.get(c.hs,1.),blen=1.35,beard=1.25 if k!='blond' else .8,density=.040*max(1,BUDGET/60000),seed=c.idx,S=S)); c.curves=[]
    for h,(npts,nmax,widen) in zip(L,((4,int(BUDGET*.180),4.6),(8,int(BUDGET*.0315),2.6),(3,400,1.))):
        if h is None: continue
        d=h.data; g=h.modifiers[0].node_group; bpy.data.objects.remove(h); bpy.data.node_groups.remove(g); d=thin(d,npts,nmax,widen); c.curves.append(lock(d,b.R,*{'curly':(70,.86,.0075),'blond':(90,.62,.002),'black':(80,.70,.003),'elder':(90,.60,.0015)}.get(k,(60,.4,0.))) if npts==8 else d)
    bpy.data.objects.remove(o)
# ------------------------------------------------------------------ bake one loop
import hashlib,glob
def sums(): return {f.split('/')[-1]:hashlib.md5(open(f,'rb').read()).hexdigest()[:10] for f in [ROOT+'/v3/'+x for x in('mh.py','rigfix_v11.py','skin3_v2.py','vhead_v2.py')]+sorted(glob.glob(ROOT+'/lib/vhead_*.npz'))+[HERE+'/'+x for x in('char.py','motion.py','build.py')]}
SUMS=sums()
STR={}; WH=['']; WHERE={}; HAND={}; HMAX=[0.]; EXC={}
def wrapbvh(c,Xi):
    """everything worn, posed: hides the skin behind it"""
    F=[];o=0
    for p in c.parts:
        if p.m in(CLOTH,LEATH,METAL): F+=[tri(q)+o for q in p.F]
        o+=len(p.V)
    T_=np.concatenate(F); u,inv=np.unique(T_,return_inverse=True); return BVHTree.FromPolygons([tuple(x) for x in Xi[u]],[tuple(map(int,q)) for q in inv.reshape(-1,3)])
ALLS={}
def crumple(c,f,XB,N_,K,X=None,name=''):
    """baked skin against the same skin before tucking, on every phase: largest edge stretch and sharpest new crease (degrees) on all visible skin. (stretch, crease, phase)"""
    b=c.parts[0]
    if b.full is None: return (1.,0.,0)
    F=np.concatenate([tri(q) for q in b.full]); kn=np.ones(len(b.V),bool) if len(getattr(c,'cov',[]))!=len(b.V) else ~c.cov;                                 # all visible skin
    F=F[kn[F].all(1)]; E=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),1),axis=0); nn=lambda V:nrm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])); w=(1.,0.,0)
    lr=np.linalg.norm(b.R[E[:,0]]-b.R[E[:,1]],axis=1)                          # a crease that opens to its rest length is not stretched
    hw=[sum(b.W[:,j] for j,n in enumerate(c.h.names) if n.endswith('.'+q) and n[:4] in('wris','fing','meta'))>.5 for q in 'LR']; hf=[w_[F].all(1) for w_ in hw]; he=[w_[E].all(1) for w_ in hw]; hand=[[1.,0.,0],[1.,0.,0]]
    for i in range(N_):
        a=2*np.pi*i/N_; Y=f['P'][:len(b.V)]+sum(f['a%d'%k][:len(b.V)]*math.cos(k*a)+f['b%d'%k][:len(b.V)]*math.sin(k*a) for k in range(1,K+1)); l0=np.linalg.norm(XB[i][E[:,0]]-XB[i][E[:,1]],axis=1); l1=np.linalg.norm(Y[E[:,0]]-Y[E[:,1]],axis=1); raw=l0; l0=np.maximum(l0,lr); ok=l0>.0025; ex=np.nonzero((raw>.0025)&(l1/np.maximum(raw,1e-6)>1.8)&(l1/l0<=1.8))[0]; EXC.setdefault(c.kind+' '+str(len(b.V)),{}).update({(name,int(e_)):c.h.names[int(b.W[E[e_,0]].argmax())].split('.')[0].rstrip('0123456789') for e_ in ex}); s_=float((l1[ok]/l0[ok]).max()); d=float(np.degrees(np.arccos(np.clip((nn(Y)*nn(XB[i])).sum(1),-1,1))).max())
        cs=(nn(Y)*nn(XB[i])).sum(1)
        for q in(0,1):
            m=ok&he[q]; hs=float((l1[m]/l0[m]).max()) if m.any() else 1.; fl_=float((cs[hf[q]]<0).mean()) if hf[q].any() else 0.
            if hs+20*fl_>hand[q][0]+20*hand[q][1]: hand[q]=[hs,fl_,i]
        ALLS[name]=max(ALLS.get(name,1.),s_)
        rr=np.where(ok,l1/np.maximum(l0,1e-6),0); cand=np.nonzero(rr>max(w[0],1.25))[0]; cand=cand[np.argsort(-rr[cand])]; s_=0.
        if len(cand):                                                          # judge only skin that can be seen: nothing worn within 8 cm outside it
            VN=np.zeros_like(Y); fn=np.cross(Y[F[:,1]]-Y[F[:,0]],Y[F[:,2]]-Y[F[:,0]]); [np.add.at(VN,F[:,k],fn) for k in range(3)]; VN=nrm(VN); bv=wrapbvh(c,X[i]); vis_=[]
            for j_ in cand:
                m_=(Y[E[j_,0]]+Y[E[j_,1]])/2; n_=nrm(VN[E[j_,0]]+VN[E[j_,1]])
                if bv.ray_cast(Vector(m_-n_*.012),Vector(n_),.092)[0] is None: s_=float(rr[j_]); l_=int(j_); break
        if s_>w[0] and A.get('dump'):
            cl=[(p_,sum(len(q.V) for q in c.parts[:k_])) for k_,p_ in enumerate(c.parts) if p_.m==CLOTH]; CF=np.concatenate([tri(q)+o_ for p_,o_ in cl for q in p_.F]); np.savez(A['dump']+'at_'+name+'.npz',V0=XB[i],V1=Y,F=np.concatenate([tri(q) for q in b.F]),X=X[i],CF=CF,at=(Y[E[l_,0]]+Y[E[l_,1]])/2,n=nrm(VN[E[l_,0]]+VN[E[l_,1]]),l=np.array([l0[l_],l1[l_],np.linalg.norm(b.R[E[l_,0]]-b.R[E[l_,1]])]))
        if s_>w[0]: w=(s_,d,i); WH[0]=c.h.names[int(b.W[E[l_,0]].argmax())]+' z%.2f'%b.R[E[l_,0],2]
        if False: w=(s_,d,i); WH[0]=c.h.names[int(b.W[E[np.nonzero(ok)[0][(l1[ok]/l0[ok]).argmax()],0]].argmax())]
    HAND[c.kind+' '+str(len(b.V))]=max(HAND.get(c.kind+' '+str(len(b.V)),((0,0,0),(0,0,0))),tuple(tuple(x) for x in hand)); HMAX.append(max(max((x[0]-1)/.8,x[1]/.02) for x in hand))
    if A.get('dump'): a=2*np.pi*w[2]/N_; Y=f['P'][:len(b.V)]+sum(f['a%d'%k][:len(b.V)]*math.cos(k*a)+f['b%d'%k][:len(b.V)]*math.sin(k*a) for k in range(1,K+1)); np.savez(A['dump']+'_'+c.kind+'_'+str(len(b.V))+'.npz',V=Y,F=np.concatenate([tri(q) for q in b.full]),knee=np.nonzero(kn)[0],st=np.array(w))
    return w
def verify(path,names):
    """open what was written and test it before it gets its real name"""
    with bpy.data.libraries.load(path,link=False) as (a,b): b.objects=list(a.objects)
    tot=0; worst=0
    for o in b.objects:
        if o.type=='MESH':
            V=np.empty(len(o.data.vertices)*3,np.float32); o.data.vertices.foreach_get('co',V); V=V.reshape(-1,3); sz=np.ptp(V,axis=0); assert np.isfinite(V).all() and sz.max()<4.2 and sz[2]>.8,'%s: bounding box %s'%(o.name,sz); assert 'rate' in o and 'speed' in o and 'K' in o,o.name+': loop data missing'; k=len([1 for q in o.data.materials if q]); assert k>=9,o.name+': materials'
        else: n=len(o.data.points); tot+=n
    print('VERIFY',os.path.basename(path),len(b.objects),'objects ok, hair points',tot); [bpy.data.objects.remove(o) for o in b.objects]
def unchanged():
    now=sums(); d=[k for k in SUMS if now.get(k)!=SUMS[k]]
    if d: raise SystemExit('Error: shared modules changed during the bake, nothing written: %s'%d)
POKE={}
post_free=lambda f:True
def write(name,c,frames,K,X0=None,**props_):
    """frames: list over one cycle of (M, tail shape fn, extra 4x4 or None)"""
    X0=skinseq(c,[f[0] for f in frames]) if X0 is None else X0; N_=len(frames); X=[];H=[]
    for i,(M,shape,post) in enumerate(frames):
        ph=2*np.pi*i/N_; Y=[c.skin(M,X0[i])]; TV,TF,nb=c.tail[0](M,ph,shape); Y.append(TV)
        if c.flag: FV,FF,fb=c.flag[0](M,ph); Y.append(FV)
        Y=np.concatenate(Y); S=None
        if c.strand: P,W,_=c.strand; n,k,_3=P.shape; S=c.h.deform(M,P.reshape(-1,3),np.repeat(W,k,0))
        if post is not None: Y=Y@post[0].T+post[1]; S=None if S is None else S@post[0].T+post[1]
        X.append(Y.astype(np.float32)); H.append(S)
    Fs=[];mi=[];cd=[];o=0
    def addf(F,m):
        for f in F:
            if len(f): Fs.append(np.asarray(f)+o); mi.append(np.full(len(f),m,np.int32))
    for p in c.parts: addf(p.F,p.m); cd.append(p.cd); o+=len(p.V)
    nt=c.tail[1]; addf(TF,FUR); cd.append(np.tile(v(1,0,1+c.tone),(nb,1))); o+=nb; addf([np.arange(3*nt).reshape(-1,3)],TUFT); cd.append(np.stack([np.ones(3*nt),np.tile([0,0,1.],nt),np.repeat(c.tail[2],3)+c.tone],1)); o+=3*nt
    if c.flag: addf(FF,WOOD); cd.append(np.tile(v(0,.5,1),(fb,1))); o+=fb; addf([c.flag[1]],FLAG); cd.append(c.flag[2]); o+=len(c.flag[2])
    R=np.concatenate([p.R for p in c.parts]+[np.random.RandomState(1).rand(o-sum(len(p.V) for p in c.parts),3)*.3]); X=np.stack(X); 
    zoff=0.
    if props_.pop('floor',False): z=np.percentile(X[:,:len(c.parts[0].V),2].min(1),10); X[...,2]-=z; zoff=z; H=[None if h is None else h-v(0,0,z) for h in H]
    def four(X):
        ph=2*np.pi*np.arange(N_)/N_; out={'P':X.mean(0)}
        for k in range(1,K+1): out['a%d'%k]=2/N_*np.tensordot(np.cos(k*ph),X,1); out['b%d'%k]=2/N_*np.tensordot(np.sin(k*ph),X,1)
        return out
    lag=np.concatenate([p.lag if p.lag is not None else np.zeros(len(p.V)) for p in c.parts]+[np.zeros(X.shape[1]-sum(len(p.V) for p in c.parts))]) if K>=4 else None
    def swing(f,i=slice(None)):
        """loose things follow the body late and overshoot: phase delay and extra bounce per vertex"""
        if lag is None: return f
        l=lag[i][:,None]
        for k in range(1,K+1): a,b_=f['a%d'%k],f['b%d'%k]; d=k*.62*l; g_=1+np.array([[.25,.35,.75]])*l; f['a%d'%k],f['b%d'%k]=(a*np.cos(d)-b_*np.sin(d))*g_,(a*np.sin(d)+b_*np.cos(d))*g_
        return f
    f=swing(four(X)); bad=0; b=c.parts[0]; nb_=len(b.V); XB=X[:,:nb_].copy()
    for tr in range(4 if b.full is not None else 0):                         # tuck the few skin vertices that still show through the wrap, until none do
        bad=0; BV=set()
        for i in range(N_): w=2*np.pi*i/N_; bad=max(bad,c.poke(sum((f['a%d'%k]*math.cos(k*w)+f['b%d'%k]*math.sin(k*w) for k in range(1,K+1)),f['P']))); BV.update(c.badv)
        if not bad: break
        i_=c.tuck(np.array(sorted(BV)),.011)
        for i,(M,shape,post) in enumerate(frames): Y=place(c,b,M,X0[i])[i_]; Y=Y if post is None else Y@post[0].T+post[1]; X[i,i_]=Y-v(0,0,zoff)
        g=four(X[:,i_])
        for k in f: f[k][i_]=g[k]
    st=crumple(c,f,XB,N_,K,X,name); STR[name]=st; WHERE[name]=WH[0]; POKE[name]=bad; me=bpy.data.meshes.new(name); tot=np.concatenate([np.full(len(q),q.shape[1],np.int32) for q in Fs]); V=f['P'].astype(np.float32); me.vertices.add(len(V)); me.vertices.foreach_set('co',V.ravel()); me.loops.add(int(tot.sum())); me.polygons.add(len(tot)); me.loops.foreach_set('vertex_index',np.concatenate([q.ravel() for q in Fs]).astype(np.int32)); me.polygons.foreach_set('loop_start',np.concatenate([[0],np.cumsum(tot)[:-1]]).astype(np.int32)); me.update(calc_edges=True); me.polygons.foreach_set('use_smooth',np.ones(len(tot),bool)); [me.materials.append(m) for m in mats]; me.polygons.foreach_set('material_index',np.concatenate(mi))
    ob=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(ob); attr(ob,'cd',np.concatenate(cd),'FLOAT_VECTOR'); attr(ob,'rest',R,'FLOAT_VECTOR'); [attr(ob,k,d,'FLOAT_VECTOR') for k,d in f.items() if k!='P']; ob['K']=K; objs=[ob]; o0=sum(len(p.V) for p in c.parts); ob['tail']=[o0,len(c.tail[3]),(nb-2)//len(c.tail[3])]
    if props_.get('flag'): q=np.mean([c.h.at(f_[0],'wrist.R',c.grip('R')[0]) for f_ in frames],0); ob['hand']=[float(x) for x in q-v(0,0,zoff)]
    for k,d in props_.items(): ob[k]=d
    if '_ram' in name: q=np.mean([shoulderpoint(c,f_[0]) for f_ in frames],0); ob['sole']=[float(x) for x in Rz(math.pi)@q]; log(name,'foot rests at',q.round(3),'moves mm',(1000*np.ptp([shoulderpoint(c,f_[0]) for f_ in frames],axis=0)).round(1))
    if c.curves:
        S3.attach(ob,c.h,c.kind,c.S)
        for j,cu in enumerate(c.curves): cu.name='%s_cu%d'%(name,j); ho=bpy.data.objects.new(cu.name,cu); bpy.context.scene.collection.objects.link(ho); objs.append(ho)
        n_=sum(len(q.points) for q in c.curves); log('strands',name,[len(q.curves) for q in c.curves],'points',n_)
        if n_>BUDGET: raise SystemExit('Error: %s has %d hair points, budget %d'%(name,n_,BUDGET))
    ob['kind']=c.kind
    if c.strand:
        P,W,scd=c.strand; n,k,_3=P.shape; f=four(np.stack(H)); cu=bpy.data.hair_curves.new(name+'_fur'); cu.add_curves([k]*n); cu.points.foreach_set('position',f['P'].astype(np.float32).ravel()); t=np.linspace(0,1,k); cu.points.foreach_set('radius',np.tile(.00055*(1-.8*t),n).astype(np.float32)); a=cu.attributes.new('cd','FLOAT_VECTOR','POINT'); a.data.foreach_set('vector',np.stack([np.ones(n*k),np.tile(t,n),np.repeat(scd[:,1],k)],1).astype(np.float32).ravel())
        for q,d in f.items():
            if q!='P': a=cu.attributes.new(q,'FLOAT_VECTOR','POINT'); a.data.foreach_set('vector',d.astype(np.float32).ravel())
        cu.materials.append(mats[TUFT]); ho=bpy.data.objects.new(name+'_fur',cu); bpy.context.scene.collection.objects.link(ho); ob['fur']=name+'_fur'; objs.append(ho)
    log(name,'faces',len(tot),'tris',int((tot-2).sum()),'poke',bad); return objs
# ------------------------------------------------------------------ mocap runs
def loops():
    f=ROOT+'/lib/crowd/clips.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    import army; L=[]
    for e,name,s,Lg,sp,sw,A_,Q,leg in army.loops(ROOT+'/assets/bvh',16): L.append(dict(err=e,name=name,s=0,L=Lg,sp=sp,A=A_[max(s-Lg,0):s+Lg+2],off=min(s,Lg),d=(Q['pel'][s+Lg]-Q['pel'][s])[:2],leg=leg,keys=list(army.MAP)))
    pickle.dump(L,open(f,'wb')); return L
def runframes(c,clip,mode,NP=16,seed=0):
    rs=np.random.RandomState(seed); A_,L,o,keys=clip['A'],clip['L'],clip['off'],clip['keys']; hd=nrm(np.append(clip['d'],0)); ang=np.arctan2(hd[0],-hd[1]); Rm=Rz(-ang); J=c.J; h=c.h; l=np.linalg.norm; k=(l(J['l-knee']-J['l-upper-leg'])+l(J['l-ankle']-J['l-knee']))/clip['leg']; B0=basis(v(1,0,0),v(0,0,1)); out=[]; fr=[]
    o_,ac,h0,pn0=c.grip('R'); s0=np.sign(np.cross(h0,pn0)@ac)
    for i in range(NP):
        u=i/NP; f=o+u*L; f0=int(f); a=A_[f0]*(1-(f-f0))+A_[f0+1]*(f-f0); w=sm(.72,1.,u); a=a*(1-w)+A_[max(f0-L,0)]*w if f0-L>=0 else a+(A_[o]-A_[o+L])*u; q={kk:Rm@a[j] for j,kk in enumerate(keys)}; fr.append(q)
    for i,q in enumerate(fr):
        ph=2*np.pi*i/NP; lat=nrm(q['hipL']-q['hipR']); up=nrm(q['neck']-(q['hipL']+q['hipR'])/2); Rp=basis(lat,up)@B0.T; ls=nrm(q['shoL']-q['shoR']); Rc=basis(ls,up)@B0.T@eul(13,0,0); Rh=eul(6,0,0)@eul(0,8*math.sin(ph+seed),0)
        p=dict(pos=v(q['pel'][0]*k,q['pel'][1]*k,q['pel'][2]*k),Rp=Rp,Rc=Rc,Rh=Rh,jaw=(10+8*(seed%2)) if c.head!='broad' else 7)
        for s,sg in(('L',1),('R',-1)):
            f=nrm(q['wri'+s]-q['elb'+s]); p['arm'+s]=(q['elb'+s]-q['sho'+s]+v(sg*.03,0,0),f,f,nrm(-sg*Rc[:,0]+v(0,0,-.2)),.75,0); fd=nrm(q['ball'+s]-q['ank'+s]); b0=nrm(J[s.lower()+'-foot-1']-J[s.lower()+'-ankle']); p['leg'+s]=(q['kne'+s]-q['hip'+s],q['ank'+s]-q['kne'+s],align(b0,v(1,0,0),fd,nrm(lat*v(1,1,.3))),0)
        def carry(a,u_=None,f_=None):
            a=nrm(a); u0,f1=p['armR'][0],p['armR'][1]; u0=u0 if u_ is None else Rc@v(*u_); f1=f1 if f_ is None else Rc@v(*f_); f1=nrm(f1); hh=nrm(f1-a*(f1@a)*.92); hh=nrm(hh-a*(hh@a)); p['armR']=(u0,f1,hh,s0*np.cross(a,hh),(.8,.9,.9,.9,.9),0)
        sw=math.sin(ph+rs.uniform(-.4,.4)*0+seed); 
        if mode=='carry': carry(v(-.12,-.75,.65))
        elif mode=='raise': p['clavR']=(22,4); carry(v(-.62,.22*sw-.12,.88),(-.80,-.18-.15*sw,.42),(-.12,-.34+.25*sw,.93))
        elif mode=='shoulder': carry(v(-.42,.62,.70),(-.42,-.40,-.80),(-.05,-.74,.66))
        elif mode=='spear': carry(v(0,-.97,.18+.06*sw),(-.45,.45,-.75),(-.02,-.88,-.12))
        elif mode=='flag': carry(v(0,.1,1),(-.30,-.55,-.76),(.18,-.78,.45+.08*sw))
        if c.kindleft=='shield': g=c.grip('L'); sL=np.sign(np.cross(g[2],g[3])@g[1]); a=v(0,.12,1); hh=nrm(v(-.93,-.36,0)); p['armL']=(Rc@v(.42,-.52,-.74),Rc@v(-.72,-.62,.30),hh,sL*np.cross(a,hh),.8,0)
        def shape(p0,Rp_,s,phh,L,q_=(rs.uniform(-.4,.4) if i==0 else 0)):
            b=(seed*37%100)/100; bk=Rp_@v(0,1,0); S_=seed%3; up=v(0,0,1); sd=v(1,0,0); ds=L/(len(s)-1); a0=-.75; C=[p0]
            for j in range(1,len(s)):
                t=s[j]; an=a0+({0:3.9*t**1.25,1:3.0*math.sin(t*3.3)*(1-.25*t)+1.2*t,2:2.0*t+4.6*max(0,t-.62)**1.2*2.2}[S_]); an+=.22*t*math.sin(2*phh-4*t); side=1 if seed%2 else -1; lt=side*((.75+.5*b)*math.sin(min(t*1.9,1.6))-1.5*max(0,t-.60)*(1 if S_==1 else .2))+.30*t*math.sin(phh-3.2*t); an=an*.62-.10; C.append(C[-1]+nrm(bk*math.cos(an)*(1 if an<2.2 else 1)+up*math.sin(an)+sd*lt)*ds)
            return np.array(C)
        out.append((h.pose(p),shape,None))
    return out,clip['sp']*k,120./L
# ------------------------------------------------------------------ climbing / holding poses. wall in front of the figure at y=WY, pelvis near origin
WY=-.27; UPZ=v(0,0,1)
def tailcurve(d1,d2,cl,side,seed):
    """leaves the pelvis, bends toward d1 then d2 and curls at the end"""
    def f(p0,Rp,s,ph,L):
        n=len(s); C=[p0]; d0=Rp@v(0,.8,-.35); ds=L/(n-1); ax=nrm(np.cross(d2,v(*side))+1e-6)
        for j in range(1,n):
            t=s[j]; d=nrm(nrm(d0)*max(0,1-t*3.2)+nrm(v(*d1))*math.sin(min(t*2.2,math.pi))*1.0+nrm(v(*d2))*max(0,t-.3)*1.9); ang=cl*max(0,t-.55)**1.3; c,s_=math.cos(ang),math.sin(ang); d=d*c+np.cross(nrm(v(*side)),d)*s_+nrm(v(*side))*(nrm(v(*side))@d)*(1-c); d=d+.16*t*v(math.sin(ph-3*t+seed),.4*math.cos(ph-2*t),math.sin(ph-3*t+seed+1.3)); C.append(C[-1]+nrm(d)*ds)
        return np.array(C)
    return f
TOPFACE=(3.0,-.12)                                                          # facing of the two bearers, shared with crowd3.toplist
def shoulderpoint(c,M):
    """top of the left shoulder on the posed skin: where Ram's foot presses"""
    X=rig(c).deform(M); w=sum(c.BW[:,c.h.bi[n]] for n in('clavicle.L','shoulder01.L','upperarm01.L','spine01') if n in c.h.bi); a=c.h.at(M,'upperarm01.L',c.h.head0['upperarm01.L']); k=np.nonzero((w>.55)&(np.hypot(X[:,0]-a[0]*.92,X[:,1]-a[1])<.055))[0]; return X[k[X[k,2].argsort()[-14:]]].mean(0)
def ankles():
    """ankle relative to the contact point under each of Ram's feet, in the bearer's own frame before the final half turn"""
    sys.path.insert(0,ROOT+'/v3'); import ram; h=ram.human(); f=ram.feet(700); B=ram.pose_one(700)[0]; o=[]
    for k,ang in zip('RL',TOPFACE): A_=(B[h.bi['foot.'+k]]@np.append(h.J[k.lower()+'-ankle'],1))[:3]; o.append(Rz(math.pi)@Rz(math.pi/2-ang)@(A_-np.array(f[k][0]))/1.14)
    return o
def holdframes(c,fam,seed,NP=8,_grab=None):
    rs=np.random.RandomState(500+seed); U_=rs.uniform; out=[]; I=np.eye(3); g=U_(0,6.28); hi='L' if rs.rand()<.5 else 'R'; Z=-c.J['l-ankle'][2]
    yaw,rol,pit=U_(-22,22),U_(-14,14),U_(-4,14); cy,cr,cp=yaw*.3+U_(-14,14),U_(-12,12),U_(-6,8); hy,hp=U_(-48,48),U_(-42,-8); X={k:U_(0,1) for k in 'abcdefghij'}; post=None
    td=(( .1,.6,-1),(0,.5,1)) if rs.rand()<.35 else ((U_(-1,1),.45,U_(-.9,.2)),(U_(-1.,1.),.35,U_(-.2,1.))); tl=tailcurve(td[0],td[1],U_(3,9),(0,1,0) if rs.rand()<.6 else (1,0,.3),seed)
    if rs.rand()<(.62 if seed<60 else .15) and fam not in('ram','top'): a_=U_(-.9,.9); td=((a_*.5,-.10,-1),(a_*1.3,.05+.25*U_(0,1),-.35+.9*U_(0,1))); tl=tailcurve(td[0],td[1],U_(1.5,4),(0,1,0),seed)          # most tails hang along the pile
    if fam=='ram':                                                           # set in screen terms: a big C at the left of the summit, a long S at its right
        i_=seed-60; W_=Rz(math.pi)@Rz(math.pi/2-TOPFACE[i_]); d_=lambda *a:tuple(W_@v(*a)); tl=tailcurve(d_(1.1,-.55,-.10),d_(1.1,-.1,.30),2.0,d_(0,1,0),seed) if i_==0 else tailcurve(d_(-1.2,.42,-.28),d_(-.8,-.15,.60),11.,d_(0,1,0),seed)
    if fam in('back','top','ram'): post=(Rz(math.pi),v(0,0,0))
    for i in range(NP):
        ph=2*np.pi*i/NP; s1,c1,s2=math.sin(ph+g),math.cos(ph+g),math.sin(2*ph+g); H={};F={}; p={}; el=v(.012*c1,.008*s1,.022*s1)
        if fam=='climb':
            p=dict(pos=v(0,.0,0)+el,Rp=eul(pit+2*s1,yaw,rol),Rc=eul(cp-3*s1,cy,cr+2*c1),Rh=eul(hp+5*s2,hy+9*c1,U_(0,0)),jaw=8)
            for q,sg in(('L',1),('R',-1)):
                up=q==hi; a='a' if up else 'b'; x=sg*(.08+.22*X[a]) if up else sg*(.24+.18*X[a]); z=(.80+.16*X['c']) if up else (.30+.22*X['d']); H[q]=(v(x,WY+.035+(.0 if up else .03),z),v(sg*1.,.45,-.7),v(-sg*.15,-.25,1),v(0,-1,-.25),(.4,.45,.5,.5,.55),.4); p['clav'+q]=(24,8) if up else (4,10)
                fu=q!=hi; F[q]=(v(sg*(.20+.12*X['e']),WY+.10,-.34-.12*X['f']) if fu else v(sg*(.09+.12*X['g']),WY+.13,-.72),v(sg*1.,-.35,.35),eul(8 if fu else 22,sg*(42 if fu else 22),0),-18)
        elif fam=='hug':
            p=dict(pos=v(0,-.03,0)+el*.8,Rp=eul(6+2*s1,yaw*.6,rol*1.5),Rc=eul(9-2*s1,yaw*.5,rol),Rh=eul(-10-8*X['h']+4*s2,(60 if X['a']>.5 else -60)+6*c1,0),jaw=4)
            for q,sg in(('L',1),('R',-1)): z=.36+.42*X['b' if q=='L' else 'c']; H[q]=(v(sg*(.40+.10*X['d']),WY-.04,z),v(sg*.8,1.,-.2),v(-sg*.05+sg*.55,-.55,.5),v(-sg*.35,-1,0),(.4,.5,.5,.5,.5),.5); p['clav'+q]=(10,24); F[q]=(v(sg*(.27+.09*X['e']),WY+.05,-.38-.28*X['f' if q=='L' else 'g']),v(sg*1,-.1,.4),eul(5,sg*55,0),-15)
        elif fam=='twist':
            sg0=1 if hi=='L' else -1; p=dict(pos=v(0,.02,0)+el,Rp=eul(4,-sg0*26+yaw*.3,rol*.5),Rc=eul(2,-sg0*(58+14*X['a'])+3*s1,sg0*8),Rh=eul(-16*X['b']+4*s2,-sg0*(80+20*X['c'])+8*c1,0),jaw=16)
            for q,sg in(('L',1),('R',-1)):
                if q==hi: H[q]=(v(sg*.10,WY+.03,.74+.16*X['c']),v(sg*1.,.4,-.6),v(-sg*.1,-.25,1),v(0,-1,-.2),.5,.3); p['clav'+q]=(24,0)
                else: r=X['d']; H[q]=(v(sg*(.42+.10*r)+.03*s1,.10+.24*X['e']+.03*c1,.62-.42*r+.04*s2),v(sg*.4,1.,-.8),nrm(v(sg*.8,.45,.45-.8*r)),v(sg*.2,-.25,-1),(.2,.25,.3,.35,.4),.8); p['clav'+q]=(14,-4)
                F[q]=(v(sg*(.16+.10*X['f']),WY+.11,-.70+(.0 if q==hi else .30*X['g'])),v(sg*.9,-.5+.1,.3),eul(12,sg*30-sg0*8,0),-15)
        elif fam=='back':                                                   # back to the pile, bearing the row above: built with the wall at +Y
            p=dict(pos=v(0,.06,-.07-.06*X['a'])+el*1.2,Rp=eul(-4+3*s1,yaw*.5,rol*.6),Rc=eul(6*X['b']-2*s1,yaw*.8,rol*.4),Rh=eul(-22*X['c']+10+4*s2,hy*.6+7*c1,0),jaw=12*X['d'])
            for q,sg in(('L',1),('R',-1)):
                m=X['e' if q=='L' else 'f']
                if m>.35: H[q]=(v(sg*(.31+.10*X['g']),-.02+.04*m,.70+.08*m),v(sg*1.,-.55,-.2),nrm(v(sg*.45,.55,.45)),nrm(v(-sg*.1,.15,1)),.25,.6); p['clav'+q]=(26,0)
                else: H[q]=(v(sg*(.36+.06*m),.12,-.02+.20*m),v(sg*.55,1.,.15),nrm(v(sg*.35,.10,-.95)),nrm(v(-sg*.2,1,0)),.30,.5); p['clav'+q]=(4,-8)
                F[q]=(v(sg*(.14+.10*X['h']),-.05+.10*X['i' if q=='L' else 'j'],-.74),v(sg*.55,-1,0),eul(6,sg*24,0),0)
        elif fam=='squat':
            p=dict(pos=v(0,.0,-.24)+el,Rp=eul(16+2*s1,yaw,rol*.5),Rc=eul(22-3*s1,cy,cr*.5),Rh=eul(-22+4*s2,hy+8*c1,0),jaw=6)
            for q,sg in(('L',1),('R',-1)): H[q]=(v(sg*(.22+.12*X['b']),WY-.02,.02+.42*X['c' if q=='L' else 'd']),v(sg*1,.5,-.2),nrm(v(sg*.1,-.6,.6 if X['c']>.4 else -.4)),v(0,-1,-.4),.45,.4); F[q]=(v(sg*(.24+.06*X['e']),-.10,-.70),v(sg*.9,-1,.5),eul(10,sg*38,0),0)
        elif fam=='hang':
            p=dict(pos=v(0,.02,-.05)+el*1.5+v(.03*c1,0,0),Rp=eul(-6+4*s1,yaw,rol+4*c1),Rc=eul(-2,cy,cr*.6),Rh=eul(-30+4*s2,hy*.5,0),jaw=16)
            for q,sg in(('L',1),('R',-1)): H[q]=(v(sg*(.25+.10*X['a']),WY+.03,.74+.08*X['b' if q=='L' else 'c']),v(sg*1,.2,-.8),v(0,-.25,1),v(0,-1,-.3),.65,.2); p['clav'+q]=(28,0); F[q]=(v(sg*(.12+.10*X['d']),WY+.16+.10*X['e' if q=='L' else 'f'],-.50-.18*X['g' if q=='L' else 'h']),v(sg*.7,-1,.2),eul(28,sg*20,0),-10)
        elif fam in('top','ram'):                                            # upright bearer; hands clasp a shin standing on the shoulders
            t=fam=='ram'; el=el*(.25 if t else .7); p=dict(pos=v(0,.0,-.03)+el if not t else v(0,.10,-.20)+el,Rp=eul(-2+1.5*s1,yaw*.5,rol*.3) if not t else eul(20+s1,yaw*.3,0),Rc=eul(-3-1.5*s1,yaw*.5,rol*.3) if not t else eul(24-s1,yaw*.3,-4),Rh=eul(-6-18*X['a']+3*s2,(hy*.5)+5*c1,0) if not t else eul(10+2*s2,-24+4*c1,-10),jaw=14)
            for q,sg in(('L',1),('R',-1)):
                a=UPZ; hh=nrm(v(-sg*.75,.25,0)); gg=c.grip(q); s0=np.sign(np.cross(gg[2],gg[3])@gg[1])
                if t:                                                         # foot on the left shoulder, both hands locked round ankle and instep
                    A_=_grab if _grab is not None else v(.18,-.10,.46)
                    if q=='L': hd=nrm(v(-.30,.80,.25)); H[q]=(A_+v(.050,.0,.012)-hd*.070,v(.42,-.45,-1.),hd,nrm(v(-1,-.35,-.05)),(.45,.6,.65,.65,.65),.1); p['clavL']=(20,3)
                    else: hd=nrm(v(.90,.12,.22)); H[q]=(A_+v(.0,-.052,-.020)-hd*.072,v(-.45,-.60,-1.),hd,nrm(v(-.12,1,-.05)),(.45,.6,.65,.65,.65),.1); p['clavR']=(20,16)
                elif q==hi: H[q]=(v(sg*(.17 if t else .20),-.05,.66+.10*X['b' if q=='L' else 'c']),v(sg*1.,-.45,-.1),hh,s0*np.cross(a,hh),(.5,.6,.6,.6,.6),0); p['clav'+q]=(24,6)
                else: H[q]=(v(sg*.36,-.20,.08+.18*X['d']),v(sg*.9,.7,-.5),nrm(v(-sg*.05,-.95,.25)),nrm(v(0,-.25,-1)),.3,.4)
                F[q]=(v(sg*(.13+.05*X['e']),.02-.06*X['f' if q=='L' else 'g'],-.735),v(sg*.35,-1,0),eul(4,sg*24,0),0)
        if fam=='ram' and _grab is None: M=c.solve(p,H,F); return holdframes(c,fam,seed,NP,shoulderpoint(c,M)+ankles()[seed-60])
        p['jaw']=min(p.get('jaw',0),8 if c.head=='broad' else 14); out.append((c.solve(p,H,F),tl,post))
    return out
def climbframes(c,seed,NP=16):
    """climbs in place; the instance moves up by STEP metres per cycle"""
    rs=np.random.RandomState(900+seed); out=[]; ST=.50; tl=tailcurve((rs.uniform(-.8,.8),.5,-.6),(rs.uniform(-1,1),.4,.8),6,(0,1,0),seed)
    def trav(u,duty=.68):                                                    # +.5..-.5 gripping, then swing back
        u=u%1.; return (.5-u/duty,0.) if u<duty else (-.5+sm(0,1,(u-duty)/(1-duty)),math.sin(math.pi*(u-duty)/(1-duty)))
    for i in range(NP):
        u=i/NP; ph=2*np.pi*u; s1=math.sin(ph); p=dict(pos=v(.035*s1,.015*math.cos(2*ph),.02*math.sin(2*ph)),Rp=eul(8,6*s1,9*s1),Rc=eul(4,-9*s1,-9*s1),Rh=eul(-30+4*math.cos(2*ph),10*s1,0),jaw=10); H={};F={}
        for q,sg,o in(('L',1,0.),('R',-1,.5)):
            z,l=trav(u+o); H[q]=(v(sg*(.27+.03*l),WY+.02+.10*l,.70+z*ST),v(sg*1,.25,-1.),v(-sg*.1,-.25+.1*l,1),v(0,-1,-.2),.5-.3*l,.3); p['clav'+q]=(14+16*z,4); z,l=trav(u+o+.45); F[q]=(v(sg*.19,WY+.12+.07*l,-.52+z*ST),v(sg*1.,-.3,.3),eul(14,sg*36,0),-18+20*l)
        out.append((c.solve(p,H,F),tl,None))
    return out,ST
# ------------------------------------------------------------------ catalogue
FAM=['climb']*8+['hug']*5+['twist']*4+['back']*5+['squat']*2+['hang']*2; KN=KINDS
def catalogue():
    J=[]
    for i,f in enumerate(FAM):
        k=KN[(i*3+i//5)%5]; J.append(('T1_%02d_%s'%(i,f),k,1,'hold',f,dict(style='dhoti' if i%3 else 'kilt',arm=(1,0,2,1,3,0)[i%6],seed=i,strap=i%4!=1)))
    for i in range(3): J.append(('C1_%02d'%i,KN[i],1,'climb',None,dict(style='dhoti',arm=i,seed=40+i)))
    for i,(f,k,a) in enumerate([('ram','red',0),('ram','curly',1),('top','black',1),('top','elder',0),('climb','blond',0),('climb','red',2),('hug','curly',1),('twist','blond',1),('back','black',2)]): J.append(('T2_%02d_%s'%(i,f),k,2,'hold',f,dict(style='dhoti' if i%2 else 'kilt',arm=a,seed=60+i)))
    CH_=dict(  # name: (kind, weapon, left, armour, maker args)
        s00=('red','gada',None,2,dict(m='dash',mode='raise',lean=16)), s01=('curly','gada',None,1,dict(m='dash',mode='shoulder',lean=14,rate=1.65,lift=.92)),
        s02=('blond','spear','shield',2,dict(m='dash',mode='spear',lean=13,rate=1.80,reach=1.04)), s03=('red','spear',None,1,dict(m='dash',mode='shoulder',lean=13,rate=1.7,reach=1.08)),
        s04=('elder','sword','shield',2,dict(m='dash',mode='raise',lean=13,rate=1.6,lift=.85,reach=.95)), s05=('black','branch',None,0,dict(m='dash',mode='raise',lean=21,rate=1.62,bob=1.5,reach=1.12)),
        s06=('blond','axe',None,1,dict(m='dash',mode='carry',lean=18,rate=1.88,lift=1.08,pump=1.15)), s07=('red','sword',None,1,dict(m='dash',mode='carry',lean=17,rate=1.83,reach=1.10,lift=1.05,pump=1.25)),
        s08=('black',None,None,0,dict(m='dash',mode='',lean=21,rate=1.7,reach=1.12,lift=1.1,pump=1.2,bob=1.5)), f00=('curly',None,None,2,dict(m='dash',mode='flag',lean=9,rate=1.55,reach=.92,lift=.85)), f01=('blond',None,None,1,dict(m='dash',mode='flag',lean=13,rate=1.7,lift=.95)),
        j00=('elder','gada',None,3,dict(m='dash',mode='carry',lean=6,rate=1.38,reach=.80,lift=.66,pump=.80)), j01=('curly','gada',None,1,dict(m='sprint',name='16_46',mode='raise',lean=12,amp=1.12,knee=1.0,mirror=True)),
        l00=('blond',None,None,0,dict(m='leap',H=1.05,rate=1.0)), l01=('red','sword',None,1,dict(m='leap',H=.85,rate=1.08,mode='w',spread=.9)), q00=('black',None,None,0,dict(m='quad')), q01=('curly',None,None,1,dict(m='quad',rate=1.6,sp=4.9)),
        w00=('elder','gada',None,2,dict(m='shout')), w01=('red','spear','shield',2,dict(m='shout',rate=.8)))
    for i,(n,(k,w,l,a,mk)) in enumerate(CH_.items()):
        kw=dict(style='dhoti',arm=a,weapon=w,left=l,seed=80+i,flag=n[0]=='f')
        for lv,pre in((1,'R1'),(0,'R0')): J.append(('%s_%s'%(pre,n),k,lv,'charge',mk,kw))
        if n in('s00','s02','s04','s05','s06','s08','f00','j01','l00','w01'): J.append(('R2_'+n,k,2,'charge',mk,kw))
    return J
SKINS={}
def shared(key,c,fn):
    """motion and posed skins of one people + action are computed once for all detail levels"""
    if key not in SKINS: r=fn(); r=(settle(c,r[0]),*r[1:]); SKINS[key]=(r,skinseq(c,[f[0] for f in r[0]]))
    return SKINS[key]
def make(job,clips):
    name,k,lv,typ,arg,kw=job; c=kit(k,lv,**kw); c.kindleft=kw.get('left')
    if typ=='hold': f=settle(c,holdframes(c,arg,kw['seed'])); return write(name,c,f,2,rate=1/(2.6+(kw['seed']*37%17)/10),speed=0.)
    if typ=='climb': f,st=climbframes(c,kw['seed']); f=settle(c,f); return write(name,c,f,3,rate=.55,speed=.55*st)
    a=dict(arg); m=a.pop('m'); 
    if m in('sprint','dash','shout'): a['shield']=kw.get('left')=='shield'
    if m=='shout': a['weapon']=bool(kw.get('weapon'))
    (f,sp,rate),X0=shared((k,kw['seed'],m),c,lambda:dict(sprint=sprint,dash=dash,leap=leap,quad=quad,shout=shout)[m](c,seed=kw['seed'],**a)); log(name,m,'ground speed %.2f m/s, %.2f cycles/s'%(sp,rate)); return write(name,c,f,5,X0=X0,rate=rate,speed=sp,floor=m!='shout',flag=int(kw['flag']),act=name.split('_')[1][0])
if __name__=='__main__':
    objs={}
    for j in catalogue():
        if ONLY and not any(j[0].startswith(o) for o in ONLY): continue
        objs.setdefault(j[0][:2],[]).extend(make(j,None)); unchanged()
    print('hidden skin included:',{k:round(x,2) for k,x in ALLS.items()}); print('KNEES (visible skin) worst stretch, crease deg, phase, place:',{k:(round(a,2),round(b),c_,WHERE[k]) for k,(a,b,c_) in sorted(STR.items(),key=lambda q:-q[1][0])[:8]})
    print('HANDS worst (stretch, share of flipped faces, phase) left/right:',{k:[(round(x[0],2),round(x[1],4),x[2]) for x in q] for k,q in HAND.items()})
    from collections import Counter
    print('HANDS excused edges (over 1.8 against the untucked length only), all loops and phases:',{k:(len(x),dict(Counter(x.values()))) for k,x in EXC.items()})
    if max(HMAX)>1.:                                                     # limits: 1.8 stretch, 2 percent flipped faces
        raise SystemExit('Error: crumpled hands, nothing written')
    wrong=[k for k,q in STR.items() if q[0]>float(A.get('maxstretch',1.8))]
    if wrong: raise SystemExit('Error: crumpled knees, nothing written: %s'%wrong)
    print('POKE total',sum(POKE.values()),{k:v_ for k,v_ in POKE.items() if v_})
    unchanged(); print('built from',SUMS)
    for k,L in objs.items(): out=OUT%k if '%s' in OUT else OUT; tmp=out+'.part'; bpy.data.libraries.write(tmp,set(L if '%s' in OUT else sum(objs.values(),[])),fake_user=True,compress=False); verify(tmp,L); os.replace(tmp,out); log('wrote',out,os.path.getsize(out)//2**20,'MB',len(L))
