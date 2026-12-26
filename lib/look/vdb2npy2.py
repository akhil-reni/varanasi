"""inside Blender: project Mantaflow frames along depth. args: simdir out.npy f0 f1"""
import sys,glob,numpy as np,openvdb
d,out,a,b=sys.argv[sys.argv.index('--')+1:]; F=[];D=[]
for f in range(int(a),int(b)+1):
    p=glob.glob(f'{d}/data/*{f:04d}.vdb')[0]; g={x.name:x for x in openvdb.readAll(p)[0]}
    if f==int(a): print({k:(x.evalActiveVoxelBoundingBox(),x.background) for k,x in g.items()})
    def arr(n):
        x=g[n]; lo,hi=(0,0,0),(R-1)
        A=np.zeros(R,np.float32); x.copyToArray(A,ijk=(0,0,0)); return A
    if f==int(a): bb=[x.evalActiveVoxelBoundingBox()[1] for k,x in g.items() if x.evalActiveVoxelBoundingBox()[1][0]>0]; R=np.array(bb).max(0)+1; R=np.array([max(R),R[1],R[2]]) ; print('res',R)
    fl=arr('flame') if 'flame' in g else arr('flames'); de=arr('density')
    # oblique view from ~20 deg above: far rows land higher, so the bed has depth and no straight base line; sub-cell shift, linear
    def shear(A):
        O=np.zeros_like(A); n=A.shape[1]
        for j in range(n):
            s=(j)*.34; k=int(s); w=s-k; O[:,j,k:]+=A[:,j,:A.shape[2]-k]*(1-w); O[:,j,k+1:]+=A[:,j,:A.shape[2]-k-1]*w
        return O
    sm=lambda A:np.pad(A,((0,0),(0,0),(1,1)),'edge')[:,:,:-2]*.25+A*.5+np.pad(A,((0,0),(0,0),(1,1)),'edge')[:,:,2:]*.25
    fl=shear(sm(sm(fl))); de=shear(de)
    F.append(np.stack([fl.sum(1).T,(fl**2).sum(1).T,(fl*np.exp(-np.cumsum(de,1)*.05)).sum(1).T],-1)); D.append(np.stack([de.sum(1).T,(de*np.linspace(1,-1,de.shape[1])[None,:,None]).sum(1).T],-1))
np.savez(out,F=np.array(F,np.float16),D=np.array(D,np.float16)); print(np.array(F).shape,np.array(F).max((0,1,2)),np.array(D).max((0,1,2)))
