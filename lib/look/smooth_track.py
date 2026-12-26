"""camera-dependent finishing data for the smoothed camera (v2/cam2_smooth.py). The world stays as it was (glow direction, arrow head); only its place on screen follows the new camera.
Writes campitch_smooth.npy, sun_smooth.npz, fx_smooth.npz, ram_charge_smooth.npz beside the old files, which stay untouched."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import sys,importlib.util,numpy as np
R=(LANKA+'/'); sys.path[:0]=[R+'v3/late_final2',R+'v3',R+'v2',R+'src']; L=R+'lib/look/'
def ld(n,p): s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
A,B=ld('camA',R+'v2/cam2.py'),ld('camB',R+'v2/cam2_smooth.py'); N=720
assert np.abs(np.load(L+'campitch.npy')-A.CAM[:,4]).max()<1e-6
np.save(L+'campitch_smooth.npy',B.CAM[:,4])
def move(i,px,py,d):
    p=A.U(i/24.,px,py,d); a,b=A.P(i/24.,p),B.P(i/24.,p); return b[0]-a[0],b[1]-a[1]
z=dict(np.load(L+'sun.npz')); D=np.array([move(i,z['px'][i],z['py'][i],1e6) for i in range(N)]); z['px']=z['px']+D[:,0]; z['py']=z['py']+D[:,1]; np.savez(L+'sun_smooth.npz',**z); print('sun moved at most %.2f px (960), over 338-549 %.2f'%(np.abs(D).max(),np.abs(D[337:549]).max()))
sys.modules['cam2']=B; import ram; nock=np.asarray(ram.nock()); F=dict(np.load(L+'fx.npz')); SUN=A.nrm(A.v(0,np.cos(np.radians(3.6)),np.sin(np.radians(3.6))))
old=np.array([A.P(i/24.,nock[i]) for i in range(N)]); new=np.array([B.P(i/24.,nock[i]) for i in range(N)]); so=np.array([A.P(i/24.,A.CAM[i,:3]+SUN*1e5) for i in range(N)]); sn=np.array([B.P(i/24.,B.CAM[i,:3]+SUN*1e5) for i in range(N)])
k=slice(684,720); print('arrow head in fx.npz against old / new camera, px:',np.abs(F['ah'][k,:2]-old[k,:2]).max().round(3),np.abs(F['ah'][k,:2]-new[k,:2]).max().round(3))
F['ah']=new; F['sun']=sn; np.savez(L+'fx_smooth.npz',**F)
C=dict(np.load(R+'lib/ram_charge.npz')); print('ram_charge',{a:C[a].shape for a in C}); C['px']=C['px']+(new-old)[:,:C['px'].shape[1]]; np.savez(L+'ram_charge_smooth.npz',**C); print('arrow moved on screen at most %.2f px at 685-720'%np.abs((new-old)[k,:2]).max())
