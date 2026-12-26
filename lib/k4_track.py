"""points of the clip's figure, 1280x720 px: hand-read keys + patch tracking between them. python3 lib/k4_track.py -> lib/kumbha4_track.npz (frames 340..720)"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/')+a for a in('lib','v2','src')]
import numpy as np; from PIL import Image; from core import pchip; from scipy.ndimage import gaussian_filter1d as G1
N=['TL','TR','BR','BL','eR','eL','top','hp','kR','aR','fR']
R={372:[(928,166),(1003,167),(1005,197),(928,198),(933,202),(1005,207),(970,198),(966,268),(953,284),(968,296),(971,306)],
395:[(840,165),(913,170),(914,198),(840,198),(846,203),(913,208),(880,198),(876,267),(862,285),(877,298),(880,308)],
415:[(806,157),(880,163),(882,190),(806,190),(812,196),(879,203),(846,190),(840,262),(826,280),(843,294),(846,306)],
440:[(802,156),(876,162),(879,190),(802,191),(808,194),(877,205),(843,190),(834,262),(818,282),(840,299),(843,311)],
480:[(805,151),(885,161),(885,189),(805,190),(809,194),(882,208),(845,191),(838,266),(818,288),(837,304),(841,316)],
510:[(796,151),(880,163),(881,189),(795,189),(798,196),(875,212),(836,192),(822,275),(806,294),(824,312),(826,324)],
540:[(793,151),(880,164),(880,190),(791,190),(793,202),(874,217),(833,195),(818,279),(797,301),(817,321),(820,333)],
560:[(792.4,159.5),(881.5,176.4),(879.3,204.4),(794,196),(789,209),(874,226),(829,202.5),(815,287),(792,311),(812,333),(815,347)],
580:[(790,162),(882,179),(880,206),(794,197),(786,217),(874,232),(826,207),(809,295),(787,321),(808,345),(810,358)],
600:[(791,175),(886,194),(883,217),(794,207),(784,230),(876,247),(826,219),(808,310),(785,336),(806,364),(808,377)],
620:[(792,183),(886,205),(885,229),(790,209),(780,241),(875,261),(825,230),(808,323),(781,348),(803,380),(805,393)],
640:[(797.7,190.5),(892,215.7),(888.8,243.8),(790,220),(780,250),(878,272),(825.5,242),(808,338),(781,364),(802,396),(804,413)],
660:[(799,200),(895,231),(892,257),(789,235),(778,265),(879,284),(824,255),(808,354),(777,381),(800,417),(803,433)],
680:[(800,204),(900,239),(892,270),(788,245),(777,274),(878,293),(822,263),(806,366),(773,395),(796,431),(800,448)],
700:[(795,211),(898,248),(891,282),(779,262),(769,283),(878,301),(817,272),(800,381),(764,409),(789,451),(791,468)],
710:[(790,228),(896,265),(888,301),(773,281),(762,303),(875,319),(811,291),(794,402),(757,432),(784,475),(788,495)],
720:[(787,250),(895,285),(887,319),(767,303),(757,323),(875,340),(807,312),(790,427),(752,458),(779,499),(780,521)]}
SH={372: (948, 219, 978, 221), 395: (859, 219, 888, 220), 415: (827, 212, 854, 214), 440: (823, 212, 851, 216), 480: (824, 211, 855, 217), 510: (815, 214, 848, 221), 540: (808, 217, 846, 226), 560: (806, 226, 846, 235), 580: (801, 233, 846, 241), 600: (800, 246, 848, 256), 620: (799, 257, 850, 268), 640: (798, 268, 850, 278), 660: (798, 282, 850, 291), 680: (796, 290, 847, 300), 700: (787, 303, 843, 314), 710: (780, 322, 838, 335), 720: (777, 343, 835, 356)}      # shoulders: screen-left x,y, screen-right x,y (hand-read only, not tracked)
KF=sorted(R); A=np.array([R[k] for k in KF],float)
def load(f): return np.asarray(Image.open((LANKA+'/ref/frames/%04d.png')%f).convert('L'),np.float32)
def shift(a,b,p,q,w=34):
    """motion of the patch around p from picture a to b, starting guess q-p; sub-pixel, normalised gradient descent"""
    from scipy.ndimage import map_coordinates as mc
    r=w//2; gy,gx=np.mgrid[-r:r+1,-r:r+1]; W=np.exp(-(gx**2+gy**2)/(2*(r*.55)**2)); I=mc(a,[p[1]+gy,p[0]+gx],order=1,mode='nearest'); d=np.array(q,float)-p
    for _ in range(12):
        J=mc(b,[p[1]+gy+d[1],p[0]+gx+d[0]],order=1,mode='nearest'); m=(W*(J-I)).sum()/W.sum(); e=J-I-m; Jy,Jx=np.gradient(J); H=np.array([[(W*Jx*Jx).sum(),(W*Jx*Jy).sum()],[(W*Jx*Jy).sum(),(W*Jy*Jy).sum()]])+np.eye(2)*W.sum()*.6; s=np.linalg.solve(H,-np.array([(W*Jx*e).sum(),(W*Jy*e).sum()])); d=d+np.clip(s,-1.5,1.5)
        if np.abs(s).max()<.01: break
    return p+d
WA=[(372,957),(395,867),(415,831),(440,827),(480,829),(510,822),(540,822),(560,822),(580,818),(600,816),(620,814.5),(640,815),(660,813),(680,812),(700,804),(710,798.5),(720,793.5)]          # middle of the waist, x
if __name__=='__main__':
    from cam2 import P as PJ
    F=np.arange(325,721); Z=np.load((LANKA+'/lib/kumbha3_pose.npz')); U_=np.load((LANKA+'/lib/kumbha3_unit.npz')); ref=np.array([PJ((f-1)/24,U_['F'][f-325]+U_['s'][f-325]*Z['SP'][f-325])[:2]*4/3 for f in F])[:,None]      # carries the pan of the camera
    B0=A-ref[np.array(KF)-325]; G=np.stack([pchip([(k,(x,)) for k,x in zip(KF,B0[:,i,j])],F.astype(float))[:,0] for i in range(len(N)) for j in(0,1)],1).reshape(len(F),len(N),2)+ref; O=G.copy(); cl=[]; I={KF[0]:load(KF[0])}
    # before 372: he keeps his pose, the picture of the camera pan is taken from the frozen version's raised-foot-free points (see k4_motion)
    for a,b in zip(KF[:-1],KF[1:]):
        P_=np.array(R[a],float); T=[P_.copy()]
        for f in range(a,b):
            I.setdefault(f+1,load(f+1)); g=G[f+1-325]-G[f-325]; P_=np.array([shift(I[f],I[f+1],p,p+dg) for p,dg in zip(P_,g)]); bad=np.linalg.norm(P_-T[-1]-g,axis=1)>2.2; P_[bad]=(T[-1]+g)[bad]; T.append(P_.copy())
        T=np.array(T); e=np.array(R[b],float)-T[-1]; cl.append((b,np.linalg.norm(e,axis=1).round(1).tolist())); u=np.linspace(0,1,b-a+1)[:,None,None]; O[a-325:b-325+1]=T+e*(3*u*u-2*u**3)
    for c in cl: print('closing error px to key',c[0],dict(zip(N,c[1])))
    S=G1(O-ref,2.2,axis=0,mode='nearest'); O=S+ref; O[:KF[0]-325]=G[:KF[0]-325]*1.; np.savez((LANKA+'/lib/kumbha4_track.npz'),frames=F,names=N+['wa','sR','sL'],P=np.concatenate([O,np.stack([pchip([(k,(x-ref[k-325,0,0],)) for k,x in WA],F.astype(float))[:,0]+ref[:,0,0],O[:,N.index('hp'),1]],1)[:,None],np.stack([pchip([(k,(SH[k][j]-ref[k-325,0,j%2],)) for k in KF],F.astype(float))[:,0]+ref[:,0,j%2] for j in range(4)],1).reshape(-1,2,2)],1),G=G,keys=KF)
