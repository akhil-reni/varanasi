"""grey-light check of bare posed meshes, no Blender: python3 lib/crowd/look.py out.png strip s00,l00,q00 | pose T1_03 | hands s00"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import sys; sys.path[:0]=[(LANKA+'/lib/crowd'),(LANKA+'/lib')]
from char import *; import char; from motion import *; from vhead_ras import view,tri as tri4; from PIL import Image
import re
src=open((LANKA+'/lib/crowd/build.py')).read(); i=src.index("CH_=dict("); j=src.index("    for i,(n,(k,w,l,a,mk))"); g=dict(globals()); exec("CH_=dict("+src[i+9:j].rstrip(),g); CH_=g['CH_']
ROOT=LANKA; i=src.index("WY=-.27"); j=src.index("# ------------------------------------------------------------------ catalogue"); exec(src[i:j],globals()); FAM=eval(re.search(r"FAM=(.*?); KN",src).group(1)); KN=KINDS
T2=eval(re.search(r"in enumerate\((\[\('ram'.*?\])\):",src).group(1)); CC={}
def ch(k):
    if k not in CC: CC[k]=Char(k); CC[k].parts=[]
    return CC[k]
def loop(n):
    if n[0]=='T': 
        q=int(n[3:5]); k,f,sd=(KN[(q*3+q//5)%5],FAM[q],q) if n[1]=='1' else (T2[q][1],T2[q][0],60+q); c=ch(k); return c,holdframes(c,f,sd),0,.3
    if n[0]=='C': q=int(n[3:]); c=ch(KN[q]); f,st=climbframes(c,40+q); return c,f,.34,.55
    k,w,l,a,mk=CH_[n]; c=ch(k); a=dict(mk); m=a.pop('m'); 
    if m in('sprint','dash','shout'): a['shield']=l=='shield'
    if m=='shout': a['weapon']=bool(w)
    return (c,)+dict(sprint=sprint,dash=dash,leap=leap,quad=quad,shout=shout)[m](c,seed=80+list(CH_).index(n),**a)
SK={}
def draw(c,fr,az,el,ctr,sc,W,H,tail=True):
    M,sh,post=fr; V=rig(c).deform(M); F=BODY; 
    if tail: Rp=M[c.h.bi['root']][:3,:3]; p0=c.h.at(M,'root',v(0,.085,c.J['pelvis'][2]+.05)); TV,(Q,_)=tube(sh(p0,Rp,np.linspace(0,1,20),0.,1.28),np.linspace(.02,.006,20),6); F=np.concatenate([F,Q+len(V)]); V=np.concatenate([V,TV])
    if post is not None: V=V@post[0].T
    return view(V,normals(V,F),tri4(F),az,el,np.array(ctr),sc,W,H)[0],V
if __name__=='__main__':
    out,mode,names=sys.argv[1:4]; rows=[]
    for n in names.split(','):
        c,fr,sp,rate=loop(n); N_=len(fr); V=skinseq(c,[f[0] for f in fr]); z0=min(q[:,2].min() for q in V); print(n,c.kind,'speed %.2f rate %.2f stride %.2f m; height range %.2f'%(sp,rate,sp/rate,max(q[:,2].min() for q in V)-z0))
        if mode=='strip':
            im=[]
            for i in np.linspace(0,N_,9)[:-1].astype(int): im.append(draw(c,fr[i],90,4,(0,-.05,z0+1.05),105,250,260)[0])
            rows.append(np.concatenate(im,1))
        if mode=='pose': rows.append(np.concatenate([draw(c,fr[0],a,8,(0,0,z0+.95),150,300,330)[0] for a in(0,90,180,270)],1))
        if mode=='parts':
            f=fr[int(sys.argv[4]) if len(sys.argv)>4 else 0]; W_=c.BW; im=[]
            for b in('wrist.R','wrist.L','lowerarm01.R','upperarm01.R','upperarm01.L','upperleg01.L','lowerleg01.L','foot.L'):
                Vp=rig(c).deform(f[0]); p=Vp[W_[:,c.h.bi[b]]>.4].mean(0); p=p*[-1,-1,1] if f[2] is not None else p; im.append(np.concatenate([draw(c,f,a,10,p,620 if 'wrist' in b else 430,250,230)[0] for a in(20,200)],0))
            rows.append(np.concatenate(im,1))
    Image.fromarray(np.concatenate(rows,0)).save(out)
