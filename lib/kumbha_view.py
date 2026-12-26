"""neutral-light views of numpy meshes (no Blender). panel(parts,az,el,centre,scale,W,H): parts=[(V,F quads,colour)]"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/')+a for a in('lib','v3','v2','src')]
import numpy as np; from vhead_ras import view,tri; from mh import normals; from PIL import Image,ImageDraw
def q4(F):
    if isinstance(F,(list,tuple)): F=np.concatenate([q4(np.asarray(f)) for f in F if len(f)])
    F=np.asarray(F); return F if F.shape[1]==4 else np.concatenate([F,F[:,-1:]],1)
def panel(parts,az,el,c,s,W=620,H=760,label=None):
    o=0;Fs=[];Cs=[];Vs=[];Ns=[]
    for V,F,col in parts:
        F=q4(F); V=np.asarray(V,float); Vs.append(V); Ns.append(normals(V,F)); Fs.append(tri(F)+o); Cs.append(np.tile(np.asarray(col,float),(len(V),1)) if np.ndim(col)==1 else col); o+=len(V)
    I=view(np.concatenate(Vs),np.concatenate(Ns),np.concatenate(Fs),az,el,np.asarray(c,float),s,W,H,np.concatenate(Cs))[0]
    if label: im=Image.fromarray(I); ImageDraw.Draw(im).text((6,4),label,fill=(255,255,255)); I=np.asarray(im)
    return I
def grid(rows,path): Image.fromarray(np.concatenate([np.concatenate(r,1) for r in rows],0)).save(path)
SK=(1.,.86,.74); ST=(.55,.52,.48); CL=(.75,.5,.36); LE=(.55,.42,.30)
