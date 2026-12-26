"""python3 lib/hanuman_head.py out.png : numpy preview of the head, profile and three-quarter"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path.insert(0,(LANKA+'/lib'))
import hanuman_body as B,numpy as np; from hanuman_body import *; import hanuman_sculpt as HS
from PIL import Image,ImageDraw
h=human(); n=BODY.max()+1; S,F=catmull(BODY,n); V=S@h.V[:n]; S2,F2=catmull(F,len(V)); V=S2@HS.sculpt(V,F,h)[0]; F=F2; F=F[V[F[:,0],2]>h.J['neck'][2]-.04]; N=normals(V,F); W=Image.new('RGB',(2100,700)); c0=h.J['head']+v(0,-.05,.0)
for i,a in enumerate((90,35,0)):
    a=math.radians(a); d=v(math.sin(a),-math.cos(a),0); r=v(math.cos(a),math.sin(a),0); X=V-c0; s=700/.40; q=np.stack([350+s*(X@r),350-s*X[:,2]],1); z=X@d; L=nrm(r*.5*(1 if a<1 else -1)+v(0,0,.6)+d*.55); sh=np.clip(N@L,0,1)*.85+.1; O=Image.new('RGB',(700,700),(120,135,150)); D_=ImageDraw.Draw(O); fz=z[F].mean(1); ok=((N[F].mean(1))@d)>-.05
    for j in np.argsort(fz):
        if ok[j]: g=int(235*sh[F[j]].mean()); D_.polygon([tuple(q[k]) for k in F[j]],fill=(g,int(g*.9),int(g*.8)))
    W.paste(O,(700*i,0))
W.save(sys.argv[1])
