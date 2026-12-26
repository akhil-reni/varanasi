"""strained roar on top of the locked head: extra expression shapes in head space (human metres). delta(set) -> [13380,3]"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/lib')]
import numpy as np; from k4_body import *; import vhead_v2 as vhead
U='expression/units/caucasian/'
ROAR={'mouth-upward-retraction':.55,'mouth-depression-retraction':.32,'nose-left-elevation':.55,'nose-right-elevation':.55,'eyebrows-left-down':.75,'eyebrows-right-down':.75,'eye-left-slit':.30,'eye-right-slit':.30,'neck-platysma':.40}
JAW=17.
def delta(w=ROAR,k=1.):
    d=sum(a*target(U+n) for n,a in w.items()); d=zup(d)[:NB]*HEAD*k; h=body(); O=(h.J['l-eye']+h.J['r-eye'])/2*v(0,1,1); q=(h.V[:NB]-O); br=np.exp(-((np.abs(q[:,0])-.016)/.014)**2-((q[:,2]-.022)/.012)**2)*(q[:,1]<.01)          # brows down and together
    d+=np.stack([-np.sign(q[:,0])*.0035*br,-.0025*br,-.0045*br],1); hd=np.clip((h.W[:NB,h.bi['head']]+h.W[:NB,h.bi['jaw']]+h.W[:NB,h.bi['neck03']])*1.5,0,1); return lap(d*hd[:,None],h.E,2)
if __name__=='__main__':
    from kumbha_view import *; h=body(); rows=[]; J=h.J; TV,TF,ta=vhead.teeth(h); EV,EF,ea=vhead.eyes(h); O=(J['l-eye']+J['r-eye'])/2-v(0,0,.035)
    for w,jaw,lb in((None,9,'before'),(ROAR,JAW,'roar'),(ROAR,13,'roar, jaw 13')):
        p=mh.neutral(h); p['jaw']=jaw; M=h.pose(p); X=h.deform(M)[:NB]
        if w: X=X+delta(w)
        A=lambda b,V:V@M[h.bi[b]][:3,:3].T+M[h.bi[b]][:3,3]; T_=A('head',TV)*(1-ta['jaw'])[:,None]+A('jaw',TV)*ta['jaw'][:,None]; tc=np.where(ta['tooth'][:,None]>.5,np.array([[.95,.9,.75]]),np.array([[.6,.25,.22]])); ec=np.where(ea['th'][:,None]<.32,np.array([[.12,.07,.04]]),np.array([[.9,.85,.8]]))
        rows.append([panel([(X,BODY,SK),(T_,TF,tc),(EV,EF,ec)],a,e,O,2600,560,640,lb) for a,e in((0,0),(35,0),(0,-18))])
    grid(rows,sys.argv[1])
