"""Kumbhakarna's body, new build: heavy strongman, long torso, short legs, big hands and feet. body() -> mh.Human (rest pose). All edits are smooth fields on mesh AND joint cubes."""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/')+a for a in('lib','v3','v2','src')]
from mh import *; import mh,vhead
NB=13380; T='torso/'; LEG=.94*1.05; HEAD=1.13; HAND=1.42; FOOT=1.30
TG={'macrodetails/african-male-young':.5,'macrodetails/caucasian-male-young':.3,'macrodetails/asian-male-young':.2,T_+'maxmuscle-maxweight':.80,T_+'maxmuscle-averageweight':.20,T+'torso-scale-vert-incr':.95,T+'torso-scale-horiz-incr':.75,T+'torso-scale-depth-incr':.55,T+'torso-muscle-dorsi-incr':.8,T+'torso-muscle-pectoral-incr':.8,T+'measure-waist-circ-incr':1.,T+'measure-hips-circ-incr':.7,T+'measure-underbust-circ-incr':.5,'stomach/stomach-pregnant-incr':.12,'buttocks/buttocks-volume-incr':.35,
 'legs/upperlegs-height-decr':.8,'legs/lowerlegs-height-decr':.9,'*legs/?-upperleg-muscle-incr':.7,'*legs/?-upperleg-fat-incr':.35,'*legs/?-upperleg-scale-horiz-incr':.45,'*legs/?-lowerleg-muscle-incr':.35,'*legs/?-lowerleg-scale-horiz-incr':.35,'*legs/?-lowerleg-scale-depth-incr':.3,
 '*arms/?-upperarm-shoulder-muscle-incr':.55,'*arms/?-upperarm-muscle-incr':.45,'*arms/?-upperarm-fat-incr':.25,'*arms/?-lowerarm-muscle-incr':.45,'*hands/?-hand-fingers-diameter-incr':1.,'neck/neck-scale-horiz-incr':.9,'neck/neck-scale-depth-incr':.8,'neck/neck-scale-vert-decr':.55}
def limb(V,a,b): d=nrm(b-a); L=np.linalg.norm(b-a); t=(V-a)@d/L; e=(V-a)-((V-a)@d)[:,None]*d; return t,e,np.linalg.norm(e,axis=1),d,L
def face(V,J):
    """heavier head: brow shelf, broad jaw with thick corners, big blunt chin, broad nose"""
    V=V.copy(); e=(J['l-eye']+J['r-eye'])/2; X=V[:NB]; f=X[(np.abs(X[:,0])<.02)&(np.abs(X[:,2]-e[2])<.05)][:,1].min(); g=lambda c,r:np.exp(-(((V-c)/np.array(r))**2).sum(1))[:,None]
    for sg in(1,-1):
        V+=g(v(.032*sg,f+.022,e[2]+.026),(.030,.030,.013))*v(.001*sg,-.0055,-.0025)+g(v(.066*sg,f+.080,e[2]-.082),(.026,.045,.036))*v(.013*sg,-.004,-.006)+g(v(.056*sg,f+.045,e[2]-.020),(.020,.030,.018))*v(.004*sg,-.003,.001)
        V+=g(v(.017*sg,f+.012,e[2]-.046),(.012,.022,.014))*v(.0065*sg,-.002,-.001)
    V+=g(v(0,f+.030,e[2]-.112),(.034,.034,.022))*v(0,-.010,-.007)+g(v(0,f+.006,e[2]-.036),(.014,.024,.018))*v(0,-.006,-.002); return V
def sculpt(V,s):
    J=s.J; V=V.copy(); W=np.zeros((len(V),0)); re=lambda:s.J.update({n:cube(V,'joint-'+n) for n in s.J})
    for l,sg in(('l-',1),('r-',-1)):
        side=V[:,0]*sg>.02
        for a_,b_,k_ in(('shoulder','elbow',-.085),('elbow','hand',-.075)):              # full-length arms: read from the clip, shoulder to wrist ~38 m at his size
            a,b=J[l+a_],J[l+b_]; t,e,r,d,L=limb(V,a,b); V-=d*(L*k_*np.clip(t,0,1)*(V[:,0]*sg>.20)*np.exp(-(r/.45)**8)*sm(.19,.25,V[:,0]*sg))[:,None]; re()
        # forearm: thick below the elbow, tapering without a step into a broad wrist
        a,b=J[l+'elbow'],J[l+'hand']; t,e,r,d,L=limb(V,a,b); m=np.exp(-(r/.12)**6)*side*(V[:,0]*sg>.25); k=.17*np.exp(-((t-.25)/.15)**2)+.13*sm(.45,.95,t)*(1-sm(1.05,1.5,t)); V+=e*(k*m)[:,None]; re()
        # hand: scaled as a whole around the wrist, the scale fades in along the last quarter of the forearm
        a,b=J[l+'elbow'],J[l+'hand']; t,e,r,d,L=limb(V,a,b); m=side*(V[:,0]*sg>.25)*sm(-.05*0+.80,1.06,t)*np.exp(-(r/.30)**8); V+=(V-b)*((HAND-1)*m)[:,None]; re()
        # calf, Achilles tendon, ankle bones
        a,b=J[l+'knee'],J[l+'ankle']; t,e,r,d,L=limb(V,a,b); m=side*np.exp(-(r/.15)**6); k=.06*np.exp(-((t-.36)/.26)**2)+.16*sm(.50,.85,t)*(1-sm(1.02,1.2,t)); V+=e*(k*m)[:,None]; bk=np.clip(e[:,1]/(r+1e-6),0,1)
        V+=v(0,1,0)*(.004*np.exp(-((t-.34)/.20)**2)*bk*m)[:,None]+v(0,1,0)*(-.010*np.exp(-((t-.68)/.10)**2)*bk*m)[:,None]; re()
        A=J[l+'ankle']
        for sx,dz in((1,-.004),(-1,.006)): V[:]=bump(V,A+v(sx*.040,.006,dz),(.016,.018,.018),v(sx*.007,0,0),False)
        m=side*(1-sm(A[2]-.01,A[2]+.09,V[:,2])); c=v(A[0],A[1],V[:NB,2].min()); V+=(V-c)*v(FOOT-1,FOOT-1,(FOOT-1)*.6)*m[:,None]; re()
    hz=J['l-upper-leg'][2]; az=J['l-ankle'][2]; z=V[:,2]; g=np.linspace(-1.5,1.5,3001); dz=np.where((g<hz+.02)&(g>az+.03),LEG,1.); dz=np.convolve(np.pad(dz,40,mode='edge'),np.ones(81)/81,'valid'); m=np.cumsum(dz)*.001; m-=np.interp(hz+.1,g,m)-(hz+.1); hand=np.abs(V[:,0])>.33; V[:,2]=np.where(hand&(z>az+.35),z,np.interp(z,g,m)); re()          # shorter legs, feet unchanged
    nz,pz=J['neck'][2],J['pelvis'][2]
    # traps: one slope from the skull to the shoulder; nape
    V=bump(V,v(.095,.022,nz-.035),(.085,.080,.065),v(.002,.004,.024)); V=bump(V,v(.050,.012,nz+.035),(.045,.070,.080),v(.012,.006,0)); V=bump(V,v(0,.075,nz+.0),(.085,.050,.10),v(0,.010,.003))
    # rib cage deeper and wider under the pecs, pectoral slabs with a lower edge, sternum groove
    V=bump(V,v(.075,-.13,nz-.155),(.060,.05,.045),v(.003,-.012,-.002)); V=bump(V,v(.080,-.13,nz-.225),(.075,.05,.020),v(0,.007,0)); V=bump(V,v(0,-.14,nz-.150),(.012,.05,.075),v(0,.007,0))
    # heavy belly with a waist crease above the hips and love handles
    V=bump(V,v(0,-.15,pz+.165),(.135,.09,.085),v(0,-.026,-.004)); V=bump(V,v(0,-.15,pz+.048),(.16,.09,.020),v(0,.010,.004)); V=bump(V,v(.165,.03,pz+.135),(.05,.10,.055),v(.016,0,-.004)); V=bump(V,v(.17,.03,pz+.205),(.05,.10,.018),v(-.006,0,0))
    # thicker fingers, blunt tips; toes a little
    for l,sg in(('l-',1),('r-',-1)):
        for i in range(1,6):
            for a,b in((1,2),(2,3),(3,4)):
                A_,B_=J[l+f'finger-{i}-{a}'],J[l+f'finger-{i}-{b}']; t,e,r,d,L=limb(V,A_,B_); m=(V[:,0]*sg>.3)*np.exp(-(r/.024)**8)*sm(-.15,.25,t)*(1-sm(.9,1.35 if a<3 else 1.6,t)); V+=e*(.42*m)[:,None]
    B=V[:NB]; X=lap(B.copy(),s.E,10); z=B[:,2]; ax=np.abs(B[:,0]); mk=np.maximum(sm(pz+.02,pz-.08,z)*sm(J['l-ankle'][2]+.05,J['l-ankle'][2]+.12,z),.45*sm(pz-.08,pz+.05,z)*sm(nz+.02,nz-.06,z))*(ax<.33)
    l_='l-'; t,e,r,d,L=limb(B*[1,1,1],J['l-shoulder'],J['l-hand']); t2=limb(B,J['r-shoulder'],J['r-hand'])[0]; mk=np.maximum(mk,.6*((ax>.27)&(z>0))*np.where(B[:,0]>0,1-sm(.75,.95,t),1-sm(.75,.95,t2))); mk=lap(np.repeat(mk[:,None],3,1),s.E,4)[:,:1]; V[:NB]+=(X-B)*mk
    # after the smoothing: more mass on upper arm, trunk and shin, then the bony landmarks
    for l,sg in(('l-',1),('r-',-1)):
        a,b=J[l+'shoulder'],J[l+'elbow']; t,e,r,d,L=limb(V,a,b); m=np.exp(-(r/.13)**6)*(V[:,0]*sg>.20)*sm(.12,.45,t)*(1-sm(.72,.98,t)); V+=e*(.24*m)[:,None]; a,b=J[l+'elbow'],J[l+'hand']; t,e,r,d,L=limb(V,a,b); m=np.exp(-(r/.12)**6)*(V[:,0]*sg>.25)*sm(.03,.26,t)*(1-sm(.32,.80,t)); V+=e*(.20*m)[:,None]
        a,b=J[l+'knee'],J[l+'ankle']; t,e,r,d,L=limb(V,a,b); m=np.exp(-(r/.15)**6)*(V[:,0]*sg>.02)*sm(-.1,.2,t)*(1-sm(.85,1.1,t)); V+=e*(.10*m)[:,None]; bk=np.clip(e[:,1]/(r+1e-6),0,1); V+=v(0,1,0)*(m*bk*(.016*np.exp(-((t-.30)/.17)**2)-.006*np.exp(-((t-.72)/.13)**2)))[:,None]; V+=v(-sg,0,0)*(m*np.clip(-sg*e[:,0]/(r+1e-6),0,1)*.008*np.exp(-((t-.33)/.15)**2))[:,None]+v(sg,0,0)*(m*np.clip(sg*e[:,0]/(r+1e-6),0,1)*.005*np.exp(-((t-.26)/.15)**2))[:,None]
        a,b=J[l+'upper-leg'],J[l+'knee']; t,e,r,d,L=limb(V,a,b); m=np.exp(-(r/.19)**6)*(V[:,0]*sg>.0)*sm(.25,.55,t)*(1-sm(.95,1.3,t)); V+=e*(.09*m)[:,None]
        K=J[l+'knee']; V=bump(V,K+v(0,-.075,.012),(.026,.035,.028),v(0,-.013,0),False); V=bump(V,K+v(0,-.075,-.050),(.013,.035,.020),v(0,-.006,0),False); V=bump(V,K+v(-sg*.045,-.045,.050),(.026,.035,.032),v(-sg*.007,-.007,0),False); V=bump(V,K+v(sg*.045,-.045,.065),(.024,.035,.036),v(sg*.005,-.006,0),False)
        for w in(-1,1): V=bump(V,K+v(w*.030,-.070,-.012),(.012,.03,.022),v(0,.006,0),False)
        E_=J[l+'elbow']; V=bump(V,E_+v(0,.050,-.006),(.017,.028,.019),v(0,.055,-.010),False)
    z=V[:,2]; tr=sm(pz-.02,pz+.10,z)*(1-sm(nz-.20,nz-.08,z))*(1-sm(.24,.30,np.abs(V[:,0]))); ri=np.exp(-((z-(nz-.27))/.10)**2); wa=.10*np.exp(-(((z-(pz+.15))/.135)**2)**1.4)*(1-sm(.24,.30,np.abs(V[:,0])))*sm(pz-.10,pz+.02,z); V[:,0]*=1+tr*(-.125+.03*ri)+.125*wa; V[:,1]*=1+.05*tr+.10*wa; V[:NB]=bump(V[:NB],v(0,-.16,pz+.15),(.14,.08,.085),v(0,-.022,-.004))
    re(); V=vhead.sculpt('kumbha',scale=HEAD,neck=1.)(V,s); re(); V=face(V,J); B=V[:NB]; X=lap(B.copy(),s.E,16); z=B[:,2]; m=sm(nz-.10,nz-.03,z)*(1-sm(nz+.045,nz+.085,z-.55*np.clip(B[:,1],0,.1)))*(np.abs(B[:,0])<.17); m=lap(np.repeat(m[:,None],3,1),s.E,3); V[:NB]+=(X-B)*m
    B=V[:NB]; X=lap(B.copy(),s.E,220); m=np.zeros(NB)          # always under the shirt: no nipples or navel to push through it
    for c in((.103,-.208,.559),(-.103,-.208,.559),(0,-.231,.236)): m=np.maximum(m,1-sm(.020,.036,np.linalg.norm(B-np.array(c),axis=1)))
    V[:NB]+=(X-B)*m[:,None]; return V
_H=None
def body():
    global _H
    if _H is None: _H=Human(TG,sculpt,amp=.45)
    return _H
if __name__=='__main__':
    from kumbha_view import *
    h=body(); B=h.V[:NB]; z=B[:,2]; H=h.H; print('H',H,'crotch from top',(z.max()-B[(np.abs(B[:,0])<.012)&(np.abs(B[:,1])<.05)&(z<h.J['pelvis'][2])][:,2].min())/H,{k:h.J[k].round(3) for k in('l-shoulder','l-elbow','l-hand','l-knee','l-ankle','neck','pelvis')}); c=(B.min(0)+B.max(0))/2; s=700/H; b=[(B,mh.BODY,SK)]; J=h.J
    grid([[panel(b,a,0,c,s,640) for a in(0,90,180)],[panel(b,0,5,(J['l-hand']+J['l-elbow'])/2,s*3,480),panel(b,180,5,(J['l-hand']+J['l-elbow'])/2,s*3,480),panel(b,60,5,(J['l-knee']+J['l-ankle'])/2,s*2.2,480),panel(b,150,5,(J['l-knee']+J['l-ankle'])/2,s*2.2,480)]],sys.argv[1])
