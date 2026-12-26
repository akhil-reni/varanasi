"""Ram and Kumbhakarna heads: MakeHuman shapes plus local sculpting, stored like the vanara heads. python3 lib/vhead_human.py [ram kumbha] -> lib/vhead_<kind>.npz"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/lib'),(LANKA+'/v3')]
from vhead_conform import *
C_='macrodetails/caucasian-male-young'; A_='macrodetails/asian-male-young'; F_='macrodetails/african-male-young'; U='expression/units/caucasian/'
SPEC=dict(
 ram={C_:.60,A_:.20,F_:.20,T_+'averagemuscle-averageweight':.5,T_+'maxmuscle-averageweight':.5,'head/head-oval':.7,'head/head-fat-decr':.15,'forehead/forehead-scale-vert-incr':.15,'*eyes/?-eye-scale-incr':.55,'*eyes/?-eye-corner1-up':.25,'*eyes/?-eye-height2-decr':.15,'nose/nose-scale-horiz-decr':.25,'nose/nose-hump-decr':.3,'nose/nose-point-width-decr':.3,'nose/nose-greek-incr':.2,'mouth/mouth-lowerlip-volume-incr':.05,'mouth/mouth-scale-horiz-decr':.1,'mouth/mouth-lowerlip-height-decr':.25,'mouth/mouth-cupidsbow-incr':.4,'mouth/mouth-angles-up':.3,'chin/chin-width-incr':.35,'chin/chin-prominent-incr':.45,'chin/chin-bones-incr':.55,'head/head-square':.25,'*cheek/?-cheek-bones-incr':.5,'eyebrows/eyebrows-trans-forward':.45,'eyebrows/eyebrows-trans-down':.2,'eyebrows/eyebrows-angle-up':.1,'head/head-age-incr':.12},
 kumbha={F_:.5,C_:.5,T_+'maxmuscle-maxweight':1.,'head/head-square':.7,'head/head-fat-incr':.45,'head/head-age-incr':.35,'head/head-scale-horiz-incr':.45,'forehead/forehead-nubian-incr':.35,'forehead/forehead-scale-vert-decr':.3,'eyebrows/eyebrows-trans-down':.6,'eyebrows/eyebrows-trans-forward':.6,'eyebrows/eyebrows-angle-down':.4,'*eyes/?-eye-push1-in':.4,'*eyes/?-eye-bag-incr':.6,'*eyes/?-eye-scale-decr':.15,'nose/nose-scale-horiz-incr':.9,'nose/nose-volume-incr':.7,'nose/nose-flaring-incr':.8,'nose/nose-hump-incr':.3,'nose/nose-width1-incr':.6,'mouth/mouth-scale-horiz-incr':.7,'mouth/mouth-lowerlip-volume-incr':.5,'mouth/mouth-laugh-lines-in':.7,'chin/chin-width-incr':.9,'chin/chin-prominent-incr':.6,'chin/chin-bones-incr':.8,'*cheek/?-cheek-bones-incr':.7,'*cheek/?-cheek-volume-incr':.3,
  U+'eyebrows-left-down':.55,U+'eyebrows-right-down':.55,U+'nose-left-elevation':.45,U+'nose-right-elevation':.45,U+'mouth-retraction':.45,U+'mouth-upward-retraction':.35,U+'eye-left-slit':.25,U+'eye-right-slit':.25})
def make(kind):
    h=Human(SPEC[kind]); V=(h.V-O)*1000*FL; e=(V[EYEH['l']].max(0)+V[EYEH['l']].min(0))/2; V[:,1:]-=[e[1],e[2]]; V[:,2]+=0
    x,f,z=V[:NBV].T; ax=np.abs(x); b=lambda c,r:np.exp(-(((ax-c[0])/r[0])**2+((f-c[1])/r[1])**2+((z-c[2])/r[2])**2)); D=np.zeros((NBV,3)); s=~INS
    if kind=='kumbha':                               # overhanging brow, heavy lids, jowls, thick neck
        D[:,1]+=5.*b((22,24,17),(20,14,8)); D[:,2]-=2.*b((26,22,16),(16,14,7)); D[:,0]+=np.sign(x)*(6*b((56,-30,-72),(22,34,26))+4*b((62,-40,-30),(18,40,24))); D[:,1]+=4*b((0,20,-100),(26,20,14)); V[:NBV]+=D*s[:,None]
    # close the lips along one line, corners included
    kc=int(np.argmax(B[MOUTH[4][:20],0]))
    for sd in(1,-1):
        cols=[[MOUTH[j][k] if sd>0 else int(MIR[MOUTH[j][k]]) for k in range(20)] for j in range(4)]; P1=V[cols[1]]; X_=np.abs(P1[:,0]); u,l=np.arange(0,kc+1),np.arange(19,kc-1,-1); iu=u[np.argsort(X_[u])]; il=l[np.argsort(X_[l])]
        for j,w in((0,1.),(1,.95),(2,.55),(3,.15)):
            for k in range(20): i=cols[j][k]; xx=abs(V[i,0]); mid=.5*(np.interp(xx,X_[iu],P1[iu,2])+np.interp(xx,X_[il],P1[il,2])); V[i,2]+=(mid+(.06 if k<=kc else -.06)*j-V[i,2])*w
    V=.5*(V+V[MIR]*[-1,1,1]); eR=[]; E=(V[EYEH['l']].max(0)+V[EYEH['l']].min(0))/2; R=(V[EYEH['l']].max(0)-V[EYEH['l']].min(0)).mean()/2
    x,f,z=V[:NBV].T; ax=np.abs(x); hl=58 if kind=='ram' else 50                                                  # bare face mask up to the hairline
    # hairline: arch over the forehead, down in front of the ear; the beard region is left to hair()
    zl=np.interp(ax,[0,18,36,50,58,64,72],[hl,hl+1,hl-3,hl-16,18,-6,-30]); m=sm(-3,3,zl-z)*sm(-62,-52,f); ear=np.sqrt(((B[:NBV,1]+76)/21)**2+((B[:NBV,2]+16)/33)**2)<1.05; m=np.maximum(m,ear*(B[:NBV,0].__abs__()>61)*1.); m[INS]=1
    n=mh.normals(V[:NBV]*FL,BODY)*FL; g=nrm(np.stack([.25*np.sign(x),-1+0*x,-.2-.5*sm(20,-60,z)],1)); dn=sm(-45,-75,z)[:,None]*(f>-60)[:,None]; g=nrm(g*(1-dn)+dn*np.stack([.1*np.sign(x),.1+0*x,-1+0*x],1)); g=nrm(g-n*(g*n).sum(1)[:,None])
    q=V[EYE[0]]; gz=math.degrees(math.asin(np.clip((q[:,2].mean()-E[2]+(.6 if kind=='ram' else .2))/R,-.3,.3)))
    np.savez_compressed(LIB+kind+'.npz',V=V.astype(np.float32),base=B.astype(np.float32),mask=m.astype(np.float32),groom=(g*FL).astype(np.float32),eye=np.array([*E,R]),fixed=np.zeros(0,int),gaze=np.array(gz)); print(kind,'ok',E,R)
if __name__=='__main__': print('ram and kumbha are LOCKED; pass --force to rewrite') if '--force' not in sys.argv else [make(k) for k in([a for a in sys.argv[1:] if a!='--force'] or SPEC)]
