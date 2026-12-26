import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'../..'))
import sys,os,numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter
from multiprocessing import Pool
R=(LANKA+'/'); S=R+'v3/shots/'; F=R+'cache3/final_png/%04d.png'; G=R+'cache3/rig/'; O=R+'social/out/'; BG=(20,22,26); LZ=Image.LANCZOS
def font(s): return ImageFont.truetype('/System/Library/Fonts/Avenir Next.ttc',s,index=2)
def grad(w,h,a=(30,33,39),b=(16,17,20)):
    t=np.linspace(0,1,h)[:,None,None]; return Image.fromarray(np.broadcast_to(np.array(a)*(1-t)+np.array(b)*t,(h,w,3)).astype(np.uint8))
def label(im,t,x,y,s=34):
    d=ImageDraw.Draw(im,'RGBA'); f=font(s); b=d.textbbox((0,0),t,font=f); p=s*.45; d.rounded_rectangle((x,y,x+b[2]+2*p,y+s*1.75),s*.4,fill=(0,0,0,165)); d.text((x+p,y+s*.18),t,font=f,fill=(255,236,205,255))
def rigpair(who,f):
    c=Image.open(f'{G}{who}_clay_{f:04d}.png').convert('RGBA'); b=Image.open(f'{G}{who}_bone_{f:04d}.png').convert('RGBA'); g=c.copy(); g.putalpha(c.getchannel('A').point(lambda v:int(v*.36))); g.alpha_composite(b); return c,g
def fit(p,w,h,fill=False):
    im=p if isinstance(p,Image.Image) else Image.open(p).convert('RGB'); k=(max if fill else min)(w/im.width,h/im.height); im=im.resize((round(im.width*k),round(im.height*k)),LZ)
    if fill: x,y=(im.width-w)//2,(im.height-h)//2; im=im.crop((x,y,x+w,y+h))
    return im
def put(b,im,x,y,w,h,fill=False):
    im=fit(im,w,h,fill); b.paste(im,(x+(w-im.width)//2,y+(h-im.height)//2),im if im.mode=='RGBA' else None)
# ---- video: skeleton > clay > final, two passes
f0,f1=125,300; n=f1-f0+1
def ease(u): u=np.clip(u,0,1); return u*u*(3-2*u)
def vf(i):
    f=f0+i; t=i/24; W,H=1920,1080; c,g=rigpair('hanuman',f); L=[]
    for x in(g,c): b=grad(W,H); x=x.resize((W,H),LZ); b.paste(x,(0,0),x); L.append(b)
    L.append(Image.open(F%f).convert('RGB').resize((W,H)))
    for b,s in zip(L,('1  Skeleton','2  Clay body','3  Final render')): label(b,s,48,950,44)
    out=L[0]
    for k,s in((1,1.7),(2,3.7)):                      # wipes, left to right
        x=int(ease((t-s)/.7)*W)
        if x>0: out=out.copy(); out.paste(L[k].crop((0,0,x,H)),(0,0))
        if 0<x<W: ImageDraw.Draw(out).rectangle((x-2,0,x+2,H),fill=(255,190,90))
    out.save(f'{G}v/{i+1:04d}.png',compress_level=1)
# ---- pictures
def pic(k):
    W,H=1920,1080; b=grad(W,H)
    if k==1:                                          # one frame, three stages, same framing
        f=228; c,g=rigpair('hanuman',f); fin=Image.open(F%f).convert('RGB').resize((1280,720),LZ); a=np.array(c.getchannel('A')); xs=np.nonzero(a[:,:].sum(0)>255*40)[0]; cx=int((xs.min()+xs.max())/2); w=int(720*640/1080); B=np.array(Image.open(f'{G}hanuman_bone_{f:04d}.png').getchannel('A')); xs=np.nonzero(B.sum(0)>0)[0]; cx=int((xs.min()+xs.max())/2)+45; x0=int(np.clip(cx-w/2,0,1280-w))
        for i,(m,t) in enumerate(((g,'Skeleton'),(c,'Clay'),(fin,'Final'))):
            q=m.crop((x0,0,x0+w,720)).resize((640,1080),LZ); b.paste(q,(640*i,0),q if q.mode=='RGBA' else None); label(b,t,640*i+28,980)
        for x in(640,1280): ImageDraw.Draw(b).rectangle((x-2,0,x+1,H),fill=(255,190,90))
    if k==2:
        for i,(w,f,t) in enumerate((('hanuman',223,'Hanuman'),('kumbha',640,'Kumbhakarna'),('ram',690,'Ram'))):
            c,g=rigpair(w,f)
            if w=='hanuman': c=Image.open(G+'still_clay.png').convert('RGBA'); g=c.copy(); g.putalpha(c.getchannel('A').point(lambda v:int(v*.36))); g.alpha_composite(Image.open(G+'still_bone.png').convert('RGBA'))
            bb=c.getbbox(); put(b,g.crop(bb),640*i+30,40,580,900); label(b,t,640*i+28,980)
    if k==3:
        a=Image.open(S+'113_Kumbhakarna_GIANT_before_and_now.png').convert('RGB'); a=a.crop((0,62,int(a.width*.31),a.height)); d=Image.open(S+'114_Kumbhakarna_GIANT_with_hair_and_clothes.png').convert('RGB'); d=d.crop((0,0,d.width//3,d.height)); fin=Image.open(F%640).convert('RGB'); fin=fin.crop((1050,190,1050+455,190+768))
        for i,(m,t) in enumerate(((a,'First version: too lean'),(d,'Rebuilt: a real giant'),(fin,'In the film'))): b.paste(fit(m,640,1080,True),(640*i,0)); label(b,t,640*i+28,980)
        for x in(640,1280): ImageDraw.Draw(b).rectangle((x-2,0,x+1,H),fill=(255,190,90))
    if k==4: b=Image.new('RGB',(W,H),(98,76,48)); im=Image.open(S+'45_heads_all_characters.png').convert('RGB'); b=fit(im,W,H*2,False); b=b.resize((1564,1132),LZ) if 0 else fit(im,1492,1080)
    if k==5:
        im=Image.open(S+'70_vanara_warriors_fixed.png').convert('RGB'); b=Image.new('RGB',(W,H),im.getpixel((5,5))); q=Image.open(S+'71_vanaras_close.png').convert('RGB'); b=Image.new('RGB',(1920,1210)); b.paste(fit(im,1920,605,True),(0,0)); b.paste(q.getpixel((5,5)),(0,605,960,1210)); put(b,q.crop((0,0,960,940)),0,605,960,605); b.paste(fit(Image.open(F%372).convert('RGB').crop((560,560,1520,1080)),960,605,True),(960,605)); label(b,'In the film',988,1120)
    if k==6:
        b.paste(fit(S+'props_weapons.png',1920,640,True),(0,0)); b.paste(fit(S+'props_jewellery.png',1190,440,True),(0,640)); b.paste(fit(S+'props_belt.png',730,440,True),(1190,640))
    if k==7: b=fit(S+'64_war_chariot.png',1920,1080,True); q=Image.open(S+'40_flag_cloth_detail.png').convert('RGB').crop((560,0,1300,560)); q=fit(q,520,394); b.paste((255,190,90),(1357,27,1883,27+q.height+6)); b.paste(q,(1360,30)); label(b,'Flag up close: seams, stains, frayed edge',1360,30+q.height+14,22)
    if k==8:
        b=Image.new('RGB',(1920,1080)); b.paste(fit(S+'04_temples.png',820,547,True),(0,0)); b.paste(fit(S+'19_temple_closeup.png',820,529,True),(0,551)); b.paste(fit(Image.open(F%560).convert('RGB'),1096,1080,True),(824,0)); label(b,'In the film',852,980)
    if k==9:
        b.paste(fit(S+'02_flame_smoke_sim_raw.png',700,1080,True) if 0 else Image.new('RGB',(700,1080)),(0,0)); im=Image.open(S+'02_flame_smoke_sim_raw.png').convert('RGB'); put(b,im,0,140,700,700); b.paste(fit(Image.open(F%470).convert('RGB'),1216,1080,True),(704,0)); label(b,'Raw fire and smoke simulation',28,980); label(b,'In the film',732,980)
    if k==10:
        c,g=rigpair('ram',690)
        for i,m in enumerate((g,c)): put(b,m.crop(c.getbbox()),640*i+30,60,580,880)
        q=Image.open(F%718).convert('RGB'); m=np.array(q).astype(int); bl=np.argwhere(m[...,2]-m[...,0]>120); cy,cx=bl.mean(0); w=356; h=600; x0=int(np.clip(cx-w/2,0,1920-w)); y0=int(np.clip(cy-190,0,1080-h)); b.paste(q.crop((x0,y0,x0+w,y0+h)).resize((640,1080),LZ),(1280,0))
        for i,t in enumerate(('Skeleton','Clothes and gear','Final')): label(b,t,640*i+28,980)
    nm={1:'01_hanuman_skeleton_clay_final',2:'02_three_skeletons',3:'03_kumbhakarna_lean_to_giant',4:'04_faces',5:'05_vanara_army',6:'06_weapons_jewellery',7:'07_chariot_and_flag',8:'08_temples_landscape',9:'09_fire',10:'10_ram'}[k]
    b.save(O+nm+'.png')
if __name__=='__main__':
    m=sys.argv[1]
    with Pool(5) as p: p.map(vf,range(n),4) if m=='v' else p.map(pic,[int(x) for x in sys.argv[2].split(',')],1)
