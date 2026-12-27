"""Painting by numbers. An empty blue stencil picks up a dab at a time, always
far from the last one. The singer pulls a wet brush over it. On the chorus a
missing crimson stroke turns the canvas into a face that sings back. The next
portrait looks sideways and winks, the last one sheds its paint in long runs."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Pictures","artist":"Sneaky Sound System","bpm":121.98,"seconds":201}
SWATCHES = {"pencil":"#88bafa","oil":"#00a497","ochre":"#ffa900",
            "lip":"#ed003b","paper":"#fff5d6","shadow":"#4053c5"}
KNOBS = {"brush":Knob(1,.5,1.45),"smile":Knob(1,.6,1.4)}
PADS = {"wink":Pad("fire","paper"),"portrait":Pad("hold","lip")}


def setup(cube):
    a=Place(cube)
    x,y,z=(cube.xyz/1.3).T
    # Eight irregular pieces per rail. Opposite halves are different cuts.
    i=np.flatnonzero(cube.edges & (z>-.32))
    axis=np.where(cube.posts[i],1,np.where(abs(x[i])<abs(z[i]),0,2))
    pos=np.choose(axis,[x[i],y[i],z[i]])
    row=np.where(axis==1,(x[i]>0)*2,np.where(axis==0,1+2*(y[i]<0),4+(x[i]>0)+2*(y[i]>0)))
    cuts=np.array([-.82,-.59,-.47,-.14,.04,.35,.47,.70,.82],np.float32)
    cell=np.clip(np.searchsorted(cuts,pos)-1,0,7)
    u=np.clip((pos-cuts[cell])/(cuts[cell+1]-cuts[cell]),0,1)
    idx=8*row+cell
    # Four passes of the brush, jumping from cheek to brow to opposite cheek to chin.
    order=np.empty(64,int)
    for r in range(8):
        order[8*r:8*r+8]=(np.arange(8)*5+r*3)%8*4+r%4
    eye=np.flatnonzero(a.corner & (y>0)&(z>0))
    return dict(hero=Hero("voice",330,1380),score=Score(),i=i,row=row,idx=idx,u=u,order=order,
                dots=(abs(u-.5)<.066),line=((u<.045)|(u>.943)),layer=(cube.rng.random(64)>.47),
                eye=eye,ex=(abs(x[eye])-.9)*9,ey=(y[eye]-.9)*9,
                cheek=np.flatnonzero(cube.posts & (z>0)),lip=np.flatnonzero((y<0)&(abs(x)<abs(z))&(z>0)&cube.rails),
                arch=np.flatnonzero((y>0)&(abs(x)<abs(z))&(z>0)&cube.rails),
                chin=np.flatnonzero(a.corner & (z>0) & (y<0)),x=x,y=y,z=z,
                t=0.,tick=0.,count=0,wink=9.,note=9.,snap=9.,kick=9.,portrait=0.,
                brush=0,gaze=0.,mouth=0.,cheeks=0.,pose=0)


def pigment(rgb,i,c,a):
    j=np.flatnonzero(a>.008)
    value=a[j].astype(np.float32)
    k=i[j]
    for ch in range(3):
        rgb[k,ch]+=c[ch]*value


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",330,1380),tick=0.,count=0,wink=9.,snap=9.,note=9.,kick=9.,
                 portrait=0.,pose=0,mouth=0.,cheeks=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    b,e=f.dt/s.span,s.ear
    v["t"]+=b
    v["tick"]=0. if e.beat else v["tick"]+b
    v["kick"]=0. if e.kick else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["note"]+=b
    v["wink"]+=b
    if h.note:
        v["brush"]=(v["brush"]+11)%32
        v["note"]=0.
    if s.drop:
        pose=s.drops
        if f.track and getattr(f.track,"phrases",None):
            pose=max(pose,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                              for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.3*s.span))
        v.update(count=0,pose=pose,portrait=1.)
    elif e.beat:
        v["count"]+=1
    n=v["count"]
    t=v["t"]
    if f.pad["wink"].pressed or (e.snap and v["wink"]>5 and n%8>=4):
        v["wink"]=0.
    fan=max(0.,min(1.,(11-s.since)/3))
    go=max(fan,s.drive)
    visible=(s.storm>.6 and s.drops and s.togo>12 and s.calm<4)
    v["portrait"]+=(float(bool(visible or fan or f.pad["portrait"].held))-v["portrait"])*(1-np.exp(-b/.45))
    face=v["portrait"]
    v["mouth"]+=(max(h.level,np.exp(-v["note"]/.31))-v["mouth"])*(1-np.exp(-b/.092))
    v["cheeks"]+=(e.rumble-v["cheeks"])*(1-np.exp(-b/.19))
    voice=v["mouth"]
    bass=v["cheeks"]
    reach=f.knob["brush"]
    # In the verses the dotted plan stays behind a moving crescent of wet paint.
    # On the chorus the portrait keeps a little of the canvas on the sides.
    i,u,r,d=v["i"],v["u"],v["row"],v["idx"]
    age=(n-v["order"][d])%32
    back=r>=4
    limit=5+int(6*go)+2*(n//8%2)
    width=np.minimum(1.,(age+v["tick"])*2.6*reach)
    paint=(u<width)&(age<limit)&(u>.04)
    retain=np.where(back,.45+.55*fan,1-face)
    tone=v["layer"][d]^(n//16%2==1)
    power=paint*retain*(.28+.36*go)*(1-age*.023)
    pigment(rgb,i,c["oil"],power*tone)
    pigment(rgb,i,c["ochre"],power*(~tone))
    pigment(rgb,i,c["pencil"],v["line"]*(~back)*(1-face)*(.17+.16*go))
    pigment(rgb,i,c["paper"],v["dots"]*(~back)*(~paint)*(1-face)*.21)
    # Kick stamps a block across two distant patches. A clap scrapes the old colour off.
    stamp=((age==0)|(age==1))*(1-face)*go
    pigment(rgb,i,c["lip"],stamp*(.45+.55*e.thump))
    scrape=(abs(u-min(1.,v["snap"]*1.9))<.11)*(age<16)*max(0.,1-v["snap"]*1.7)
    pigment(rgb,i,c["paper"],scrape*go*(1-.7*face))
    # The singer draws on a fresh piece every syllable, leaving a pale brush tip.
    stroke=(d==v["brush"])*(1-face)
    wet=np.minimum(1.,.22+v["note"]*3)
    pigment(rgb,i,c["lip"],stroke*(u<wet)*(.42+.58*voice))
    pigment(rgb,i,c["paper"],stroke*(abs(u-wet)<.18)*voice)
    # Two cheekbones flex with bass and leave a lower shadow on impact.
    i=v["cheek"]
    x,y=v["x"][i],v["y"][i]
    drop=min(1.,v["kick"]*1.3)
    angle=np.sign(x)*(.16*np.sin(t*.48)+.12*(n//8%2))
    drip=v["pose"]>=3 and face>.5
    if drip:
        fall=(s.since*.48+.24*(x>0))%1.
        angle=.43-1.22*fall+.22*bass
    loc=y-.27-angle+.31*bass
    length=.10+.34*bass+.16*fan
    pigment(rgb,i,c["oil"],(abs(loc)<length)*(.19+.78*go)*(.30+.70*face))
    pigment(rgb,i,c["shadow"],(abs(loc+.34+.54*drop)<.15+.13*e.thump)*go)
    if drip:
        pigment(rgb,i,c["lip"],(abs(loc+length)<.14)*(.7+.3*voice))
    else:
        pigment(rgb,i,c["ochre"],(abs(loc-length)<.11)*(.29+.71*face))
    # Brows flick apart on the snare. The roof stays dark between them.
    i=v["arch"]
    brow=abs(abs(v["x"][i])-(.51-.28*e.crack))
    pigment(rgb,i,c["shadow"],(brow<.21)*face*(.54+.45*e.crack))
    pigment(rgb,i,c["paper"],(brow<.12)*e.crack*go)
    rgb*=s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    # Two moving black pupils in ochre eyes, shuttering independently.
    i=v["eye"]
    vx,vy=v["ex"],v["ey"]
    side=np.sign(v["x"][i])
    target=.48*np.sin(.53*t) if v["pose"]!=2 else .52*(-1 if n//4%2 else 1)
    v["gaze"]+=(target-v["gaze"])*(1-np.exp(-b/.2))
    wink=np.maximum(0,1-abs(v["wink"]-.23)*3.5)*(side==(-1 if n//8%2 else 1))
    pupil=abs(vx-side*v["gaze"])<.32
    lid=abs(vy)<(1.25-1.2*wink)
    eye=face*s.hero_light
    pigment(rgb,i,c["ochre"],lid*(~pupil)*eye*(.77+.23*fan))
    pigment(rgb,i,c["paper"],lid*(vy>.49)*(~pupil)*eye)
    pigment(rgb,i,c["lip"],(abs(vy)<.23)*wink*eye)
    # The last stroke is the mouth. The two long lips break apart round a
    # black vowel, with a flash of teeth at the start of a syllable.
    i=v["lip"]
    a=abs(v["x"][i])
    top=v["y"][i]>-.9
    gap=voice*(.45 if v["pose"]!=2 else .29)
    shape=(a<(.42+.30*voice+.13*fan)*f.knob["smile"]) & ((a>gap)|~top)
    red=max(face,.24*go)*s.hero_light
    rgb[i]*=1-face
    pigment(rgb,i,c["lip"],shape*red*(.74+.53*voice))
    pigment(rgb,i,c["paper"],(a<gap)*top*np.exp(-v["note"]/.24)*red)
    # The smile curls up the corners, then drips onto the lower bars.
    i=v["chin"]
    smile=(v["y"][i]+1)*4.3
    sheen=(abs(v["x"][i])>.93)
    pigment(rgb,i,c["lip"],(smile<.13+.65*voice+.36*fan)*eye*(.49+.51*fan))
    pigment(rgb,i,c["ochre"],sheen*fan*eye*(.90-.45*voice))
    rgb*=min(1.,.19+f.energy*3.4)
