"""Kingston guava jam. A spoon pulls a black furrow through a low red pan.
The skank raises fat bubbles, the singer lifts a spoonful to a cold saucer
and it slides all the way back. On the chorus it finally sets. Five jars
fill on the front shelf, with a different order of lids for each batch."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Jamming", "artist": "Bob Marley & The Wailers", "bpm": 123.98, "seconds": 210}
SWATCHES = {"fruit":"#e40432", "pulp":"#ff4262", "rim":"#ff9921", "china":"#fff5c6", "lid":"#9ad72b"}
KNOBS = {"stir":Knob(1,.25,2), "pectin":Knob(1,.35,1.6)}
PADS = {"taste":Pad("fire","china"), "boil":Pad("hold","fruit")}
ORDER = ((0,1,2,3,4), (2,3,1,4,0), (4,3,2,1,0), (0,4,1,3,2))


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    # Distance in sides around the pan, zero at the centre of the front.
    r=np.maximum(abs(x),abs(z))
    a,d=x/r,z/r
    turn=np.where(d>=abs(a),a,np.where(a>=abs(d),2-d,np.where(d<=-abs(a),4-a,6+d)))
    pan=np.flatnonzero((cube.rails|cube.corners)&(y<0))
    shelf=np.flatnonzero(cube.rails&(y>0)&(z>.74)&(abs(x)<.81))
    cell=np.clip((x[shelf]+.81)/.324,0,4.999)
    post=np.flatnonzero(cube.posts)
    bowls=np.flatnonzero(cube.corners&(y>0)&(z>0))
    return dict(score=Score(),voice=Hero("voice",285,1230),chop=Hero("stab",600,1950),
                pan=pan,turn=(turn[pan]/2).astype("f"),rim=y[pan]>-.913,
                depth=np.where(z[pan]>.7,1.,np.where(z[pan]<-.68,.055,.36)).astype("f"),
                shelf=shelf,jar=cell.astype(int),offset=cell%1,high=y[shelf]>.91,
                bowls=bowls,side=x[bowls]>0,lace=cube.diagonals[bowls],
                post=post,u=cube.xyz01[post,1],right=x[post]>0,near=z[post]>0,
                strand=(abs(x[post])>.92),turns=0.,items=[],beat=0,step=0,
                kick=9.,snap=9.,test=9.,hand=False,foam=0.,pot=0.,batch=0,
                last=-1,lids=np.zeros(5),taste=0)


def dab(rgb,i,tone,a):
    for j in range(3):
        rgb[i,j]+=tone[j]*a


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",285,1230),chop=Hero("stab",600,1950),items=[],
                 turns=0.,beat=0,kick=9.,snap=9.,test=9.,pot=0.,batch=0,last=-1)
        v["lids"][:]=0
    h=v["voice"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    chop=v["chop"].hear(f.audio,e,f.dt,s.span)
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["test"]+=b
    if s.drop:
        v.update(batch=s.drops,beat=e.beats,last=-1,test=1.,step=0)
        if f.track and f.track.phrase:
            v["batch"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
        v["lids"][:]=0
    n=e.beats-v["beat"]
    order=ORDER[(v["batch"]-1)%4]
    boiled=max(0.,min(1.,(12-s.since)/2))
    go=max(boiled,s.drive,float(f.pad["boil"].held))
    alive=min(1.,.18+3*f.energy)
    v["pot"]+=(max(e.rumble,.27*go)-v["pot"])*(1-np.exp(-b/.24))
    bass=v["pot"]
    hot=max(go,.61*bass)
    v["turns"]+=b*f.knob["stir"]*(1 if n//16%2==0 else -1)*(.53+.47*hot)
    if h.note:
        v["taste"]=(v["taste"]+1)%5
    if f.pad["taste"].pressed or (h.note and v["test"]>3.1 and not boiled):
        v.update(hand=not v["hand"],test=0.)
    # Catch the offbeat strokes, including quiet ones between two big chops.
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else v["kick"]%1
    slot=int(phase*2)
    plop=slot!=v["last"] and slot and (e.air>.12 or chop.level>.17)
    v["last"]=slot
    v["foam"]+=b
    if (plop or chop.note or e.kick or f.pad["boil"].held) and v["foam"]>.29:
        v["foam"]=0.
        v["step"]+=1
        both=boiled or e.kick or n//8%2
        v["items"]=v["items"][-4:]+[[0.,bool(v["step"]%2),both,.35+.35*bass+.16*chop.level]]
    gain=s.light*(.26+.74*min(1.,max(0.,s.togo/8)))*alive
    # The spoon leaves a longer cut as the mixture thickens.
    i=v["pan"]
    angle=v["turns"]*np.pi/2
    lag=(v["turns"]-v["turn"]+2)%4-2
    face=v["depth"]>.8
    lag[face]=(.51*np.sin(angle)-v["turn"][face])*(1 if np.cos(angle)>0 else -1)
    if n//16%2:
        lag=-lag
    furrow=f.knob["pectin"]*(.14+.057*((n//8)%4)+.09*bass)
    edge=v["rim"]
    filling=(lag<0)|(lag>furrow)
    ladle=np.clip((.078+.035*e.thump-abs(lag))*34,0,1)
    push=np.abs(abs(v["turn"]-np.rint(v["turn"]))-.46*min(1.,v["kick"]*1.7))<.115
    base=gain*v["depth"]*(.41+.32*hot+.28*bass)
    dab(rgb,i,c["fruit"],filling*base*(1-.86*edge))
    dab(rgb,i,c["rim"],edge*filling*base*(.48+.41*e.rumble))
    dab(rgb,i,c["pulp"],push*filling*base*(.15+.86*e.thump))
    dab(rgb,i,c["china"],ladle*v["depth"]*gain)
    # Each bubble has a red skin and a hollow middle. The back ones stay low.
    i,u=v["post"],v["u"]
    skin=np.zeros_like(u)
    for bubble in v["items"]:
        bubble[0]+=b
        t,side,both,height=bubble
        p=t/(1.15+.28*height)
        if p>1: continue
        at=.07+height*(p**1.45)*np.where(v["near"],1.,.63)
        radius=(.047+.058*p+.031*boiled)*f.knob["pectin"]
        delta=abs(u-at)
        body=(delta<radius)*((delta>radius*.37)|v["strand"])
        weight=np.where(v["right"]==side,1.,.67 if both else 0.)
        np.maximum(skin,body*weight*min(1.,(1-p)*6),out=skin)
    v["items"]=[it for it in v["items"] if it[0]<1.5]
    depth=np.where(v["near"],1.,.12*hot)
    dab(rgb,i,c["pulp"],skin*depth*gain*(.48+.48*hot))
    # Rolling boil. The bass pushes the meniscus above the lip.
    level=.12+.15*bass+.08*e.thump+.13*boiled
    dab(rgb,i,c["fruit"],(u<level)*depth*gain*(.41+.43*hot))
    if boiled:
        # Two ropes of jam reach the shelf, then break into beads.
        lag=s.since*1.04-u-.29*v["right"]*(v["batch"]%2)
        rope=(lag>=-.22)*(lag%1<.29)*(u>.27)*v["near"]
        dab(rgb,i,c["rim"],rope*boiled*gain*.81)
    t=v["test"]
    if t<3.2:
        at=.07+.85*min(1.,t**.72)-.87*max(0.,(t-1.66)/1.54)**2
        trail=(u-at)*(-1 if t<1.66 else 1)
        where=(v["right"]==v["hand"])&v["near"]
        dab(rgb,i,c["fruit"],where*(trail>0)*(trail<.21)*gain)
        dab(rgb,i,c["china"],where*(abs(trail)<.058+.05*h.level)*alive*s.hero_light)
    i=v["bowls"]
    clang=max(0.,1-v["snap"]*1.8)
    # Snare tips the cold saucer, passing the sample to the opposite end.
    test=(v["side"]==v["hand"])*(1.0 if .88<t<1.85 else .025)
    dab(rgb,i,c["china"],(test+.55*clang)*(v["lace"]==(v["snap"]<.18))*gain)
    dab(rgb,i,c["fruit"],(~v["lace"])*boiled*gain)
    # Five glass jars. A lid lands when its jar is full. Later each syllable
    # picks a jar back up, leaving a little glint in the shoulder of the last.
    i,j,w=v["shelf"],v["jar"],v["offset"]
    v["lids"]*=np.exp(-b/.66)
    if h.note or s.drop:
        v["lids"][order[v["taste"]]]=1.
    phase=np.arange(5,dtype=float)
    phase[list(order)]=s.since-np.arange(5)*1.36
    fill=np.clip(phase+.18,0,1)[j]
    glass=(abs(w-.5)<.38)
    lid=v["high"] & glass
    seal=np.clip((phase[j]-.84)*6,0,1)
    keep=max(boiled,.71*s.storm if v["batch"] else 0.)
    bead=v["lids"][j]
    dab(rgb,i,c["fruit"],glass*(~lid)*(abs(w-.5)<.41*fill)*keep*gain)
    dab(rgb,i,c["lid"],lid*seal*keep*gain)
    dab(rgb,i,c["rim"],(abs(w-.5)>.414)*(clang*(1-boiled)*.60)*gain)
    dab(rgb,i,c["china"],glass*bead*(.41+.52*h.level)*s.hero_light*alive)
