"""Happinezz on a singing flame tube. Fifty blue jets along the footlights
stand level in the gaps. Ginger's voice switches the pipe between two, three
and five humps, the crests burning apricot. A kick pumps both ends and
claps send a pressure knot through the opposite rail. At the drop the pipe
flies up the posts and hangs upside down. Two pipes grin at one another on
the return, then the end valves take turns to blow the flames sideways."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Happinezz (feat. Ginger) - Edit", "artist": "Boris Brejcha, Ginger", "bpm": 125.0, "seconds": 245}
SWATCHES = {"gas":"#144fff", "pilot":"#091fcf", "tip":"#ff7028", "hot":"#ffcf91"}
KNOBS = {"pressure": Knob(1.,.4,1.6), "holes": Knob(50.,18.,75.)}
PADS = {"invert": Pad("toggle","gas"),"laugh": Pad("fire","tip")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype('f').T
    rail = np.flatnonzero(cube.rails & (abs(x)<abs(z)) & (z>0))
    side = np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    i = np.flatnonzero(cube.posts)
    ends = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(),hero=Hero("voice",320,1010),rail=rail,
                u=(x[rail]*.64+.5),high=(y[rail]>0),outer=(abs(y[rail])>.9),
                side=side,along=(1-z[side]*1.28)*.5,upper=y[side]>0,right=x[side]>0,
                posts=i,up=.5+.64*y[i],near=z[i]>0,sign=np.sign(x[i]),chord=abs(x[i])>.91,
                ends=ends,top=y[ends]>0,plus=x[ends]>0,diagonal=cube.diagonals[ends],
                time=0.,start=0,drop=0,age=99.,note=9.,kick=9.,clap=9.,laugh=9.,
                mode=2,pitch=.45,slot=-1,bass=0.,steps=0.,slide=0.,turn=1.,lit=0.)


def lay(rgb,i,base,value):
    j=np.flatnonzero(value>.009)
    rgb[i[j]]+=value[j,None]*base


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",320,1010),start=0,drop=0,age=99.,note=9.,kick=9.,
                 clap=9.,laugh=9.,slot=-1,bass=0.,steps=0.,slide=0.,lit=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["time"]+=b
    v["age"]+=b
    v["note"]+=b
    v["laugh"]=0. if f.pad["laugh"].pressed else v["laugh"]+b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    if e.snap:
        v["turn"]*=-1.
    if s.drop:
        v.update(start=e.beats,age=0.,drop=s.drops,steps=0.,slide=0.)
        if f.track and f.track.phrase:
            v["drop"]=sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                          for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    n=e.beats-v["start"]
    act=(s.scene+v["drop"])%3
    t,k,clap,age=v["time"],v["kick"],v["clap"],v["age"]
    blast=max(0.,min(1.,10-age))
    go=max(s.drive,blast)
    chorus=(s.storm>.6 and v["drop"]>0 and s.calm<5) or blast>0
    inverted=bool(chorus)^f.pad["invert"].active
    twin=chorus and (v["drop"]==2 or n//16%2==1)
    flip=n//8%2
    # Set a standing wave for each syllable and swap its nodes on a repeat.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.31):
        mode=2 if h.pitch<.19 else 3 if h.pitch<.48 else 5
        if mode==v["mode"] and h.note:
            mode={2:3,3:5,5:2}[mode]
        v.update(mode=mode,pitch=h.pitch,note=0.,lit=1.-v["lit"])
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    slot=int(phase*4)
    if slot!=v["slot"]:
        v["slot"]=slot
        if slot and e.rumble>.14:
            v["steps"]+=(1 if flip else -1)*(.08+.24*e.rumble)
    v["slide"]+=(v["steps"]-v["slide"])*(1-np.exp(-b/.065))
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.11))
    bass,slide=v["bass"],v["slide"]
    pressure=f.knob["pressure"]
    sing=max(h.level,np.exp(-v["note"]/.48),max(0.,1-v["laugh"]/2))
    mode=v["mode"] if v["laugh"]>2 else (2,3,5,3)[int(v["laugh"]*2)%4]
    hat=max(0.,1-abs(phase-.52)*6)*min(1.,e.air*3.4)
    # Overhead feed lines. The clap travels from the manifold towards
    # the tanks, hat ticks live on the upper set of valves.
    i,a=v["side"],v["along"]
    forward=v["upper"]==inverted
    offset=np.where(v["right"],.5*flip,0.)
    vents=abs((a*5+slide+offset)%1-.5)
    lay(rgb,i,c["pilot"],(vents<.145)*forward*(.37+.53*bass)*go)
    lay(rgb,i,c["hot"],(vents>.4)*v["upper"]*hat*.84)
    if clap<.87:
        distance=abs(a-1.36*clap)
        lay(rgb,i,c["tip"],(distance<.21)*(~forward | (blast>.3))*(1.-clap*.6)*go)
    # Piston and return. A kick compresses a column of gas, the bass
    # punches dark nodes through it with each movement between kicks.
    i=v["posts"]
    u=1-v["up"] if inverted else v["up"]
    if act==2 and not blast:
        u=np.where(v["sign"]>0,1-u,u)
    # Valve flames are extensions of the two ends of the singing pipe.
    # On a held vowel they curl towards each other instead of dying out.
    tongue=.08+.065*mode*sing+.10*np.sin(t*2.3+v["sign"]*mode)
    rim=abs(u-tongue)
    lay(rgb,i,c["tip"],(rim<.076)*v["near"]*sing*.98)
    seat=np.minimum(u,1-u) if twin else u
    reach=(.18+.36*bass+.2*e.thump)*pressure
    notch=abs((u*(2+flip)+slide*v["sign"])%1-.5)
    gas=(seat<reach)&(notch>.16)&v["near"]
    lay(rgb,i,c["gas"],gas*(.34+.53*go))
    piston=abs(u-(.84-.77*np.exp(-k*4.1)))
    lay(rgb,i,c["gas"],(piston<.18)*(v["near"] | v["chord"])*(k<.78)*go)
    lay(rgb,i,c["hot"],(piston<.041)*v["near"]*(k<.68)*go*.54)
    if clap<.7:
        back=abs(u-(.95-1.32*clap))
        lay(rgb,i,c["tip"],(back<.144)*(v["sign"]==v["turn"])*go)
    if blast:
        lift=min(1.,age/1.2)
        level=1-(1-lift)**2
        if age>1.2:
            level=.5+.39*np.cos(np.pi*(age-1.2))
        gap=abs(v["up"]-level)
        lay(rgb,i,c["gas"],(gap<.31)*blast)
        lay(rgb,i,c["tip"],(gap<.085)*blast)
    # Igniters on the crowd's corners. The two banks alternate until
    # the sound breaks, leaving a pair of small pilot lights.
    i=v["ends"]
    on=(v["top"]==inverted)
    pair=(v["plus"]==bool((n//2)%2)) ^ v["top"]
    lay(rgb,i,c["gas"],(on | pair)*v["diagonal"]*(.39+.55*go))
    lay(rgb,i,c["tip"],(~v["diagonal"])*pair*max(e.crack,blast*.84)*go)
    # Actual flames. Outer chord carries the foot of every jet, the inner
    # chord lights only where the pressure antinodes rise above the holes.
    i,x=v["rail"],v["u"]
    active=(v["high"]==inverted)
    holes=round(f.knob["holes"])
    port=np.abs((x*holes)%1-.5)
    wave=.5+.5*np.cos(TAU*(mode*x+.5*v["lit"]+(.06+.14*h.shine)*np.sin(t*1.8)+.5*(~active)))
    crest=wave**1.5
    width=(.15+(.08+.16*sing)*crest+.05*bass)*pressure
    jet=(port<width)&(active | twin)
    outer=v["outer"]
    reflected=abs(x-.5) if flip else x-.5
    knock=abs(reflected-((min(clap*1.5,1.)-.5)*v["turn"]))
    lay(rgb,i,c["gas"],jet*outer*(.6+.37*go))
    lay(rgb,i,c["pilot"],(~active)*(knock<.24)*(clap<.72)*go)
    lay(rgb,i,c["gas"],(crest>.46)*(~active)*go*(.42+.55*bass)*outer)
    rgb *= s.light*(.22+.78*max(0.,min(1.,s.togo/8)))
    tongues=(wave>.74-.33*sing-.24*blast)&(~outer)&(active | twin)
    lay(rgb,i,c["tip"],tongues*(.56+.43*sing)*s.hero_light)
    lay(rgb,i,c["hot"],(wave>.9)*jet*outer*sing*s.hero_light*.66)
    rgb *= min(1.,.16+3.6*f.energy)
