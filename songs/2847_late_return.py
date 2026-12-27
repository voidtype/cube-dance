"""One VHS that keeps coming back. The orange hire sticker jumps on the bass
as the violet slot tries to close. Two cream reels wind in opposite directions.
On the drop the slot eats the tape and tracking noise tears down both jambs.
The second drop plays the last eight beats of bass punches backwards.
On the third, the deck jams, repeating a short loop against the live hits."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"Back Again", "artist":"Rockwell", "bpm":172.0, "seconds":253}
SWATCHES = {"slot":"#8120ff", "tape":"#ff5100", "label":"#ff9210",
            "hub":"#fff1c7"}
KNOBS = {"spool":Knob(1,.3,2), "tracking":Knob(1,.1,2)}
PADS = {"eject":Pad("fire","label"), "rewind":Pad("hold","slot")}


def setup(cube):
    a=Place(cube)
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    mask=cube.rails & (abs(x)<.81) & (z>0)
    return dict(score=Score(),hero=Hero("bass",42,186),x=x,y=y,z=z,
                top=np.flatnonzero(mask & (y>0)),base=np.flatnonzero(mask & (y<0)),
                posts=np.flatnonzero(cube.posts),sides=np.flatnonzero(cube.rails & (abs(z)<.81)),
                trim=np.flatnonzero(cube.corners & (z>0)),
                lane=a.lane.astype(np.float32)-.5, snow=a.grain,
                spin=0.,hit=9.,kick=9.,snare=9.,jam=9.,at=0.,target=0.,which=1,
                notes=[],echo=[],clock=0.,start=0,take=0,reverse=9.,return_at=0.,tilt=1)


def light(rgb,i,c,a):
    j=np.flatnonzero(a>.008)
    if j.size:
        k=i[j]
        val=a[j].astype(np.float32,copy=False)
        for channel in range(3):
            rgb[k,channel]+=val*c[channel]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",42,186),notes=[],echo=[],clock=0.,start=0,take=0,
                 spin=0.,hit=9.,kick=9.,snare=9.,jam=9.,at=0.,target=0.,reverse=9.,tilt=1)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["clock"]+=b
    t=v["clock"]
    for key in ("hit","kick","snare","jam","reverse"):
        v[key]+=b
    landed=s.drop and (not f.track or not f.track.phrase or f.track.phrase.kind=="chorus" or s.togo<1)
    if landed:
        v.update(jam=0.,start=e.beats,take=v["take"]+1)
        if f.track and f.track.phrase:
            v["take"]=max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time<=f.track.phrase.time+.2))
        width=2 if v["take"]>=3 else 8
        v["echo"]=[(t+rep+t-when,-pos) for rep in range(0,8,width)
                   for when,pos in reversed(v["notes"]) if t-when<width] if v["take"]>1 else []
    while v["echo"] and v["echo"][0][0]<=t:
        _,v["return_at"]=v["echo"].pop(0)
        v["reverse"]=0.
    if h.note or f.pad["eject"].pressed:
        v["which"]*=-1
        v["hit"]=0.
        v["target"]=v["which"]*(.14+.41*h.pitch)
        v["notes"]=[p for p in v["notes"] if t-p[0]<8]+[(t,v["target"])]
    if e.kick or landed:
        v["kick"]=0.
    if e.snap or landed:
        v["snare"]=0.
        v["tilt"]*=-1
    v["at"]+=(v["target"]-v["at"])*(1-np.exp(-b/.075))
    block=e.beats-v["start"]
    swap=1-2*(block//8%2)
    mode=(block//32+v["take"])%4
    backwards=f.pad["rewind"].held or v["take"]==2 and v["jam"]<8
    ramp=min(1.,max(0.,(11-v["jam"])/3))
    force=max(s.drive,ramp)
    if f.track and f.track.phrase and f.track.phrase.kind in ("down","intro","outro"):
        force*=.32
    quiet=force<.42
    x,y,z=v["x"],v["y"],v["z"]
    low=min(1.,.65*e.rumble+.45*h.level)
    hit=np.exp(-v["hit"]/.39)
    thrust=max(0.,1-v["kick"]/1.16)
    jam=v["jam"]
    # The cassette is swallowed, winds up and then flies back along the depth rails.
    i=v["sides"]
    head=.76-1.51*np.sin(np.pi*min(1.,v["kick"]*.95))
    slot=z[i]-head+.11*v["lane"][i]
    skid=np.clip(1.35-abs(slot)/.29,0,1)*(v["kick"]<1.12)*((y[i]*swap<0) | (ramp>.3))
    light(rgb,i,c["slot"],skid*force)
    light(rgb,i,c["label"],(abs(slot)<.072)*skid*force)
    # Mismatched winding diameters. The bass transfers tape from one reel to the other.
    way=-1 if backwards else swap
    v["spin"]+=b*way*(.16+.42*force+.61*low+.53*hit)*f.knob["spool"]
    i=v["posts"]
    sign=np.sign(x[i])
    front=z[i]>0
    shift=.24*np.sin(t*.42)*sign
    if mode==1:
        shift+=.29*sign*thrust
    if mode==2:
        shift+=.22*np.sign(z[i])*np.cos(t*1.61)
    if mode==3:
        shift+=.26*v["tilt"]*e.crack
    centre=y[i]-shift-.16*v["lane"][i]
    radius=.24+.16*force+.15*low*swap*sign
    angle=centre*3.8+sign*v["spin"]+.37*v["lane"][i]
    tooth=abs(angle-np.rint(angle))
    drum=(abs(centre)<radius)
    belt=drum*(tooth<.215)*front
    light(rgb,i,c["slot"],belt*(.57+.36*low))
    light(rgb,i,c["hub"],(abs(centre)<.105)*front*(.55+.41*low))
    light(rgb,i,c["label"],(abs(abs(centre)-radius)<.058)*front*(.4+.5*hit))
    # Tracking error on the snare. Rows tear sideways across individual strips.
    age=v["snare"]
    speed=-1 if backwards or mode==3 else 1
    row=y[i]*speed-.79+1.61*age+.11*v["tilt"]*sign
    row+=v["lane"][i]*.37*f.knob["tracking"]
    fuzz=.34+.66*(v["snow"][i]>.28)
    light(rgb,i,c["tape"],(abs(row)<.21)*front*fuzz*(.29+.71*force))
    light(rgb,i,c["hub"],(abs(row)<.057)*front*force)
    if ramp:
        # Loose tape in a long loop. At the last jam it folds over itself twice.
        r=y[i]+.31*sign*np.sin(2*jam)+.37*v["lane"][i]
        if v["take"]>=3:
            r=2*abs(r)-.83
        tangle=abs(r-.53*np.cos(2.4*jam))
        light(rgb,i,c["tape"],(tangle<.30)*ramp)
        light(rgb,i,c["hub"],(tangle<.07)*front*ramp)
    # The latch clicks shut alternately on the left and right.
    i=v["trim"]
    catch=(x[i]*v["tilt"]>0) ^ (y[i]>0)
    light(rgb,i,c["slot"],catch*(.38+.51*thrust))
    light(rgb,i,c["tape"],(~catch)*e.crack*force*(v["snare"]<.58))
    i=v["base"]
    gap=abs(x[i])-.66*thrust
    teeth=abs(x[i]*5-np.rint(x[i]*5))
    light(rgb,i,c["slot"],(gap>-.1)*(teeth<.22)*(not quiet and not backwards)*(.52+.43*force))
    light(rgb,i,c["tape"],(abs(gap)<.15)*(.35+.62*force)*(v["reverse"]>.74))
    if v["reverse"]<1.2:
        ghost=abs(x[i]-v["return_at"])
        light(rgb,i,c["hub"],(ghost<.27)*np.exp(-v["reverse"]/.54))
    rgb*=s.light*(.18+.82*np.clip(s.togo/8,0,1))
    # Skew hire sticker with a cream barcode. A note shoves it back out at us.
    i=v["top"]
    slant=x[i]-.14*v["lane"][i]-.06*e.crack
    at=v["at"]*(.58+.42*hit)
    sticker=slant-at
    width=.22+.14*hit+.11*ramp
    light(rgb,i,c["slot"],(abs(sticker)>width+.12)*(abs(sticker)<width+.29)*(.34+.47*force)*s.light)
    light(rgb,i,c["label"],(abs(sticker)<width)*(.57+.43*hit)*s.hero_light)
    bars=abs(sticker+.09)<.13
    code=(np.cos(69*sticker)>.05)*bars
    light(rgb,i,c["hub"],code*(.45+.55*low)*s.hero_light)
    if v["take"]>=3 and jam<8:
        # A stuck frame folds the hire label into two torn halves.
        rgb[i]*=(abs(x[i])>.22)[:,None]
        light(rgb,i,c["tape"],(abs(abs(x[i])-.55)<.16)*ramp)
    elif jam<3:
        light(rgb,i,c["hub"],(abs(sticker)>width+.08)*(1-jam/3)*s.hero_light)
    rgb*=min(1.,.11+3.6*f.energy)
