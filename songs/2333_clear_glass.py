"""Disappear. A lens fills the front square. The blue ruled lines seen through
it bow out, and a felt wheel polishes the milk away in ever wider circles.
The voice catches gold in the glass. When the whole rim disappears the lines
spring straight and the last glint falls, skimming across the sill. On the
return two half lenses slip past one another and the reflections fall in pairs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Disappear", "artist": "INXS", "bpm": 125.01, "seconds": 250}
SWATCHES = {"glass": "#0961ff", "ray": "#48dfff", "milk": "#ddfbff",
            "gold": "#ff6604", "sun": "#fff4a7"}
KNOBS = {"Curve": Knob(1., 0., 1.8), "Felt": Knob(1., .45, 1.7)}
PADS = {"Polish": Pad("hold", "milk"), "Glint": Pad("fire", "gold")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.30).T
    front = (z>.77)
    rim = np.arctan2(y,x)/(2*np.pi)
    tracks={}
    for side in (1,-1):
        i=np.flatnonzero(front & ((x*side>.8)|(y<-.8)))
        tracks[side]=i, (1-y[i])+np.maximum(0,.91-x[i]*side)
    return dict(tracks=tracks,weight=np.where(front,1.,.43).astype('f'),score=Score(), hero=Hero("voice",310,990), x=x,y=y,z=z,
                rim=rim, front=front, r=np.hypot(x,y), grain=cube.rng.random(len(x)).astype('f'),
                post=cube.posts, rail=cube.rails, cross=cube.diagonals,
                t=0., wheel=0., slide=0., kick=8., snap=8., side=1,
                pivot=0, sparks=[], pitch=.5, hit=9., low=0.)


def bar(d, width):
    return np.clip((width-np.abs(d))*36+.5,0,1)


def tint(rgb, strength, colour):
    for k in range(3):
        rgb[:,k]+=strength*colour[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,990), sparks=[], kick=8., snap=8., hit=9., low=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    x,y,z,F=v["x"],v["y"],v["z"],v["front"]
    v["t"]+=b
    t=v["t"]
    if s.drop:
        v.update(pivot=e.beats,slide=0.,sparks=[],side=1)
    n=e.beats-v["pivot"]
    act=(s.scene+max(0,s.drops-1))%4
    swap=1-2*(n//8%2)
    split=(n//16%2==1) ^ (act==2)
    open_=min(1.,max(0.,(10-s.since)/2))
    go=max(s.drive,open_)
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.17))
    low=v["low"]
    v["wheel"]+=b*(.052+.082*go+.086*h.level+.23*f.pad["Polish"].held)
    v["slide"]+=b*(.07+.39*low)*swap
    v["hit"]+=b
    if h.note or f.pad["Glint"].pressed or s.drop:
        v["side"]*=-1
        v.update(pitch=h.pitch,hit=0.)
        v["sparks"]=v["sparks"][-2:]+[[v["side"],0.,h.pitch]]
    # Small discs pass over the four sides of the front rim. Each pass
    # leaves a clear sector behind it. In the break the milk clouds over.
    turn=v["wheel"]*(-1 if act in (1,2) else 1)
    diff=turn-v["rim"]
    lag=diff-np.floor(diff)
    pad=bar(lag-.5,.055*f.knob["Felt"])
    lens=(1-open_)*(.5+.5*np.cos(.19635*(n%32+f.audio.beat)))
    if not s.drops or s.calm>4 or f.pad["Polish"].held:
        lens=1.
    if s.togo<16:
        lens=min(lens,s.togo/16)
    milk=F*bar(v["r"]-1.05-.11*np.sin(6.28*turn),.080)
    frost=milk*(lag<.32)*(.19+.30*v["grain"])
    # A grid through a moving magnifier. Bass changes the spacing, a kick
    # pulls the axis through focus. At the drop everything lines up.
    bend=lens*f.knob["Curve"]
    kick=max(0.,1-v["kick"]*1.5)
    axis=.39*np.sin(t*.47)+.32*kick*swap
    u=y if act in (0,3) else x
    w=x if act in (0,3) else y
    q=u+(.35*w if not split else .46*w*np.sign(u))*(1-open_)
    q+=bend*(.63*np.sin(2.2*w+axis+z)-.4*u*u*u)
    q+=.48*z*(1-open_)+.17*low*w*(1-open_)
    depth=(abs(z)<.8) & (abs(y)>.75)
    q[depth]=z[depth]+.22*bend*x[depth]
    if act in (1,2):
        q[v["post"]]=y[v["post"]]*.81+axis
    phase=q*(1.14+.28*(act in (1,3)))+v["slide"]
    gap=phase-np.rint(phase)
    rulings=bar(gap,.082+.044*low+.070*open_)
    edge=bar(gap+.069,.033+.027*open_)
    # Keep the horizontal strips from filling at grazing incidence.
    ruled=v["post"] if act in (0,3) else (v["rail"] & (abs(z)>.8))
    cut=ruled | (depth if act in (0,3) else (F & v["post"]))
    power=(.43+.43*go+.35*open_)*v["weight"]*cut
    tint(rgb,power*rulings,c["glass"])
    tint(rgb,power*edge,c["ray"])
    tint(rgb,lens*frost,c["ray"])
    tint(rgb,.81*lens*F*pad,c["milk"])
    # The kick sends a pair of blue caustics out of the centre of the
    # sill, the snare splits the silvering overhead in the other direction.
    base=(y<-.77)&(abs(z)>.78)
    lid=(y>.77)&(abs(z)>.78)
    front=v["weight"]
    d=abs(x)-(.12+.79*(1-kick))
    foot=bar(d,.122+.10*low)*(.46+.54*kick)
    tint(rgb,base*foot*front*(.26+.8*go),c["ray"])
    snap=min(1.,v["snap"]*1.4)
    clap=bar(abs(x)-.94+.86*snap,.155+.073*e.crack)*(1-snap**3)
    tint(rgb,lid*clap*front*(.28+.77*go),c["milk"])
    # Reflections on the bevels and rays shining through towards the crowd.
    bevel=v["cross"] & ((x*y*swap>0) | (open_>0))
    tint(rgb,bevel*front*(.16+.56*low+.32*open_),c["ray"])
    if open_:
        fan=bar(abs(x)-.46-.23*np.sin(s.since*2),.26)
        tint(rgb,(lid|base)*front*fan*open_,c["ray"])
    rgb*=s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    # Each syllable gets a new crescent of sunlight. The glint drops down
    # the post, strikes the sill and skims across it.
    for side,age,pitch in v["sparks"]:
        fall=.64+.44*pitch
        a=min(1.,age/fall)
        for direction in ([side,-side] if s.drops>=2 or act==3 else [side]):
            i,along=v["tracks"][direction]
            d=along-(2*a*a+max(0.,age-fall)*2.3)
            shine=bar(d,.105+.06*h.level)
            tail=bar(d+.28,.265)
            hit=max(0.,1-age/2.1)*s.hero_light
            hot=np.flatnonzero(shine+tail>.02)
            if not len(hot):
                continue
            tail,shine=tail[hot],shine[hot]
            rgb[i[hot]]+=(hit*tail*1.28)[:,None]*c["gold"]+(hit*shine*1.4)[:,None]*c["sun"]
    v["sparks"]=[[d,a+b,p] for d,a,p in v["sparks"] if a+b<2.1]
    gleam=bar(v["rim"]-.25-.16*v["side"]*(.6+v["pitch"]),.047)
    tint(rgb,gleam*F*max(.83*h.level,np.exp(-v["hit"]/.38))*s.hero_light,c["gold"])
    rgb*=min(1.,.16+3*f.energy)
