"""Meet Me In Montauk. Two halves of a remembered beach, ice blue surf and
apricot sun, keep coming within a step of each other on the front lintel.
Each pluck throws a curl further up the strand. In the break the sea recedes,
leaving the two thin tips almost touching. They meet on the drop and spill
down one another's coast. Later the reflection comes up to meet the wave,
then a double tide crosses at the roof and the floor together.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Meet Me In Montauk - Original Mix", "artist": "Signalrunners",
        "bpm": 128.0, "seconds": 560}
SWATCHES = {"surf": "#00cdee", "deep": "#064aa8", "sun": "#ff842b", "salt": "#d1fffa"}
KNOBS = {"swell": Knob(1.,.55,1.55), "undertow": Knob(1.,.35,1.9)}
PADS = {"meet": Pad("fire","salt"), "swap": Pad("toggle","sun")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    # Fold the shoreline at its meeting point. Each half measures four
    # metres, with a small roll around the projecting corner pieces.
    post = cube.posts
    cross = (np.abs(z)<1.01) & cube.rails
    middle = np.where(post,2-y,np.where(y>0,np.abs(x),4-np.abs(x)))
    middle[cross] = np.where(y[cross]>0,1.,3.)-.58*z[cross]
    middle[cube.corners] = np.where(y[cube.corners]>0,1.,3.)
    middle += .25*(np.abs(x)-np.abs(y))*cube.corners
    lane = np.where(post, np.abs(x), np.abs(y))>1.15
    at = middle+.095*lane-.046*(np.abs(z)>1.15)
    far = np.where(cross,(1-z)*.5,(z<0)*1.).astype(np.float32)
    # A missing strip between the bright water and its darker reflection.
    # Use only the inner rail for the distant reflection. Keep its
    # corner crosses, so the print never competes with the real wave.
    ix = np.flatnonzero((z>.97) | (cross & lane) | ((z<-.97) & ~lane & ~cube.corners) | cube.diagonals)
    return dict(ix=ix,hero=Hero("lead",300,650),score=Score(), d=at[ix].astype(np.float32),
                far=far[ix], side=np.sign(x[ix]), line=lane[ix], near=z[ix]>.97, cross=cross[ix],
                rim=cube.diagonals[ix], grit=cube.rng.random(len(ix)).astype(np.float32),
                time=0., turn=0., age=99., start=0, act=0, kick=9., clap=9.,
                note=9., pitch=.5, hand=-1, curls=[], low=0., roll=0.)


def add(rgb, colour, a):
    a = np.asarray(a,dtype=np.float32)
    for channel in range(3):
        rgb[:,channel] += a*colour[channel]


def render(f,out):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",300,650), time=0., turn=0., age=99., start=0, act=0,
                 kick=9., clap=9., note=9., pitch=.5, curls=[], low=0., roll=0.)
    rgb = np.zeros((len(v["ix"]),3),np.float32)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v["start"],v["act"] = e.beats,s.drops
        if f.track and f.track.phrase:
            v["act"] = sum(q.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                           for i,q in enumerate(f.track.phrases) if q.time<=(f.track.elapsed or 0)+.06) or s.drops
    if s.drop or f.pad["meet"].pressed:
        v.update(age=0.,turn=0.,curls=[])
    else:
        v["age"] += b
    v["time"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.16))
    v["note"] += b
    age,low,act = v["age"],v["low"],v["act"]
    opening = np.clip((10-age)/2,0,1)
    go = max(s.drive,opening)
    build = np.clip(1-s.togo/24,0,1)
    n = e.beats-v["start"]
    mode = (n//32+act)%4
    lead = 1-2*(n//8%2)
    v["turn"] += b*(.19+.59*go)*f.knob["undertow"]
    v["roll"] += b*(.31+.36*low+.65*go)
    tide,roll = v["turn"],v["roll"]
    # The tide gets closer with every call. One side runs late for eight
    # beats, then the other. Empty water opens between the two on the snare.
    side,d,far = v["side"],v["d"],v["far"]
    span = .53+.81*go+.32*(n//16%2)
    phase = tide*(.5 if mode==1 else 1.) + lead*side*(.58 if mode!=2 else 1.5)
    centre = .21+span*(1+np.sin(phase))*.72+.27*e.crack
    centre = centre*(1-build)+.075*build
    mirror = act%3==2 or mode==3
    if age < 8:
        # A single expanding arc, then two returning from opposite ends.
        journey = age*(1 if act%3!=2 else .75)
        centre = 4-abs(journey%8-4)
        if act%3==0:
            centre = 2-abs(2-journey%4)
    q = d+.38*far*np.sin(roll*.63+side)+.11*np.sin(3.1*d-roll+.51*side)
    if (act%3==0 and age<8) or (age>=8 and mode==2):
        q = np.minimum(q,4-q)
    elif mirror and age>=8:
        q = 4-q
    off = q-centre
    # The sea folds over into a broken cap with a dark channel behind it.
    breadth = (.47+.14*go+.22*low+.33*opening)*f.knob["swell"]
    if age<8:
        # Initially the paired tips fill outwards from the meeting point.
        off *= 1 if journey < .73 or journey>4 else -1
    water = np.clip((off+.12)*15,0,1)*np.clip((breadth-off)*6,0,1)
    ridge = np.abs(off)<.088+.052*e.thump
    channel = (off>.24)&(off<.35)&v["line"]
    weight = (1-.62*far)*(.53+.32*go+.21*opening)
    weight *= np.where(v["rim"],.56,1.)
    warm = ((side>0) ^ bool(act%2) ^ f.pad["swap"].active)
    if n//16%2 and age>=8:
        warm ^= far>.6
    wet = water*weight*~channel
    add(rgb,c["sun"],wet*warm)
    add(rgb,c["surf"],wet*~warm)
    add(rgb,c["salt"],ridge*weight*(.52+.42*opening))
    # Bass drags a second, indigo breaker back towards the floor. It
    # crosses the uprights in opposition to the bright water.
    back = 3.42-.73*np.cos(roll*.78+.57*side+far)-.66*low
    width = .22+.15*low+.07*opening
    undertow = np.abs(d-back)
    add(rgb,c["deep"],(undertow<width)*(.33+.48*go)*(1-.64*far)*(1-.77*water))
    # A kick sends surf up BOTH sides from the middle of the floor.
    kick = v["kick"]
    trail = kick*3.66-(4-d)
    thrust = np.clip((.67-trail)*2,0,1)*np.clip((trail+.12)*10,0,1)
    add(rgb,c["surf"],thrust*(1-.94*far)*go*max(0.,1-kick*.69))
    # Each clap pulls a scalloped edge away from the upper water.
    clap = v["clap"]
    if clap<1.15:
        spray = (np.abs(d-.16-clap*1.95)<.34)*(v["grit"]>.29)
        add(rgb,c["sun"],spray*(1-.96*far)*go*max(0.,1-clap*.82))
    hat = np.clip(1-abs(f.audio.beat-.5)*5,0,1)*min(1.,e.air*3.6)
    add(rgb,c["salt"],v["cross"]*(v["grit"]>.76)*hat*go)
    if opening:
        # At contact the reflection strikes the underside of the wave.
        twin = np.abs(4-d-centre)
        add(rgb,c["surf"],(twin<.31)*opening*(.82-.49*far))
        add(rgb,c["salt"],(twin<.095)*opening*v["line"])
    if age < 1.5:
        # The first touch stays at the centre while the two crests part.
        join = (np.abs(d-.05)<.34*(1-age/1.5)) & v["near"]
        add(rgb,c["salt"],join*.94)
    rgb *= s.light*(1-.78*build**2)

    # Each distinct note draws another short, curling lip ahead of the surf.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.145 and v["note"]>.23):
        v.update(pitch=h.pitch, hand=-v["hand"], note=0.)
        v["curls"] = v["curls"][-2:]+[[0.,v["hand"],h.pitch]]
    for curl in v["curls"]:
        curl[0] += b
        a,hand,tone = curl
        pos = .2+2.86*tone+.67*np.sin(2.8*a)
        head = np.abs(d-pos*(1-build))
        trace = (side==hand)&v["near"]&(head<.21+.09*tone)
        add(rgb,c["salt"],trace*np.exp(-a/1.05)*s.hero_light)
    v["curls"] = [q for q in v["curls"] if q[0]<2.1]
    out[v["ix"]] = rgb*min(1.,.24+3*f.energy)
