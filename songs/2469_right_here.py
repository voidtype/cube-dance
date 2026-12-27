"""A bat maps a dark room. Blue calls peel away from one corner, accelerate
and fold back at the singer's pitch. A rose sliver remains wherever the voice
answered. At the final buzz the slivers join into one bright standing figure.
The next search finds a mirror image. Later the two exchange pieces, disappear
in the long break, then cast double echoes up from their feet."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Right Here (feat. Foxes) - Hot Since 82 Remix",
        "artist": "Rudimental, Foxes, Hot Since 82", "bpm": 122.0, "seconds": 517}
SWATCHES = {"call": "#192bff", "edge": "#728dff", "rose": "#ff0754", "answer": "#ffb3cd"}
KNOBS = {"range": Knob(1.,.6,1.5), "memory": Knob(1.,.25,2.6)}
PADS = {"ping": Pad("fire","edge"), "find me": Pad("hold","rose")}


def setup(cube):
    x,y,z = cube.xyz.T
    front = z>.99
    rail = cube.rails & (abs(x)<.999)
    # Distance fields start inside the corner pieces. Each spherical shell
    # cuts several rods, at a different angle on each one.
    gaps = []
    for sx,sy in ((-1,1),(1,1),(1,-1),(-1,-1)):
        r = np.sqrt((x-1.14*sx)**2+(y-1.14*sy)**2+(z-1.15)**2)
        gaps.append(r.astype(np.float32))
    post = np.flatnonzero(front & cube.posts)
    return dict(hero=Hero("voice",310,840), score=Score(), x=x,y=y,z=z,
                post=post, slot=np.clip(((y[post]+1)*4).astype(int),0,7),
                gaps=gaps, weight=np.where(front,1.,np.where(z>-.96,.33,.112)).astype(np.float32),
                floor=np.flatnonzero(rail & (y<0)), roof=np.flatnonzero(rail & (y>0)),
                ribs=np.flatnonzero(cube.rails & ~rail), corner=np.flatnonzero(front & cube.corners),
                outside=abs(x)>1.15, diag=cube.diagonals,
                t=0., waves=[], trace=np.zeros((2,8),np.float32),
                pitch=.45, note=9., kick=9., snap=9., start=0,
                index=0, side=1, step=-1, shift=0., slide=0.)


def mark(rgb,i,col,w):
    j = np.flatnonzero(w>.012)
    rgb[i[j]] += col*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,840), waves=[], note=9., kick=9., snap=9., start=0,
                 index=0, step=-1, shift=0., slide=0., side=1)
        v["trace"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["note"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if s.drop:
        v.update(start=e.beats, index=s.drops, waves=[])
        if f.track and f.track.phrase:
            p = f.track.phrases
            v["index"] = max(1,sum(q.kind=="chorus" and (not j or p[j-1].kind!="chorus")
                                   for j,q in enumerate(p) if q.time <= (f.track.elapsed or 0)+.18*s.span))
        v["side"] = 1 if v["index"]%2 else -1
    n = e.beats-v["start"]
    age,act = s.since, (s.scene+v["index"])%4
    mirror,flip = n//8%2, n//16%2
    t,k,r = v["t"],v["kick"],v["snap"]
    catch = min(1.,max(0.,(12-age)/3))
    lock = max(catch,float(f.pad["find me"].held))
    go = max(s.drive,catch)
    build = max(0.,min(1.,(24-s.togo)/20))
    energy = min(1.,.21+3*f.energy)
    target = v["side"]*(-1 if flip else 1)
    if age<10 and v["index"]==3:
        target *= (-1 if int(age/2)%2 else 1)
    src = (0 if target>0 else 1)
    if ((act==2 or mirror) and not build) or (v["index"]>=4 and age<9):
        src = 3-src
    # Hear a change of pitch even when two syllables run together.
    voice = h.note or (h.on and abs(h.pitch-v["pitch"])>.20 and v["note"]>.27)
    v["trace"] *= np.exp(-b/((1.94+2.7*build)*f.knob["memory"]))
    if voice or f.pad["ping"].pressed:
        v.update(note=0.,pitch=h.pitch)
        slot = min(7,max(0,int(h.pitch*8)))
        v["trace"][int(target>0),slot] = 1.
        if v["index"]>=2 and go>.54:
            v["trace"][int(target<0),7-slot] = .68
    # The kick sends a wider search pulse. The singer emits a short
    # doublet which returns to the opposite post as a coloured echo.
    if voice or e.kick or s.drop or f.pad["ping"].pressed:
        corner = src
        if not (voice or s.drop) and act in (1,3):
            corner = 3-src
        speed = (1.45+go*.91+build*1.65+.55*h.pitch)*f.knob["range"]
        v["waves"] = v["waves"][-2:]+[[corner,0.,speed,voice or f.pad["ping"].pressed,2.29+.78*h.pitch]]
    blue = np.zeros_like(v["x"])
    echo = np.zeros_like(blue)
    for w in v["waves"]:
        home,dist,speed,sung,limit = w
        w[1] += b*speed
        if dist>limit and not sung:
            continue
        returning = dist>limit
        d = v["gaps"][home ^ 1 if returning else home]
        gap = d-(dist-limit if returning else dist)
        width = (.103 if sung else .155)+.05*go+.059*catch
        arc = np.clip((width-abs(gap))*17,0,1)
        if sung:
            arc = np.maximum(arc,.53*np.clip((width*.55-abs(gap+.46-.22*build))*24,0,1))
        if returning:
            np.maximum(echo,arc*(1-.68*(dist-limit)/2.95),out=echo)
        else:
            np.maximum(blue,arc,out=blue)
    v["waves"] = [w for w in v["waves"] if w[1]<w[4]+(2.95 if w[3] else 0.)]
    rgb += (blue*v["weight"]*(.41+.46*go))[:,None]*c["call"]
    rgb += (echo*v["weight"]*(.38+.38*go))[:,None]*c["rose"]
    # Bass nudges a sound shadow across the floor in sixteenths. Kicks
    # punch out the middle, snaps spread the wings across the ceiling.
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    step = int(phase*4)
    low = min(1.,max(e.rumble,f.audio.bass))
    if step!=v["step"]:
        v["step"] = step
        if step and low>.15:
            v["shift"] += (.13+.24*low)*(-1 if mirror else 1)
    v["slide"] += (v["shift"]-v["slide"])*(1-np.exp(-b/.09))
    i = v["floor"]
    x = v["x"][i]
    u = abs(x) if act%2 else x
    shadow = (np.cos(5.2*u-3.1*v["slide"])>.7-.25*low)
    edge = abs(abs(x)-min(1.,1.76*k))
    weight = np.where(v["z"][i]>0,1.,.16)
    mark(rgb,i,c["rose"],shadow*weight*(.23+.62*low)*go)
    mark(rgb,i,c["edge"],(edge<.17)*(k<.7)*weight*go)
    i = v["roof"]
    u = v["x"][i]*target
    d = abs(u) if not flip else .5+.5*u
    slap = max(0.,1-r)
    mark(rgb,i,c["edge"],(abs(d-1.55*r)<.2)*slap*(.47+.59*go)*(v["z"][i]>0))
    i = v["ribs"]
    hat = min(1.,e.air*3)*max(0.,1-abs(phase-.51)*5)
    pin = np.cos(v["z"][i]*12+mirror*np.pi)>.69
    mark(rgb,i,c["edge"],pin*hat*go)
    # At the buzz all calls merge into a pair of blue brackets around
    # the figure. Their opening swaps from vertical to horizontal later.
    i = v["corner"]
    lit = v["x"][i]*target<0
    mark(rgb,i,c["call"],v["diag"][i]*lit*(.44+.55*go))
    if catch:
        i = v["roof"] if v["index"]%2 else v["floor"]
        mark(rgb,i,c["call"],(v["x"][i]*target<.51)*(v["z"][i]>0)*catch*.91)
    rgb *= s.light*(1-.81*build**2)
    # The return from each syllable stays on the exact strip it found.
    # A single person, a reflection, then two exchanging halves.
    i = v["post"]
    y = v["y"][i]
    here = v["x"][i]*target>0
    path = np.where(here,y,-y)
    memory = v["trace"][(v["x"][i]>0).astype(int),v["slot"]]
    centre = 1.58*v["pitch"]-.79
    if act==3:
        centre *= -1
    vocal = max(h.level,np.exp(-v["note"]/.44))
    halo = abs(path-centre)
    body = np.where(here,1.,.65 if v["index"] in (2,5) else 0.)
    if v["index"]==4:
        body = np.where(here | (y<-.18+.78*np.sin(1.57*t)),1.,0.)
    scan = abs(path-.74*np.sin(t*(.46+.49*go)))
    found = np.maximum(lock*body,memory*(.55+.32*go))
    found = np.maximum(found,(scan<.115+.078*low)*here*(.39+.43*go))
    bright = np.maximum(found,(halo<.13+.135*vocal)*here*(.5+.5*vocal))
    tint = 1-.52*build
    rgb[i] *= (1-.96*bright)[:,None]
    mark(rgb,i,c["rose"],bright*s.hero_light*tint)
    mark(rgb,i,c["answer"],(halo<.112)*vocal*(here | (lock>.5))*s.hero_light*tint)
    mark(rgb,i,c["answer"],(y>.72)*v["outside"][i]*body*lock*.83)
    rgb *= energy
