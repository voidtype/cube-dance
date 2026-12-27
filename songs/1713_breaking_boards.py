"""A red knife hand measures a stack of pine planks. Each stab pulls the hand
back and sets it down again. The kick lifts the stack off its red belt and
the snare sends a crack through the wood. On the drop the hand splits into
two strokes, chopping down the front, throwing splinters out along the floor.
The next time the stack breaks from both ends and the halves fly up too."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Breakin' Badboy", "artist": "Drumsound & Bassline Smith, Drumsound, Bassline Smith", "bpm": 174.0, "seconds": 271}
SWATCHES = {"pine": "#ffbc72", "grain": "#ce541c", "wrap": "#f80025", "chip": "#ffe6ba"}
KNOBS = {"reach": Knob(1., .55, 1.45), "fracture": Knob(1., .55, 1.6)}
PADS = {"chop": Pad("fire","wrap"), "double": Pad("hold","chip")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    i = np.flatnonzero(cube.posts)
    # A stroke folds down over the top corners. The splinters can take
    # either of the two other branches when they reach the bottom corners.
    u = np.where(cube.posts, 2-y, np.where(y>0,abs(x),4-abs(x)))
    j = np.flatnonzero(z>.77)
    palm = (j, u[j], np.sign(x[j]))
    def ends(mask):
        i = np.flatnonzero(mask)
        d = np.where(abs(z[i])>abs(x[i]),1-abs(x[i]),1-z[i])
        return i,d, np.sign(x[i]), cube.diagonals[i], z[i]
    return dict(hero=Hero("stab", 350, 1190), score=Score(), palm=palm,
                post=(i, y[i], np.sign(x[i]), z[i]>0, abs(x[i])>1),
                bottom=ends(~cube.posts & (y<0)), top=ends(~cube.posts & (y>0)),
                kick=9., split=9., strike=99., jab=9., hand=1, start=0,
                count=0, time=0., pitch=.5, weight=0., leaning=0.)


def ink(rgb, i, colour, level):
    j = np.flatnonzero(level>.01)
    rgb[i[j]] += level[j,None]*colour


def render(f, rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v.update(kick=9.,split=9.,strike=99.,jab=9.,start=0,count=0,time=0.,
                 weight=0.,leaning=0.,hero=Hero("stab",350,1190))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["time"] += b
    if s.drop:
        v.update(start=e.beats,count=s.drops)
        if f.track and f.track.phrase:
            v["count"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                             for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    act = (s.scene+v["count"])%3
    second = v["count"]>=2 or f.pad["double"].held
    force = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,force)
    tense = max(0., min(1.,1-s.togo/9))
    v["weight"] += (e.rumble-v["weight"])*(1-np.exp(-b/.19))
    low = v["weight"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["split"] = 0. if e.snap else v["split"]+b
    v["jab"] += b
    if h.note:
        v.update(hand=-v["hand"],jab=0.,pitch=h.pitch)
    # Set the hand over the next board. Through the long choruses the
    # drummer can break the fresh stack on an accent every four or eight beats.
    v["strike"] += b
    if s.drop or f.pad["chop"].pressed or (go>.55 and s.storm>.6 and
            (e.snap or h.note) and v["strike"]>(3.6 if n//16%2 else 7.4)):
        v["strike"] = 0.
    age = v["strike"]
    chop = min(1., max(0., (2.8-age)*1.4))
    leap = np.sin(np.pi*min(1., v["kick"]*1.48))
    slap = max(0., 1-v["split"]*1.28)
    measure = .5+.5*np.sin(v["time"]*np.pi/2)
    boards = min(5, 1+int(v["time"]//16)) if not v["count"] else 5
    if s.calm>6:
        boards = 2+int(2*e.lift)
    if s.storm>.6 and s.since>12:
        boards = 3+(n//8)%3
    if tense or chop:
        boards = 5
    # Each pair of board ends gets its own break time, impulse and fall.
    # On the far pair the delay shows the stack tipping away from us.
    i,y,x,front,outer = v["post"]
    lean = .075*np.sin(v["time"]*.84) if act==0 else .035*(-1 if n//8%2 else 1)
    lift = (.19*leap-.095*low)*go
    light = np.where(front, .67+.20*go, .035+.067*go+.28*force)
    for j in range(boards):
        rest = -.64+.305*j
        rank = min(j,4-j) if second else 4-j
        since = age-.196*rank-.23*(~front)
        fall = np.clip(since,0,1.5)
        side = np.where((j%2==0)==(x>0),1.,-.76)
        hit = np.maximum(0.,1.-fall*.94)*chop*(since>=0)
        offset = fall*(side*.64-1.03*fall)*chop*f.knob["fracture"]
        centre = rest+(lift+lean*x)*(1-chop)+offset
        gap = abs(y-centre)
        width = .087+.012*force+.018*low
        slab = np.clip(56*(width-gap),0,1)*light
        split = (abs(y-rest)<.058)*(since>0)*chop
        slab *= (1-split)*(1-.86*hit)
        ink(rgb,i,c["pine"], slab*(.57+.15*outer+.17*force))
        ink(rgb,i,c["grain"], (gap<.031)*slab)
        ink(rgb,i,c["chip"], (gap<.054)*(since>=0)*hit*light*.84)
    # Belt tied around the bottom, two tails opposite one another.
    # A clap tears a seam through it. The bass draws the knot tight.
    for name in ("bottom","top"):
        i,d,x,diag,z = v[name]
        face = np.where(z>.7,1.,.38*go*(z>-.22))
        top = name=="top"
        if not top:
            belt = abs(d-(.76-.59*low+.08*x*measure))
            ink(rgb,i,c["wrap"], (belt<.182+.108*leap)*face*(.53+.36*go))
            ink(rgb,i,c["grain"], (d<.12)*face*(.18+.26*low)*(~diag))
        if top or act==0:
            gap = abs(d-(1.-1.84*v["split"]))
            ink(rgb,i,c["grain"], (gap<.28)*slap*face)
            ink(rgb,i,c["chip"], (gap<.104)*slap*face*.83)
        if chop and (not top or second):
            flight = (age-(.16 if second else .72))*1.12
            tail = flight-d
            chips = (tail>0)&(tail<.95)&((tail*4.6+.12*x)%1<.52)
            ink(rgb,i,c["pine"], chips*chop*face)
            ink(rgb,i,c["wrap"], (abs(tail)<.15)*chop*face)
        if force:
            ink(rgb,i,c["wrap"], diag*face*force)
    rgb *= s.light*(1-.81*tense)*(1-.18*h.shine)
    # The little finger leads, the rest of the red wrap covers the wrist.
    i,u,x = v["palm"]
    approach = (1.84-.305*(boards-3))+.22
    aim = .27+.39*measure+.53*min(1.,v["jab"]*3)*h.shine+.23*v["pitch"]
    aim = aim*(1-tense)+.23*tense
    v["leaning"] += (aim-v["leaning"])*(1-np.exp(-b/.13))
    pos = min(approach,v["leaning"]*f.knob["reach"])
    if chop:
        pos = min(3.95,1.05+1.62*age)
    dist = pos-u
    if chop and second:
        pos = 1.05+1.24*(1-abs(1-min(2.,age*1.52)))
        dist = pos-np.minimum(u,4-u)
    hand = np.where((x==v['hand']) | bool(chop) | f.pad['double'].held, 1., 0.)
    reach = (.62+.21*go+.2*h.level)*f.knob["reach"]
    red = (dist>-.08)&(dist<reach)
    power = s.hero_light*hand*(.73+.23*max(h.level,force))
    ink(rgb,i,c["wrap"], red*power*1.14)
    ink(rgb,i,c["chip"], (abs(dist)<.079)*power*(.48+.42*np.exp(-v["jab"]/.34)))
    rgb *= min(1.,.14+3.6*f.energy)
