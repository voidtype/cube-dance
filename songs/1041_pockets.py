"""Pockets. A white cue ball banks along the front cushions, leaving a chalk line.
The wobble bends the green cushions inwards, the kick drives the cue and a
snare rattles two brass jaws. In the break the ball rolls almost to a stop.
It falls into the called pocket and eight striped balls cannon out. The next
break shot sends them up the uprights instead, then through the table in pairs.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pockets", "artist": "OPIUO", "bpm": 117.0, "seconds": 312}
SWATCHES = {"baize": "#00bd61", "chalk": "#95ffcf", "ivory": "#fffce3",
            "brass": "#ff9f20", "stripe": "#ff390b"}
KNOBS = {"spin": Knob(1., .35, 1.85), "cushion": Knob(1., .45, 1.55)}
PADS = {"break shot": Pad("fire", "stripe"), "bank": Pad("fire", "ivory")}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    # Unroll the four front cushions, starting at the bottom left.
    front = np.flatnonzero(z > .83)
    a, b = x[front], y[front]
    q = np.where(abs(a) > abs(b), np.where(a < 0, 1+b, 5-b),
                 np.where(b > 0, 3+a, 7-a))*.5
    legs = {}
    for i in range(8):
        for bit in (1, 2, 4):
            j, along = cube.route(i, i ^ bit)
            legs[i, bit] = j, along.astype(np.float32)
    return dict(score=Score(), hero=Hero("lead", 285, 735), near=g.near,
                front=front, q=q, legs=legs, gap=g.arm.astype(np.float32),
                trim=cube.diagonals, post=cube.posts, floor=cube.rails & (y<0),
                depth=np.where(z>.7, 1., np.where(z<-.7,.42,.68)).astype(np.float32),
                side=x*y>0, heat=np.zeros(8,np.float32), pos=.35, way=1,
                age=99., kick=9., click=9., speed=0., clock=0., ball=0.,
                start=0, shot=0, pitch=.5, hit=9., pair=False)


def add(rgb, colour, amount):
    for k in range(3):
        rgb[:, k] += colour[k]*amount


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,735), age=99., kick=9., click=9., speed=0.,
                 shot=0, hit=9., start=0, pos=.35, clock=0.)
        v["heat"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    alive = min(1., .15+3.5*f.energy)
    if s.drop or f.pad["break shot"].pressed:
        v.update(age=0., start=e.beats, shot=v["shot"]+1, ball=0.)
        if s.drop and f.track and f.track.phrase:
            phrases = f.track.phrases
            v["shot"] = max(1, sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                                    for j,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)+.1))
        v["heat"][:] = 1.
    v["age"] += dt
    age = v["age"]
    n = e.beats-v["start"]
    rush = min(1., max(0., (10-age)/2))
    go = max(rush, s.drive)
    v["clock"] += dt*(.12+.88*go)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["click"] = 0. if e.snap else v["click"]+dt
    v["hit"] += dt
    if e.snap:
        v["pair"] = not v["pair"]
    if h.note or f.pad["bank"].pressed or (h.on and abs(h.pitch-v["pitch"])>.22 and v["hit"]>.28):
        v.update(hit=0., pitch=h.pitch, speed=.86+.55*h.pitch)
        if f.pad["bank"].pressed or (n//8%2 and h.pitch<.38):
            v["way"] *= -1
    v["speed"] *= np.exp(-dt/.47)
    v["heat"] *= np.exp(-dt/.6)
    # Bank between two stops, lengthening the shot every other phrase.
    low = min(1., e.rumble)
    rate = (.12 + go*(.43+.33*low+.45*e.thump)+v["speed"])*f.knob["spin"]
    if s.togo < 3:
        target = round(v["pos"]) if s.togo < 1 else round(v["pos"]+.65*v["way"])
        v["pos"] += (target-v["pos"])*min(1.,dt/max(.02,s.togo))
    else:
        v["pos"] += v["way"]*dt*rate
        limit = 3.93 if (n//16)%2 else 3.18
        if v["pos"]>limit or v["pos"]<.05:
            v["way"] = -1 if v["pos"]>limit else 1
    q = v["pos"]
    if abs(round(q)-q)<.14:
        v["heat"][(1,3,7,5)[round(q)%4]] = 1.
    r, depth = v["gap"], v["depth"]
    # Black pockets with a brass lip. A sharp hit springs two opposite jaws.
    slap = v["click"]
    pair = v["side"]==v["pair"]
    lip = .267 + .065*low + .14*pair*max(0.,1.-slap*2)
    warm = v["heat"][v["near"]]
    rim = abs(r-lip)<(.033+.014*go+.027*warm)
    add(rgb,c["brass"],rim*depth*(.42+.23*go+.48*warm))
    add(rgb,c["brass"],v["trim"]*(.11+.48*warm)*depth)
    if slap<.85:
        jaw = pair*(abs(r-.22-1.06*slap)<.12)
        add(rgb,c["chalk"],jaw*depth*go*(1.-slap))
    # Broad baize pads squash against the shot. Kick pushes a pair of
    # cue sticks down the bottom rails, brass ferrule and a chalked tip.
    center = .74+.14*np.sin(1.57*v["clock"]+2.8*v["side"])
    belt = abs(r-center)<(.045+.11*low+.012*rush)*f.knob["cushion"]
    side = v["post"] | ((v["side"]==(n//8%2)) & (depth>.5))
    add(rgb,c["baize"],belt*side*depth*(.21+.52*go+.15*low)*(1-.46*rush))
    k = v["kick"]
    if k<.94:
        d = r-(.33+.66*min(1.,k*2.4))
        cue = v["floor"] & (d<0) & (d>-.39)
        add(rgb,c["brass"],cue*depth*go*(1.-k))
        add(rgb,c["ivory"],v["floor"]*(abs(d)<.082)*go*depth*(1.-k))
    # Four opposing pairs. Their velocities diverge after the first bank.
    if age<32:
        v["ball"] += dt*(.57+.22*low+.41*e.thump)*f.knob["spin"]
        for i in range(8):
            axis = (v["shot"]-1+n//8)%3
            bit = (4,2,1)[axis if axis!=2 or age<2 or i%2==0 else 0]
            travel = v["ball"]*(1.+.037*((i*5)%8))
            u = .5-abs((travel % 1)-.5)
            j, along = v["legs"][i,bit]
            off = abs(along-u)
            power = (1. if i%2 else .64)*max(rush,go*.83)*min(1.,(32-age)*.25)
            body = off < (.067+.035*rush)
            band = off < .016
            tone = c["stripe"] if i%2 else c["brass"]
            hot = j[body]
            rgb[hot] = tone*power
            rgb[j[band]] += c["ivory"]*(power*.95)
            if u<.07:
                v["heat"][i] = max(v["heat"][i],.68)
    rgb *= s.light*(.28+.72*min(1.,max(0.,s.togo/8)))*(1-.17*h.shine)
    # Front cue ball has a dark surround and a long tapered chalk mark.
    j = v["front"]
    d = (v["q"]-q+2)%4-2
    hit = np.exp(-v["hit"]/.35)
    size = .068+.028*h.level+.045*hit
    tail = np.clip(1+d*v["way"]/(.22+.23*go+.19*hit),0,1)*(d*v["way"]<0)
    rgb[j[abs(d)<size+.04]] *= .05
    rgb[j] += (tail*s.hero_light*.53)[:,None]*c["chalk"]
    white = (.74+.5*hit+.24*h.level)*s.hero_light*min(1.,age*2.3)
    rgb[j[abs(d)<size]] += white*c["ivory"]
    rgb *= alive
