"""Intimate. One pink magnet drags a violet one round the glass of an aquarium.
The high synth jerks the leading pole, the follower slips and catches, and a cyan
hairline spits static between them. On impact the glass flies down all four seams.
The poles weld into one trembling white ingot. Next time the reflection welds too,
on the opposite rim, and the pair can break apart and strike again on the snare."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Intimate", "artist": "Crystal Castles", "bpm": 125.98, "seconds": 285}
SWATCHES = {"bruise": "#8022ff", "sore": "#ff126c", "pane": "#05d8f8", "weld": "#fff0ff"}
KNOBS = {"pull": Knob(1., .35, 1.85), "gap": Knob(1., .3, 2.4)}
PADS = {"smash": Pad("fire", "pane"), "repel": Pad("hold", "sore")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Unroll the window in edge lengths, zero at the top centre.
    vertical = np.abs(x)>np.abs(y)
    u = np.where(vertical, np.sign(x)*(1-y*.5), np.where(y>0,x*.5,2-x*.5))
    depth = cube.rails & (np.abs(z)<np.abs(x))
    face = ~depth & (z>0)
    back = ~depth & (z<-.965) & ~cube.corners
    rings = [(i,u[i]) for i in map(np.flatnonzero,(face,back))]
    i = np.flatnonzero(depth)
    return dict(hero=Hero("lead",730,1460), score=Score(), rings=rings,
                edge=i, d=(1-z[i])*.5, sign=np.sign(x[i]), top=y[i]>0,
                flecks=cube.rng.random(cube.n).astype(np.float32),
                turn=0., slip=0., debt=0., k=9., snap=9., hit=99.,
                tone=9., pitch=.5, start=0, side=1, low=0., clock=0.)


def band(d, size):
    return np.clip((size-np.abs(d))*64+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",730,1460),turn=0.,slip=0.,debt=0.,k=9.,
                 snap=9.,hit=99.,tone=9.,start=0,side=1,low=0.,clock=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["clock"] += dt
    if s.drop or f.pad["smash"].pressed:
        v.update(hit=0.,debt=0.,slip=0.,turn=0. if s.drops%2 else 1.,start=e.beats)
    else:
        v["hit"] += dt
    age = v["hit"]
    n = e.beats-v["start"]
    act = (s.scene+max(0,s.drops-1))%4
    reverse = (-1 if (n//8)%2 else 1)*(-1 if f.reverse else 1)
    fused = min(1.,max(0.,(10-age)/2))
    drive = max(s.drive,fused)
    v["k"] = 0. if e.kick or s.drop else v["k"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.16))
    k,snap,low = v["k"],v["snap"],v["low"]
    if e.snap:
        v["side"] *= -1
    v["tone"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["tone"]>.26):
        v.update(tone=0.,pitch=h.pitch)
        v["debt"] += reverse*(.18+.37*h.pitch)*f.knob["pull"]
    tug = v["debt"]*(1-np.exp(-dt/.115))
    v["debt"] -= tug
    move = tug+dt*reverse*(.085+drive*(.21+.16*(act==2)))
    if age<.42:
        move *= .1
    v["turn"] = (v["turn"]+move)%4
    # Lost travel in the coupling stretches the air gap. It recoils fast
    # when it exceeds the grip of the magnet.
    lost = v["slip"]+abs(tug)
    v["slip"] = lost*np.exp(-dt*(9 if lost>.38 or k<.17 else 2.5))
    pull = max(h.level,.92*np.exp(-v["tone"]/.39))
    apart = (.086*f.knob["gap"]+.52*v["slip"]+.24*e.crack*drive)*(1-fused)
    if f.pad["repel"].held:
        apart,fused = .52,0.
    at = v["turn"]+.044*np.sin(31*age)*fused*(.4+e.thump)
    length = .265+.18*low+.09*drive+.09*pull+.08*fused
    if s.calm>5:
        length *= .79
    # A later impact splits into two mirrored ingots. On the long runs
    # exchange which pole leads and whether the reflection is inverted.
    twin = (s.drops>=2 and age<10) or (drive>.5 and (n//16+act)%2==1)
    for j,(i,u) in enumerate(v["rings"]):
        if j and (drive<.5 or (n//8)%2==0 and not fused):
            continue
        centre = at if not j else (2-at if act%2 else -at)
        q = u-centre
        q -= 4*np.rint(q*.25)
        if twin and not j:
            q -= 2*np.rint(q*.5)
        d = np.abs(q)
        power = (.38+.22*low)*drive if j else 1.
        span = length*(.63 if twin and not j else 1.)*(.72 if j else 1.)
        pole = band(d-apart-span*.5,span*.5)
        positive = q*reverse>0
        paint = c["bruise"]+(c["sore"]-c["bruise"])*positive[:,None]
        block = pole*(.64+.21*drive+.15*pull)
        # The weld has no seam. A note makes a white bite in the leading edge.
        white = np.maximum(band(q,span*.72)*fused,
                           band(d-apart-.06,.062)*pull*(.4+.6*positive))
        pane = band(q,.030+.018*e.air)*(1-fused)
        grit = (d<apart)*(v["flecks"][i]>.86-.28*e.air)*e.air
        rgb[i] += (paint*(block*(1-white))[:,None]+c["weld"]*white[:,None]
                   +c["pane"]*(pane+grit)[:,None])*power
        # In the floor glass the kick pushes two copies apart from the centre.
        floor = np.abs(np.abs(u)-2.)
        p = floor-(.09+.89*min(1.,k*1.45))
        feet = band(p,.11+.04*low)*max(0.,1-k)*drive
        rgb[i] += (c["sore"] if act<2 else c["bruise"])*feet[:,None]*(.42 if j else 1.)
        if snap<.72 and not j:
            crack = band(np.abs(q-2*np.rint(.5*q))-.19-snap,.075)
            rgb[i] += c["pane"]*(crack*drive*(1-snap)*(.28 if j else .88))[:,None]

    # Side seams of the tank. Bass tightens the two clamps, the snare sends
    # chips backwards. The broken pane keeps throwing shards for two bars.
    i,z,top = v["edge"],v["d"],v["top"]
    side = v["sign"]==v["side"]
    clamp = band(z-.12-.39*low,.066+.054*low)*drive*(side==top)
    rgb[i] += np.where(top[:,None],c["bruise"],c["sore"])*(clamp*(.48+.39*side))[:,None]
    if snap<1.:
        cut = band(z-snap*1.28,.125)*side*drive
        rgb[i] += c["pane"]*cut[:,None]
    if fused:
        shard = (z*3-age*(1.4+.65*top+.48*side))%1
        rgb[i] += c["pane"]*((shard<.31)*(1-shard)*fused)[:,None]
    gather = min(1.,max(0.,s.togo/8)) if age>12 else 1.
    rgb *= (.24+.76*gather)*s.hero_light*min(1.,.22+f.energy*3)
