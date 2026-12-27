"""Brainwave. A sleeping octopus hangs over the near corner of a tank. A slit
opens in its chalk mantle and a dotted crab sidles past on the glass. A growl
gives away the dream, turning its skin plum and ochre all the way to the tips.
At the drop eight arms strike out in pairs across the floor. On the return
they suck the markings back in, then the animal dreams on the opposite wall.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Brainwave", "artist": "Phace", "bpm": 175.0, "seconds": 467}
SWATCHES = {"chalk": "#ffeacc", "ochre": "#ff8508", "plum": "#a20978", "roe": "#ff4525"}
KNOBS = {"breath": Knob(1., .35, 1.9), "grip": Knob(1., .45, 1.55)}
PADS = {"crab": Pad("fire", "roe"), "ink": Pad("hold", "plum")}


def setup(cube):
    x, y, z = (cube.xyz / 1.30).astype(np.float32).T
    # Split the bottom ring at the midpoints. Two half-rails grow from
    # each foot, sharing the post but taking different strips down it.
    lane = np.zeros(cube.n, np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.random()
    floor = (y < -.74) & ~cube.posts
    i = np.flatnonzero(floor | cube.posts)
    side = np.where(cube.posts, lane > .5, abs(x) > abs(z))
    arm = 4*(z < 0) + 2*(x > 0) + side.astype(int)
    length = np.where(floor, 1.05 + .95*(1-np.minimum(abs(x),abs(z))), .53*(1-y))
    mantle = []
    for sign in (-1, 1):
        d = np.sqrt(((x-sign)*.84)**2 + ((y-1)*1.08)**2 + ((z-1)*1.45)**2)
        j = np.flatnonzero(d < 1.68)
        mantle.append((j, d[j], np.flatnonzero(cube.posts & (x*sign > 0) & (z > 0))))
    rack = np.flatnonzero((y > .76) & (z > .72))
    glass = np.flatnonzero((y > .76) & (z < -.76))
    return dict(score=Score(), hero=Hero("bass", 65, 245), x=x, y=y, z=z, lane=lane,
                mantle=mantle, rack=rack, glass=glass, i=i, arm=arm[i], u=length[i],
                speed=np.array([1., .87, .75, .62, .84, .68, .57, .92], np.float32),
                t=0., breath=0., skin=0., snap=9., kick=9., bite=9., crab=9.,
                low=0., count=0, start=0, side=0, turn=0)


def paint(rgb, i, colour, a):
    j = np.flatnonzero(a > .008)
    if j.size:
        where, amount = i[j], a[j].astype(np.float32)
        for ch in range(3):
            rgb[where,ch] += colour[ch]*amount


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",65,245), snap=9., kick=9., bite=9., crab=9.,
                 low=0., count=0, start=0, side=0, turn=0, skin=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, turn=s.drops-1, crab=0., skin=0.)
        if f.track and f.track.phrase:
            v["turn"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                            for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) - 1
        v["side"] = (v["turn"]//2)%2
    n = e.beats-v["start"]
    act, pair, flip = (s.scene+v["turn"])%4, n//8%4, n//16%2
    lunge = np.clip((11-s.since)/3,0,1)
    go = max(lunge,s.drive)
    hunt = max(lunge, s.storm*go)
    v["t"] += b
    v["breath"] += b*f.knob["breath"]
    v["low"] += (h.level-v["low"])*(1-np.exp(-b/.16))
    low = v["low"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bite"] += b
    v["crab"] += b
    if h.note or s.drop:
        v["bite"] = 0.
        v["count"] += 1
        if v["crab"] > 10+pair*2:
            v["crab"] = 0.
    if f.pad["crab"].pressed:
        v["crab"] = 0.
    ink = f.pad["ink"].held
    bite = np.exp(-v["bite"]/.55)
    t, k, snap = v["t"], v["kick"], v["snap"]
    v["skin"] += b*(.09+go*(.44+.52*low)+.37*h.pitch)
    awake = min(1., .15+3*f.energy)
    build = .24+.76*min(1., max(0.,s.togo/8))

    # The mantle rolls on the glass. Its edge goes through three beams.
    i,d,eye = v["mantle"][v["side"]]
    breath = np.sin(v["breath"]*.39)
    size = 1.00 + .13*breath + .12*e.thump - .24*e.lift
    edge = np.clip((size-d)*15,0,1)
    flush = abs(d-((v["skin"]*.68)%2.6-.54))
    band = np.clip((.32+.13*low-flush)*11,0,1)
    spots = np.sin(15*d + v["lane"][i]*2 - 3*v["skin"])
    dark = np.clip((.4-spots)*3,0,1)*hunt
    dream = max(hunt, float(ink))
    paint(rgb,i,c["chalk"], edge*(1-band)*(.36+.06*breath)*(1-dream))
    paint(rgb,i,c["plum"], edge*(1-.91*dark)*(.12+.7*dream))
    paint(rgb,i,c["ochre"], edge*band*(.42+.37*low)*(1-ink))
    # The snare starts a jagged frill right over the tank.
    j = v["rack"]
    across = v["x"][j]*(1-2*((v["count"]//2+flip)%2))
    scar = abs(across+1-2.65*snap+.17*v["lane"][j])
    paint(rgb,j,c["roe"], np.clip((.46-scar)*14,0,1)*(.32+.45*go))
    paint(rgb,j,c["chalk"], (scar<.12)*go*.68)

    # Eight distinct delays settle to a single contraction at the drop.
    i,a,u = v["i"], v["arm"], v["u"]
    near = a < 4
    delay = (v["speed"]-1)*(1-e.lift)*(1-lunge)
    pulse = v["skin"] + (delay*(t%16)*.28 + np.arange(8,dtype=np.float32)*.18*(1-lunge))[a]
    group = ((a+pair)%4==0) | ((a+pair)%4==2 if flip else (a+pair)%4==1)
    if act == 1:
        u = 2-u
    elif act == 2:
        u = np.where(group,2-u,u)
    elif act == 3:
        u = 2*abs(u-1)
    curl = f.knob["grip"]*(.22*low+.17*bite)
    w = u*(1.32+.36*flip) - pulse + curl*np.sin(4*u+pair)
    ring = np.abs(w-np.rint(w))
    stripe = np.clip((.096+.040*low+.075*lunge-ring)*26,0,1)
    power = (.13+.53*go+.22*hunt+.20*lunge)*np.where(near,1.,.56)
    show = near | group | (lunge>.1)
    power *= np.where(group | (lunge>.1),1.,.52)*show
    power *= np.where((go>.35) | (a==pair) | (v["u"]>1.),1.,.12)
    # A kick pours down the posts and forks, a growl pinches each arm
    # around a black interval, leaving a row of exposed suckers.
    wave = abs(v["u"]-2.18*k-.11)
    cast = np.clip((.33-wave)*12,0,1)*go*show
    sucker = abs(v["u"]-1.74+curl)
    pinch = (sucker<.145+.092*bite)*(v["u"]>1.03)*show
    paint(rgb,i,c["plum"], stripe*power*(1-.8*pinch))
    paint(rgb,i,c["ochre"], (ring<.059)*power*(.43+.51*low)*(1-.9*cast)*(1-ink))
    paint(rgb,i,c["roe"], cast*(.52+.24*near))
    paint(rgb,i,c["ochre"], pinch*(.18+.44*low+.26*bite)*(.25+.75*go)*(1-ink))
    pips = (np.sin(35*v["u"]+curl*8)>.34) & pinch
    paint(rgb,i,c["chalk"], pips*(.16+.38*bite+.17*lunge))
    rgb *= s.light*build*(1-.13*bite)*(1+.24*lunge)
    # One thin black pupil in a gold disc. It opens on the growl.
    off = abs(v["y"][eye]-.27-.11*breath-.22*h.pitch)
    disk = off < (.185+.085*low+.092*bite)
    rgb[eye[disk]] *= .05
    iris = disk & (off>.045+.044*h.pitch)
    paint(rgb,eye,c["ochre"],iris*(.54+.46*low)*s.hero_light)
    paint(rgb,eye,c["chalk"],iris*(off<.155)*(.21+.58*bite)*s.hero_light)
    if v["crab"] < 5:
        j = v["glass"]
        scuttle = v["crab"]/5
        dx = abs(v["x"][j]-(2.46*scuttle-1.23+.045*np.sin(41*scuttle))*(1-2*v["side"]))
        paint(rgb,j,c["roe"], ((dx<.11)|((dx>.16)&(dx<.24)))*.82*s.hero_light)
        paint(rgb,j,c["chalk"], (abs(dx-.28)<.035)*(.45+.54*e.air)*s.hero_light)
    rgb *= awake
