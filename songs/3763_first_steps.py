"""Born Funky. A chestnut foal in straw tries to stand, one stick of a leg at
a time. The two halves of each leg slip onto different rods at a bass-bent
knee. The little ivory blaze runs up the nose to the brow on every call.
Four turquoise shoes plant together at the drop, then leave prints in a
diagonal trot. The second landing turns into a buck, forefeet then hindfeet."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Born Funky", "artist": "San Pacho, GREG 99", "bpm": 128.0, "seconds": 172}
SWATCHES = {"coat": "#ff490b", "straw": "#ff9812", "sock": "#ffdfaa",
            "shoe": "#00b5d2", "mane": "#b31d06"}
KNOBS = {"wobble": Knob(1, .25, 1.6), "stride": Knob(1, .4, 1.45)}
PADS = {"buck": Pad("fire", "shoe"), "toss": Pad("fire", "sock")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    front = z > 0
    leg = (x > 0).astype(int) + 2*(z < 0)
    outer = np.abs(x) > .89
    straw = np.sin(21*x + 13*z + 5*y) > -.05
    rail = np.where(abs(x) < abs(z), x, z)
    # Measure up both cheeks, then inwards along the forehead.
    nose = np.where(cube.posts, 1.74-y, abs(x))
    posts = np.flatnonzero(cube.posts)
    floor = np.flatnonzero((y < 0) & ~cube.posts & ((z > .74) | (abs(z)<.74) & (abs(x)>.91)))
    roof = np.flatnonzero((y > 0) & ~cube.posts & ((z > .74) | (abs(z)<.74) & (abs(x)>.91)))
    return dict(score=Score(), call=Hero("lead", 440, 1410), legs=(posts,leg[posts],y[posts],outer[posts]),
                floor=(floor,leg[floor],abs(rail[floor]),front[floor],straw[floor],cube.diagonals[floor]),
                roof=(roof,rail[roof],cube.diagonals[roof]),
                face=np.flatnonzero((z > .74) & (cube.posts | (y > 0))),
                nose=nose, side=np.sign(x), start=0, stamp=9., flick=9., buck=9.,
                toss=9., hand=1, t=0., low=0., pitch=.5, rise=np.zeros(4))


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(start=0, stamp=9., flick=9., buck=9., toss=9., low=0., t=0.,
                 call=Hero("lead", 440, 1410))
        v["rise"][:] = 0
    h = v["call"]
    s = v["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, t=0.)
    v["t"] += db
    n = e.beats-v["start"]
    phase = f.audio.beat if getattr(f.audio, "beat_confidence", 0) > .4 else v["t"]%1
    for name in ("stamp", "flick", "buck", "toss"):
        v[name] += db
    if e.kick or s.drop:
        v["stamp"] = 0.
    if e.snap:
        v["flick"] = 0.
    if h.note or f.pad["toss"].pressed or s.drop or (h.on and abs(v["pitch"]-h.pitch)>.21 and v["toss"]>.28):
        v.update(toss=0., hand=-v["hand"], pitch=h.pitch)
    if f.pad["buck"].pressed or (s.drops >= 2 and s.since < 32 and n%8 == 0 and (e.beat or s.drop)):
        v["buck"] = 0.
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-db/.19))
    low, k, slap = v["low"], v["stamp"], v["flick"]
    land = min(1., max(0., (10-s.since)/2))
    go = max(s.drive, land)
    standing = s.drops and s.calm < 5
    # Four individual attempts. In the break the back end gets up first.
    feet = np.arange(4)
    order = np.array([0, 2, 3, 1]) if not s.drops else np.array([2, 3, 0, 1])
    try_up = np.clip((v["t"]%16 - 3.3*order)/2., 0, 1)
    if not s.drops and v["t"] < 16:
        try_up *= min(1., v["t"]/4)
    goal = np.ones(4) if standing else .13 + .76*try_up
    if s.togo < 8:
        goal *= .45 + .45*s.togo/8
    v["rise"] += (goal-v["rise"])*(1-np.exp(-db/.46))
    if s.drop:
        v["rise"][:] = 1
    # Trot across diagonals, pace on one side, then canter in threes.
    gait = (s.scene + int(s.drops >= 2))%3
    offset = ((0, 1, 1, 0), (0, 1, 0, 1), (0, .6, 1., 1.55))[gait]
    stride = (n+phase+np.array(offset)+n//8%2)%2
    lift = np.maximum(0., -np.cos(np.pi*stride))**1.6
    if s.since < .85:
        lift *= 0
    rear = np.clip(v["buck"]-.58*(feet >= 2)-.13, 0, 1.55)
    lift += 1.27*np.sin(np.pi*rear/1.55)
    lift *= f.knob["stride"]*(.23+.34*go)
    ankle = -.78 + lift
    hip = np.maximum(ankle+.19, -.56+1.42*v["rise"]-.15*e.thump)
    knee = ankle+(hip-ankle)*np.clip(.43+f.knob["wobble"]*(.20*np.sin(3.14*stride)+.40*(low-.5)), .16,.85)
    i, j, y, outside = v["legs"]
    a, b, top = ankle[j], knee[j], hip[j]
    side = (y>b) ^ ((j+n//16)%2==0)
    joint = (abs(y-b)<.07+.08*low)
    bone = (y>a) & (y<top) & ((side==outside) | joint)
    strength = (.45+.45*go)*np.where(j<2, 1., .54)*(1. if standing else np.where(j<2,1.,.10))
    ink = (bone*strength)[:, None]*c["coat"]
    ink += (joint*(y<top)*strength*low)[:, None]*c["straw"]
    ink += ((abs(y-a-.14)<.052)*strength)[:, None]*c["sock"]
    ink += ((abs(y-a)<.078)*(.64+.28*e.thump))[:, None]*c["shoe"]
    rgb[i] = ink

    # Hoofprints skid out along the straw. A clap flicks the mane back.
    i, j, u, close, straw, cross = v["floor"]
    reach = .20+.48*low+.17*go
    hay = straw & (u<reach*.76) & (close | (go>.6))
    ink = (hay*(.32+.38*low))[:, None]*c["straw"]
    heap = close & (u < .57-.44*v["rise"][0]) & ~straw
    ink += (heap*(.83-.5*go))[:, None]*c["coat"]
    print_ = (abs(u-(.92-.84*min(1.,k*1.62))) < .15+.08*land)
    weight = np.clip(1.3-1.65*k, 0, 1)*np.where(lift[j]<.19, 1., .32)
    ink += (print_*weight*(.46+.42*go))[:, None]*c["shoe"]
    ink += ((u>.7)*cross*land)[:, None]*c["straw"]
    rgb[i] = ink

    i, along, cross = v["roof"]
    d = along*v["hand"]
    comb = np.sin(16*d+5*phase)>-.32
    sweep = abs(d+.77-2.15*min(slap,.8)) < .31
    hat = max(0., 1-abs(phase-.52)*5)*min(1., 3*e.air)
    ink = (sweep*max(0.,1-slap)*(.33+.67*go))[:, None]*c["coat"]
    ink += (comb*(abs(d)<.71)*go*(.13+.52*hat))[:, None]*c["mane"]
    ink += (comb*(abs(d)<.74)*hat*.48)[:, None]*c["straw"]
    ink += ((abs(d)>.74)*land*(~cross)*.76)[:, None]*c["coat"]
    rgb[i] = ink
    rgb *= s.light*(.26+.74*min(1.,max(0.,s.togo/8)))

    # A white blaze edged in copper. Toss from one cheek across the brow.
    i = v["face"]
    t = v["toss"]
    u = v["nose"][i]*v["side"][i]*v["hand"]
    tip = (1.22+.78*v["pitch"])*max(0.,1-t/.62)**2
    tip += (.53*np.sin(1.5*v["t"])+.28*np.sin(.47*v["t"]))*min(1.,t)
    d = abs(u-tip)
    bright = max(np.exp(-t/.48), h.level)
    rgb[i] += ((d<.31+.18*bright)*(.45+.33*bright)*s.hero_light)[:, None]*c["coat"]
    rgb[i] += ((d<.13+.13*bright)*(.61+.36*bright)*s.hero_light)[:, None]*c["sock"]
    rgb *= min(1., .17+3.4*f.energy)
