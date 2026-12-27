"""The Munich worm has grown a bronze helical thread. It inches forward in a
blue steel bearing, advancing a gear one tooth per kick. Acid notes cinch the coils.
It bites its tail at the drop, strips the gear and screws itself up the right post.
Next time the jaws part in the middle and two half-worms climb in opposite threads.
"""
import numpy as np
from cube_dance.songkit import Place, Score, Hero

API = 1
SONG = {"title": "The Worm - Erol Alkan Re-edit", "artist": "ZZT/Erol Alkan", "bpm": 124.11, "seconds": 441}
SWATCHES = {"steel": "#007cba", "bronze": "#f2770a", "acid": "#ffad26", "enamel": "#b9efff"}
TAU = 2*np.pi


def setup(cube):
    a = Place(cube)
    # Worm runs left to right on the sill and turns up the right bearing.
    x, y, z = a.x, a.y, a.z
    rim = np.where(abs(x) < abs(y), np.where(y < 0, .5+.5*x, 2.5-.5*x),
                   np.where(x > 0, 1.5+.5*y, 3.5-.5*y)).astype(np.float32)
    link = np.isin(a.edge, [3, 7, 9, 11]) & ~a.corner
    front, rear = [np.flatnonzero(~link & mask) for mask in (z > 0, z < 0)]
    # Strip angle around the shaft. Crossing a corner carries the helix round it.
    r = np.maximum(abs(x), abs(y))
    angle = np.arctan2(z-.93, r-.93)/TAU
    return dict(h=Hero("lead", 310, 1170), score=Score(), front=front, rear=rear,
                turn=angle[front].astype(np.float32), t=rim[front], wheel=rim[rear],
                crosses=cube.diagonals[front], link=np.flatnonzero(link), depth=.5*(1-z[link]),
                high=y[link]>0, right=x[link]>0, phase=0., pitch=0., head=1., gear=0.,
                bass=0., kick=9., snap=9., note=9., pair=0, b=0., motor=0., strike=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["h"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity or s.drop:
        v.update(kick=9., snap=9., note=9., head=1., gear=0., b=0., motor=0., phase=0., strike=0.)
    v["b"] += dt
    b = v["b"]
    block, act = int(b/8) % 4, (int(b/32) + s.drops) % 4
    split = s.drops > 0 and s.drops % 2 == 0
    bite = s.since < 8
    drive = max(s.drive, float(bite))
    alive = .20 + .8*min(1., 3*f.energy)
    v["kick"] = 0. if e.kick else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["note"] = 0. if h.note else v["note"]+dt
    if e.snap:
        v["pair"] ^= 1
    if e.kick:
        v["motor"] += 1.
    if h.note:
        v["pitch"] = h.pitch
        v["strike"] = (v["strike"] + 1) % 3
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.22))
    bass = v["bass"]
    squeeze = max(h.level, np.exp(-v["note"]/.35))
    # A revolution of the thread pushes the cog one tooth. A stripped gear races on.
    reverse = -1 if (block >= 2) ^ (act == 3) else 1
    stroke = v["motor"]*(1-np.exp(-dt/.19))
    v["motor"] -= stroke
    v["phase"] += reverse*stroke + dt*(.09+.18*h.level)
    v["gear"] += reverse*(stroke if not bite else dt*(4.8-.36*b))
    v["head"] += reverse*(stroke*(.14+.05*act)+dt*(.04 + .13*drive))
    gear = v["wheel"]
    tooth = (gear*3 - v["gear"]) % 1
    size = .16 + .105*bass
    if bite:
        size *= (1 - .6*min(1., b/3))
    cog = (tooth < size) & ((gear + b/8) % 2 < (1.53 if drive > .5 else .8))
    rgb[v["rear"]] += c["steel"] * (cog*(.41+.31*drive+.19*e.thump))[:,None]
    # Hat knocks the top pins outwards. The bass pushes the two lower bearings apart.
    d = v["depth"]
    off = max(0., 1-abs(f.audio.beat-.55)*4)
    pin = abs(d - (.10 + .52*off)) < .10 + .08*e.air
    lower = abs(d - (.16 + .47*bass)) < .13 + .10*e.thump
    side = (v["right"] == (block % 2 == 1))
    lit = np.where(v["high"], pin * e.air * (.44+.52*off), lower*(.4+.45*bass))
    rgb[v["link"]] += c["bronze"]*(lit*drive*(.7+.3*side))[:,None]
    if bite:
        strip = abs(d-(b*1.25)%1) < .22
        rgb[v["link"]] += c["steel"] * (strip*.86)[:,None]
    # A single unbroken blue body, a bright screw thread that winds between its strips.
    t, face = v["t"], v["front"]
    closed = bite and b < 3
    twins = (split and s.since < 24) or (act == 2 and block % 2 == 1)
    length = .94 + .52*drive + .52*bass + .32*e.thump
    if not s.drops and b < 16:
        length *= .60 if b < 8 else .83
    if s.togo < 8:
        length *= .48 + .065*max(0., s.togo)
    if bite:
        head = 1. + b*(.76 if split else .97)
        length = 4 if closed else 2.35 + .6*e.thump
        v["head"] = head
    elif s.calm > 4:
        head = 1.04 + .18*np.sin(.86*b) + .13*h.level
        length = 1.15 + .22*h.shine
    elif act == 0 and block < 2:
        head = 1.13 + .42*e.thump + .25*np.sin(b*.78)
    else:
        head = v["head"]
    if twins:
        # Fold the ruler about the middle of the sill, noses come together at the roof.
        pos = abs((t+1.5) % 4 - 2)
        head = .52 + 1.56*(.5-.5*np.cos(b*np.pi/4))
        back = head-pos
        body = (back >= 0) & (back < .64*length)
        if closed:
            body = np.ones_like(body)
    else:
        back = (head-t) % 4
        body = back < length
    wind = (2.25 + .62*(block % 2) + 1.4*v["pitch"] + .8*squeeze)
    twist = (back*wind + v["phase"] + .86*v["turn"]) % 1
    ridge = twist < .27 + .14*squeeze
    pump = np.clip(1.45 - 3*abs(back-2.5*v["kick"]), 0, 1)
    hot = np.clip(1.4 - 5*abs(back - .27*v["strike"] - .06 - .46*min(1., v["note"])), 0, 1) * squeeze
    metal = (.42 + .22*drive + .26*pump + .14*bass)
    enamel = (.58 + .33*squeeze + .19*drive)
    rgb[face] += c["steel"] * (body * ~ridge * metal)[:,None]
    rgb[face] += c["bronze"] * (body * ridge * enamel)[:,None]
    # Each acid attack travels down from the mouth to the first, second or third coil.
    rgb[face] += c["acid"] * (body * hot * .86)[:,None]
    jaw = abs(back) < .09+.11*squeeze
    rgb[face] += c["enamel"] * (jaw * (.57+.36*squeeze))[:,None]
    # White corner crosses from Munich. Broken teeth fly out on each snare.
    dist = abs((t-v["pair"]+1)%2-1)
    shrapnel = (abs(dist-.86*v["snap"]) < .125) & (v["snap"] < 1.1)
    rgb[face] += c["enamel"] * ((v["crosses"] & (dist < .21))*e.crack*.86)[:,None]
    rgb[face] += c["acid"] * (shrapnel*drive*(.84-.46*v["snap"]))[:,None]
    build = min(1., .24 + max(s.togo, 0.)*.086)
    rgb *= alive * s.light * (1.15 if bite else build*(.73+.19*drive))
