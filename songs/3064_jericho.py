"""Bring Me Life. A curled rose of Jericho rolls between two cracked mud banks.
The voice drops beads onto it, each loosening one more dry rib. The kick
throws grit out of its path. On the first downpour green runs up the ribs,
over the roof and down the other side. The snare flicks their tips open.
After the drought the whole plant hangs upside down and drinks from above."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Bring Me Life", "artist": "Kove/Jonny Fears", "bpm": 174.0, "seconds": 253}
SWATCHES = {"bark": "#ba4710", "sand": "#ffb958", "fern": "#08c038",
            "bud": "#a4ff29", "rain": "#008aff", "dew": "#a9faff"}
KNOBS = {"wind": Knob(1., .25, 2.), "fronds": Knob(1., .55, 1.45)}
PADS = {"bead": Pad("fire", "dew"), "water": Pad("hold", "fern")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    side = np.abs(x) > np.abs(z)
    floor = (y < 0) & ~cube.posts
    post = cube.posts | (cube.corners & (z > .7))
    # The leading ribs bifurcate at both front knees, with shorter
    # branches running back along each horizontal truss.
    axis = np.argmin(np.abs(cube.xyz), axis=1)
    routes = []
    for sign in (1, -1):
        v = sign*y
        root = np.where(axis == 0, np.where(z > 0, np.where(v < 0, abs(x), 4-abs(x)),
                                             np.where(v < 0, 4-abs(x), 6-abs(x))),
                        np.where(axis == 1, np.where(z > 0, 2+v, 4-v),
                                 np.where(v < 0, 2-z, 4-z)))
        branch = np.where((axis == 2) & (v < 0), 1, np.where(z < 0, 2, 0))
        routes.append((root.astype(np.float32), (.24*branch+.3*(x>0)).astype(np.float32)))
    return dict(h=Hero("voice", 355, 1220), score=Score(), x=x, y=y, z=z,
                floor=np.flatnonzero(floor), post=np.flatnonzero(post), routes=routes,
                front=np.where(z>.71, 1., .39).astype(np.float32),
                line=np.where(side, z, x), veins=((np.abs(cube.xyz)>1.27).sum(axis=1)>=2) | cube.diagonals,
                seed=cube.rng.random(cube.n).astype(np.float32), time=0., wind=0.,
                beads=[], count=0, kick=9., slap=9., wet=0., start=0, side=1, second=False)


def add(rgb, col, power, ids=None):
    power = np.asarray(power, dtype=np.float32)
    if ids is None:
        for k in range(3):
            rgb[:, k] += col[k]*power
    else:
        j = np.flatnonzero(power > .009)
        rgb[ids[j]] += col*power[j,None]


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(beads=[], count=0, kick=9., slap=9., wet=0., time=0., wind=0.,
                 h=Hero("voice",355,1220), second=False, start=0)
    h = a["h"]
    s = a["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if s.drop:
        second = s.drops % 2 == 0
        if f.track and f.track.phrase and f.track.elapsed is not None:
            second = any(p.kind == "chorus" and p.time < f.track.elapsed-16*s.span
                         for p in f.track.phrases)
        a.update(second=second, start=e.beats, wet=1., count=0, beads=[])
    a["time"] += db
    a["wind"] += db*f.knob["wind"]*(.42+.6*s.drive)
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+db
    a["slap"] = 0. if e.snap or s.drop else a["slap"]+db
    if e.snap:
        a["side"] *= -1
    n = e.beats-a["start"]
    act = s.scene%4
    go = max(s.drive, min(1., max(0., 10-s.since)))
    wet = bool(f.pad["water"].held or s.drops and s.storm>.57 and s.calm<5)
    a["wet"] += (float(wet)-a["wet"])*(1-np.exp(-db/(.45 if wet else 2.8)))
    w = float(a["wet"])
    t, wind = float(a["time"]), float(a["wind"])
    kick, slap = a["kick"], a["slap"]
    x,y,z = a["x"], a["y"], a["z"]
    # The root bumps up the post when it hits the end of the rail.
    swing = float(np.sin(wind*np.pi/(3 if n//16%2 else 4)))
    centre = 1.29*swing*(1-w)*min(1.,s.togo/8)
    if h.note or f.pad["bead"].pressed or s.drop:
        a["count"] += 1
        side = 1 if centre>.22 else -1 if centre<-.22 else (-1)**a["count"]
        a["beads"] = a["beads"][-3:]+[[0.,side,1.22+.9*h.pitch]]
        if s.drop or f.pad["bead"].pressed:
            a["beads"].append([0.,-side,1.7])

    if w < .98:
        # Tumbleweed unrolls, several coils sliding over each other.
        r = np.where(f.cube.posts, np.sign(x)*(2+y), x)
        gap = np.abs(r-centre)+np.maximum(0.,.83-z)*.86
        shell = np.cos(17*gap+4*wind+3*a["veins"])
        size = .46+.12*e.thump+.14*e.rumble+.16*min(1.,a["count"]/16)
        bush = (gap<size)*(y<.47)*(z>.5)
        add(rgb,c["bark"],bush*(.53+.4*e.rumble)*(1-w))
        add(rgb,c["sand"],bush*(shell>.23)*(1-w)*(.63+.28*h.level))
        i = a["floor"]
        d = a["line"][i]
        cracks = np.sin(13*d+1.5*np.sin(d*5)+.6*wind+3*a["veins"][i])
        add(rgb,c["sand"],(cracks>.50)*(gap[i]>size+.09)*(.28+.31*go)*(1-w),i)
        # Each bead received leaves a knuckle standing open.
        i = a["post"]
        knuckle = np.abs(y[i]+.74-.32*(a["count"]%5)-.12*swing)
        add(rgb,c["bark"],(knuckle<.19+.11*go)*(z[i]>0)*(1-w)*(.5+.45*e.rumble),i)
        add(rgb,c["sand"],(knuckle<.052)*(1-w)*(.55+.45*e.thump),i)

    d, branch = a["routes"][int(a["second"])]
    if w>.01:
        # Green unfurls in two beats. A frond has a continuous spine,
        # paired leaves, and a curled, much lighter growing tip.
        phase = wind*(1.5 if act==2 else .79)+branch*4
        if n//16%2:
            phase = np.where(x>0,-phase,phase).astype(np.float32)
        lift = .65*np.sin(phase)+.95*e.rumble+.6*e.thump
        reach = (2.97+.26*act+lift)*f.knob["fronds"]
        if s.since<3:
            reach = np.minimum(5.75,1.38+2.45*s.since-branch*1.5)
        cut = reach-d
        u = 4.8*d+phase+1.1*np.sin(3*d-phase)
        leaf = (np.cos(u) > .64-.21*e.rumble)
        rib = (z>.62) & a["veins"] & (np.sin(u)>-.74)
        spine = (cut>0) & (rib | (leaf & ((z>-.6) | (x*a["side"]>0))))
        weight = w*a["front"]*(.54+.28*go+.09*(s.since<9))
        add(rgb,c["fern"],spine*weight)
        add(rgb,c["bud"],spine*(np.sin(u)>.51)*leaf*weight*(.55+.45*e.rumble))
        add(rgb,c["bud"],(abs(cut)<.17)*w*a["front"])
        if s.since < 8:
            # The first shower breaks into droplets on the roof.
            rain = (1-y if not a["second"] else 1+y)+z*.31
            add(rgb,c["rain"],(np.cos(6*rain-6*t)>.77)*(a["seed"]>.46)*(z>.15)*.84)
    if kick<1.15:
        push = np.abs(d-(.32+3.4*kick))
        add(rgb,c["bud"] if w>.5 else c["sand"],(push<.28)*(z>.12)*go*min(.73,(1.15-kick)*3)*a["front"])
    if slap<1.15:
        # Snare fans first one crown then the other.
        curl = np.abs(d-3.05+.95*slap)
        chosen = (x*a["side"]>0) | (n//8%2==1)
        add(rgb,c["dew"] if w>.5 else c["sand"],(curl<.32)*(z>0)*chosen*go*(1-slap/1.15)*.72)
    if e.air>.05:
        add(rgb,c["rain"],(y>.8)*(a["seed"]>.89)*(z>0)*min(1.,2*e.air)*(.35+.65*go))

    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.22*h.shine)
    i = a["post"]
    for b in a["beads"]:
        b[0] += db*b[2]
        # Acceleration and a short rebound.
        v = b[0]
        height = .92-1.78*v*v if v<1 else -.86+max(0.,.39-4*(v-1.31)**2)
        off = y[i]-height
        power = (x[i]*b[1]>0)*(z[i]>0)*s.hero_light*min(1.,max(0.,(1.74-v)*2.7))
        add(rgb,c["rain"],(off>-.17)*(off<.48)*power,i)
        add(rgb,c["dew"],(np.abs(off)<.145)*power*.97,i)
    a["beads"] = [b for b in a["beads"] if b[0]<1.74]
    rgb *= min(1.,.12+3.2*f.energy)
