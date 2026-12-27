"""Tectonic records the lead in stripes of ocean crust. A red fault at the foot
of the front opens on the sub. Kicks push matching plates up the walls, each
bed as thick as the line just heard. Notes split a pair of pale mineral veins
and snares shear the end faces. In the break the rock stops and cools.
The chorus reverses the magnetic stripes, wrenching them apart over magma.
After that the new ridge cuts through the ceiling and the beds fold down."""
import numpy as np
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Tectonic", "artist": "Technimatic", "bpm": 174, "seconds": 292}
SWATCHES = {"ridge": "#fa2406", "lava": "#ff760a", "basalt": "#0e958e",
            "salt": "#bcfff0", "deep": "#106076"}


def setup(cube):
    x, y, z = cube.xyz.T
    sides = np.concatenate(cube.paths[8:])
    rock = np.concatenate(cube.paths[:8])
    # Unfold both halves of the seafloor, from the ridge to the roof.
    d = np.where(cube.posts, 2+y, np.where(y < 0, abs(x), 4-abs(x)))
    joint = np.flatnonzero(cube.corners & (z > 1.23))
    return dict(score=Score(), hero=Hero("lead", 390, 1140),
                rock=rock, d=d[rock], right=np.sign(x[rock]),
                face=np.where(z[rock] > 0, 1., .46).astype('f'),
                joint=joint, upper=y[joint] > 0, lace=cube.diagonals[joint],
                shore=np.where(z[joint] > 0, 1., .36).astype('f'),
                sides=sides, cut=(z[sides]+1)*.5, high=y[sides] > 0,
                fault=np.sign(x[sides]*y[sides]), posts=cube.posts[rock],
                widths=np.array([.14, .24, .12, .19, .23, .10, .15, .21, .13, .22, .18, .12], 'f'),
                drift=0., kick=9., snap=9., note=9., pitch=.4, bass=0., 
                duration=0., time=0.)


def ink(rgb, idx, tone, power):
    lit = np.flatnonzero(power > .006)
    idx, power = idx[lit], power[lit]
    for k in range(3):
        rgb[idx, k] += tone[k]*power


def render(f, rgb):
    t, c = f.state, f.colour
    if f.discontinuity:
        t.update(kick=9., snap=9., note=9., drift=0., duration=0., bass=0., 
                 hero=Hero("lead", 390, 1140))
        t["widths"][:] = .17
    h = t["hero"]
    s = t["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    t["time"] += db
    t["kick"] = 0. if e.kick else t["kick"]+db
    t["snap"] = 0. if e.snap else t["snap"]+db
    t["note"] += db
    if h.note:
        t["note"], t["pitch"] = 0., float(h.pitch)
    t["bass"] += (e.rumble-t["bass"])*(1-np.exp(-db/.16))
    sub = t["bass"]
    surge = np.clip((12-s.since)/4, 0, 1)
    go = max(s.drive, surge)
    live = min(1., 3*f.energy)
    block = int(s.since if s.drops else e.beats)//8
    tilted = (block//2)%2
    flip = bool(s.drops and (s.scene%3 == 0 or s.drops%2 == 0))
    ceiling = bool(s.drops and (s.scene%3 == 1 or s.drops%2 == 0))
    # Store the presence of the pitched line in the current bed as it's extruded.
    shift = db*(.018+.051*go+.099*e.thump*go+.036*surge)
    t["duration"] += shift*float(h.on)
    t["drift"] += shift
    if t["drift"] >= .52:
        t["widths"][1:] = t["widths"][:-1]
        t["widths"][0] = .105+.19*min(1., t["duration"]/.39)
        t["duration"] = 0.
        t["drift"] -= .52
    idx = t["rock"]
    d = 4-t["d"] if ceiling else t["d"]
    opening = .055 + sub*(.11+.23*go) + .35*surge
    shove = .17*go*np.exp(-t["kick"]/.48)
    shear = t["right"]*(.14*tilted + .21*go*e.crack)*(-1 if block%2 else 1)
    u = d-t["drift"]-shove-shear-.38*int(flip)
    n = np.floor(u/.52).astype(np.int32)
    phase = u-.52*n.astype('f')
    width = t["widths"][n+2]
    band = phase < width
    if flip:
        band = ~band & (phase < .41)
    # The short floor strata lengthen as the beat settles, then start folding.
    extent = min(4., 1.03+.085*s.opened) if not s.drops else 4.
    face = t["face"]
    visible = (d > opening+.045) & (d < extent)
    # Behind the DJ only the alternate magnetic beds reflect back.
    visible &= (face > .8) | ((n%2 == 0) & (go > .55) & (s.opened > 24))
    if s.calm > 4:
        visible &= (d < 1.2) | ((n%3 == 0) & t["posts"])
    lifted = .73+.27*np.cos(3*d-t["time"]*.53)
    gain = face*(.38+.51*go+.28*surge)*lifted
    ink(rgb, idx, c["salt"] if flip else c["basalt"], band*visible*gain)
    ink(rgb, idx, c["ridge"], (d < opening)*face*(.57+.41*sub))
    ink(rgb, idx, c["lava"], (abs(d-opening)<.055+.09*surge)*face*(.5+go*.47))
    # Kick front propagates through the beds, bifurcating on the return.
    front = .16+3.95*t["kick"]
    gap = (4-d if block%4 == 3 else d)-front
    shock = np.clip(1.1-abs(gap+.12)*3, 0, 1)
    ink(rgb, idx, c["lava"], shock*face*(.16+.84*go)*(face > .8))
    # Side faces show the same fracture from the end. The snap unzips both
    # edges in opposite directions, leaving a submerged shelf behind.
    q = t["cut"]
    spine = t["high"] == ceiling
    edge = np.where(t["fault"] > 0, q, 1-q) if tilted else 1-q
    shelf = (abs(q-.5) < .03+.145*sub) & spine
    ink(rgb, t["sides"], c["deep"], shelf*(.34+.49*go))
    crack = 1.48*t["snap"]-edge
    ink(rgb, t["sides"], c["lava"] if block%2 else c["salt"],
        np.clip(1-abs(crack)*3.2, 0, 1)*(.12+.8*go)*(spine | (t["fault"] > 0)))
    low = t["upper"] == ceiling
    joint = t["shore"]*((low & ~t["lace"])*(.12+.55*sub)*go +
                        t["lace"]*(.85*e.crack*go+.65*surge))
    ink(rgb, t["joint"], c["ridge"], joint)
    # Pinch to a single crack before the polarity reversal.
    lock = min(1., max(.2, s.togo/9))
    rgb *= s.light*lock*live*(1-.28*h.shine)*(1+.45*surge)
    # High notes open higher seams, which split apart while the note rings.
    centre = 1.26+1.46*t["pitch"]
    if block%4 >= 2:
        centre = 4-centre
    age = t["note"]
    split = min(.47, age*.48)
    vein = abs(abs(d-centre-shear)-split)
    core = np.clip((.115+.052*h.level-vein)*24, 0, 1)*t["posts"]
    ink(rgb, idx, c["salt"], core*(face > .8)*(.12+max(h.level, np.exp(-age/.55)))*
        s.hero_light*live*(.42+.58*lock))
