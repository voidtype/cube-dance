"""A jagged bottle shard skips along the front sill and up the jambs on the riff.
Kicks throw surf after it and a snare splits the crest into spray overhead. Each
pass wears the shard smoother. The sea sucks out at the drop to expose a bed
of loose glass, one piece cobalt. On the next tide the beach turns upside down."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Green Bottle", "artist": "Feed Me", "bpm": 128.0, "seconds": 393}
SWATCHES = {"glass": "#9aff07", "milk": "#85ffd0", "foam": "#defff5",
            "jade": "#00cc68", "deep": "#006577", "blue": "#183fff"}


def setup(cube):
    a = Place(cube)
    x, y, z = (cube.xyz / 1.30).T
    # A continuous U: the shard can turn either bottom corner in flight.
    front = np.flatnonzero((a.post | (y < 0)) & (z > .79))
    u = np.where(a.post, np.sign(x) * (2 + y), x)[front]
    posts = np.flatnonzero(a.post)
    beds = []
    for sign in (-1, 1):
        idx = np.flatnonzero((~a.post) & (sign*y > 0))
        # Separate stones, with unequal sizes, rolling on all four sides.
        along = np.where(np.abs(x) < np.abs(z), x, z)[idx]
        side = np.where(np.abs(x) < np.abs(z), (z < 0)*2, 1+2*(x < 0))[idx]
        slot = np.minimum(3, np.maximum(0, ((along+1)*2).astype(int)))
        code = side*4 + slot
        beds.append((idx, along, code, a.grain[idx], np.maximum(x*x, z*z)[idx]))
    octant = (x>0)*4 + (y>0)*2 + (z>0)
    return dict(octant=octant, count=np.bincount(octant), score=Score(), hero=Hero("lead", 328, 920), front=front, u=u,
                facet=(a.lane[front]-.5).astype(np.float32), posts=posts,
                high=(1+y[posts])*.5, side=np.sign(x[posts]), near=z[posts] > 0,
                beds=beds, roll=cube.rng.uniform(0, 6.28, 16).astype(np.float32),
                sizes=cube.rng.uniform(.107, .193, 16).astype(np.float32),
                time=0., wave=9., spray=9., toss=9., aim=.5, hand=1, hit=1, origin=0)


def paint(rgb, ids, strength, colour):
    j = np.flatnonzero(strength > .008)
    if j.size:
        rgb[ids[j]] += strength[j, None] * colour


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(time=0., wave=9., spray=9., toss=9., origin=0)
    if s.drop:
        st["origin"] = e.beats
    st["time"] += db
    t, b = st["time"], e.beats-st["origin"]
    reply, split, act = b//8 % 2, b//16 % 2, b//32 % 4
    alive = min(1., 3*f.energy)
    pull = min(1., max(0., s.togo/8)) if s.since > 12 else 1.
    surge = max(0., min(1., (12-s.since)/3))
    drive = max(s.drive, surge, .54*e.drive)
    intro = not s.drops and s.opened < 32
    flipped = (s.drops >= 2 and act % 2 == 0) or (act == 3 and drive > .55)
    st["wave"] = 0. if e.kick or s.drop else st["wave"]+db
    st["spray"] = 0. if e.snap else st["spray"]+db
    if e.kick:
        st["hit"] *= -1
    if h.note:
        st.update(toss=0., aim=float(h.pitch), hand=-st["hand"])
    st["toss"] += db
    wave, snap = st["wave"], st["spray"]
    bass = min(1., e.rumble*1.3)
    off = max(0., 1-abs(f.audio.beat-.53)*6)*e.air

    # A buckled line of foam. One bank of the inlet lags on alternate bars.
    high = 1-st["high"] if flipped else st["high"]
    late = (st["side"] == st["hit"]) * (.08 if split else .28)
    age = np.clip((wave-late*.45)/1.15, 0, 1)
    arc = 4*age*(1-age) * (1.0-late)
    level = .09 + .25*bass + .59*arc
    if act == 2:
        level = np.where(st["side"] > 0, 1-level, level)
    gap = level-high
    surf = np.clip((gap+.05)*18, 0, 1)*np.clip(1.2-gap/(.17+.20*bass), 0, 1)
    face = np.where(st["near"], 1., .51 if not intro else 0.)
    paint(rgb, st["posts"], surf*face*(.45+.52*drive), c["deep"])
    lip = np.clip((.074+.037*drive-np.abs(gap))*35, 0, 1)
    paint(rgb, st["posts"], lip*face*(.27+.72*drive)*(.6+.4*arc), c["milk"])
    if (split and not intro) or surge:
        paint(rgb, st["posts"], (np.abs(gap-.28)<.046)*face*drive*.65, c["jade"])

    # The bass rattles the pebbles. The first outgoing wave uncovers them from the centre out.
    idx, q, slot, grain, rim = st["beds"][int(flipped)]
    roll = st["roll"]
    centre = (np.arange(16, dtype=np.float32)%4)*.50-.75
    centre += (.029+.065*bass)*np.sin(roll + t*(3.14 if reply else 1.57) + 2.2*e.thump)
    size = st["sizes"]*(.64+.46*bass+.18*surge+.10*np.sin(roll-t*3))
    dist = np.abs(q-centre[slot])/size[slot]
    pebble = np.clip((1.06-dist)*4, 0, 1)*np.clip(1.24-.61*dist**2, 0, 1)
    sparkle = (dist < .41)*np.clip((rim-.82)*5, .1, 1)
    bright = (.32+.43*drive+.26*surge)*(.55+.45*(slot<4))
    if not s.drops and s.opened < 48:
        bright *= np.where(slot < 4, .85, .26)
    reveal = np.clip((s.since*1.55+.24-np.abs(q))*6, 0, 1)
    bright *= reveal
    if not surge:
        bright *= (slot < 4) | ((slot+reply) % 2 == 0)
    if intro:
        bright *= slot < 4
    blue = slot == (1 if not reply else 2)
    paint(rgb, idx, pebble*bright*(~blue), c["jade"])
    paint(rgb, idx, pebble*blue*bright*1.6, c["blue"])
    paint(rgb, idx, sparkle*(slot%3==0)*bright*(.35+.60*bass), c["milk"])
    if s.since < 1.6:
        paint(rgb, idx, (np.abs(np.abs(q)-1.45*s.since)<.26)*(.5+.5*grain), c["foam"])

    # Clap breaks out across the canopy. Offbeat air catches only the tips.
    idx, q, slot, grain, rim = st["beds"][int(not flipped)]
    r = np.abs(q) if reply else 1-np.abs(q)
    if split:
        r = np.where(slot//4 % 2 == 0, r, 1-r)
    fan = np.clip((.249-np.abs(r-1.65*snap))*12, 0, 1)
    spray = (.27+.73*(grain>.45))*((slot<4) | ((slot>=8) & (drive>.65)))
    paint(rgb, idx, fan*spray*drive, c["foam"])
    fringe = (slot<8) * (r < .075+.25*off) * (.32+.68*(grain>.34))
    paint(rgb, idx, fringe*(.33+off)*drive, c["glass"])
    if surge or act == 1 and not intro:
        paint(rgb, idx, (np.abs(r-.54-.16*np.sin(3*t))<.133)*drive*(.43+.46*surge), c["jade"])
    rgb *= s.light*(.18+.82*pull)*(1-.22*h.level)*alive

    # Sharp edge on the outward stroke, a frosted rolling bevel on the return.
    age = min(1., st["toss"]/(1.18 if drive > .5 else 2.8))
    wear = min(1., s.opened/128)
    flight = (1-(1-age)**3)*max(0., 1-age**3)
    pos = .43*np.sin(t*.81) + st["hand"]*flight*(1.82+1.55*st["aim"])
    radius = .26+.16*wear+.21*h.level
    strength = (.37+.55*h.level+.47*(1-age)**3)*s.hero_light*alive*(.4+.6*pull)
    for direction in ((1,-1) if split and drive > .5 and not intro or surge else (1,)):
        d = st["u"]-pos*direction + (.33-.29*wear)*st["facet"]
        a = np.abs(d)/radius
        body = np.clip((1-a)*(8-5*wear), 0, 1)
        glint = np.clip((.20-np.abs(a-.77))*9, 0, 1)
        paint(rgb, st["front"], body*strength, c["glass"]*(1-wear)+c["milk"]*wear)
        paint(rgb, st["front"], glint*strength*(1-.58*wear), c["foam"])

    # Keep caustics on the ceiling and rear below a flash. Reserve the
    # full white glints for the two near pieces of shoreline.
    cell = st["octant"]
    luma = np.clip(rgb,0,1)**2.2
    power = np.bincount(cell, .213*luma[:,0]+.715*luma[:,1]+.072*luma[:,2])/st["count"]
    gain = np.minimum(1., (.086/np.maximum(.001,power))**.46)
    gain[[1,5]] = 1
    np.minimum(rgb, 1, out=rgb)
    rgb *= gain[cell,None]
