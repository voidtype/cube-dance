"""A furnace of bitter orange under a crucible of yellow gold, capped in grey.
Kemo's syllables punch bright hallmarks into a bar above the crowd. The kick
works a counterweight and the snare blows slag off the molten bass. The pot tips
into a square mould at the drop. Next pour casts a matching ingot overhead."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Pure Gold", "artist": "Calyx & Teebee Feat. Kemo", "bpm": 172.0, "seconds": 212}
SWATCHES = {"ore": "#ff4100", "gold": "#ffcb02", "heat": "#fffa42",
            "slag": "#718294", "stamp": "#fffee9", "coal": "#bb1803"}


def lay(rgb, idx, colour, how):
    pick = np.flatnonzero(how > .01)
    value = how[pick].astype(np.float32)
    pos = idx[pick]
    for k in range(3):
        rgb[pos, k] += value*colour[k]


def setup(cube):
    p = Place(cube)
    x, y, z = (cube.xyz/1.3).T
    posts = np.flatnonzero(p.post)
    faces = []
    for sign in (-1, 1):
        q = np.flatnonzero((y*sign>0) & ~p.post)
        # Taxicab distance around a flat square from the mouth of either pot.
        left, right = (2-z[q]+sg*x[q] for sg in (1,-1))
        faces.append((q, left, right, np.minimum(np.abs(x[q]), np.abs(z[q])),
                      p.corner[q], p.grain[q], np.abs(y[q]) >= np.max(np.abs(y[q][~p.corner[q]]))-.018))
    stamps = np.flatnonzero((z>.81) & (y>.81) & ~p.post)
    slots = np.clip(((x[stamps]+1)*4).astype(int), 0, 7)
    centre = np.abs((x[stamps]+1)*4-slots-.5)
    return dict(score=Score(), vocal=Hero("voice", 255, 1080), posts=posts, faces=faces,
                st=stamps, slots=slots, centre=centre, marks=np.zeros(8), level=np.zeros(8),
                pos=0, strike=8., pitch=.5, side=-1, x=x, y=y, z=z, grain=p.grain,
                time=0., piston=9., snap=9., melt=.24, pour=999., casts=0, roll=0.)


def render(f, rgb):
    d, c = f.state, f.colour
    v = d["vocal"]
    s = d["score"].follow(f, v)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        d.update(time=0., piston=9., snap=9., melt=.24, pour=999., casts=0, roll=0., strike=8., pos=0)
        d["marks"][:] = 0.
    if s.drop:
        d.update(time=0., piston=0., snap=0., pour=0., casts=d["casts"]+1)
    d["time"] += db
    d["pour"] += db
    t, age = d["time"], d["pour"]
    blast = min(1., max(0., (12-age)/4))
    drive = max(blast, s.drive)
    block = int(t//8)
    reverse = (block//2+d["casts"])%2
    if e.kick:
        d["piston"] = 0.
        d["side"] *= -1
    if e.snap:
        d["snap"] = 0.
    for name in ("piston", "snap", "strike"):
        d[name] += db
    d["roll"] += db*(.28+.55*e.rumble+.25*drive)
    d["marks"] *= np.exp(-db/(1.3+1.7*drive))
    if v.note:
        # Stamp left to right, then interleave the high and low syllables.
        d["pos"] = (d["pos"]+(-1 if reverse else 1))%8
        i = d["pos"] if block%2==0 else (d["pos"]//2 + 4*(d["pos"]%2))
        d["marks"][i], d["level"][i] = 1., v.pitch
        d["strike"], d["pitch"] = 0., v.pitch
    target = .32+1.09*e.rumble+.28*drive+.26*e.lift
    d["melt"] += (target-d["melt"])*(1-np.exp(-db/.28))
    x, y, z = d["x"], d["y"], d["z"]
    posts = d["posts"]
    front, side = z[posts]>0, x[posts]>0
    high = y[posts]+1
    pot = (side == reverse) & front
    counter = (side != reverse) & front
    # Bass makes the entire meniscus lurch. Slag is broken grey chunks
    # bobbing independently just above the yellow lip.
    draining = min(1., age/3.)
    level = d["melt"]*(1.-draining*blast)+.22*blast
    depth = level-high+.055*np.sin(14*z[posts]+d["roll"]*3)
    fill = np.clip(11*depth,0,1)*pot
    lay(rgb, posts, c["gold"], fill*(.63+.36*e.rumble))
    lay(rgb, posts, c["heat"], pot*(np.abs(depth)<.15)*(.68+.3*drive))
    slag = (depth<-.16) & (depth>-.39) & (d["grain"][posts]>.25)
    lay(rgb, posts, c["slag"], (pot & slag)*.83)
    # Counterweight hits low, recoils and returns. Rear stacks are a dim,
    # inverted pair of guides with incandescent shoes on the bass.
    tick = d["piston"]
    shoe = 1.59-1.37*np.exp(-tick*2.8)+.17*np.sin(9*tick)*np.exp(-tick*2)
    gap = np.abs(high-shoe)
    lay(rgb, posts, c["ore"], counter*(gap<.26+.18*e.thump)*(.47+.55*drive))
    lay(rgb, posts, c["stamp"], counter*(gap<.095)*(.45+.5*drive))
    twin = np.where(side == bool(block%2), high, 2-high)
    lay(rgb, posts, c["coal"], (~front)*(twin<.14+.51*e.rumble)*(.36+.5*drive))
    lay(rgb, posts, c["gold"], (~front)*(np.abs(twin-shoe)<.16)*drive*.66)
    if blast:
        stream = np.abs(x[posts])+z[posts]
        lay(rgb, posts, c["heat"], pot*(stream>1.92)*(high<2.3-.23*age)*blast)
    # Furnace bars. On the snare the black crust shatters outwards from the
    # corners. Each chip has its own launch speed and cooling time.
    for roof, (idx, left, right, mid, corner, grain, rim) in enumerate(d["faces"]):
        dist = right if reverse else left
        if not roof:
            grate = np.sin(11*mid+1.4*d["roll"]+.7*e.thump)
            fire = (grate>.57) & ~corner & ((z[idx]>0) | (drive>.6))
            lay(rgb, idx, c["ore"], fire*(.26+.47*e.rumble+.22*e.thump)*(1-.96*blast))
        a = d["snap"]
        if a<1.32:
            chips = np.abs((1-mid)-a*(.68+1.28*grain))<.19
            flash = np.maximum(0., 1.-a*.78)*(.44+.56*drive)
            lay(rgb, idx, c["heat" if roof else "ore"], chips*(grain>.43)*flash)
        # Liquid splits at the corner, races to the far diagonal, and cools
        # from the centre of each rail. A second casting starts at the ceiling.
        if roof and d["casts"]<2:
            continue
        since = age - (1.35 if roof else 0.)
        if 0 <= since < 24:
            wake = since - dist*.75
            spread = np.clip(.48+5*wake, 0, 1)
            hot = np.clip(1.3-.32*wake, 0, 1)*spread
            cool = spread*(1.-hot)
            # As the mould chills only the outer strips and corner joints keep their sheen.
            outside = rim | corner
            sheen = cool*outside*min(1., (24-since)/9)
            lay(rgb, idx, c["gold"], hot*.91+sheen*.71)
            lay(rgb, idx, c["heat"], (np.abs(wake)<.31)*.89)
            lay(rgb, idx, c["stamp"], corner*spread*(.32+.62*e.thump)*min(1., (24-since)/12))
    build = .23+.77*max(0., min(1., s.togo/10))
    rgb *= s.light*build*(.8+.32*blast)*(1-.23*v.level)

    # Rectangular hallmarks with a slit down the centre. The die recoils on
    # the newest syllable and leaves the older marks in red gold.
    slots = d["slots"]
    marks, pitch = d["marks"][slots], d["level"][slots]
    width = .19+.2*pitch
    shape = (d["centre"]<width) & (d["centre"]>.045) & (marks>.05)
    lay(rgb, d["st"], c["gold"], shape*np.sqrt(marks)*s.hero_light)
    lay(rgb, d["st"], c["stamp"], (marks>.72)*shape*marks*1.18*s.hero_light)
    # A hot impression spreads across the front from the stamping die.
    if d["strike"]<1.2:
        edge = np.abs(x[d["st"]]-(2*d["pitch"]-1))
        impression = np.abs(edge-d["strike"]*1.55)<.19
        lay(rgb, d["st"], c["stamp"], impression*min(1.,1.2-d["strike"])*s.hero_light)
    rgb *= min(1., 4*f.energy)
