"""We Become One in red/cyan 3-D. Two prints of a crooked boxer slip apart to
the bass growl. The MC puts a white knuckle between them with every syllable.
Before the bell they register as a single thin white line. The kick drives a fist
out of the screen, the snare cracks its glass. Next round it's a double uppercut."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "We Become One", "artist": "Calyx, TeeBee, Foreign Beggars", "bpm": 172.0, "seconds": 300}
SWATCHES = {"left": "#ff0715", "right": "#00dfff", "one": "#fff6ed", "glass": "#447fff"}


def setup(cube):
    g = Place(cube)
    # Unfold the screen and the matching print behind it. Units are half edges.
    face = np.flatnonzero(np.abs(g.z) > .74)
    angle = (np.arctan2(g.x[face], g.y[face]) * (4 / np.pi)).astype(np.float32)
    rails = np.flatnonzero(np.abs(g.z) <= .74)
    side = (g.x > 0)*4 + (g.y > 0)*2 + (g.z > 0)
    return dict(side=side, size=np.bincount(side), score=Score(), mc=Hero("voice", 285, 910), growl=Hero("bass", 48, 235),
                face=face, u=angle, back=g.z[face] < 0, rails=rails, z=g.z[rails],
                diag=g.x[rails]*g.y[rails] > 0, high=g.y[rails] > 0,
                lace=np.flatnonzero(cube.diagonals & (g.z > 0)), clock=0., jab=9.,
                cut=9., hand=False, centre=0., target=0., voice=0., chin=0., count=0)


def ink(rgb, pixels, mask, colour):
    ii = pixels[mask]
    rgb[ii] += colour


def render(f, rgb):
    d, c = f.state, f.colour
    mc, bass = d["mc"], d["growl"]
    s = d["score"].follow(f, mc)
    e, db = s.ear, f.dt / s.span
    bass.hear(f.audio, e, f.dt, s.span)
    if f.discontinuity:
        d.update(clock=0., jab=9., cut=9., voice=0., centre=0., target=0., count=0)
    if s.drop:
        d.update(clock=0., count=0)
    d["clock"] += db
    if e.beat:
        d["count"] += 1
    phrase = d["count"] // 8
    twin = s.drops > 0 and s.drops % 2 == 0
    pose = (phrase // 4 + 2*twin) % 4
    attack = min(1., max(0., (10 - s.since) / 2))
    drive = max(s.drive, attack)
    focus = min(1., max(0., s.togo / 8))
    alive = min(1., 3.5*f.energy)
    power = alive * s.light * (.28 + .72*focus) * (1 - .2*mc.level)
    d["jab"] = 0. if e.kick or s.drop else d["jab"] + db
    if e.kick or s.drop:
        d["hand"] = not d["hand"]
    d["cut"] = 0. if e.snap else d["cut"] + db
    if mc.note:
        d["chin"] = (.2 + 1.55*mc.pitch) * (1 if phrase % 2 else -1)
    d["voice"] = max(mc.level, 1. if mc.note else d["voice"] * np.exp(-db*4))
    if bass.note or e.beat and d["count"] % 4 == 1:
        d["target"] = (bass.pitch - .34) * (1.1 if pose != 3 else 2.) + (.32 if d["hand"] else -.32)
    d["centre"] += (d["target"] - d["centre"]) * (1-np.exp(-db*5))
    # The two prints scissor at the elbow. In the break the back print disappears.
    u, front, back = d["u"], d["face"], d["back"]
    stance = (0., 1., 2., -1.)[pose] + (phrase % 4 >= 2) * .5
    sway = .32*np.sin(d["clock"]*np.pi/4)
    shift = stance + drive*d["centre"] + sway + (.42 if phrase%2 else -.42)*back
    folds = 2. if attack or pose == 2 and drive > .5 else 4.
    off = (u - shift + folds/2) % folds - folds/2
    spread = focus*(.16 + .37*bass.level + .23*e.rumble + .12*e.thump)
    width = .17 + .106*drive + .045*e.rumble - .065*(folds == 2.)
    gain = (.56 + .19*drive + .10*attack)*power
    for sign, key in ((-1, "left"), (1, "right")):
        line = np.abs(off - sign*spread)
        shape = (line < width) | ((line > width+.10) & (line < width+.19) & (drive > .5) & (folds > 2))
        ink(rgb, front, shape & ~back, c[key]*gain)
        if drive > .38 and (folds > 2 or (sign > 0) == d["hand"]):
            ink(rgb, front, back & (line < width*.81), c[key]*(gain*.56*drive))

    # The punch runs down two depth rails, then folds left and right over the screen.
    age = d["jab"]
    z, rail = d["z"], d["rails"]
    pair = d["diag"] == d["hand"] if not twin else d["high"] == d["hand"]
    force = power * drive
    if age < 1.35:
        reach = 2.85*age - .62
        for pick, key in ((pair, "left"), (~pair, "right")):
            gap = reach - z - (.24 if key == "right" else 0.)
            ink(rgb, rail, pick & (gap > -.24) & (gap < .49), c[key]*force)
        if age > .36:
            fist = np.abs((u - (1 if d["hand"] else -1) + 2) % 4 - 2)
            rip = np.abs(fist - (age-.42)*1.75)
            ink(rgb, front, ~back & (rip < .22), c["one"]*(.59*force*min(1.,(1.35-age)*2)))
    # Snap cuts a split in the print, firing the lacing and two broken shutters.
    if d["cut"] < .76:
        cut = d["cut"]
        rgb[d["lace"]] += c["one"]*(force*.82*(1-cut/.76))
        slit = np.abs(np.abs((u+2)%4-2) - (1.72-2.2*cut))
        ink(rgb, front, (slit < .24) & (~back | twin), c["glass"]*force*(1-cut))
    if e.air > .15:
        ink(rgb, rail, (np.abs(z) < .12) & (d["high"] != (phrase%2 == 1)), c["glass"]*(e.air*power))
    if attack:
        # First round breaks one diagonal. The next sends both fists up from the floor.
        shock = np.abs(np.abs(u) - (3.65-1.48*s.since)) if twin else np.abs(np.abs((u+1)%4-2) - .85*s.since)
        ink(rgb, front, ~back & (shock < .33), c["one"]*power*.68)
        ink(rgb, rail, (np.abs(z) > .52) & pair, c["left"]*(.58*attack*power))
    # Vocal strikes always come through the front. Just before impact the prints fuse.
    knuckle = np.abs((u-d["chin"]+2)%4-2)
    voice = d["voice"]
    ink(rgb, front, ~back & (knuckle < .10+.245*voice), c["one"]*(.86*voice*s.hero_light*alive))
    if focus < 1:
        ink(rgb, front, ~back & (np.abs(off) < .135), c["one"]*((1-focus)*.8*s.hero_light*alive))

    # Keep a collision of the two prints and a white snare from strobing.
    # A soft knee on the brightest eighth keeps the colour ratio of both inks.
    energy = np.minimum(rgb, 1.) ** 2.2
    lum = energy[:,0]*.213 + energy[:,1]*.715 + energy[:,2]*.072
    hottest = (np.bincount(d["side"], lum) / d["size"]).max()
    if hottest > .08:
        np.minimum(rgb, 1., out=rgb)
        rgb *= ((.08 + .018*np.tanh((hottest-.08)/.018)) / hottest)**(1/2.2)
