"""A brick red carpenter's pencil folds over the front rim. Every low growl plants the
point somewhere new and each kick drags it across the paper. The lead wears flat,
leaving broader and dirtier rubbings behind. Four knife strokes at the drop peel
the lacquer back, then the new point draws a single clean line and breaks in two.
On the returns it's sharpened at both ends and scores in opposing directions.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Blunt", "artist": "InsideInfo/Mefjus", "bpm": 172, "seconds": 278}
SWATCHES = {"paint": "#f11b0b", "wood": "#ff9740", "lead": "#8591a3",
            "chalk": "#fff9ec", "chip": "#ff490b"}


def setup(cube):
    p = Place(cube)
    # Unfold the rims onto a ruler, in edge lengths, clockwise from top left.
    x, y, z = p.x, p.y, p.z
    t = np.where(abs(y) >= abs(x), np.where(y > 0, .5 + .5*x, 2.5 - .5*x),
                 np.where(x > 0, 1.5 - .5*y, 3.5 + .5*y)).astype(np.float32)
    spine = np.isin(p.edge, (3, 7, 9, 11)) & ~p.corner
    face = np.flatnonzero((z > 0) & ~spine)
    page = np.flatnonzero((z < 0) & ~spine)
    shavings = np.flatnonzero(spine)
    return dict(hero=Hero("bass", 73, 245), score=Score(), face=face, page=page,
                rim=t[face], paper=t[page], tooth=p.grain[page],
                facet=(.57 + .43*p.lane[face]).astype(np.float32), chips=shavings,
                depth=(1-z[shavings])*.5, corner=np.round(t[shavings]) % 4,
                twist=p.lane[shavings].astype(np.float32), strokes=np.zeros(len(page), np.float32),
                age=8., cut=8., beat=0., n=0, point=.5, start=.5, target=.5, kick=8., hand=1)


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity or s.drop:
        v.update(age=8., cut=8., beat=0., n=0, kick=8., hand=1, point=.5, target=.5, start=.5)
        v["strokes"].fill(0)
    v["beat"] += dt
    v["kick"] = 0. if e.kick else v["kick"] + dt
    v["cut"] = 0. if e.snap else v["cut"] + dt
    v["age"] += dt
    b = v["beat"]
    act, block = int(b/32) % 3, int(b/8) % 4
    drive = max(s.drive, s.storm*.85)
    carving = s.since < 8
    double = s.drops in (2, 4) or (act == 2 and drive > .6)
    wear = min(1., b/44) if s.drops else min(1., .14+b/56)
    quiet = s.calm > 5
    if quiet:
        drive *= .35
    # The rasp of a new note moves the hand to a different face of the paper.
    # Retrace the last mark on alternating kicks.
    if h.note or e.kick:
        v["age"] = 0.
        v["n"] += 1
        v["start"] = v["point"]
        side = (v["n"] + block) % 2
        step = (.55 + .72*h.pitch) * (1 if act == 0 else 1.45)
        if act == 1:
            step = 1.04 if side else -.65
        elif act == 2:
            step *= 1 if side else -1
        v["target"] = v["start"] + step * (1 if block < 2 else -1)
        v["hand"] = 1 if step > 0 else -1
    slide = 1 - max(0., 1-v["age"]/(.32 if not quiet else .86))**3
    v["point"] = v["start"] + (v["target"]-v["start"])*slide
    point = v["point"] + v["hand"]*(.32*e.thump + .17*h.level + .10*np.sin(b*3))
    if carving:
        # Four shavings in four beats. Point runs the perimeter in the next three.
        point = min(int(b), 3) + .15 + .68*(b % 1) if b < 4 else .15 + (b-4)*4/3
        if b > 7:
            point = .15 + 4 + .65*(b-7)
    if carving:
        v["start"] = v["target"] = v["point"] = point
    sign = -1 if (block >= 2) ^ (s.drops == 3) else 1
    point *= sign
    live = .24 + .76*min(1., 3*f.energy)
    build = min(1., .15 + max(0., s.togo)/10) if not carving else 1.
    power = live * build * (1 if carving else .62 + .29*drive)
    # Graphite rubbed onto the far square. A soft stump leaves a grainy wide stroke.
    marks = v["strokes"]
    marks *= np.exp(-dt/(.42 + .34*wear))
    dist = abs((v["paper"] - point + 2) % 4 - 2)
    width = .09 + .17*wear + .19*e.rumble
    if double:
        dist = np.minimum(dist, abs((v["paper"] + point + 1) % 4 - 2))
    np.maximum(marks, (dist < width)*(.58 + .37*h.level), out=marks)
    rgb[v["page"]] += c["lead"] * (marks * (.12 + .88*v["tooth"]**2) *
                                    (.38 + .48*drive) * power)[:, None]
    # Snare peels a ribbon from two corners, kick drives red chips from the others.
    d, corner = v["depth"], v["corner"]
    turn = .085*np.sin(v["twist"]*6.28 + d*11 - b*6)
    pair = (corner + block) % 2 == 0
    peel = (b % 1) if carving and b < 4 else v["cut"]
    curl = abs(d + turn - .99*peel)
    chip = abs(d - .93*v["kick"])
    ribbon = (curl < .165) & (pair | carving)
    struck = (chip < .21) & (~pair | (block == 3))
    rgb[v["chips"]] += (ribbon * power * (.38 + .42*drive))[:, None] * c["wood"]
    rgb[v["chips"]] += (struck * power * drive)[:, None] * c["paint"]
    rgb *= s.light
    # Hard lacquer facets, exposed wood, dark collar, and a bright flat nib.
    t = v["rim"]
    face = v["face"]
    if e.snap:
        v["origin"] = point
    if v["cut"] < .94:
        off = (sign*(t-v.get("origin", point)) - 1.85*v["cut"]) % 4
        split = (off < .25) | ((off > .34) & (off < .44))
        rgb[face] += c["wood"] * (split*.79*power*(1-v["cut"]**2))[:, None]
    if carving and b >= 4:
        scored = ((sign*t-.15) % 4 < (b-4)*4/3) & (abs(t-2) > max(0., b-7))
        rgb[face] += (scored * (.62 if b < 7 else .62*(8-b)))[:, None] * c["chalk"]
    for end in range(1 + int(double)):
        delta = ((point-t)*sign if not end else (t+point-1)*sign) % 4
        length = (1.53 + .33*e.thump - .45*wear) * (.70 if double else 1.)
        nib = .084 + .16*wear + .10*h.level
        wood = nib + .31 - .18*wear
        stripe = (delta < length) & (delta > wood)
        rgb[face] += c["paint"] * (stripe*v["facet"]*power*1.20)[:, None]
        rgb[face] += c["wood"] * (((delta > nib+.047) & (delta < wood)) * power)[:, None]
        lead = (delta < nib) * live * s.hero_light * (.45+.55*build)
        hot = max(h.level, np.exp(-v["age"]/.36), float(carving))
        rgb[face] += lead[:, None]*(c["lead"] + hot*c["chalk"]*(.64 if carving else .43))
    if carving and b < 4:
        blade = abs((t-point+2) % 4 - 2)
        rgb[face] += c["chalk"] * ((blade < .20)*.85)[:, None]
    rgb[face] *= s.hero_light * (1. if carving else .91)
