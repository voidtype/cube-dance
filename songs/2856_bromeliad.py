"""Strawberry Letter 23 arrives by frog. Each pitched attack hops a blue-footed
scarlet courier up a wet front stem, carrying a black comma to a bromeliad.
Bass unfolds the leaves, kicks dislodge pond rings and snares spray the cups.
First the near flowers open, then the far pair answer, until the guitar pours
little red frogs out of all four cups and down through the rain."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Strawberry Letter 23", "artist": "Shuggie Otis, INSPIRATION INFORMATION", "bpm": 170.89, "seconds": 238}
SWATCHES = {"berry": "#ff0819", "feet": "#223eff", "leaf": "#00bc65", "water": "#70ffe2",
            "plum": "#b41698", "citrus": "#ff6107", "eye": "#ffdac4"}


def setup(cube):
    g = Place(cube)
    cups, stems = [], []
    for j, k in enumerate((3, 7, 6, 2)):
        i = np.flatnonzero(g.near == k)
        arm = np.abs(cube.xyz[i] - cube.corner_xyz[k]).argmax(axis=1)
        cups.append((i, g.arm[i], arm, g.grain[i]))
        i = np.flatnonzero((g.post | g.corner) & ((g.near | 2) == k))
        stems.append((i, g.up[i]))
    floor = np.flatnonzero((g.y < -.76) & ~g.post & ((g.z > .06) | cube.diagonals))
    return dict(hero=Hero("lead", 340, 1120), score=Score(), cups=cups, stems=stems,
                floor=(floor, g.arm[floor], g.z[floor]), age=0., hop=0, last=0.,
                kick=9., snap=9., turn=0, side=0, swim=np.zeros(4), rain=[], chapter=0)


def ink(rgb, i, colour, power):
    lit = np.flatnonzero(power > .015)
    if lit.size:
        idx, value = i[lit], power[lit].astype(np.float32)
        for ch in range(3):
            rgb[idx, ch] += colour[ch] * value


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead", 340, 1120), rain=[], hop=0, last=0., kick=9., snap=9., side=0, chapter=0)
        st["swim"].fill(0)
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    st["age"] += dt
    t = st["age"]
    if s.drop or f.discontinuity or not st["chapter"]:
        # Count entries into the chorus, even if the DJ cues the guitar coda directly.
        phrases = getattr(f.track, "phrases", ())
        entries = sum(p.kind == "chorus" and (not k or phrases[k-1].kind != "chorus")
                      and p.time <= (f.track.elapsed or 0) + .3*s.span for k, p in enumerate(phrases))
        st["chapter"] = max(s.drops, entries)
    part = st["chapter"]
    downpour = part >= 4
    opening = max(0., min(1., (12 - s.since)/4))
    go = max(s.drive, opening)
    alive = min(1., .24 + 3*f.energy)
    build = .36 + .64*min(1., max(0., s.togo/8))
    st["kick"] = 0. if e.kick else st["kick"] + dt
    st["snap"] = 0. if e.snap else st["snap"] + dt
    if e.snap:
        st["turn"] ^= 1
    st["last"] += dt
    if h.note or st["last"] > 2 and e.beat and e.rumble > .24:
        st["last"] = 0.
        st["hop"] = (st["hop"] + 1) % 14
        if not st["hop"]:
            st["side"] ^= 1
        if st["hop"] == 7:
            st["swim"][st["side"]] = 1.
        if downpour and h.note:
            st["rain"] = st["rain"][-5:] + [[0., .34 + .45*h.pitch, st["hop"] % 2]]
    st["swim"] *= np.exp(-dt/15)
    if s.drop:
        st["swim"][:] = 1.
    # Overlapping ripples start in the roots and meet at the middle of a beam.
    i, d, z = st["floor"]
    r = st["kick"] * 1.32
    pads = (.11 + .42*e.rumble + .17*opening + .09*np.sin(t*1.1 + z*4))
    leaf = (d < pads) & ((d < pads*.36) | (d > pads*.69))
    ink(rgb, i, c["leaf"], leaf * (.27 + .55*e.rumble) * (.7 + .3*z) * (.42 + .58*go))
    ring = np.maximum(0, 1 - np.abs(d-r)/.23) + .48*np.maximum(0, 1-np.abs(d-r+.4)/.13)
    ink(rgb, i, c["water"], ring * (.3 + .64*go))
    for j, (i, d, arm, grain) in enumerate(st["cups"]):
        near = j < 2
        back = 1. if near else (.55 if opening or downpour or (j == 2 + s.scene%2 and part) else 0.)
        if not back:
            continue
        full = .12 + .16*go + .07*s.storm + .38*opening + .03*downpour
        if not near and part == 2:
            full += .11
        turn = (t*.83 + j*2.1) * (1 if s.scene%2 else -1)
        rim = full + .09*np.sin(turn + arm*2.094)
        cut = (.14 + .24*(1 + np.sin(turn*2 + arm*2.094)))
        hole = (np.abs(d-cut) < .092) & (st["swim"][j] > .18)
        cup = (d < rim) & ~hole & ((d > .16) | f.cube.diagonals[i] | (opening > .1))
        colour = ("plum", "citrus", "plum", "leaf")[j]
        ink(rgb, i, c[colour], cup * back * (.43 + .18*go + .34*opening + .14*h.level))
        lip = np.abs(d-rim-.06) < .039
        ink(rgb, i, c["water"], lip * back * (.38 + .34*opening))
        if near and (j%2 == st["turn"] or opening):
            spray = np.clip(1-np.abs(d-.16-1.1*st["snap"])/.32, 0, 1)
            ink(rgb, i, c["eye"], spray * (grain > .30) * go * back * .86)

    for j, (i, y) in enumerate(st["stems"]):
        if j >= 2 and not downpour:
            continue
        # Drops hang below the leaves in the bridge. In the last chorus they break loose.
        v = (.35 + .14*(j%3)) if downpour else .10
        drips = (y * (3 if downpour else 2) + t*v + j*.27) % 1
        ink(rgb, i, c["leaf"], (drips < (.15 if downpour else .084)) * (.26+.28*go))
        if downpour:
            ink(rgb, i, c["water"], (drips < .072) * (.45+.38*e.air))
            for age, speed, side in st["rain"]:
                if side == j%2 and j < 2:
                    ink(rgb, i, c["berry"], (np.abs(y-1+age*speed)<.042) * (.88 if j<2 else .53))
    for drop in st["rain"]:
        drop[0] += dt
    st["rain"] = [q for q in st["rain"] if q[0]*q[1] < 1.08]
    rgb *= alive * build * s.light * (1 - .18*h.shine)
    # Feet fold in after each jump. On the return journey the red back is unbroken.
    k = st["hop"]
    spring = max(0., 1 - st["last"]/.32)
    y0 = .09 + .113*min(k, 14-k) + .048*np.sin(spring*np.pi)
    for j in range(2):
        if j != st["side"] and not ((part >= 2 and s.scene%2 and go > .5) or opening):
            continue
        i, y = st["stems"][j]
        a = y - (y0 if j == st["side"] else 1-y0)
        size = .064 + .025*spring + .018*h.level
        body = np.abs(a) < size
        legs = np.abs(np.abs(a)-size-.05-.045*spring) < .041
        rgb[i[body | legs]] *= .04
        hot = (1. if j == st["side"] else .68) * s.hero_light * (.52+.48*alive)
        ink(rgb, i, c["feet"], legs * hot)
        back = body & ((np.abs(a+.018) > .017) | (k >= 7))
        ink(rgb, i, c["berry"], back * (1.1+.4*h.level) * hot)
        ink(rgb, i, c["eye"], body * (a > size-.024) * hot)
