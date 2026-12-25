"""A sugar rush in a glass box, chewed to the beat. Six sweets, and most of the frame stays dark.

BEANS    the hero. Each syllable pops one fat two-tone jelly bean onto the middle of an edge, with a
         white glint: high notes on the roof, low ones on the floor, the rest on the posts. It swells
         while the voice holds, then it's sucked down to nothing.
ZIGZAG   six edges of a cube make one closed zigzag that misses two opposite corners. An orange one and
         a pink one run against each other, gulping forward on each beat and jittering with the bass.
JAWS     two plates hinged on a back rail, with long white teeth on the edges between them. They gape on the kick and snap on the snare.
GOBSTOPPER  a giant striped ball lodged in one corner. Each snare bites a black hole out of it and
         the stripes peel outward. Two of them turn lime where they meet.
COLA     a tilted sheet of it sloshing in the dark. Bubbles are orange in it and white above it.
GEYSER   the shaken bottle bursting: a striped cone out of a bottom corner.

The intro is one bean rolling along a zigzag it can't be seen on, then the jaws wake up and chase it, only
seen when they bite. The first drop is the gobstopper, and after it the sweets take turns, one at a time.
The breakdown is flat cola, shaken until it fizzes. The second drop is the geyser, with the jaws chewing
through it sideways, and its verses bring two of everything.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, skin

API = 1
SONG = {"title": "Geeked Up (feat. Tayylor Made)", "artist": "T & Sugah, Tayylor Made", "bpm": 174, "seconds": 182}
SWATCHES = {"orange": "#ff5a00", "pink": "#ff1478", "lime": "#7dff00", "grape": "#8a18ff", "lemon": "#ffc400",
            "cola": "#6e1c04", "fizz": "#ffc27a", "sugar": "#fff2ea"}
KNOBS = {"beans": Knob(1.0, 0, 1.5), "chew": Knob(1.0, 0.3, 1.3), "fizz": Knob(1.0, 0, 1.6)}
PADS = {"chomp": Pad("fire", "sugar"), "fizz": Pad("hold", "fizz")}
FLAVOURS = (("pink", "orange"), ("lime", "lemon"), ("grape", "pink"), ("orange", "lemon"), ("lemon", "lime"))
BUBBLES = 14
STRIPES = ("pink", "sugar", "orange", "pink", "lemon", "orange")  # of a gobstopper, from the middle out


def setup(cube):
    # Round the cube without the corners d and its opposite: six edges, up, along, down, along...
    zig = np.full((4, cube.n), -99.0, np.float32)
    for k, d in enumerate((0, 1, 2, 3)):
        way = [d ^ v for v in (1, 3, 2, 6, 4, 5)]
        for leg in range(6):
            idx, along = cube.route(way[leg], way[(leg + 1) % 6])
            free = zig[k, idx] < 0
            zig[k, idx[free]] = leg + along[free]
    # the four edges that run along x, for the jaws that chew sideways
    across = np.array(cube.rails) & (np.abs(cube.xyz[:, 2]) > 1.0) & (np.abs(cube.xyz[:, 1]) > 1.0)
    rng = cube.rng
    return {"hero": Hero("voice", 300, 1300), "frame": (cube.posts, across), "score": Score(), "at": Place(cube), "zig": [(np.flatnonzero(u >= 0), u[u >= 0]) for u in zig],
            "cols": cube.xyz.T.astype(np.float32).copy(),
            "xyz": cube.xyz.astype(np.float32), "beans": [], "count": 0, "roll": 0.0, "run": 0.0, "gape": 0.0,
            "bite": 0.0, "peel": 0.0, "quiet": 0.0, "usual": 0.5, "jerk": 0.0, "shake": 0.0, "fill": 0.0, "pops": [],
            "bub": np.stack((rng.uniform(-1.25, 1.25, BUBBLES), rng.uniform(-1.5, 1.4, BUBBLES),
                             rng.uniform(-1.25, 1.25, BUBBLES), rng.uniform(0.7, 1.3, BUBBLES)), 1),
            "side": rng.integers(0, 4, BUBBLES)}


def bean(path, middle, half):
    """The lights a bean covers on a zigzag, and which side of it each is on (-1 to 1)."""
    idx, u = path
    off = u - middle
    off -= 6 * np.rint(off / 6)
    on = np.abs(off) < half
    return idx[on], off[on] / max(half, 1e-3)


def sweet(rgb, c, path, middle, half, flavour, glow):
    idx, side = bean(path, middle, half)
    a, b = (c[n] for n in FLAVOURS[flavour % len(FLAVOURS)])
    coat = np.where((side < 0.1)[:, None], a, b)
    coat = np.where((np.abs(side + 0.45) < 0.17)[:, None], c["sugar"], coat)
    rgb[idx] += (coat * glow).astype(np.float32)


def jaws(p, frame, gape, axis, flip):
    """Upper and lower jaw, hinged on a rail. Teeth only grow on the four edges that cross the
    bite, so each is one long white block with a gum behind it. Returns gum and teeth."""
    deep = p[:, 2] * flip + 1.35  # metres in front of the hinge
    high = p[:, 1 - axis]
    gap = np.abs(high) - (deep * gape * 0.36 + 0.03)  # above this is jaw
    on = frame[axis]
    return (gap > 0.40) & (gap < 0.62) & on, (gap > 0) & (gap < 0.36) & on


def marked(n, idx):
    """The same lights as True and False."""
    mask = np.zeros(n, bool)
    mask[idx] = True
    return mask


def gobstopper(p, c, middle, r, peel, bitten):
    """A striped ball with a bite out of it. Returns which lights it covers and their colours."""
    deep = ball(p - middle, 0.0)
    on = deep < r
    if bitten > 0.05:  # teeth come from the middle of the cube
        on &= ball(p - middle * np.float32(0.38), 0.5 + 0.75 * bitten) > 0
    on = np.flatnonzero(on)
    coats = np.array([c[n] for n in STRIPES], np.float32)
    return on, coats[np.floor(deep[on] / 0.44 - peel).astype(int) % len(STRIPES)]


def geyser(p, c, source, spread, peel):
    """Striped cone from a bottom corner to the far top one. Returns its lights and their colours."""
    far = -source / np.linalg.norm(source)
    q = p - source
    along = q @ far
    wide = np.sqrt(np.maximum(np.square(q).sum(axis=1) - along * along, 0))
    u = along / 1.05 - peel
    part = u % 1.0
    on = np.flatnonzero((wide < spread * along) & (part < 0.66))
    coat = np.where((np.floor(u[on]) % 2 < 1)[:, None], c["orange"], c["lemon"])
    return on, np.where((part[on] > 0.52)[:, None], c["sugar"], coat)  # white water at the front


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, p, cols = s.ear, f.dt / s.span, st["xyz"], st["cols"]
    if f.discontinuity:
        st["beans"].clear(), st["pops"].clear()
        st["bite"] = st["jerk"] = st["shake"] = 0.0
    alive, zig = min(1.0, 3 * f.energy), st["zig"]
    party = s.drops > 0 and s.since < 36  # a chorus lasts its 32 beats, even if the kick thins out
    calm = (1 - s.drive) * (s.opened >= 8 or s.drops > 0) * (not party)  # no cola before the song gets going
    st["quiet"] = st["quiet"] + beats if calm > 0.5 else 0.0
    again = s.drops >= 2 and s.drops % 2 == 0

    # --- timing: a gulp on each beat, a bite on each snare
    if ear.beat:
        st["jerk"] = 1.0
    if ear.snap or f.pad["chomp"].pressed or s.drop:
        st["bite"] = 1.0
    st["jerk"] *= np.exp(-beats / 0.3)
    st["bite"] *= np.exp(-beats / 0.45)
    st["run"] += beats * (0.22 + 1.9 * st["jerk"]) * (-1 if f.reverse else 1)
    st["roll"] += beats * (0.12 + 1.2 * st["jerk"])
    want = (0.25 + 0.75 * (1 - st["bite"]) ** 2) * k["chew"]
    st["gape"] += (want - st["gape"]) * (1 - np.exp(-beats / (0.06 if want < st["gape"] else 0.25)))
    st["peel"] += beats * (0.08 + 1.1 * st["bite"]) * (-1 if f.reverse else 1)
    storm = 1.0 if party else min(1.0, 1.4 * s.storm)
    scene = s.scene % 5 if storm > 0.02 else -1
    act = min(3, s.opened // 32) if not s.drops else 2

    # --- cola: shaken in the breakdown, a proper gush in one scene of the drop
    st["shake"] += (max(ear.lift, float(s.togo < 16)) * min(1.0, calm) - st["shake"]) * (1 - np.exp(-beats / 4))
    fizz = max(calm * (st["quiet"] > 6), float(f.pad["fizz"].held)) * alive * k["fizz"]
    bub = st["bub"]
    bub[:, 1] += beats * bub[:, 3] * (0.09 + 0.25 * st["shake"])
    for i in np.flatnonzero(bub[:, 1] > 1.32):
        if fizz > 0.1:
            st["pops"] = st["pops"][-4:] + [[0.0, bub[i, 0], bub[i, 2]]]
        # up along one of the walls, where there's something to light
        wall, slide = 1.25 * f.cube.rng.choice((-1, 1)), f.cube.rng.choice((-1.2, -1.0, 0.0, 1.0, 1.2))
        bub[i, :3] = (wall, -1.6, slide) if f.cube.rng.random() < 0.5 else (slide, -1.6, wall)
    if fizz > 0.02:
        lots = 6 + int(5 * st["shake"])
        lit = np.zeros(g.n, np.float32)
        # the cola: a tilted sheet with a bright skin, nothing under it
        st["fill"] += (0.10 + 0.42 * st["shake"] - st["fill"]) * (1 - np.exp(-beats / 3))
        slosh = 0.10 + 0.16 * st["shake"]
        tilt = np.array([-slosh * np.sin(st["roll"] * 1.5) / 1.3, 1 / 2.6, -slosh * np.cos(st["roll"] * 1.1) / 1.3])
        deep = p @ tilt.astype(np.float32) + np.float32(0.5 - st["fill"])  # above the surface, 1 is the cube's height
        for i in range(lots):
            x, y, z, pace = bub[i]
            sway = 0.10 * np.sin(5 * y + 9 * pace)
            size = 0.16 + 0.10 * (y + 1.3)
            # only look at lights near its height
            at = np.flatnonzero(np.abs(cols[1] - np.float32(y)) < size + 0.06)
            far = np.sqrt((cols[0][at] - x - sway) ** 2 + (cols[1][at] - y) ** 2 + (cols[2][at] - z + sway) ** 2) - size
            lit[at] = np.maximum(lit[at], skin(far, 0.06))
        wet, seen = deep < 0, np.flatnonzero(lit)
        rgb[seen] += np.where(wet[seen, None], c["orange"], c["fizz"]) * (lit[seen] * fizz * 0.95)[:, None]
        for pop in st["pops"]:
            ring = np.hypot(p[:, 0] - pop[1], p[:, 2] - pop[2]) - 0.1 - 0.5 * pop[0]
            rgb += c["fizz"] * (skin(ring, 0.07) * (g.up > 0.9) * max(0.0, 1 - pop[0] / 2.5) * fizz * 0.7)[:, None]
        sheet = calm * (st["quiet"] > 6) * alive
        rgb[wet & (deep > -0.13)] += c["cola"] * (0.8 * sheet)
        rgb[np.abs(deep) < 0.02] += c["orange"] * sheet
    for pop in st["pops"]:
        pop[0] += beats
    st["pops"] = [q for q in st["pops"] if q[0] < 2.5]

    # --- the verses: one bean rolling on a zigzag, then the jaws come for it
    lean = s.drive * alive * (s.drops == 0)
    if lean > 0.02:
        u = zig[(s.opened // 32) % 4]
        sweet(rgb, c, u, st["roll"] % 6, 0.24 + 0.10 * st["jerk"], s.opened // 16, 0.9 * lean)
        if act >= 1:
            sweet(rgb, c, u, (st["roll"] + 3) % 6, 0.24 + 0.10 * st["jerk"], s.opened // 16 + 2, 0.8 * lean)
        if act >= 2:
            if st["bite"] > 0.3:  # out of the dark, a bite, and gone
                gum, teeth = jaws(p, st["frame"], st["gape"], 0, 1)
                rgb[gum] += c["pink"] * (0.5 * lean)
                rgb[teeth] += c["sugar"] * (0.8 * lean)

    # --- the drop
    if storm > 0.02:
        jit = 0.10 * ear.rumble * np.sin(st["run"] * 21)
        corners = np.asarray(f.cube.corner_xyz, np.float32)
        turn = int(s.since // 8) if s.since < 900 else int(s.opened // 8)
        hit = max(0.0, 1 - s.since / 10) if s.drops else 0.0  # the first bars are the biggest
        if scene in ((0, 4) if not again else (2,)):  # the gobstopper
            home = (6, 3, 5, 0)[turn % 4]
            big = 1.6 + 0.30 * st["jerk"] + 1.1 * hit
            on, coat = gobstopper(p, c, corners[home], big, st["peel"], st["bite"] * (s.since > 1))
            rgb[on] = coat * storm
            if again or scene == 4:  # a second one next door, and lime where they meet
                on2, coat = gobstopper(p, c, corners[home ^ (1, 4, 2)[turn % 3]], 3.3 - big, st["peel"] + 2, 0)
                both = on2[marked(g.n, on)[on2]]
                rgb[on2] = coat * storm
                rgb[both] = c["lime"] * storm
        if scene == 0 and again:  # the geyser, with the jaws going through it
            floor = (0, 5, 1, 4)[turn % 4]
            on, coat = geyser(p, c, corners[floor], 0.70 + 0.12 * st["jerk"] + 0.52 * hit, st["peel"])
            rgb[on] = coat * storm
            if s.since > 8:
                wet = marked(g.n, on)
                teeth = jaws(p, st["frame"], st["gape"], 1, 1 - 2 * (turn % 2))[1]
                rgb[teeth] = c["pink"] * storm
                rgb[teeth & wet] = c["lime"] * storm
        if scene == 1:  # the jaws: chewing on the hinge, and from both sides the second time
            for flip in ((1, -1) if again else (1,)):
                gum, teeth = jaws(p, st["frame"], st["gape"], int(again), flip)
                rgb[gum] += c["pink" if flip > 0 else "orange"] * (storm * 0.8)
                rgb[teeth] += c["sugar"] * (storm * (0.5 + 0.5 * st["bite"]))
            sweet(rgb, c, zig[s.scene % 4], st["run"] % 6, 0.20 + 0.14 * st["jerk"], s.scene, 0.9 * storm)
        if scene == 2 and not again or scene == 4 and again:  # sweets swallowed in single file, in the dark
            for j in range(3):
                sweet(rgb, c, zig[(turn // 2) % 4], (st["run"] + 0.75 * j) % 6, 0.16 + 0.12 * st["jerk"], j + turn // 2, storm)
                if again:  # and three coming the other way
                    sweet(rgb, c, zig[(turn // 2 + 2) % 4], (-st["run"] - 0.75 * j) % 6, 0.16, j + 2, storm)
        if scene == 3 or s.drops == 1 and scene == 0 and s.since > 8:  # zigzags let loose, heads first
            jit = 0.10 * ear.rumble * np.sin(st["run"] * 21)
            long = (1.0 if scene == 3 else 0.55) + 0.5 * st["jerk"]
            for j, name in enumerate(("orange", "pink")):
                idx, u = zig[(turn // 4 + j * (1 + again)) % 4]
                way = 1 - 2 * j
                for arm in range(2 if scene == 3 else 1):
                    back = (way * (st["run"] * 0.9 + jit) + 3 * arm - way * u) % 6
                    on = back < long
                    rgb[idx[on]] = c[name] * storm
                    rgb[idx[back < 0.14]] = c["sugar"] * storm

    np.minimum(rgb, 1.2, out=rgb)
    rgb *= s.light * (1 - 0.6 * h.shine * float(np.clip(s.since / 3 - 1, 0, 1)) * k["beans"] / max(1.0, k["beans"]))

    # --- the voice: a bean a syllable, never twice on the same edge
    if h.note:
        st["count"] += 1
        # high notes on the roof, low ones on the floor, the rest on the posts, by this singer's usual pitch
        high = h.pitch - st["usual"]
        st["usual"] += 0.12 * high
        n = st["count"]
        path = (n // 6) % 4
        leg = (0, 3)[n % 2] if abs(high) < 0.09 else (1, 2)[n % 2] if (high > 0) == (path < 2) else (4, 5)[n % 2]
        st["beans"] = (st["beans"][-2:] if s.drops or act else []) + [[0.0, path, int(h.pitch * 4.99), leg + 0.5]]
    for one in st["beans"]:
        newest = one is st["beans"][-1]
        one[0] += beats * (0.25 if newest and h.on else 1.0)
        age = one[0]
        if age > 1.6:
            continue
        # springs open past its size, then gets sucked away
        size = 0.40 * (1 + 0.35 * np.exp(-age / 0.12)) * np.clip((1.6 - age) / 0.9, 0, 1) * f.size
        size *= 0.85 + 0.3 * h.level if newest else 1.0
        u, place = zig[one[1]], one[3]
        rgb[bean(u, place, size + 0.07)[0]] = 0  # a dark rim, so it reads on top of anything
        sweet(rgb, c, u, place, size, one[2], (1.15 if newest else 0.6) * k["beans"] * alive * s.hero_light)
    f.light("chomp", c["sugar"], 0.2 + 0.8 * st["bite"])
