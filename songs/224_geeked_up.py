"""A sugar rush in a glass box, chewed to the beat. Four sweets, and most of the frame stays dark.

BEANS    the hero. Each syllable pops one fat two-tone jelly bean onto the middle of an edge, with a
         white glint. It swells while the voice holds, then it's sucked down to nothing.
ZIGZAG   six edges of a cube make one closed zigzag that misses two opposite corners. An orange one and
         a pink one run against each other, gulping forward on each beat and jittering with the bass.
JAWS     two plates hinged on a back rail, with long white teeth on the edges between them. They gape on the kick and snap on the snare.
COLA     bubbles wobble up through the box, lit only where the frame cuts them, and pop on the lid.

The intro is one bean rolling along a zigzag it can't be seen on, then the jaws wake up and chase it. The
breakdown is flat cola in the dark, a brown puddle and slow bubbles, shaken until it fizzes. The first drop
is the zigzags let loose. The second starts with the jaws, now chewing sideways from both sides.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, skin

API = 1
SONG = {"title": "Geeked Up (feat. Tayylor Made)", "artist": "T & Sugah, Tayylor Made", "bpm": 174, "seconds": 182}
SWATCHES = {"orange": "#ff5a00", "pink": "#ff1478", "lime": "#7dff00", "grape": "#8a18ff", "lemon": "#ffc400",
            "cola": "#6e1c04", "fizz": "#ffc27a", "sugar": "#fff2ea"}
KNOBS = {"beans": Knob(1.0, 0, 1.5), "chew": Knob(1.0, 0.3, 1.3), "fizz": Knob(1.0, 0, 1.6)}
PADS = {"chomp": Pad("fire", "sugar"), "fizz": Pad("hold", "fizz")}
FLAVOURS = (("pink", "orange"), ("lime", "lemon"), ("grape", "pink"), ("orange", "lemon"), ("lemon", "lime"))
BUBBLES = 14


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
            "bite": 0.0, "jerk": 0.0, "shake": 0.0, "fill": 0.0, "pops": [],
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
    return ((gap > 0.40) & (gap < 0.62) & on) * 1.0, ((gap > 0) & (gap < 0.36) & on) * 1.0


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, p, cols = s.ear, f.dt / s.span, st["xyz"], st["cols"]
    if f.discontinuity:
        st["beans"].clear(), st["pops"].clear()
        st["bite"] = st["jerk"] = st["shake"] = 0.0
    alive, zig = min(1.0, 3 * f.energy), st["zig"]
    calm = (1 - s.drive) * (s.opened >= 8 or s.drops > 0)  # no cola before the song gets going
    again = s.drops >= 2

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
    scene = (s.scene + (1 if again else 0)) % 4
    storm = s.storm
    act = min(3, s.opened // 32) if not s.drops else 2

    # --- cola: shaken in the breakdown, a proper gush in one scene of the drop
    st["shake"] += (max(ear.lift, float(s.togo < 16)) * calm - st["shake"]) * (1 - np.exp(-beats / 4))
    fizz = max(calm * (s.calm > 2), storm * (scene == 2), float(f.pad["fizz"].held)) * alive * k["fizz"]
    bub = st["bub"]
    bub[:, 1] += beats * bub[:, 3] * (0.09 + 0.25 * st["shake"] + 0.45 * storm * (scene == 2) * (0.4 + st["jerk"]))
    for i in np.flatnonzero(bub[:, 1] > 1.32):
        if fizz > 0.1:
            st["pops"] = st["pops"][-4:] + [[0.0, bub[i, 0], bub[i, 2]]]
        # up along one of the walls, where there's something to light
        wall, slide = 1.25 * f.cube.rng.choice((-1, 1)), f.cube.rng.choice((-1.2, -1.0, 0.0, 1.0, 1.2))
        bub[i, :3] = (wall, -1.6, slide) if f.cube.rng.random() < 0.5 else (slide, -1.6, wall)
    if fizz > 0.02:
        lots = 6 + int(5 * max(st["shake"], storm))
        lit = np.zeros(g.n, np.float32)
        for i in range(lots):
            x, y, z, pace = bub[i]
            sway = 0.10 * np.sin(5 * y + 9 * pace)
            size = 0.16 + 0.10 * (y + 1.3)
            # only look at lights near its height
            at = np.flatnonzero(np.abs(cols[1] - np.float32(y)) < size + 0.06)
            far = np.sqrt((cols[0][at] - x - sway) ** 2 + (cols[1][at] - y) ** 2 + (cols[2][at] - z + sway) ** 2) - size
            lit[at] = np.maximum(lit[at], skin(far, 0.06))
        rgb += c["fizz"] * (lit * fizz * 0.85)[:, None]
        for pop in st["pops"]:
            ring = np.hypot(p[:, 0] - pop[1], p[:, 2] - pop[2]) - 0.1 - 0.5 * pop[0]
            rgb += c["fizz"] * (skin(ring, 0.07) * (g.up > 0.9) * max(0.0, 1 - pop[0] / 2.5) * fizz * 0.7)[:, None]
        # the cola itself, sloshing, dark brown with a lit surface
        st["fill"] += (0.07 + 0.38 * st["shake"] - st["fill"]) * (1 - np.exp(-beats / 3))
        top = st["fill"] + 0.05 * np.sin(1.6 * p[:, 0] + st["roll"] * 3) + 0.03 * np.sin(2.3 * p[:, 2] - st["roll"] * 2)
        rgb += c["cola"] * ((g.up < top) * 0.32 * calm * alive)[:, None]
        rgb += c["orange"] * ((np.abs(g.up - top) < 0.018) * 0.7 * calm * alive)[:, None]
    for pop in st["pops"]:
        pop[0] += beats
    st["pops"] = [q for q in st["pops"] if q[0] < 2.5]

    # --- the verses: one bean rolling on a zigzag, then the jaws come for it
    lean = s.drive * (1 - storm) * alive
    if lean > 0.02:
        u = zig[(s.opened // 32) % 4]
        sweet(rgb, c, u, st["roll"] % 6, 0.24 + 0.10 * st["jerk"], s.opened // 16, 0.9 * lean)
        if act >= 1:
            sweet(rgb, c, u, (st["roll"] + 3) % 6, 0.24 + 0.10 * st["jerk"], s.opened // 16 + 2, 0.8 * lean)
        if act >= 2:
            gum, teeth = jaws(p, st["frame"], st["gape"], 0, 1)
            rgb += c["pink"] * (gum * 0.35 * lean)[:, None] + c["sugar"] * (teeth * (0.3 + 0.6 * st["bite"]) * lean)[:, None]

    # --- the drop
    if storm > 0.02:
        jit = 0.10 * ear.rumble * np.sin(st["run"] * 21)
        # the zigzags: on alone in scene 0, thin and quick around the others
        if scene in (0, 3) or s.since < 4:
            pair = (s.scene // 2 + (s.drops - 1)) % 4
            long = 1.0 + 0.6 * st["jerk"]
            for j, name in enumerate(("orange", "pink")):
                idx, u = zig[(pair + j * (1 + again)) % 4]
                way = 1 - 2 * j
                for arm in range(2):
                    back = (way * (st["run"] * 0.9 + jit) + 3 * arm - way * u) % 6
                    on = back < long
                    bright = np.where(back < 0.16, 1.1, 0.75 - 0.25 * back / long)
                    rgb[idx] += c[name] * (on * bright * storm)[:, None].astype(np.float32)
                    rgb[idx[back < 0.10]] += c["sugar"] * (0.7 * storm)
        # the jaws: chewing on the hinge, and from both sides the second time
        if scene in (1, 3) or s.since < 1:
            gain = storm * (1.0 if scene == 1 else 0.55)
            for flip in ((1, -1) if again and scene == 1 else (1,)):
                gum, teeth = jaws(p, st["frame"], st["gape"], int(again), flip)
                rgb += c["pink" if flip > 0 else "orange"] * (gum * gain * 0.8)[:, None]
                rgb += c["sugar"] * (teeth * gain * (0.7 + 0.5 * st["bite"]))[:, None]
        if scene in (1, 2):  # sweets shot round the frame, one to each gulp
            for j in range(2 if again and scene == 1 else 1):
                sweet(rgb, c, zig[(j + s.scene) % 4], (st["run"] * (1.0 + 0.2 * j) + 2 * j) % 6,
                      0.20 + 0.14 * st["jerk"], j + s.scene, 0.85 * storm)

    np.minimum(rgb, 1.2, out=rgb)
    rgb *= s.light * (1 - 0.6 * h.shine * k["beans"] / max(1.0, k["beans"]))

    # --- the voice: a bean a syllable, never twice on the same edge
    if h.note:
        st["count"] += 1
        st["beans"] = st["beans"][-3:] + [[0.0, st["count"], int(h.pitch * 4.99)]]
    for one in st["beans"]:
        newest = one is st["beans"][-1]
        one[0] += beats * (0.25 if newest and h.on else 1.0)
        age = one[0]
        if age > 1.6:
            continue
        # springs open past its size, then gets sucked away
        size = 0.40 * (1 + 0.35 * np.exp(-age / 0.12)) * np.clip((1.6 - age) / 0.9, 0, 1) * f.size
        size *= 0.85 + 0.3 * h.level if newest else 1.0
        n = one[1]
        u = zig[(n // 6) % 4]
        # 0, 3, 1, 4, 2, 5: across the cube and back
        place = (n % 6) // 2 + 3 * (n % 2) + 0.5
        rgb[bean(u, place, size + 0.07)[0]] = 0  # a dark rim, so it reads on top of anything
        sweet(rgb, c, u, place, size, one[2], (1.15 if newest else 0.6) * k["beans"] * alive * s.hero_light)
    f.light("chomp", c["sugar"], 0.2 + 0.8 * st["bite"])
