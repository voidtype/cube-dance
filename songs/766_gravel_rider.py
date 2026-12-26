"""A motocross rider over loose stones. A knobbly burnt-orange wheel chews along the lower edges, its tread
blocks turning with the growl of the bass, and every bite spits grey chips up the posts that rattle and
fall back. Each kick throws a ragged plume of gravel up the posts, each snare rains stones on the top rails. In a breakdown it digs in and is stuck, spinning on one corner while the hole glows hotter. The
drop bites: front and back tyre tear up two posts and over the top, leaving a ragged trench of embers
that cools to rust. The second time a rival tears off the other way, and they run over each other's tracks.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Gravel - Original Mix", "artist": "Feed Me", "bpm": 128, "seconds": 329}
SWATCHES = {"rubber": "#ff5a00", "hot": "#ffd08a", "rust": "#7a1600", "chip": "#a9b4c0"}
FLOOR = [0, 4, 5, 1]                       # corners round the bottom
OVER = [0, 2, 6, 4, 5, 7, 3, 1]            # up, over, down, along, up, over, down, along
CHIPS = 36


def setup(cube):
    n = cube.n
    dist = np.stack([np.linalg.norm(cube.xyz - p, axis=1) for p in cube.corner_xyz], 1).astype(np.float32)
    # where every light is along each of the 24 one-way edges, and whether it's on it
    ways = {}
    for a in range(8):
        for d in (1, 2, 4):
            idx, along = cube.route(a, a ^ d)
            ways[a, a ^ d] = (idx, along.astype(np.float32))
    rough = np.zeros(n)
    for part in cube.runs:  # the trench is torn: chunks missing, different in each strip
        m = part.stop - part.start
        rough[part] = np.repeat(cube.rng.random(m // 5 + 1), 5)[:m]
    x, y, z = cube.xyz.T
    column = np.flatnonzero((np.abs(x) > 1.02) & (np.abs(z) > 1.02))
    strip = np.zeros(n, int)
    for i, part in enumerate(cube.runs):
        strip[part] = i
    return {"hero": Hero("bass", 45, 300), "score": Score(), "at": Place(cube), "ways": ways, "rough": rough, "corner": dist,
            "column": column, "cy": ((y[column] + 1.31) / 2.62).astype(np.float32), "cq": (x[column] > 0) * 1 + (z[column] > 0) * 2,
            "lane": strip[column] % 4, "trench": np.zeros(n, np.float32), "heat": 0.0, "tread": 0.0, "push": 0.0,
            "riders": [[0, 0.0, 1], [2, 0.0, 1]], "chips": np.zeros((CHIPS, 5), np.float32), "next": 0, "spit": 0.0, "climb": False,
            "plume": 9.0, "kicks": 0, "rattle": 0.0, "snares": 0,
            "roof": np.flatnonzero(cube.xyz01[:, 1] > 0.93), "rough2": np.repeat(cube.rng.random(n // 9 + 1), 9)[:n],
            "xz": np.stack((x > 0, z > 0))}


def leg(rider, path):
    """From which corner to which, and how far along."""
    at, part, way = rider
    m = len(path)
    return path[at % m], path[(at + way) % m], part


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    alive = min(1.0, 3 * f.energy)
    flip = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st["trench"][:] = 0
        st["chips"][:, 4] = 0
        st["heat"], st["plume"], st["rattle"] = 0.0, 9.0, 0.0
    storm = s.storm > 0.5
    stuck = s.calm > 3 and not s.drop
    if storm != st["climb"]:  # onto the big loop, or back to the ground, from the corner it's in
        old, new = (FLOOR, OVER) if storm else (OVER, FLOOR)
        for r in st["riders"]:
            here = old[r[0] % len(old)]
            r[0] = new.index(here if here in new else here ^ 2)
            r[1] = 0.0
        if not storm:  # back on the ground they sit across from each other, so one is always at the front
            st["riders"][1] = [(st["riders"][0][0] + 2) % 4, 0.0, 1]
        st["climb"] = storm
    if s.drop and storm:  # it bites at the foot of two posts, one of them at the front
        st["riders"][0][:2], st["riders"][1][:2] = [4, 0.3], [0, 0.3]
    path = OVER if storm else FLOOR

    # --- the throttle ----------------------------------------------------------------------
    grip = 0.0 if stuck else 1.0
    st["push"] = max(1.0 if h.note or s.drop else 0.0, st["push"] * np.exp(-beats / 0.45))
    pace = grip * ((0.22 + 0.6 * st["push"] * h.level) if storm else (0.10 + 0.32 * st["push"] * h.level))
    pace += grip * 1.6 * np.exp(-s.since / 0.6)  # it bites
    st["tread"] = (st["tread"] + flip * beats * (0.3 + 2.0 * h.level + 0.8 * stuck)) % 1000
    st["heat"] += (float(stuck) * min(1.0, s.calm / 20) - st["heat"]) * (1 - np.exp(-beats / (3.0 if stuck else 1.0)))
    # Front and back tyre sit across from each other. In the second drop the back one is a rival.
    st["riders"][1][2] = -1 if s.drops >= 2 and storm else 1
    st["trench"] *= np.exp(-beats / ((4.2 + 4.0 * (s.since < 10)) if storm else 3.0))

    wheel = np.zeros(f.cube.n, np.float32)
    knob = np.zeros(f.cube.n, np.float32)
    size = 0.52 + 0.10 * storm + 0.35 * np.exp(-s.since / 2)
    for i, r in enumerate(st["riders"]):
        r[1] += pace * beats * (1 if flip else 0)
        while r[1] >= 1:
            r[1] -= 1
            r[0] = (r[0] + r[2]) % len(path)
        a, b, part = leg(r, path)
        idx, along = st["ways"][a, b]
        # Behind it, the ground it has torn up
        fresh = (along < part) & (along > part - 0.28 - pace * beats)
        gone = idx[fresh]
        st["trench"][gone] = np.maximum(st["trench"][gone], (st["rough"][gone] < 0.72) * 1.0)
        # The wheel also wraps round the corner it comes from or goes to
        before = path[(r[0] - r[2]) % len(path)]
        after = path[(r[0] + 2 * r[2]) % len(path)]
        for (p, q), shift in (((a, b), 0.0), ((before, a), -1.0), ((b, after), 1.0)):
            idx, along = st["ways"][p, q]
            off = along + shift - part
            near = np.abs(off) < size / 2
            if not near.any():
                continue
            w, o = idx[near], off[near]
            # blocks of tread run backwards through the wheel, wider in the middle like a real one seen side on
            ang = np.arcsin(np.clip(o / (size / 2), -1, 1)) / TAU * 6 + st["tread"] * r[2]
            wheel[w] = np.maximum(wheel[w], 0.20)
            knob[w] = np.maximum(knob[w], (ang % 1 < 0.55) * 1.0)
        # every bite spits chips up the nearest posts
        if i == 0:
            st["spit"] -= beats
        if (h.note or ear.kick or s.drop) and (i or st["spit"] <= 0) and alive > 0.1:
            st["spit"] = 0.22
            corner = a if part < 0.5 else b
            m = 14 if s.drop else 5
            for _ in range(m):
                chip = st["chips"][st["next"] % CHIPS]
                quarter = (corner >> 2 & 1) + 2 * (corner & 1)
                if rng.random() < 0.35:
                    quarter ^= int(rng.integers(1, 3))
                chip[:] = quarter, rng.integers(0, 4), 0.02, 0.45 + 0.75 * rng.random() * (0.6 + 0.6 * h.level), 1.0
                st["next"] += 1

    # --- the trench, hot then rust ------------------------------------------------------------
    t = st["trench"]
    glow = np.clip((t - 0.55) / 0.45, 0, 1)
    flick = 0.6 + 0.6 * ear.thump
    rgb += c["rust"] * (np.clip(t * 1.6, 0, 1) * (t > 0.18) * (1.1 + 0.4 * storm) * flick * alive)[:, None]
    rgb += c["rubber"] * (glow * 0.95 * alive)[:, None]

    # --- the hole it digs: the corner heats up from the ground -----------------------------------
    if st["heat"] > 0.02:
        legs = [leg(r, path) for r in st["riders"]]
        pit = np.min([st["corner"][:, a if part < 0.5 else b] for a, b, part in legs], axis=0)
        hole = (pit < 0.25 + 1.0 * st["heat"]) * (st["rough"] < 0.25 + 0.45 * st["heat"])
        rgb += c["rust"] * (hole * st["heat"] * (0.5 + 0.5 * h.level) * alive)[:, None]

    # --- the kick throws a plume up the posts, the snare rains stones on the top rails ---------
    st["plume"] += beats
    st["rattle"] *= np.exp(-beats / 0.35)
    if ear.kick and s.drive > 0.3:
        st["plume"], st["kicks"] = 0.0, st["kicks"] + 1
    if ear.snap and s.drive > 0.3:
        st["rattle"], st["snares"] = 1.0, st["snares"] + 1
    held = float(np.clip((s.togo - 1) / 8, 0.15, 1))  # before a drop the throttle closes
    if st["plume"] < 1:
        tall = np.sin(np.pi * max(st["plume"], 0.03) ** 0.6) * held * (0.7 if storm else 1.0)
        col, cy = st["column"], st["cy"]
        big = ((st["cq"] & 1) ^ (st["cq"] >> 1)) == st["kicks"] % 2  # one front post high, the other low
        top = np.where(big, 0.92, 0.5) * tall
        grit = (st["rough2"][col] * 7 + st["kicks"] * 0.37) % 1
        spray = (cy < top) & (grit < 0.80 - 0.50 * cy / np.maximum(top, 0.05))
        root = np.clip(1 - cy / 0.35, 0, 1)[:, None]
        rgb[col] += (c["chip"] * (1 - root) + c["rubber"] * root) * (spray * (0.75 - 0.3 * storm) * alive)[:, None]
    if st["rattle"] > 0.05:
        roof = st["roof"]
        stones = (st["rough2"][roof] * 5 + st["snares"] * 0.41) % 1 < 0.4
        rgb[roof] += c["chip"] * (stones * st["rattle"] * held * 0.8 * alive)[:, None]

    # --- chips: thrown, slowed, falling back, one bounce ---------------------------------------
    chips = st["chips"]
    live = chips[:, 4] > 0
    if live.any():
        chips[live, 2] += chips[live, 3] * beats
        chips[live, 3] -= 0.62 * beats
        hit = live & (chips[:, 2] < 0) & (chips[:, 3] < 0)
        chips[hit, 2], chips[hit, 3] = 0.0, chips[hit, 3] * -0.35
        chips[live, 4] -= beats / 5
        col, cy = st["column"], st["cy"]
        for q, lane, y, v, left in chips[live]:
            on = (st["cq"] == int(q)) & (st["lane"] == int(lane)) & (np.abs(cy - y) < 0.034)
            rgb[col[on]] += c["chip"] * (min(1.0, 1.6 * left) * 0.9 * alive)
    # Late in a drop the dust hangs in the top of the frame, thin and grey
    if storm and s.scene % 2 == 1:
        dust = (st["at"].up > 0.93) * (((st["rough"] * 7 + st["tread"] * 0.05) % 1) < 0.12 + 0.10 * ear.air)
        rgb += c["chip"] * (dust * 0.35 * alive)[:, None]

    # --- the wheel, over everything ---------------------------------------------------------------
    rgb *= s.light
    rgb *= 1 - np.maximum(wheel * 4, knob)[:, None]
    lit = (0.6 + 0.6 * h.level) * alive * s.hero_light
    rgb += c["rubber"] * ((wheel + knob) * lit)[:, None]
    rgb += c["hot"] * (knob * (0.55 * st["push"] * h.level + 0.4 * st["heat"]) * alive * s.hero_light)[:, None]
