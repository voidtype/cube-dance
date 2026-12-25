"""Gravity has gone sideways: everything in the cube is falling left.

A cold heap of grains lies against one wall. It empties a grain at a time, leaving black holes, and
each grain falls sideways along the rails and packs into a red heap on the wall to its left. One
half fills by exactly what the other half loses. When the heap is full, left is a new wall, so the
whole song is a string of left turns.

The hero is the growling synth. Each note throws one lemon handful across a single rail and its
corner lights as it lands. A snare knocks a spray off the heap, which falls back. In a breakdown the
heaps go out and one grain is left behind, alone, looking for the way. At the drop the heap goes in
four throws, one rail after another, and each bursts in its own corner on the left. On the
second drop the cube disagrees with itself: the top falls left, the bottom falls to ITS left, the
far wall, and the turns come twice as fast.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "Left", "artist": "Maysev", "bpm": 172.0, "seconds": 192}
SWATCHES = {"stay": "#6fa8ff", "heap": "#ff1e08", "throw": "#f2ff2e", "bone": "#fff1dc"}

CELLS = 160      # steps along a rail
DEEP = 0.40      # how far a full heap reaches from its wall


def setup(cube):
    at = Place(cube)
    ways = ((-1, 0), (0, 1), (1, 0), (0, -1))  # left, and left of that...
    fall = np.stack([0.5 + 0.5 * (a * at.x + b * at.z) for a, b in ways]).astype(np.float32)
    low = at.y < 0
    # For each way of falling, which of the four rails a light belongs to
    rail = np.stack([2 * low + ((at.z if a else at.x) > 0) for a, _ in ways]).astype(int)
    # How far each light is from the line of its rail, 1 is one edge
    miss = np.stack([np.hypot(1 - np.abs(at.y), 1 - np.abs(at.z if a else at.x)) / 2 for a, _ in ways])
    # Neighbouring lights clump into grains big enough to see
    cell = np.floor(cube.xyz / 0.10).astype(int) + 40
    _, which = np.unique(cell @ np.array([1, 100, 10000]), return_inverse=True)
    which = which.ravel()
    return {"hero": Hero("stab", 280, 1000), "score": Score(), "at": at, "fall": fall, "low": low, "rail": rail,
            "miss": miss.astype(np.float32),
            "go": cube.rng.random(which.max() + 1).astype(np.float32)[which],
            "pack": cube.rng.random(which.max() + 1).astype(np.float32)[which],
            "rng": np.random.default_rng(287), "lost": Walkers(cube, 1),
            "to": 0, "src": 2, "full": 0.0, "flights": [], "land": np.zeros(4), "slosh": np.zeros(4),
            "push": np.zeros(4), "next": 0, "due": 0.0, "kick": 0.0, "alone": 0.0, "slam": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, rng = st["hero"], st["rng"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(flights=[], full=0.0, slam=9.0, alone=0.0)
        st["land"][:] = st["slosh"][:] = st["push"][:] = 0
    alive = min(1.0, 4 * f.energy)
    split = s.drops >= 2 and s.storm > 0.3

    # --- the turns ---------------------------------------------------------------
    if s.drop:
        st["src"], st["to"], st["full"], st["slam"] = (st["to"] + 2) % 4, st["to"], 0.0, 0.0
        st["flights"] = [[0.0, r, 1.0, 0.5 * i, 2] for i, r in enumerate((0, 3, 1, 2))]
        st["land"][:] = 0
    st["slam"] += beats
    slamming = st["slam"] < 4
    if slamming:
        st["full"] = min(0.8, 0.2 * np.floor(max(0.0, st["slam"] - 0.62) / 0.5 + 1) * (st["slam"] > 0.62))
    else:
        st["full"] += beats * alive * (0.25 + 0.75 * s.drive) / (15 if split else 30)
        if st["full"] >= 1.06:
            st["src"], st["to"], st["full"] = st["to"], (st["to"] + 1) % 4, 0.0
    full = min(1.0, st["full"])
    A, S, rail = st["fall"][st["to"]], st["fall"][st["src"]], st["rail"][st["to"]]
    if split:  # the bottom half has its own idea of left
        A, S = np.where(st["low"], 1 - A, A), np.where(st["low"], 1 - S, S)

    # --- things that fly ------------------------------------------------------------
    # [place, rail, length, wait, kind]   kind 0 a loose grain, 1 the hero, 2 the drop
    fly = st["flights"]
    if h.note and len(fly) < 60 and not slamming:
        st["next"] = (st["next"] + (1 if h.pitch < 0.5 else 3)) % 4
        fly.append([0.0, st["next"], 0.24 + 0.2 * h.pitch, 0.0, 1])
    st["due"] += beats * alive * (0.6 + 3.0 * s.drive)
    if st["due"] > 1 and not slamming:
        st["due"] = 0.0
        if full < 1 and len(fly) < 60:
            fly.append([0.12 * rng.random(), int(rng.integers(4)), 0.035, 0.0, 0])
    lines = np.zeros((3, 4, CELLS), np.float32)
    grid = (np.arange(CELLS) + 0.5) / CELLS
    keep = []
    for p in fly:
        if p[3] > 0:
            p[3] -= beats
            keep.append(p)
            continue
        p[0] += beats * (0.35 + 2.4 * p[0]) * (1.0, 0.95, 1.4)[p[4]]  # falling: slow, then fast
        if p[0] >= 1:
            power = (0.12, 0.8, 1.0)[p[4]]
            st["land"][p[1]] = max(st["land"][p[1]], power)
            st["push"][p[1]] += 0.6 * power
            continue
        gap = p[0] - grid
        body = (gap > 0) & (gap < p[2] * (0.35 + p[0]))
        lines[p[4], p[1]] = np.maximum(lines[p[4], p[1]], body)
        keep.append(p)
    st["flights"] = keep
    st["land"] *= np.exp(-beats / 0.55)

    # --- the heap: a loose surface that jolts and settles -----------------------------
    if ear.beat:
        st["kick"] = 1.0
        st["push"] -= 0.5
    if ear.snap and s.drive > 0.4:
        st["push"][rng.integers(4)] += 1.7
    st["kick"] *= np.exp(-beats / 0.35)
    step = min(beats, 0.2)
    st["push"] += step * (-14 * st["slosh"] * 2 - 2.6 * st["push"])
    st["slosh"] = np.clip(st["slosh"] + step * st["push"], -0.12, 0.3)
    top = 1 - DEEP * full - (st["slosh"] * min(1, 3 * full))[rail]
    deep = A - top
    here = deep > 0
    st["alone"] += ((s.calm > 4) - st["alone"]) * (1 - np.exp(-beats / 3))
    alone = st["alone"]
    dim = (1 - 0.35 * h.shine) * alive * (1 - 0.85 * alone)
    solid = float(np.clip((14 - st["slam"]) / 8, 0, 1))  # thrown hard, it lands packed tight
    packed = here & (st["pack"] < (0.47 + 0.08 * s.storm + solid) * (1 - 0.75 * alone))
    heap = packed * (0.36 + 0.6 * st["kick"] * s.drive + 0.3 * solid)
    crust = here & (deep < 0.055) & (full > 0.03)
    heap = np.maximum(heap, crust * (0.75 + 0.25 * st["kick"]))
    # Loose spray thrown out past the surface by a snare
    spray = (deep < 0) & (deep > -1.1 * np.maximum(st["slosh"], 0)[rail]) & (st["go"] < 0.3)
    rgb += (heap * dim)[:, None] * c["heap"]
    rgb += (spray * 0.6 * dim * s.drive)[:, None] * c["bone"]

    # --- the half being emptied, and the grains just letting go ------------------------
    lying = (S > 1 - DEEP) & (st["pack"] > 0.58)
    left = lying & (st["go"] > full)
    going = lying & (np.abs(st["go"] - full - 0.02) < 0.02)
    rgb += (left * (0.55 + 0.2 * st["kick"]) * dim)[:, None] * c["stay"]
    rgb += (going * 0.9 * dim)[:, None] * c["bone"]
    where = np.minimum((A * CELLS).astype(int), CELLS - 1)
    rgb += (lines[0][rail, where] * (st["miss"][st["to"]] < 0.13) * alive * (1 - alone))[:, None] * c["bone"]

    # --- the one that's left behind --------------------------------------------------
    st["lost"].move(beats * (0.07 + 0.10 * h.level))
    if alone > 0.02:
        dot = st["lost"].light(0.20 + 0.22 * h.level)[:, 0]
        rgb += (dot * alone * alive * (0.55 + 0.45 * h.level))[:, None] * c["bone"]
    rgb *= s.light

    # --- the throws, on top of everything ------------------------------------------------
    thrown = np.maximum(lines[1], lines[2])[rail, where] * (st["miss"][st["to"]] < 0.13) * max(s.hero_light, float(slamming))
    burst = st["land"][rail]
    # A bite of light round the corner it hit, closing as it cools
    size = (0.42 if slamming else 0.24) * burst
    away = np.sqrt((1 - A) ** 2 + st["miss"][st["to"]] ** 2)
    mark = (away < size) & (burst > 0.15)
    shine = np.maximum(thrown, mark * burst * s.hero_light)[:, None]
    rgb *= 1 - np.minimum(1, shine * 1.5)
    rgb += shine * c["throw"]
