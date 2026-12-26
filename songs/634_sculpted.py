"""A marble block with someone inside. The frame starts as cold, pale stone, veined, lit from one side like a studio at
dusk. Each piano tap is the chisel: a spark, a jagged piece gone from the corners inward, and a grey flake dropping down
the nearest post. In the gaps you see what was always in there: warm cream folds of cloth, soft on one side and cut
sharp on the other.
On the drop a white crack opens through the middle, the last two slabs slide apart, and the finished figure turns once,
slowly, and holds. Then it turns a quarter on its plinth at every bar while the piano runs gleams along the folds.
When the chorus is over a new block rises from the floor. The next figure has more folds, turns the other way and wears
terracotta in its shadows.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Sculpted", "artist": "Haywyre", "bpm": 83, "seconds": 242}
SWATCHES = {"stone": "#8fa6c8", "spark": "#f2f7ff", "flake": "#6f7a88", "cream": "#ffbe78", "umber": "#a83a12", "clay": "#d0281e"}
KNOBS = {"stone": Knob(1.0, 0, 1.6), "piano": Knob(1.0, 0, 1.4)}
PADS = {"chisel": Pad("fire", "spark")}
CELLS, TAU = 120, 2 * np.pi


def setup(cube):
    rng, xyz = cube.rng, cube.xyz.astype(np.float32)
    seeds = xyz[rng.choice(cube.n, CELLS, replace=False)]
    gaps = np.stack([np.square(xyz - p).sum(axis=1) for p in seeds], 1)
    cell = gaps.argmin(axis=1)
    two = np.sqrt(np.partition(gaps, 1, axis=1)[:, :2])
    reach = np.linalg.norm(seeds[:, None] - cube.corner_xyz[None], axis=2).min(axis=1)
    order = np.argsort(reach + 0.35 * rng.random(CELLS))
    x, y, z = (xyz / 1.3).T
    lamp = np.clip(0.42 + 0.42 * x + 0.30 * z + 0.12 * y, 0, 1) ** 2.6  # one window, high on one side
    vein = np.abs(np.sin(5.1 * x + 3.7 * y - 4.3 * z + 1.5 * np.sin(3 * y + 2 * z)))
    posts = np.abs(xyz[:, [0, 2]]).min(axis=1) > 1.0
    return {"hero": Hero("stab", 320, 2000), "score": Score(), "cell": cell, "seeds": seeds, "order": order,
            "seam": (two[:, 1] - two[:, 0]) < 0.02, "lamp": lamp * (0.35 + 0.65 * np.clip(vein * 6, 0, 1)) * 1.25,
            "x": x, "y": y, "z": z, "angle": np.arctan2(z, x).astype(np.float32), "posts": [np.flatnonzero(posts & (x * a > 0) & (z * b > 0)) for a in (-1, 1) for b in (-1, 1)],
            "cut": (0.8 * x + 0.6 * z) / 1.4, "gone": np.zeros(CELLS, np.float32), "chips": 0, "wait": 0.0, "flakes": [], "tap": np.zeros(CELLS, np.float32),
            "turn": 0.6, "goal": 0.6, "grown": 1.3, "carving": True, "gleams": [], "swell": 0.0}


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, y = s.ear, st["y"]
    alive, tick = min(1.0, 3 * f.energy), 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["flakes"].clear(), st["gleams"].clear()
        st["gone"][:], st["tap"][:] = 0, 0
        st.update(chips=0, grown=1.3, carving=True)
    way = -1 if s.drops % 2 == 0 and s.drops else 1
    if s.drop:
        st.update(carving=False, goal=st["turn"] + way * TAU)
        st["gleams"].clear()
    elif not st["carving"] and s.since > 24 and s.storm < 0.6:
        st.update(carving=True, chips=0, grown=-1.3)  # a new block
        st["gone"][:] = 0
    carving = st["carving"]
    st["wait"] -= tick
    st["tap"] *= np.exp(-tick / 0.22)

    # --- the chisel ----------------------------------------------------------------------------
    if (h.note or f.pad["chisel"].pressed) and carving and st["wait"] < 0 and st["grown"] > 0.9:
        st["wait"] = 0.22
        n = st["chips"]
        one = st["order"][n % CELLS if n < 0.72 * CELLS else int(f.cube.rng.integers(CELLS))]
        st["gone"][one], st["tap"][one] = 1.0, 1.0
        st["chips"] = n + 1
        st["flakes"] = st["flakes"][-6:] + [[0.0, st["seeds"][one].copy()]]
    elif h.note and not carving:
        st["gleams"] = st["gleams"][-3:] + [[0.0, TAU * (0.12 + 0.9 * h.pitch) + 2.4 * len(st["gleams"])]]

    # --- the figure: folds of cloth -------------------------------------------------------------
    if carving:
        st["turn"] += way * tick * 0.10 * (0.3 + s.drive)
    else:
        if s.since > 9 and ear.beat and ear.beats % 4 == 0:
            st["goal"] += way * TAU / 8
        st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-tick / (2.6 if s.since < 9 else 0.45)))
    a = st["angle"] + st["turn"]
    many = 1.15 if s.drops % 2 else 1.75
    st["swell"] += (ear.rumble - st["swell"]) * (1 - np.exp(-tick / 0.3))
    fold = many * (0.5 * y + 0.24 * np.sin(2 * a) + (0.10 + 0.05 * st["swell"]) * np.sin(3 * a + 1.1 + 1.5 * y)) + 0.35
    if int(s.scene) % 2 and not carving:
        fold = fold + 0.30 * np.sin(a)  # leans over to one hip
    deep = fold % 1.0
    lit = np.clip(1 - (1.75 if carving else 1.3) * deep, 0, 1) ** 1.7 * np.clip(deep / 0.02, 0, 1)
    shadow = c["clay"] if way < 0 else c["umber"]
    skin = shadow + (c["cream"] - shadow) * np.clip(lit * 1.3, 0, 1)[:, None]
    force = (0.38 + 0.30 * s.drive + 0.25 * ear.thump * s.drive) if carving else 0.90 + 0.35 * ear.thump
    figure = lit * force * (1 - 0.25 * h.shine * (not carving))

    # --- the stone ---------------------------------------------------------------------------------
    cell = st["cell"]
    if carving:
        st["grown"] = min(1.3, st["grown"] + tick * 0.33)
        there = (1 - st["gone"][cell]) * (y < st["grown"])
        rgb += skin * (figure * st["gone"][cell] * (y < st["grown"]))[:, None]
        if st["grown"] < 1.1:
            rgb += c["spark"] * (np.clip(1.5 - np.abs(y - st["grown"]) / 0.03, 0, 1) * 0.6)[:, None]
    else:
        # the last slabs slide apart from a crack through the middle
        front = 1.25 * np.clip(s.since / 1.6, 0, 1) ** 1.4 + 0.02
        gap = np.abs(st["cut"]) - front
        there = (gap > 0) * (1 - st["gone"][cell]) * (s.since < 2)
        rgb += skin * (figure * (gap < 0))[:, None]
        if s.since < 2:
            rgb += c["spark"] * (np.clip(1.5 - np.abs(gap) / 0.035, 0, 1) * 1.1)[:, None]
    stone = there * st["lamp"] * (1 - 0.7 * st["seam"]) * (0.34 + 0.12 * ear.thump * s.drive)
    rgb += c["stone"] * (stone * k["stone"])[:, None]
    rgb *= alive * s.light

    # --- the piano, last -----------------------------------------------------------------------------
    piano = k["piano"] * alive * s.hero_light
    hit = st["tap"][cell]
    if hit.any():
        rgb += c["spark"] * (hit * 1.2 * piano)[:, None]
    for flake in st["flakes"]:
        flake[0] += tick
        t, p = flake[0], flake[1]
        drop = p[1] - 0.9 * t - 1.6 * t * t
        near = st["posts"][2 * (p[0] > 0) + (p[2] > 0)]
        speck = np.clip((0.06 - np.abs(1.3 * y[near] - drop)) / 0.015, 0, 1) * 0.9 * piano
        rgb[near] += (c["flake"] + (c["spark"] - c["flake"]) * np.exp(-t / 0.3)) * speck[:, None]
    st["flakes"] = [w for w in st["flakes"] if w[0] < 1.3]
    crest = np.clip((0.07 - deep) / 0.02, 0, 1) * 0.6 + lit
    for g in st["gleams"]:  # a gleam starts where the note is and runs both ways along the fold's edge
        g[0] += tick
        turn = np.abs((a - g[1] + np.pi) % TAU - np.pi)
        run = np.clip((0.30 - np.abs(turn - 1.9 * g[0])) / 0.05, 0, 1) * np.exp(-g[0] / 0.8)
        rgb += c["spark"] * (crest * run * 1.3 * piano)[:, None]
    st["gleams"] = [g for g in st["gleams"] if g[0] < 1.8]
    f.light("chisel", c["spark"], 0.2 + 0.8 * min(1.0, float(st["tap"].max())))
