"""A dead arcade grid under a black sky. One ice-blue square is carried up from the floor like a
coffin: four bearers, one post each, and every string note lifts the next corner a notch. Where it has
been, cold sparks hang in the air. When the beat lands an orange square comes down to meet it; they
clang together, stand up and lock into a gate, half ice and half orange with a white seam. The gate
swings a quarter turn every bar. Later the squares hinge on a shared edge, then two riders race
the grid leaving walls behind them. On the big drop the gate is two gates, one inside out."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob

API = 1
SONG = {"title": "Adagio for TRON - Remixed by Teddybears", "artist": "Daft Punk/Teddybears", "bpm": 127, "seconds": 334}
SWATCHES = {"ice": "#4fc8ff", "deep": "#0a3cff", "orange": "#ff5a08", "seam": "#fff2e0"}
KNOBS = {"grid": Knob(1.0, 0, 2), "sparks": Knob(1.0, 0, 2)}
# upright faces going round: which axis they face along, and which way
FACES = ((2, 1), (0, 1), (2, -1), (0, -1))


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    q = np.abs(p)
    big = q > 0.7
    # half the strips of each truss, one on every side of it, so a bar reads as one line from anywhere
    thin = g.corner | (np.abs(q - 0.95) < 0.02).any(axis=1)
    outline = []
    for axis, sign in FACES + ((1, 1), (1, -1)):
        others = [j for j in range(3) if j != axis]
        outline.append((thin & (p[:, axis] * sign > 0.7) & (big[:, others].any(axis=1))).astype(np.float32))
    # crosshairs of the dead grid: a tick at every eighth of an edge
    free = np.abs(p).argmin(axis=1)
    along = p[np.arange(cube.n), free]
    tick = (np.abs((along * 4 + 0.5) % 1.0 - 0.5) < 0.055) & ~g.corner
    return {"hero": Hero("lead", 300, 950), "score": Score(), "at": g, "thin": thin, "outline": outline,
            "tick": tick.astype(np.float32), "high": np.full(4, -1.0), "goal": np.full(4, -1.0), "bearer": 0,
            "spark": np.zeros(cube.n, np.float32), "met": 0.0, "clang": 9.0, "gate": 0, "swing": 1.0,
            "on": False, "notes": [], "riders": [], "wait": 0.0, "hit": 0.0, "sink": 0.0}


def ride(s, f, step):
    """Two riders, an edge every two beats, never straight back. Each leg remembers when it was passed."""
    rng = f.cube.rng
    if not s["riders"]:
        s["riders"] = [[[0, 4, 0.0]], [[7, 3, 0.0]]]
    for legs in s["riders"]:
        for leg in legs:
            leg[2] += step / 2
        if legs[-1][2] >= 1:
            a, b, gone = legs[-1]
            ways = [b ^ d for d in (4, 2, 1) if b ^ d != a]
            legs.append([b, ways[int(rng.integers(2))], gone - 1])
        legs[:] = [leg for leg in legs if leg[2] < 3.6]


def render(f, rgb):
    st, c, g, k = f.state, f.colour, f.state["at"], f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["notes"].clear(), st["riders"].clear()
        st["spark"][:] = 0
        st["on"], st["met"] = False, 0.0
    ice, orange, seam, deep = c["ice"], c["orange"], c["seam"], c["deep"]

    # --- the beat landing brings the orange square down
    beat_here = s.drive > 0.6
    if s.drop or beat_here and not st["on"]:
        st["met"], st["clang"], st["on"] = 0.0 if not s.drop else 0.55, 9.0, True
    if s.drive < 0.35 and s.since > 8 and st["on"]:
        st["on"] = False
        st["high"][:], st["goal"][:] = -1, -1
    was = st["met"]
    st["met"] = min(1.0, was + step / 8) if st["on"] else 0.0
    if was < 1 <= st["met"] or s.drop:
        st["met"], st["clang"] = 1.0, 0.0
    st["clang"] += step
    st["hit"] = 1.0 if ear.beat else st["hit"] * np.exp(-step / 0.35)
    locked = st["met"] >= 1

    # --- the dead grid
    rgb += deep * (st["tick"] * (0.16 + 0.10 * ear.air) * k["grid"] * alive)[:, None]

    if not locked:
        # --- the bearers. Each note lifts the next corner; a slow haul in between
        if h.note or ear.beat and h.since > 2 * s.span:
            st["goal"][[0, 2, 1, 3][st["bearer"] % 4]] += 0.24
            st["bearer"] += 1
        if not st["on"]:
            st["goal"] += step * 0.022
            if st["goal"].min() > 0.98:  # it reached the sky: set it down again
                st["sink"] = 1.0
            if st["sink"]:
                st["goal"][:] = -1.0
                st["sink"] = float(st["high"].max() > -0.9)
        else:
            st["goal"][:] = -1 + 0.95 * st["met"]
        st["goal"] = np.clip(st["goal"], -1, min(1.0, st["goal"].min() + 0.42))
        st["high"] += (st["goal"] - st["high"]) * (1 - np.exp(-step / 0.55))
        level = st["high"][g.quarter]
        bar = (np.abs(g.y - level) < 0.115 + 0.05 * h.level).astype(np.float32)
        st["spark"] = np.maximum(st["spark"] * np.exp(-step / 5), bar * (g.grain > 0.88))
        rope = (g.y < level) * (g.y > level - 0.5) * g.post * st["thin"] * 0.16
        rgb += deep * ((rope + 0.30 * st["outline"][5] * (g.y < -0.7)) * alive)[:, None]
        rgb += ice * (st["spark"] * (1 - bar) * 0.75 * k["sparks"] * alive)[:, None]
        rgb += (ice * 1.0 + seam * (0.45 * h.shine)) * (bar * (0.65 + 0.5 * h.shine) * alive)[:, None]
        if st["on"]:
            down = 1 - 0.95 * st["met"] ** 2
            other = (np.abs(g.y - down) < 0.13).astype(np.float32)
            rgb += orange * (other * (0.75 + 0.5 * st["hit"]))[:, None]
            rgb += orange * ((g.y > down) * (g.y < down + 0.5) * g.post * st["thin"] * 0.2)[:, None]
    else:
        # --- locked. A quarter turn every bar, or every two beats when it's raging
        st["wait"] += step
        every = 4
        if ear.beat and st["wait"] > every - 0.4:
            st["wait"], st["swing"] = 0.0, 0.0
            st["gate"] += 1
        st["swing"] = min(1.0, st["swing"] + step / 0.45)
        o, n = st["outline"], st["gate"]
        turn = st["swing"]
        look = s.scene % 3 if s.drops else int(ear.beats // 32) % 2
        push = 0.55 + 0.55 * st["hit"]
        if look == 0 or s.since < 32:
            axis = FACES[n % 4][0]
            place = (g.x, g.y, g.z)[axis] * FACES[n % 4][1]
            shut = o[n % 4] * (g.y < -1.05 + 2.2 * turn)  # it draws itself upright
            old = o[(n - 1) % 4] * (1 - turn)
            jag = 0.18 * np.sign(g.x * g.z) * (1 if n % 2 else -1)
            under = g.y < jag
            rgb += ice * ((shut + old) * under * push)[:, None]
            rgb += orange * ((shut + old) * ~under * push)[:, None]
            rgb += seam * ((np.abs(g.y - jag) < 0.09) * (place > 0.7) * st["thin"] * 1.1)[:, None]
            if s.drops:  # the other gate, inside out, with its corners left open
                back = o[(n + 2) % 4] * (g.arm > 0.66) * turn
                rgb += orange * (back * under * 0.75)[:, None] + ice * (back * ~under * 0.75)[:, None]
        elif look == 1:
            # hinged: an upright ice square and a flat orange one that share an edge
            flat = 4 + (n // 2) % 2
            up = o[n % 4] * push
            lid = o[flat] * (0.45 + 0.65 * (1 - st["hit"]))
            both = (o[n % 4] > 0) & (o[flat] > 0)
            rgb += ice * (up * ~both)[:, None] + orange * (lid * ~both)[:, None]
            rgb += seam * (both * (g.arm < turn * 1.05) * 1.1)[:, None]
        else:
            ride(st, f, step)
            for legs, tone in zip(st["riders"], (ice, orange)):
                for a, b, gone in legs:
                    idx, along = f.cube.route(a, b)
                    behind = gone - along
                    wall = (behind > 0) * np.clip((2.5 - behind) * 3, 0, 1) * (0.40 + 0.40 * st["hit"])
                    rgb[idx] = np.maximum(rgb[idx], tone * wall[:, None])
                    rgb[idx] += seam * ((np.abs(behind) < 0.06) * 1.2)[:, None]
        # the clang: sparks burst away from the seam and rain off the corners
        if st["clang"] < 6:
            t = st["clang"]
            ring = (np.abs(np.abs(g.y) - 0.5 * t) < 0.10) * (g.grain > 0.45) * np.exp(-t / 2)
            rgb += seam * (ring * 1.2)[:, None]
    rgb[rgb.max(axis=1) < 0.03] = 0  # black is black
    rgb *= s.light

    # --- the strings: each note is a hard white rung, both sides of the gate, at its own height
    if h.note:
        st["notes"] = st["notes"][-3:] + [[0.0, h.pitch, st["gate"]]]
    if locked:
        for one in st["notes"]:
            one[0] += 0 if h.on and one is st["notes"][-1] else step
            glow = np.exp(-one[0] / 0.4)
            if glow > 0.04:
                axis, sign = FACES[one[2] % 4]
                near = (g.x, g.y, g.z)[axis] * sign > 0.7
                rung = near * g.post * st["thin"] * (np.abs(g.y - (1.5 * one[1] - 0.75)) < 0.17)
                rgb += seam * (rung * glow * 1.3 * s.hero_light)[:, None]
