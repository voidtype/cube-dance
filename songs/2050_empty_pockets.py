"""The metal detector at the airport. A grey archway stands on two opposite posts and eight drab
dots shuffle round the floor square, one step a beat, each earning a dull green blink as it goes
under. One of them is apricot. It sets the whole arch off every time, though its pockets are empty.

What the voice does: the apricot dot swells along its rail with every word, and each word rings out
through the arch from wherever the dot is. In the breakdown the line stops and a green wand is
passed up and down the post beside it. At the drop the arch gives up being an arch: it is a flat
gate cut through the cube that always has the apricot dot in it, so it swings, tips and leans after
the dot. Later a second gate comes from the other side, and the dot is always where the two cross.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "Something About You", "artist": "DJ Icey", "bpm": 128.0, "seconds": 218}
SWATCHES = {"steel": "#4a6c9c", "drab": "#6b5f52", "pass": "#1f9a4a", "apricot": "#ff8a3c", "hot": "#ffd2a0"}

FLOOR = np.array([[-1.3, -1.3, -1.3], [-1.3, -1.3, 1.3], [1.3, -1.3, 1.3], [1.3, -1.3, -1.3]], np.float32)
UPRIGHT = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)   # the arch stands on posts 1 and 3 of the floor


def on_floor(u):
    k = int(np.floor(u)) % 4
    return FLOOR[k] + (FLOOR[(k + 1) % 4] - FLOOR[k]) * (u - np.floor(u))


def unit(v):
    return v / max(1e-6, float(np.sqrt((v * v).sum())))


def setup(cube):
    at = Place(cube)
    xyz = np.asarray(cube.xyz, np.float32)
    feet = [np.hypot(xyz[:, 0] - FLOOR[k, 0], xyz[:, 2] - FLOOR[k, 2]) for k in (1, 3)]
    # the lintel only hints at itself: two stubs reaching in from the tops of the posts
    leg = [(d < 0.62) & ((d < 0.6) & at.post | (xyz[:, 1] > 1.0)) for d in feet]
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "at": at, "xyz": xyz, "leg": leg,
            "floor": np.flatnonzero(xyz[:, 1] < -1.0), "walk": 0.0, "goal": 0.0, "blink": [0.0, 0.0], "alarm": [9.0, 9.0],
            "free": Walkers(cube, 1), "crowd": Walkers(cube, 5), "owed": 0.0, "loose": 0.0, "dot": FLOOR[0].copy(),
            "n1": UPRIGHT.copy(), "n2": np.array([1.0, 0.0, -1.0]) / np.sqrt(2), "rings": [], "wide": 0.0,
            "thump": 0.0, "wand": 0.0}


def gate(xyz, n, half):
    """The two hard faces of the gate, and what is between them."""
    d = np.abs(xyz @ n.astype(np.float32))
    return np.clip((0.075 - np.abs(d - half)) * 60, 0, 1), np.clip((half - d) * 40, 0, 1)


def add(rgb, tint, amount, where=None):
    """Add light only where there is some: most of the cube is dark."""
    lit = np.flatnonzero(amount > 0.004)
    at = lit if where is None else where[lit]
    rgb[at] += tint * amount[lit].astype(np.float32)[:, None]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, at, xyz = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["rings"].clear()
        st["alarm"] = [9.0, 9.0]
        st["loose"] = 0.0
    alive = min(1.0, 3 * f.energy)
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.35)
    calm = s.drive < 0.5
    want = s.storm > 0.72 and not calm
    st["loose"] += (want - st["loose"]) * (1 - np.exp(-beats / (0.25 if want else 1.0)))
    loose = st["loose"]
    st["wide"] = 1.0 if s.drop else st["wide"] * np.exp(-beats / 1.1)

    # --- the queue: one shuffle a beat, and a stop at the foot of the arch -------------------
    if ear.beat and not calm:
        st["goal"] += 0.25
        st["owed"] += 0.5
        for k in range(8):
            u = (st["goal"] + 0.5 * k) % 4
            for j, foot in enumerate((1.0, 3.0)):
                if abs(u - foot) < 0.01:
                    st["blink"][j] = 1.0
                    if k == 0:
                        st["alarm"][j] = 0.0
    st["walk"] += (st["goal"] - st["walk"]) * (1 - np.exp(-beats / 0.12))
    if st["goal"] > 400:
        st["goal"] -= 400
        st["walk"] -= 400
    st["blink"] = [b * np.exp(-beats / 0.3) for b in st["blink"]]
    st["alarm"] = [a + beats for a in st["alarm"]]

    # --- the apricot dot: in the line, or off wherever it likes ------------------------------
    go = st["owed"] * (1 - np.exp(-beats / 0.16))
    st["owed"] = min(1.0, st["owed"] - go)
    st["free"].move(go)
    target = st["free"].at[0] if want else on_floor(st["walk"])
    st["dot"] += (target - st["dot"]) * (1 - np.exp(-beats / (0.10 if loose > 0.9 or loose < 0.1 else 0.5)))
    dot = st["dot"].astype(np.float32)
    gap = np.sqrt(np.square(xyz - dot).sum(axis=1))

    # --- the arch --------------------------------------------------------------------------------
    if loose < 0.95:
        still = (1 - loose) * alive
        for j, leg in enumerate(st["leg"]):
            fill = np.clip((st["alarm"][j] * 2.4 - at.up) * 25, 0, 1) * np.clip(2.6 - st["alarm"][j], 0, 1)
            scan = np.clip(1 - np.abs(at.up - (1 - st["blink"][j]) * 1.1) / 0.07, 0, 1) * (st["blink"][j] > 0.03)
            add(rgb, c["steel"], (leg * (0.34 + 0.14 * st["thump"]) * still * (1 - fill)))
            add(rgb, c["pass"], (leg * (scan * 0.9 + 0.22 * st["blink"][j]) * (1 - fill) * still))
            add(rgb, c["apricot"], (leg * fill * still * (0.85 + 0.15 * np.cos(np.pi * st["alarm"][j]))))
    # it can only turn as fast as a heavy thing would, so it is always a little behind
    p = unit(dot.astype(np.float64))
    for name, slow in (("n1", 0.22), ("n2", 0.45)):
        n = st[name]
        to = unit(n - p * float(n @ p))
        home = UPRIGHT if name == "n1" else np.array([1.0, 0.0, -1.0]) / np.sqrt(2)
        st[name] = unit(n + ((to if want else home) - n) * (1 - np.exp(-beats / slow)))
    for ring in st["rings"]:
        ring[0] += beats
    st["rings"] = [r for r in st["rings"] if r[0] < 2.0]
    if h.note and len(st["rings"]) < 5:
        st["rings"].append([0.0, dot.copy()])
    two = s.drops % 2 == 0 or s.scene % 2 == 1
    if loose > 0.02:
        half = 0.34 + 0.40 * st["wide"]
        for name, tint, on in (("n1", c["steel"], 1.0), ("n2", c["pass"], float(two))):
            if on:
                face, within = gate(xyz, st[name], half if name == "n1" else 0.24)
                body = face * (0.75 + 0.25 * st["thump"]) + within * (0.26 + 0.40 * st["thump"])
                add(rgb, tint, (body * loose * alive * (1 - st["wide"])))
                cut = np.flatnonzero(np.maximum(face, within) > 0.01)
                part, ringing = xyz[cut], np.full(len(cut), st["wide"], np.float32)
                for age, start in st["rings"]:
                    far = np.sqrt(np.square(part - start).sum(axis=1))
                    ringing = np.maximum(ringing, np.clip((0.26 - np.abs(far - 2.6 * age)) * 12, 0, 1) * (1 - age / 2))
                add(rgb, c["apricot"], (ringing * loose * alive * 1.1).astype(np.float32), cut)

    # --- the others: in line, or running for it -----------------------------------------------------
    st["crowd"].move(go * 0.5 * (0.6 + 0.4 * np.arange(5) / 4))
    if loose < 0.98:
        low = st["floor"]
        part = xyz[low]
        near = np.full(len(part), 9.0, np.float32)
        for k in range(1, 8):
            near = np.minimum(near, np.square(part - on_floor(st["walk"] + 0.5 * k)).sum(axis=1))
        add(rgb, c["drab"], (np.clip((0.15 - np.sqrt(near)) * 40, 0, 1) * 0.8 * alive * (1 - loose)), low)
    if loose > 0.02:
        add(rgb, c["drab"], (st["crowd"].light(0.10).max(axis=1) * 0.75 * loose * alive))

    # --- the wand -------------------------------------------------------------------------------------
    if calm and alive > 0.02:
        st["wand"] += beats / 8
        high = -1.3 + 2.6 * (0.5 - 0.5 * np.cos(2 * np.pi * st["wand"]))
        column = np.hypot(xyz[:, 0] - dot[0], xyz[:, 2] - dot[2])
        close = np.clip((1.45 - column) * 6, 0, 1) * at.post
        bar = np.clip((0.11 - np.abs(xyz[:, 1] - high)) * 40, 0, 1)
        halo = np.clip(0.45 - np.abs(xyz[:, 1] - high), 0, 1) * 0.5
        add(rgb, c["pass"], (close * (bar + halo) * alive * min(1.0, s.calm / 4)))
    rgb *= s.light

    # --- the one with the empty pockets, last and brightest -----------------------------------------
    size = 0.17 + 0.32 * h.level * h.shine + 0.05 * st["thump"]
    core = np.clip((size - gap) * 25, 0, 1)
    rgb *= (1 - 0.9 * core)[:, None]
    middle = np.clip((0.13 - gap) * 25, 0, 1)[:, None]
    rgb += (c["apricot"] * (1 - middle) + c["hot"] * middle) * (core * alive * s.hero_light)[:, None]
