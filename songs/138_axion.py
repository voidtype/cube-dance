"""An axion is a particle nobody has seen, so the show never draws it. It only draws what it does.

The field is a violet lattice of short dashes along a few edges. Something flies through it: a hole
opens in the dashes, they crowd up on either side, and close again behind it. That's the intro, and
the calm parts, where it circles slowly and the lattice breathes round nothing.
Each growl of the bass is a ripple: a thin hard shell let go from where the particle was at that
moment, magenta when the bass is closed and icy when it opens, so the crossing arcs show its path.
When the weight first lands one shell bursts from it, and from then on it outruns its own ripples: it bolts across and drags a sharp wake behind it, a cone
that only shows where it cuts the frame, and the growl pries the cone open.
In the chorus there are two, on collision course. Where their wakes overlap, dark matter turns
into light at last: solid pieces of a green that is kept back until then. Snares throw off a
pair of photons that run apart along one edge, pale before the chorus and green in it.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "01 - Axion (KOAN Sound remix)", "artist": "", "bpm": 140, "seconds": 201}
SWATCHES = {"field": "#5a12ff", "crest": "#ff1fb4", "ice": "#b9c8ff", "photon": "#a8ff2e"}
KNOBS = {"field": Knob(1.0, 0, 1.6), "ripples": Knob(1.0, 0.2, 1.6), "wake": Knob(1.0, 0, 1.5)}
PADS = {"ripple": Pad("fire", "crest"), "photons": Pad("fire", "photon"), "collide": Pad("hold", "photon")}

FIELDS = [(0,), (0, 6), (3, 9), (1, 4, 11), (2, 7), (5, 8, 10)]  # which edges carry the lattice


def setup(cube):
    ways = [(a, a ^ d) for a in range(8) for d in (1, 2, 4)]
    return {
        "hero": Hero("bass", 60, 420), "score": Score(), "at": Place(cube),
        "sum": cube.xyz.sum(axis=1).astype(np.float32), "ways": ways,
        "routes": [cube.route(*w) for w in ways], "corner": np.asarray(cube.corner_xyz, float),
        "path": 0, "go": 0.0, "flights": [], "ripples": [], "pairs": [],
        "full": 0.0, "wait": 9.0, "clock": 0.0, "bang": 99.0, "bang_gap": None,
        "chorus": 0.0,
        "loud": 0.0, "usual": 0.0, "most": 1e-3, "arrived": False, "big": 0.0, "long": 0.0, "solo": False,
    }


def gap(xyz, p):
    v = xyz - np.asarray(p, np.float32)
    return np.sqrt(np.einsum("ij,ij->i", v, v))


def launch(m, rng):
    """A straight shot from the middle of one side's edge, across, and out near the far corner."""
    a = rng.integers(0, 8)
    c, d = m["corner"][a], m["corner"][a ^ (4, 2, 1)[rng.integers(0, 3)]]
    start = c + (d - c) * rng.uniform(0.25, 0.75)
    end = -start * 0.8 + rng.uniform(-0.45, 0.45, 3)
    m["flights"].append({"from": start, "way": end - start, "q": -0.05})


def cone_skin(xyz, fl, spread, q):
    """Metres to the wake behind a flight whose tip has got to q."""
    way = fl["way"] / np.linalg.norm(fl["way"])
    v = xyz - (fl["from"] + fl["way"] * q).astype(np.float32)
    back = -(v @ way.astype(np.float32))
    side = np.sqrt(np.maximum(np.einsum("ij,ij->i", v, v) - back * back, 0))
    return np.where(back > 0, (side - spread * back) / float(np.hypot(1, spread)), 9.0).astype(np.float32)


def render(f, rgb):
    m, k, c, cube = f.state, f.knob, f.colour, f.cube
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, xyz, rng = s.ear, cube.xyz, cube.rng
    beats = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        for name in ("flights", "ripples", "pairs"):
            m[name].clear()
        m.update(full=0.0, bang=99.0, chorus=0.0, wait=9.0, arrived=False, big=0.0, long=0.0, usual=0.0, loud=0.0, most=1e-3)
    alive = min(1.0, 4 * f.energy)
    m["clock"] += beats * (-1 if f.reverse else 1)
    heavy = ear.drive > 0.75 and f.energy > 0.2 and s.opened >= 4
    m["full"] += (heavy - m["full"]) * (1 - np.exp(-beats / (0.7 if heavy else 3)))
    full, level = float(m["full"]), float(h.level)
    # How much weight there is next to what came before. The first real jump is an arrival.
    wave = f.audio.wave
    now = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.1 * f.energy
    m["loud"] += (now - m["loud"]) * (1 - np.exp(-beats / 1.5))
    m["usual"] += (now - m["usual"]) * (1 - np.exp(-beats / (24 if m["long"] > 24 else 4)))
    m["most"] = max(m["loud"], m["most"] * np.exp(-beats / 600), 1e-3)
    m["long"] += beats
    jump = m["long"] > 32 and m["loud"] > 1.5 * m["usual"] and heavy and not m["arrived"]
    if jump or m["long"] > 160:
        m["arrived"] = True
    goal = np.clip((m["loud"] / m["most"] - 0.62) / 0.2, 0, 1) if m["arrived"] else 0.0
    m["big"] += (goal - m["big"]) * (1 - np.exp(-beats / 1.5))
    big = float(m["big"])
    song = f.track.phrase if f.track and f.track.phrase else None
    two = bool(song and song.kind == "chorus" or not song and s.drops) and heavy or f.pad["collide"].active
    m["chorus"] += (two - m["chorus"]) * (1 - np.exp(-beats / 0.5))
    both = float(m["chorus"])

    # --- the thing itself, which is only ever a position ------------------------
    m["go"] += beats / 8
    if m["go"] >= 1:
        m["go"] %= 1.0
        m["path"] += 1
    # Calm: slides along an edge that carries the lattice, bulging in and out of it
    edges = FIELDS[(m["path"] // 4 + s.scene) % len(FIELDS)]
    e = edges[m["path"] % len(edges)]
    on = g.edge == e
    if not on.any():
        on = g.edge == 0
    lo, hi = xyz[on].min(axis=0), xyz[on].max(axis=0)
    axis = int(np.argmax(hi - lo))
    p = (lo + hi) / 2
    go = m["go"] if m["path"] % 2 else 1 - m["go"]
    p[axis] = -1.45 + 2.9 * go
    if s.drop or jump:
        m["bang"], m["solo"] = 0.0, not s.drop
        m["bang_gap"] = np.minimum(gap(xyz, p), gap(xyz, p if m["solo"] else -p))  # a drop has one from each side
    m["bang"] += beats

    # --- wakes ------------------------------------------------------------------
    m["wait"] += beats
    if full > 0.5 and (ear.beat and m["wait"] > (3.4 if big > 0.4 else 7.4) or m["wait"] > 9):
        m["wait"] = 0.0
        launch(m, rng)
    for fl in m["flights"]:
        fl["q"] += beats / 2.6
    m["flights"] = [fl for fl in m["flights"] if fl["q"] < 1.75]
    if m["flights"]:
        fl = m["flights"][-1]
        if fl["q"] < 1.1:
            p = fl["from"] + fl["way"] * fl["q"]

    # --- the lattice, shoved aside by it ------------------------------------------
    off = xyz - np.asarray(p, np.float32)
    r = np.sqrt(np.einsum("ij,ij->i", off, off))
    hole = float(0.24 + 0.16 * level + 0.10 * ear.thump)
    push = np.exp(-np.square(r / (hole * 2.2))) * hole * 1.1 / (r + 0.08)
    moved = m["sum"] - off.sum(axis=1) * push + 0.05 * m["clock"]
    dash = (moved / 0.29 % 1.0 < 0.34).astype(np.float32)
    lit = np.isin(g.edge, edges)
    near = np.exp(-np.square(r / 0.75))
    world = dash * (lit * (0.30 + 0.7 * near) * (1 - 0.55 * full) + (~lit) * near * 0.5) * (r > hole * 0.8)
    rgb += (world * alive * k["field"])[:, None] * c["field"]
    # The crowded edge of the hole glows
    lip = skin(r - hole, 0.07) * (0.35 + 0.65 * ear.thump) * (0.4 + 0.6 * lit)
    rgb += (lip * alive * 0.8)[:, None] * c["crest"]

    # --- snares: a pair of photons runs apart ---------------------------------------
    if (ear.snap and full > 0.4 and len(m["pairs"]) < 3) or f.pad["photons"].pressed:
        close = [np.linalg.norm((m["corner"][a] + m["corner"][b]) / 2 - p) for a, b in m["ways"]]
        m["pairs"].append([int(np.argsort(close)[rng.integers(0, 6)]), 0.0])
    spark = c["ice"] + (c["photon"] - c["ice"]) * np.float32(both)  # green only once they collide
    for pair in m["pairs"]:
        pair[1] += beats / 1.5
        idx, along = m["routes"][pair[0]]
        light = inside(np.abs(np.abs(along - 0.5) - 0.5 * pair[1]) - 0.035, 0.008)
        rgb[idx] += (light * (0.6 + 0.4 * both))[:, None] * spark
    m["pairs"] = [q for q in m["pairs"] if q[1] < 1.05]
    rgb *= s.light

    # --- the growl: ripples let go where it was ----------------------------------------
    if h.note and f.energy > 0.05 or f.pad["ripple"].pressed:
        m["ripples"].append({"gap": gap(xyz, p), "r": 0.1, "hue": float(h.pitch)})
        m["ripples"] = m["ripples"][-4:]
    crest = np.zeros(cube.n, np.float32)
    ice = np.zeros(cube.n, np.float32)
    for i, w in enumerate(reversed(m["ripples"])):
        w["r"] = float(w["r"] + beats * (0.75 + 0.35 * full))
        fade = float(np.clip(1.25 - w["r"] / 3.2, 0, 1))
        size = 0.05 + 0.07 * (level if i == 0 else 0.3)
        shell = skin(w["gap"] - w["r"], size) * fade
        if i == 0:  # the note still sounding throws a second, tighter ring
            shell = np.maximum(shell, 0.8 * level * skin(w["gap"] - w["r"] * 0.62, 0.05))
        crest = np.maximum(crest, shell * (1 - w["hue"]))
        ice = np.maximum(ice, shell * w["hue"])
    m["ripples"] = [w for w in m["ripples"] if w["r"] < 3.9]
    power = float(k["ripples"] * s.hero_light * alive * (1 - 0.35 * full))
    crest, ice = crest * power, ice * power

    # --- the wake, and what happens where two of them meet ------------------------------
    spread = 0.28 + 0.6 * level
    for fl in m["flights"]:
        fade = float(full * (0.4 + 0.6 * max(big, both)) * k["wake"] * s.hero_light * min(1, (1.75 - fl["q"]) / 0.4))
        d1 = cone_skin(xyz, fl, spread, fl["q"])
        crest = np.maximum(crest, skin(d1, 0.07 + 0.10 * big) * fade * (0.55 + 0.45 * level))
        if both > 0.03:
            other = {"from": -fl["from"], "way": -fl["way"] * np.array([1, -1, 1])}
            other["from"] = fl["from"] * np.array([-1, 1, -1])
            d2 = cone_skin(xyz, other, spread, fl["q"])
            ice = np.maximum(ice, skin(d2, 0.07 + 0.10 * big) * fade * both * (0.55 + 0.45 * level))
            deep = np.maximum(d1, d2)
            meet = inside(np.abs(deep + 0.17) - 0.17, 0.015) * fade * both
            crest *= 1 - meet
            ice *= 1 - meet
            rgb *= (1 - meet)[:, None]
            rgb += (meet * (0.45 + 0.55 * max(ear.thump, level)))[:, None] * c["photon"]
    rgb += crest[:, None] * c["crest"] + ice[:, None] * c["ice"]

    # --- the drop: it's caught. A great shell from either side, darkness inside,
    # and they close on each other ------------------
    if m["bang"] < 4:
        far = m["bang_gap"]
        front = 0.55 + m["bang"] * 0.85
        rgb *= np.where(far < front, 0.25 + 0.75 * min(1, m["bang"] / 4), 1.0)[:, None].astype(np.float32)
        for j, name in enumerate(("photon", "crest", "field")):
            band = inside(np.abs(far - front + 0.46 * j) - 0.15, 0.015)
            tone = c["ice" if m["solo"] and name == "photon" else name]
            rgb += (band * min(1.0, 4 - m["bang"]))[:, None] * tone
    np.clip(rgb, 0, 1, out=rgb)
