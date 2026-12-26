"""Butterflies on cut melon at closing time. Each edge of the frame is a hinge with a pair of pointed wings.

The biggest butterfly is the front face itself, hinged down its middle: the kick throws its wings open to the two
posts and they fold again. Two more hang on the front posts and answer on the snare, one then the other, and four
behind flap out of step. Every sung note sends a small pale one hopping round the front. On the drop all of them
agree for one clap, then lift off together and leave a flickering hole the shape of the frame. They come back as
pairs, as a ring that passes one wingbeat round the cube, and as shadows walking over the melon.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Butterflies", "artist": "Skrillex", "bpm": 128.0, "seconds": 195}
SWATCHES = {"apricot": "#ff8a2e", "ink": "#2412d8", "powder": "#76c4ff", "melon": "#ff2a4a", "rind": "#38e070",
            "pale": "#fff2dc"}
SMALL = 4


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    x, y, z = x / 1.3, y / 1.3, z / 1.3
    edge = 0.8  # an outer face starts here
    pairs = []

    def pair(on, q, hinge):
        """Lights, how far open the wings must be to reach each one, and which are the body."""
        i = np.flatnonzero(on)
        pairs.append((i, q[i].astype(np.float32), hinge[i]))

    level = np.abs(y) > edge
    none = np.zeros(cube.n, bool)
    slant = np.where(level, 1.1 * np.clip(1.04 - np.abs(y), 0, 0.3), 0)  # inner strips stop short, so wings are pointed
    # One lying on a whole face, hinged down the middle: the upper wing is long, the lower one short
    for face, u in ((z > edge, x), (z < -edge, x), (x < -edge, z), (x > edge, z)):
        reach = np.abs(u) * np.where(y > 0, 0.70, 0.90)
        side = (np.abs(u) > edge) & ~level
        reach = np.where(side, np.where(y > 0, 0.70 + 0.40 * (1 - y), 0.90 + 0.35 * (1 + y)), reach)
        pair(face, reach + slant, none)
    # One on each post, with a wing along each side of the cube
    for px, pz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        post = (x * px > edge) & (z * pz > edge)
        along = np.where(z * pz > edge, 1 - x * px, 1 - z * pz) / 2
        on = (post | level & ((z * pz > edge) | (x * px > edge)))
        pair(on, np.where(post, 0.02, along * np.where(y > 0, 1.0, 1.5) + slant), post & ~level)
    front = np.flatnonzero(z > edge)
    fx, fy = x[front], y[front]
    ring = np.where(np.abs(fx) > np.abs(fy), np.where(fx > 0, 2 - fy, 6 + fy), np.where(fy > 0, fx, 4 - fx)) % 8
    return {"hero": Hero("voice", 320, 1200), "score": Score(), "at": Place(cube), "pairs": pairs, "y": y,
            "front": front, "ring": ring.astype(np.float32), "seed": cube.rng.random(cube.n).astype(np.float32),
            "wide": np.zeros(8), "clock": 0.0, "turn": 0, "big": 0.0,
            "spot": np.array([0.0, 2.0, 4.0, 6.0]), "goal": np.array([0.0, 2.0, 4.0, 6.0]), "life": np.zeros(SMALL), "next": 0}


def wings(rgb, pair, wide, main, tip, power, body=0.0):
    """Hard-sided wings with a coloured margin, open by ``wide`` from 0 to about 1.3."""
    if power < 0.01 or wide < 0.03:
        return
    i, q, hinge = pair
    lit = np.clip((wide - q) / 0.025, 0, 1)
    back = wide - q
    lit *= np.where(hinge, body, 1.0) * power * ((back < 0.10) | (back > 0.24))  # a black vein before the margin
    paint = np.where((back < 0.17)[:, None], tip, main) * lit.astype(np.float32)[:, None]
    rgb[i] = np.maximum(rgb[i] * (1 - 0.8 * np.minimum(lit, 1))[:, None], paint)  # on top, never mixed to white


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["life"][:] = 0
    alive = min(1.0, 3 * f.energy)
    live = max(s.drive, 0.55 * min(1.0, 1.4 * ear.rumble))
    st["clock"] += beats
    clock, wide = st["clock"], st["wide"]
    storm = s.storm > 0.6
    scene = (s.scene + max(0, s.drops - 1)) % 4 if storm else -1

    # Wings fold by themselves over about a beat, and slowly flap when there's nothing to push them
    wide *= np.exp(-beats / 0.6)
    if ear.kick or ear.beat and live > 0.4:
        st["big"] += 1
        # Long wings on one beat, short ones on the next, so the posts have room to answer
        wide[0] = 1.25 if st["big"] % 2 else 0.62
        if scene == 1:
            wide[1:4] = 0
        elif storm:
            wide[1] = 1.3
    if ear.snap:
        st["turn"] ^= 1
        wide[4 + st["turn"]] = 0.75
        wide[6 + st["turn"]] = 0.75
        if storm:
            wide[2 + st["turn"]] = 1.3
    rest = 0.5 - 0.5 * np.cos(np.pi * (clock * np.array([.5, .35, .4, .45, .3, .42, .33, .38]) + np.arange(8) * 0.37))
    lazy = rest * (0.80 - 0.45 * live)
    fold = np.clip((s.togo - 0.5) / 12, 0.08, 1) if s.since > 8 else 1.0  # they shut before the drop
    now = np.maximum(wide * (0.55 + 0.45 * live), lazy) * fold
    tones = (c["apricot"], c["powder"], c["ink"])

    power = alive * (0.5 + 0.5 * live)
    if scene == 1:
        # One wingbeat handed round the cube, always coming from the front
        for k, j in enumerate((4, 5, 6, 7)):
            step = (clock / 2 - k / 4) % 1.0
            flap = 1.1 * np.clip(1 - step / 0.55, 0, 1) ** 0.7
            wings(rgb, st["pairs"][j], flap, tones[k % 2], c["ink"], power, 0.8)
        wings(rgb, st["pairs"][0], now[0], c["melon"], c["powder"], power)
    elif scene == 3:
        # The melon, cut: red flesh, black pips and a green rind, with shadow wings walking over it
        front, up = st["front"], st["y"][st["front"]]
        shade = np.ones(len(rgb), np.float32)
        i, q, _ = st["pairs"][0]
        shade[i] = np.clip((q - now[0]) / 0.025, 0, 1)
        pips = (st["ring"] * 3 + 0.25 * clock) % 1.0 > 0.22
        flesh = shade[front] * pips * power * (0.65 + 0.35 * ear.thump)
        rgb[front] += flesh[:, None] * np.where((up < -0.8)[:, None], c["rind"], c["melon"])
        for j in (4, 5):
            wings(rgb, st["pairs"][j], now[j], c["powder"], c["pale"], power, 0.6)
        for j in (2, 3):
            wings(rgb, st["pairs"][j], now[j], c["melon"], c["rind"], 0.7 * power)
    else:
        wings(rgb, st["pairs"][0], now[0], c["apricot"], c["melon"] if storm else c["powder"], power)
        if live > 0.3 or s.calm > 4:
            for j in (4, 5):
                wings(rgb, st["pairs"][j], now[j], c["ink"], c["powder"], 0.9 * power, 0.7)
        if storm or s.drops:
            order = (1, 2, 3) if scene != 2 else (2, 3, 6, 7)
            for j in order:
                wings(rgb, st["pairs"][j], now[j], tones[(j + 1) % 3], c["melon"], 0.6 * power, 0.5)

    # The drop: one clap all together, then they lift off and the frame flickers where they were
    if s.since < 5:
        t = s.since
        if t < 1.2:
            rgb *= 0.15
            for j in (0, 1, 2, 3):
                wings(rgb, st["pairs"][j], 1.45 * min(1.0, 0.75 + 4 * t), c["apricot"] if j < 2 else c["powder"], c["pale"], 1.0)
        else:
            rise = -1.05 + 1.5 * (t - 1.2)
            y = st["y"]
            over = np.clip((y - rise) / 0.03, 0, 1)
            lip = np.clip(1 - np.abs(y - rise - 0.12) / 0.14, 0, 1)
            hole = (st["seed"] + 0.45 * t) % 1.0 > 0.62
            left = np.clip((5 - t) / 0.8, 0, 1)
            gone = (1 - over) * left
            rgb *= 1 - gone[:, None]
            rgb += (gone * hole * 0.55)[:, None] * c["ink"]
            rgb += (over * left * 0.6)[:, None] * c["apricot"] + (lip * left)[:, None] * c["pale"]
    rgb *= s.light

    # The voice: each note sends a small one hopping round the front
    life = st["life"]
    life *= np.exp(-beats / 0.9)
    if h.note:
        k = st["next"] = (st["next"] + 1) % SMALL
        st["goal"][k] += (1.0 + 1.2 * h.pitch) * (1 if k % 2 else -1)
        life[k] = 1.0
    st["spot"] += (st["goal"] - st["spot"]) * (1 - np.exp(-beats / 0.22))
    if life.max() > 0.05 and s.hero_light > 0.02:
        pale = np.zeros(len(st["front"]), np.float32)
        for k in range(SMALL):
            if life[k] > 0.05:
                gap = np.abs((st["ring"] - st["spot"][k] + 4) % 8 - 4)
                flap = 0.14 + 0.34 * abs(np.cos(np.pi * (clock * 1.0 + k * 0.3)))
                pale = np.maximum(pale, np.clip((flap - gap) / 0.03, 0, 1) * (gap > 0.05) * min(1.0, 1.5 * life[k]))
        pale = (pale * s.hero_light * alive).astype(np.float32)
        rgb[st["front"]] *= 1 - 0.85 * pale[:, None]
        rgb[st["front"]] += pale[:, None] * c["pale"]
