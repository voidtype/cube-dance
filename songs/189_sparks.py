"""A sparkler in slow motion. One burning tip draws a single line in the dark, and yellow stars drift
off it, slide along the frame, fall down the posts and gutter out on the floor.

The line: it cools as a long exposure does, pale gold, yellow, ember, then a thin blue afterimage.
The voice: each syllable makes the tip flare and lets go of stars, with a dandelion of loose dots
opening round it. The verses have one edge, then a bent line. The breaks put the sparkler down, and a
dotted globe turns in the dark like the lamp on the record's sleeve. Before a chorus everything goes
out but the tip. Then the match catches: half a zigzag burns white at once and the fuse eats the rest.
The first chorus is that line alone. The next has two sparklers, one throwing a ball of light whose skin
cuts the frame in ember. Then both throw one, the stars fall upwards, and the line burns blue where the
balls overlap. In the last the lamp comes back and turns behind them.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sparks", "artist": "Coldplay", "bpm": 183.58, "seconds": 227}
SWATCHES = {"tip": "#fff2c0", "gold": "#ffc21a", "ember": "#e04a00", "after": "#0c1c78"}
KNOBS = {"stars": Knob(1.0, 0, 1.5), "pace": Knob(1.0, 0.3, 2.0)}
PADS = {"strike": Pad("fire", "gold")}
CELLS, STARS = 160, 110
# Corners are numbered x4 y2 z1, so 2, 3, 6 and 7 are the top
VERSES = ([3, 7], [6, 7, 5, 7], [1, 3, 2, 3], [5, 7, 3, 7], [4, 6, 7, 6])
ZIGZAGS = ([2, 3, 1, 5, 4, 6], [3, 7, 6, 4, 0, 1], [2, 3, 1, 0, 4, 5, 7, 6], [7, 6, 2, 0, 1, 5])


def setup(cube):
    # Draw on twelve lines of cells, then lay those on the lights
    edges = [(a, a | bit) for bit in (4, 2, 1) for a in range(8) if not a & bit]
    number = np.zeros((8, 8), int)
    corner = np.asarray(cube.corner_xyz)
    u = (np.arange(CELLS) + 0.5) / CELLS
    where, lay = np.zeros((12, CELLS, 3), np.float32), []
    for e, (a, b) in enumerate(edges):
        number[a, b] = number[b, a] = e
        where[e] = corner[a] + (corner[b] - corner[a]) * u[:, None]
        idx, along = cube.route(a, b)
        lay.append((np.array(idx), np.minimum((along * CELLS).astype(int), CELLS - 1)))
    dots = np.repeat(cube.rng.random((12, CELLS // 4)), 4, axis=1)
    dots[:, ::4] = 0  # a gap between one dot and the next
    return {"hero": Hero("voice", 250, 900), "score": Score(fade=False), "edges": np.array(edges),
            "number": number, "u": u, "where": where, "lay": lay, "dots": dots,
            "age": np.full((12, CELLS), 99.0), "path": VERSES[0], "tips": [0.0], "key": None,
            "e": np.zeros(STARS, int), "p": np.zeros(STARS), "v": np.zeros(STARS),
            "old": np.full(STARS, 99.0), "life": np.ones(STARS), "next": 0,
            "puffs": [], "flare": 0.0, "heard": 0.0, "globe": 0.0, "turn": 0.0, "strike": 99.0, "shed": 0.0,
            "hush": 0.0, "dim": 1.0, "lamp": 0.0}


def tip_at(g, tip):
    """Edge, place along it and direction of a tip that has gone this far round its path."""
    path = g["path"]
    i = int(tip) % len(path)
    a, b = path[i], path[(i + 1) % len(path)]
    part = tip % 1.0
    return g["number"][a, b], part if b > a else 1 - part, 1 if b > a else -1


def let_go(g, rng, e, p, count):
    at = (g["next"] + np.arange(count)) % STARS
    g["next"] = (g["next"] + count) % STARS
    g["e"][at], g["p"][at], g["old"][at] = e, p, 0.0
    g["v"][at] = rng.uniform(0.03, 0.17, count) * rng.choice([-1, 1], count)
    g["life"][at] = rng.uniform(8, 18, count)


def drift(g, rng, beats, rise):
    """Along a rail to its end, down the post, then a little way over the floor."""
    e, p, v = g["e"], g["p"], g["v"]
    g["old"] += beats
    post = (e >= 4) & (e < 8)
    v[post] += ((0.20 if rise else -0.20) - v[post]) * (1 - np.exp(-beats / 3))
    p += v * beats
    for i in np.flatnonzero(((p < 0) | (p > 1)) & (g["old"] < g["life"])):
        high = p[i] > 1
        c = int(g["edges"][e[i], int(high)])
        if not post[i] and bool(c & 2) != rise:
            e[i], v[i] = g["number"][c, c ^ 2], 0.03 if rise else -0.03
            p[i] = 0.0 if rise else 1.0
        else:  # on the floor, or a rail that's already as far as it falls
            to = c ^ int(rng.choice([4, 1]))
            e[i], v[i] = g["number"][c, to], 0.05 if to > c else -0.05
            p[i] = 0.0 if to > c else 1.0
            g["old"][i] = max(g["old"][i], g["life"][i] - 5)


def render(f, rgb):
    g, c, rng = f.state, f.colour, f.cube.rng
    h = g["hero"]
    s = g["score"].follow(f, h)
    if f.discontinuity:
        g["age"][:], g["old"][:] = 99.0, 99.0
        g["puffs"].clear()
        g.update(heard=0.0, strike=99.0, globe=0.0, key=None, hush=0.0, dim=1.0)
    beats = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    g["heard"] += beats * (alive > 0.3)
    kind = f.track.phrase.kind if f.track and f.track.phrase else None
    chorus = kind == "chorus" if kind else s.storm > 0.6
    rest = (kind in ("bridge", "down", "breakdown") if kind else s.calm > 16) and g["heard"] > 24

    # Which line is being drawn. A new one is lit where it starts.
    turn = max(0, s.drops - 1)
    key = ("z", min(3, turn)) if chorus else ("v", int(g["heard"] // 48) % len(VERSES))
    if key != g["key"]:
        g["key"], g["path"] = key, (ZIGZAGS if chorus else VERSES)[key[1]]
        n = len(g["path"])
        g["tips"] = [0.0, n / 2] if chorus and key[1] else [0.0]
    rise = chorus and key[1] >= 2
    struck = s.drop or f.pad["strike"].pressed
    if struck:
        g["strike"], g["hush"], g["dim"] = 0.0, 0.0, 1.0
        g["age"][:], g["old"][:] = 99.0, 99.0  # the old line is gone the moment the new one catches
        g["puffs"].clear()
    was, g["strike"] = g["strike"], g["strike"] + beats

    # The last three beats before a chorus: everything goes out but the tip
    g["hush"] = 1.0 if s.togo < 3 and s.since > 20 else max(0.0, g["hush"] - beats)
    g["dim"] += ((0.04 if g["hush"] > 0 else 1.0) - g["dim"]) * (1 - np.exp(-beats / 0.25))

    # The hand leans into the first of every beat, never in a hurry
    step = beats * (0.13 + 0.12 * s.ear.thump + 0.10 * chorus) * f.knob["pace"] * (1 - 0.75 * g["globe"])
    age, u = g["age"], g["u"]
    age += beats
    g["flare"] = 1.0 if h.note else g["flare"] * np.exp(-beats / 1.6)
    g["shed"] += beats * alive * (0.35 + 0.5 * chorus) * (1 - g["globe"])
    if h.note:
        g["shed"] += 5 + 3 * chorus
    hot = np.zeros((12, CELLS))
    for i, tip in enumerate(g["tips"]):
        new = tip + way * step
        e, p, _ = tip_at(g, new)
        old_e, old_p, _ = tip_at(g, tip)
        lo, hi = (min(p, old_p), max(p, old_p)) if e == old_e else (p, p)
        age[e, (u > lo - 0.008) & (u < hi + 0.008)] = 0.0
        g["tips"][i] = new % len(g["path"])
        size = 0.035 + 0.035 * h.level * h.shine + 0.045 * g["flare"]
        hot[e] = np.maximum(hot[e], np.clip(1.6 - np.abs(u - p) / size, 0, 1))
        if h.note and i == int(s.ear.beats) % len(g["tips"]):
            g["puffs"] = g["puffs"][-3:] + [[0.0, g["where"][e, min(CELLS - 1, int(p * CELLS))].copy(), rng.random()]]
        if g["shed"] >= 1:
            count = min(12, int(g["shed"]))
            let_go(g, rng, e, p, count)
            g["shed"] -= count
    # Struck: over half the zigzag burns white at once, hard ended, and the fuse eats the rest in four beats
    if was < 4:
        n = len(g["path"])
        half = n / 2 / len(g["tips"])
        reach, before = (half * (0.6 + 0.4 * max(0.0, t - 1) / 3) for t in (g["strike"], was))
        for k in range(n):
            a, b = g["path"][k], g["path"][(k + 1) % n]
            e = g["number"][a, b]
            along = k + (u if b > a else 1 - u)
            away = np.min([np.abs((along - t + n / 2) % n - n / 2) for t in g["tips"]], axis=0)
            front = (away <= reach) & ((away >= before - 0.02) | (was < 1.5))
            age[e, front] = 0.0
            hot[e] = np.maximum(hot[e], (away <= reach) & ((away > reach - 0.12) | (was < 1.5)))
            if front.any() and g["strike"] > 1.5:
                let_go(g, rng, e, float(u[front].mean()), 2)

    # The line cools
    cool = 6.0 + 3.0 * chorus
    x = age / cool
    marks = [0, 0.12, 0.5, 0.95, 1.15, 1.9]
    tones = np.array([c["tip"], c["gold"], c["gold"] * 0.55, c["ember"] * 0.30, c["after"] * 0.55, c["after"] * 0])
    line = np.stack([np.interp(x, marks, tones[:, k]) for k in range(3)], 2)
    tex = line * ((0.85 - 0.30 * h.shine) * alive)

    # From the second chorus a sparkler throws a ball of light, wider on each syllable. Only its skin
    # shows, where the frame cuts it. With two of them, the line burns blue inside both.
    if chorus and key[1]:
        both = np.ones((12, CELLS), bool)
        for tip in g["tips"][:min(2, key[1])]:
            e, p, _ = tip_at(g, tip)
            d = np.sqrt(np.square(g["where"] - g["where"][e, min(CELLS - 1, int(p * CELLS))]).sum(axis=2))
            d -= 1.55 + 0.35 * g["flare"]
            both &= d < 0
            tex[np.abs(d) < 0.09] = c["ember"] * alive
        if key[1] > 1:
            tex[both & (x < 1.15)] = np.minimum(1, c["after"] * 2.1) * alive

    # The lamp on the sleeve: a globe's lines, seen only as dots where they cross the frame
    g["globe"] += (rest - g["globe"]) * (1 - np.exp(-beats / 4))
    g["turn"] += way * beats * 0.035
    g["lamp"] += ((chorus and key[1] == 3) * 0.8 - g["lamp"]) * (1 - np.exp(-beats / 4))
    glow = max(g["globe"], g["lamp"])
    if glow > 0.02:
        w = g["where"]
        lean = 0.41
        up = w[..., 1] * np.cos(lean) + w[..., 0] * np.sin(lean)
        side = w[..., 0] * np.cos(lean) - w[..., 1] * np.sin(lean)
        flat = np.hypot(side, w[..., 2])
        lon = (np.arctan2(w[..., 2], side) / (2 * np.pi) + g["turn"]) * 6 % 1.0
        meridian = np.abs(lon - 0.5) / 6 * 2 * np.pi * flat
        ring = np.abs(np.abs(np.arctan2(up, flat)) - 0.42) * 1.9
        lamp = np.clip(1.8 - meridian / 0.055, 0, 1)
        tex += (lamp * 0.75 * glow * alive)[..., None] * c["gold"]
        tex += (np.clip(1.6 - ring / 0.05, 0, 1) * 0.6 * glow * alive)[..., None] * c["ember"]

    # The stars
    drift(g, rng, beats, rise)
    live = np.flatnonzero((g["old"] < g["life"]) & (g["p"] >= 0) & (g["p"] <= 1))
    if len(live):
        left = 1 - g["old"][live] / g["life"][live]
        glint = 0.75 + 0.25 * np.sin(g["old"][live] * 1.7 + live * 2.4)
        dot = np.clip(1.7 - np.abs(u - g["p"][live, None]) / (0.013 * f.size), 0, 1)
        tone = c["ember"] + (c["gold"] - c["ember"]) * np.clip(left * 2.2, 0, 1)[:, None]
        light = dot * (np.clip(left * 2.5, 0, 1) * glint * f.knob["stars"] * max(alive, 0.2))[:, None]
        np.maximum.at(tex, g["e"][live], light[..., None] * tone[:, None])

    # Dandelions: a slow shell of loose dots opens round the tip on each syllable
    for puff in g["puffs"]:
        puff[0] += beats
        r = 2.3 * (1 - np.exp(-puff[0] / 4.5))
        gap = np.abs(np.sqrt(np.square(g["where"] - puff[1]).sum(axis=2)) - r)
        chosen = (g["dots"] > 0) & ((g["dots"] + puff[2]) % 1.0 < 0.28)
        glow = chosen * np.clip(1.5 - gap / 0.13, 0, 1) * np.exp(-puff[0] / 4.0)
        tex += (glow * 0.95 * f.knob["stars"])[..., None] * c["gold"]
    g["puffs"] = [p for p in g["puffs"] if p[0] < 12]

    tex *= g["dim"]
    tex += (hot * max(0.45, g["dim"]) * max(0.12, alive) * (1 - 0.7 * g["globe"] * (1 - h.shine)))[..., None] * c["tip"]
    for (idx, cell), row in zip(g["lay"], tex.astype(np.float32)):
        rgb[idx] = np.maximum(rgb[idx], row[cell])
    np.clip(rgb, 0, 1, out=rgb)
    f.light("strike", c["gold"], 0.3 + 0.7 * g["flare"])
