"""A trading floor. The four posts are a chart: sixteen thin candles with wicks, green when they close up and red
when they close down, each ticking on its own nerves. A stark white price mark hops from post to post, a little
higher each time, and every bass note is printed as a dash on the ticker tape that runs round the top.

Before the drop it is a bubble: everything is green and stretched to the ceiling. The drop is the crash. Every bar
turns red and plunges down its post, splashes red across the floor, and leaves one green stub in one corner. Each
big note after that sends another post down, then the falls come round in a ring, then the white price itself walks
down the stairs. The second crash has a short squeeze: the green stub refuses to die, climbs a notch with every
note, and spills over the top and round the roof while red keeps falling elsewhere.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "NASDAQ", "artist": "Ivy Lab", "bpm": 140.06, "seconds": 197}
SWATCHES = {"up": "#58ff00", "down": "#ff0a1c", "price": "#fff8ee", "floor": "#b00010"}
TAPE = 192                                # places on the ticker tape


def setup(cube):
    g = Place(cube)
    x, z = np.abs(g.x), np.abs(g.z)
    tower = np.flatnonzero((x > 0.7) & (z > 0.7))
    rest = np.ones(cube.n, bool)
    rest[tower] = False
    roof = np.flatnonzero(rest & (g.y > 0.7) & (np.maximum(x, z) > 0.86))
    top, low = np.flatnonzero(rest & (g.y > 0.7)), np.flatnonzero(g.y < -0.7)
    # how far round the square each roof light is, 0 to 1
    a, c = g.x[roof], g.z[roof]
    lap = np.where(x[roof] > z[roof], np.where(a > 0, 1 + c, 5 - c), np.where(c > 0, 3 - a, 7 + a)) / 8 % 1.0
    ends = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], np.float32)   # the posts, in the order of `quarter`
    far = np.stack([np.abs(g.x[low] - e[0]) + np.abs(g.z[low] - e[1]) for e in ends], 1) / 2
    rng = cube.rng
    return {"hero": Hero("bass", 45, 320), "score": Score(), "tower": tower, "y": g.up[tower].astype(np.float32),
            "col": g.quarter[tower] * 4 + (x[tower] > 0.86) * 2 + (z[tower] > 0.86), "post": g.quarter[tower],
            "wick": x[tower] > z[tower], "roof": roof, "lap": (lap * TAPE).astype(int) % TAPE,
            "top": top, "over": ((2 - g.x[top] - g.z[top]) / 2).astype(np.float32), "low": low, "far": far.astype(np.float32),
            "open": np.full(16, 0.2), "close": np.full(16, 0.24), "hi": np.full(16, 0.3), "lo": np.full(16, 0.15),
            "o": np.full(16, 0.2), "c": np.full(16, 0.24), "h": np.full(16, 0.3), "l": np.full(16, 0.15),
            "nerve": 0.6 + 0.8 * rng.random(16), "trend": 0.18, "fell": np.full(16, 99.0), "from": np.full(16, 0.9),
            "splash": np.full(4, 9.0), "tape": np.zeros((TAPE, 3), np.float32), "run": 0.0, "wrote": 0, "last": 0.0,
            "up": True, "mark": np.full(4, 0.2), "shown": np.full(4, 0.2), "head": 0, "stub": 0.12, "grown": 0.12, "n": 0,
            "bear": False, "weight": 0.0}


def crash(st, posts, rng, top=0.96, stagger=0.10):
    for k, q in enumerate(posts):
        who = q * 4 + np.arange(4)
        st["fell"][who] = -stagger * rng.permutation(4) - 0.06 * k
        st["from"][who] = top * (0.82 + 0.18 * rng.random(4))


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        st["fell"][:], st["splash"][:], st["trend"], st["stub"] = 99.0, 9.0, 0.18, 0.12
        st["tape"][:] = 0
    alive = min(1.0, 3 * f.energy)
    # a half-time song has holes in its beat, so a crash lasts until the weight has really gone
    st["weight"] += (ear.drive - st["weight"]) * (1 - np.exp(-b / 6))
    song = f.track.phrase if f.track else None
    if s.drop:
        st["bear"], st["weight"] = True, 1.0
    elif f.discontinuity or s.since > 20 and (st["weight"] < 0.35 or song and song.kind != "chorus"):
        st["bear"] = False
    storm = st["bear"]
    squeeze = storm and s.drops % 2 == 0
    scene = s.scene % 4
    y, col = st["y"], st["col"]
    red, green, white = (np.zeros(len(y), np.float32) for _ in range(3))   # light on the posts

    # --- the market -------------------------------------------------------------------
    bubble = float(np.clip(1 - s.togo / 24, 0, 1)) if not storm else 0.0
    goal = 0.94 * bubble + (1 - bubble) * (min(0.72, 0.18 + s.opened / 110) if not s.drops else 0.42)
    st["trend"] += (goal - st["trend"]) * (1 - np.exp(-b / 4))
    tick = np.zeros(16, bool)
    if ear.beat:
        tick[(np.arange(16) * 5 + ear.beats) % 4 == 0] = True
        st["head"] = (st["head"] + 1) % 4
        st["mark"][st["head"]] = np.clip(st["trend"] + rng.normal(0, 0.05) + 0.08, 0.05, 0.95)
    if ear.snap:
        tick[rng.integers(0, 16, 3)] = True
    if h.note:
        st["n"] += 1
        tick[(st["n"] % 4) * 4 + np.arange(4)] = True
        st["mark"][st["head"]] = np.clip(st["trend"] + (h.pitch - 0.35) * 0.4 + 0.08, 0.05, 0.95)
        st["up"] = bool(h.pitch >= st["last"] or bubble > 0.6)
        st["last"] = h.pitch
    if tick.any():
        i = np.flatnonzero(tick)
        st["open"][i] = st["close"][i]
        wander = st["trend"] + rng.normal(0, 0.11 - 0.05 * bubble, len(i)) * st["nerve"][i]
        st["close"][i] = np.clip(wander + 0.10 * bubble, 0.05, 0.97)
        if bubble > 0.3:                  # nothing can go wrong
            st["open"][i] = np.minimum(st["open"][i], st["close"][i] - 0.10 - 0.45 * bubble * rng.random(len(i)))
        st["hi"][i] = np.maximum(st["open"][i], st["close"][i]) + 0.12 * rng.random(len(i))
        st["lo"][i] = np.minimum(st["open"][i], st["close"][i]) - 0.12 * rng.random(len(i))
    quick = 1 - np.exp(-b / 0.10)
    for now, to in (("o", "open"), ("c", "close"), ("h", "hi"), ("l", "lo"), ("shown", "mark")):
        st[now] += (st[to] - st[now]) * quick

    if s.drop:                            # everything goes at once
        crash(st, range(4), rng, 1.0, 0.07)
        st["fell"] += 0.30
        st["stub"] = 0.12
        st["tape"][:] = c["down"]
        st["tape"][::12] = st["tape"][1::12] = 0
    elif storm and s.since > 1.6:
        order = (0, 2, 1, 3)
        if scene in (0, 3) and (h.note or ear.beat and ear.beats % 2 == 0) and st["fell"].reshape(4, 4).min(axis=1)[order[st["n"] % 4]] > 1.0:
            crash(st, [order[st["n"] % 4]] if scene == 0 else [order[st["n"] % 4], (order[st["n"] % 4] + 2) % 4], rng)
        if scene == 1 and ear.beat:       # the falls go round in a ring
            crash(st, [ear.beats % 4], rng, 0.96, 0.22)
        if scene == 2 and ear.beat and ear.beats % 4 == 0:
            crash(st, [rng.integers(1, 4)], rng, 0.7)

    # --- draw the candles ---------------------------------------------------------------
    if not storm:
        o, k, hi, lo = st["o"], st["c"], st["h"], st["l"]
        many = 16 if s.drops or bubble > 0.2 else min(16, 3 + s.opened // 6)
        shown = ((np.arange(16) * 7) % 16 < many) * (1.0 if s.drive > 0.4 else 0.45)
        a, e = np.minimum(o, k), np.maximum(o, k)
        a, e = np.where(e - a < 0.035, (a + e) / 2 - 0.018, a), np.where(e - a < 0.035, (a + e) / 2 + 0.018, e)
        rise = (k >= o).astype(np.float32)
        lit = np.clip((y - a[col]) * 70, 0, 1) * np.clip((e[col] - y) * 70, 0, 1)
        thin = np.clip((y - lo[col]) * 70, 0, 1) * np.clip((hi[col] - y) * 70, 0, 1) * st["wick"] * 0.22
        glow = np.maximum(lit * 0.85, thin) * shown[col] * (0.25 + 0.75 * alive) * s.light * (1 - 0.35 * h.shine)
        green += glow * rise[col]
        red += glow * (1 - rise[col])
    st["fell"] += b
    old = st["fell"] - b
    if (st["fell"] < 3).any():
        t = st["fell"]
        close = st["from"] * (1 - np.clip(t / 0.75, 0, 1) ** 2)       # the bottom of the bar goes first
        open_ = st["from"] * (1 - np.clip((t - 0.55) / 0.85, 0, 1) ** 2)
        there = (t > 0) & (t < 1.45)
        bar = np.clip((y - close[col]) * 60, 0, 1) * np.clip((open_[col] - y) * 60 + 0.5, 0, 1) * there[col]
        ghost = np.clip((st["from"][col] - y) * 60, 0, 1) * (y > open_[col]) * st["wick"] * (np.clip(1 - t / 2.5, 0, 1) * (t > 0))[col] * 0.3
        red += np.maximum(bar, ghost)
        tip = np.clip(1 - np.abs(y - close[col]) / 0.03, 0, 1) * ((t > 0) & (t < 0.75))[col]
        white += tip * 0.8
        hit = ((old < 0.75) & (t >= 0.75)).reshape(4, 4).any(axis=1)
        st["splash"][hit & (st["splash"] > 0.5)] = 0.0
    if (st["splash"] < 3).any():          # and the floor takes it
        w = st["splash"]
        front = 1.05 * (1 - np.exp(-w / 0.45))
        wash = np.clip((front - st["far"]) * 30, 0, 1) * np.clip(1 - np.abs(front - st["far"]) * 1.5, 0.15, 1) * np.exp(-w / 0.8)
        rgb[st["low"]] += wash.max(axis=1)[:, None] * c["down"]
    st["splash"] += b
    if storm and s.since > 0.6:           # what's left: red stumps, and a red floor that never quite goes out
        nerve = 0.5 + 0.5 * np.sin(st["run"] * 0.21 * st["nerve"] + np.arange(16) * 2.4)
        pile = (0.10 + 0.16 * nerve * (0.4 + 0.6 * ear.rumble)) * (np.arange(16) > 3)
        red += np.clip((pile[col] - y) * 60, 0, 1) * 0.8
        rgb[st["low"]] += c["floor"] * ((0.22 + 0.45 * ear.rumble) * (st["far"].min(axis=1) > 0.16))[:, None]

    # --- the white price ------------------------------------------------------------------
    if storm and scene == 2:              # walks down the stairs, a step a beat
        step = 1 - (ear.beats % 16) / 15
        level, power = np.full(4, 0.04 + 0.9 * step), np.array([1.0, 1.0, 1.0, 1.0]) * (0.55 + 0.45 * ear.thump)
    elif storm:
        level, power = np.full(4, 0.5), np.zeros(4)
    else:
        level = st["shown"]
        power = np.where(np.arange(4) == st["head"], 1.0, 0.30) * alive
    mark = np.clip(1.6 - np.abs(y - level[st["post"]]) / 0.016, 0, 1) * power[st["post"]]
    white += mark * s.hero_light

    # --- the last green thing ----------------------------------------------------------------
    if storm:
        if squeeze and s.since > 1.8:
            if h.note:
                st["stub"] = min(2.6, st["stub"] + 0.24)
            if ear.beat:
                st["stub"] = min(2.6, st["stub"] + 0.15)
            st["stub"] = max(0.12, st["stub"] - 0.035 * b)
        elif not squeeze:
            st["stub"] = 0.12 + 0.08 * h.level
        st["grown"] += (st["stub"] - st["grown"]) * (1 - np.exp(-b / 0.08))
        tall = st["grown"]
        mine = st["post"] == 0
        clear = ~(mine & (y < tall + 0.03))
        red *= clear
        white *= clear
        stem = mine * np.clip((tall - y) * 60, 0, 1) * (1.0 if tall < 0.4 else 0.35 + 0.65 * np.clip(1 - (tall - y) * 1.6, 0, 1))
        green += stem
        if tall > 1:                      # over the top and round the roof, both ways
            reach = (tall - 1) * 1.25
            spill = np.clip((reach - st["over"]) * 40, 0, 1) * np.clip(1.1 - (reach - st["over"]) * 1.1, 0.25, 1)
            rgb[st["top"]] += spill[:, None] * c["up"]

    rgb[st["tower"]] += np.outer(red, c["down"]) + np.outer(green, c["up"]) + np.outer(white, c["price"])

    # --- the ticker tape: a dash for each bass note -------------------------------------------
    st["run"] = (st["run"] + b * (6 if not storm else 12)) % TAPE
    now = int(st["run"])
    for j in range((now - st["wrote"]) % TAPE if f.dt else 0):
        ink = c["down"] if storm or not st["up"] else c["up"]
        st["tape"][(st["wrote"] + 1 + j) % TAPE] = ink * (h.on and h.since < 1.2 * s.span)
    st["wrote"] = now
    age = st["lap"]                       # it is written at one corner and carried round
    strip = st["tape"][(now - age) % TAPE]
    fade = np.clip(1.15 - age / TAPE, 0.25, 1)
    fresh = 1.0 + 0.6 * (age < 10) * h.shine
    if not (squeeze and st["grown"] > 1):
        rgb[st["roof"]] += strip * (fade * fresh * 0.9 * s.hero_light * (0.4 + 0.6 * alive))[:, None]
