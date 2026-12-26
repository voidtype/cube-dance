"""Gravel at her window after midnight. The top front edge is the sill, high up and dark, over a deep blue garden.
Small moon-white pebbles are lobbed up the front posts in soft arcs, one a bar, each a little higher than the last,
and drop back short. The guitar and the voice are what reaches her: every note ticks along the sill, low notes left,
high notes right. In the breakdown a warm crack opens under the sash.
The drop: the sash flies up and a slab of peach light falls out, down both front posts and away across the floor.
Every pebble he threw rises into it and stays up there, dancing. Her shadow sways in the window, and in the last
choruses there are two shadows, which meet in the middle, while the pebbles pair off and waltz round each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lady (Hear Me Tonight)", "artist": "Modjo", "bpm": 126.01, "seconds": 274}
SWATCHES = {"garden": "#0a2cff", "moon": "#e8f0ff", "peach": "#ff8038", "rose": "#ff2a5c"}
LOBS = (0.42, 0.55, 0.68, 0.80, 0.90, 1.0)   # how high each throw gets, 1 is the sill
CREW = 8                                     # pebbles that stay up


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    front = np.flatnonzero(z > 0.7)
    ways = []
    for side in (-1, 1):                     # up this post (0-1), along the sill (1-2), down the other one (2-3)
        fx, fy = x[front] * side, y[front]
        ways.append(np.where(fx > 0.70, (fy + 1) / 2, np.where(fx < -0.70, 2 + (1 - fy) / 2,
                    np.where(fy > 0.7, 1 + (1 - fx) / 2, 99.0))).astype(np.float32))
    floor = y < -0.7
    sill = (z > 0.7) & (y > 0.7)
    inner = (z > 0.7) & (np.abs(x) < 0.87)
    # how far the falling light has to come: down the front, then over the floor to the back
    fall = np.where(floor, 1 + (1 - z) / 2, np.where(z > 0.7, (1 - y) / 2, 9.0)).astype(np.float32)
    return {"hero": Hero("voice", 330, 1200), "score": Score(), "x": x, "y": y, "z": z, "front": front, "ways": ways,
            "sill": sill.astype(np.float32), "fall": fall,
            "pane": np.where(sill, 1.0, np.where(floor, np.where(z > 0.7, 0.60, 0.20), np.where(inner, 0.62, 0.0))).astype(np.float32),
            "face": np.where(z > 0.7, 1.0, 0.26).astype(np.float32),
            "throws": [], "thrown": 0, "beat": 0, "ticks": [], "sway": 0.0, "crack": 0.0}


def render(f, rgb):
    st, c, a, dt = f.state, f.colour, f.audio, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, front, x, y = s.ear, dt / s.span, st["front"], st["x"], st["y"]
    if f.discontinuity:
        st["throws"], st["ticks"] = [], []
    alive = float(min(1.0, 0.25 + 3 * f.energy))
    storm = float(np.clip((s.storm - 0.58) / 0.3, 0, 1))
    late = s.drops >= 2
    st["sway"] += beats
    sway = st["sway"]

    # --- the garden: a ragged hedge that breathes with the bass, almost no light above it
    hedge = (-0.50 + 0.20 * float(ear.rumble) + 0.15 * np.sin(5.0 * x + 3.1 * st["z"] + 0.13 * sway)
             + 0.10 * np.sin(11.0 * st["z"] - 7.0 * x))
    leaf = np.clip((hedge - y) * 12, 0, 1)
    blue = (0.07 + 0.36 * leaf) * st["face"] * (1 - 0.75 * st["sill"])
    rgb += np.outer(blue * (alive * (1 - 0.94 * storm)), c["garden"])

    # --- a warm crack under the sash when the music thins out
    warm = 1.0 if s.drive < 0.45 and s.calm > 4 else 0.0
    st["crack"] += (warm * (1 - storm) - st["crack"]) * (1 - np.exp(-beats / 4))
    if st["crack"] > 0.02:
        wide = float(0.25 + 0.55 * np.clip(s.calm / 48, 0, 1))
        slit = np.clip((wide - np.abs(x)) * 14, 0, 1) * st["sill"]
        rgb += np.outer(slit * float(0.42 * st["crack"] * alive), c["peach"])

    # --- the window opens and the light falls out
    if storm > 0.01:
        came = 2.3 * min(1.0, s.since / 1.5) ** 1.5 if s.since < 1.5 else 2.3
        slab = np.clip((came - st["fall"]) * 14, 0, 1) * st["pane"]
        # her shadow, and later his too, coming together
        if late:
            apart = 0.36 + 0.30 * np.cos(np.pi * sway / 16)
            spots = (apart, -apart)
        else:
            spots = (0.55 * np.sin(np.pi * sway / 8),)
        shade = np.ones(len(x), np.float32)
        across = np.abs(y) > 0.7
        for spot in spots:
            gap = np.abs(x - float(spot))
            shade = np.minimum(shade, np.where(across, np.clip((gap - np.where(y > 0, 0.17, 0.26)) * 16, 0, 1), 1.0))
        glow = float(storm * (0.88 + 0.35 * ear.thump) * (1 - 0.25 * h.shine))
        rgb += np.outer(slab * shade * glow, c["peach"])
        if s.since < 2:                                         # the edge of the light as it comes down
            lip = np.clip(1.5 - np.abs(st["fall"] - came) / 0.05, 0, 1)
            rgb += np.outer(lip * 1.1, c["moon"])
    rgb *= s.light

    # --- the pebbles
    paint = np.zeros((2, len(front)), np.float32)               # moon, rose

    def dot(side, p, bright, size=0.042, rose=0):
        spot = np.clip(1.7 - np.abs(st["ways"][side] - float(p)) / (size * f.size), 0, 1)
        np.maximum(paint[rose], spot * float(bright), out=paint[rose])

    if ear.beat:
        st["beat"] += 1
        if st["beat"] % (2 if s.drops and s.drive > 0.45 else 4) == 0 and storm < 0.5:
            n = st["thrown"]
            st["thrown"] += 1
            st["throws"].append([0.0, n % 2, LOBS[n % len(LOBS)]])
    for one in st["throws"]:
        one[0] += beats
        q = one[0] / 4
        up = 4 * one[2] * q * (1 - q)
        speed = abs(1 - 2 * q)
        dot(one[1], up, alive * (1 - storm) * s.light)
        for k in (1, 2, 3):                                     # a short smear, longest when it's fastest
            dot(one[1], up - np.sign(1 - 2 * q) * 0.045 * k * speed, (0.42 - 0.11 * k) * alive * (1 - storm) * s.light, 0.03)
    st["throws"] = [t for t in st["throws"] if t[0] < 4][-5:]
    if storm > 0.01:
        rise = np.clip((s.since - 0.5 - 0.22 * np.arange(CREW)) / 1.6, 0, 1)
        rise = 1 - (1 - rise) ** 3
        waltz = late or s.scene % 2 == 1
        for k in range(CREW):
            side = k % 2
            if waltz:                                           # couples turning round each other as they travel
                pair, who = k // 2, k % 2
                middle = 0.55 + 0.42 * pair + 0.25 * np.sin(np.pi * sway / 16 + pair)
                p, side = middle + (0.15 if who else -0.15) * np.cos(np.pi * sway / 2 + pair), pair % 2
                rose = who
            else:                                               # everyone hops, neighbours on opposite beats
                p = 0.50 + 0.14 * k + 0.13 * abs(np.sin(np.pi * (sway + k) / 2))
                rose = 0
            dot(side, p * rise[k], 1.15 * storm * (rise[k] > 0), 0.058, rose)

    # --- the hero: each note ticks the sill
    if h.note:
        st["ticks"] = st["ticks"][-4:] + [[0.0, -0.80 + 1.6 * float(np.clip(h.pitch, 0, 1))]]
    sx, on_sill = x[front], st["sill"][front]
    for one in st["ticks"]:
        one[0] += 0.0 if h.on and one is st["ticks"][-1] else beats
        glow = float(np.exp(-one[0] / 0.5))
        if glow > 0.03:
            tick = np.clip((0.13 + 0.10 * (1 - glow) - np.abs(sx - one[1])) * 30, 0, 1) * on_sill
            np.maximum(paint[0], tick * float(1.25 * glow * alive * s.hero_light), out=paint[0])
    cover = 1 - 0.9 * np.clip(paint.max(axis=0), 0, 1)
    rgb[front] = rgb[front] * cover[:, None] + np.outer(paint[0], c["moon"]) + np.outer(paint[1], c["rose"])
