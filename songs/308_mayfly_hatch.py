"""Mayflies over a river at the end of a warm day. The floor of the cube is honey-coloured water, and each gold
dot is a mayfly that lives one bar: it lifts off the water, dances up a post, flutters along the roof and drifts
down spent, going from white gold to copper. Where one leaves or lands, a ring opens on the water.

The brass and the voice hatch them: every stab sends up a small cloud from one place on the bank, brighter than
anything else. Breakdown: the river almost still, two or three late flies, spent ones floating by. Drop: the great
hatch, a wave of them bursting off the water at once and climbing past each other in pairs that waltz round their
shared middle. Second drop: the river has risen to the middle of the posts and every fly has its reflection, gold
above and green below, meeting at the waterline.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "10. Ephemerals - Life Is Good (Technimatic Remix)", "artist": "", "bpm": 174.0, "seconds": 263}
SWATCHES = {"honey": "#ff8a10", "gold": "#ffc23a", "wing": "#fff0c4", "spent": "#b0340c", "reed": "#1fae7a"}
FLIES = 340
FINE = 110  # places along a way up: a post, then half of the roof edge beside it


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    # Eight ways: each post, turning left or right at the roof
    post = (np.abs(x) > 0.7) & (np.abs(z) > 0.7)
    q = (x > 0) * 2 + (z > 0) * 1
    along_x = np.abs(x) < 0.7
    roof = (y > 0.7) & ~post
    side = np.where(post, cube.rng.integers(0, 2, len(cube.runs))[at.run], along_x * 1)  # a post's strips are shared out
    far = np.where(roof, 1 - np.where(along_x, np.abs(x), np.abs(z)), 0)
    way = np.where(post, (y + 1) / 2 * 0.68, 0.68 + 0.32 * far)
    cell = (np.clip(way, 0, 0.999) * FINE).astype(int) + FINE * (q * 2 + side)
    cell[~(post | roof)] = 8 * FINE
    return {"hero": Hero("stab", 350, 1500), "score": Score(), "at": at, "rng": cube.rng, "cell": cell, "y": y,
            "floor": np.flatnonzero(y < -0.7), "round": at.around.astype(np.float32), "post": post,
            "age": np.full(FLIES, 99.0), "life": np.full(FLIES, 4.0), "way": np.zeros(FLIES, int), "top": np.ones(FLIES),
            "turn": np.zeros(FLIES), "mate": np.zeros(FLIES), "star": np.zeros(FLIES), "next": 0, "due": 0.0,
            "rings": np.zeros((10, 2)) + 99.0, "ring": 0, "stream": 0.0, "bank": 0, "flash": 0.0, "wave": 99.0, "tide": 0.0}


BANK = np.array([0.625, 0.375, 0.875, 0.125])  # where each post stands going round, by post number


def hatch(st, many, ways, star=0.0, spread=0.0, pairs=True):
    r = st["rng"]
    k = (st["next"] + np.arange(many)) % FLIES
    st["next"] = (st["next"] + many) % FLIES
    two = np.arange(many) // 2 if pairs else np.arange(many)  # the two of a pair share everything but their side
    st["age"][k] = -spread * r.random(many)[two]
    st["life"][k] = r.uniform(3.6, 4.4, many)[two]
    st["way"][k] = np.asarray(ways)[r.integers(0, len(ways), many)[two]]
    st["top"][k] = r.uniform(0.35, 0.98, many)[two]
    st["turn"][k] = r.random(many)[two] * 6.28
    st["mate"][k] = np.where(np.arange(many) % 2, 1.0, -1.0) if pairs else 0.4
    st["star"][k] = star


def ripple(st, where):
    st["rings"][st["ring"] % 10] = where, 0.0
    st["ring"] += 1


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["age"][:] = 99.0
        st["rings"][:] = 99.0
        st["wave"] = 99.0
    far = (f.track.progress if f.track else None) or 0
    flood = s.drops >= 2 or s.drops > 0 and far > 0.5
    alive = min(1.0, 3 * f.energy)
    y = st["y"]
    st["stream"] += beats / 32
    st["tide"] += ((1.0 if flood and s.storm > 0.3 else 0.0) - st["tide"]) * (1 - np.exp(-beats / (0.4 if s.since < 4 else 4)))
    level = -0.86 + 0.86 * st["tide"]

    # --- who hatches
    if s.drop:
        st["wave"] = 0.0
        hatch(st, 190, np.arange(8), 0.4, 1.5)
        for b in BANK:
            ripple(st, b)
    st["wave"] += beats
    full = s.storm > 0.4
    if ear.beat and alive > 0.3:
        if full and s.since > 12 and ear.beats % 16 == 0:  # another cloud goes up all along the bank
            st["wave"] = 0.0
            hatch(st, 80, np.arange(8), 0.4, 1.0)
        step = s.scene % 3
        if full and s.since > 3:
            q = ear.beats % 4
            ways = (np.arange(8), [2 * q, 2 * q + 1], [2 * q, 6 - 2 * q])[step]
            hatch(st, (30, 34, 34)[step], ways, 0.15, 0.8)
        elif not full:
            some = 1 + min(3, s.opened // 32) if s.drive > 0.4 else (ear.beats % 4 == 0) * 1
            if some:
                hatch(st, 2 * some, [st["rng"].integers(0, 8)], 0.0, 0.5)
        ripple(st, BANK[ear.beats % 4] if full else st["rng"].random())
    st["due"] -= beats
    if h.note and st["due"] <= 0:  # the brass
        st["due"] = 0.45
        st["bank"] = (st["bank"] + (1, 3, 2)[s.scene % 3]) % 4
        b = st["bank"]
        hatch(st, 20 if s.storm > 0.4 else 8, [2 * b, 2 * b + 1], 1.0, 0.35)
        ripple(st, BANK[b])
        st["flash"] = 1.0
    st["flash"] *= np.exp(-beats / 0.5)

    # --- the water: long slow glints, and rings running outwards from where a fly touched
    st["rings"][:, 1] += beats
    go = st["floor"]
    a = st["round"][go]
    glint = np.sin(6.283 * (3 * a - st["stream"])) * np.sin(6.283 * (7 * a + 2 * st["stream"]))
    water = 0.045 + 0.04 * s.storm + (0.30 + 0.45 * s.storm) * np.clip(glint - 0.3, 0, 1)
    for where, age in st["rings"]:
        if age < 3:
            gap = np.abs((a - where + 0.5) % 1.0 - 0.5)
            water = np.maximum(water, (np.abs(gap - 0.045 * age) < 0.011) * (1 - age / 3) * 0.9)
    rgb[go] += water[:, None] * c["honey"] * (alive * (1 - 0.7 * st["tide"]))
    if st["tide"] > 0.02:  # the river has risen: a hard bright waterline, rocking a little
        line = level + 0.035 * np.sin(6.283 * (2 * st["round"] + 4 * st["stream"]))
        rgb += ((np.abs(y - line) < 0.022) * (0.75 * alive * st["tide"]))[:, None] * c["honey"]

    # --- the hatch leaving the water: one bright ring that goes straight up
    if st["wave"] < 3:
        front = level + (1 - level) * min(1.0, st["wave"] / 1.5) ** 0.7
        lift = np.where(y >= level, (y - level) / (1 - level), (level - y) / (1 + level) if level > -0.5 else 9.0)
        behind = (front - level) / (1 - level) - lift  # with the river up it goes both ways, green underwater
        fade = 1 - st["wave"] / 3
        trail = np.where((behind > -0.03) & (behind < 0.05), 1.0, np.clip(1 - behind / 0.5, 0, 1) ** 2 * 0.55 * (behind >= 0))
        over = (y >= level)[:, None]
        rgb += (trail * fade)[:, None] * np.where(over, c["gold"], c["reed"])

    rgb *= s.light

    # --- the flies
    st["age"] += beats
    age, life = st["age"], st["life"]
    on = (age >= 0) & (age < life)
    if on.any():
        t = age[on] / life[on]
        rise = 1 - np.exp(-t * 7)
        sink = np.clip((t - 0.55) / 0.45, 0, 1) ** 1.6
        dance = 0.055 * st["mate"][on] * np.sin(age[on] * np.pi * 1.0 + st["turn"][on]) * np.clip(t * 6, 0, 1)
        place = np.clip(st["top"][on] * rise * (1 - sink) + dance, 0, 0.985)
        star = st["star"][on]
        young = np.clip(1.25 - 1.5 * t, 0, 1)[:, None]
        hue = c["spent"] * (1 - young) + (c["gold"] * (1 - star[:, None]) + c["wing"] * star[:, None]) * young
        hue = hue * ((0.75 + 0.25 * star) * np.clip((1 - t) * 5, 0, 1))[:, None]
        base = FINE * st["way"][on]
        grid = np.zeros((8 * FINE + 1, 3), np.float32)
        spot = (place * FINE).astype(int)
        for d in (-1, 0, 1, 2):
            np.maximum.at(grid, base + np.clip(spot + d, 0, FINE - 1), hue)
        grid[-1] = 0
        if st["tide"] > 0.3:
            # Above the line as they are; below it the same flies upside down, in river green
            up = np.clip((y - level) / (1 - level), 0, 1)
            down = np.clip((level - y) / (level + 1), 0, 1)
            above = y >= level
            tall = np.where(above, up, down)
            way = st["cell"] // FINE
            cell = np.where(st["post"], way * FINE + (tall * 0.68 * FINE).astype(int), st["cell"])
            seen = grid[np.minimum(cell, 8 * FINE)]
            green = seen.max(axis=1)[:, None] * c["reed"] * 0.85
            rgb += np.where(above[:, None], seen, green) * s.hero_light
        else:
            rgb += grid[st["cell"]] * s.hero_light
    np.minimum(rgb, 1.0, out=rgb)
