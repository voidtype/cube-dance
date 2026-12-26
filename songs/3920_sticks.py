"""Mapping a country at a sprint. Every snare slings in a surveyor's pole banded scarlet and white: it
shoots down a post, thunks into the floor and shudders. A taut acid-yellow string, one strip thin, zips
from its foot to the next one, staking out the ground. On the drop the poles are yanked out and new
ones come through the walls and roof along every edge, then as fat poles stuck slantwise right through the cube,
lit only where they pierce the frame. Later, and all through the second drop, the string climbs the posts wire by wire until the
air is fenced off. In a breakdown one pole is left and the string between the posts is plucked.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sticks (Sam Binga Remix)", "artist": "Foreign Concept, Enei, Magugu", "bpm": 172, "seconds": 178}
SWATCHES = {"scarlet": "#ff1408", "white": "#fff4e6", "string": "#d8ff00"}
WAYS = [(a, a ^ b) for a in range(8) for b in (4, 2, 1)]  # every edge, both ways
FEET = [0, 5, 4, 1, 5, 0, 1, 4]  # where the poles of the intro land, so the string cuts across


def setup(cube):
    ways = {}
    for a, b in WAYS:
        i, p = cube.route(a, b)
        axis = {4: 0, 2: 1, 1: 2}[a ^ b]
        off = np.delete(np.abs(cube.xyz[i]), axis, axis=1).sum(axis=1)
        thin = off > 2.5  # the two outermost strips
        body = off > 2.05  # without the inside strips a pole looks rounder
        ways[a, b] = (i[body], p[body].astype(np.float32), i[thin], p[thin].astype(np.float32))
    return {"hero": Hero("drums"), "score": Score(), "at": Place(cube), "ways": ways, "xyz": cube.xyz.astype(np.float32),
            "rng": cube.rng, "poles": [], "legs": [], "foot": 0, "count": 0, "wait": 9.0, "shake": 9.0,
            "wires": 0, "pluck": 9.0, "clock": 0.0}


def string_to(s, there, most):
    """Run the string along the frame from the last foot to this one, one edge after another."""
    here, late = s["foot"], 0.0
    bits = [b for b in (1, 4, 2) if (here ^ there) & b]
    if s["count"] % 2:
        bits.reverse()
    for b in bits:
        s["legs"].append([here, here ^ b, -late])
        here, late = here ^ b, late + 0.3
    s["foot"] = there
    del s["legs"][:-most]


def slant(s):
    """A pole through two opposite walls at a mad angle."""
    rng, far = s["rng"], 1.3
    axis = int(rng.integers(0, 3))
    j, k = [v for v in range(3) if v != axis]
    a, b = np.zeros(3), np.zeros(3)
    a[axis], b[axis] = -far, far
    side = rng.choice((-1, 1))
    a[j], b[j] = side * far, side * far * rng.choice((-1, 1))  # it meets an edge at both ends
    a[k], b[k] = rng.uniform(-0.8, 0.8, 2)
    if rng.random() < 0.5:
        a, b = b, a
    way = (b - a) / np.linalg.norm(b - a)
    p = s["xyz"] - a.astype(np.float32)
    along = p @ way.astype(np.float32)
    gap = np.sqrt(np.maximum(np.square(p).sum(axis=1) - along * along, 0))
    i = np.flatnonzero(gap < 0.36)
    foot = int(np.abs(b - np.array([[x, y, z] for x in (-1.3, 1.3) for y in (-1.3, 1.3) for z in (-1.3, 1.3)])).sum(axis=1).argmin())
    return i, (along[i] / np.linalg.norm(b - a)).astype(np.float32), foot


def throw(s, kind):
    n = s["count"]
    s["count"] += 1
    if kind == "slant":
        i, p, foot = slant(s)
    else:
        if kind == "post":
            foot = FEET[n % 8]
            a = foot | 2
        else:
            taken = [q["foot"] for q in s["poles"]]
            for _ in range(6):
                a, foot = WAYS[int(s["rng"].integers(0, 24))]
                if foot not in taken:
                    break
        i, p = s["ways"][a, foot][:2]
    s["poles"].append({"i": i, "p": p, "foot": foot, "age": 0.0, "out": None})
    s["wait"] = 0.0
    return foot


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    o = s["score"].follow(f, h)
    ear, beats = o.ear, f.dt / o.span
    if f.discontinuity:
        s["poles"].clear(), s["legs"].clear()
        s.update(wires=0, foot=0, wait=9.0)
    s["wait"] += beats
    s["shake"] += beats
    s["pluck"] += beats
    s["clock"] += beats
    heard = f.energy > 0.06
    wild = o.storm > 0.5
    calm = not wild and o.drive < 0.4
    scene = o.scene % 3 if wild else 0
    second = o.drops >= 2 and wild
    fence = second or wild and scene == 2
    kind = "post" if not wild else "slant" if (scene == 1 or second and scene == 0) else "any"
    keep = (4 if kind == "slant" or o.since < 4 else 3) if wild else 1 if calm else 2

    if o.drop:
        for q in s["poles"]:
            q["out"] = 0.0
        s["legs"].clear()
        s["wires"] = 3 if o.drops >= 2 else 0
        for _ in range(4):  # through the walls and the roof at once
            string_to(s, throw(s, "any"), 5)
    elif heard and (ear.snap and s["wait"] > 0.8 or s["wait"] > (4 if wild else 8) and ear.beat):
        string_to(s, throw(s, kind), 5 if wild else 3)
        if fence:
            s["wires"] = s["wires"] % 9 + 1
    if ear.kick:
        s["shake"] = 0.0
    if ear.kick or ear.snap:
        s["pluck"] = 0.0
    standing = [q for q in s["poles"] if q["out"] is None]
    for q in standing[:-keep]:
        q["out"] = 0.0

    # The poles
    for q in s["poles"]:
        q["age"] += beats
        if q["out"] is not None:
            q["out"] += beats
        age, p = q["age"], q["p"]
        head = min(1.05, age / 0.22) if q["out"] is None else 1.05 - 1.4 * (q["out"] / 0.4) ** 2
        if head < -0.05:
            continue
        wobble = 0.07 * np.sin(age * 22) * np.exp(-age * 2.2) + 0.018 * np.sin(s["shake"] * 25) * np.exp(-s["shake"] * 5)
        band = np.floor((p - head + wobble) * 7 + 70).astype(int) % 2
        power = (0.34 + 0.66 * np.exp(-max(0.0, age - 0.2) * 0.9)) * (0.6 + 0.4 * min(1.0, 3 * f.energy))
        lit = (p < head) * power
        paint = np.where(band[:, None] > 0, c["white"] * 0.85, c["scarlet"])
        rgb[q["i"]] = np.maximum(rgb[q["i"]], paint * lit[:, None])
        if 0.2 < age < 0.8 and q["out"] is None:  # the thunk
            hit = np.abs(p - 1 + (age - 0.2) * 0.5) < 0.05
            rgb[q["i"][hit]] = c["white"] * (1 - (age - 0.2) / 0.6)
    s["poles"] = [q for q in s["poles"] if q["out"] is None or q["out"] < 0.45]
    rgb *= 0.25 + 0.75 * o.light

    # The string, on top of everything
    ring = np.exp(-s["pluck"] * 1.3)
    for n, leg in enumerate(s["legs"]):
        leg[2] += beats
        if leg[2] <= 0:
            continue
        i, p = s["ways"][leg[0], leg[1]][2:]
        head = leg[2] / 0.3
        on = p < head
        hum = 1 - (0.75 if calm else 0.35) * ring * np.square(np.sin(p * 12.566 + s["clock"] * 9))
        fresh = 0.55 + 0.45 * np.exp(-leg[2] * 0.7)
        rgb[i[on]] = (c["string"] * (hum * fresh)[:, None] if np.ndim(hum) else c["string"] * fresh)[on] * o.hero_light
        if head < 1.2:
            rgb[i[np.abs(p - head) < 0.06]] = c["white"] * o.hero_light
    # The fence: wires strung across the posts, one more with every pole
    if fence and s["wires"]:
        g = s["at"]
        level = g.up * 10
        near = np.abs(level - np.round(level)) < 0.2
        wire = np.round(level)
        on = near & g.post & (wire >= 1) & (wire <= s["wires"])
        rgb[on] = c["string"] * 0.75
        rgb[on & (wire == s["wires"])] = c["string"]
