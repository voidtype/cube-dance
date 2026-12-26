"""A ute bogged to the axles in a wet paddock. Two back wheels sit low in the front face, dull khaki
spokes churning outwards as hard as the bass revs them and getting nowhere. Every kick digs them a
finger deeper and flicks brown clods up the posts, where they stick. One red tail-lamp glows over
the mess and flares on the snare. When the engine cuts out the wheels coast to a stop, and there's
just the lamp and a slack orange strap, hanging in a sag along the top and swaying.

The drop is the strap: it goes dead straight, twangs, and the whole lot lurches out of the front.
Bars of mud come tearing up the side rails at you and burst on the front posts, a tug on every
beat, both tail-lamps on. Two black ruts stay cut through the floor and it slowly rains mud. The
next time it gets going the strap pulls from corner to corner, down the posts as well.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "10 Mucky Jeff", "artist": "", "bpm": 130, "seconds": 229}
SWATCHES = {"khaki": "#b08a38", "mud": "#8a3c0c", "strap": "#ff4a00", "lamp": "#ff0010"}
KNOBS = {"revs": Knob(1.0, 0.2, 2.0), "mud": Knob(1.0, 0, 1.5), "strap": Knob(1.0, 0.2, 1.5)}
PADS = {"snatch": Pad("fire", "strap"), "brakes": Pad("hold", "lamp")}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    front = np.flatnonzero((z > 0.93) & (y < 0.75))
    sides = np.flatnonzero((np.abs(x) > 0.93) & (np.abs(y) > 0.93) & (z < 0.95))
    back = np.flatnonzero((z < -0.93) & (y < -0.93) & (np.abs(x) < 0.95))
    top = np.flatnonzero((z > 0.93) & (y > 0.93))
    posts = [np.flatnonzero((np.sign(x) == a) & (np.abs(x) > 0.93) & (np.sign(z) == b) & (np.abs(z) > 0.93))
             for a, b in ((-1, 1), (1, 1), (-1, -1), (1, -1))]
    ruts = np.flatnonzero((np.abs(np.abs(x) - 0.62) < 0.13) & (y < -0.93))
    return {"hero": Hero("bass", 45, 260), "score": Score(fade=False), "at": Place(cube), "x": x, "y": y, "z": z,
            "front": front, "sides": sides, "low": y[sides] < 0, "back": back, "top": top, "posts": posts, "py": [y[p] for p in posts], "ruts": ruts,
            "clods": [], "spin": 0.0, "tread": 0.0, "dig": 0.0, "jolt": 0.0, "slack": 1.0, "twang": 0.0, "lurch": [],
            "flare": 0.0, "fast": 0.0, "slow": 0.0, "peak": 1e-3, "out": False, "free": 0.0, "ago": 99.0, "goes": 0,
            "sway": 0.0, "rng": cube.rng}


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, v["rng"]
    if f.discontinuity:
        v["clods"], v["lurch"], v["out"], v["free"] = [], [], False, 0.0
        v["fast"] = v["slow"] = v["dig"] = 0.0
        v["ago"] = 99.0
    x, y, z = v["x"], v["y"], v["z"]
    awake = min(1.0, 0.25 + 2.5 * f.energy)

    # How hard it's being driven, from the sound alone: a sudden jump in weight is the snatch
    loud = float(np.sqrt(np.square(f.audio.wave).mean())) if f.audio.wave is not None else f.energy * 0.3
    v["fast"] += (loud - v["fast"]) * (1 - np.exp(-beats / 0.8))
    v["slow"] += (loud - v["slow"]) * (1 - np.exp(-beats / 14))
    v["peak"] = max(v["fast"], v["peak"] * np.exp(-beats / 600), 1e-3)
    v["ago"] += beats
    jump = ear.beat and v["ago"] > 24 and s.opened > 16 and v["fast"] > 1.45 * v["slow"] and v["fast"] > 0.62 * v["peak"]
    late = not v["out"] and s.opened > 140 and s.drive > 0.9 and v["ago"] > 90 and ear.beat
    snatch = s.drop or jump or late or f.pad["snatch"].pressed
    if snatch:
        v["out"], v["ago"], v["twang"] = True, 0.0, 1.0
        v["goes"] += 1
        v["lurch"].append(0.0)
    elif v["out"] and v["ago"] > 12 and v["fast"] < 0.42 * v["peak"]:
        v["out"], v["dig"] = False, 0.0
    out = v["out"]
    v["free"] += (out - v["free"]) * (1 - np.exp(-beats / (0.12 if out else 1.5)))
    free = v["free"]
    power = 0.7 if v["goes"] < 2 and s.opened < 140 else 1.1  # the first tug only rocks it. It takes a second to get it out
    going = max(s.drive, 0.9 * out)
    dead = 1 - min(1.0, going * 2)  # the engine's off

    # --- the wheels, churning outwards
    if ear.kick:
        v["jolt"] = 1.0
        v["dig"] = min(1.0, v["dig"] + 0.03)
    v["jolt"] *= np.exp(-beats / 0.3)
    v["spin"] += beats * TAU * (0.12 + (0.5 + 1.3 * h.level) * going + 0.6 * free) * k["revs"]
    v["tread"] += beats * (0.05 + (0.35 + 0.8 * h.level) * going + 0.9 * free) * k["revs"]
    idx = v["front"]
    ax, ay = np.abs(x[idx]) - 0.55, y[idx] - (-0.52 - 0.22 * v["dig"] - 0.16 * v["jolt"])
    r = np.hypot(ax, ay)
    size = 1.08 + 0.22 * free
    spokes = (np.cos(7 * np.arctan2(ay, ax) - v["spin"]) > 0.3) & (r < size)
    rim = (np.abs(r - size) < 0.06)
    lit = spokes * (0.34 + 0.55 * h.level * going + 0.2 * v["jolt"]) + rim * 0.5
    lit *= 1 + 0.35 * free * (power > 0.9)
    rgb[idx] += c["khaki"] * (lit * awake * (1 - 0.6 * dead))[:, None]
    # the tyres behind them, tread running along the floor, and along the roof once it's loose
    idx = v["sides"]
    ribs = ((z[idx] * 1.15 - v["tread"]) % 1.0) < 0.32
    lit = ribs * np.where(v["low"], 0.42 + 0.3 * h.level, 0.6 * free * (power > 0.9))
    rgb[idx] += c["khaki"] * (lit * awake * (0.25 + 0.75 * going))[:, None]
    idx = v["back"]
    rgb[idx] += c["mud"] * ((np.abs(np.abs(x[idx]) - 0.5) < 0.28) * 0.5 * awake * going)[:, None]

    # --- clods: flicked up the posts, sticking, then sliding
    if ear.kick and going > 0.3 or snatch:
        reach = 0.5 + 1.5 * min(1.0, 0.35 + 0.65 * v["dig"] + free)
        for post in (0, 1, 0, 1, int(rng.integers(2, 4))) if out else (0, 1, int(rng.integers(0, 4))):
            v["clods"].append([0.0, post, -1.0 + reach * rng.uniform(0.35, 1.15), rng.uniform(0.07, 0.15)])
        v["clods"] = v["clods"][-24:]
    for clod in v["clods"]:
        clod[0] += beats
        age, post, stop, big = clod
        up = 1 - (1 - min(1.0, age / 0.7)) ** 2
        high = -1.2 + (stop + 1.2) * up - max(0.0, age - 2) * (0.24 if out else 0.03)
        near = np.abs(v["py"][post] - high) < big * (1.6 - 0.6 * up)
        glow = (1.1 if age < 0.7 else 0.7) * np.clip(1.3 - age / 12, 0, 1)
        rgb[v["posts"][post][near]] = c["mud"] * (glow * k["mud"] * awake)
    v["clods"] = [clod for clod in v["clods"] if clod[0] < 15]

    # --- the lurch: a bar of mud from the back to the front along every side rail, then a burst
    if out and ear.beat and not snatch:
        v["lurch"].append(0.0)
    for i, age in enumerate(v["lurch"]):
        at = -1.5 + 3.4 * (age / 0.75) ** 1.6
        idx = v["sides"]
        behind = at - z[idx]
        bar = (behind > 0) & (behind < 0.75)
        rgb[idx[bar]] = (c["strap"] * 0.35 + c["mud"] * 0.75) * (awake * power)
        if age > 0.62:
            hit = max(0.0, 1 - (age - 0.62) / 0.8)
            for post, py in zip(v["posts"][:2], v["py"]):
                crest = -1.3 + 2.0 * (1 - hit * hit)
                rgb[post[(py < crest) & (py > crest - 0.6)]] += c["mud"] * (hit * 1.2 * awake * power)
        v["lurch"][i] = age + beats
    v["lurch"] = [age for age in v["lurch"] if age < 1.42][-3:]
    rgb[v["ruts"]] *= 1 - free

    # --- the strap along the top: a sag that sways, or dead straight and humming
    v["slack"] += ((1 - out) - v["slack"]) * (1 - np.exp(-beats / (0.06 if out else 2)))
    v["sway"] += beats
    v["twang"] = max(v["twang"] * np.exp(-beats / 1.5), 0.55 * ear.thump * out)
    idx = v["top"]
    show = max(free, dead, 0.0)
    if show > 0.02:
        u = x[idx] / 1.3
        sag = 1.24 - 0.30 * v["slack"] * (1 - u * u) + 0.05 * v["slack"] * np.sin(TAU * v["sway"] / 8 + 2 * u)
        line = np.abs(y[idx] - sag) < 0.09 + 0.25 * free
        hum = 1 - 0.45 * v["twang"] * (np.sin(9 * u + v["sway"] * TAU * 2) > 0)
        rgb[idx] += c["strap"] * (line * hum * (0.45 + 0.6 * free * power) * show * k["strap"] * awake)[:, None]
    if free > 0.05 and v["goes"] % 2 == 0:  # hitched to the corners as well
        for post in v["posts"][:2]:
            tight = (y[post] > 1.3 - 2.6 * min(1.0, v["ago"] / 0.5)) & (np.abs(z[post]) > 1.2)
            rgb[post] += c["strap"] * (tight * 0.5 * free * (0.5 + 0.5 * ear.thump) * k["strap"] * awake)[:, None]

    # --- the tail-lamps, over everything
    if ear.snap and going > 0.3:
        v["flare"] = 1.0
    v["flare"] = 1.0 if f.pad["brakes"].held else v["flare"] * np.exp(-beats / 0.45)
    wide = 0.24 + 0.24 * v["flare"]
    where = np.abs(np.abs(x[idx]) - 0.95) < wide * min(1, power) if out else np.abs(x[idx] - 0.72) < wide + 0.1
    glow = 0.6 + 0.6 * v["flare"]
    rgb[idx] = np.where(where[:, None], c["lamp"] * (glow * max(awake, 0.4)), rgb[idx])
    f.light("snatch", c["strap"], 0.3 + 0.7 * free)
