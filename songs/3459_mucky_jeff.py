"""A ute bogged to the axles in a wet paddock. Two back wheels sit low in the front face, dull khaki
spokes churning outwards as hard as the bass revs them and getting nowhere. Every kick digs them a
finger deeper and flicks brown clods up the posts, where they stick. One red tail-lamp glows over
the mess and flares on the snare. When the engine cuts out the wheels coast to a stop, and there's
just the lamp and a slack orange strap, hanging in a sag along the top and swaying. As the low end
creeps back the strap takes up the slack and the second tail-lamp comes on.

The drop is the first full-weight kick after that. The strap goes dead straight, the posts are wiped
black for half a beat, and then the whole lot lurches out: solid, wide slabs of red-brown mud race up
the posts, one a beat, more tear along the side rails at you, and two black ruts stay cut through the
floor. Later on the strap pulls down the corners as well.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "10 Mucky Jeff", "artist": "", "bpm": 130, "seconds": 229}
SWATCHES = {"khaki": "#b08a38", "mud": "#8a3c0c", "clay": "#ac1e08", "strap": "#ff4a00", "lamp": "#ff0010"}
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
    pillars = np.concatenate(posts)
    ruts = np.flatnonzero((np.abs(np.abs(x) - 0.62) < 0.13) & (y < -0.93))
    return {"hero": Hero("bass", 45, 260), "score": Score(fade=False), "at": Place(cube), "x": x, "y": y, "z": z,
            "front": front, "sides": sides, "low": y[sides] < 0, "back": back, "top": top, "posts": posts, "py": [y[p] for p in posts], "ruts": ruts, "rail": front[y[front] < -0.93],
            "pillars": pillars, "py_all": y[pillars], "ahead": z[pillars] > 0,
            "clods": [], "spin": 0.0, "tread": 0.0, "dig": 0.0, "jolt": 0.0, "slack": 1.0, "twang": 0.0, "lurch": [],
            "flare": 0.0, "two": 0.0, "slow": 0.0, "peak": 1e-3, "rest": 0.0, "run": 0.0, "arm": -1.0, "strain": 0.0, "race": 0.0, "out": False, "free": 0.0, "ago": 99.0, "goes": 0,
            "sway": 0.0, "rng": cube.rng}


def weight(audio):
    """The low end alone, as loud as it really is."""
    if audio.wave is None or len(audio.wave) < 32:
        return audio.bass * 0.3
    total = np.cumsum(np.mean(audio.wave, axis=1, dtype=np.float64))
    n = len(total) // 16
    return float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, v["rng"]
    if f.discontinuity:
        v["clods"], v["lurch"], v["out"], v["free"] = [], [], False, 0.0
        v["two"] = v["slow"] = v["dig"] = v["rest"] = v["strain"] = 0.0
        v["arm"] = -1.0
        v["ago"] = 99.0
    x, y, z = v["x"], v["y"], v["z"]
    awake = min(1.0, 0.25 + 2.5 * f.energy)

    # How hard it's being driven, from the low end alone. The first full-weight kick after a rest is the snatch.
    low = weight(f.audio)
    v["two"] += (low - v["two"]) * (1 - np.exp(-beats / 2))
    v["peak"] = max(low, v["peak"] * np.exp(-beats / 600), 1e-3)
    v["ago"] += beats
    full = low > max(0.45 * v["peak"], 0.05)
    rested, v["rest"] = v["rest"], 0.0 if full else v["rest"] + beats
    v["run"] = v["run"] + beats if v["rest"] < 2.5 and not v["out"] else 0.0
    hit = v["run"] > 12 and ear.beat or full and rested >= 8 and (v["goes"] > 0 or low > 0.1)
    # The very first go: it leans on the strap for a few beats, second lamp on, before it lets go
    if v["arm"] >= 0:
        v["arm"] += beats
    elif v["goes"] == 0 and s.opened >= 40 and v["two"] > 1.75 * v["slow"]:
        v["arm"] = 0.0
    v["slow"] += (v["two"] - v["slow"]) * (1 - np.exp(-beats / 14))
    first = v["goes"] == 0 and (v["arm"] > 2.5 and ear.kick or s.opened > 90 and ear.beat and v["rest"] < 1)
    deck = s.drop and f.track is not None and f.track.phrase is not None and v["ago"] > 8
    snatch = hit or first or deck or f.pad["snatch"].pressed
    if snatch:
        v["out"], v["ago"], v["twang"], v["rest"], v["strain"] = True, 0.0, 1.0, 0.0, 0.0
        v["goes"] += 1
        v["race"] = 0.0
        v["clods"] = []
        v["lurch"].append(0.0)
    elif v["out"] and v["rest"] > 5 and v["ago"] > 8:
        v["out"], v["dig"] = False, 0.0
    out = v["out"]
    if not out and v["goes"] and v["rest"] > 6 and ear.rumble > 0.8:
        v["strain"] = 1.0
    v["strain"] *= np.exp(-beats / 8)
    strain = 0.0 if out else max(v["strain"], 1.0 * (v["arm"] >= 0 and v["goes"] == 0))
    push = 1 - 0.8 * float(np.clip((v["rest"] - 1.5) / 2, 0, 1))  # it sags the moment the weight goes
    v["free"] += (out - v["free"]) * (1 - np.exp(-beats / (0.12 if out else 1.2)))
    free = v["free"]
    power = 1.1 * push
    going = max(s.drive * (not out), 0.9 * out * push, 0.45 * strain)
    dead = 1 - min(1.0, going * 2)  # the engine's off

    # --- the wheels, churning outwards
    if ear.kick:
        v["jolt"] = 1.0
        v["dig"] = min(1.0, v["dig"] + 0.03)
    v["jolt"] *= np.exp(-beats / 0.3)
    v["spin"] += beats * TAU * (0.12 + (0.5 + 1.3 * h.level) * going + 0.6 * free) * k["revs"]
    v["tread"] += beats * (0.05 + (0.35 + 0.8 * h.level) * going + 0.9 * free) * k["revs"]
    idx = v["rail"] if out else v["front"]  # once it's loose the posts belong to the mud
    ax, ay = np.abs(x[idx]) - 0.55, y[idx] - (-0.52 - 0.22 * v["dig"] - 0.16 * v["jolt"])
    r = np.hypot(ax, ay)
    size = 1.08 + 0.22 * free
    spokes = (np.cos(7 * np.arctan2(ay, ax) - v["spin"]) > 0.3) & (r < size)
    rim = (np.abs(r - size) < 0.06)
    lit = spokes * (0.34 + 0.55 * h.level * going + 0.2 * v["jolt"]) + rim * 0.5
    lit *= 1 + 0.35 * free
    rgb[idx] += c["khaki"] * (lit * awake * (1 - 0.6 * dead))[:, None]
    # the tyres behind them, tread running along the floor, and along the roof once it's loose
    idx = v["sides"]
    ribs = ((z[idx] * 1.15 - v["tread"]) % 1.0) < 0.32
    lit = ribs * np.where(v["low"], 0.42 + 0.3 * h.level, 0.6 * free)
    rgb[idx] += c["khaki"] * (lit * awake * (0.25 + 0.75 * going))[:, None]
    idx = v["back"]
    rgb[idx] += c["mud"] * ((np.abs(np.abs(x[idx]) - 0.5) < 0.28) * 0.5 * awake * going)[:, None]

    # --- clods: flicked up the posts, sticking, then sliding
    if ear.kick and going > 0.3 and not out:
        reach = 0.5 + 1.5 * min(1.0, 0.35 + 0.65 * v["dig"] + free)
        for post in (0, 1, int(rng.integers(0, 4))):
            v["clods"].append([0.0, post, -1.0 + reach * rng.uniform(0.35, 1.15), rng.uniform(0.07, 0.15)])
        v["clods"] = v["clods"][-24:]
    for clod in v["clods"]:
        clod[0] += beats
        age, post, stop, big = clod
        up = 1 - (1 - min(1.0, age / 0.7)) ** 2
        high = -1.2 + (stop + 1.2) * up - max(0.0, age - 2) * 0.03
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
        rgb[idx[bar]] = c["clay"] * (awake * power)
        v["lurch"][i] = age + beats
    v["lurch"] = [age for age in v["lurch"] if age < 1.42][-3:]
    rgb[v["ruts"]] *= 1 - free

    # --- the mud on the posts: black for half a beat, then wide solid slabs racing up, one a beat
    if out:
        idx = v["pillars"]
        rgb[idx] = 0
        if v["ago"] > 0.5:
            v["race"] += beats * (0.75 + 0.7 * ear.thump) * (0.3 + 0.7 * push)
            climb = (v["py_all"] + 1.3) / 1.05 - v["race"] + 0.5 * ~v["ahead"]
            slab = (climb % 1.0 < 0.66) & (climb < 0)  # nothing above the first one yet
            lit = slab * np.where(v["ahead"], 1.0, 0.6) * ((0.8 + 0.45 * ear.thump) * awake * k["mud"] * push)
            rgb[idx] = c["clay"] * lit[:, None]

    # --- the strap along the top: a sag that sways, or dead straight and humming
    v["slack"] += ((1 - out) * (1 - 0.7 * strain) - v["slack"]) * (1 - np.exp(-beats / (0.06 if out else 2)))
    v["sway"] += beats
    v["twang"] = max(v["twang"] * np.exp(-beats / 1.5), 0.55 * ear.thump * out)
    idx = v["top"]
    show = max(free, dead, strain)
    if show > 0.02:
        u = x[idx] / 1.3
        sag = 1.24 - 0.30 * v["slack"] * (1 - u * u) + 0.05 * v["slack"] * np.sin(TAU * v["sway"] / 8 + 2 * u)
        line = np.abs(y[idx] - sag) < 0.09 + 0.25 * free
        hum = 1 - 0.45 * v["twang"] * (np.sin(9 * u + v["sway"] * TAU * 2) > 0)
        rgb[idx] += c["strap"] * (line * hum * (0.45 + 0.6 * free * power) * show * k["strap"] * awake)[:, None]
    if out and v["ago"] > 16 and (v["goes"] + int(v["ago"] // 64)) % 2 == 0:  # hitched to the corners as well
        for post in v["posts"][:2]:
            tight = (y[post] > 1.3 - 2.6 * float(np.clip(v["ago"] * 2 - 32, 0, 1))) & (np.abs(z[post]) > 1.2)
            rgb[post] += c["strap"] * (tight * 0.35 * free * (0.5 + 0.5 * ear.thump) * k["strap"] * awake)[:, None]

    # --- the tail-lamps, over everything
    if ear.snap and going > 0.3:
        v["flare"] = 1.0
    v["flare"] = 1.0 if f.pad["brakes"].held else v["flare"] * np.exp(-beats / 0.45)
    wide = 0.24 + 0.24 * v["flare"]
    both = out or strain > 0.3
    where = np.abs(np.abs(x[idx]) - 0.95) < wide if both else np.abs(x[idx] - 0.72) < wide + 0.1
    glow = 0.6 + 0.6 * v["flare"]
    rgb[idx] = np.where(where[:, None], c["lamp"] * (glow * max(awake, 0.4)), rgb[idx])
    f.light("snatch", c["strap"], 0.3 + 0.7 * free)
