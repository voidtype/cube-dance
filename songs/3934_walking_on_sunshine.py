"""A mountain town that gets no sun all winter puts mirrors on the ridge, and everyone runs for the light.

The back and sides of the cube are the mountain, in cobalt shade under a jagged ridge line. The front is the
town: a loop of street along the floor, up the posts and over the top. A mirror sends down one neat square of
gold that wanders along it, and little grey townsfolk scamper after it and go apricot when they get in.

When the band is going every mirror swings round. Gold squares land on the beat like stepping stones, the
townsfolk hop from one to the next, claps make every square jump bigger, and the horns throw extra ones, higher for
higher notes. Two shafts of light swing across the front from the top corners. The drop scatters squares outwards
from the middle of the floor while the shadow sinks down the mountain and the sky behind it goes coral.
Every eight bars the stones fall another way: along the street, up in pairs, raining down the posts, or a
race all the way round.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Walking On Sunshine", "artist": "Katrina & The Waves", "bpm": 109.97, "seconds": 238}
SWATCHES = {"gold": "#ff9200", "glare": "#ffe08a", "shade": "#1426c8", "grey": "#7486b8", "apricot": "#ff5a1e", "coral": "#ff3f4a"}
KNOBS = {"stones": Knob(1.0, 0.5, 1.5), "mountain": Knob(1.0, 0.0, 1.6)}
PADS = {"stone": Pad("fire", "gold"), "mirrors": Pad("fire", "glare")}
FOLK = 9
W = 1.16  # half the street's width
LOOP = 8 * W


def _street(q):
    """A place on the front loop, from the middle of the floor, right, up, over and back down."""
    q = np.asarray(q, float) % LOOP
    x = np.interp(q, [0, W, 3 * W, 5 * W, 7 * W, 8 * W], [0, W, W, -W, -W, 0])
    y = np.interp(q, [0, W, 3 * W, 5 * W, 7 * W, 8 * W], [-W, -W, W, W, -W, -W])
    return x, y


def _way(a, b):
    """The short way round from a to b."""
    return (b - a + LOOP / 2) % LOOP - LOOP / 2


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    x, y, z = xyz.T
    front = z > 0.95
    round_ = np.arctan2(x, -z)  # 0 at the middle of the back
    peaks = 0.45 * np.abs((round_ * 1.9 + 0.3) % 2 - 1) + 0.22 * np.abs((round_ * 4.3) % 2 - 1)
    return {
        "hero": Hero("stab", 350, 2000), "score": Score(fade=False),
        "x": x, "y": y, "z": z, "front": front, "peaks": peaks.astype(np.float32),
        "town": np.where(front, 1.0, np.where(z < -0.95, 0.4, 0.0)).astype(np.float32),
        "tilt": [np.arctan2(1.25 - y, 1.25 + k * x)[front] for k in (1, -1)],
        "near": np.flatnonzero(front), "seen": np.flatnonzero(front | (z < -0.95)),
        "rng": cube.rng, "folk": cube.rng.random(FOLK) * LOOP, "pace": 0.8 + 0.5 * cube.rng.random(FOLK),
        "warm": np.zeros(FOLK), "stones": [], "next": 0, "wander": 0.0, "sun": 0.0, "hop": 9.0, "clap": 0.0,
        "ridge": 0.5, "swing": 0.0, "sky": 0.0, "go": 0.0, "burst": 9.0, "thrown": 9.0,
    }


def _throw(s, q, late=0.0, fall=0.0, life=4.5):
    s["stones"].append([float(q) % LOOP, -late, fall, life])
    del s["stones"][:-10]


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    o = s["score"].follow(f, h)
    ear, x, y, z, rng = o.ear, s["x"], s["y"], s["z"], s["rng"]
    beats = f.dt / o.span
    if f.discontinuity:
        s["stones"].clear()
        s.update(go=0.0, burst=9.0, sky=0.0, clap=0.0)
    alive = min(1.0, 3 * f.energy)
    s["go"] += (o.drive - s["go"]) * (1 - np.exp(-beats / (0.3 if o.drive > s["go"] else 1.5)))
    go = s["go"]
    playing = go > 0.35
    hush = float(np.clip(o.togo / 6, 0, 1))  # clouds before a chorus: back to one square
    for name in ("hop", "burst", "thrown"):
        s[name] = min(9.0, s[name] + beats)
    s["swing"] += beats
    s["clap"] = 1.0 if ear.snap and playing else s["clap"] * np.exp(-beats / 0.35)

    # --- where the light lands --------------------------------------------------------
    if o.drop or f.pad["mirrors"].pressed:
        s["burst"], s["sky"], s["next"] = 0.0, 1.0, 0
        s["stones"].clear()
        for k in range(4):
            for way in (1, -1):
                _throw(s, way * (0.45 + 1.05 * k), 0.25 * k, 0.0, 6.0)
    scene = (o.scene + max(0, o.drops - 1)) % 4
    if ear.beat:
        s["hop"] = 0.0
        s["next"] += 1
        n = s["next"]
        if playing and hush > 0.9 and s["burst"] > 3 and (o.storm > 0.4 or n % 2 == 0):
            if scene == 0:  # along the street, there and back
                _throw(s, (np.abs(n % 16 - 8) / 8 - 0.5) * 6.2)
            elif scene == 1:  # in pairs, up from the middle
                for way in (1, -1):
                    _throw(s, way * (0.4 + 0.95 * (n % 5)), 0, 0, 3.0)
            elif scene == 2:  # raining down the posts
                _throw(s, (1 if n % 2 else -1) * (0.9 + 0.35 * (n % 3)), 0, 2.4)
            else:  # a race right round
                _throw(s, n * 0.9)
                _throw(s, n * 0.9 + LOOP / 2)
    if h.note and playing and hush > 0.9 and s["thrown"] > 0.9:
        s["thrown"] = 0.0
        _throw(s, (1 if s["next"] % 2 else -1) * (0.3 + 4.0 * float(np.clip(h.pitch, 0, 1))), 0, 0, 2.0)
    if f.pad["stone"].pressed:
        _throw(s, rng.random() * LOOP)
    s["wander"] += beats * 0.12
    s["sun"] = 1.5 * W * np.sin(s["wander"] * 1.7) + 0.5 * W * np.sin(s["wander"] * 4.1)

    # --- the mountain ---------------------------------------------------------------------
    s["sky"] *= np.exp(-beats / 5)
    want = 0.62 - 0.55 * s["sky"] + 0.10 * ear.rumble * go
    s["ridge"] += (want - s["ridge"]) * (1 - np.exp(-beats / 0.6))
    line = -1.35 + 2.0 * s["ridge"] + s["peaks"]
    behind = ~s["front"]
    below = behind & (y < line - 0.07)
    rim = behind & (np.abs(y - line) < 0.07)
    much = f.knob["mountain"] * alive
    rgb += (below * (0.10 + 0.36 * go * ear.thump**2 * (0.4 + 0.6 * hush)) * much)[:, None] * c["shade"]
    rgb += (rim * (0.25 + 0.35 * go * hush) * much)[:, None] * c["grey"]
    rgb += ((behind & (y > line + 0.07) & (y < line + 0.75)) * 0.6 * s["sky"] * much)[:, None] * c["coral"]

    # --- shafts from the mirrors on the top corners -----------------------------------------
    glint = 0.35 + 0.65 * max(s["clap"], 1 - s["burst"] / 4 if s["burst"] < 4 else 0)
    if playing:
        for k, tilt in enumerate(s["tilt"]):
            to = np.pi / 4 + 0.62 * np.sin(np.pi * (s["swing"] / 8 + 0.5 * k))
            shaft = np.clip(1.6 - np.abs(tilt - to) / 0.055, 0, 1)
            rgb[s["near"]] += (shaft * (0.30 + 0.45 * s["clap"]) * go * hush * alive)[:, None] * c["gold"]
    mirror = (np.abs(x) > 1.0) & (y > 1.0) & (z > 0.95)
    rgb += (mirror * glint * (0.15 + 0.6 * go) * alive * hush * (np.abs(x) + y > 2.38))[:, None] * c["glare"]

    # --- the squares of sun --------------------------------------------------------------------
    seen = s["seen"]
    tx, ty = x[seen], y[seen]
    light = np.zeros(len(seen), np.float32)
    spots = []
    for stone in s["stones"]:
        stone[1] += beats
        age = stone[1]
        if age < 0:
            continue
        q = stone[0]
        if stone[2]:  # still coming down the post
            q = np.sign(_way(0, q)) * (abs(_way(0, q)) + stone[2] * max(0.0, 1 - age) ** 2)
        spots.append((q, age, stone[3]))
    s["stones"] = [v for v in s["stones"] if v[1] < v[3]]
    lone = 1.0 - go * hush if playing else 1.0
    if lone > 0.1:
        spots.append((s["sun"], 1.0, None))
    for q, age, life in spots:
        sx, sy = _street(q)
        if life is None:
            half, bright = 0.30 + 0.05 * h.level, 0.85 * lone
        else:
            fade = float(np.clip((life - age) / 1.2, 0, 1))
            half = (0.24 + 0.10 * max(0.0, 1 - 2.5 * age) + 0.09 * s["clap"]) * f.knob["stones"] * (0.5 + 0.5 * fade)
            bright = (0.62 + 0.38 * max(0.0, 1 - age)) * fade
        square = (np.abs(tx - sx) < half) & (np.abs(ty - sy) < half)
        light = np.maximum(light, square * bright)
    light *= s["town"][seen] * alive
    hot = np.clip(light * 1.6 - 0.9, 0, 1) * (0.35 + 0.65 * h.level)
    lit = light > 0.05
    rgb[seen] = rgb[seen] * (1 - lit)[:, None] + light[:, None] * c["gold"] + (hot * 0.6)[:, None] * c["glare"]

    # --- the townsfolk ------------------------------------------------------------------------------
    folk = s["folk"]
    if spots:
        at = np.array([v[0] for v in spots])
        ways = _way(folk[:, None], at[None])
        cost = np.abs(ways) + 0.25 * np.array([0 if v[2] is None else v[1] for v in spots])  # fresh ones look better
        pick = cost.argmin(axis=1)
        gap = ways[np.arange(FOLK), pick] + 0.20 * (np.arange(FOLK) % 3 - 1)
        dash = max(0.0, 1 - s["hop"] * 1.6) if playing else 0.35  # they go in hops, on the beat
        folk += np.clip(gap, -1, 1) * np.minimum(1, 4.0 * dash * beats) * s["pace"]
        folk %= LOOP
        s["warm"] += ((np.abs(ways).min(axis=1) < 0.34) - s["warm"]) * (1 - np.exp(-beats / 0.3))
    jump = 0.20 * np.sin(np.pi * min(1.0, s["hop"] / 0.6)) * (0.3 + 0.7 * go)
    fx, fy = _street(folk)
    side = np.abs(fx) > W - 0.02
    fx = fx - np.sign(fx) * side * jump * 0.8
    fy = fy + ~side * jump * np.where(fy < 0, 1, -1)
    street = s["near"]
    near = np.square(x[street, None] - fx.astype(np.float32)) + np.square(y[street, None] - fy.astype(np.float32))
    who = near.argmin(axis=1)
    gap = near[np.arange(len(street)), who]
    rgb[street[gap < 0.19**2]] = 0  # a gap round each one, so they stand out in the sun
    dot = gap < 0.125**2
    w = s["warm"][who[dot]][:, None]
    rgb[street[dot]] = (c["grey"] * 0.7 * (1 - w) + c["apricot"] * w) * alive
    np.clip(rgb, 0, 1, out=rgb)
