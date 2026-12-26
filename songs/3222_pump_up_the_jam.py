"""Pumping up a jar of jam. A cobalt foot pump along the bottom squashes flat on every kick, and each stamp
shoves the jam a finger higher up the posts and bulges it out rounder, pale seeds drifting through it, under a
gingham lid that jumps a check on every clap. Each sung word is a fat gold seed shot up through the jam. After
a few bars the lid splits and jam lobs over every side and runs down. The foot never stops: the next jar is
raspberry, slow, one side and then the other by turns, then blackcurrant.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pump Up The Jam - Edit", "artist": "Technotronic, Felly", "bpm": 124.76, "seconds": 215}
SWATCHES = {"strawberry": "#ff1020", "raspberry": "#ff0a6e", "currant": "#8a14ff", "cobalt": "#0a3cff",
            "flat": "#58b4ff", "seed": "#ffb428", "cloth": "#fff4ea"}
JAMS = ("strawberry", "raspberry", "currant")


def setup(cube):
    at = Place(cube)
    x, y, z = (cube.xyz / 1.35).T.astype(np.float32)
    rail = np.minimum(np.abs(x), np.abs(z))               # 0 in the middle of a top rail, 1 at a post
    near = z > -0.72
    level = np.abs(y) > 0.72
    path = np.where(y > 0.72, rail, np.where(y < -0.72, 3 - rail, 1 + (0.86 - y) / 1.72))  # down from the lid
    along = np.where(np.abs(x) < np.abs(z), x, z)
    inner = np.maximum(np.abs(x), np.abs(z))
    row = (np.where(np.abs(x) < np.abs(z), np.abs(z), np.abs(x)) > 0.86).astype(int) + (y > 0.86)
    return {"voice": Hero("voice", 280, 1400), "score": Score(), "x": x, "y": y, "z": z, "near": near,
            "post": ~level, "lid": (y > 0.72) & near, "foot": (y < 0) & (z > 0.72), "path": path.astype(np.float32),
            "along": along, "inner": inner, "row": row, "lane": at.lane.astype(np.float32),
            "round": (1 - 0.7 * y * y).astype(np.float32),
            "pumps": 0, "jar": 0, "fill": np.zeros(2), "squash": 0.0, "press": 0.0, "cloth": 0, "jump": 0.0,
            "burst": 99.0, "spill": 0, "drift": 0.0, "seeds": []}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["voice"]
    s = q["score"].follow(f, h)
    e, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q["seeds"].clear()
        q.update(burst=99.0, squash=0.0, press=0.0)
    loud = max(s.drive, s.storm)
    alive = min(1.0, 4 * f.energy)
    q["burst"] += beats
    q["drift"] += beats * 0.25
    q["squash"] *= np.exp(-beats / 0.38)
    q["jump"] *= np.exp(-beats / 0.3)
    q["press"] *= np.exp(-beats / 0.6)
    kind = q["jar"] % 3
    need = 32 if kind == 1 else 16
    if e.kick or e.beat and loud > 0.4:
        if q["squash"] < 0.4:
            q["squash"] = q["press"] = 1.0
    if e.beat and loud > 0.35:
        q["pumps"] += 1
    if e.snap:
        q["cloth"] += 1
        q["jump"] = 1.0
    if q["pumps"] >= need or s.drop and q["pumps"] > 6:
        q["spill"] = kind
        q["pumps"], q["burst"] = 0, 0.0
        q["jar"] += 1
        q["fill"][:] = 0.0
    n = q["pumps"]
    goal = np.full(2, n / (need - 2.0))
    if q["jar"] % 3 == 1:                                 # left, right, left, right
        goal = np.array([(n + 1) // 2, n // 2]) * 2 / (need - 2.0)
    if loud < 0.35:
        q["fill"] *= np.exp(-beats / 24)                  # nobody pumping: it sinks back
        goal = np.maximum(q["fill"], 0.25)
    q["fill"] += (np.minimum(goal, 1.0) - q["fill"]) * (1 - np.exp(-beats / 0.12))
    tight = float(q["fill"].max())
    last = n >= need - 2 and loud > 0.35                  # the last two beats: it holds its breath
    x, y = q["x"], q["y"]
    jam = c[JAMS[q["jar"] % 3]]

    # --- jam
    side = (x > 0).astype(int)
    high = -0.50 + 1.28 * q["fill"][side] + 0.10 * q["press"] * np.cos(3 * x)
    belly = 0.80 + 0.30 * (0.35 + 0.65 * tight + 0.3 * q["press"]) * q["round"]
    inside = q["post"] & q["near"] & (y < high) & (q["inner"] < belly)
    skin = inside & (y > high - 0.16)
    m = inside * (0.55 + 0.25 * q["press"]) + skin * 0.35
    if last:
        m = m * 0.35
    rgb += (m * (0.35 + 0.65 * alive))[:, None] * jam
    v = y * 4 - q["drift"] * 1.5 + 5 * q["lane"]
    cell = np.floor(v)
    seed = inside & (np.abs(v - cell - 0.5) < 0.16) & ((cell * 0.618 + q["lane"] * 7.3) % 1 < 0.45)
    rgb[seed] = c["seed"] * (0.25 if last else 0.75)

    # --- the lid: white checks that shift on each clap, red between them when it strains
    open_ = float(np.clip(1 - q["burst"] / 6, 0, 1)) if q["burst"] < 6 else 0.0
    shut = np.abs(q["along"]) > 1.3 * open_ if open_ else True
    check = (np.floor(q["along"] * 5 + 50).astype(int) + q["row"] + q["cloth"]) % 2 == 0
    lid = q["lid"] & shut
    white = 0.22 + 0.55 * q["jump"]
    if last:
        white *= 0.4
    rgb += (lid & check)[:, None] * c["cloth"] * white * (0.4 + 0.6 * alive)
    strain = np.clip(tight - 0.55, 0, 1) * 2 * (0.3 + 0.7 * q["press"]) * (0.4 if last else 1.0)
    rgb += (lid & ~check)[:, None] * jam * strain

    # --- the foot pump: a tall ribbed block that goes flat on the kick
    flat = q["squash"]
    top = -0.58 - 0.28 * min(1.0, 1.3 * flat)
    ribs = (y - top) * (5 + 6 * flat) % 1 < 0.62
    pump = q["foot"] & (y < top)
    rgb[pump] = 0
    blue = c["cobalt"] * (0.40 + 0.4 * flat) + (c["flat"] - c["cobalt"]) * flat * 0.8
    rgb += (pump & (ribs | (flat > 0.5)))[:, None] * blue * (0.35 + 0.65 * alive)

    # --- the lid bangs open: jam over every side, running down each strip at its own speed
    b = q["burst"]
    if b < 6:
        pace = 0.75 + 0.6 * q["lane"]
        reach, tail = 3.4 * (1 - np.exp(-b * 1.1)) * pace, np.maximum(0, b - 1.5) * 1.0 * pace
        wet = q["near"] & (q["path"] < reach) & (q["path"] >= tail) & (q["lane"] < 0.80 - 0.10 * b)
        lip = wet & (q["path"] > reach - 0.35)
        spilt = c[JAMS[q["spill"]]]
        rgb[wet] = spilt * max(0.45, 1 - 0.09 * b)
        rgb[lip] = spilt * 0.6 + c["seed"] * 0.4
    rgb *= s.light

    # --- the words: fat gold seeds shot up the front posts and out along the lid
    if h.note:
        q["seeds"].append(0.0)
        del q["seeds"][:-3]
    q["seeds"][:] = [a + beats for a in q["seeds"] if a < 1.6]
    for a in q["seeds"]:
        d = np.abs(q["path"] - (2.6 - 2.3 * a))
        dot = (d < 0.13) & (q["z"] > 0.72)
        rgb[dot] = c["seed"] * (1 - 0.3 * a) * s.hero_light
