"""Oil and vinegar in one jar. Gold floats on top, dark plum lies underneath, and a pale wobbling line between
them is the one thing neither will cross. The jar rocks with the beat, the bass makes the line slop about, and
every sung note lets a drop of oil go, which rises up the posts. A drop shakes the jar: both liquids
break into beads, gold rushing up while plum sinks through it, and over eight bars the beads fatten, join and
sort themselves back into two. The first time the jar stands upright. The second time it's lying on its side,
so gold ends up left and plum right. The third time it never stops turning over."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Way We Are", "artist": "Kove, Melissa Steel", "bpm": 130.0, "seconds": 201}
SWATCHES = {"oil": "#ffa200", "vinegar": "#9c0c78", "line": "#fff0c0"}


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    axis = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)
    along = np.stack((x, y, z), 1)[np.arange(cube.n), axis]
    lane = cube.rng.random(12)[at.edge].astype(np.float32)
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "x": x, "y": y, "z": z, "axis": axis,
            "along": along, "lane": lane, "post": (np.abs(x) > .8) & (np.abs(z) > .8), "front": z > 0,
            "ph": 0.0, "roll": 0.0, "slosh": 0.0, "push": 0.0, "flow": 0.0, "time": 0.0, "sort": 1.0,
            "wob": 0.1, "kick": 0.0, "snap": 0.0, "drops": [], "side": 0}


def put(rgb, colour, amount):
    rgb += np.asarray(amount, np.float32)[:, None] * colour


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    db = dt / s.span
    if f.discontinuity:
        q["drops"].clear()
        q.update(sort=1.0, slosh=0.0, push=0.0)
    if s.drop:
        q.update(ph=0.0, sort=0.0)
    q["ph"] += db
    if ear.beat:
        q["ph"] += .5 * (round(q["ph"]) - q["ph"])
    n = int(q["ph"] + .08)
    alive = min(1.0, 3 * f.energy)
    hush = float(np.clip((8 - s.togo) / 6, 0, 1)) if s.togo < 8 else 0.0
    drive = s.drive * (1 - hush)
    q["kick"] = 1.0 if ear.beat else q["kick"] * np.exp(-db / .4)
    q["snap"] = 1.0 if ear.snap else q["snap"] * np.exp(-db / .45)
    kick, snap = q["kick"] * drive, q["snap"] * drive

    # Shaken every sixteen bars while the chorus rages, left to settle in between
    shaken = s.since < 32 or s.storm > .7 and (n // 32) % 2 == 0
    goal = (n % 32) / 30 if shaken else 1.0
    q["sort"] += (min(1.0, goal) - q["sort"]) * (1 - np.exp(-db / .5))
    sort = q["sort"] ** 1.3

    # Which way is up. The jar lies down for the second drop and keeps rolling for the third
    turn = 2 * np.pi / 32
    if s.drops >= 3 and drive > .4:
        q["roll"] += db * turn
    else:
        base = np.pi / 2 if s.drops == 2 and s.calm < 4 else 0.0
        gap = (base - q["roll"] + np.pi) % (2 * np.pi) - np.pi
        q["roll"] += gap * (1 - np.exp(-db / 2.5))
    # Each kick shoves the jar to the other side and it swings back, like a real jar would
    if ear.beat and drive > .4:
        q["side"] = 1 - q["side"]
        q["push"] += (1 if q["side"] else -1) * .85
    step = min(db, .1)
    q["push"] += (-3.2 * q["slosh"] - 1.1 * q["push"]) * step
    q["slosh"] = float(np.clip(q["slosh"] + q["push"] * step, -.75, .75))
    roll = q["roll"] + q["slosh"]
    x, y, z = q["x"], q["y"], q["z"]
    up = x * -np.sin(roll) + y * np.cos(roll) + .16 * np.sin(q["time"] * .7) * z
    flat = x * np.cos(roll) + y * np.sin(roll)

    # The line between them
    q["time"] += db * (.5 + 1.2 * ear.rumble)
    q["wob"] += (.07 + .24 * ear.rumble * drive + .10 * h.level - q["wob"]) * (1 - np.exp(-db / .4))
    t = q["time"]
    wave = q["wob"] * (.6 * np.sin(2.6 * flat + 1.7 * z + 2.1 * t) + .5 * np.sin(4.7 * z - 1.9 * flat - 1.6 * t))
    depth = up - wave

    # Two liquids: how much of each belongs here. Shaken, it's an even mix. Settled, it's two bands.
    thick = (.32 + .10 * drive) * (1 - .7 * hush)
    oil_deep = thick * (.8 + .7 * snap + .25 * h.level) + 3 * (1 - sort)
    vin_deep = thick * (.8 + .75 * kick) + 3 * (1 - sort)
    oil_own = np.clip(depth * 14, 0, 1) * (depth < oil_deep)
    vin_own = np.clip(-depth * 14, 0, 1) * (-depth < vin_deep)
    mixed = .27 * (1 - sort)
    oil_fat = mixed + sort * oil_own * 1.05
    vin_fat = mixed + sort * vin_own * 1.05
    if sort > .97:
        oil, vin = oil_own, vin_own
    else:
        q["flow"] += db * (.22 + .55 * q["kick"] * drive)
        # Beads climb or sink along whichever way the jar's up points on each rail
        lift = np.array([-np.sin(roll), np.cos(roll), .35])[q["axis"]]
        way = np.where(lift >= 0, 1.0, -1.0)
        beads = q["along"] * 1.7 + q["lane"]
        a = (beads - way * q["flow"]) % 1
        b = (beads + .5 + way * q["flow"] * .8) % 1
        oil = np.abs(a - .5) * 2 < oil_fat
        vin = (np.abs(b - .5) * 2 < vin_fat) & ~oil
        mid = np.abs(a - .5) * 2 < oil_fat * .35  # a glint in each gold bead
        put(rgb, c["line"], mid * (1 - sort) * .5)
    put(rgb, c["oil"], oil * (.5 + .25 * h.level + .2 * snap + .4 * (1 - sort)))
    put(rgb, c["vinegar"], vin * (.6 + .4 * kick + .35 * (1 - sort)))
    # They never touch: a dark gap with the line inside it
    near = np.abs(depth)
    keep = 1 - sort * (near < .085)
    rgb *= np.asarray(keep, np.float32)[:, None]
    rgb *= s.light * alive

    put(rgb, c["line"], (near < .05) * sort * (.45 + .55 * h.level) * s.hero_light * alive * (1 - .4 * hush))
    # Sung notes let go of drops of oil
    if h.note:
        q["drops"] = q["drops"][-5:] + [[0.0, h.pitch]]
    live = []
    for d in q["drops"]:
        d[0] += db
        if d[0] < 3:
            live.append(d)
            here = np.abs(up - (.1 + .5 * d[0])) < .075 + .05 * d[1]
            put(rgb, c["line"], here * q["post"] * (1 - d[0] / 3.2) * s.hero_light * alive * (.6 + .4 * q["front"]))
    q["drops"] = live
    np.minimum(rgb, 1, out=rgb)
