"""Five black nails drumming on a bar. The top front edge is a lit ivory bar, and five dark gaps are pressed into it,
one for every syllable sung, all five rippling from little finger to thumb on the snare. Under them a tide of claret
leans from post to post in a glass the size of the cube, with a hard ruby line where the surface meets the frame.

Before a chorus the glass drains and the hand lifts. On the drop the hand slaps down flat and the wine jumps out
of the rim in one tall ragged crown, then swings and splashes on every kick. The second chorus stains the bar pink.
For the third the glass is turned over: the wine hangs from the top and the hand drums along the floor.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Black Fingernails, Red Wine", "artist": "Eskimo Joe", "bpm": 124.0, "seconds": 249}
SWATCHES = {"claret": "#c00030", "ruby": "#ff2048", "ivory": "#fff0cc", "stain": "#ff7a94"}
NAILS = np.array([-0.56, -0.28, 0.0, 0.28, 0.56], np.float32)  # little finger to thumb


def setup(cube):
    g = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (g.x, g.y, g.z))
    # The crown's points: each has its own height, and they stand all the way round the rim
    ring = np.asarray(g.around, np.float32) * 20
    point = np.floor(ring).astype(int) % 20
    tall = cube.rng.uniform(0.25, 1.0, 20).astype(np.float32)
    front = z > 0.66
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "x": x, "y": y, "z": z, "point": point, "tall": tall,
            "tooth": 1 - np.abs(2 * (ring % 1.0) - 1), "near": np.where(front, 1.0, np.where(z < -0.66, 0.5, 0.7)).astype(np.float32),
            "thick": np.where(front, 1.0, np.where(z < -0.66, 0.2, 0.28)).astype(np.float32),
            "bars": (np.flatnonzero(front & (y > 0.68)), np.flatnonzero(front & (y < -0.68))),
            "down": np.full(5, 9.0), "queue": [], "next": 0, "quick": 9.0, "level": -0.7, "jump": 0.0, "sway": 0.0,
            "lean": 0.0, "shift": 0, "over": 0.0, "seed": 0}


def render(f, rgb):
    q, c, h = f.state, f.colour, f.state["hero"]
    s = q["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        q["queue"].clear()
        q.update(over=0.0, jump=0.0)
    alive, drive, storm = min(1.0, 4 * f.energy), s.drive, s.storm
    ease = lambda beats: 1 - np.exp(-b / beats)
    hush = float(np.clip((s.togo - 0.5) / 7, 0, 1)) if s.togo < 90 else 1.0
    chorus = storm > 0.7

    # --- the wine -----------------------------------------------------------------------------
    if s.drop:
        q["jump"], q["seed"] = 1.0, q["seed"] + 5
    elif ear.beat and drive > 0.5:
        q["jump"] = max(q["jump"], 0.5 if chorus else 0.18)
        q["seed"] += 5  # a new set of points every time it is knocked
    q["jump"] *= np.exp(-b / (4.0 if s.since < 8 else 0.55))
    q["sway"] += b * np.pi / 4 * (0.5 + 0.5 * drive)  # over to one post and back in eight beats
    to = (-0.72 + 0.34 * drive + 0.42 * storm * drive) * hush - 1.15 * (1 - hush)
    q["level"] += (to - q["level"]) * ease(0.25 if s.since < 1 else 1.5)
    q["lean"] += ((0.16 + 0.34 * drive + 0.12 * ear.rumble * drive) * hush - q["lean"]) * ease(1.0)
    over = float(s.drops >= 3 and s.since < 200)
    q["over"] += (over - q["over"]) * ease(0.3)
    way = -1.0 if q["over"] > 0.5 else 1.0
    x, y = q["x"], q["y"] * way
    swing = float(q["lean"] * np.sin(q["sway"]))
    if chorus and s.scene % 2 == 1 and s.since > 8:  # it piles up on both posts, then heaps in the middle
        tilt = swing * (2 * np.abs(x) - 1) * 1.2
    else:
        tilt = swing * x
    crown = q["tall"][(q["point"] + q["seed"]) % 20] * q["tooth"]
    slop = 0.05 * np.sin(4 * x + 3 * q["z"] + float(2 * q["sway"]))
    surface = float(q["level"]) + tilt + slop + float(q["jump"]) * (0.55 + 1.25 * crown)
    deep = surface - y
    wet = np.clip(deep / 0.03, 0, 1)
    glow = float(alive * (0.65 + 0.2 * drive + 0.35 * ear.thump * drive + 0.45 * storm * drive))
    body = wet * (0.10 + float(0.30 * storm * drive) + 0.85 * np.exp(-np.maximum(deep, 0) / 0.32)) * q["thick"] * glow
    line = np.clip(1.6 - np.abs(deep - 0.05) / float(0.05 + 0.04 * storm), 0, 1) * q["near"] * float(alive * (0.65 + 0.35 * drive))
    rgb += np.multiply.outer(body, c["claret"])
    rgb += np.multiply.outer(line, c["ruby"])

    # --- the hand -------------------------------------------------------------------------------
    q["down"] += b
    q["quick"] += b
    if s.drop:
        q["down"][:], q["queue"] = -0.6, []  # flat, and it stays down a moment
    elif s.since > 2 and hush > 0.5:
        if ear.snap and drive > 0.5 and q["quick"] > 1.5:  # the whole hand, little finger first
            q["queue"], q["quick"] = [[0.17 * k, k] for k in range(5)], 0.0
        elif h.note and not q["queue"]:
            q["down"][q["next"] % 5] = 0.0
            q["next"] += 1
    for tap in q["queue"]:
        tap[0] -= b
        if tap[0] <= 0:
            q["down"][tap[1]] = 0.0
    q["queue"] = [tap for tap in q["queue"] if tap[0] > 0]
    press = np.clip((0.75 - q["down"]) / 0.3, 0, 1)
    wide = 0.025 + 0.085 * press
    bar = q["bars"][1 if way < 0 else 0]
    bx = q["x"][bar]
    ivory = np.ones(len(bar), np.float32)
    for k in range(5):
        ivory[np.abs(bx - NAILS[k]) < wide[k]] = 0
    slap = float(np.exp(-max(0.0, s.since - 0.8) / 1.5)) if s.drops else 0.0
    shine = float(alive * (0.42 + 0.30 * h.shine + 0.20 * ear.crack * drive + 0.35 * slap) * (0.25 + 0.75 * hush))
    tone = c["ivory"]
    if s.drops >= 2:  # what was spilt has soaked in
        soak = float(min(0.75, 0.3 + s.since / 80)) if s.drops == 2 else 0.35
        tone = tone + (c["stain"] - tone) * soak
    rgb *= s.light
    # Where the crown leaps the rim it splashes red over the ivory, but never over the nails
    spill = wet[bar] if way > 0 else 0 * ivory
    rgb[bar] *= (ivory * (0.1 + spill))[:, None]
    ivory = ivory * (1 - 0.9 * spill)
    rgb[bar] += np.multiply.outer(ivory * shine * max(s.light, 0.8 * s.hero_light), tone)
