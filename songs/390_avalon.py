"""An arm lifts a sword out of a misty lake. The lake lies on the floor and laps at the posts in
low grey-green banks of mist; every kick drops a ring into it at the sword's foot. The sword is one
upright silver edge at the front, rising a hand higher as the song opens up. Each sung note runs a
glint to its point, and each clap swings it: a cut of silver goes over the top and down the far side.

Before the drop the mist drains off and the blade stands alone. On the drop it's drawn clean out
through the top, and apple-gold beads along the brim, pours down the wet line it left, bursts on the lake and turns it
gold. Then every four bars it's plunged and drawn again. The second time there are two swords, one
on each front post, and the gold lake rises up the frame, fuller with every phrase.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Avalon", "artist": "Juliet", "bpm": 127, "seconds": 426}
SWATCHES = {"silver": "#dce8ff", "mist": "#4f8a78", "gold": "#ffa814", "apple": "#a8d020"}
KNOBS = {"lake": Knob(1.0, 0.2, 1.5), "sword": Knob(1.0, 0.3, 1.5), "gold": Knob(1.0, 0, 1.5)}
PADS = {"swing": Pad("fire", "silver"), "pour": Pad("hold", "gold")}


def ease(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    front = z > 0.93
    posts = [np.flatnonzero((np.abs(x) > 0.93) & (np.sign(x) == a) & (np.sign(z) == b) & (np.abs(z) > 0.93))
             for a, b in ((1, 1), (-1, 1), (1, -1), (-1, -1))]
    # Once over the front face from the foot of the right post: up it, across the top, down the left
    arch = np.flatnonzero(front & ((np.abs(x) > 0.93) | (y > 0.93)))
    ax, ay = x[arch], y[arch]
    way = np.where((ay > 0.93) & (np.abs(ax) < 1.0), 2.6 + (1.3 - ax), np.where(ax > 0, ay + 1.3, 5.2 + 1.3 - ay))
    foot = [np.hypot(x - a * 1.15, z - 1.15).astype(np.float32) for a in (1, -1)]
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "posts": posts, "brim": np.flatnonzero(front & (y > 0.93) & (np.abs(x) < 1.0)), "arch": arch, "way": way.astype(np.float32), "foot": foot, "round": np.arctan2(z, x).astype(np.float32),
            "rings": [], "cuts": [], "glints": [], "drops": [], "rise": 0.3, "gold": 0.0, "level": -0.95, "surge": 0.0,
            "t": 0.0, "side": 0, "thin": 0.0}


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v["rings"], v["cuts"], v["glints"], v["drops"] = [], [], [], []
        v["gold"], v["surge"], v["thin"] = 0.0, 0.0, 0.0
    awake = min(1.0, 0.3 + 2.5 * f.energy)
    y = v["y"]
    v["t"] += beats
    big = s.since < 20 or s.storm > 0.6 and s.drops > 0
    twice = s.drops > 1 and s.drops % 2 == 0
    drain = float(np.clip((16 - s.togo) / 14, 0, 1)) if not big else 0.0  # the lake empties before a drop
    v["thin"] += (drain - v["thin"]) * (1 - np.exp(-beats / 0.4))
    thin = v["thin"]
    v["gold"] += ((1.0 if big else 0.0) - v["gold"]) * (1 - np.exp(-beats / (0.7 if big else 8)))

    # --- the lake: a waterline with long swells, and banks of mist lying on it
    if ear.kick:
        v["surge"] = 1.0
        v["rings"] = v["rings"][-3:] + [[0.0, v["side"] if big else 0]]
    v["surge"] *= np.exp(-beats / 0.5)
    want = -0.98 + 0.14 * min(1.0, s.drive) + (0.22 if big else 0) + (0.14 * min(4, s.scene) if big and twice else 0)
    v["level"] += (want - v["level"]) * (1 - np.exp(-beats / 3))
    swell = np.sin(2 * v["round"] + v["t"] * TAU / 16) * 0.10 + np.sin(5 * v["round"] - v["t"] * TAU / 8) * 0.07
    line = v["level"] + swell + 0.22 * v["surge"] * (0.4 + 0.6 * s.drive) - 0.5 * thin
    under = y < line
    banks = np.sin(3.1 * v["x"] + v["t"] * 0.42) + np.sin(3.7 * v["z"] - v["t"] * 0.31 + 1.3 * v["x"])
    body = under * np.where(banks > 0.1 - 0.7 * v["gold"], 0.55 + 0.25 * v["gold"], 0.06)
    lip = under & (y > line - 0.10)  # the surface itself, brighter
    lake = body + 0.40 * lip * (y > -0.93)
    ring = np.zeros_like(y)
    for r in v["rings"]:
        r[0] += beats
        gap = np.abs(v["foot"][r[1]] - (0.2 + 1.7 * r[0]))
        ring = np.maximum(ring, (gap < 0.17) * max(0.0, 1 - r[0] / 2.3))
    v["rings"] = [r for r in v["rings"] if r[0] < 2.3]
    ring = ring * (y < np.maximum(line, -0.93))
    water = c["mist"] + (c["gold"] - c["mist"]) * min(1.0, v["gold"] * k["gold"])
    crest = c["silver"] + (c["gold"] - c["silver"]) * 0.75 * v["gold"]
    near = 0.72 + 0.28 * (v["z"] > 0)
    rgb += water * (lake * near * (1 - 0.85 * thin) * awake * k["lake"])[:, None]
    rgb += crest * (ring * (1 - 0.6 * thin) * awake * k["lake"])[:, None]

    # --- gold down the wet lines, a gulp on every beat
    pour = big or f.pad["pour"].held
    if pour and (ear.beat or s.drop or f.pad["pour"].pressed):
        v["drops"].append([0.0, ear.beats % 2])
    for d in v["drops"]:
        d[0] += beats
    v["drops"] = [d for d in v["drops"] if d[0] < 2.6]
    for i, idx in enumerate(v["posts"]):
        if not v["drops"]:
            break
        yy, gulp = y[idx], np.zeros(len(idx), np.float32)
        for age, turn in v["drops"]:
            if i > 1 and turn != i % 2:  # the back posts only get every other one
                continue
            head = 1.35 - 0.55 * age - 0.62 * age * age
            tail = yy - head
            gulp = np.maximum(gulp, (tail > 0) * np.clip(1 - tail / 0.95, 0, 1))
        gulp *= yy > line[idx]
        tint = c["apple"] + (c["gold"] - c["apple"]) * np.clip(gulp * 1.6, 0, 1)[:, None]
        rgb[idx] += tint * (gulp * (1.0 if i < 2 else 0.6) * k["gold"] * awake)[:, None]
    # the brim it spills from: the top edge at the front, hanging in thick beads that swell on the beat
    if v["gold"] > 0.02:
        idx, over = v["brim"], v["gold"] * k["gold"] * awake
        beads = np.cos(v["x"][idx] * 7.2 + (1 if ear.beats % 2 else -1) * 0.8) > 0.35 - 0.9 * ear.thump
        rgb[idx] += c["gold"] * (beads * (0.55 + 0.35 * ear.thump) * over)[:, None]
    rgb *= s.light

    # --- the sword
    up = min(1.0, 0.42 + s.opened / 150) if not s.drops else 0.8
    up = max(up, thin)
    v["rise"] += (up - v["rise"]) * (1 - np.exp(-beats / 2))
    low, point = -1.35, -1.3 + 2.65 * v["rise"]
    if big:  # drawn out, gone, plunged back in from above, held, drawn again
        turn = s.since % 16 if s.since < 900 else v["t"] % 16
        out = ease(turn / 1.0)
        back = ease((turn - 11) / 1.0)
        low, point = -1.35 + 2.8 * out - 2.8 * back, 1.4
    if h.note and len(v["glints"]) < 4:
        v["glints"].append(0.0)
    v["glints"] = [g + beats for g in v["glints"] if g < 1.1]
    if s.drop:
        v["glints"] = []
    swords = (0, 1) if big and twice else (0,) if not big else (int(s.since // 16) % 2 if s.since < 900 else 0,)
    v["side"] = swords[0]
    for i in swords:
        idx = v["posts"][i]
        yy = y[idx]
        steel = (yy > low) & (yy < point)
        lit = steel * (0.50 + 0.35 * h.level + 0.15 * v["surge"])
        for g in v["glints"]:
            lit = lit + steel * (np.abs(yy - (-1.3 + 2.8 * g)) < 0.2) * 0.8
        rgb[idx] *= (1 - 0.9 * steel)[:, None]
        rgb[idx] += c["silver"] * (lit * k["sword"] * awake * s.hero_light)[:, None]
    # the cross-guard, resting on the water along the front
    guard = (v["z"] > 0.93) & (np.abs(y + 1.0) < 0.14) & (np.abs(v["x"] - (1.3 if swords[0] == 0 else -1.3)) < 0.85)
    if not big:
        rgb += c["silver"] * (guard * (0.35 + 0.5 * h.level) * awake * k["sword"] * s.hero_light)[:, None]

    # --- its swings
    if (ear.snap and s.drive > 0.4 or f.pad["swing"].pressed) and thin < 0.7:
        v["cuts"] = v["cuts"][-1:] + [[0.0, v["side"]]]
    idx, way = v["arch"], v["way"]
    for cut in v["cuts"]:
        cut[0] += beats
        go = 1.6 + 6.6 * ease(cut[0] / 0.9)
        behind = go - (way if cut[1] == 0 else 7.8 - way)
        streak = ((behind > 0) & (behind < 2.0)) * np.clip(1 - behind / 2.0, 0, 1) * max(0.0, 1 - cut[0] / 1.5)
        rgb[idx] = np.maximum(rgb[idx], c["silver"] * (1.1 * streak * awake * s.hero_light * k["sword"])[:, None])
    v["cuts"] = [cut for cut in v["cuts"] if cut[0] < 1.5]
    f.light("pour", c["gold"], 0.3 + 0.7 * v["gold"])
