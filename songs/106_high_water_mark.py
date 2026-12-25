"""Tide marks. The cube is a sea wall: black water stands in it, and whatever peaks leaves a stain.

One rule at every size. The lead throws a coral drop up a post, higher for a higher note, and where
it stops it leaves a dash; where it falls back in, coral ripples run out along the water. The sea heaves
to the beat, and where each swing turns it leaves a rust line, only on the side it climbed. The highest line of all, the high water mark, stays in pale salt.

Intro: low tide, a thin line slopping round the feet and one post taking the drops. The builds take turns:
a solid edge of water thrown from one side to the other, then a rust-stained floor with a dark gap walking
round it, then two tide gauges, posts of solid water that seesaw and creep higher. Breakdown: the sea
drains away and a moon comes out on the top rails, a sliver first, then full, pulling a blue skin of water
up beneath it. Drop: a bore, a hump of water taller than the cube, crosses from one side and hits the far
wall. The second is two bores head on, the third comes in over a corner, the fourth is two at right angles,
the fifth a spout that walks round the walls; where two waters meet they turn coral. The sea each leaves
behind stands higher than the last, till the late ones go over the top rails. Every
eight bars the sea changes: a slop from side to side, a cross sea with two corners up and two down, a
whirlpool with a hole in it, and a trough parted down the middle.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "High Water Mark", "artist": "Cyantific", "bpm": 174, "seconds": 318}
SWATCHES = {"sea": "#0098a8", "deep": "#0a2a9c", "foam": "#b8ffe6", "rust": "#ff5a00", "spray": "#ff3158"}
KNOBS = {"drops": Knob(1.0, 0, 1.4), "marks": Knob(1.0, 0, 1.4), "swell": Knob(1.0, 0.3, 1.6)}
PADS = {"bore": Pad("fire", "foam")}
SHORE = (-0.15, 0.1, 0.3, 0.5, 0.7, 0.9, 1.05)  # metres, where the sea stands after each drop
POSTS = np.array([(1, 1), (-1, -1), (1, -1), (-1, 1)])


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    side = 1.3
    turn = np.arctan2(z, x)
    return {
        "hero": Hero("lead", 300, 900), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
        "ux": x / side, "uz": z / side, "saddle": x * z / side**2, "turn": np.cos(turn).astype(np.float32), "turned": np.sin(turn).astype(np.float32),
        "wide": (np.hypot(x, z) / 1.84).astype(np.float32),
        "near": [np.maximum(np.abs(x - a * side), np.abs(z - b * side)) < 0.24 for a, b in POSTS],
        "out": [(np.hypot(x - a * side, z - b * side)).astype(np.float32) for a, b in POSTS],
        "moon": 0.0, "level": -1.2, "speed": 0.0, "swing": 0.0, "seas": np.zeros(4), "phase": 0.0,
        "marks": [], "record": None, "top": -9.0, "drops": [], "count": 0, "bore": 99.0, "way": 0, "landed": 0, "hand": False,
    }


def render(f, rgb):
    v, c, dt, y = f.state, f.colour, f.dt, f.state["y"]
    h = v["hero"]
    s = v["score"].follow(f, h)
    step = 0.0 if f.freeze else dt / s.span
    if f.discontinuity:
        v["marks"].clear(), v["drops"].clear()
        v.update(record=None, top=-9.0, bore=99.0)
    awake = min(1.0, 4 * f.energy)
    storm = s.storm

    # --- the sea: a height for every place, never a flat one
    if s.drop or f.pad["bore"].pressed:
        v["landed"] += bool(s.drop)  # kept through a jump, so the next drop is still a new shape
        v["bore"], v["way"], v["record"], v["top"] = 0.0, v["landed"] if s.drop else v["way"] + 1, None, -9.0
        v["hand"] = not s.drop
        v["marks"].clear()
    v["bore"] += step
    shore = SHORE[min(len(SHORE), max(1, s.drops)) - 1]
    if storm > 0.5:
        goal = shore + 0.08 * min(s.scene, 4)  # and it keeps coming
    elif s.drive < 0.5 and s.opened >= 8:
        goal = -1.45 + min(s.calm, 64) / 64 * 1.3  # drained, then creeping back
    else:
        goal = -1.2 + 0.17 * min(s.opened // 32, 6)
    v["level"] += (goal - v["level"]) * (1 - np.exp(-step / (3 if storm > 0.5 else 6)))
    # each chorus starts on another sea, and the build turns to a cross sea halfway
    scene = (s.scene + max(0, s.drops - 1)) % 4 if storm > 0.4 else (s.opened // 64) % 2
    v["seas"] += (np.eye(4)[scene] - v["seas"]) * (1 - np.exp(-step / 2))
    # A weight on a spring, shoved by each beat to the side it's already going
    if s.ear.beat:
        v["speed"] += (0.75 if v["speed"] >= 0 else -0.75) * (0.4 + 0.6 * storm)
    was = v["speed"]
    sub = min(step, 0.2)
    v["speed"] += (-2.4 * v["swing"] - 0.45 * v["speed"]) * sub
    v["swing"] = float(np.clip(v["swing"] + v["speed"] * sub, -1.2, 1.2))
    v["phase"] += step * np.pi / 8
    size = f.knob["swell"] * (0.18 + 0.52 * storm)
    lean, (slop, cross, whirl, part) = v["swing"] * size, v["seas"]
    a = v["way"] * np.pi / 2 + 0.6 + 0.25 * v["phase"]
    sea = np.full(len(y), v["level"], np.float32)
    sea += slop * lean * 1.25 * (np.cos(a) * v["ux"] + np.sin(a) * v["uz"])
    if cross > 0.02:
        sea += cross * lean * 1.5 * v["saddle"]
    if whirl > 0.02:
        sea += whirl * size * (0.95 * (np.cos(2 * v["phase"]) * v["turn"] + np.sin(2 * v["phase"]) * v["turned"]) + 1.1 * (v["wide"] - 0.8))
    if part > 0.02:
        sea += part * (size * 0.9 * (np.abs(v["ux"]) * 1.7 - 0.8) + 0.5 * lean * v["uz"])

    # --- the moon of a breakdown, drifting along the top rails with the water heaped up under it
    calm = s.drive < 0.5 and s.opened >= 32 and s.calm > 4 and storm < 0.5
    v["moon"] += (float(calm) - v["moon"]) * (1 - np.exp(-step / (4 if calm else 0.5)))
    moon = v["moon"]
    if moon > 0.02:
        m = 0.8 + 0.4 * v["phase"]
        cm, sm = np.cos(m), np.sin(m)
        sea += 0.9 * moon * np.clip(1.6 * (cm * v["turn"] + sm * v["turned"]) - 0.6, 0, 1)

    # --- each time a swing turns, a line is left where it stood
    crest = float(sea.max())
    if was * v["speed"] < 0 and abs(v["swing"]) > 0.25 and awake > 0.3 and s.opened >= 16 and v["bore"] > 5:
        high = sea - v["level"]
        stain = np.where(high > 0.35 * float(high.max()), sea, 9.0)  # only where the water climbed
        v["marks"].append([stain, 0.0])
        del v["marks"][:-4]
        if crest > v["top"] + 0.04:
            v["top"], v["record"] = crest, stain

    # --- the bore: a hump that stands for a beat, runs across, breaks on the far wall and comes halfway back
    b, kind = v["bore"], (v["way"] - 1) % 5
    second = None
    if b < 6:
        front = min(1.08, -1.0 + 1.25 * max(0.0, b - 0.9)) if b < 2.6 else 1.08 - 0.55 * (b - 2.6)
        tall = 2.9 * np.clip((6 - b) / 3.4, 0, 1)
        if kind == 4:  # a spout, one wall a beat, with a thin coral one opposite
            here = np.cos(b * np.pi / 2 + 0.3) * v["turn"] + np.sin(b * np.pi / 2 + 0.3) * v["turned"]
            hump, ahead = np.clip((here - 0.58) / 0.08, 0, 1), here < 0.5
            second = here < -0.975
        else:
            u = (-v["uz"], v["ux"], -0.5 * (v["ux"] + v["uz"]), -v["ux"])[kind]
            broad = 2.0 if kind == 2 else 1.6  # over a corner it's wider
            if kind == 2:
                front = 0.85 * front + 0.12
            hump, ahead = np.clip(broad - np.abs(u - front) / 0.32, 0, 1), u > front + 0.3
            if kind in (1, 3):  # the other bore: half as high, full where they meet
                w = -u if kind == 1 else v["uz"]
                second = (np.abs(w - front) < 0.21) & (y < 1.3 - (1.6 if b < 1.7 else 2.0) * abs(b - 1.7))
        if b < 2.6:
            sea -= 1.2 * ahead  # the water is sucked out ahead of it
        sea += tall * hump
    deep = sea - y

    dim = 1 - 0.45 * h.shine
    glow = awake * dim
    thump = s.ear.thump
    lip = 0.05 + 0.06 * storm
    body = (0.12 + 0.5 * storm) * (1 + 0.35 * thump)
    under = (deep > lip) & (deep < lip + body)
    rgb[under] += c["sea"] * (glow * (0.4 + 0.25 * storm + 0.35 * thump))
    if storm > 0.05:  # light broken up on the sea floor, in slow bars
        low = np.flatnonzero(deep >= lip + body)
        one = np.sin(5.1 * v["x"][low] + 2.6 * v["phase"])
        two = np.sin(4.3 * v["z"][low] - 2.1 * v["phase"] + 1.7 * y[low])
        rgb[low[one + two > 0.95]] += c["deep"] * (0.95 * storm * glow)
        if s.drops > 1:  # from the second chorus on, coral where the bars cross, more each time
            rgb[low[(one > 0) & (two > 0) & (one + two > 1.75 - 0.08 * min(s.drops, 5))]] = c["spray"] * (0.9 * storm * glow)
    edge = c["foam"] * (1 - 0.8 * moon) + (0.7 * c["deep"] + 0.5 * c["sea"]) * moon
    rgb[(deep > -0.01) & (deep <= lip)] += edge * (glow * (0.6 + 0.4 * storm))
    if b < 6:
        falls = np.clip((6 - b) / 3, 0, 1)
        first = (deep > 0) & (hump > 0.9)
        rgb[first] += c["foam"] * falls
        if second is not None:
            rgb[second] = np.maximum(rgb[second], c["spray" if kind == 4 else "sea"] * falls)
            rgb[second & first] = c["spray"] * falls  # where two waters meet
            if kind == 1 and 1.7 < b < 4:  # and the splash hangs there after they've passed
                rgb[(np.abs(u) < 0.13) & ~first] = c["spray"] * min(1.0, 4 - b)
    if moon > 0.02:
        far = 1.3 / max(abs(cm), abs(sm))
        px, pz, wane = cm * far, sm * far, 0.25 + 0.85 * min(s.calm, 40) / 40
        flat = np.square(y - 1.15)
        disc = np.square(v["x"] - px) + np.square(v["z"] - pz) + flat < 0.36
        shade = np.square(v["x"] - px + sm * wane) + np.square(v["z"] - pz - cm * wane) + flat < 0.36
        rgb[disc & ~shade] = c["foam"] * (0.85 * moon * awake)

    # --- a build: one solid shape at a time, a new one every eight bars
    if s.ear.beats >= 48 and storm < 0.45 and moon < 0.3 and f.energy > 0.5 and b >= 6:
        act, into = int(s.ear.beats) // 32, (s.ear.beats % 32) / 32
        higher = 0.35 * min(act // 3, 3)  # each time round the water has come up
        if act % 3 == 0:  # thrown from side to side with the swing, then front to back
            u = v["ux"] if into < 0.5 else v["uz"]
            wall = (u if v["swing"] > 0 else -u) > 0.8
            rgb[wall & (y < -0.95 + 0.4 * into + higher)] = c["sea"] * (glow * (0.75 + 0.25 * thump))
        elif act % 3 == 1:  # the stained floor, with a gap walking round it
            here = np.cos(2 * v["phase"]) * v["turn"] + np.sin(2 * v["phase"]) * v["turned"]
            rgb[(y < -1.02 + higher) & (here < 0.6)] = c["rust"] * (glow * (0.7 + 0.25 * thump))
        else:  # two tide gauges, on the posts the lead leaves free
            for k, way in ((2, 1), (3, -1)):
                tip = -0.6 + 0.5 * higher + 0.9 * into + 0.35 * way * np.sin(2 * v["phase"])
                rgb[v["near"][k] & (y < tip)] = c["sea"] * (glow * (0.75 + 0.25 * thump))
                rgb[v["near"][k] & (np.abs(y - tip) < 0.07)] = c["foam"] * glow

    # --- the stains
    rest = 1 - storm
    keep = 7 + 40 * rest
    for m in v["marks"]:
        m[1] += step
        rgb[np.abs(y - m[0]) < 0.055] += c["rust"] * (
            f.knob["marks"] * awake * (1.0 if storm > 0.4 else 0.6) * dim * np.exp(-m[1] / keep))
    v["marks"] = [m for m in v["marks"] if m[1] < 3 * keep]
    if v["record"] is not None:
        rgb[np.abs(y - v["record"]) < 0.06] += (0.6 * c["foam"] + 0.4 * c["rust"]) * (
            f.knob["marks"] * awake * dim * (0.55 + 0.25 * rest))
    rgb *= max(s.light, 0.8 if v["hand"] and b < 4 else 0.0)  # the pad works in the dark before a drop too

    # --- the lead: drops thrown up the posts
    if h.note:
        v["count"] += 1
        opened = 1 if s.opened < 32 and not s.drops else 2 if storm < 0.5 else 4
        k = v["count"] % opened
        foot = float(np.clip(np.median(sea[v["near"][k]]), -1.3, 0.35))
        v["drops"].append([k, foot, 0.45 + h.pitch * 1.1 + 0.3 * storm, 0.0])
        del v["drops"][:-6]
    power = f.knob["drops"] * s.hero_light
    for d in v["drops"]:
        d[3] += step
        k, foot, rise, age = d
        u = age / 1.5
        peak = min(foot + rise, 1.25)
        near = v["near"][k]
        if u < 1:
            head = foot + (peak - foot) * 4 * u * (1 - u)
            off = y - head
            tail = 0.16 + 0.35 * abs(1 - 2 * u)
            lit = near & ((off < 0.1) & (off > -tail) if u < 0.5 else (off > -0.1) & (off < tail))
            rgb[lit] = c["spray"] * power + 0.25 * power * c["foam"] * (u < 0.3)
        if u > 0.4:
            rgb[near & (np.abs(y - peak) < 0.05)] += c["spray"] * (power * np.exp(-(u - 0.4) * 0.9))
        if 0 < age - 1.5 < 2:  # it fell back in: two ripples run away along the water
            run = v["out"][k] - 1.3 * (age - 1.5)
            rgb[(np.abs(run) < 0.1) & (np.abs(deep) < 0.3)] = c["spray"] * (power * (1 - 0.35 * (age - 1.5)))
    v["drops"] = [d for d in v["drops"] if d[3] < 6]
    np.clip(rgb, 0, 1, out=rgb)
