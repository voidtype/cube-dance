"""Tide marks. The cube is a sea wall: black water stands in it, and whatever peaks leaves a stain.

One rule at every size. The lead throws a coral drop up a post, higher for a higher note, and where
it stops it leaves a dash. The sea heaves to the beat, and where each swing turns it leaves a rust line,
bent the way the water was. The highest line of all, the high water mark, stays in pale salt.

Intro: low tide, a thin line slopping round the feet and one post taking the drops. Breakdown: the sea
drains away and only the old marks are left glowing, with a slow moonlit skin creeping back up at them.
Drop: a bore, a hump of water taller than the cube, crosses from one side and hits the far wall, and the
sea it leaves behind stands higher than after the last one, till the late drops go over the top rails. Every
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
        "level": -1.2, "speed": 0.0, "swing": 0.0, "seas": np.zeros(4), "phase": 0.0,
        "marks": [], "record": None, "top": -9.0, "drops": [], "count": 0, "bore": 99.0, "way": 0,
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
        v["bore"], v["way"], v["record"], v["top"] = 0.0, v["way"] + 1, None, -9.0
        v["marks"].clear()
    v["bore"] += step
    shore = SHORE[min(len(SHORE), max(1, s.drops)) - 1]
    if storm > 0.5:
        goal = shore + 0.08 * min(s.scene, 4)  # and it keeps coming
    elif s.drive < 0.5 and s.opened >= 8:
        goal = -1.45 + min(s.calm, 64) / 64 * 1.3  # drained, then creeping back
    else:
        goal = -1.15 + 0.15 * min(s.opened // 32, 5)
    v["level"] += (goal - v["level"]) * (1 - np.exp(-step / (3 if storm > 0.5 else 6)))
    scene = s.scene % 4 if storm > 0.4 else 0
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

    # --- each time a swing turns, a line is left where it stood
    crest = float(sea.max())
    if was * v["speed"] < 0 and abs(v["swing"]) > 0.25 and awake > 0.3 and s.opened >= 16 and v["bore"] > 5:
        v["marks"].append([sea.copy(), 0.0])
        del v["marks"][:-4]
        if crest > v["top"] + 0.04:
            v["top"], v["record"] = crest, sea.copy()

    # --- the bore: a hump that runs across, breaks on the far wall and comes halfway back
    b = v["bore"]
    if b < 6:
        u = (v["ux"], v["uz"])[v["way"] % 2] * (1 if v["way"] % 4 < 2 else -1)
        front = -1.0 + 0.8 * b if b < 2.6 else 1.08 - 0.55 * (b - 2.6)
        tall = 2.9 * np.clip((6 - b) / 3.4, 0, 1)
        sea -= 1.2 * (u > front + 0.3) * (b < 2.6)  # the water is sucked out ahead of it
        hump = tall * np.clip(1.6 - np.abs(u - front) / 0.32, 0, 1)
        sea += hump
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
        bars = np.sin(5.1 * v["x"][low] + 2.6 * v["phase"])
        bars += np.sin(4.3 * v["z"][low] - 2.1 * v["phase"] + 1.7 * y[low])
        rgb[low[bars > 0.95]] += c["deep"] * (0.95 * storm * glow)
    rgb[(deep > -0.01) & (deep <= lip)] += c["foam"] * (glow * (0.6 + 0.4 * storm))
    if b < 6:
        rgb[(deep > 0) & (hump > 0.9)] += c["foam"] * (0.8 * np.clip((6 - b) / 3, 0, 1))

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
    rgb *= s.light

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
    v["drops"] = [d for d in v["drops"] if d[3] < 6]
    np.clip(rgb, 0, 1, out=rgb)
