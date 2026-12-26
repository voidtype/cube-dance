"""Earthshine. A hair-thin crescent of cream lies down the front right post, the sunlit rim of a young moon, and the
voice makes it longer. The rest of the ball is dark, until a soft blue lent by a bigger neighbour creeps across it, a
little more each phrase. The drop slides the sunlit rim over the front and away, and the borrowed blue takes the
whole ball: its light swings from one half to the other with kick and snare, craters ring out, and the bass is a tide.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Good To Me  (Original Mix)", "artist": "Alix Perez", "bpm": 174.0, "seconds": 294}
SWATCHES = {"cream": "#ffe2ae", "blue": "#1238ff", "deep": "#0a1290", "ice": "#a8dcff"}
CRATERS = np.array([[0.9, -0.8, 0.95], [-0.9, 0.75, 0.95], [-0.85, -0.85, 0.95], [0.8, 0.9, 0.95]], np.float32)


def cut(d, soft=0.03):
    return np.clip(0.5 - d / (2 * soft), 0, 1)


def setup(cube):
    p = Place(cube)
    xyz = np.stack((p.x, p.y, p.z), 1).astype(np.float32)
    ball = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    # the seas: dark round patches on the moon that never catch the light
    seas = cube.rng.standard_normal((9, 3))
    seas /= np.linalg.norm(seas, axis=1, keepdims=True)
    reach = 0.90 + 0.06 * cube.rng.random(9)
    near = (ball @ seas.T.astype(np.float32) - reach).max(axis=1)
    x, y, z = xyz.T
    limb = np.sqrt(1.15 - np.square(np.clip(y, -1, 1)))
    return {"hero": Hero("voice", 280, 900), "score": Score(), "x": x, "y": y, "z": z, "ball": ball,
            "land": np.maximum(cut(near, 0.01), (z > 0.7) * 0.75).astype(np.float32), "far": 0.42 * (z < 0.7), "front": (z > 0.7).astype(np.float32),
            "right": x / limb, "left": -x / limb, "post": ((np.abs(x) > 0.7) & (z > 0.7)).astype(np.float32),
            "gaps": [np.linalg.norm(xyz - q, axis=1) for q in CRATERS],
            "turn": 0.0, "goal": 0.0, "rings": [], "hits": 0, "fill": 0.0, "slow": 0.0, "tide": 0.0, "pitch": 0.5}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z, front = s.ear, st["x"], st["y"], st["z"], st["front"]
    way = 0 if f.freeze else -1 if f.reverse else 1
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    drive = s.drive
    calm = (1 - drive) * alive
    if f.discontinuity:
        st["rings"], st["fill"] = [], 0.0
    st["slow"] += way * beats
    borrowed = s.drops > 0 and s.calm < 8               # the rim is gone until the next breakdown
    slide = np.clip(s.since / 3.0, 0, 1)                 # the rim leaving

    # each kick throws the light a quarter turn on and opens a crater, each snare throws it back across
    if drive > 0.4 and (ear.kick or ear.snap):
        st["hits"] += 1
        st["goal"] += 0.25 if ear.kick else -0.5
        spot = st["hits"] % 4
        st["rings"] = st["rings"][-3:] + [[0.0, spot, 1.0 if ear.kick else 0.6]]
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-beats / 0.16))
    st["tide"] += (ear.rumble - st["tide"]) * (1 - np.exp(-beats / 0.12))

    ink = np.zeros((f.cube.n, 4), np.float32)            # cream, blue, deep, ice
    land = st["land"]
    ball = st["ball"]

    # --- the borrowed blue ----------------------------------------------------------------------------
    if s.drops == 0 or not borrowed:
        # it comes in from behind the rim, a quarter more every eight bars
        grow = min(1.0, 0.16 + 0.22 * (s.opened / 32) + 0.006 * s.calm) if s.drops == 0 else min(1.0, 0.20 + 0.012 * s.calm)
        st["fill"] += (grow - st["fill"]) * (1 - np.exp(-beats / 4))
        breath = 0.06 * np.sin(TAU * st["slow"] / 16) + 0.16 * st["tide"] * drive
        edge = 1.05 - 2.1 * (st["fill"] + breath)
        lent = cut(edge - st["right"], 0.03) * land
        ink[:, 1] += lent * front * alive * (0.40 + 0.35 * ear.thump * drive)
        ink[:, 2] += lent * (1 - front) * (z < 0.2) * alive * 0.55
        ink[:, 3] += cut(np.abs(st["right"] - edge) - 0.035, 0.02) * front * alive * (0.25 + 0.6 * ear.crack * drive)
    else:
        scene = s.scene % 4
        a = TAU * st["turn"] + 0.05 * st["slow"]
        if scene == 1:                                   # two slices like an orange, going round
            across = np.abs(ball[:, 0] * np.cos(a) + ball[:, 1] * np.sin(a))
            lit = cut(0.62 - 0.24 * st["tide"] + st["far"] - across, 0.02)
        elif scene == 2:                                 # belts that climb, wider with the bass
            belt = (y * 1.5 - 0.25 * np.floor(st["slow"]) + 0.2 * ball[:, 0]) % 1.0
            lit = cut(np.abs(belt - 0.5) - 0.17 - 0.14 * st["tide"] + 0.4 * st["far"], 0.02)
        else:                                            # one half of the ball, seen by the neighbour
            toward = ball[:, 0] * np.cos(a) + ball[:, 1] * np.sin(a)
            lit = cut(0.18 - 0.36 * st["tide"] + st["far"] - toward, 0.02)
        lit = lit * land
        ink[:, 1] += lit * (0.62 + 0.38 * front) * (0.72 + 0.55 * ear.thump) * drive
        ink[:, 3] += lit * front * (0.10 + 0.30 * ear.crack) * drive
        if scene == 3 or s.drops % 2 == 0:               # the neighbour herself goes by, only her edge
            lap = TAU * st["slow"] / 8
            d = np.sqrt(np.square(x - 1.5 * np.cos(lap)) + np.square(y - 1.5 * np.sin(lap)) + np.square(z - 0.9)) - 1.15
            ink[:, 3] += cut(np.abs(d) - 0.07, 0.03) * drive * 0.9

    # --- craters: hard rings running out over the front ---------------------------------------------------------
    keep = []
    for ring in st["rings"]:
        ring[0] += beats
        if ring[0] > 1.5:
            continue
        keep.append(ring)
        size = 0.15 + 1.35 * ring[0]
        hit = cut(np.abs(st["gaps"][ring[1]] - size) - 0.15, 0.03) * min(1.0, 1.4 * np.exp(-ring[0] / 0.7))
        ink[:, 3] += hit * ring[2] * drive * (1.0 if borrowed else 0.55)
    st["rings"] = keep

    # --- the voice, and the rim it lives on --------------------------------------------------------------------------
    ink *= (1 - 0.35 * h.shine) * s.light
    sing = h.level * alive
    if not borrowed:                                     # a crescent that reaches further round as she sings
        reach = 0.55 + 0.65 * sing
        rim = cut(0.90 - 0.10 * sing - st["right"], 0.03) * cut(np.abs(y) - reach, 0.04) * front
        ink *= (1 - 0.9 * rim)[:, None]
        ink[:, 0] += rim * alive * (0.55 + 0.7 * sing) * s.hero_light
    else:                                                # after the drop both edges of the ball answer, in blue-white
        if h.note:
            st["pitch"] = h.pitch
        at = 1.3 * st["pitch"] - 0.65
        bar = cut(np.abs(y - at) - 0.10 - 0.28 * sing, 0.03) * st["post"]
        ink *= (1 - 0.8 * bar * min(1.0, sing))[:, None]
        ink[:, 3] += bar * sing * 1.1 * s.hero_light
        ink[:, 0] += bar * sing * 0.35 * s.hero_light
    if s.since < 3.2:                                    # the sunlit rim slides over the front and off the far side
        edge = 1.0 - 2.5 * slide ** 1.3
        dark = cut(st["right"] - edge, 0.03)
        ink *= (1 - 0.92 * dark)[:, None]
        ink[:, 0] += cut(np.abs(st["right"] - edge) - 0.28, 0.03) * (0.4 + 0.6 * front) * 1.3
    rgb += ink @ np.stack([c["cream"], c["blue"], c["deep"], c["ice"]])
