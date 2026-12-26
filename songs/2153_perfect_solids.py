"""The five perfect solids taking turns. The frame is the glass they're cut from: every light belongs to the
facet it lies under, facets that catch the lamp glow green, and where two facets meet there's a white joint.
A pyramid stands on its point and turns, a notch on each kick. Every eight bars a clean white cut goes
through the cube and leaves the next solid behind it: diamond, cube, twelve sides, twenty, and back down.
Each stab of the riff lights one more facet. A breakdown leaves only the joints, drawn in thin light.

The drop sets all five inside each other, the pyramid in the middle of the edges and the twenty-sided one
out in the corners, each turning against the next with a dark gap between. Then they start to swallow one
another, rolling outward from the middle. In between, one solid at a time stands alone, cut twice as often.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "12 Digitalism - Idealistic (A-Trak remix)", "artist": "", "bpm": 128.98, "seconds": 308}
SWATCHES = {"pyramid": "#00ff6a", "diamond": "#00d8b0", "cube": "#18a848", "twelve": "#9cff2a", "twenty": "#38ffd0",
            "cut": "#f4fff8"}
NAMES = ("pyramid", "diamond", "cube", "twelve", "twenty")
JOINT = np.array([0.045, 0.040, 0.045, 0.030, 0.022], np.float32)


def facets():
    """The way each face of the five solids points."""
    phi = (1 + 5**0.5) / 2
    a = TAU / 3 * np.arange(3)
    side = 8**0.5 / 3
    pyramid = [(0, 1, 0)] + [(side * np.cos(v), -1 / 3, side * np.sin(v)) for v in a]
    signs = (-1, 1)
    diamond = [(x, y, z) for x in signs for y in signs for z in signs]
    cube = [(x, 0, 0) for x in signs] + [(0, x, 0) for x in signs] + [(0, 0, x) for x in signs]
    twelve = [w for x in signs for y in signs for w in ((0, x, y * phi), (x, y * phi, 0), (y * phi, 0, x))]
    twenty = diamond + [w for x in signs for y in signs
                        for w in ((0, x / phi, y * phi), (x / phi, y * phi, 0), (y * phi, 0, x / phi))]
    out = []
    for solid in (pyramid, diamond, cube, twelve, twenty):
        n = np.array(solid, float)
        out.append(n / np.linalg.norm(n, axis=1, keepdims=True))
    return out


def setup(cube):
    g = Place(cube)
    p = np.array(cube.xyz, np.float32)
    lie = np.array([0.62, 0.55, -0.56])
    return {"riff": Hero("stab", 300, 1900), "score": Score(), "way": p / np.linalg.norm(p, axis=1, keepdims=True),
            "shell": ((1 - np.clip(g.arm, 0, 1)) * 5).astype(np.float32), "faces": facets(),
            "cutting": (p @ (lie / np.linalg.norm(lie))).astype(np.float32), "everything": np.arange(cube.n),
            "yaw": np.zeros(5), "roll": np.zeros(5), "glow": np.zeros((5, 20)), "now": 0, "old": 0, "cut": 99.0,
            "count": 0, "swallow": 0.0, "line": 0.0, "lamp": 0.5}


def turned(yaw, roll):
    a, b, d, e = np.cos(yaw), np.sin(yaw), np.cos(roll), np.sin(roll)
    return np.array([[a, 0, b], [0, 1, 0], [-b, 0, a]]) @ np.array([[1, 0, 0], [0, d, -e], [0, e, d]])


def look(st, k, where, open_):
    """How brightly each light's facet of solid ``k`` glows, how much it has just been struck, and the joints."""
    n = st["faces"][k] @ turned(st["yaw"][k], st["roll"][k]).T
    near = st["way"][where] @ n.T.astype(np.float32)
    rows = np.arange(len(near))
    face = near.argmax(axis=1)
    top = near[rows, face]
    near[rows, face] = -9
    joint = np.clip((JOINT[k] - (top - near.max(axis=1))) * 90, 0, 1)
    a = st["lamp"]  # the lamp is carried slowly round the outside
    n_lamp = n @ np.array([0.90 * np.sin(a), 0.35, 0.90 * np.cos(a)]) / 0.966
    lamp = np.clip((n_lamp - open_) * 7, 0, 1) * (0.55 + 0.45 * np.clip(n_lamp, 0, 1))
    return lamp.astype(np.float32)[face], st["glow"][k][: len(n)].astype(np.float32)[face], joint


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    riff = st["riff"]
    s = st["score"].follow(f, riff)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["glow"][:] = 0
        st.update(cut=99.0)
    nested = s.drops > 0 and (s.storm > 0.5 or s.since < 24) and s.scene % 2 == 0
    rolling = nested and s.scene % 4 == 2

    # --- which solid it is, and the cut that makes the next one
    alone = s.drops > 0 and s.storm > 0.5
    step = s.scene * 2 + (ear.beats // 16) % 2 + s.drops if alone else s.opened // 32
    want = (0, 1, 2, 3, 4, 3, 2, 1)[step % 8]
    st["cut"] += beats
    if nested:
        st["now"] = st["old"] = want
        st["cut"] = 99.0
    elif want != st["now"] and st["cut"] > 5:
        st["old"], st["now"], st["cut"] = st["now"], want, 0.0

    # --- they turn a notch on each kick, neighbours against each other
    quick = beats * (0.035 + 0.10 * ear.thump * s.drive)
    way = np.array([1, -1, 1, -1, 1]) * (1.0 + 0.5 * nested)
    st["yaw"] += TAU * quick * way * np.array([1.0, 0.9, 0.8, 0.7, 0.6])
    tumble = 0.0 if st["now"] == 0 and not s.drops else 0.45
    st["roll"] += TAU * quick * tumble * way[::-1]
    st["lamp"] += TAU * beats / 96
    st["swallow"] += beats / 4 * rolling

    # --- each stab of the riff lights another facet
    st["glow"] *= np.exp(-beats / 0.45)
    if riff.note and alive > 0.1:
        st["count"] += 1
        for k in range(5) if nested else (st["now"], st["old"]):
            many = len(st["faces"][k])
            order = np.argsort(-(st["faces"][k] @ turned(st["yaw"][k], st["roll"][k]).T @ np.array([0.5, 0.0, 0.86])))
            st["glow"][k][order[st["count"] * 2 % max(2, many // 2)]] = 1.0  # one that faces the crowd

    bare = 1 - s.drive
    st["line"] += ((0.95 if bare > 0.5 else 0.70) - st["line"]) * (1 - np.exp(-beats / 2))
    fill = alive * (0.08 + 0.92 * s.drive) * (0.62 + 0.38 * ear.thump)
    white = c["cut"]

    def paint(k, where, open_, show=None):
        lamp, struck, joint = look(st, k, where, open_)
        light = lamp * np.float32(0.75 * fill * s.light)
        hot = np.maximum(struck - 0.3, 0) * np.float32(1.3 * alive * s.hero_light)  # struck glass stops dead
        line = joint * np.float32(st["line"] * alive * s.light)
        if show is not None:
            light, hot, line = light * show, hot * show, line * show
        tint = c[NAMES[k]]
        rgb[where] += (np.stack((light * (1 - 0.7 * joint) + hot * 0.55, hot * 0.45 + line), 1)
                       @ np.stack((tint, white))).astype(rgb.dtype)

    if nested:  # one inside the next, with a dark gap between
        depth = st["shell"] - np.float32(st["swallow"] % 5)
        which = np.floor(depth).astype(int) % 5
        rest = depth % 1.0
        gap = ((rest > 0.10) & (rest < 0.90)).astype(np.float32)
        for k in range(5):
            where = np.flatnonzero(which == k)
            paint(k, where, 0.30, gap[where])
        if s.since < 4:  # the moment they close on each other: the seams flash, middle first
            seam = (gap < 0.5) & (st["shell"] < 5 * s.since + 1)
            rgb += white * (seam * np.float32(1 - s.since / 4))[:, None]
    elif st["cut"] < 4:
        front = -2.35 + 4.7 * st["cut"] / 4
        after = st["cutting"] < front
        paint(st["now"], np.flatnonzero(after), 0.62)
        paint(st["old"], np.flatnonzero(~after), 0.62)
        blade = np.abs(st["cutting"] - np.float32(front)) < 0.075
        rgb[blade] = white * (alive * s.light)
    else:
        paint(st["now"], st["everything"], 0.62)
