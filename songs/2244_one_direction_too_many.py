"""The shadow of a box with one direction too many. A small sour-green cube sits inside a big one that is only
eight pale points, joined corner to corner by violet lines, and as it crawls its inside slides out through a wall and
becomes the outside, with nothing breaking. The intro starts with one edge of it on the front rail, then the front
face, then the whole thing. In a breakdown only its sixteen corners float. The drop crushes them all to the middle of
the rails, a hard white knot on each with everything else black, then lets them burst out and runs the crawl so fast
that corners pass through each other. It is crushed again every eight bars. The second drop turns it two ways at once."""
from bisect import bisect_left


import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Creeps (Remastered Club Mix)", "artist": "Camille Jones, Fedde Le Grand", "bpm": 126.02, "seconds": 436}
SWATCHES = {"sour": "#b4ff00", "violet": "#8a00ff", "pale": "#eaffb0"}
KNOBS = {"crawl": Knob(1.0, 0.2, 2.0)}
PADS = {"crush": Pad("fire", "violet"), "corners": Pad("hold", "pale")}
FAR = 2.5  # how far off the lamp is that throws the shadow


def setup(cube):
    p = cube.xyz / np.abs(cube.xyz).max(axis=0)
    axis = np.abs(p).argmin(axis=1)
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    rails, green = {}, np.zeros(cube.n, bool)
    for a in range(3):
        b, c = [k for k in range(3) if k != a]
        for i in (0, 1):
            for j in (0, 1):
                idx = np.flatnonzero((axis == a) & ((p[:, b] > 0) == i) & ((p[:, c] > 0) == j))
                idx = idx[np.argsort(p[idx, a], kind="stable")]  # in order, so a stretch of rail is one slice
                rails[a, i, j] = idx, p[idx, a].tolist()
                # every other strip round the rail belongs to the box, the ones between to the lines that join it
                mid = p[idx].mean(axis=0)
                turn = np.arctan2(p[idx, c] - np.sign(mid[c]) * 0.87, p[idx, b] - np.sign(mid[b]) * 0.87) / (2 * np.pi)
                green[idx] = np.floor(turn % 1 * 8 + 0.02).astype(int) % 2 == 0
    corners = np.array([[1 if n >> k & 1 else -1 for k in range(4)] for n in range(16)], float)  # x y z w
    lines = [(n, n | 1 << k, k) for n in range(16) for k in range(4) if not n >> k & 1]
    return {"hero": Hero("bass"), "score": Score(), "rails": rails, "corners": corners, "green": green,
            "from": np.array([n for n, _, _ in lines]), "to": np.array([m for _, m, _ in lines]),
            "lines": lines, "turn": 0.0, "tilt": 0.0, "push": 0.0, "hit": 0.0, "kick": 0.0, "snap": 0.0, "crush": 9.0,
            "scene": 0, "none": np.zeros(cube.n, np.float32)}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(push=0.0, hit=0.0, crush=9.0, kick=0.0, snap=0.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    storm, calm = s.storm * (1.0 if s.drops else 0.4), 1 - s.drive
    if s.drop or f.pad["crush"].pressed or s.drops and storm > 0.6 and s.scene != st["scene"] and s.since > 8:
        st["crush"] = 0.0
    st["scene"] = s.scene
    st["crush"] += beats
    if h.note:
        st["hit"], st["push"] = 1.0, 1.0
    st["hit"] *= np.exp(-beats / 0.35)
    st["push"] *= np.exp(-beats / 0.25)
    st["kick"] = 1.0 if ear.beat and s.drive > 0.3 else st["kick"] * np.exp(-beats / 0.30)
    st["snap"] = 1.0 if ear.snap and s.drive > 0.3 else st["snap"] * np.exp(-beats / 0.40)

    # A quarter turn takes the inside all the way out. Each bass note shoves it along.
    pace = 0.05 + 0.055 * s.drive + 0.17 * storm + (0.05 + 0.30 * storm) * st["push"] * s.drive
    st["turn"] += way * beats * pace * f.knob["crawl"]
    second = s.drops >= 2 and storm > 0.3
    st["tilt"] += way * beats * 0.11 * f.knob["crawl"] * (storm if second or s.scene % 2 and storm > 0.5 else 0)
    if not second and storm < 0.2:  # settles square again
        st["tilt"] += (round(st["tilt"]) - st["tilt"]) * (1 - np.exp(-beats / 4))
    rot = np.eye(4)
    first = s.scene % 3 if storm > 0.5 else 0  # which wall it leaves through
    for k, angle in ((first, st["turn"]), ((first + 1) % 3, st["tilt"])):
        a, b = np.cos(angle * np.pi / 2), np.sin(angle * np.pi / 2)
        m = np.eye(4)
        m[k, k], m[k, 3], m[3, k], m[3, 3] = a, b, -b, a
        rot = m @ rot
    there = st["corners"] @ rot.T
    size = (FAR - 1) / (FAR - there[:, 3])
    deep = np.clip((1 - there[:, 3]) / 2, 0, 1)  # 1 is the inside
    size = size * (1 - 0.26 * st["kick"] * (1 - deep))  # the kick knocks the big one inwards
    shape = np.clip(there[:, :3] * size[:, None], -1.0, 1.0)

    # The crush: a white knot in the middle of every rail for most of a beat, black all round it, then the burst
    held = st["crush"] < 0.75
    burst = 1 - (1 - min(1.0, max(0.0, st["crush"] - 0.75) / 0.8)) ** 3
    white = max(0.0, 1 - max(0.0, st["crush"] - 0.75) / 1.2)

    # How much of it has been let in: a piece on one rail, the front face, then all four directions
    act = 3 if s.drops or s.calm > 4 or s.opened >= 32 else s.opened // 16
    line, dots, ties = (st["none"].copy() for _ in range(3))
    solid = (1 - 0.95 * calm) * (0.62 + 0.38 * max(st["hit"], 0.5 * h.level)) * (1.0 if s.drops else 0.7)
    if f.pad["corners"].held:
        solid = 0.0
    if solid > 0.03 and not held:
        p, q = shape[st["from"]], shape[st["to"]]
        axes = np.abs(q - p).argmax(axis=1).tolist()
        mids = ((p + q) / 2).tolist()
        d = (deep[st["from"]] + deep[st["to"]]) / 2
        much = (np.clip(2.1 * d - 0.95, 0, 1) ** 0.8).tolist()  # only what is inside. The big box is just its corners
        p, q = (p * burst).tolist(), (q * burst).tolist()
        tie = 0.80 * max(min(1.0, 1.3 * storm), st["snap"])
        for i, (n, m, k) in enumerate(st["lines"]):
            if act == 0 and ((n & 6) != 4 or k in (1, 2)) or act == 1 and (not n & 4 or k == 2):
                continue
            value = tie if k == 3 else much[i]
            if value < 0.05:
                continue
            a, mid = axes[i], mids[i]
            o0, o1 = (1, 2) if a == 0 else (0, 2) if a == 1 else (0, 1)
            value *= min(1.0, min(abs(mid[o0]), abs(mid[o1])) / 0.22)
            idx, u = st["rails"][a, int(mid[o0] > 0), int(mid[o1] > 0)]
            lo, hi = sorted((p[i][a], q[i][a]))
            part, onto = idx[bisect_left(u, lo):bisect_left(u, hi)], ties if k == 3 else line
            onto[part] = np.maximum(onto[part], np.float32(value))
    wide = 0.17 if held else (0.055 + 0.03 * st["hit"] + 0.05 * calm + 0.05 * white) * f.size
    spots, inner = shape.tolist(), deep.tolist()
    for n in range(16):
        if act == 0 and (n & 6) != 4 or act == 1 and not n & 4:
            continue
        v = spots[n]
        for a in ((0,) if act == 0 else (0, 1, 2)):
            o0, o1 = (1, 2) if a == 0 else (0, 2) if a == 1 else (0, 1)
            near = min(1.0, min(abs(v[o0]), abs(v[o1])) / 0.22)
            idx, u = st["rails"][a, int(v[o0] > 0), int(v[o1] > 0)]
            spot = v[a] * burst
            dots[idx[bisect_left(u, spot - wide):bisect_left(u, spot + wide)]] += np.float32(near * (0.45 + 0.55 * inner[n]))

    if solid > 0.03 and not held:
        green = st["green"] if act else np.ones(f.cube.n, bool)
        if s.drops and s.drops % 2 == 0 and s.scene % 2:  # inside out: the box and its joins trade strips
            green = ~green
        rgb += np.outer(line * green * (solid * alive), c["sour"])
        rgb += np.outer(ties * ~green * (min(1.0, solid * 1.2) * alive), c["violet"] * 1.1)
    rgb *= s.light
    # Corners last. Where two are in the same place they go violet.
    met = np.clip((dots - 0.95) * 4, 0, 1) * min(1.0, 0.35 + storm) * (1 - white) * (1 - 0.7 * calm)
    glow = np.minimum(dots, 1.0) * max(white, 0.40 + 0.60 * max(st["hit"], ear.voice * calm, 0.7 * storm, 0.5 * calm))
    if held:
        glow = np.minimum(1.0, 2 * dots)
    rgb *= (1 - 0.9 * np.minimum(1, 2 * dots))[:, None]
    pale = c["pale"] + (1 - c["pale"]) * white
    rgb += (np.outer(glow * (1 - met), pale) + np.outer(glow * met, c["violet"] * 1.6)) * (alive * max(white, s.hero_light))
    f.light("crush", c["violet"], 0.3 + 0.7 * storm)
