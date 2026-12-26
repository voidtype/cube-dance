"""The shadow of a box with one direction too many. A small sour-green cube sits inside a big faint one, joined
corner to corner, and as it crawls its inside slides out through a wall and becomes the outside, with nothing breaking.
The intro starts with one edge of it on one rail, then a flat piece, then the whole thing. In a breakdown only its
sixteen corners float. The drop crushes them all to the middle of the rails, lets them burst out and runs the crawl
so fast that corners pass through each other, violet where they meet. The second drop turns it two ways at once."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Creeps (Remastered Club Mix)", "artist": "Camille Jones, Fedde Le Grand", "bpm": 126.02, "seconds": 436}
SWATCHES = {"sour": "#b4ff00", "moss": "#1c4a00", "violet": "#8a00ff", "pale": "#eaffb0"}
KNOBS = {"crawl": Knob(1.0, 0.2, 2.0)}
PADS = {"crush": Pad("fire", "violet"), "corners": Pad("hold", "pale")}
FAR = 2.5  # how far off the lamp is that throws the shadow


def setup(cube):
    p = cube.xyz / np.abs(cube.xyz).max(axis=0)
    axis = np.abs(p).argmin(axis=1)
    rails = {}
    for a in range(3):
        b, c = [k for k in range(3) if k != a]
        for i in (0, 1):
            for j in (0, 1):
                idx = np.flatnonzero((axis == a) & ((p[:, b] > 0) == i) & ((p[:, c] > 0) == j))
                idx = idx[np.argsort(p[idx, a], kind="stable")]  # in order, so a stretch of rail is one slice
                rails[a, i, j] = idx, p[idx, a].astype(np.float64)
    corners = np.array([[1 if n >> k & 1 else -1 for k in range(4)] for n in range(16)], float)  # x y z w
    lines = [(n, n | 1 << k, k) for n in range(16) for k in range(4) if not n >> k & 1]
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "rails": rails, "corners": corners,
            "lines": lines, "turn": 0.0, "tilt": 0.0, "push": 0.0, "hit": 0.0, "crush": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(push=0.0, hit=0.0, crush=9.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    storm, calm = s.storm, 1 - s.drive
    if s.drop or f.pad["crush"].pressed:
        st["crush"] = 0.0
    st["crush"] += beats
    if h.note:
        st["hit"], st["push"] = 1.0, 1.0
    st["hit"] *= np.exp(-beats / 0.35)
    st["push"] *= np.exp(-beats / 0.25)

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
    burst = min(1.0, max(0.0, st["crush"] - 0.12) / 1.3)
    burst = 1 - (1 - burst) ** 3
    shape = np.clip(there[:, :3] * size[:, None], -1.0, 1.0)
    deep = np.clip((1 - there[:, 3]) / 2, 0, 1)  # 1 is the inside

    # How much of it has been let in: a flat piece on one rail, a slab, then all four directions
    act = 3 if s.drops or s.opened >= 96 else s.opened // 32
    line, dots, ties = (np.zeros(f.cube.n, np.float32) for _ in range(3))
    solid = (1 - 0.85 * calm) * (0.55 + 0.45 * max(st["hit"], 0.5 * h.level))
    if f.pad["corners"].held:
        solid = 0.0
    for n, m, k in st["lines"]:
        if act == 0 and (n & 6) != 4 or act == 0 and k in (1, 2) or act == 1 and (not n & 4 or k == 2):
            continue
        p, q = shape[n], shape[m]
        a = int(np.abs(q - p).argmax())
        o = [j for j in range(3) if j != a]
        mid = (p[o] + q[o]) / 2
        near = np.clip(np.abs(mid).min() / 0.22, 0, 1)
        d = (deep[n] + deep[m]) / 2
        idx, u = st["rails"][a, int(mid[0] > 0), int(mid[1] > 0)]
        lo, hi = sorted((p[a] * burst, q[a] * burst))
        part = idx[slice(*np.searchsorted(u, (lo, hi)))]
        much = np.float32(near * (0.03 + 0.97 * np.clip(2.1 * d - 0.95, 0, 1) ** 1.5))
        if k == 3 and storm > 0.3:  # the direction that shouldn't be there
            ties[part] = np.maximum(ties[part], np.float32(0.75 * near * storm))
        else:
            line[part] = np.maximum(line[part], much)
    wide = (0.055 + 0.03 * st["hit"] + 0.02 * storm) * f.size
    for n in range(16):
        if act == 0 and (n & 6) != 4 or act == 1 and not n & 4:
            continue
        v = shape[n]
        for a in ((0,) if act == 0 else (0, 1, 2)):
            o = [j for j in range(3) if j != a]
            near = np.clip(np.abs(v[o]).min() / 0.22, 0, 1)
            idx, u = st["rails"][a, int(v[o[0]] > 0), int(v[o[1]] > 0)]
            spot = v[a] * burst
            dots[idx[slice(*np.searchsorted(u, (spot - wide, spot + wide)))]] += np.float32(near * (0.45 + 0.55 * deep[n]))

    heat = np.clip(2.2 * line - 0.2, 0, 1)[:, None]
    rgb += (c["moss"] * (1 - heat) + c["sour"] * heat) * (line * solid * alive)[:, None]
    rgb *= (1 - ties)[:, None]
    rgb += c["violet"] * (ties * solid * alive * 1.2)[:, None]
    rgb *= s.light
    # Corners last. Where two are in the same place they go violet.
    met = np.clip((dots - 0.95) * 4, 0, 1) * min(1.0, 0.35 + storm)
    glow = np.minimum(dots, 1.0) * (0.35 + 0.65 * max(st["hit"], 0.8 * ear.voice * calm, 0.55 * storm))
    tone = c["pale"] * (1 - met)[:, None] + c["violet"] * met[:, None] * 1.6
    keep = (dots > 0.05)[:, None]
    rgb *= 1 - 0.8 * keep * np.minimum(dots, 1)[:, None]
    rgb += tone * (glow * alive * s.hero_light)[:, None]
    f.light("crush", c["violet"], 0.3 + 0.7 * storm)
