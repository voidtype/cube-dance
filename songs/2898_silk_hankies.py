"""Silk hankies out of a sleeve, and no end to them. A white cuff sits round one top corner and two
white fingertips tug a knotted string of squares, peach, sky, mint and cherry, down a post and along
the floor: one more every bar, then faster. A breakdown is one hankie falling like a leaf. The drop
yanks the whole string round the frame at breakneck speed, then a silk sheet is shaken out, hankies
are snapped open on single edges, and a second string runs into the first. Every sung syllable is a
tug: the fingertips pinch and flare, and a white crease runs back along the silk.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, slab, turned

API = 1
SONG = {"title": "Piri & Tommy - On & On (Extended Mix)", "artist": "", "bpm": 174.0, "seconds": 213}
SWATCHES = {"peach": "#ff7430", "sky": "#1f8dff", "mint": "#16f07c", "cherry": "#ff0c3c", "glove": "#fff4e6"}
KNOBS = {"silk": Knob(1.0, 0.2, 1.4), "tug": Knob(1.0, 0.4, 2.0)}
PADS = {"tug": Pad("fire", "glove"), "sheet": Pad("hold", "sky")}
LAPS = ((7, 5, 4, 0, 1, 3, 2, 6), (0, 2, 3, 7, 6, 4, 5, 1))  # two ways round eight edges, end to end
SCENES = ((0, 1, 2, 3), (3, 2, 0, 1), (2, 3, 1, 0))  # string, sheet, snapped edges, two strings


def _lap(cube, corners):
    """The lights along a closed walk: which, how far along in edges, and how far off its line."""
    best, u = np.full(cube.n, 9.0), np.zeros(cube.n)
    for k in range(8):
        a, b = cube.corner_xyz[corners[k]], cube.corner_xyz[corners[(k + 1) % 8]]
        t = np.clip((cube.xyz - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        off = np.linalg.norm(cube.xyz - a - t[:, None] * (b - a), axis=1)
        u, best = np.where(off < best, k + t, u), np.minimum(off, best)
    idx = np.flatnonzero(best < 0.24)
    return idx, u[idx].astype(np.float32), best[idx].astype(np.float32)


def setup(cube):
    at = Place(cube)
    cuff = np.linalg.norm(cube.xyz - cube.corner_xyz[7], axis=1)
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": at,
            "laps": [_lap(cube, c) for c in LAPS], "out": 0.0, "goal": 0.3, "tugs": [], "size": 0.5,
            "cuff": np.flatnonzero((cuff > 0.40) & (cuff < 0.52)), "link": np.flatnonzero(cuff < 0.16),
            "arm": np.abs(np.where(at.post, cube.xyz[:, 1], np.where(np.abs(at.x) < np.abs(at.z), cube.xyz[:, 0], cube.xyz[:, 2]))) / 1.3,
            "edges": [np.flatnonzero(at.edge == e) for e in range(12)], "snaps": [], "last": 0,
            "turn": 0.0, "shake": 0.0, "leaf": 0.0, "wave": 0.0, "beats": 0, "fast": 0.0}


def _string(rgb, lap, head, long, size, silk, wave, tugs, light, white, shift=0):
    """A knotted string of hankies, its head this far round the lap."""
    idx, u, off = lap
    q = (head - u) % 8
    on = q < long
    idx, q, off = idx[on], q[on], off[on]
    if not len(idx):
        return
    cell = np.floor(q / size)
    w = q / size - cell
    cloth = np.clip((0.5 - np.abs(w - 0.5)) * 9 * size - 0.25, 0, 1)  # pinched to nothing at each knot
    fold = 0.42 + 0.58 * np.square(np.sin(np.pi * (w * 1.5 + off * 3 + 0.7 * cell) - wave))
    rgb[idx] += silk[(cell.astype(int) + shift) % 4] * (cloth * fold * light)[:, None]
    crease = np.zeros(len(q), np.float32)
    for age in tugs:
        crease += np.clip(1 - np.abs(q - 2.2 * age) / 0.10, 0, 1) * max(0.0, 1 - age / 2)
    knot = (np.abs(w - 0.5) > 0.5 - 0.035 / size) * 0.35
    rgb[idx] += white * ((np.minimum(crease, 1) * 0.8 + knot) * light)[:, None]


def _fingers(rgb, lap, head, pinch, light, white):
    idx, u, off = lap
    ahead = (u - head + 4) % 8 - 4
    gap = 0.05 + 0.10 * (1 - pinch)
    tip = np.clip(2.5 - np.abs(np.abs(ahead) - gap) / 0.024, 0, 1)
    on = tip > 0
    rgb[idx[on]] = np.maximum(rgb[idx[on]] * (1 - tip[on, None]), white * (tip[on] * light)[:, None])


def _sheet(cube, rgb, silk, white, yaw, pitch, at, wave, light, one=None):
    """A square of silk in the air, lit where the frame cuts it. Four colours, or one."""
    p = turned(cube.xyz, yaw, pitch, 0.35, at)
    p[:, 1] += 0.13 * np.sin(2.6 * p[:, 0] + wave) + 0.08 * np.sin(3.4 * p[:, 2] - 1.3 * wave)
    d = slab(p, 0.17)
    idx = np.flatnonzero(d < 0.0)
    p, d = p[idx], d[idx]
    which = (p[:, 0] > 0) * 1 + (p[:, 2] > 0) * 2 if one is None else np.full(len(idx), one)
    hem = (d > -0.035)[:, None]
    rgb[idx] += np.where(hem, white * 0.55, silk[which % 4]) * light


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, cube = s.ear, f.dt / s.span, f.cube
    way = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st.update(out=0.0, goal=0.3, tugs=[], snaps=[], size=0.5, beats=0, fast=0.0)
    alive = min(1.0, 3 * f.energy)
    silk = np.stack((c["peach"], c["sky"], c["mint"], c["cherry"])) * k["silk"]
    white, storm = c["glove"], s.storm
    note = h.note or f.pad["tug"].pressed

    # --- the pulling ---
    if s.drop:
        st["fast"], st["size"], st["snaps"] = 1.0, 1.0, []
        st["goal"] += 4.0
    if storm < 0.15 and s.since > 40:
        st["size"] = 0.5
    st["fast"] *= np.exp(-beats / 6)
    st["tugs"] = [a + beats for a in st["tugs"] if a < 2][-3:]
    if note:
        st["tugs"].append(0.0)
        st["goal"] += (0.03 + 0.07 * storm) * k["tug"]
    if ear.beat and alive > 0.2 and (s.drive > 0.4 or not s.drops):
        st["beats"] += 1
        every = 4 if st["beats"] < 34 else 2
        if storm > 0.5:
            st["goal"] += 0.55 * k["tug"]
        elif st["beats"] % every == 1:
            st["goal"] += 0.5
    st["goal"] += beats * (0.75 * storm * k["tug"] + 0.03 * (1 - s.drive) * alive)
    st["out"] += way * (st["goal"] - st["out"]) * (1 - np.exp(-beats / 0.45))
    st["wave"] += way * beats * (0.35 + 0.9 * storm)
    st["shake"] = 1.0 if ear.beat and (s.drive > 0.4 or not s.drops) else st["shake"] * np.exp(-beats / 0.4)
    head = st["out"]
    order = SCENES[(max(1, s.drops) - 1) % 3]
    scene = order[s.scene % 4] if storm > 0.5 and s.drops else 0
    if f.pad["sheet"].held:
        scene = 1
    rest = float(np.clip((s.calm - 2) / 4, 0, 1)) * alive * (s.drops > 0)
    glow = (0.50 + 0.25 * st["shake"] + 0.35 * h.shine) * alive * (1 - 0.85 * rest)
    glow *= 0.75 + 0.55 * storm

    # --- the silk ---
    if scene in (0, 3):
        long = min(head, 4.0 + 1.5 * storm - 2.0 * rest)
        if scene == 3:
            long = 3.5
            _string(rgb, st["laps"][1], head * 0.8 + 2, long, st["size"], silk, -st["wave"], st["tugs"], glow, white, 2)
        _string(rgb, st["laps"][0], head, long, st["size"], silk, st["wave"], st["tugs"], glow, white)
    elif scene == 1:
        st["turn"] += way * beats * (0.10 + 0.55 * st["shake"])
        _sheet(cube, rgb, silk, white, 0.4 * st["turn"], st["turn"], (0, 0, 0), 3 * st["wave"], glow * 1.35)
    else:
        if ear.beat or note:  # another one, snapped open on an edge by itself
            st["last"] = (st["last"] + (5 if note else 7)) % 12
            st["snaps"] = st["snaps"][-4:] + [[0.0, st["last"], len(st["snaps"]) + st["beats"]]]
        for one in st["snaps"]:
            one[0] += beats
            idx = st["edges"][one[1]]
            arm = st["arm"][idx]
            half = min(1.0, one[0] * 5) * np.clip(1.25 - 0.22 * one[0], 0, 1)
            fold = 0.45 + 0.55 * np.square(np.sin(5 * arm - 2.5 * one[0]))
            cloth = (arm < half) * fold * np.clip(1.5 - 0.3 * one[0], 0, 1)
            rgb[idx] += silk[one[2] % 4] * (cloth * glow)[:, None]
            rgb[idx] += white * ((np.abs(arm - half) < 0.05) * 0.7 * glow)[:, None]

    # --- a breakdown: one of them, falling like a leaf ---
    if rest > 0.01:
        st["leaf"] += way * beats / 16
        n, down = divmod(st["leaf"], 1.0)
        sway = np.sin(TAU * 2 * down)
        _sheet(cube, rgb, silk, white, 0.8 * n + 0.5 * sway, 0.42 * sway, (0.3 * sway, 1.5 - 3.0 * down, 0),
               2 * st["wave"], (0.45 + 0.55 * h.level) * rest, int(n) % 4)

    # --- the sleeve ---
    rgb[st["cuff"]] = white * (0.42 * alive * (0.6 + 0.4 * st["shake"]))
    rgb[st["link"]] += c["cherry"] * (0.9 * ear.crack * alive)
    rgb *= s.light * (1 - 0.35 * h.shine * (scene != 0))

    # --- the hero: two fingertips, tugging ---
    pinch = min(1.0, st["tugs"][-1] * 1.5) if st["tugs"] else 1.0
    lit = (0.55 + 0.45 * h.shine + 0.4 * st["fast"]) * alive * s.hero_light
    _fingers(rgb, st["laps"][0], head, 1 - pinch, lit, white)
    if scene == 3:
        _fingers(rgb, st["laps"][1], head * 0.8 + 2, 1 - pinch, lit, white)
    f.light("tug", white, 0.3 + 0.7 * h.shine)


TAU = 2 * np.pi
