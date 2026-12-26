"""Prayer flags on a mountain pass. Hard squares of blue, white, red, green and yellow hang from the top of the
frame, a single string at first, and every sung or droned note is a gust you see arrive from one side, snapping each
flag open as it reaches it. In a breakdown the wind drops and butter lamps are lit at the feet, one by one.
The drop heaves a huge bronze prayer wheel round the lower frame, raised bars turning with a white-hot weight
swinging round it, while the flags stream out flat above. Later the poles fill with flags, and the wheel tips over.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, turned

API = 1
SONG = {"title": "Free Tibet (Vini Vici Remix)", "artist": "Highlight Tribe", "bpm": 138.0, "seconds": 474}
SWATCHES = {"sky": "#1238ff", "cloud": "#f2f4ff", "fire": "#ff1a12", "water": "#0fc93c", "earth": "#ffd000",
            "bronze": "#d8661a", "hot": "#fff0c4", "lamp": "#ff8a1e"}
KNOBS = {"wind": Knob(1.0, 0.3, 1.8), "wheel": Knob(1.0, 0, 1.3)}
PADS = {"gust": Pad("fire", "cloud"), "turn": Pad("hold", "bronze")}
LOOP = (3, 7, 6, 2)  # the corners round the top
FEET = (1, 5, 4, 0)


def setup(cube):
    top, ltop, pole, lpole = [], [], [], []
    for k in range(4):
        a, b = LOOP[k], LOOP[(k + 1) % 4]
        idx, u = cube.route(a, b)
        keep = (u < 0.5) | (np.linalg.norm(cube.xyz[idx] - cube.corner_xyz[b], axis=1) > 0.55)  # each corner once
        top.append(idx[keep]), ltop.append(u[keep] + k)
        idx, u = cube.route(a, FEET[k])
        keep = u > 0.12
        pole.append(idx[keep]), lpole.append(u[keep] + 4 + k)
    corner = cube.corner_xyz
    # Where every flag hangs: twenty round the top, then five down each pole
    home = [corner[LOOP[k]] + (corner[LOOP[(k + 1) % 4]] - corner[LOOP[k]]) * (j + 0.5) / 5 for k in range(4) for j in range(5)]
    home += [corner[LOOP[k]] + (corner[FEET[k]] - corner[LOOP[k]]) * (j + 0.5) / 5 for k in range(4) for j in range(5)]
    lamp = [np.flatnonzero((np.abs(cube.xyz - corner[c]) < 0.34).all(1) & (cube.xyz[:, 1] < -1.0)) for c in FEET]
    return {"hero": Hero("voice", 180, 1100), "score": Score(), "at": Place(cube),
            "idx": np.concatenate(top + pole), "l": np.concatenate([np.clip(v, n, n + 0.999) for n, v in enumerate(ltop + lpole)]).astype(np.float32),
            "home": np.array(home), "phase": cube.rng.random(40) * TAU, "blow": np.zeros(40), "lamp": lamp,
            "gusts": [], "from": 0.0, "spin": 0.0, "slide": 0.0, "tip": 0.0, "poles": 0.0, "speed": 0.0, "burn": 0.0}


def render(f, rgb):
    st, k, c, dt = f.state, f.knob, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["gusts"].clear()
        st["burn"] = 0.0
    alive = min(1.0, 5 * f.energy)
    storm, scene = s.storm * (s.drops > 0), s.scene % 3
    calm = s.drive < 0.5

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- the wind: a hard front that crosses the pass in two beats ---
    if s.drop:
        st["from"] += 2.1  # it swings round and hits from another side
        st["gusts"] = [[-1.5, st["from"], 1.0]]
        st["speed"] = 0.0
    blown = h.note or f.pad["gust"].pressed or ear.beat and s.drive > 0.5 and ear.beats % (2 if storm > 0.5 else 4) == 0
    if blown and (not st["gusts"] or st["gusts"][-1][0] > -0.7):
        if scene and storm > 0.5 and ear.beats % 16 == 0:
            st["from"] += 1.57
        st["gusts"] = st["gusts"][-4:] + [[-1.5, st["from"], 0.55 + 0.45 * min(1, h.level + storm)]]
    st["blow"] *= np.exp(-beats / (0.75 + 0.9 * h.held))
    for g in st["gusts"]:
        before = g[0]
        g[0] += beats * 1.5 * k["wind"]
        place = (st["home"][:, 0] * np.cos(g[1]) + st["home"][:, 2] * np.sin(g[1])) / 1.45 - 0.12 * st["home"][:, 1]
        hit = (place >= before) & (place < g[0])
        st["blow"][hit] = np.maximum(st["blow"][hit], g[2])
    st["gusts"] = [g for g in st["gusts"] if g[0] < 1.7]
    blow = st["blow"]
    st["phase"] += beats * (0.5 + 7.0 * blow + 1.5 * storm)

    # --- the flags ---
    ease("poles", float(storm > 0.5 and scene == 1), 1.0)
    st["slide"] += beats * 0.4 * storm
    l = st["l"]
    top = l < 4
    cell = l * 5 + np.where(top, st["slide"], 0)
    which = np.floor(cell).astype(int)
    here = np.where(top, which % 20, which)  # the flag that owns this light, for its colour and flap
    spot = np.where(top, np.floor(l * 5).astype(int) % 20, which)
    snap = np.abs(np.cos(st["phase"]))
    flat = max(0.0, 1 - s.since / 24) * storm  # just after a drop they're pulled out straight
    half = 0.13 + 0.25 * snap * (0.35 + 0.65 * blow)
    half = half + (0.40 - half) * flat
    lean = 0.10 * np.sin(st["phase"]) * blow
    cloth = np.abs(cell - which - 0.5 - lean[here]) < half[here]
    if s.drops or f.track is None and s.opened > 96:
        strings = 4
    else:
        strings = 1 + min(3, s.opened // 32)
    hung = np.where(top, l < strings, st["poles"] > (l - 4) % 1)
    glow = 0.20 + 0.85 * np.maximum(blow[spot], 0.7 * flat)
    dye = np.array([c[x] for x in ("sky", "cloud", "fire", "water", "earth")])
    shown = np.flatnonzero(cloth & hung)
    flags = dye[which[shown] % 5] * (glow[shown] * alive * s.hero_light)[:, None]

    # --- the wheel ---
    turning = max(storm, f.pad["turn"].held) * k["wheel"]
    ease("speed", turning * (0.55 + 0.2 * (s.drops >= 2)), 2.5)
    st["spin"] += beats * st["speed"] * (0.75 + 0.5 * ear.rumble)
    ease("tip", 0.95 * (storm > 0.5 and scene == 2), 2.0)
    if turning > 0.02:
        tip = st["tip"]
        if tip > 0.02:
            p = turned(f.cube.xyz, 0.12 * st["spin"], tip, 0, (0, -0.55 * (1 - tip), 0))
            level, around = p[:, 1], np.arctan2(p[:, 2], p[:, 0]) / TAU
        else:
            level, around = f.cube.xyz[:, 1] + 0.55, st["at"].around
        high = np.abs(level)
        tall = 0.88 - 0.50 * tip
        bar = (around * 9 - st["spin"] + 0.45 * level) % 1
        letter = bar < 0.42
        band = high < tall * (0.35 + 0.65 * min(1.0, s.since / 1.5) if s.since < 900 else 1.0)
        rim = band & (high > tall - 0.09)
        wheel = (band * letter * (0.62 + 0.38 * ear.thump) + rim * 0.8) * (1 - 0.65 * st["poles"] * (f.cube.xyz[:, 1] > -0.95))
        rgb += c["bronze"] * (np.minimum(wheel, 1.0) * turning)[:, None]
        edge = band & (bar < 0.07)  # light catches the leading side of each raised letter
        rgb += c["hot"] * (edge * (0.55 * turning * (1 - 0.65 * st["poles"])))[:, None]
        # The weight on its chain, once round every two beats
        gap = (st["spin"] * 0.9 - around) % 1
        weight = band & (level < -0.2) & (gap < 0.03 + 0.05 * storm)
        rgb[weight] = c["hot"] * turning

    # --- butter lamps in the still air ---
    ease("burn", 4.0 if calm and s.calm > 4 and s.drops else 0.0, 14 if calm else 0.5)
    for n, idx in enumerate(st["lamp"]):
        lit = np.clip(st["burn"] * 1.25 - n, 0, 1)
        if lit > 0.02:
            flick = 0.72 + 0.2 * np.sin(f.t * (5.1 + n) + 2 * n) * np.sin(f.t * 3.3 + n)
            tall = f.cube.xyz[idx, 1] < -1.24 + 0.26 * flick
            rgb[idx] += c["lamp"] * (tall * lit * flick * alive)[:, None]

    rgb *= s.light
    rgb[st["idx"][shown]] = flags.astype(np.float32)
    f.light("gust", c["cloud"], 0.2 + 0.8 * h.shine)
