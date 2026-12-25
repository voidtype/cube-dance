"""Skin and goosebumps. The dark frame is skin, and one coral fingertip travels over it while tiny
hairs of light stand up behind it, one by one, then lie down again.

The voice is the fingertip: every syllable presses it into the skin, bristling a patch around it,
and high notes lead it up the frame, low ones down. The kick makes standing hairs twitch taller and
the snare turns their tips cold. Intro: one finger, one edge,
until a violet one answers from the far side. Breakdown: a slow warm breath passes
and the hairs rise and sink with it. First drop: the touch lands and a shiver bolts out from
that very spot, then an open hand, five fingers with the middle one ahead, drags across the cube
every bar. Second drop: two bodies, one coral and one cold violet, lean into each other,
and hairs blaze gold only where they touch. Later two hands comb across one another.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, inside, skin

API = 1
SONG = {"title": "Feelin' This Way", "artist": "Brookes Brothers/Danny Byrd", "bpm": 174, "seconds": 270}
SWATCHES = {"coral": "#ff4a30", "blush": "#d81848", "hair": "#ffc27a", "cold": "#86c8ff",
            "violet": "#6a2cff", "touch": "#ffe6d2"}
KNOBS = {"touch": Knob(1.0, 0, 1.5), "hairs": Knob(1.0, 0.2, 1.4), "linger": Knob(1.0, 0.4, 2.5)}
PADS = {"shiver": Pad("fire", "cold"), "hand": Pad("fire", "coral")}
AXES = (4, 2, 1)
FINGERS = (-0.30, 0.10, 0.24, 0.12, -0.12)  # how far ahead each fingertip is, thumb first


def _unit(*v):
    return np.array(v, np.float32) / np.linalg.norm(v)


def _far(st, spot):
    """Metres from every light to a spot."""
    x, y, z = st["xyz"]
    a, b, c = (float(v) for v in spot)
    return np.sqrt((x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2)


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    # Hairs grow at even steps along each strip, in line with those on the strip beside it
    follicle = np.zeros(cube.n, np.float32)
    for part in cube.runs:
        p = xyz[part]
        follicle[part] = p[:, np.ptp(p, axis=0).argmax()]
    # Which way a hand drags, and the way its fingers are spread
    ways = [(_unit(1, -0.5, 0.35), _unit(0.45, 1, 0.55)), (_unit(-0.4, 0.6, 1), _unit(1, 0.7, -0.1)),
            (_unit(-1, -0.4, -0.5), _unit(-0.5, 1, 0.5)), (_unit(0.4, 0.7, -1), _unit(1, -0.6, 0.1))]
    strokes = []
    for along, spread in ways:
        q, p = xyz @ spread / 0.46 + 2, xyz @ along
        which = np.clip(np.rint(q), 0, 4).astype(int)
        strokes.append((np.abs(q - which) < 0.21, p - np.array(FINGERS, np.float32)[which]))
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "xyz": np.ascontiguousarray(xyz.T),
            "root": np.abs((follicle / 0.26) % 1.0 - 0.5) * 2, "strokes": strokes,
            "corner": np.asarray(cube.corner_xyz, np.float32),
            "goose": np.zeros(cube.n, np.float32), "warm": np.zeros(cube.n, np.float32),
            "chill": np.zeros(cube.n, np.float32),
            "from": 1, "axis": 1, "along": 0.0, "push": 0.0, "press": 0.0,
            "twitch": 0.0, "snare": 0.0, "wave": 9.0, "origin": np.zeros(3, np.float32),
            "turn": 0.0, "breath": 0.0, "other": 0.0, "extra": 99.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    goose, warm, chill = st["goose"], st["warm"], st["chill"]
    if f.discontinuity:
        goose[:] = warm[:] = chill[:] = 0
        st["wave"] = 9.0
    alive = min(1.0, 3 * f.energy)
    step = 0.0 if f.freeze else beats
    storm = s.storm if s.drops else 0.0

    # Skin remembers a touch for a bar or so
    goose *= np.exp(-beats / ((2.2 if storm > 0.5 else 3.6) * k["linger"]))
    warm *= np.exp(-beats / 1.1)
    chill *= np.exp(-beats / 1.6)
    st["twitch"] = 1.0 if ear.beat else st["twitch"] * np.exp(-beats / 0.35)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.6)

    def touch(amount, heat=0.0):
        np.maximum(goose, amount, out=goose)
        if heat:
            np.maximum(warm, amount * heat, out=warm)

    # --- the fingertip, which is the voice -------------------------------------------
    if h.note:
        st["push"], st["press"] = 1.0, 1.0
    st["push"] *= np.exp(-beats / 0.8)
    st["press"] *= np.exp(-beats / 0.7)
    pace = (0.14 + 0.30 * s.drive + 0.55 * st["push"]) * (0.45 if s.calm > 4 else 1.0)
    st["along"] += step * pace
    if st["along"] >= 1:
        st["along"] %= 1.0
        st["from"] ^= AXES[st["axis"]]
        corner = st["corner"]
        here, choices = corner[st["from"]][1], [a for a in range(3) if a != st["axis"]]
        rise = [corner[st["from"] ^ AXES[a]][1] - here for a in choices]
        up = int(np.argmax(np.abs(rise)))
        wanted = abs(rise[up]) > 1 and (h.pitch - 0.45) * rise[up] > 0
        st["axis"] = choices[up] if wanted else choices[int(f.cube.rng.integers(2))]
    a, b = st["corner"][st["from"]], st["corner"][st["from"] ^ AXES[st["axis"]]]
    tip = a + (b - a) * st["along"]
    gap = _far(st, tip)
    touch(np.clip(1.6 - gap / 0.17, 0, 1) * alive, 0.8)
    # Once the song has opened up somebody touches back, always from the far side
    st["other"] += (float(s.drive > 0.5 and (s.drops > 0 or s.opened > 32)) - st["other"]) * (1 - np.exp(-beats / 2))
    far = _far(st, -tip) if st["other"] > 0.02 else None
    if far is not None:
        touch(np.clip(1.6 - far / 0.17, 0, 1) * alive * st["other"])
    if st["press"] > 0.3:
        touch(np.clip(1.5 - gap / (0.30 + 0.38 * h.level), 0, 1) * 0.9 * st["press"] * alive)

    # --- the breakdown: a warm breath goes over, and the hairs rise and sink ---------------
    st["breath"] += step / 16
    float_ = float(np.clip((s.calm - 2) / 6, 0, 1)) * alive
    if float_ > 0.01:
        w = 2 * np.pi * st["breath"]
        middle = np.array([1.25 * np.sin(w), 0.7 * np.sin(0.62 * w), 1.25 * np.cos(w)], np.float32)
        cloud = inside(_far(st, middle) - 0.85 - 0.30 * np.sin(4 * w), 0.22) * float_
        rate = min(1.0, beats * 0.9)
        goose += np.maximum(0.62 * cloud - goose, 0) * rate
        warm += np.maximum(0.30 * cloud - warm, 0) * rate

    # --- the drop ----------------------------------------------------------------------
    if s.drop or f.pad["shiver"].pressed:
        st["wave"], st["origin"] = 0.0, tip.copy()
        goose *= 0.0
    st["wave"] += step * 1.9
    if f.pad["hand"].pressed:
        st["extra"] = 0.0
    st["extra"] += step
    bolt = None
    if st["wave"] < 5.2:  # metres the shiver has run from where the finger was
        away = _far(st, st["origin"]) - st["wave"]
        bolt = skin(away, 0.30)
        touch(bolt)
        np.maximum(chill, bolt, out=chill)

    scene = (int(s.scene) + max(0, s.drops - 1)) % 3
    hands = []  # (stroke, beats into it, tone)
    if storm > 0.05 and s.since > 3.5:
        t = ear.beats % 4 + f.audio.beat
        bar = ear.beats // 4
        if scene == 0:
            hands = [(bar % 4, t, "coral")]
        elif scene == 2:  # a cold hand answers the warm one, half a bar behind and the other way
            hands = [(bar % 4, t, "coral"), ((bar + (t < 2) + 1) % 4, (t + 2) % 4, "violet")]
    if st["extra"] < 4:
        hands.append((1, st["extra"], "coral"))
    tips = []
    for way, t, tone in hands:
        finger, p = st["strokes"][way]
        ease = min(1.0, t / 3.2)
        behind = (-2.4 + 4.8 * ease * (2 - ease)) - p  # quick at first, then it lingers
        under = finger * np.clip(behind * 14, 0, 1)
        touch(under * (behind < 0.7) * max(storm, 0.6), 0.5)
        tips.append((under * np.clip((0.50 - behind) * 9, 0, 1), tone))

    bodies = []
    st["turn"] += step / 16
    if storm > 0.05 and scene == 1 and s.since > 2:
        w = 2 * np.pi * st["turn"]
        reach = 0.78 + 0.20 * np.cos(2 * np.pi * (ear.beats % 8 + f.audio.beat) / 8)  # leaning in and out
        lean = np.array([np.cos(w), 0.55 * np.sin(1.5 * w), np.sin(w)], np.float32) * reach
        one, two = _far(st, lean) - 1.78, _far(st, -lean) - 1.78
        bodies = [(skin(one, 0.17), "coral"), (skin(two, 0.17), "violet")]
        touch(inside(np.maximum(one, two), 0.03) * storm)

    # --- light it: the hairs, the warmth left on the skin, then whatever touches it ----------
    tall = np.clip(goose, 0, 1) * (0.60 + 0.22 * st["twitch"] * s.drive)
    hair = np.clip((tall - st["root"]) * 7, 0, 1) * (goose > 0.06)
    ice = np.clip(chill + 0.55 * st["snare"] * s.drive * (goose > 0.55), 0, 1)[:, None]
    stand = np.clip(goose * 1.3 - 0.2, 0, 1)[:, None]
    tone = c["blush"] + (c["hair"] - c["blush"]) * stand
    tone = tone + (c["cold"] - tone) * ice
    rgb += tone * (hair * (0.35 + 0.75 * goose) * k["hairs"] * alive)[:, None]
    rgb += c["blush"] * (warm * 0.45 * alive)[:, None]
    for shape, name in bodies:
        rgb += c[name] * (shape * storm * (0.65 + 0.35 * st["twitch"]) * alive)[:, None]
    for shape, name in tips:
        rgb += c[name] * (shape * max(storm, 0.6) * 1.4 * alive)[:, None]
    if bolt is not None:
        rgb += c["cold"] * (1.3 * bolt * np.clip(5.2 - st["wave"], 0, 1))[:, None]
    rgb *= s.light * (1 - 0.35 * h.shine)

    # The fingertip stays on top: a hot point in a coral pad, wider while a word is pressed in
    size = 0.13 + 0.10 * st["press"] + 0.07 * h.level
    pad = np.clip((size * 1.7 - gap) * 14, 0, 1)
    core = np.clip((size * 0.85 - gap) * 16, 0, 1)
    glow = (0.55 + 0.45 * max(h.shine, st["press"])) * k["touch"] * alive * s.hero_light
    rgb *= (1 - 0.85 * pad * min(1.0, glow))[:, None]
    rgb += c["coral"] * (pad * glow)[:, None] + c["touch"] * (core * glow)[:, None]
    if far is not None:
        reply = np.clip((size * 1.4 - far) * 14, 0, 1) * st["other"] * glow
        rgb *= (1 - 0.8 * np.clip(reply, 0, 1))[:, None]
        rgb += (c["violet"] + 0.25 * c["cold"]) * reply[:, None]
    f.light("shiver", c["cold"], 0.3 + 0.7 * st["snare"])
    f.light("hand", c["coral"], 0.3 + 0.7 * storm)
