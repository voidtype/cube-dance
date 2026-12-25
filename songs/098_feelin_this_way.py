"""Skin and goosebumps. The dark frame is skin, and one coral fingertip travels over it while tiny
hairs of light stand up behind it, one by one, then lie down again.

The voice is the fingertip: every syllable presses it into the skin, bristling a patch around it and
sending two bright ripples off along the frame, and high notes lead it up, low ones down. The kick makes
standing hairs twitch taller and the snare turns their tips cold. Intro: one finger, one edge, until a
violet one answers from the far side. Verses: fingers walk over the skin, a step a beat. Breakdown: a slow
violet breath, one hard ring sliding over the frame, with cold hairs standing inside it.
Each drop is a different touch, slapped on hard and then torn open by a shiver: a palm, two palms from
opposite sides, a whole open hand, two hands crossed. The choruses drag five fingers over the cube, lean
two bodies together with a gold solid where they meet, and comb two hands across each other. In between, a
grip closes along two opposite edges, coral and violet, and holds; before a drop it lets go bit by bit.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Walkers, inside, skin

API = 1
SONG = {"title": "Feelin' This Way", "artist": "Brookes Brothers/Danny Byrd", "bpm": 174, "seconds": 270}
SWATCHES = {"coral": "#ff4a30", "blush": "#d81848", "hair": "#ffc27a", "cold": "#86c8ff",
            "violet": "#6a2cff", "touch": "#ffe6d2", "gold": "#ffa818"}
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
    # A grip: two opposite edges, and how far along each light is. Posts first, then the level ones.
    x, y, z = xyz.T
    grips = []
    for u, v, w in ((x, z, y), (x, -z, y), (y, z, x), (y, x, z)):
        edge, u01 = np.minimum(np.abs(u), np.abs(v)) > 0.9, np.clip(w / 2.6 + 0.5, 0, 1)
        grips.append((edge & (u > 0) & (v > 0), edge & (u < 0) & (v < 0), u01))
    return {"grips": grips, "grip": 0.0, "hero": Hero("voice", 300, 1200), "score": Score(), "xyz": np.ascontiguousarray(xyz.T),
            "root": np.abs((follicle / 0.26) % 1.0 - 0.5) * 2, "strokes": strokes,
            "corner": np.asarray(cube.corner_xyz, np.float32),
            "goose": np.zeros(cube.n, np.float32), "warm": np.zeros(cube.n, np.float32),
            "chill": np.zeros(cube.n, np.float32),
            "from": 1, "axis": 1, "along": 0.0, "push": 0.0, "press": 0.0,
            "twitch": 0.0, "snare": 0.0, "wave": 9.0, "origin": np.zeros(3, np.float32),
            "walk": Walkers(cube, 5), "ripple": 9.0, "hit": 0, "turn": 0.0, "breath": 0.0, "other": 0.0, "extra": 99.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    goose, warm, chill = st["goose"], st["warm"], st["chill"]
    if f.discontinuity:
        goose[:] = warm[:] = chill[:] = 0
        st["wave"] = st["ripple"] = 9.0
    alive = min(1.0, 3 * f.energy)
    step = 0.0 if f.freeze else beats
    storm = s.storm if s.drops else 0.0
    wild = float(np.clip((storm - 0.6) / 0.25, 0, 1))  # only a real chorus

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
        st["push"], st["press"], st["ripple"] = 1.0, 1.0, 0.0
    st["push"] *= np.exp(-beats / 0.8)
    st["press"] *= np.exp(-beats / 0.7)
    st["ripple"] += step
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
    scene = (int(s.scene) + max(0, s.drops - 1)) % 3
    # Verses: five fingers walk, each beat a quick step and then a rest
    strolling = alive * (1 - wild) * float(np.clip((s.drive - 0.4) * 3, 0, 1)) * (s.drops > 0)
    feet = None
    if strolling > 0.02 and scene != 1:
        st["walk"].move(step * 0.75 * np.exp(-f.audio.beat / 0.3))
        feet = np.clip(st["walk"].light(0.36).max(axis=1) * 4, 0, 1) * strolling
        touch(feet, 0.6)
    if st["press"] > 0.3:
        touch(np.clip(1.5 - gap / (0.30 + 0.38 * h.level), 0, 1) * 0.9 * st["press"] * alive)

    # --- the breakdown: a warm breath goes over, and the hairs rise and sink ---------------
    st["breath"] += step / 16
    ring = None
    float_ = float(np.clip((s.calm - 2) / 6, 0, 1)) * alive
    if float_ > 0.01:
        w = 2 * np.pi * st["breath"]
        middle = np.array([1.25 * np.sin(w), 0.7 * np.sin(0.62 * w), 1.25 * np.cos(w)], np.float32)
        shell = _far(st, middle) - 1.55 - 0.30 * np.sin(4 * w)
        cloud = inside(shell, 0.05) * float_
        ring = skin(shell, 0.30) * float_
        rate = min(1.0, beats * 0.9)
        goose += np.maximum(0.85 * cloud - goose, 0) * rate
        chill += np.maximum(0.8 * cloud - chill, 0) * rate

    # --- the drop ----------------------------------------------------------------------
    if s.drop or f.pad["shiver"].pressed:
        st["wave"], st["origin"] = 0.0, tip.copy()
        st["hit"] = (s.drops - 1) % 4 if s.drop else 0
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

    # The touch itself: a hard print in full colour for most of a beat, then a hole tears it open
    prints, landed = [], st["wave"] / 1.9
    if landed < 3:
        spot = st["origin"]
        near = _far(st, spot)
        kept = np.clip((near - max(0.0, landed - 0.8) * 2.6) * 20, 0, 1)
        if st["hit"] == 0:  # a palm, gold in the middle
            palm = inside(near - 2.2, 0.02) * kept
            prints = [(palm, "coral"), (palm * inside(near - 1.0, 0.02), "gold")]
        elif st["hit"] == 1:  # two palms, from either side
            one, two = _far(st, 0.7 * spot) - 1.75, _far(st, -0.7 * spot) - 1.75
            prints = [(inside(one) * kept, "coral"), (inside(two) * kept, "violet"),
                      (inside(np.maximum(one, two)) * kept, "gold")]
        elif st["hit"] == 2:  # the whole hand
            finger, p = st["strokes"][0]
            prints = [(finger * kept, "coral"), (finger * inside(p) * kept, "gold")]
        else:  # two hands crossed
            (one, p), (two, q) = st["strokes"][1], st["strokes"][3]
            one, two = one * inside(-p - 0.3), two * inside(-q - 0.3)
            prints = [(one * kept, "coral"), (two * kept, "violet"), (one * two * kept, "gold")]

    hands = []  # (stroke, beats into it, tone)
    if wild > 0.02 and s.since > 3.5:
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
        touch(under * (behind < 0.7) * max(wild, 0.6), 0.5)
        tips.append((under * np.clip((0.75 - behind) * 14, 0, 1), tone))

    # A grip closes along two opposite edges, holds for two bars and moves on: early in the first
    # chorus, and in any chorus that carries on without its drums. Before a drop it lets go.
    holding = s.drops > 0 and 2.5 < s.since < 48 and (s.drops == 1 and s.scene == 0 or s.calm > 4 and f.energy > 0.3)
    st["grip"] += (float(holding) - st["grip"]) * (1 - np.exp(-beats / 0.7))
    grip, leaving = [], s.togo < 8 and s.since > 20
    if leaving:
        one, two, u = st["grips"][0]
        kept = np.clip((min(1.0, 0.15 + s.togo / 7) - u) * 24, 0, 1)
        grip = [(one * kept, "coral"), (two * kept, "violet")]
    elif st["grip"] > 0.02:
        one, two, u = st["grips"][int(s.since // 8) % 4]
        t = s.since % 8
        grip = [(m * np.clip((t - q) * 24, 0, 1) * np.clip((q - t + 7) * 24, 0, 1) * st["grip"], name)
                for m, q, name in ((one, u, "coral"), (two, 1 - u, "violet"))]

    bodies, lens = [], None
    st["turn"] += step / 16
    if storm > 0.05 and scene == 1 and s.since > 2:
        w = 2 * np.pi * st["turn"]
        reach = 0.78 + 0.20 * np.cos(2 * np.pi * (ear.beats % 8 + f.audio.beat) / 8)  # leaning in and out
        lean = np.array([np.cos(w), 0.55 * np.sin(1.5 * w), np.sin(w)], np.float32) * reach
        one, two = _far(st, lean) - 1.78, _far(st, -lean) - 1.78
        bodies = [(skin(one, 0.17), "coral"), (skin(two, 0.17), "violet")]
        both = np.maximum(one, two)
        touch(inside(both, 0.03) * storm)
        lens = inside(both + 0.22, 0.02) * wild  # gold flesh, with a rim of hairs round it

    # --- light it: the hairs, the warmth left on the skin, then whatever touches it ----------
    tall = np.clip(goose, 0, 1) * (0.60 + 0.22 * st["twitch"] * s.drive)
    hair = np.clip((tall - st["root"]) * 7, 0, 1) * (goose > 0.06)
    ice = np.clip(chill + 0.55 * st["snare"] * s.drive * (goose > 0.55), 0, 1)[:, None]
    stand = np.clip(goose * 1.3 - 0.2, 0, 1)[:, None]
    tone = c["blush"] + (c["hair"] - c["blush"]) * stand
    tone = tone + (c["cold"] - tone) * ice
    rgb += tone * (hair * (0.45 + 0.70 * goose) * k["hairs"] * alive)[:, None]
    rgb += c["blush"] * (warm * 0.45 * alive)[:, None]
    if not leaving:
        for shape, name in grip:
            rgb *= (1 - shape)[:, None]
            rgb += c[name] * (shape * (0.85 + 0.25 * st["twitch"]) * alive)[:, None]
    for shape, name in bodies:
        rgb += c[name] * (shape * storm * (0.65 + 0.35 * st["twitch"]) * alive)[:, None]
    for shape, name in tips:
        rgb += c[name] * (shape * max(storm, 0.6) * 1.4 * alive)[:, None]
    if len(tips) == 2:  # fingers crossing light up gold
        cross = tips[0][0] * tips[1][0]
        rgb *= (1 - cross)[:, None]
        rgb += c["gold"] * (1.3 * cross * alive)[:, None]
    if lens is not None:
        rgb *= (1 - 0.9 * lens)[:, None]
        rgb += c["gold"] * (lens * (0.55 + 0.45 * st["snare"]) * alive)[:, None]
    if ring is not None:
        rgb += c["violet"] * ring[:, None]
    if feet is not None:
        rgb *= (1 - 0.8 * feet)[:, None]
        rgb += c["coral"] * feet[:, None]
    for shape, name in prints:  # each covers the one before
        rgb *= (1 - shape)[:, None]
        rgb += c[name] * (1.25 * shape * max(alive, 0.6))[:, None]
    if bolt is not None:
        rgb += c["cold"] * (1.3 * bolt * np.clip(5.2 - st["wave"], 0, 1))[:, None]
    rgb *= s.light * (1 - 0.35 * h.shine)
    if leaving:  # stays lit while the rest goes dark, then is gone for the last beat
        for shape, name in grip:
            rgb *= (1 - shape)[:, None]
            rgb += c[name] * (shape * s.hero_light ** 2 * alive)[:, None]

    # Every syllable sends a pair of ripples off along the frame
    if st["ripple"] < 1.2:
        ripple = skin(gap - 0.25 - 1.1 * st["ripple"], 0.12) * (1 - st["ripple"] / 1.2)
        rgb += c["touch"] * (ripple * k["touch"] * alive * s.hero_light)[:, None]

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
