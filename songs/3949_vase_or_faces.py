"""Rorschach: a vase, or two people about to speak. Never both.

A dull bone urn stands in the middle of the cube: its wide lip is on the roof edges, its foot on the floor edges, and
the posts are black. Then the bass leans on it and the black is what you're looking at: the two front posts are faces in
profile, brow, nose, lips and chin, nose to nose, and the urn is only the gap between them. A kick shows the
faces, a snare the vase. The drop turns the dark to wet oxblood: the mouths open with the bass, and the heads lean in along
the roof and floor until there is no gap left. Clear notes are words, passed over the roof from one mouth to the
other. Every other scene the card is an ink blot, folded down the middle. The second drop is the
negative: bone faces, a blood-red vase.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rorschach", "artist": "Ivy Lab", "bpm": 87.0, "seconds": 246}
SWATCHES = {"bone": "#f2dcb4", "blood": "#cc0616", "wet": "#ff3848", "word": "#fff6e6"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    p = np.abs(np.stack((x, y, z), 1))
    axis = p.argmin(axis=1)
    post = (axis == 1) | (at.corner & (p[:, 1] < 0.9))
    rail = ~post
    out = np.where(axis == 2, p[:, 2], p[:, 0])  # along a rail: 0 in its middle, 1 in a corner
    # A profile: where the inner strips of a post belong to the face. The rest of the time only its outer side does.
    bulge = np.zeros(cube.n, bool)
    for middle, half in ((0.52, 0.10), (0.10, 0.17), (-0.20, 0.055), (-0.42, 0.055), (-0.72, 0.10)):
        bulge |= np.abs(y - middle) < half
    skin = post & (bulge | (np.maximum(p[:, 0], 0) > 0.88))
    # Ink folded down the middle: the same on the left as on the right
    fold = np.stack((p[:, 0], y, z), 1)
    waves = []
    for size in (2.3, 3.4, 5.1):
        way = cube.rng.normal(size=(2, 3))
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        waves.append((fold @ (way * size).T + cube.rng.random(2) * 6.283).astype(np.float32))
    return {"hero": Hero("lead", 380, 1100), "low": Hero("bass"), "score": Score(), "y": y.astype(np.float32),
            "post": post, "rail": rail, "out": out.astype(np.float32), "skin": skin, "waves": waves,
            "roof": rail & (y > 0) & (axis == 0) & (z > 0.6), "x": x.astype(np.float32),
            "eye": post & (np.abs(y - 0.33) < 0.075), "front": z > 0.6, "back": z < -0.6,
            "dim": np.where(z > 0.6, 1.0, np.where(z > -0.6, 0.65, 0.5)).astype(np.float32),
            "face": 0.0, "held": 9.0, "gap": 0.62, "mouth": 0.0, "ink": 0.0, "wet": 0.0, "words": [], "side": 1.0, "hit": 0.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    low = q["low"].hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        q["words"].clear()
    alive = min(1.0, 4 * f.energy)
    loud = 1.0 if s.since < 12 else float(np.clip(s.drive * 1.2 - 0.1, 0, 1)) * (0.6 if not s.drops else 1.0)
    wound = float(np.clip((7 - s.togo) / 6, 0, 1)) if s.since > 8 else 0.0
    negative = s.drops > 0 and s.drops % 2 == 0
    blot = s.drops > 0 and int(s.scene) % 2 == 1 and loud > 0.5

    # --- which one is in front
    q["held"] += beats
    was = q["face"]
    if s.drop:
        q["face"] = 1.0
    elif q["held"] > 0.3:
        if ear.snap and was and not ear.kick:
            q["face"] = 0.0
        elif (ear.kick or low.note) and not was:
            q["face"] = 1.0
        elif was and q["held"] > (1.6 if loud > 0.4 else 0.9) and low.level < 0.7 or q["held"] > 3 and was:
            q["face"] = 0.0
    if q["face"] != was or s.drop:
        q["held"], q["hit"] = 0.0, 1.0
        q["gap"] = 0.66 if q["face"] else 0.30
    q["hit"] *= np.exp(-beats / 0.35)
    face = q["face"] > 0.5

    # --- the gap between the faces is the vase, and the faces lean in on it
    if face:
        to = 0.66 - 0.66 * min(1.0, q["held"] / 1.1) * loud
    else:
        to = 0.58 + 0.14 * loud * q["hit"]
    to *= 1 - 0.8 * wound
    q["gap"] += (to - q["gap"]) * (1 - np.exp(-beats / 0.12))
    q["mouth"] += ((0.05 + 0.20 * low.level * loud) - q["mouth"]) * (1 - np.exp(-beats / 0.08))
    q["wet"] += beats * (0.25 + 0.5 * low.level)
    q["ink"] += beats * (0.10 + 0.25 * loud)
    gap, y = q["gap"], q["y"]
    lip = np.where(y > 0, 1.0, 0.8)  # the vase has a wide lip and a smaller foot

    if blot:
        a, b, d = q["waves"]
        t = q["ink"]
        ink = np.cos(a[:, 0] + t) * np.cos(a[:, 1] - 0.7 * t) + 0.8 * np.cos(b[:, 0] - 1.1 * t) * np.cos(b[:, 1] + 0.5 * t)
        ink += 0.45 * np.cos(d[:, 0] + 1.7 * t) * np.cos(d[:, 1])
        spread = 0.28 - 0.30 * q["hit"]  # every hit splashes it wider
        shape = ink > spread if face else ink < -spread
        edge = np.abs(np.abs(ink) - spread) < 0.10
    elif face:
        shape = q["skin"] & (np.abs(y + 0.31) > q["mouth"]) & ~q["eye"] | q["rail"] & (q["out"] > gap * lip)
        edge = q["rail"] & (np.abs(q["out"] - gap * lip) < 0.05) & shape
    else:
        shape = q["rail"] & (q["out"] < gap * lip)
        edge = shape & (q["out"] > gap * lip - 0.05)

    dull = c["blood"] * (0.40 + 0.60 * loud)
    hue = c["bone"] * 0.8 if face == negative else dull
    level = (0.62 + 0.26 * loud + 0.12 * q["hit"]) * alive * (1 - 0.45 * wound)
    part = shape * q["dim"] * level
    part = part * np.where(q["back"], loud * (q["hit"] > 0.35), 1.0)  # behind them only an echo of each flip
    rgb += hue * part[:, None]
    if face != negative:  # only the blood is wet: a gloss slides down it, the bone stays perfectly dull
        gloss = (0.35 * y + 0.4 * q["out"] * q["rail"] + q["wet"]) % 0.5 < 0.09
        rgb += (c["wet"] - hue * 0.5) * (part * np.maximum(gloss * 0.9, edge * 0.8) * (0.25 + 0.75 * loud))[:, None]
    if face and not blot:  # the glint in each eye looks across at the other
        rgb += c["word"] * (q["eye"] * q["front"] * (np.abs(q["x"]) < 0.86) * alive * (0.35 + 0.4 * loud))[:, None]
        if gap < 0.10 and loud > 0.4:  # no gap left
            rgb += c["wet"] * (q["rail"] * q["front"] * (q["out"] < 0.16) * alive * 0.8)[:, None]
    rgb *= s.light

    # --- words, from one mouth to the other over the roof
    if h.note and len(q["words"]) < 4:
        q["side"] = -q["side"]
        q["words"].append([-1.15, q["side"], 0.09 + 0.10 * h.level])
    for word in q["words"]:
        word[0] += beats * 2.3
    q["words"] = [w for w in q["words"] if w[0] < 1.2]
    line = q["roof"]
    for place, side, size in q["words"]:
        said = np.abs(q["x"][line] * side - place) < size
        rgb[line] = np.where(said[:, None], c["word"] * (alive * s.hero_light), rgb[line] * (1 - 0.35 * h.shine))
