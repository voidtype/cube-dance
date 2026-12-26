"""Two flat hands on a hollow log. The log lies across the cube and its grain runs along it as thin
brown lines. A bam lands as a whole handprint: a palm on one rail, a thumb on a post and four
fingers on the rail across from it. Clay hands hit the front, and a jade one, upside down, answers from the back.
Each blow shoves the grain aside in a ripple.

Quiet parts are fingertips only, drummed one after another. In the drop two more hands come in on the ends so
the prints overlap, and the log splits lengthways: a gap with bone-white lips opens on gold and rolls round
with the log. After that the hands walk round the log, then fingers roll, then both halves gape.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bam Bam", "artist": "Opiuo/CloZee", "bpm": 180, "seconds": 319}
SWATCHES = {"clay": "#ff4a1c", "jade": "#00d68a", "bark": "#7a2c08", "gold": "#ffb000", "lip": "#fff0c4"}

FINGERS = (-0.37, -0.13, 0.13, 0.37)  # angles from the wrist


def _hand(u, v, out):
    """One print on a face: 0 nothing, 1 to 4 fingers, 5 the thumb, 6 the palm."""
    part = np.zeros(len(u), np.int8)
    angle = np.arctan2(u, v + 1.25)
    for i, a in enumerate(FINGERS):
        part[(np.abs(angle - a) < 0.062) & (v > 0.35)] = i + 1
    part[(np.abs(angle + 0.98) < 0.17) & (v > -0.86) & (v < 0.1)] = 5
    part[(np.abs(u) < 0.5) & (v < -0.8)] = 6
    part[out < 0.8] = 0
    return part


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # front, back, right end, left end. The answering hands are upside down.
    prints = [_hand(x, y, z), _hand(x, -y, -z), _hand(-z, -y, x), _hand(z, y, -x)]
    middles = np.array([(0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0)], np.float32)
    xyz = np.stack((x, y, z), 1).astype(np.float32)
    return {"hero": Hero("stab", 250, 1800), "score": Score(), "x": x.astype(np.float32),
            "y": y.astype(np.float32), "z": z.astype(np.float32), "grain": at.grain,
            "prints": prints, "far": [np.linalg.norm(xyz - m, axis=1) for m in middles],
            "wave": (0.13 * np.sin(2.4 * x + 0.6) + 0.06 * np.sin(5.3 * x + 2 * z)).astype(np.float32),
            "slaps": [], "count": 0, "wait": 0.0, "roll": 0.0, "open": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["slaps"].clear()
        st["open"] = 0.0
    scene = s.scene % 4
    big = s.storm > 0.48 and s.drops > 0
    full = s.drive > 0.55

    # --- who slaps, and where ---------------------------------------------------
    st["wait"] -= beats
    if (h.note or ear.kick or ear.snap) and st["wait"] < 0 and alive > 0.1:
        n = st["count"] = st["count"] + 1
        hard = ear.kick or ear.snap
        st["wait"] = 0.9 if full else 0.4
        if not full or big and scene == 2 and not hard:  # fingertips, rolling across the hand
            st["slaps"].append([0.0, n // 5 % 2, 1 + n % 5, 0.8])
        elif big:
            pair = n % 2
            if scene == 1:  # the hands walk round the log
                st["slaps"].append([0.0, (0, 2, 1, 3)[n % 4], 0, 1.0])
            else:
                st["slaps"] += [[0.0, pair, 0, 1.0], [0.0, 2 + pair, 0, 0.85]]
        else:
            st["slaps"].append([0.0, n % 2 + (n // 8 % 2) * 2, 0, 1.0])  # eight on the skin, eight on the ends
        st["slaps"] = st["slaps"][-6:]
    for one in st["slaps"]:
        one[0] += beats
    st["slaps"] = [one for one in st["slaps"] if one[0] < 5]

    # --- the log ------------------------------------------------------------------
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["roll"] += way * beats * (0.012 + 0.035 * big * (scene in (1, 3)))
    a = 6.283 * st["roll"]
    flat = st["y"] * np.float32(np.cos(a)) + st["z"] * np.float32(np.sin(a))  # height in the turned log
    bend = st["wave"].copy()
    for age, side, _, power in st["slaps"]:
        near = st["far"][side] - 0.55 - 0.75 * age
        bend += 0.42 * power * np.exp(-age / 1.3) * np.exp(-near * near * 7)
    line = np.abs((flat + bend) * 1.9 % 1.0 - 0.5)
    wood = np.clip(1.6 - line / 0.062, 0, 1)
    glow = alive * (0.45 + 0.45 * ear.rumble) * (0.75 + 0.25 * st["grain"])
    ink = c["bark"] * (1 - s.storm * 0.35)
    rgb += ink * (wood * glow)[:, None]
    lifted = wood * np.clip(np.abs(bend - st["wave"]) * 5, 0, 1)  # the wood lights where it's shoved
    rgb += c["clay"] * (lifted * alive * 0.35)[:, None]
    rgb *= s.light

    # --- the hands -----------------------------------------------------------------
    for age, side, finger, power in st["slaps"]:
        part = st["prints"][side]
        if finger:
            on = part == finger
        else:  # the palm lands first, the fingertips a breath later
            on = (part == 6) | (part > 0) & (age > 0.06)
        hit, mark = np.exp(-age / 0.16), np.exp(-age / 1.7)
        colour = c["clay"] if side in (0, 3) else c["jade"]
        rgb[on] = rgb[on] * (1 - mark) + (colour * (1.15 * mark + 0.4 * hit) + c["lip"] * (0.45 * hit)) * (
            power * alive * s.hero_light)

    # --- split lengthways, gold inside -----------------------------------------------
    wide = (0.20, 0.13, 0.10, 0.36)[scene] * (0.75 + 0.45 * ear.rumble) + 0.12 * s.ear.thump if big else 0.0
    if s.since < 3:
        wide = 0.62 * np.exp(-s.since / 2.5) + 0.12
    st["open"] += (wide - st["open"]) * (1 - np.exp(-beats / (0.12 if wide > st["open"] else 0.5)))
    if st["open"] > 0.015:
        gap = np.abs(flat + 0.6 * bend) - st["open"]
        hole = gap < 0
        lip = np.clip(1.5 - np.abs(gap) / 0.035, 0, 1)
        ribs = 0.35 + 0.65 * (np.sin(st["x"] * 13 + 6 * flat - 2 * s.ear.beats % 6.283) > 0.1)
        rgb[hole] = c["gold"] * (ribs[hole] * (0.42 + 0.35 * ear.thump) * s.light)[:, None]
        rgb += c["lip"] * (lip * 0.8 * s.light)[:, None]
