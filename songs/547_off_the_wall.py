"""Get your back up off the wall. A thick sheet of burnt orange leans on the back wall, hinged at the floor,
and tips towards the crowd a step on every beat. Where its front lip meets the two front posts it burns bright,
and everything still underneath it glows in plum bars, so you see it get down. Each sung syllable drops a pair of
cream blocks from the middle of the top front rail, out and down the front posts. The chorus lays the sheet on the
floor, where it shakes its hips, one front post up and the other down, then it swings back up in mustard and is
slapped down again. From the second chorus a twin hangs from the ceiling and the two clap together.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "Get Down On It", "artist": "Kool & The Gang", "bpm": 111.08, "seconds": 209}
SWATCHES = {"orange": "#ff4a08", "mustard": "#ffb000", "plum": "#6a0a5c", "cream": "#ffe2b0"}
STEPS = np.radians([24, 36, 46, 52, 59, 67, 77, 90])  # off the wall, a beat at a time


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    rail = np.abs(x) < 0.96
    # From the middle of the top front rail, out to the corner, down the post and in along the floor
    way = np.where(rail, np.where(y > 0, np.abs(x), 5.2 - np.abs(x)), 2.6 - y)
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "at": Place(cube), "x": x, "y": y + 1.3, "deep": z + 1.3,
            "front": z > 0.98, "way": way, "angle": STEPS[0], "hip": 0.0, "lift": 0.0, "gold": 0.0, "twin": 0.0,
            "n": 0, "calls": [], "bars": 0.0, "clap": 0.0, "slap": 0.0}


def add(rgb, where, tint, power):
    """Add light to some of the lights. ``power`` is one number, or one for every light."""
    i = np.flatnonzero(where)
    rgb[i] += tint * (power[i, None] if np.ndim(power) else np.float32(power))


def sheet(m, angle, hip, lift, half, flip=False):
    """Metres to the skin of the sheet, hinged where the back wall meets the floor, or the ceiling."""
    up = (2.6 - m["y"] if flip else m["y"]) - lift - hip * m["x"]
    d = np.abs(m["deep"] * np.cos(angle) - up * np.sin(angle)) - half
    return np.maximum(d, -(m["deep"] * np.sin(angle) + up * np.cos(angle)) - 0.2)


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["calls"].clear()
        m["n"] = 0
    if s.drop:
        m["n"], m["slap"] = 0, 1.0
    elif ear.beat:
        m["n"] += 1
    n, big = m["n"], s.storm > 0.5
    alive = min(1.0, 3 * f.energy)
    go = s.drive

    # --- where the sheet wants to be
    hip = lift = gold = 0.0
    if big:
        step = n % 16
        if step < 12:
            goal, lift = np.pi / 2, 0.42 + 0.30 * (step // 4 % 2)
            hip = (0.36 if step % 2 else -0.36) * (0.5 + 0.5 * go)
        else:  # back up off the floor, in mustard
            goal, gold = np.radians([58, 40, 22, 40][step - 12]), 1.0
        if step == 0 and ear.beat:
            m["slap"] = 1.0
    elif go > 0.4:
        goal = STEPS[n % 8]
        lift = 0.12 * (n % 2)
    else:
        goal = STEPS[n // 2 % 3 + 1]
    twin = float(big and s.since < 12 or big and s.scene % 2 == (0 if s.drops >= 2 else 1))
    for name, to, slow in (("angle", goal, 0.13), ("hip", hip, 0.12), ("lift", lift, 0.12), ("gold", gold, 0.3), ("twin", twin, 0.4)):
        m[name] += (to - m[name]) * (1 - np.exp(-beats / slow))
    m["slap"] *= np.exp(-beats / 0.7)
    m["clap"] = 1.0 if ear.snap and go > 0.4 else m["clap"] * np.exp(-beats / 0.25)

    # --- under the sheet: plum bars on the front, sinking
    m["bars"] += beats * (0.25 + 0.5 * go)
    front_h = np.clip(m["lift"] + m["hip"] * m["x"] + 2.6 / max(np.tan(m["angle"]), 0.02), 0, 9)
    under = m["front"] & (m["y"] < front_h) & ((m["way"] * 1.25 - m["bars"]) % 1.0 < 0.38)
    add(rgb, under, c["plum"], (0.65 + 0.5 * ear.rumble) * alive)

    # --- the sheet itself
    land = np.exp(-max(s.since - 8, 0) / 4) if big else 0.0   # the first bars of a chorus are the heaviest
    half = 0.15 + (0.05 * big + 0.09 * ear.thump) * go + 0.10 * land
    body = inside(sheet(m, m["angle"], m["hip"], m["lift"], half))
    tone = c["orange"] + (c["mustard"] - c["orange"]) * m["gold"]
    lip = np.where(m["front"], 1.15 + 0.2 * land, 0.72 if big else 0.42)
    add(rgb, body > 0, tone, (body * lip * ((0.70 + 0.12 * big + 0.35 * ear.thump + 0.25 * land) * alive)).astype(np.float32))
    if m["twin"] > 0.02:  # from the ceiling, leaning the other way
        drop = 0.25 + 0.75 * (n % 2)
        other = inside(sheet(m, np.pi / 2, m["hip"], drop * 0.7, half, True))
        add(rgb, other > 0, c["mustard"], (other * lip * (m["twin"] * (0.8 + 0.4 * land))).astype(np.float32))

    # --- the band: a stomp on the front floor rail that sways, and hands clapping on the top corners
    sway = 0.55 * (1 if n % 2 else -1)
    stomp = m["front"] & (m["y"] < 0.33) & (np.abs(m["x"] - sway) < 0.5)
    add(rgb, stomp, c["mustard"], ear.thump * go * 1.1)
    hands = (m["deep"] > 0.9) & (m["y"] > 2.28) & (np.abs(m["x"]) > 0.95)
    add(rgb, hands, c["orange"], m["clap"] * 1.1)
    if m["slap"] > 0.02:
        add(rgb, m["front"] & (np.abs(m["way"] - 5.2 * (1 - m["slap"])) < 0.5), c["mustard"], m["slap"])
    rgb *= (1 - 0.12 * h.shine) * s.light

    # --- the voice: get down
    if h.note and (not m["calls"] or m["calls"][-1] > 0.85):   # one at a time, so each is seen to fall
        m["calls"] = m["calls"][-1:] + [0.0]
    m["calls"] = [age + beats for age in m["calls"] if age < 2.2]
    for age in m["calls"]:
        at = 5.0 * (age / 2.0) ** 1.4
        block = m["front"] & (np.abs(m["way"] - at) < 0.17 + 0.05 * h.level)
        fade = min(1.0, (2.2 - age) * 2.5) * alive * s.hero_light
        i = np.flatnonzero(block)
        rgb[i] = rgb[i] * (1 - fade) + c["cream"] * np.float32(fade * 1.2)
