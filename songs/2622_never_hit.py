"""A boxer on the ropes who won't be hit. Three slack red ropes run round the ring and bow with the bass. A tall
honey-gold figure sways from the waist between them, over to one post and back, and stamps on the kick. On
every snare a big slate-blue glove comes over from one side and slides past him, and each miss pulls a streak of
warm silk off his shoulder. At the drop he rolls right under the biggest one, round the bottom of the frame and up
the far side glowing, and the glove carries on out and takes the corner post with it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01. B-Complex, Diane Charlemagne - Rolling with the Punches", "artist": "", "bpm": 174.0, "seconds": 322}
SWATCHES = {"gold": "#ffab1a", "glow": "#ffe9b0", "glove": "#3d6cb8", "rope": "#d01028", "silk": "#ff5a2a"}


def setup(cube):
    g = Place(cube)
    g.x, g.y, g.z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": g, "xyz": cube.xyz.astype(np.float32),
            "front": np.where(g.z > 0.7, 1.0, 0.5).astype(np.float32), "flat": ~g.post & (np.abs(g.y) > 0.75),
            "silk": np.zeros(cube.n, np.float32), "lean": 0.0, "goal": 0.8, "speed": 0.0, "side": 1, "glove": 9.0,
            "big": 0.0, "kick": 0.0, "bow": 0.0, "busy": 0.0, "quiet": 9.0, "beats": 0.0, "roll": 9.0, "from": 1}


def add(rgb, tone, much):
    """Add a colour only where there's any of it, which is far quicker than everywhere."""
    i = np.flatnonzero(much > 0.004)
    rgb[i] += np.outer(much[i], tone)


def render(f, rgb):
    m, c = f.state, f.colour
    g, h, front = m["at"], m["hero"], m["front"]
    s = m["score"].follow(f, h)
    ear, beat = s.ear, f.dt / s.span
    if f.discontinuity:
        m["silk"][:] = 0
        m.update(glove=9.0, kick=0.0, roll=9.0, bow=0.0)
    alive = min(1.0, 3 * f.energy)
    m["beats"] += beat
    m["quiet"] = 0.0 if ear.kick else m["quiet"] + beat
    want = max(s.drive, 0.75 * (m["quiet"] < 3)) * alive
    m["busy"] += (want - m["busy"]) * (1 - np.exp(-beat / 1.5))
    busy, storm = float(m["busy"]), max(float(s.storm), 0.7 * float(s.drive))
    m["kick"] = 1.0 if ear.kick else m["kick"] * np.exp(-beat / 0.5)
    m["bow"] += (ear.rumble - m["bow"]) * (1 - np.exp(-beat / 0.25))
    m["glove"] += beat
    m["roll"] += beat
    k = float(m["kick"])

    # --- who does what ---------------------------------------------------------------------
    punch = ear.snap and m["glove"] > 0.8 and busy > 0.25
    if s.drop:
        m.update(roll=0.0, glove=0.5, big=1.0, side=-m["side"])
        m["from"] = m["side"]
    elif punch and m["roll"] > 4:
        m.update(glove=0.0, big=0.25 * storm, side=-m["side"])
        m["goal"] = -m["side"] * 1.0  # away from it: the glove comes from +side
        if storm > 0.5 and s.scene % 2 and ear.beats % 16 < 2:  # now and then he rolls again
            m["roll"], m["from"] = 0.0, m["side"]
    elif busy < 0.35:
        m["goal"] = 0.85 * np.sin(m["beats"] * 2 * np.pi / 16)
    m["lean"] += (m["goal"] - m["lean"]) * (1 - np.exp(-beat / (0.30 if busy > 0.35 else 1.5)))
    lean = m["lean"]

    # --- the ropes: they sag in the middle of each side and jump with the bass --------------------
    b = m["bow"] * np.sin(m["beats"] * 2 * np.pi * 1.0)
    for i, at in enumerate((-0.52, 0.02, 0.56)):
        d = np.abs(g.y - at - 0.17 * b * (1 if i % 2 else -1) - 0.05 * np.sin(m["beats"] * 0.7 + i))
        add(rgb, c["rope"], (d < 0.045 + 0.06 * m["bow"] * busy) * front * (0.55 + 0.45 * k * busy) * alive)
    # and the canvas: each stamp runs out along the floor from under him, and shakes the top
    run = np.clip(1.4 - np.abs(np.abs(g.x + 0.4 * lean) - (1 - k) * 1.6) / 0.2, 0, 1) * m["flat"]
    add(rgb, c["rope"], run * (g.y < 0) * front * k * busy * 1.2)
    add(rgb, c["silk"], run * (g.y > 0) * front * k * busy * 0.8 * storm)

    # --- silk: what he leaves behind him -------------------------------------------------------------
    m["silk"] *= np.exp(-beat / (1.1 + 1.2 * storm))
    ripple = 0.55 + 0.45 * np.sin(9 * g.y + 6 * g.x - m["beats"] * 3)
    add(rgb, c["silk"], np.clip(m["silk"] - 0.12, 0, 1) * ripple * front * alive)

    # --- the glove ---------------------------------------------------------------------------------------
    long = 1.5 if m["big"] < 0.9 else 2.6
    t = m["glove"] / long
    hole = 0.0
    if t < 1.3:
        side, r = m["side"], 0.62 + 0.42 * m["big"]
        x = side * (1.9 - 3.6 * t)
        y = 0.75 - 0.9 * np.sin(np.pi * min(1, t)) * 0.5 + (0.0 if m["big"] < 0.9 else 0.15)
        d = np.sqrt((g.x - x) ** 2 + (g.y - y) ** 2 + 0.55 * (g.z - 0.85) ** 2)
        ballish = np.clip((r - d) * 12, 0, 1)
        rim = np.clip(1.4 - np.abs(d - r) / 0.08, 0, 1)
        rgb *= (1 - 0.92 * ballish)[:, None]
        add(rgb, c["glove"], ballish * (0.75 + 0.25 * storm) * alive)
        add(rgb, c["glow"], rim * 0.35 * alive)
    if m["big"] > 0.9 and m["glove"] < 10:  # the post it took: gone, then dropping back in
        far = (g.x * -m["side"] > 0.7) & (g.z > 0.7) & g.post
        gone = np.clip((m["glove"] - 2.0) * 4, 0, 1) * np.clip(10 - m["glove"], 0, 1)
        rgb *= (1 - gone * far)[:, None]
        slide = -m["side"] * g.x + 0.5 * g.y
        wreck = far & (np.abs(slide - (1.4 - 0.45 * (m["glove"] - 2.0))) < 0.14) & (m["glove"] > 2)
        add(rgb, c["glove"], wreck * 1.2)
    if s.since < 3:  # the ropes twang as the big one goes over
        twang = np.abs(np.abs(g.y) - 0.35 * s.since) < 0.10
        add(rgb, c["silk"], twang * front * float(1 - s.since / 3) * alive)
    rgb *= s.light

    # --- the boxer --------------------------------------------------------------------------------------
    if m["roll"] < 4:  # down one side, along the bottom and up the other
        a = np.pi * (m["roll"] / 4)
        cx, cy = m["from"] * np.cos(a) * 1.05, 0.9 - 1.95 * np.sin(a)
        d = np.sqrt((g.x - cx) ** 2 + (g.y - cy) ** 2) - 0.62
        d = np.maximum(d, 0.1 - (g.z + 1) * 0.9)
        m["lean"] = m["goal"] = -m["from"] * 1.0
    else:
        height = (g.y + 1) / 2
        middle = lean * (0.35 + 0.72 * height) - 0.25 * lean * (1 - height)  # bent at the waist
        d = np.abs(g.x - middle) - (0.23 + 0.07 * k * busy)
        d = np.maximum(d, -g.z - 0.2 - 1.0 * storm)  # he's at the front; in the storm he fills the ring
    body = np.clip(-d * 14, 0, 1)
    m["silk"] = np.maximum(m["silk"], body * (0.35 + 0.65 * busy))
    lit = alive * s.hero_light
    rgb *= (1 - 0.92 * np.clip(1.6 - np.maximum(d, 0) * 9, 0, 1))[:, None]
    shine = min(1.0, 0.5 * h.level + 0.5 * np.exp(-s.since / 8))
    add(rgb, (c["gold"] + (c["glow"] - c["gold"]) * shine), body * front * lit * (0.75 + 0.35 * k * busy + 0.25 * h.level))
