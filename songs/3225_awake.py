"""Staying up just to watch somebody sleep. Low across the front lies a slate-blue patchwork quilt, rising over
shoulder, hip and knee and sinking again, one slow breath every two bars. A honey lamp sits at the top of one front
post and burns with the singer: every syllable sends a drop of its light down the post and along the sleeper.
Behind, in the window, a burning asteroid gets bigger and nobody looks round. Drums make it throb and throw off
burning pieces. At the big chorus it swells right through the frame to the front, orange and roaring, then breaks
up into soft falling sparks, comes again from the other side, and the quilt never misses a breath.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I Don't Want to Miss a Thing - From \"Armageddon\" Soundtrack", "artist": "Aerosmith", "bpm": 121.0, "seconds": 299}
SWATCHES = {"quilt": "#4a78d8", "honey": "#ffc35a", "rock": "#ff4a06", "heart": "#ffb040"}


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    front = z > 0.75
    body = 0.55 * np.exp(-np.square((x + 0.85) / 0.33)) + 0.30 * np.exp(-np.square((x - 0.02) / 0.26)) + 0.42 * np.exp(-np.square((x - 0.85) / 0.30))
    patch = ((np.floor((x + z) * 4.0) + np.floor(y * 6.0)) % 2 * np.where(front, 1.0, 0.1)).astype(np.float32)
    # The way the lamp's light goes: down the right front post, along the front, up the left one
    way = np.where((x > 0.75) & front, 1 - y, np.where(front & (y < -0.75), 2 + (1 - x), np.where(front & (x < -0.75), 4 + (y + 1), 99)))
    return {"hero": Hero("voice", 280, 1300), "score": Score(fade=False), "at": g, "x": x, "y": y, "z": z,
            "body": body.astype(np.float32), "patch": patch, "way": way.astype(np.float32),
            "near": np.where(front, 1.0, np.where(z > -0.3, 0.55, 0.16)).astype(np.float32),
            "lamp": np.sqrt(np.square(x - 1) + np.square(y - 0.92) + np.square(z - 1)).astype(np.float32),
            "lane": g.lane.astype(np.float32), "breath": 0.0, "burn": 0.0, "mass": 0.1, "side": -1.0, "fall": 0.0,
            "drops": [], "bits": [], "break": 0.0, "turn": 0}


def render(f, rgb):
    m, c = f.state, f.colour
    h, x, y, z = m["hero"], m["x"], m["y"], m["z"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["drops"].clear(), m["bits"].clear()
        m.update({"mass": 0.1, "break": 0.0})
    alive, hot = 0.35 + 0.65 * min(1.0, 3 * f.energy), float(s.drive)
    storm = float(s.storm) if s.drops else 0.0

    # --- the asteroid: how near it is. Even scenes of the big chorus it roars, odd ones it has broken up
    broken = storm > 0.5 and s.scene % 2 == 1
    m["break"] += (broken - m["break"]) * (1 - float(np.exp(-beats / 1.2)))
    if s.drop:
        m["mass"], m["break"] = 1.25, 0.0
    goal = 1.0 if storm > 0.5 else 0.22 + 0.42 * hot
    if s.togo < 8:  # just before the big chorus it goes behind a cloud, and there's only the bed and the lamp
        goal = 0.05
    m["mass"] += (goal - m["mass"]) * (1 - float(np.exp(-beats / (1.5 if s.togo < 8 else 5.0))))
    if storm > 0.5:
        m["side"] += ((1.0 if s.scene // 2 % 2 else -1.0) - m["side"]) * (1 - float(np.exp(-beats / 6)))
    mass = m["mass"]
    m["burn"] += beats * (0.35 + 0.5 * hot)
    r = 0.30 + 1.75 * mass + 0.22 * ear.thump * hot
    off = max(0.0, 1.05 - mass)
    gone = np.sqrt(np.square(x - m["side"] * (0.25 + 0.65 * off)) + np.square(y - 0.35 - 0.55 * off) + np.square(z + 1.0))
    depth = r - gone  # how far under its skin
    b = m["burn"]
    crack = np.sin(5.5 * y + 3.0 * x + 2.3 * b) + np.sin(6.5 * z - 4.0 * x - 1.7 * b) + 0.8 * np.sin(17 * m["lane"] + 2.9 * b)
    rock = (depth > 0) * ((crack > 0.7 - 0.6 * storm) * (0.45 + 0.2 * storm + 0.3 * ear.rumble + 0.25 * ear.thump * hot))
    skin = np.clip(1.6 - np.abs(depth) / 0.10, 0, 1) * (0.55 + 0.45 * ear.thump * hot)
    whole = 1 - m["break"]
    red = (rock + skin) * whole
    heat = np.clip(depth / r, 0, 1) * rock * whole

    # Each snare knocks a burning piece off, down a front post and the back one across from it
    if ear.snap and hot > 0.4:
        m["turn"] += 1
        m["bits"] = m["bits"][-3:] + [[0.0, 1 if m["turn"] % 2 else -1]]
    m["bits"] = [[a + beats, w] for a, w in m["bits"] if a < 2.2]
    for a, w in m["bits"]:
        up = y - (1.1 - 1.3 * a)
        tail = (up > 0) * np.clip(1 - up / 0.8, 0, 1) * (x * z * w > 0.55) * m["near"]
        red = red + 0.9 * tail
        heat = heat + (up > 0) * (up < 0.16) * (x * z * w > 0.55) * m["near"]

    # The sparks: a slow soft rain on every strip, thick once it has broken up
    m["fall"] += beats * 0.16
    rain = (y * 0.45 + m["fall"] * (0.7 + 0.6 * m["lane"]) + 7 * m["lane"]) % 1.0
    many = 0.9 * m["break"] + 0.25 * storm * whole + (0.35 if s.drops and storm < 0.5 else 0.0)
    spark = np.clip(1 - rain / (0.07 + 0.14 * m["break"]), 0, 1) * many * (0.75 + 0.25 * ear.crack)
    glow = spark * (y > -0.8)

    # --- the quilt: it only ever breathes
    m["breath"] = (m["breath"] + beats / 8) % 1.0
    lungs = 0.5 - 0.5 * float(np.cos(2 * np.pi * m["breath"]))
    top = -0.93 + (0.75 + 0.85 * lungs) * m["body"] + 0.10 * lungs
    under = top - y
    cover = (under > 0) * (0.05 + 0.45 * m["patch"]) * (0.75 + 0.45 * lungs)
    hem = np.clip(1.6 - np.abs(under) / 0.06, 0, 1) * (0.6 + 0.4 * lungs)
    blue = (cover + hem) * m["near"]
    clear = under < -0.03  # nothing burns in front of the sleeper
    red, heat, glow = red * clear, heat * clear, glow * clear

    # --- the lamp and the singer
    size = (0.40 + 0.42 * h.level * h.shine + 0.05 * lungs) * (1 - 0.35 * storm)
    lamp = np.clip((size - m["lamp"]) * 5, 0, 1) * (0.45 + 0.55 * h.level)
    if h.note:
        m["drops"] = m["drops"][-5:] + [0.0]
    m["drops"] = [a + beats for a in m["drops"] if a < 5]
    for a in m["drops"]:
        at = 0.2 + 1.35 * a
        behind = at - m["way"]
        lamp = lamp + np.clip(1.6 - np.abs(behind) / 0.17, 0, 1) * float(np.exp(-a / 3.0))
    duck = 1 - 0.30 * h.shine
    parts = ((blue * alive, c["quilt"]), (red * duck * alive, c["rock"]), ((0.8 * heat * duck + glow) * alive, c["heart"]), (lamp * alive, c["honey"]))
    for k in range(3):
        for light, tone in parts:
            rgb[:, k] += light * float(tone[k])
