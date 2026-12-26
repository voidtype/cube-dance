"""Iron Heart: the magnet inside a planet.

A dull cherry core sits in the middle of the front, and all the frame shows of it is where it presses on the middle of
each edge. Every kick swells it out along the metal. Steel-blue field lines leave a white north pole, arch both ways
round the frame at once and sink into a black south pole. In the intro they're a few thin threads round a slow, uneasy
axis; in the build they crowd and tangle. At the drop north and south swap ends and all the arches whip over upside down.
From then on each snare throws the pole to another side and the bass drives the lines round. Later the field breaks
into four poles, then front and back pull against each other. The second drop is inside out: a steel core, cherry lines.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "02 Iron Heart", "artist": "", "bpm": 175.0, "seconds": 356}
SWATCHES = {"cherry": "#e0082a", "dull": "#7a0418", "steel": "#2a78e8", "ice": "#dcf2ff", "ember": "#ff5a1a", "stray": "#30e0ff"}
TAU = 2 * np.pi


def setup(cube):
    at = Place(cube)
    x, y = np.clip(at.x, -1, 1), np.clip(at.y, -1, 1)
    back = ((1 - np.clip(at.z, -1, 1)) / 2).astype(np.float32)  # 0 on the front face, 1 on the back
    # Even steps along the square rather than even angles, so a line keeps its size on every edge
    side = np.abs(x) > np.abs(y)
    turn = np.where(side, np.where(x > 0, 1 - y, 5 + y), np.where(y > 0, x, 4 - x)) / 8 % 1.0  # 0 mid roof, clockwise
    p = np.abs(np.stack((x, y, at.z), 1))
    rail = p.argmin(axis=1) == 2  # the four edges that run front to back
    mid = np.where(rail, 9.0, np.minimum(np.abs(x), np.abs(y)))  # how far along an edge from its middle
    wedge = [at.corner & (at.z > 0.5) & (np.sign(at.x) == a) & (np.sign(at.y) == b)
             for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    return {"hero": Hero("lead", 600, 1300), "low": Hero("bass"), "score": Score(), "turn": turn.astype(np.float32),
            "back": back, "mid": mid.astype(np.float32), "rail": rail, "wedge": wedge,
            "dim": np.where(back < 0.25, 1.0, np.where(back < 0.75, 0.6, 0.42)).astype(np.float32),
            "axis": 0.0, "goal": 0.0, "flow": 0.0, "swell": 0.0, "snaps": 0, "gap": 9.0, "which": 0, "stray": np.zeros(4),
            "burst": 0.0, "tangle": 0.0, "four": 0.0, "t": 0.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    bass = q["low"].hear(f.audio, ear, f.dt, s.span).level
    alive = min(1.0, 4 * f.energy)
    storm = 1.0 if s.since < 16 else s.storm * s.drive
    scene = int(s.scene) % 4 if s.drops else 0
    q["t"] += beats
    q["gap"] += beats

    def ease(name, to, slow):
        q[name] += (to - q[name]) * (1 - np.exp(-beats / slow))

    # --- where north is, in turns round the front: it drifts, is thrown by snares, and swaps ends at a drop
    if s.drop:
        q["goal"] = np.round(q["goal"] * 2) / 2 + 0.5
        q["burst"] = 1.0
    elif ear.snap and q["gap"] > 1.6 and storm > 0.45:
        q["gap"] = 0.0
        q["snaps"] += 1
        q["goal"] += (0.25, 0.25, -0.5, 0.25)[q["snaps"] % 4] if scene != 2 else 0.25
    ease("axis", q["goal"], 0.16 if storm > 0.4 else 0.8)
    axis = q["axis"] + (1 - storm) * 0.09 * np.sin(q["t"] * TAU / 16)
    q["burst"] *= np.exp(-beats / 1.2)
    ease("tangle", max(ear.lift * (1 - storm), 0.75 * (scene == 3) * storm), 1.0)
    ease("four", float(scene == 1) * storm, 0.3)
    q["flow"] += beats * (0.16 + storm * (0.45 + 1.1 * bass)) * (-1 if s.drops % 2 else 1)
    q["flow"] %= 1000.0

    # --- how far each light is from north, going either way round: 0 north, 1 south
    lean = 1 if scene != 2 else -1  # front and back pull against each other
    where = q["turn"] - axis * np.where(q["back"] < 0.5, 1, lean) + 0.06 * q["back"]
    away = 1 - np.abs(where % 1.0 * 2 - 1)
    if q["four"] > 0.5:
        away = 1 - np.abs(away * 2 - 1)
    lines = 7 if storm > 0.4 else 5 + int(3 * ear.lift)
    lines = lines * (0.55 if q["four"] > 0.5 else 1) * (1 - 0.65 * q["burst"])
    bent = away + q["tangle"] * 0.10 * np.sin(TAU * (3 * q["turn"] + 0.13 * q["t"]) + 5 * q["back"])
    phase = (bent * lines - q["flow"] + 1.1 * q["back"]) % 1.0
    wide = 0.24 + 0.10 * s.drive + storm * (0.04 + 0.12 * bass)
    line = (phase < wide) & (away < 0.90)
    head = (phase > wide - 0.07) & line  # a hot leading edge gives each line its direction
    if s.drops and s.drops % 2 == 0:  # inside out
        field, core, deep = c["cherry"], c["steel"], c["steel"] * 0.45
    else:
        field, core, deep = c["steel"], c["cherry"], c["dull"]

    # --- the core, pressing on the middle of every edge
    kick = ear.kick or ear.beat and s.drive > 0.5
    q["swell"] = 1.0 if kick else q["swell"] * np.exp(-beats / 0.38)
    stutter = 0.5 + 0.5 * np.sign(np.sin(q["t"] * TAU * 2)) * (ear.lift > 0.3) if storm < 0.4 else 1.0
    size = 0.17 + 0.05 * s.drive + q["swell"] * (0.14 + 0.38 * storm)
    heart = (q["mid"] < size) * q["dim"]
    warm = deep + (core - deep) * min(1.0, 0.25 + q["swell"])
    rgb += warm * (heart * (0.55 + 0.45 * stutter) * alive)[:, None]
    ring = (np.abs(q["mid"] - size) < 0.045) * q["dim"] * q["swell"] * (0.3 + 0.7 * storm)
    rgb += c["ember"] * (ring * alive)[:, None]

    # --- the field lines pass in front of it
    hold = 1.0 if s.togo > 4 or storm > 0.5 else 0.4
    level = (0.50 + 0.15 * s.drive + 0.35 * storm) * alive * hold
    rgb *= (1 - line * 0.9)[:, None]
    rgb += field * (line * q["dim"] * level)[:, None]
    rgb += (c["ice"] - field * 0.6) * (head * q["dim"] * level * (0.35 + 0.65 * storm))[:, None]

    # --- north is a hard white block, south a black gap
    pole = 0.075 + 0.04 * storm + 0.10 * q["burst"]
    north = (away < pole) * q["dim"]
    snap = np.exp(-q["gap"] / 0.35)
    rgb *= (1 - (north > 0) * 1.0)[:, None]
    rgb += c["ice"] * (north * (0.55 + 0.45 * max(snap, storm * 0.5)) * alive * hold)[:, None]
    rgb *= s.light

    # --- each clear note sprouts a stray pole on a front corner
    q["stray"] *= np.exp(-beats / 0.6)
    if h.note:
        q["which"] = (q["which"] + (1 if h.pitch < 0.5 else 2)) % 4
    if h.on:
        q["stray"][q["which"]] = max(q["stray"][q["which"]], h.level)
    for part, glow in zip(q["wedge"], q["stray"]):
        if glow > 0.05:
            rgb[part] *= 1 - 0.8 * glow
            rgb[part] += c["stray"] * (glow * alive * s.hero_light)
