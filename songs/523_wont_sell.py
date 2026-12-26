"""One stubborn little house that won't sell. A warm peach block with a red roof sits in a bottom front corner, and
grey concrete closes in on it from both ways round the front, one more storey on every kick. On the snare the yellow
diggers at the ends lunge at its walls and slide off again. Every sixteen beats, or eight at full power, the house has had enough: it stamps,
a peach shock runs round the frame and all the towers jump back a step. The voice is the house shouting "I refuse".

Between those the plan changes: it sits in the middle of the street, leaning slabs swing over it, or it hops round the
block with the diggers after it. In a breakdown the machines are parked, and only the house is awake. The second drop
starts with it up on the roof of the front, and each stamp wins a few more storeys over to its own colour.
"""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "I Refuse", "artist": "Netsky", "bpm": 174.0, "seconds": 355}
SWATCHES = {"peach": "#ff7a3c", "roof": "#ff1c10", "concrete": "#6a94d0", "digger": "#ffc400", "lamp": "#fff0c8"}
INKS = tuple(SWATCHES)


def hard(d, w=0.04):
    """1 where d is negative, with a hard side."""
    return np.clip(0.5 - d / w, 0, 1)


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # once round the front: 0 bottom left, 2 top left, 4 top right, 6 bottom right
    lap = np.where(np.abs(x) > np.abs(y), np.where(x < 0, 1 + y, 5 - y), np.where(y > 0, 3 + x, 7 - x)) % 8
    rng = cube.rng
    return {"hero": Hero("voice", 300, 900), "score": Score(), "lap": lap.astype(np.float32),
            "front": z > 0.72, "porch": z > 0.35, "y": y, "back": z < 0.72, "z": z,
            "block": (at.quarter * 3 + (y > 0)) % 5, "tall": rng.uniform(0.5, 1.0, 4)[at.quarter].astype(np.float32),
            "xyz": cube.xyz, "home": 0.0, "shown": 0.0, "gap": 3.2, "ram": 0.0, "kick": 0.0, "count": 0, "wave": 99.0,
            "shout": 99.0, "push": 0.0, "grow": 0.0, "won": 0, "turn": 0.0, "act": -1, "roll": 0.0}


def render(f, rgb):
    k, c = f.state, f.colour
    h = k["hero"]
    s = k["score"].follow(f, h)
    ear = s.ear
    beats = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        k["gap"], k["wave"], k["shout"], k["count"], k["won"] = 3.2, 99.0, 99.0, 0, 0
    alive = min(1.0, 3 * f.energy)
    drive = float(s.drive)
    late = s.drops >= 2
    act = (3, 2, 1, 0)[s.scene % 4] if late else s.scene % 4 if s.drops else 0
    if act != k["act"]:
        k["act"] = act
        k["home"] = {0: 0.0, 1: 7.0, 2: 6.0, 3: 0.0}[act] + (3.0 if late and act == 3 else 0.0)

    # --------------------------------------------------------------- what the beat does
    storm = s.drops > 0 and drive > 0.6
    if s.drop:
        k["grow"] = 1.0
    stamp = s.drop
    if ear.beat and drive > 0.15:
        k["count"] += 1
        k["kick"] = 1.0
        k["gap"] = max(0.72, k["gap"] - (0.26 if drive > 0.6 else 0.12))
        stamp = stamp or k["count"] % (8 if storm else 16) == 0
    if ear.snap and drive > 0.3:
        k["ram"] = 1.0
        if act == 3:
            k["home"] += 1.0
    if stamp:
        k["count"], k["wave"], k["gap"] = 0, 0.0, 2.5 if storm else 3.4
        k["won"] += late
    if h.note:
        k["shout"] = 0.0
    k["wave"] += beats * 2.6
    k["shout"] += beats * 2.2
    k["kick"] *= math.exp(-beats / 0.35)
    k["ram"] *= math.exp(-beats / 0.38)
    k["roll"] += beats * (0.1 + 0.9 * ear.rumble) * (-1 if f.reverse else 1)
    k["turn"] += beats
    slide = 1 - math.exp(-beats / 0.16)
    k["push"] += (k["gap"] - k["push"]) * slide
    k["shown"] += (k["home"] - k["shown"]) * slide
    k["grow"] += (drive - k["grow"]) * (1 - math.exp(-beats / 2))
    work = k["grow"]  # 0 when the machines are parked

    signed = (k["lap"] - k["shown"] + 4) % 8 - 4
    away = np.abs(signed)
    front, out = k["front"], {n: np.zeros(len(away), np.float32) for n in INKS}

    # --------------------------------------------------------------- the concrete closing in round the front
    size = (0.62 if storm else 0.50) + 0.10 * k["kick"] * work
    near = max(size + 0.06, k["push"] - (0.75 if storm else 0.55) * k["ram"])
    past = away - near
    floors = past * 2.6
    solid = hard((floors % 1.0) - (0.78 if storm else 0.70), 0.10)
    if act == 3:  # everybody runs after it, so the street ahead is only half built
        solid = solid * np.where(signed < 0, 1.0, hard((floors % 2.0) - 0.7, 0.1))
    lit = 1.0 if storm else hard((floors - k["count"]) % 4 - 1.05, 0.1)
    level = 0.12 + work * ((0.48 if storm else 0.34) + 0.52 * k["kick"] * lit)
    concrete = front * (past > 0) * solid * level
    yours = floors.astype(int) % 6 < min(4, k["won"])
    out["peach"] += concrete * yours * 1.3
    out["concrete"] += concrete * ~yours
    scoop = front * hard(np.abs(past - 0.14) - 0.14)
    out["digger"] += scoop * (0.15 + work * (0.45 + 0.55 * k["ram"]))
    out["lamp"] += front * hard(np.abs(past - 0.02) - 0.03) * k["ram"] * work

    # --------------------------------------------------------------- the rest of the block: towers behind
    top = -1.0 + 2.1 * k["tall"] * (0.35 + 0.45 * min(1.0, k["count"] / 14) + 0.30 * k["kick"]) * (0.3 + 0.7 * work)
    rise = hard(k["y"] - top) * hard(((k["y"] * 2.2 - k["roll"]) % 1.0) - 0.55, 0.1)
    side = k["back"] * rise * ~k["porch"]
    out["concrete"] += side * (0.08 + (0.75 if storm else 0.42) * work)
    out["digger"] += k["back"] * hard(np.abs(k["y"] - top) - 0.05) * work * (0.3 + 0.7 * k["kick"])

    # --------------------------------------------------------------- leaning slabs that swing over the roof
    if act == 2 and s.drops and work > 0.2:
        for i in (0, 1):
            lean = (0.75 + 0.35 * math.sin(k["turn"] * math.pi / 4 + i * math.pi)) * (1 - 2 * i)
            sheet = inside(slab(turned(k["xyz"], roll=lean + 0.25 * k["ram"], at=(0.0, 0.45 - 0.9 * i, 0.0)), 0.13))
            out["concrete"] += sheet * work * (0.55 + 0.45 * k["kick"])
            out["lamp"] += sheet * work * k["ram"] * 0.35

    # --------------------------------------------------------------- the stamp and the shouts, all the way round
    if k["wave"] < 4.6:
        ring = hard(np.abs(away - k["wave"]) - (0.55 if storm else 0.36)) * (1 - k["wave"] / 8)
        for ink in out.values():
            ink *= 1 - ring
        out["peach"] += ring
        out["lamp"] += hard(np.abs(away - k["wave"]) - 0.07) * 0.8
    if k["shout"] < 2.6:
        out["roof"] += front * hard(np.abs(away - size - k["shout"]) - 0.09) * (1 - k["shout"] / 2.8)

    light = float(s.light)
    for ink in out.values():
        ink *= light

    # --------------------------------------------------------------- the house, which stays where it likes
    home = k["porch"] * hard(away - size)
    for ink in out.values():
        ink *= 1 - home
    shiver = 0.72 + 0.28 * max(h.level, k["kick"] * work)
    roof = home * hard(size - 0.17 - away)
    window = home * hard(np.abs(away - 0.17) - 0.055)
    show = (0.25 + 0.75 * alive) * float(s.hero_light)
    out["peach"] += home * (1 - roof) * (1 - window) * shiver * show
    out["roof"] += roof * show
    out["lamp"] += window * (0.35 + 0.65 * h.level) * show
    if work < 0.5:  # nobody about: its lamplight creeps along the street and back
        far = 0.6 + 1.6 * h.level + 1.2 * (0.5 - 0.5 * math.cos(k["turn"] * math.pi / 8))
        out["peach"] += front * (1 - home) * hard(away - size - far) * hard((away * 3 - k["turn"] / 2) % 1 - 0.45, 0.1) \
            * (0.65 - work) * show

    ink = np.stack([out[n] for n in INKS], 1).astype(np.float32)
    rgb += ink @ np.stack([c[n] for n in INKS]).astype(np.float32)
    np.clip(rgb, 0, 1, out=rgb)
