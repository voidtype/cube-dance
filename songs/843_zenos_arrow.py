"""Zeno's arrow. An ivory blade of light flies half the way to a far corner of the front, then half of what's left, then
half again, one leap to a beat, and leaves a thin violet sheet standing at every stop. The part still to go glows deep
violet and halves each time, until the steps are a tremble beside the target. Only then does it touch, and the corner
rings like a struck piano: ball after ball of ivory and violet opening out of it through the frame.

The loud parts are the same sum done faster and from two sides at once: blades close on the middle from left and right,
then from top and bottom, then the whole cube turns while it's cut. Quiet parts keep a single arrow at half speed. Each
piano note lights the string it has reached.
"""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Haywyre - Dichotomy (Soft Mix)", "artist": "", "bpm": 160.0, "seconds": 276}
SWATCHES = {"ivory": "#fff0d0", "violet": "#7a18ff", "deep": "#3010c0", "rose": "#ff3c9a"}
INKS = tuple(SWATCHES)
AIMS = ((1, 1, 1), (-1, -1, 1), (-1, 1, 1), (1, -1, 1))  # the corners it flies at, all on the front


def hard(d, w=0.05):
    """1 where d is negative, with a hard side."""
    return np.clip(0.5 - d / w, 0, 1)


def setup(cube):
    at = Place(cube)
    xyz = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    # how far each light still is from the corner, 1 across the front to 0, tilted so both front rails are crossed
    left = [np.clip(1 - (xyz[:, 0] * a * 0.62 + xyz[:, 1] * b * 0.38 + 1) / 2, 0, 1) for a, b, _ in AIMS]
    ring = [np.sqrt(np.square(xyz - np.array(v, np.float32)).sum(axis=1)) for v in AIMS]
    return {"hero": Hero("stab", 260, 1800), "score": Score(fade=False), "xyz": xyz, "left": left, "ring": ring,
            "front": np.where(xyz[:, 2] > 0.7, 1.0, 0.45).astype(np.float32),
            "aim": 0, "step": 0, "gone": 1.0, "shown": 1.0, "leap": 0.0, "hit": 99.0, "struck": 0, "note": 0.0,
            "kick": 0.0, "snap": 0.0, "work": 0.0, "turn": 0.0, "acts": 0, "rest": 0, "loud": 0.0, "top": 0.05}


def render(f, rgb):
    k, c = f.state, f.colour
    h = k["hero"]
    s = k["score"].follow(f, h)
    ear, front = s.ear, k["front"]
    beats = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        k["gone"] = k["shown"] = 1.0
        k["step"], k["hit"] = 0, 99.0
    alive = min(1.0, 3 * f.energy)
    # no phrases to lean on here, so go by what's heard
    k["work"] += (max(float(ear.drive), 0.0) - k["work"]) * (1 - math.exp(-beats / 2.0))
    work = k["work"]
    pace = 1 if work > 0.35 else 2  # a leap every beat, or every other one when it's quiet

    touch = s.drop
    if ear.beat and alive > 0.1:
        k["rest"] += 1
        k["kick"] = 1.0
        if k["rest"] % pace == 0:
            k["step"] += 1
            k["leap"] = 1.0
            touch = touch or k["step"] >= 8
            k["gone"] = 0.5 ** min(k["step"], 6)
    if touch:
        k["struck"], k["hit"], k["step"], k["gone"], k["shown"] = k["aim"], 0.0, 0, 1.0, 1.0
        k["aim"] = (k["aim"] + 1) % 4
        k["acts"] += 1
    if ear.snap:
        k["snap"] = 1.0
    if h.note:
        k["note"] = 1.0
    for name, last in (("kick", 0.4), ("snap", 0.35), ("note", 0.45), ("leap", 0.5)):
        k[name] *= math.exp(-beats / last)
    k["hit"] += beats
    k["turn"] += beats * (0.4 + 0.6 * k["kick"]) * (-1 if f.reverse else 1)
    k["shown"] += (k["gone"] - k["shown"]) * (1 - math.exp(-beats / 0.12))
    act = k["acts"] // 2 % 4 if work > 0.45 else 0  # two strikes to a picture

    # --------------------------------------------------------------- what's measured: 1 far away, 0 at the target
    xyz = k["xyz"]
    if act == 0:
        left = k["left"][k["aim"]]
    elif act == 1:  # from both sides at once, on to the middle
        left = np.abs(xyz[:, 0])
    elif act == 2:  # from the top and the bottom
        left = 1 - np.abs(xyz[:, 1] + 0.25 * xyz[:, 0] * math.sin(k["turn"] / 4)) / 1.25
    else:  # the line it flies along turns as it goes
        a = k["turn"] * math.pi / 16
        left = np.abs(xyz[:, 0] * math.cos(a) + xyz[:, 1] * math.sin(a)) / 1.42

    out = {n: np.zeros(len(xyz), np.float32) for n in INKS}
    shown = k["shown"]
    tremble = 0.02 * math.sin(k["turn"] * 40) * (k["step"] >= 5)
    # the part still to go, halving
    togo = hard(left - shown)
    comb = hard(((left / max(shown, 0.02)) * 4 - k["turn"]) % 1.0 - 0.55, 0.15)
    out["deep"] += togo * front * (0.12 + 0.30 * alive * comb + 0.55 * k["kick"] * work)
    out["violet"] += togo * comb * front * (0.10 + 0.70 * k["leap"]) * (0.3 + 0.7 * work)
    # a thin sheet left standing at every stop, and the notes play them like strings
    for i in range(min(k["step"], 6)):
        pin = hard(np.abs(left - 0.5 ** i) - 0.018 - 0.022 * k["note"] - 0.02 * work)
        out["violet"] += pin * front * (0.45 + 0.55 * k["note"])
        out["rose"] += pin * front * k["snap"] * (0.25 + 0.75 * (i % 2 == k["step"] % 2)) * (0.3 + 0.7 * work)
    # the ground already covered: sparse beads that answer the snare in the loud parts
    beads = hard(np.abs((left * 9 + k["turn"] * 0.5) % 1.0 - 0.5) - 0.17, 0.1) * (1 - togo)
    out["violet"] += beads * front * work * (0.16 + 0.5 * k["snap"])
    out["rose"] += beads * front * work * k["snap"] * 0.35

    # --------------------------------------------------------------- the strike, ringing out of the corner
    if k["hit"] < 8:
        big = 0.45 + 0.55 * work
        away = k["ring"][k["struck"]]
        fade = math.exp(-k["hit"] / 2.6) * big
        for i in range(4):
            r = (k["hit"] - 0.55 * i) * 1.15
            if r > 0:
                shell = hard(np.abs(away - r) - (0.15 - 0.022 * i))
                out[("ivory", "rose", "violet", "ivory")[i]] += shell * fade * (1 - 0.15 * i)
        out["ivory"] += hard(away - 0.55) * math.exp(-k["hit"] / 0.8) * big

    # --------------------------------------------------------------- the arrow itself, always on top
    lead = left - shown - tremble
    blade = hard(np.abs(lead) - 0.030 - 0.025 * k["leap"])
    tail = hard(np.abs(lead - 0.16) - 0.16) * np.clip(1 - lead / 0.32, 0, 1) * k["leap"]
    for ink in out.values():
        ink *= 1 - blade
    out["ivory"] += (blade * (0.65 + 0.35 * h.level) + tail * 0.7) * np.maximum(front, 0.6) * (0.3 + 0.7 * alive)

    ink = np.stack([out[n] for n in INKS], 1).astype(np.float32)
    rgb += ink @ np.stack([c[n] for n in INKS]).astype(np.float32)
    rgb *= s.light
    np.clip(rgb, 0, 1, out=rgb)
