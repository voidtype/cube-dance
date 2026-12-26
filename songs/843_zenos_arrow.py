"""Zeno's arrow. An ivory blade of light flies half the way to a far corner of the front, then half of what's left, then
half again, one leap to a beat. The part still to go glows deep violet and halves each time, and only its last three
stops stay behind as thin violet pins, the oldest already going out. Then it hangs a hair from the corner in the dark
for a whole beat, trembling. Only then does it touch, and the corner rings like a struck piano: one wide ivory ring
bursts out of it across the front, and after that a rose ring for every kick, from one corner after another, with a
thin ivory one coming back from the far side on the snare.

The loud parts do the same sum differently each time: blades close on the middle from left and right, then from top and
bottom, then along a line that turns. Quiet parts keep a single arrow at half speed. Each piano note lights the pins.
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
            "kick": 0.0, "work": 0.0, "turn": 0.0, "acts": 0, "rest": 0, "ringing": 0.0, "rings": [], "last": 9.0,
            "loud": 0.0, "slow": 0.0, "heard": 0.0}


def render(f, rgb):
    k, c = f.state, f.colour
    h = k["hero"]
    s = k["score"].follow(f, h)
    ear, front, xyz = s.ear, k["front"], k["xyz"]
    beats = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        k["gone"] = k["shown"] = 1.0
        k["step"], k["hit"], k["ringing"], k["heard"] = 0, 99.0, 0.0, 0.0
        k["rings"].clear()
    alive = min(1.0, 3 * f.energy)
    # no phrases to lean on here, so go by what's heard. A jump in the loudness is a drop as well.
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.1 * f.energy
    k["loud"] += (now - k["loud"]) * (1 - math.exp(-beats / 1.0))
    k["slow"] += (k["loud"] - k["slow"]) * (1 - math.exp(-beats / (2 if k["heard"] < 8 else 20)))
    k["heard"] += beats
    size = min(1.0, k["loud"] / (0.85 * h.loudest + 1e-6))
    k["work"] += (max(float(ear.drive), 0.0) - k["work"]) * (1 - math.exp(-beats / 2.0))
    k["hit"] += beats
    k["last"] += beats
    k["ringing"] -= beats
    jump = k["heard"] > 24 and k["hit"] > 12 and ear.beat and k["loud"] > 1.45 * k["slow"]
    drop = s.drop or jump
    if drop:
        k["work"] = k["kick"] = 1.0
    work = k["work"]
    pace = 1 if work > 0.35 else 2  # a leap every beat, or every other one when it's quiet

    touch = drop
    if ear.beat and alive > 0.1 and k["ringing"] <= 0:
        k["rest"] += 1
        if k["rest"] % pace == 0:
            k["step"] += 1
            k["leap"] = 1.0
            touch = touch or k["step"] >= 8
            k["gone"] = 0.5 ** min(k["step"], 6)
    if touch:
        k["struck"], k["hit"], k["step"], k["gone"], k["shown"] = k["aim"], 0.0, 0, 1.0, 1.0
        k["aim"] = (k["aim"] + 1) % 4
        k["acts"] += 1
        k["ringing"] = 39.5 if drop else 15.5 if work > 0.45 else 3.5
        k["rings"].clear()
    if ear.kick:
        k["kick"] = 1.0
    if h.note:
        k["note"] = 1.0
    for name, last in (("kick", 0.4), ("note", 0.45), ("leap", 0.5)):
        k[name] *= math.exp(-beats / last)
    k["turn"] += beats * (0.4 + 0.6 * k["kick"]) * (-1 if f.reverse else 1)
    k["shown"] += (k["gone"] - k["shown"]) * (1 - math.exp(-beats / 0.12))
    out = {n: np.zeros(len(xyz), np.float32) for n in INKS}

    if k["ringing"] > 0:
        # ----------------------------------------------------------- it has touched: the corner rings
        full = (0.45 + 0.55 * size) if work > 0.45 else 0.55
        corner = (k["struck"] + int(k["hit"]) // 8) % 4       # the next one takes over every two bars
        away = k["ring"][k["struck"]]
        if k["hit"] > 0.6 and (ear.kick or ear.beat and k["last"] > 1.7) and k["last"] > 0.4:
            k["last"] = 0.0
            k["rings"] = k["rings"][-4:] + [[0.0, corner, "rose"]]
        if ear.snap and work > 0.3:
            k["rings"] = k["rings"][-4:] + [[0.0, corner ^ 1, "ivory"]]
        for one in k["rings"]:
            one[0] += beats
            age, at, ink = one
            thick = 0.21 if ink == "rose" else 0.07
            shell = hard(np.abs(k["ring"][at] - 0.12 - age * 1.25) - thick)
            fade = min(1.0, max(0.0, 2.6 - age) / 1.2)
            np.maximum(out[ink], shell * fade * full * (0.95 if ink == "rose" else 0.75), out=out[ink])
        k["rings"] = [one for one in k["rings"] if one[0] < 2.6]
        # the wide one, on top of everything, there from the first instant
        if k["hit"] < 3:
            r = 0.35 + 1.0 * k["hit"]
            wide = 0.46 if work > 0.45 else 0.2
            shell = hard(np.abs(away - r) - wide)
            power = shell * min(1.0, (3 - k["hit"]) / 1.2) * (1.0 if work > 0.45 else 0.7)
            out["rose"] *= 1 - shell
            np.maximum(out["ivory"], power, out=out["ivory"])
        # and the struck corner itself keeps humming with the piano
        hum = hard(k["ring"][corner] - 0.42)
        out["violet"] += hum * (0.25 + 0.75 * k["note"]) * full * (1 - np.minimum(1, out["ivory"] + out["rose"]))
        for ink in out.values():
            ink *= front
    else:
        # ----------------------------------------------------------- what's measured: 1 far away, 0 at the target
        act = k["acts"] % 4 if work > 0.45 else 0
        if act == 0:
            left = k["left"][k["aim"]]
        elif act == 1:  # from both sides at once, on to the middle
            left = np.abs(xyz[:, 0])
        elif act == 2:  # from the top and the bottom
            left = 1 - np.abs(xyz[:, 1] + 0.25 * xyz[:, 0] * math.sin(k["turn"] / 4)) / 1.25
        else:  # the line it flies along turns as it goes
            a = k["turn"] * math.pi / 16
            left = np.abs(xyz[:, 0] * math.cos(a) + xyz[:, 1] * math.sin(a)) / 1.42
        shown = k["shown"]
        held = k["step"] >= 7                                  # a hair away, in the dark
        hush = 0.05 if held else 1.0
        # the part still to go, halving
        togo = hard(left - shown) * min(1.0, 1.6 - 1.2 * shown)  # faint until the first leap
        out["deep"] += togo * front * hush * alive * (0.34 + 0.20 * k["kick"] * work + 0.12 * h.level)
        # its last three stops, the oldest going out
        for back in range(1, 4):
            i = k["step"] - back
            if i >= 0:
                pin = hard(np.abs(left - 0.5 ** i) - 0.024 - 0.018 * k["note"])
                out["violet"] += pin * front * hush * (1.0, 0.55, 0.25)[back - 1] * (0.55 + 0.45 * k["note"]) * alive
        # the arrow itself, always on top
        tremble = 0.03 * math.sin(k["turn"] * 40) * (k["step"] >= 5)
        lead = left - shown - tremble
        blade = hard(np.abs(lead) - 0.050 - 0.030 * k["leap"])
        tail = hard(np.abs(lead - 0.18) - 0.18) * np.clip(1 - lead / 0.36, 0, 1) * k["leap"]
        for ink in out.values():
            ink *= 1 - blade
        glow = 0.35 if held else 1.0
        out["ivory"] += (blade * (0.70 + 0.30 * h.level) + tail * 0.7) * front * (0.3 + 0.7 * alive) * glow

    ink = np.stack([out[n] for n in INKS], 1).astype(np.float32)
    rgb += ink @ np.stack([c[n] for n in INKS]).astype(np.float32)
    rgb *= s.light
    np.clip(rgb, 0, 1, out=rgb)
