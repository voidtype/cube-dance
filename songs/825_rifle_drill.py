"""A drill squad with long steel rods. Straight silver bars cut across the front of the cube in strict formation,
turn only on the beat and stop dead, with the sides copying each order late, like an echo. The snare clacks a second
set across them at the mirrored angle and stabs run a glint down the steel. At the drop two ranks stand as the
posts, scissor in from both sides and halt as a perfect eight-pointed star, which then turns by the beat.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Go - Claude VonStroke Remix", "artist": "The Chemical Brothers, Q-Tip, Claude VonStroke", "bpm": 125, "seconds": 345}
SWATCHES = {"silver": "#d3e2f2", "steel": "#6f8296", "concrete": "#4b5058", "glint": "#ffffff"}
KNOBS = {"width": Knob(1.0, 0.5, 1.8), "glints": Knob(1.0, 0, 1.5)}
PADS = {"halt": Pad("fire", "glint"), "star": Pad("hold", "silver")}
# Orders, one every other beat: the angle of the rods in eighths of a half turn, how many, how far apart
DRILL = (
    ((0, 2, 4, 6), 2, 1.80),
    ((2, 6, 4, 0), 2, 0.90),
    ((1, 3, 5, 7), 2, 1.20),
    ((4, 2, 0, 6), 3, 0.80),
)
TURN = np.pi / 8


def setup(cube):
    at = Place(cube)
    # Each light on the face it belongs to: along it and up it. Rails that run away from the crowd use their depth.
    deep = (np.abs(at.x) > 0.8) & ~at.post & (np.abs(at.z) < 0.8)
    along = np.where(deep, at.z, at.x).astype(np.float32)
    front = at.z > 0.75
    parts = [(np.flatnonzero(front), 0), (np.flatnonzero(~front), 1)]
    return {"hero": Hero("stab", 300, 1500), "score": Score(),
            "squads": [(i, along[i], at.y[i].astype(np.float32)) for i, _ in parts],
            "angle": np.zeros(2), "goal": np.zeros(2), "order": 0, "last": 0, "count": 0,
            "step": 0.0, "glints": [], "clack": 0.0, "sway": 0.0, "halt": 0.0, "clock": 0.0, "rest": 9.0}


def rods(p, q, angle, count, gap, shift=0.0):
    """Distance from each light to the nearest of some parallel rods."""
    u = p * float(np.cos(angle)) + q * float(np.sin(angle)) - shift
    mid = (count - 1) / 2
    return np.abs(u - (np.clip(np.rint(u / gap + mid), 0, count - 1) - mid) * gap)


def star(p, q, angle, points=4):
    d = rods(p, q, angle, 1, 1.0)
    for i in range(1, points):
        d = np.minimum(d, rods(p, q, angle + np.pi * i / points, 1, 1.0))
    return d


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["glints"].clear()
    storm = s.storm if s.drops else 0.0
    burst = s.drops > 0 and s.since < 64 and (s.since < 16 or storm > 0.5) or f.pad["star"].held
    closing = float(np.clip((8 - s.togo) / 7, 0, 1))         # the ranks thin out before a drop
    act = int(s.since // 16) % 4 if s.since < 900 else 0

    # --- orders: only ever on the beat
    st["clock"] += beats
    called = s.ear.beat and st["clock"] > 0.4 or st["clock"] > 1.15 and s.drive > 0.5
    if called or s.drop:
        st["clock"] = 0.0
        st["count"] += 1
        st["step"] = 1.0
        plan = DRILL[(st["count"] // 16) % len(DRILL)]
        if st["count"] % 2:
            st["goal"][1] = st["goal"][0]                   # the sides are a beat behind the front
        else:
            st["goal"][0] = st["goal"][0] + TURN if burst else plan[0][st["count"] // 2 % 4] * TURN
    if s.drop:
        st["goal"][:] = st["angle"][:] = 0.0
        st["count"] = 0
    st["step"] *= np.exp(-beats / 0.35)
    off = (st["goal"] - st["angle"] + np.pi / 2) % np.pi - np.pi / 2    # a rod has no top: take the short way
    st["angle"] += off * (1 - np.exp(-beats / 0.09))
    st["rest"] += beats
    if s.ear.snap and st["rest"] > 0.9:
        st["clack"], st["rest"] = 1.0, 0.0
    st["clack"] *= np.exp(-beats / 0.4)
    if f.pad["halt"].pressed or s.drop:
        st["halt"] = 1.0
    st["halt"] *= np.exp(-beats / 0.8)
    st["sway"] += beats * 0.14
    if h.note and (not st["glints"] or st["glints"][-1] > 0.8):
        st["glints"] = st["glints"][-3:] + [0.0]
    st["glints"] = [t + beats / 0.9 for t in st["glints"] if t < 1]

    drive = max(s.drive, storm)
    wide = 0.085 * k["width"] * (1 + 0.30 * st["step"] * drive) * (1 - 0.7 * closing)
    level = alive * s.light * (1 - 0.6 * closing)
    _, count, gap = DRILL[(st["count"] // 16) % len(DRILL)]
    for side, (idx, p, q) in enumerate(st["squads"]):
        a = float(st["angle"][side])
        cross = None
        if burst and act % 2 == 0 and s.since % 32 < 3:     # both ranks scissor in from the posts
            t = min(1.0, s.since % 32 / 2.6)
            t = t * t * (3 - 2 * t)
            lean, away = t * np.pi / 4, 0.93 * (1 - t)
            d = np.minimum(rods(p, q, lean, 1, 1.0, away), rods(p, q, -lean, 1, 1.0, -away))
            w = wide * (2.4 - 1.0 * t)
            a = lean
        elif burst and act % 2 == 0:                        # and halt: the star
            d, w = star(p, q, a), wide * 1.15
            if s.drops >= 2:
                cross = star(p, q, a + TURN)
        elif burst:                                         # marching ranks, a pace a beat, crossing
            pace = 0.35 * (st["count"] - st["step"]) / 2
            d = rods(p, q, np.pi / 4 if side == 0 else -np.pi / 4, 9, 0.70, (pace % 0.70) * (1 if act == 1 else -1))
            w = wide * 1.2
            a = np.pi / 4 if side == 0 else -np.pi / 4
            cross = rods(p, q, -a, 4, 0.70)
        elif s.drive > 0.5:
            d, w = rods(p, q, a, count, gap), wide * (1.35 if count == 2 else 1.0)
            cross = rods(p, q, -a if abs(np.sin(2 * a)) > 0.1 else a + np.pi / 2, count, gap)
        else:                                               # alone on guard: two rods lean slowly past each other
            a = 0.9 * float(np.sin(6.283 * st["sway"] * 0.5 + 0.5 * side))
            d = np.minimum(rods(p, q, a, 1, 1.0, 0.45 * np.cos(a)), rods(p, q, -a, 1, 1.0, -0.45 * np.cos(a)))
            w = wide * 1.5
        core = np.clip((w - d) * 45, 0, 1)
        # Concrete dust either side of the steel, thicker with the bass
        dust = np.clip((w + 0.015 + 0.05 * s.ear.rumble * drive - d) * 45, 0, 1) - core
        light = (c["silver"] * (core * level * (0.62 + 0.35 * st["step"] * drive + 0.2 * storm + 0.5 * st["halt"]))[:, None]
                 + c["concrete"] * (dust * level * 0.8)[:, None])
        if cross is not None and st["clack"] > 0.04:
            hit = np.clip((0.6 * w - cross) * 45, 0, 1)
            light += c["steel"] * (hit * level * 1.3 * st["clack"] * max(s.drive, storm))[:, None]
        light *= 1 - 0.25 * h.shine
        # The glint runs the length of the rods
        if st["glints"]:
            v = q * float(np.cos(a)) - p * float(np.sin(a))
            run = np.zeros_like(p)
            for t in st["glints"]:
                run = np.maximum(run, np.clip((0.22 - np.abs(v + 1.5 - 3.0 * t)) * 20, 0, 1) * (1 - 0.4 * t))
            broad = np.clip((1.3 * w + 0.02 - d) * 45, 0, 1)
            light += c["glint"] * (run * broad * (1.2 * k["glints"] * alive * s.hero_light))[:, None]
        rgb[idx] += light
    f.light("halt", c["glint"], 0.3 + 0.7 * st["step"])
