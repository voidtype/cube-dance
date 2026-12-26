"""Opening titles from a fifties thriller, for a track called Intro. Flat strips of cut paper in
vermilion, mustard, petrol and cream slice right across the front at sharp angles, one a beat, and
stop dead, each covering the one before. The slap bass jolts the newest strip sideways and the snare
lays a thin cream one across the rest. The layout changes every eight bars: rungs, slants, a fan, a
crossing. Before a drop it's one shrinking strip. The drop pins every piece of paper at one point as
a starburst that turns a notch on every beat. The second is pinned at the floor, and turns the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Intro", "artist": "Alan Braxe/Fred Falke", "bpm": 123.9, "seconds": 292}
SWATCHES = {"vermilion": "#ff2b0a", "mustard": "#ffa400", "cream": "#ffe2b4", "petrol": "#00808f"}
PAPER = ("vermilion", "mustard", "petrol", "vermilion", "cream")
D = np.pi / 180
# For each layout, five strips: which way they run, and how far they sit from the middle
LAYOUTS = (
    ((0, 0, 0, 0, 0), (-0.85, 0.55, -0.15, 0.95, 0.2)),               # rungs
    ((38, 38, 38, 38, 38), (-1.25, 0.65, -0.35, 1.45, 0.15)),         # slants
    ((28, 62, 90, 118, 152), (-0.75, -0.45, 0.0, 0.45, 0.75)),        # a fan
    ((-35, 40, -35, 40, 90), (0.75, 0.7, -0.75, -0.7, 0.1)),          # a crossing
    ((90, 90, 90, 90, 90), (0.85, -0.5, 0.4, -0.95, -0.05)),            # columns
)
OUT = 2.9  # a tip this far along has gone right across


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    deep = (1.3 - z) / 2.6  # 0 at the front
    return {
        "hero": Hero("bass", 55, 240), "score": Score(), "at": Place(cube),
        "x": x, "y": y, "deep": deep, "front": (z > 0.95).astype(np.float32), "dim": (1 - 0.45 * np.clip(deep, 0, 1))[:, None].astype(np.float32),
        "mid": np.arctan2(y, x).astype(np.float32), "low": np.arctan2(y + 1.7, x).astype(np.float32),
        "ang": np.array(LAYOUTS[0][0]) * D, "off": np.array(LAYOUTS[0][1], float),
        "tip": np.full(5, -OUT), "newest": 0, "jolt": 0.0, "way": 1, "turn": 0.0, "notch": 0.0,
        "wait": 0.0, "count": 0, "slip": 0.0, "burst": 0.0, "cross": 0.0,
    }


def lay(rgb, m, colour):
    """Paper is opaque: it hides what's under it."""
    m = m[:, None]
    rgb *= 1 - m
    rgb += m * colour


def strip(s, ang, off, half, tip, tail=-9.0):
    c, n = float(np.cos(ang)), float(np.sin(ang))
    side = np.abs(-n * s["x"] + c * s["y"] - off)
    along = c * s["x"] + n * s["y"] + 0.7 * s["deep"]
    m = np.clip((half - side) * 30 + 0.5, 0, 1) * np.clip((tip - along) * 20, 0, 1)
    return m if tail < -5 else m * np.clip((along - tail) * 20, 0, 1)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["tip"][:] = -OUT
        st["burst"] = 0.0
    heard = f.energy > 0.05
    drive = s.drive if heard else 0.0

    # How much paper is on the table
    soon = np.clip(s.togo / 8, 0, 1) if s.togo < 8 else 1.0
    want = 1 if s.opened < 12 and not s.drops else 5 if drive > 0.6 and s.opened > 64 else 4 if drive > 0.4 else 2
    if s.togo < 8:
        want = 1 if s.togo < 4 else 2
    star = s.drops > 0 and (s.since < 32 or s.storm > 0.7 and s.scene % 2 == 0) and s.togo > 8
    st["burst"] += ((1.0 if star else 0.0) - st["burst"]) * (1 - np.exp(-f.dt / (0.03 if star else 0.25)))

    # A new strip on each beat, or every other when the drums are away
    st["wait"] += beats
    each = 1 if drive > 0.4 else 2
    if s.drop or st["wait"] > 0.6 and (ear.beat and st["wait"] > each - 0.4 or st["wait"] > each + 0.6):
        st["wait"] = 0.0
        st["count"] += 1
        k = st["newest"] = st["count"] % 5
        act = (s.scene + (2 if s.drops else 0) + s.drops) % len(LAYOUTS)
        ang, off = LAYOUTS[act]
        st["ang"][k], st["off"][k], st["tip"][k] = ang[k] * D, off[k], -OUT
        st["notch"] += 1
        st["way"] = -st["way"]
    st["tip"] += np.maximum(OUT + 0.9 - st["tip"], 0) * (1 - np.exp(-beats / 0.16))
    if h.note:
        st["jolt"] = 1.0
    st["jolt"] *= float(np.exp(-beats / 0.22))
    st["slip"] += 0.12 * beats
    st["turn"] += (st["notch"] - st["turn"]) * (1 - np.exp(-beats / 0.12))
    if ear.snap and drive > 0.4:
        st["cross"] = 1.0
    st["cross"] *= float(np.exp(-beats / 0.35))

    if st["burst"] < 0.98:
        newest = st["newest"]
        for j in range(5):
            k = (newest + 1 + j) % 5  # oldest first, the newest on top
            age = 4 - j
            if age >= want:
                continue
            half = (0.24 if k % 2 else 0.17) * (1 + 0.28 * ear.thump * drive) * (0.35 + 0.65 * soon)
            off = st["off"][k] + 0.05 * np.sin(6.28 * st["slip"] + 2 * k)
            if age == 0:
                off += 0.24 * st["jolt"] * st["way"]
            light = 1.0 if age == 0 else 0.62 - 0.06 * age
            col = c[PAPER[k]] * light * (0.55 + 0.45 * min(1.0, 2 * f.energy)) * (1 - st["burst"])
            m = strip(st, st["ang"][k], off, half, st["tip"][k])
            lay(rgb, m if age < 2 else m * st["front"], col)  # only the last two run right to the back
        if st["cross"] > 0.08 and want > 2:
            ang = st["ang"][newest] + 90 * D
            lay(rgb, strip(st, ang, 0.75 * st["way"], 0.09 + 0.05 * st["cross"], 9.0), c["cream"] * st["cross"])

    if st["burst"] > 0.02:
        second = s.drops % 2 == 0
        size = 2 * np.pi / (12 if not second else 16)
        spin = st["turn"] * (1 if not second else -1)
        th = (st["low"] if second else st["mid"]) / size + 0.8 * st["deep"] + spin + 0.10 * st["jolt"] * st["way"]
        n = np.floor(th)
        frac = th - n
        which = n.astype(int) % (6 if not second else 4)
        # Every other blade is cut away. They open on the drop, and the kick widens them
        wide = np.clip(0.74 + 0.25 * np.exp(-s.since / 3) + 0.2 * ear.thump * drive + 0.06 * h.level, 0, 1)
        blade = np.clip((wide / 2 - np.abs(frac - 0.5)) * 14 + 0.5, 0, 1)
        order = ("vermilion", None, "cream", None, "mustard", None) if not second else ("petrol", None, "vermilion", None)
        inks = np.array([c[p] if p else (0, 0, 0) for p in order], np.float32)
        lay(rgb, blade * st["burst"], inks[which])

    rgb *= st["dim"]
    rgb *= s.light if s.togo > 1.2 or s.since < 3 else max(s.light, 0.1)
