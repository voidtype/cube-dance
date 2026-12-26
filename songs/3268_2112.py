"""A number that reads the same from both ends, laid down in rock: rust, chalk, chalk, rust. Two thick, one
thin, one thin, two thick. In the verses the seams lie flat across the cube, sparks creep along the frame, and
every kick leans in from left and right until the layers arch into a fold. The drop shears the hill open: a
black blade with a hot edge planes across, and behind it is the cut face, stripes matching either side of one
burning orange core and marching outwards both ways at once. The bass opens the core, the clap whitens the
chalk. Every eight bars the blade comes back and the next cut has its core somewhere else: the top, both
front posts, the floor.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "2112", "artist": "Destructo", "bpm": 125.0, "seconds": 425}
SWATCHES = {"rust": "#c22a08", "chalk": "#d8ecdf", "core": "#ff8a00", "hot": "#fff0b8"}
CUTS = ((1, 2, 3, 2), (2, 1, 2, 3), (3, 2, 1, 2))  # where the core is, by scene, for each drop


def setup(cube):
    x, y, z = (np.ascontiguousarray(v, np.float32) for v in cube.xyz.T)
    ax, ay, deep = np.abs(x), np.abs(y), 0.5 * np.maximum(1.0 - z, 0)

    def down(h):  # from the middle of one rail, round both posts, to the middle of the other
        return np.where(h > 1.0, ax, np.where(h > -1.0, 1.35 + (1.0 - h), 3.35 + 1.35 - ax)) + deep

    posts = np.where(ay < 1.0, ay, np.where(ax < 1.0, 1.35 + 1.0 - ax, ay)) + deep
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "x": x, "y": y, "ax": ax,
            "hump": 0.55 - (x / 1.35) ** 2 - 0.25 * (z / 1.35) ** 2, "cut": [None, down(y), posts, down(-y)],
            "sparks": Walkers(cube, 7), "march": 0.0, "fold": 0.0, "push": 9.0, "blade": 9.0,
            "mode": 0, "last": 0, "core": 0.3, "snap": 0.0, "level": 0.5, "way": 1.0, "open": False}


def band(d, a, b):
    """1 between a and b, with hard sides."""
    return np.clip(np.minimum(d - a, b - d) * 40 + 0.5, 0, 1)


def strata(st, s, thin):
    """The palindrome lying flat: rust and chalk either side of the middle, arched by the fold."""
    d = np.abs(st["y"] - st["fold"] * st["hump"]) % 1.0
    swell = 0.03 * st["snap"]
    chalk = band(d, 0.08 - swell, 0.21 + swell)
    rust = band(d, 0.42 + thin, 0.72 - thin)
    return rust, chalk, None


def section(st, mode):
    """The cut face: the same four stripes again and again, going out from the core."""
    q = st["cut"][mode]
    d = (q - st["march"]) % 2.1
    swell = 0.04 * st["snap"]
    clear = np.clip((q - st["core"] - 0.12) * 40, 0, 1)
    chalk = (band(d, 0.56 - swell, 0.68 + swell) + band(d, 0.84 - swell, 0.96 + swell)) * clear
    rust = (band(d, 0.03, 0.34) + band(d, 1.18, 1.49)) * clear
    return rust, chalk, np.clip((st["core"] - q) * 40, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(mode=0, last=0, blade=9.0, fold=0.0)
    alive = min(1.0, 4 * f.energy)

    # Which face of the rock is showing. The blade changes it.
    # Once cut it stays open through a short gap in the beat, and closes in a real breakdown
    st["open"] = s.drops > 0 and (s.since < 16 or s.drive > 0.7 or st["open"] and s.calm < 10)
    open_ = st["open"]
    cuts = CUTS[(s.drops - 1) % 3] if s.drops else CUTS[0]
    goal = cuts[s.scene % 4] if open_ else 0
    if s.drop or goal != st["mode"] and st["blade"] > 3:
        st["last"], st["mode"], st["blade"] = st["mode"], goal, 0.0
        st["way"] = -st["way"]
    st["blade"] += beats

    st["push"] = 0.0 if ear.beat and s.drive > 0.4 else st["push"] + beats
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.3)
    hit = np.exp(-st["push"] / 0.3)
    st["march"] = (st["march"] + beats * (0.22 + 0.85 * hit)) % 2.1
    st["core"] += (0.24 + 0.32 * h.level + 0.14 * hit - st["core"]) * (1 - np.exp(-beats / 0.1))
    bent = 0.1 if s.drops and s.since < 64 else min(1.1, 0.012 * s.opened % 1.2) if s.drive > 0.5 else min(1.1, 0.02 * s.calm)
    st["fold"] += (bent + 0.12 * hit - st["fold"]) * (1 - np.exp(-beats / 0.5))
    soon = np.clip(1 - s.togo / 8, 0, 1) * (s.since > 8)  # pressed thin and dark before the drop
    calm = 0.72 if s.drive > 0.5 else 0.55
    st["level"] += ((1.0 if open_ else calm * (1 - 0.6 * soon)) - st["level"]) * (1 - np.exp(-beats / (0.04 if s.drop or s.since < 1 else 0.8)))

    def face(mode):
        return section(st, mode) if mode else strata(st, s, 0.13 * float(soon))

    rust, chalk, core = face(st["mode"])
    if core is None:
        core = np.zeros(f.cube.n, np.float32)
    edge = None
    if st["blade"] < 1.6:
        there = -1.6 + st["blade"] * 2.0
        side = st["x"] * st["way"]
        cut = side < there
        was = face(st["last"])
        rust, chalk = np.where(cut, rust, was[0]), np.where(cut, chalk, was[1])
        core = np.where(cut, core, 0 if was[2] is None else was[2])
        gap = side - there
        blade = np.clip((0.26 - np.abs(gap - 0.1)) * 30, 0, 1)
        for part in (rust, chalk, core):
            part *= 1 - blade
        edge = np.clip(1 - np.abs(gap + 0.16) / 0.07, 0, 1)

    # Pressure from left and right on each kick, meeting in the middle
    press = 0.0
    if not st["mode"] and st["push"] < 0.9:
        lean = 1.35 - 1.5 * st["push"]
        press = band(st["ax"], lean - 0.02, lean + 0.24) * (1 - st["push"]) * s.drive

    power = st["level"] * alive
    rgb += np.multiply.outer(rust * (0.72 + 0.28 * hit) * power, c["rust"])
    rgb += np.multiply.outer(chalk * (0.5 + 0.5 * st["snap"]) * power, c["chalk"])
    if np.ndim(press):
        rgb += np.multiply.outer(press * (1 - chalk) * 0.8 * power, c["core"])
    if not st["mode"]:
        st["sparks"].move(beats * (0.10 + 0.25 * hit))
        rgb += np.multiply.outer(st["sparks"].light(0.16).max(axis=1) * 0.8 * power, c["hot"])
    rgb *= s.light
    rgb += np.multiply.outer(core * (0.7 + 0.3 * h.level) * alive * s.hero_light, c["core"])
    if edge is not None:
        rgb += np.multiply.outer(edge * alive, c["hot"])
