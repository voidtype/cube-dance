"""A spy takes off a rubber face. A dull putty skin of scales covers the frame, tight on its outside
strips, and one lower corner has been picked loose. It peels back across the cube over eight bars,
and long sticky strings stretch between the lip of the skin and the wet jade underneath until each
one thins in the middle and snaps.

The voice does the pulling: every note tugs the lip, which gives and springs back, bright. When the
last string goes over the top the whole empty skin flops to the floor and lies there. Then the jade has a
seam of its own. It lights, it splits, and the jade turns out to be a skin as well: every eight bars
another face comes off, from another corner. In the breakdown the peel stops half way and shivers.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shed My Skin", "artist": "Eelke Kleijn/Therese", "bpm": 120.0, "seconds": 188}
SWATCHES = {"putty": "#c99a78", "jade": "#00c878", "plum": "#8a1fd0", "blood": "#e0203a", "wet": "#d8ffe8"}
FACES = ("putty", "jade", "plum", "jade", "blood", "jade")
PICKED = (5, 2, 1, 6, 4, 3)                 # the corner each face is picked loose from


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    at = Place(cube)
    size = np.sort(np.abs(xyz), axis=1)
    outside = size[:, 1] > 1.25             # the strips on the very corner of each edge: the skin
    away = [np.clip(np.abs(xyz - k).sum(axis=1) / 2.6, 0, 3.1).astype(np.float32) for k in np.asarray(cube.corner_xyz)]
    runs = len(cube.runs)
    along = np.abs(xyz).argmin(axis=1)
    here = np.take_along_axis(xyz, along[:, None], 1)[:, 0]
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "at": at, "outside": outside, "away": away, "here": here,
            "stuck": (cube.rng.random(runs) * 2.6)[at.run].astype(np.float32), "gives": (0.35 + 0.7 * cube.rng.random(runs))[at.run].astype(np.float32),
            "has": (cube.rng.random(runs) < 0.45)[at.run] & ~outside, "face": 0, "count": 0, "lip": 0.25, "tug": 9.0, "pull": 0.0,
            "flop": 99.0, "clock": 0.0, "slide": 0.0, "thump": 0.0, "height": (xyz[:, 1] + 1.35) / 2.7,
            "floor": xyz[:, 1] < -1.0, "xyz": xyz}


def add(rgb, tint, amount, where=None):
    """Add light only where there is some: most of the cube is dark."""
    lit = np.flatnonzero(amount > 0.004)
    at = lit if where is None else where[lit]
    rgb[at] += tint * amount[lit].astype(np.float32)[:, None]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(count=0, lip=0.25, flop=99.0, tug=9.0)
    alive = min(1.0, 3 * f.energy)
    calm = s.drive < 0.5
    st["clock"] += beats
    st["slide"] += beats * (0.10 + 0.25 * s.drive)
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.4)
    if ear.beat and not calm:
        st["count"] += 1
    if s.drop or st["count"] >= 32:          # the last string: this face is off
        st["count"], st["flop"], st["lip"] = 0, 0.0, 0.0
        st["face"] = (st["face"] + 1) % len(FACES)
    st["flop"] += beats
    k = st["face"]
    old, skin, under = c[FACES[k - 1]], c[FACES[k]], c[FACES[(k + 1) % len(FACES)]]
    d = st["away"][PICKED[k]]

    # --- the pull --------------------------------------------------------------------------------------
    if h.note:
        st["tug"], st["pull"] = 0.0, 0.10 + 0.12 * h.level
    st["tug"] += beats
    spring = st["pull"] * np.exp(-st["tug"] / 0.5) * np.cos(st["tug"] * 7)
    n = st["count"]
    goal = 0.22 if n < 6 else 0.22 + 2.63 * min(1.0, (n - 5) / 25) ** 0.9
    st["lip"] += (goal - st["lip"]) * (1 - np.exp(-beats / 0.5))
    lip = st["lip"] + spring + (0.03 * np.sin(st["clock"] * 9) if calm else 0.0)
    on = np.clip((d - lip) * 30, 0, 1)       # still covered

    # --- the skin that is still on: rows of dull scales ----------------------------------------------------
    scale = (st["here"] * 7.0 + 40) % 1.0
    scales = (scale < 0.62) * (0.45 + 0.55 * scale)
    settle = np.clip((st["flop"] - 0.6) / 1.5, 0, 1)
    add(rgb, skin, (scales * st["outside"] * on * (0.42 + 0.14 * st["thump"] * s.drive) * alive * settle))
    edge = np.clip((0.10 - np.abs(d - lip - 0.06)) * 25, 0, 1)
    add(rgb, skin, (edge * (0.55 + 0.6 * h.shine) * alive * settle))
    # the skin is dragged into folds behind the lip when it is pulled
    fold = np.clip(1 - (d - lip) / 0.8, 0, 1) * (d > lip) * ((d * 5 - 2 * spring) % 1.0 < 0.35)
    add(rgb, skin, (fold * h.shine * 0.55 * alive * settle))

    # --- what is underneath, wet -----------------------------------------------------------------------------
    off = 1 - on
    gleam = (st["height"] * 1.5 + 0.35 * st["at"].lane + st["slide"]) % 1.0
    wet = np.clip(1 - gleam / 0.30, 0, 1) ** 1.5
    drop = np.clip((0.035 - gleam) * 80, 0, 1)
    body = ~st["outside"] * off * alive * s.light
    add(rgb, under, (body * (0.07 + wet * (0.55 + 0.35 * st["thump"] * s.drive))))
    add(rgb, c["wet"], (body * drop * 0.7))

    # --- the strings: stuck at one end, pulled at the other, thinnest in the middle ------------------------------
    start, gives = st["stuck"], st["gives"]
    long = lip - start
    broke = np.clip((long - gives) / 0.30, 0, 1)
    half = np.maximum(long * 0.5, 1e-3)
    middle = np.abs(d - start - half) / half                      # 0 in the middle, 1 at either end
    string = st["has"] * (middle < 1) * (long > 0.03) * (middle >= broke) * (broke < 1)
    if string.any():
        thin = 0.30 + 0.70 * middle ** 2
        pluck = 1 + 0.5 * np.exp(-st["tug"] / 0.4)
        rgb *= (1 - 0.8 * string)[:, None]
        pale = skin * 0.65 + 0.35
        add(rgb, pale, (string * thin * pluck * 0.75 * alive))

    # --- the empty skin flops to the floor ---------------------------------------------------------------------------
    t = st["flop"]
    if t < 10:
        fall = 1.12 - 1.2 * min(1.0, t / 1.1) ** 2
        y = st["height"]
        if t < 1.1:
            sheet = np.clip((0.17 - np.abs(y - fall)) * 14, 0, 1)
            trail = np.clip(1 - (y - fall) / 0.55, 0, 1) * (y > fall) * (scale < 0.4)
            add(rgb, old, (np.maximum(sheet, 0.7 * trail) * 1.1))
        else:
            heap = st["floor"] * np.clip((2.2 * (t - 1.0) - np.abs(st["here"]) * 0.3), 0, 1) * (scale < 0.75)
            add(rgb, old, (heap * 0.75 * np.clip((10 - t) / 5, 0, 1) * alive))
        # the new face has a seam: it runs up from the next picked corner and over the top
        run = np.clip((t - 1.0) * 0.9, 0, 3.2)
        far = np.abs(st["xyz"] - np.asarray(f.cube.corner_xyz[PICKED[k]]))
        line = (np.sort(far, axis=1)[:, 1] < 0.09) & (d < run)
        add(rgb, c["wet"], (line * np.clip((10 - t) / 4, 0, 1) * (t > 1.0) * (0.55 + 0.35 * st["thump"]) * alive))
    rgb *= max(s.light, 0.6 * s.hero_light)
