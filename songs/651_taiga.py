"""Taiga. A low sulphur sun sits behind the trees and a black rank of fir trunks slides across it, the near ones wide and
fast, the far ones thin and slow. Blue snow light lies on the floor. One gap the size of a wolf runs the
other way, low down, and the sun shows through it. Each note of the tune rings a trunk: a bright standing wave
on one post, with more knots in it the higher the note.

The drop dumps the snow off the branches: heavy tilted slabs of blue-white fall through the cube on the
beat, land, and throw powder out along the floor, while the bare trunks ring. In the second drop the sun has turned red
and sits on the other side, the forest runs the other way, a pack of gaps goes through it and the snow comes off in pairs.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Taiga", "artist": "Reso", "bpm": 172, "seconds": 327}
SWATCHES = {"sulphur": "#ffd21a", "low": "#ff7a00", "blood": "#ff2208", "snow": "#b4d2ff", "blue": "#1240ff", "ring": "#fff2b0"}


def wrap(v):
    return v - np.floor(v)


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    posts = [np.flatnonzero((x * a > 0.84) & (z * b > 0.84)) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "x": x, "y": y, "z": z, "posts": posts, "grain": at.grain,
            "lane": at.lane.astype(np.float32), "floor": y < -0.82, "low": np.flatnonzero(y < -0.35), "across": x - 0.8 * z, "warm": np.clip((y + 1) * 0.9, 0, 1)[:, None],
            "swell": 2.1 * x + 1.4 * z, "slide": 0.0, "wolf": 0.0, "rings": [], "slabs": [], "puffs": [],
            "n": 0, "hit": 0.0, "sun": 0.0, "side": 1.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    side, sun = float(st["side"]), float(st["sun"])
    ear, beats = s.ear, f.dt / s.span
    x, y, z = st["x"], st["y"], st["z"]
    alive = float(min(1.0, 3 * f.energy))
    if f.discontinuity:
        st["rings"].clear(), st["slabs"].clear(), st["puffs"].clear()
    scene = s.scene % 4
    big = s.drops > 0 and s.storm > 0.45
    second = s.drops >= 2
    way = 0 if f.freeze else -1 if f.reverse else 1

    # --- the sun, low behind the near corner ----------------------------------------------
    goal = -1.0 if second else 1.0
    st["side"] += (goal - st["side"]) * (1 - np.exp(-beats / 6))
    up = 0.85 if big and scene == 3 else 0.35 + 0.25 * s.drive
    st["sun"] += (up - st["sun"]) * (1 - np.exp(-beats / 12))
    # Seen from the side, so x + z is depth and x - z runs across it
    away = np.square(x - 0.55 * side) + np.square(z - 1.0) + np.square((y + 1.0 - 0.5 * sun) * 0.9)
    size = 0.95 + 0.55 * sun
    disc = np.clip((size - np.sqrt(away)) * 14, 0, 1)
    warm = st["warm"]
    dawn = (c["blood"] if second else c["low"]) * (1 - warm) + (c["low"] if second else c["sulphur"]) * warm

    # --- the trunks, black against it ----------------------------------------------------------
    st["slide"] += way * beats * (0.05 + 0.09 * s.drive + 0.10 * big) * (-1 if second else 1)
    across, slide = st["across"], float(st["slide"])  # plain floats keep the sums in 32 bits
    near = np.abs(wrap(across * 0.55 - slide) - 0.5) < 0.17
    mid = np.abs(wrap(across * 1.25 - 0.55 * slide + 0.3) - 0.5) < 0.13
    far = np.abs(wrap(across * 2.6 - 0.3 * slide + 0.1) - 0.5) < 0.10
    st["wolf"] -= way * beats * (0.10 + 0.08 * s.drive) * (-1 if second else 1)
    pack = 3 if big and second else 1
    run = wrap((across + 1.8) * (pack / 3.6) - float(st["wolf"]) * (1 + 0.3 * (pack > 1)))
    lope = float(0.10 * np.abs(np.sin(np.pi * 2 * st["wolf"] * 6)))
    wolf = (np.abs(run - 0.5) < 0.085 * (1.5 if pack > 1 else 1)) & (y < -0.55 + lope)
    open_ = ~(near | mid | far) | wolf
    level = float(alive * (0.30 + 0.28 * ear.rumble) * (0.55 if big else 1.0))
    rgb += dawn * (disc * open_ * level)[:, None]
    rgb += c["ring"] * (disc * wolf * alive * 0.55)[:, None]  # the wolf is the palest thing down there

    # --- blue snow light on the floor ------------------------------------------------------------
    drift = 0.18 + 0.20 * (0.5 + 0.5 * np.sin(st["swell"] + 2.4 * slide))
    ground = st["floor"] * (1 - disc)
    rgb += c["blue"] * (ground * drift * alive * ~near)[:, None]
    eyes = wolf & (np.abs(run - 0.5) > 0.045 * (1.5 if pack > 1 else 1)) & (disc < 0.5)
    rgb += c["sulphur"] * (eyes * 0.8 * alive)[:, None]  # out of the sun it's still seen, just

    # --- snow comes off the branches ----------------------------------------------------------------
    if (big and ear.beat and (ear.beats % 2 == 0 or scene == 2)) or s.drop:
        n = st["n"] = st["n"] + 1
        lean = ((0.35, 0.1), (-0.3, 0.25), (0.05, -0.4), (-0.15, -0.3))[n % 4]
        half = (1, 0, -1, 0)[n % 4], (0, 1, 0, -1)[n % 4]  # which side of the tree it falls from
        st["slabs"].append([0.0, lean, half if not s.drop else (0, 0), 0.26 if scene != 2 else 0.16])
        if second or scene == 1:
            st["slabs"].append([-0.5, (-lean[0], -lean[1]), (-half[0], -half[1]), 0.18])
        st["slabs"] = st["slabs"][-5:]
    for one in st["slabs"]:
        one[0] += beats
        age, (a, b), (hx, hz), thick = one
        age = float(age)
        if age < 0:
            continue
        place = 1.25 - 0.30 * age - 0.52 * age * age  # heavy: slow to start, then all at once
        gap = y - place - a * x - b * z
        here = (np.abs(gap) < thick) & (x * hx + z * hz > -0.25)
        under = here & (gap < -thick + 0.07)
        rgb[here] = c["snow"] * 0.62 + c["blue"] * 0.12
        rgb[under] = c["snow"] * 1.1
        if place < -1.0:
            st["puffs"].append([0.0, hx, hz])
            st["hit"] = 1.0
            one[0] = 99.0
    st["slabs"] = [one for one in st["slabs"] if one[0] < 50]
    low = st["low"]
    lx, ly, lz, lane, grain = x[low], y[low], z[low], st["lane"][low], st["grain"][low]
    for puff in st["puffs"]:
        puff[0] += beats
        r = np.hypot(lx - 0.9 * puff[1], lz - 0.9 * puff[2])
        front = 0.2 + 1.3 * puff[0]
        cloud = (r < front) * (r > front - 0.5) * np.clip((-0.80 + 0.45 * np.exp(-puff[0]) * lane - ly) * 12, 0, 1)
        rgb[low] += (c["blue"] * 0.45 + c["snow"] * 0.55) * (cloud * np.exp(-puff[0] / 0.9) * (0.4 + 0.6 * grain))[:, None]
    st["puffs"] = [p for p in st["puffs"] if p[0] < 2.5][-4:]
    rgb *= s.light

    # --- the trunks ring ------------------------------------------------------------------------------
    st["hit"] *= np.exp(-beats / 0.5)
    if h.note:
        knots = 2 + int(round(4 * np.clip(h.pitch, 0, 1)))
        last = st["rings"][-1][1] if st["rings"] else 0
        st["rings"] = st["rings"][-3:] + [[0.0, (last + 1 + (knots % 2)) % 4, knots]]
    for i, one in enumerate(st["rings"]):
        one[0] += beats * (0.35 if h.on and i == len(st["rings"]) - 1 else 1)
        glow = np.exp(-one[0] / 1.3)
        if glow < 0.04:
            continue
        idx = st["posts"][one[1]]
        tall = (y[idx] + 1) / 2
        wave = np.abs(np.sin(np.pi * one[2] * tall + 0.5 * np.sin(5 * one[0])))
        sound = np.clip((wave - 0.42) * 6, 0, 1) * (tall < one[0] * 5 + 0.15)
        rgb[idx] *= 1 - 0.8 * glow
        rgb[idx] += c["ring"] * (sound * glow * 1.05 * alive * s.hero_light)[:, None]
