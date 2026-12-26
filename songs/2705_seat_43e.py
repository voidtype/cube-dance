"""Seat 43E, and somebody at the desk likes your face. A plum curtain hangs across the front of the cabin,
thin grey rows are packed in behind it under one mean blue reading light, and a lime dot shuffles up the aisle.
Every kick makes the curtain billow and a blade of champagne gold gets out; every snare tilts the grey rows.
On the drop the curtain rips along its rail and one enormous seat slides out, a clunk for every growl: cushion,
footrest, wings, ceiling, gold down every seam until it's as long as the cube. Then it folds and does it again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Upgrade - Original Mix", "artist": "Zombie Cats, Kryptomedic", "bpm": 172, "seconds": 295}
SWATCHES = {"plum": "#74106e", "gold": "#ff9d1e", "seam": "#fff0c4", "grey": "#7f93ad", "blue": "#1f5cff", "lime": "#8dff00"}


def setup(cube):
    at = Place(cube)
    ax = np.abs(np.stack((at.x, at.y, at.z), 1))
    axis = ax.argmin(axis=1)
    # How far the seat has to slide to reach each light: 0 under the middle of the front, 4 over it.
    far = np.full(cube.n, 99.0, np.float32)
    front = at.z > 0.75
    floor, roof = at.y < -0.75, at.y > 0.75
    side = np.abs(at.x) > 0.75
    post = front & side
    far[post] = 2 + at.y[post]
    far[front & floor] = np.abs(at.x[front & floor])
    far[front & roof] = 4 - np.abs(at.x[front & roof])
    low, high = side & floor & ~front, side & roof & ~front
    far[low] = 1 + (1 - at.z[low])
    far[high] = 3 + (1 - at.z[high]) / 2
    strip = np.zeros(cube.n, bool)
    for i, part in enumerate(cube.runs):
        strip[part] = i % 2 == 0
    face = at.z > 0.7
    along = np.where(axis == 0, at.x, np.where(axis == 2, at.z, at.y))
    fold = np.where(at.post, at.lane * 6.0, at.x * 9.0)
    return {"hero": Hero("bass", 60, 320), "score": Score(), "x": at.x, "y": at.y, "z": at.z, "far": far,
            "left": at.x < 0, "strip": strip, "face": face, "fold": fold.astype(np.float32),
            "along": along.astype(np.float32), "behind": ~face, "flat": axis != 1, "corner": at.corner,
            "aisle": front & floor, "stage": 0, "slide": 9.0, "seat": 0.0, "from": 0.0, "wait": 9.0,
            "lean": 0.0, "row": 0.0, "billow": 0.0, "gap": 0.0, "slit": 0.0, "rip": 9.0, "walk": 0.0, "hit": 0.0,
            "sway": 0.0, "side": 1}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(stage=0, seat=0.0, rip=9.0, slit=0.0)
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm > 0.6
    squeeze = float(np.clip(1 - s.togo / 8, 0, 1))
    x, y, face, far = st["x"], st["y"], st["face"], st["far"]
    for name in ("slide", "wait", "rip"):
        st[name] += beats
    st["sway"] += beats / 8
    st["hit"] *= np.exp(-beats / 0.5)
    st["billow"] *= np.exp(-beats / 0.6)
    st["slit"] *= np.exp(-beats / (0.8 if drive > 0.4 else 1.6))

    if s.drop:
        st.update(rip=0.0, stage=3, slide=0.0, wait=0.0, seat=0.0)
        st["from"] = 0.0
    if ear.beat:
        st["hit"] = 1.0
        st["row"] += 0.5
        st["walk"] += 0.5
        if not storm and (drive > 0.4 or ear.beats % 4 == 0):
            st["billow"], st["slit"] = 1.0, 1.0
            st["gap"] = float(f.cube.rng.uniform(-0.9, 0.9))
    if ear.snap:
        st["lean"] = 1.0
        st["side"] = -st["side"]
    st["lean"] *= np.exp(-beats / 0.7)
    if storm and (h.note and st["wait"] > 0.85 or ear.beat and st["wait"] > 1.8):
        st["from"] = st["seat"]
        st["stage"] = st["stage"] + 1 if st["stage"] < 8 else 3
        st["slide"] = st["wait"] = 0.0

    # --- the rows of everybody else -------------------------------------------------
    tilt = st["side"] * st["lean"] * 0.35
    rows = (st["along"] * 5.5 + st["row"] + tilt * 3 * (1 + y)) % 1.0 < 0.26
    staring = 0.24 + 0.55 * st["lean"] * drive
    grey = rows * staring * (st["behind"] if not storm else far > 0)
    rgb += c["grey"] * grey[:, None]

    if storm:
        # --- the seat ------------------------------------------------------------
        go = 1 - np.exp(-st["slide"] / 0.11)  # slides, and stops dead
        st["seat"] = st["from"] + (st["stage"] * 0.5 - st["from"]) * go
        scene = (s.scene + s.drops - 1) % 4
        reach = 4 - far if scene == 1 else far  # from the ceiling down
        size = np.full(len(x), st["seat"], np.float32)
        if scene == 2:    # yours and the one next to you, taking turns
            size[st["left"]] = 5.2 - st["seat"]
        reach = np.where(far > 50, 99.0, reach)
        out = reach < size
        fresh = out & (reach > size - 0.5)
        body = np.where(st["strip"], 1.0, 0.3 + 0.7 * st["hit"]) * out
        rgb[out] *= 0.1
        rgb += c["gold"] * (body * (0.38 + 0.45 * h.level))[:, None]
        rgb += c["gold"] * (fresh * (0.75 + 0.25 * st["hit"]))[:, None]
        seam = out & (np.abs((reach + 0.25) % 0.5 - 0.25) < 0.035) | (np.abs(reach - size) < 0.07)
        rgb[seam] = c["seam"]
        if st["rip"] < 2.5:  # the curtain goes, along the rail and off the ends
            tear = st["rip"] * 0.9
            cloth = face & (np.abs(x) > tear) & (np.sin(st["fold"] * 2 + 9 * st["rip"]) > -0.2)
            rgb[cloth] = c["plum"]
            rgb[face & (np.abs(np.abs(x) - tear) < 0.07) & st["flat"]] = c["seam"]
    else:
        # --- the curtain -----------------------------------------------------------
        off = x - st["gap"]
        push = st["billow"] * np.exp(-np.square(off / 0.5))
        wave = np.sin(st["fold"] * 2 + 2 * np.pi * st["sway"] + 5 * push * np.sign(off))
        cloth = np.clip(wave * 4, 0, 1) * face
        rgb += c["plum"] * (cloth * (0.38 + 0.6 * push + 0.25 * ear.rumble * drive))[:, None]
        wide = (0.10 + 0.26 * drive * min(1.0, s.opened / 40)) * st["slit"] * (1 - 0.7 * squeeze)
        blade = face & (np.abs(off) < wide)
        if drive > 0.4:  # and its reflection, once the beat's on
            blade |= face & (np.abs(x + st["gap"]) < 0.6 * wide)
        rgb[blade] = c["gold"] * min(1.0, 0.35 + st["slit"])
        # the reading light: one corner, and the patch it falls on
        lamp = 1 - 0.6 * drive
        rgb += c["blue"] * (st["corner"] * (x < 0) * (y > 0) * face * lamp)[:, None]
        rgb += c["blue"] * (st["aisle"] * (np.abs(x + 0.45) < 0.22) * lamp * 0.7)[:, None]

    # --- a lime dot that shouldn't be up here --------------------------------------------
    pace = st["walk"] * (0.5 if drive > 0.4 else 0.25)
    where = np.abs((pace + 1) % 4 - 2) - 1
    look = 0.05 * np.sin(2 * np.pi * st["sway"] * 2)
    dot = st["aisle"] & (np.abs(x - 0.85 * where - look) < 0.075)
    rgb[dot] = c["lime"]

    rgb *= alive * (1 - 0.6 * squeeze) * s.light
    np.clip(rgb, 0, 1, out=rgb)
