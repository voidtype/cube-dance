"""Lobster pots, hauled up for nothing. A tan mesh cage comes up a front post on a wet rope, a notch
for every kick, tips over on the top rail with nothing in it, and is dropped back in a dark blue sea
whose swell runs along the floor. With the beat on, a second pot works the other front post. At the
drop the whole string comes up at once, cage after cage round the front, and on each snare every
little door swings open on a bare lamp. The voice is that lamp, and the water running off the mesh."""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Empty Promise", "artist": "Lenzman", "bpm": 172, "seconds": 322}
SWATCHES = {"deep": "#0524a8", "crest": "#1f8fd0", "tan": "#d98a3a", "rope": "#8a7a58", "lamp": "#ffe08a"}
STRING = 8 / 3  # three pots on a rope that goes once round a face


def setup(cube):
    at = Place(cube)
    at.x, at.y, at.z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    m = np.maximum(np.maximum(np.abs(at.x), np.abs(at.y)), 1e-3)
    x, y = at.x / m, at.y / m
    # Up the left post, along the top, down the right post, back along the floor: 0 to 8
    side = np.abs(x) > np.abs(y)
    loop = np.where(side, np.where(x < 0, 1 + y, 5 - y), np.where(y > 0, 3 + x, 7 - x)) % 8
    # The same rope folded in half: up both posts to meet in the middle of the top
    fold = np.where(at.x < 0, (loop + 1) % 8, (7 - loop) % 8)
    front = np.clip((at.z + 1) / 2, 0, 1)
    return {"hero": Hero("voice", 250, 1100), "score": Score(), "at": at, "loop": loop.astype(np.float32),
            "fold": fold.astype(np.float32), "front": (0.35 + 0.65 * front).astype(np.float32),
            "face": at.z > 0.75, "haul": 0.0, "goal": 0.0, "climb": 0.0, "to": 0.0, "door": 0.0, "swell": 0.0,
            "tide": 0.0, "surge": 0.0, "drips": [], "string": 0.0, "lamp": 0.0, "turn": 0, "side": 1, "ink": np.zeros((5, cube.n), np.float32),
            "posts": {k: (i, at.y[i]) for k in (-1, 1) for i in [np.flatnonzero((at.z > 0.75) & (at.x * k > 0.75))]},
            "was": "", "wave": (2.4 * at.x + 1.1 * at.z, 5.1 * at.x - 3 * at.z, 5.5 * at.x + 2 * at.z + 3 * at.y)}


DEEP, CREST, TAN, ROPE, LAMP = range(5)


def frac(v):
    return v - np.floor(v)


def pot(at, cx, cy, spin, half):
    """A square cage in the plane of the front: where it is, and its mesh."""
    a, b = math.cos(spin), math.sin(spin)
    dx, dy = at.x - cx, at.y - cy
    u, v = a * dx + b * dy, a * dy - b * dx
    body = np.clip(0.5 - (np.maximum(np.abs(u), np.abs(v)) - half) / 0.03, 0, 1)
    mesh = (frac(u / 0.17) < 0.62) & (frac(v / 0.17) < 0.62) | (np.maximum(np.abs(u), np.abs(v)) > half - 0.07)
    return body, mesh, v


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, at, dt = s.ear, st["at"], f.dt
    if f.discontinuity:
        st["drips"].clear()
        st.update(door=0.0, goal=st["haul"], to=st["climb"], string=0.0)
    beats = dt / s.span
    alive = float(min(1.0, 3 * f.energy))
    storm, drive, rumble = float(s.storm), float(s.drive), float(ear.rumble)
    ink = st["ink"]  # one row of light for each colour
    ink.fill(0)

    def ease(name, to, up, down=None):
        st[name] += float(to - st[name]) * (1 - math.exp(-beats / (up if to > st[name] else down or up)))

    # A chorus the deck knows about: haul in and go dark for it, and land on it
    song = f.track if f.track and f.track.phrase else None
    kind = song.phrase.kind if song else ""
    togo = s.togo
    if song and kind != "chorus" and song.next_phrase and song.next_phrase.kind == "chorus":
        togo = min(togo, (song.next_phrase_in or 0.0) / s.span)
    landed = s.drop or kind == "chorus" and st["was"] not in ("chorus", "") and f.energy > 0.15
    st["was"] = kind
    build = float(np.clip(1 - togo / 12, 0, 1)) if togo < 12 else 0.0
    if ear.beat:
        st["surge"] = 1.0
        if drive > 0.35:  # the winch takes a notch
            st["goal"] += 0.42 + 0.20 * storm
            st["to"] += 0.045
    st["goal"] += beats * (0.05 + 0.10 * storm)
    st["to"] += beats * (1 / 32 if drive <= 0.35 else 0.018)
    k = 1 - math.exp(-beats / 0.22)
    st["haul"] += (st["goal"] - st["haul"]) * k
    st["climb"] += (st["to"] - st["climb"]) * k
    st["surge"] *= math.exp(-beats / 0.45)
    if ear.snap and drive > 0.35:
        st["turn"] += 1
        st["door"] = 1.0
    if landed:
        st["door"] = 1.0
        st["string"] = 1.0
    st["door"] *= math.exp(-beats / 0.75)
    ease("string", float(storm > 0.45 and togo > 8 or kind == "chorus" and drive > 0.4), 0.3, 1.2)
    ease("lamp", h.level * h.on, 0.06, 0.5)
    string = st["string"]

    # --- the sea: hard-topped, always moving, with stripes of swell running through it
    st["swell"] += beats * (0.16 + 0.14 * drive)
    ease("tide", (-0.62 + 0.20 * rumble * drive + 0.12 * storm) * (1 - build) - 1.15 * build, 0.5, 0.8)
    top = st["tide"] + 0.17 * np.sin(st["wave"][0] - 5 * st["swell"]) + 0.08 * np.sin(st["wave"][1] + 8 * st["swell"])
    under = np.clip((top - at.y) / 0.03, 0, 1)
    bands = np.sin(st["wave"][2] - 9 * st["swell"])
    sea = under * (0.10 + 0.65 * (bands > 0.25)) * (0.7 + 0.5 * rumble)
    crest = np.clip(1 - np.abs(at.y - top) / 0.07, 0, 1)
    ink[DEEP] += sea * st["front"] * alive
    ink[CREST] += crest * (0.45 + 0.4 * st["surge"] * drive) * st["front"] * alive

    def cage(body, mesh, bright):
        """Dark behind it, so the mesh is stark."""
        np.multiply(ink, 1 - 0.92 * body, out=ink)
        ink[TAN] += body * mesh * bright

    # --- one pot, or two taking turns: up in 7/10 of the time, over, and dropped back
    single = (1 - string) * alive
    if single > 0.05:
        for side in (-1, 1) if s.opened > 32 or s.drops else (-1,):
            way = (st["climb"] + (0.5 if side > 0 else 0)) % 1.0
            up = float(min(1.0, way / 0.70))
            over = float(np.clip((way - 0.70) / 0.16, 0, 1))
            fall = float(np.clip((way - 0.88) / 0.12, 0, 1)) ** 2
            cy = -1.3 + 2.25 * (up - fall)
            cx = side * (0.98 - 0.45 * math.sin(np.pi * over) * (fall == 0))
            spin = side * np.pi * over + 0.10 * math.sin(6.28 * st["climb"] * 8) * (over == 0)
            line = st["face"] & (at.x * side > 0.75) & (at.y > cy) & (frac(at.y * 5 - st["climb"] * 11) < 0.6)
            ink[ROPE] += line * 0.75 * single
            body, mesh, v = pot(at, cx, cy, spin, 0.52)
            body = body * st["front"]
            cage(body * single, mesh, 0.75 + 0.35 * st["surge"] * drive)
            # Its door is the top third: it drops open on the snare, and there's nothing in there
            wide = 0.30 * st["door"]
            ink[LAMP] += body * single * (np.abs(v) < wide) * st["door"] * 0.9 * drive
            glow = body * single * (np.abs(v) < 0.05 + 0.13 * st["lamp"]) * st["lamp"]
            ink[LAMP] += glow * float(s.hero_light)

    # --- the string, all of it at once
    if string > 0.02:
        folded = (s.scene + s.drops) % 2 == 0  # up both front posts to meet, or round and round
        path = st["fold"] if folded else st["loop"]
        lap = (path - st["haul"]) / STRING + 0.5
        which = np.floor(lap)
        q = (lap - which - 0.5) * STRING
        long = 0.66
        body = np.clip(0.5 - (np.abs(q) - long) / 0.03, 0, 1) * st["front"]
        ribs = (frac(q / 0.22) < 0.58) | (np.abs(q) > long - 0.07)
        ink[ROPE] += string * (1 - body) * st["face"] * (frac(path * 3 - st["haul"] * 3) < 0.35) * 0.45 * alive
        cage(body * string, ribs, (0.72 + 0.45 * st["surge"]) * alive)
        # The doors: two leaves swinging back from the middle
        wide = 0.34 * min(1.0, 1.25 * st["door"])
        leaf = np.clip((wide - np.abs(q)) / 0.03, 0, 1) * body * string
        ink *= 1 - 0.9 * leaf
        mine = (which.astype(int) + st["turn"]) % 2 == 0 if s.scene % 4 >= 2 else np.ones(at.n, bool)
        ink[LAMP] += leaf * (0.35 + 0.65 * mine) * st["door"] * 1.05 * alive
        lit = body * string * (np.abs(q) < 0.05 + 0.12 * st["lamp"]) * st["lamp"]
        ink[LAMP] += lit * float(s.hero_light)
    if build:
        ink *= 1 - 0.75 * build
    ink *= float(s.light)

    # --- water off the mesh: each syllable lets a run of it go down a front post
    if h.note and alive > 0.2:
        st["side"] = side = -st["side"]
        st["drips"] = st["drips"][-6:] + [[0.0, side, 0.2 + 0.8 * h.pitch]]
    for one in st["drips"]:
        one[0] += beats
        y = float(one[2] - 0.35 * one[0] - 0.45 * one[0] ** 2)
        idx, high = st["posts"][one[1]]
        gap = high - y
        run = (gap > 0) * np.clip(1 - gap / (0.14 + 0.22 * one[0]), 0, 1) * float(s.hero_light)
        ink[CREST, idx] += run * 1.2
        ink[LAMP, idx] += run * run * 0.7
    st["drips"] = [one for one in st["drips"] if one[0] < 2.2]
    rgb += ink.T @ np.stack([c[k] for k in ("deep", "crest", "tan", "rope", "lamp")])
