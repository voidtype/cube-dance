"""Lobster pots, hauled up for nothing. A dark blue sea lies along the floor. One tan cage climbs out of it up a
front post, a notch for every kick, tips over on to the top rail, turns out to be empty, and is dropped back in.
With the drums on a second one works the other front post. The voice is the lamp inside.

The drop is the sea itself: it surges bright blue right up the posts, and as it falls back the whole string is
flung round the front, solid cages a quarter of a post tall with black between them, and on each snare every
door bangs open on warm white, while the floor stays a solid sea. The next drop runs the other way, the third comes up full of red lobsters, the
fourth hauls up both front posts at once, the fifth runs backwards and red. Between drops two short strings work the posts.
"""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Empty Promise", "artist": "Lenzman", "bpm": 172, "seconds": 322}
SWATCHES = {"deep": "#0420b0", "surge": "#0a58ff", "crest": "#38b8ff", "tan": "#c87838", "door": "#ffe4b8", "lobster": "#ff1408"}
DEEP, SURGE, CREST, TAN, DOOR, LOBSTER = range(6)
HALF, DOORWAY = 0.30, 0.23  # of a cage, where a post is 2 long
# Which way the string runs at each drop (0 is up both posts), and whether the pots are full
DROPS = ((1, False), (-1, False), (1, True), (0, False), (-1, True))


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    face = np.flatnonzero(z > 0.72)
    X, Y = x[face], y[face]
    m = np.maximum(np.maximum(np.abs(X), np.abs(Y)), 1e-3)
    X, Y = X / m, Y / m
    # Up the left post, along the top, down the right post, back along the floor: 0 to 8
    side = np.abs(X) > np.abs(Y)
    loop = np.where(side, np.where(X < 0, 1 + Y, 5 - Y), np.where(Y > 0, 3 + X, 7 - X)) % 8
    # Up each post from its foot and in along the top: 0 to 3
    climb = np.where(X < 0, loop, 6 - loop)
    climb = np.where((Y < 0) & ~side, -1.0, climb)
    return {"hero": Hero("voice", 250, 1100), "score": Score(), "n": cube.n, "y": y, "face": face, "fy": y[face],
            "loop": loop.astype(np.float32), "climb": climb.astype(np.float32), "right": X > 0,
            "near": (0.45 + 0.55 * np.clip((z + 1) / 2, 0, 1)).astype(np.float32), "post": side,
            "wave": (2.4 * x + 1.1 * z, 5.1 * x - 3 * z, 3.0 * x + 2.6 * z + 2 * y),
            "haul": 0.0, "goal": 0.0, "up": 0.0, "to": 0.0, "door": 0.0, "swell": 0.0, "tide": -0.8, "pulse": 0.0,
            "string": 0.0, "lamp": 0.0, "drips": [], "side": 1, "ink": np.zeros((6, cube.n), np.float32),
            "song": None, "starts": ()}


def marked(f, s, st):
    """Beats to the next chorus and since the last, which one that was, and whether it's still going."""
    song = f.track if f.track and f.track.phrase else None
    if song:
        parts = song.phrases
        if st["song"] != (song.id, len(parts)):
            st["song"] = (song.id, len(parts))
            st["starts"] = [b.time for a, b in zip(parts, parts[1:]) if b.kind == "chorus" != a.kind]
        starts, here = st["starts"], song.elapsed
        if starts:
            n = sum(t <= here for t in starts)
            return ((starts[n] - here) / s.span if n < len(starts) else 99.0,
                    (here - starts[n - 1]) / s.span if n else 999.0, n, song.phrase.kind == "chorus")
    return s.togo, s.since, s.drops, s.storm > 0.5


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    togo, since, nth, chorus = marked(f, s, st)
    if f.discontinuity:
        st["drips"].clear()
        st.update(door=0.0, goal=st["haul"], to=st["up"])
    alive = float(min(1.0, 3 * f.energy))
    drive, rumble = float(s.drive), float(ear.rumble)
    way, full = DROPS[(max(nth, 1) - 1) % len(DROPS)]
    flung = nth > 0 and (chorus or since < 32) and (drive > 0.3 or since < 8)
    hold = float(np.clip((togo - 1) / 11, 0, 1)) if togo < 12 else 1.0
    ink, face = st["ink"], st["face"]  # one row of light for each colour
    ink.fill(0)

    def ease(name, to, up, down=None):
        st[name] += float(to - st[name]) * (1 - math.exp(-beats / (up if to > st[name] else down or up)))

    if ear.beat:
        st["pulse"] = 1.0
        if drive > 0.35:  # the winch takes a notch
            st["goal"] += 0.5
            st["to"] += 0.045
    st["to"] += beats * (1 / 32 if drive <= 0.35 else 0.018)
    k = 1 - math.exp(-beats / 0.16)
    st["haul"] += (st["goal"] - st["haul"]) * k
    st["up"] += (st["to"] - st["up"]) * k
    st["pulse"] *= math.exp(-beats / 0.45)
    if ear.snap and drive > 0.35:
        st["door"] = 1.0
    if flung and since < 2.5:
        st["door"] = 1.0
    st["door"] *= math.exp(-beats / 1.1)
    ease("string", float(flung), 0.08, 0.8)
    ease("lamp", h.level * h.on, 0.06, 0.5)
    pulse, string = st["pulse"], st["string"] * float(np.clip((since - 0.9) * 3, 0, 1))

    # --- the sea: solid, with a broad dark swell going through it. The drop sends it up the posts and back
    st["swell"] += beats * (0.16 + 0.14 * drive)
    ease("tide", -0.80 + (0.16 * rumble + 0.34 * (nth > 0)) * drive * hold + 0.10 * st["string"] - 0.35 * (1 - hold), 0.5, 0.8)
    top = st["tide"] + 0.12 * np.sin(st["wave"][0] - 5 * st["swell"]) + 0.06 * np.sin(st["wave"][1] + 8 * st["swell"])
    gush = 0.0
    if flung and since < 4.5:
        gush = min(1.0, since / 0.45) if since < 1.1 else math.exp(-((since - 1.1) / 1.3) ** 2)
        top = top + (1.95 - st["tide"]) * gush
    under = np.clip((top - st["y"]) / 0.03, 0, 1)
    dim = np.where(np.sin(st["wave"][2] - 9 * st["swell"]) > -0.1, 1.0, 0.28 + 0.6 * gush)
    bright = max(gush, 0.55 * st["string"] + 0.40 * drive * (nth > 0))
    sea = under * dim * st["near"] * alive * (0.35 + 0.65 * hold)
    ink[SURGE] += sea * bright * (0.75 + 0.25 * pulse)
    ink[DEEP] += sea * (1 - bright) * (0.55 + 0.40 * rumble)
    ink[CREST] += (np.abs(st["y"] - top) < 0.05 + 0.06 * gush) * st["near"] * (0.35 + 0.35 * pulse * drive + 0.5 * gush) * alive * hold

    def cages(q, where, bright, lamp=True):
        """Solid pots, q along from the middle of each. Black around them, and a door that opens on nothing."""
        q = np.abs(q)
        ink[:, face] *= 1 - np.minimum(1, 8 * bright) * (where & (q < HALF + 0.09))
        body = where & (q < HALF)
        wide = DOORWAY * min(1.0, 1.4 * st["door"])
        hole = body & (q < max(wide, 0.05))
        ink[TAN, face] += (body & ~hole) * bright
        ink[LOBSTER if full and nth else DOOR, face] += (body & (q < wide)) * bright * 1.15
        if lamp:
            ink[DOOR, face] += (hole & (q < 0.05 + 0.10 * st["lamp"])) * (st["lamp"] * bright * float(s.hero_light))

    # --- before the drop one pot works a front post, or two in turns: up, over, and dropped back
    calm = (1 - st["string"]) * alive
    if calm > 0.05:
        if nth and drive > 0.4:  # between drops, a short string up each post
            for right in (False, True):
                q = (st["climb"] - st["haul"] + 0.75 * right) % 1.5 - 0.75
                cages(q, (st["right"] == right) & (st["climb"] > 0) & (st["climb"] < 2.95), calm * hold * (0.50 + 0.25 * pulse))
        else:
            for right in (False, True) if drive > 0.4 else (False,):
                turn = (st["up"] + 0.5 * right) % 1.0
                fall = float(np.clip((turn - 0.86) / 0.14, 0, 1)) ** 2
                place = -0.1 + 2.7 * min(1.0, turn / 0.75) * (1 - fall)
                if not right or hold > 0.6:
                    cages(st["climb"] - place, st["right"] == right, calm * (0.40 + 0.20 * pulse * drive) * (0.25 + 0.75 * hold))

    # --- the string, all of it at once
    if string > 0.02:
        arch = st["climb"] > 0  # they come up out of the sea on one side and go under on the other
        ink[:, face] *= 1 - string * arch
        q = ((st["loop"] if way else st["climb"]) - st["haul"] * (way or 1) + 0.5) % 1.0 - 0.5
        cages(q, arch, string * alive * (0.80 + 0.20 * pulse), lamp=not full)
    ink *= 0.0 if togo < 1 else 1.0 if since < 4 else float(s.light)

    # --- water off the mesh: each syllable lets a run of it go down a front post
    if h.note and alive > 0.2 and not gush:
        st["side"] = side = -st["side"]
        st["drips"] = st["drips"][-4:] + [[0.0, side, 0.2 + 0.8 * h.pitch]]
    for one in st["drips"]:
        one[0] += beats
        if string < 0.5 and togo > 1:
            gap = st["fy"] - float(one[2] - 0.35 * one[0] - 0.45 * one[0] ** 2)
            run = st["post"] & (st["right"] == (one[1] > 0)) & (gap > 0) & (gap < 0.16 + 0.12 * one[0])
            ink[CREST, face] += run * (0.8 * float(s.hero_light) * alive * (0.4 + 0.6 * hold))
    st["drips"] = [one for one in st["drips"] if one[0] < 2.2]
    rgb += ink.T @ np.stack([c[k] for k in SWATCHES])
