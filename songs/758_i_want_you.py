"""A tango of pure pursuit. One thick scarlet line steps along the frame, stops, and steps again towards a thin
white one, which swings away round a corner at the last instant. As the song goes on the stops get longer than the
steps, and a wine-red shadow couple mirrors them on the far side. Every word makes the scarlet line lean out and want.
At the drop they lock knee to knee: one blade, half scarlet and half white, spinning and stopping dead, with a
black heel mark stamped into a corner on the backbeat. Then it tumbles, then the two halves cross like legs. The second
drop spins on the cube's long diagonal, the other way.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Want You", "artist": "Chris Lake", "bpm": 125, "seconds": 248}
SWATCHES = {"scarlet": "#ff1408", "wine": "#6a0018", "white": "#f6f0ff", "hot": "#ff7a50"}
KNOBS = {"want": Knob(1.0, 0.3, 1.5), "spin": Knob(1.0, 0.3, 2.0)}
PADS = {"lock": Pad("hold", "scarlet"), "stamp": Pad("fire", "white")}
# Which beats of sixteen are steps. Each act keeps fewer.
FIGURES = ((0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14), (0, 1, 4, 5, 6, 8, 9, 12, 13), (0, 1, 6, 8, 9, 14), (0, 1, 8, 9))
HEELS = (5, 2, 7, 0, 4, 3, 6, 1)


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    outer = np.sort(np.abs(p), axis=1)[:, 1:].sum(axis=1) > 2.58  # the outermost strips only: a thin line
    planes = []
    for axis in ((0, 1, 0), (1, 0, 0), (1, 1, 1), (0, 0, 1)):
        n = np.array(axis, float) / np.linalg.norm(axis)
        u = np.cross(n, (0.31, 0.2, 0.93) if axis == (1, 1, 1) else (0, 0, 1) if axis[2] == 0 else (1, 0, 0))
        u /= np.linalg.norm(u)
        planes.append(((p @ u).astype(np.float32), (p @ np.cross(n, u)).astype(np.float32)))
    c = np.asarray(cube.corner_xyz)
    return {"voice": Hero("voice", 280, 1200), "score": Score(), "outer": outer, "planes": planes,
            "far": [np.linalg.norm(p - q, axis=1).astype(np.float32) for q in c],
            "red": [0, 1, 5], "go": 1.0, "white": [2, 3], "pivot": None, "count": 0, "lean": 0.0,
            "still": 0.0, "turn": np.pi / 4, "goal": np.pi / 4, "heels": [], "heel": 0}


def apart(a, b):
    return bin(a ^ b).count("1")


def step(st, rng):
    """Scarlet takes one corner towards white, and white pivots away from it."""
    path, (a, b) = st["red"], st["white"]
    here, was = path[-1], path[-2]
    ways = [here ^ d for d in (1, 2, 4) if here ^ d != was]
    to = min(ways, key=lambda w: (min(apart(w, a), apart(w, b)), rng.random()))
    st["red"] = path[-3:] + [to]
    st["go"], st["still"] = 0.0, 0.0
    if min(apart(to, a), apart(to, b)) == 0:
        hold, leave = (b, a) if to == a else (a, b)
        new = max((hold ^ d for d in (1, 2, 4) if hold ^ d != leave), key=lambda w: (w != here, apart(w, to), rng.random()))
        st["pivot"] = [0.0, hold, leave]
        st["white"] = [hold, new]


def couple(f, st, rgb, flip, red, white, tip):
    """Draw both dancers. ``flip`` is 7 for the shadows on the far side."""
    path = st["red"]
    gone = 1 - (1 - min(1.0, st["go"])) ** 3  # a step lands hard
    long = 1.45 + 0.35 * st["score"].ear.rumble
    for j in range(len(path) - 1):
        idx, along = f.cube.route(path[-2 - j] ^ flip, path[-1 - j] ^ flip)
        behind = gone + j - along
        body = (behind >= 0) & (behind < long)
        rgb[idx] = np.maximum(rgb[idx], red * (body * np.clip(1.15 - 0.45 * behind / long, 0, 1))[:, None])
        if not flip:
            rgb[idx] = np.maximum(rgb[idx], tip * ((behind >= 0) & (behind < 0.07 + 0.10 * st["lean"]))[:, None])
    if not flip and st["lean"] > 0.02:  # it wants: a reach past the corner it stopped at
        here = path[-1]
        a, b = st["white"]
        to = min((here ^ d for d in (1, 2, 4) if here ^ d != path[-2]), key=lambda w: min(apart(w, a), apart(w, b)))
        idx, along = f.cube.route(here, to)
        rgb[idx] = np.maximum(rgb[idx], tip * ((along < 0.62 * st["lean"]) * gone)[:, None])
    hold, end = st["white"]
    legs = [(hold, end, 1.0)]
    if st["pivot"]:
        t = st["pivot"][0]
        legs = [(hold, st["pivot"][2], max(0.0, 1 - 2 * t)), (hold, end, max(0.0, 2 * t - 1))]
    for a, b, reach in legs:
        idx, along = f.cube.route(a ^ flip, b ^ flip)
        on = st["outer"][idx] & (along <= reach + 0.02 * (reach > 0)) & (reach > 0)
        rgb[idx] = np.maximum(rgb[idx], white * on[:, None])


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["voice"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(red=[0, 1, 5], white=[2, 3], pivot=None, go=1.0, heels=[], lean=0.0)
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    storm = max(s.storm if s.drops else 0.0, f.pad["lock"].held)
    locked = storm > 0.45

    st["go"] += beats / 0.42
    st["still"] += beats
    st["lean"] += ((h.level * h.on * f.knob["want"]) - st["lean"]) * (1 - np.exp(-beats / 0.12))
    if st["pivot"]:
        st["pivot"][0] += beats / 0.55
        if st["pivot"][0] >= 1:
            st["pivot"] = None

    if not locked:
        # --- the pursuit -------------------------------------------------------
        act = min(3, s.opened // 32) if not s.drops else 1 + s.drops % 3
        if ear.beat:
            st["count"] += 1
            if st["count"] % 16 in FIGURES[act]:
                step(st, f.cube.rng)
        elif s.drive < 0.4 and h.note and st["still"] > 1.8:  # no beat to dance to: the words move it
            step(st, f.cube.rng)
        light = alive * s.light
        if act >= 1 or s.drops:
            dark = c["wine"] * (light * (0.75 + 0.5 * ear.thump * s.drive))
            couple(f, st, rgb, 7, dark, dark * 0.9, dark)
        # a stop is heard in the floor: the heel's own corner answers the kick
        heel = ear.thump * s.drive * (st["still"] > 0.9)
        if heel > 0.03:
            gap = st["far"][st["red"][-1]]
            rgb += c["scarlet"] * ((np.abs(gap - 0.75 + 0.35 * heel) < 0.045) * heel * light)[:, None]
        show = alive * s.hero_light
        couple(f, st, rgb, 0, c["scarlet"] * (show * (0.80 + 0.30 * h.level)), c["white"] * (show * 0.95), c["hot"] * show)
    else:
        # --- locked: one blade ---------------------------------------------------
        if s.drop:
            st["turn"], st["goal"], st["heel"] = np.pi / 4, np.pi / 4, 0
        n = int(ear.beats - s._began) % 8 if s.drops else int(ear.beats) % 8
        sign = way * (-1 if s.drops % 2 == 0 else 1)
        if ear.beat and n % 4 != 3:  # three beats of spin, a turn and a quarter, then dead still along two posts
            st["goal"] += sign * np.pi * 5 / 6
        fast = 3.0 * f.knob["spin"] * beats
        st["turn"] += np.clip(st["goal"] - st["turn"], -fast, fast)
        scene = s.scene % 3
        first, second = ((0, 0), (1, 1), (0, 1))[scene] if s.drops % 2 else ((2, 2), (0, 3), (3, 3))[scene]
        wide = 0.27 + 0.06 * ear.thump
        for plane, half, tone, glow in ((first, 0.0, c["scarlet"], 0.62), (second, np.pi, c["white"], 0.0)):
            u, w = st["planes"][plane]
            t = st["turn"] + half
            ahead, off = u * np.cos(t) + w * np.sin(t), w * np.cos(t) - u * np.sin(t)
            blade = (np.abs(off) < wide) & (ahead > 0)
            if glow:  # the scarlet side leaves a skirt behind it
                lag = -sign * off
                skirt = (lag > 0) & (ahead > 0) | (lag > 0) & (lag > -ahead * 2.5)
                rgb += c["wine"] * (skirt * np.clip(1.3 - lag / 1.7, 0, 1) * glow * 1.5 * storm * alive)[:, None]
                rgb += c["scarlet"] * (skirt * np.clip(1 - lag / 1.3, 0, 1) * glow * 1.4 * storm * alive)[:, None]
            blade = blade * (alive * storm * (0.85 + 0.35 * h.level))
            rgb *= (1 - np.minimum(1, blade))[:, None]
            rgb += tone * blade[:, None]
        if ear.beat and n % 2 == 1:
            st["heels"].append([HEELS[st["heel"] % 8], 0.0])
            st["heel"] += 1
        rgb *= s.light
    if f.pad["stamp"].pressed:
        st["heels"].append([HEELS[st["heel"] % 8], 0.0])
        st["heel"] += 1
    # Heel marks: black, with one hard scarlet edge
    for m in st["heels"]:
        m[1] += beats
        gap = st["far"][m[0]]
        size = 0.62 * (1 - np.exp(-m[1] / 0.08))
        rgb[gap < size] = 0
        rgb += c["hot"] * ((np.abs(gap - size - 0.03) < 0.05) * np.clip(1.6 - m[1], 0, 1) * alive * s.light)[:, None]
    st["heels"] = [m for m in st["heels"][-3:] if m[1] < 1.7]
    f.light("lock", c["scarlet"], 0.25 + 0.75 * storm)
