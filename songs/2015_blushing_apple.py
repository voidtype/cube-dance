"""An apple blushing over ten slow minutes. One big green globe hangs in the cube: you only see it
where the frame cuts it, so the middles of the rails glow and the corners stay black, and only the
side the sun can reach is lit. Every breath of the sax sends a hot ring out from the sunny spot and
pushes the red a little further. Three leaves lie across the skin and cast hard shadows. The kick
bounces the whole globe.
At the drop the leaves fall off, the apple rolls right round, and the pale patches they left turn out
to be two eyes on the top corners and a grin along the bottom rail. The face looks round the four
sides, chews and winks. After that it gets eaten: a bite every four beats, dark with a cream rim.
From the second drop on there is a face on the back as well, and it rolls the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, turned

API = 1
SONG = {"title": "549845_Man_With_The_Red_Face_Original_Club_Mix", "artist": "", "bpm": 127.0, "seconds": 635}
SWATCHES = {"green": "#4fc414", "red": "#f01010", "hot": "#ff7a1a", "pale": "#ffd670", "leaf": "#0f8f3a"}

SUN = np.array([0.62, 0.48, 0.62], np.float32)
LEAVES = ((0.9, 0.95, 0.25, 0.5), (0.1, 0.35, 1.0, -0.6), (1.0, -0.35, 0.5, 0.9))   # where, and which way they lie
BITES = ((1, 1, 0), (0, -1, 1), (-1, 0, 1), (1, 0, -1), (0, 1, -1), (1, -1, 0), (-1, 1, 0), (0, -1, -1))


def setup(cube):
    p = cube.xyz.astype(np.float32)
    far = np.linalg.norm(p, axis=1)
    n = p / far[:, None]
    leaves = []
    for x, y, z, lie in LEAVES:
        c = np.array([x, y, z], np.float32)
        c /= np.linalg.norm(c)
        side = np.cross(c, [0, 1, 0])
        side /= np.linalg.norm(side)
        up = np.cross(side, c)
        long, wide = side * np.cos(lie) + up * np.sin(lie), up * np.cos(lie) - side * np.sin(lie)
        leaves.append((c, long.astype(np.float32), wide.astype(np.float32)))
    bites = [np.array(b, np.float32) * 1.25 for b in BITES]
    return {"hero": Hero("lead", 300, 1400), "score": Score(), "p": p, "n": n, "sun": n @ (SUN / np.linalg.norm(SUN)),
            "leaves": leaves, "bites": [np.linalg.norm(p - b, axis=1) for b in bites],
            "streak": 0.62 + 0.38 * (np.sin(np.arctan2(n[:, 2], n[:, 0]) * 34 + 3 * cube.rng.random(cube.n)) > -0.2),
            "ripe": 0.0, "rings": [], "kick": 0.0, "sax": 0.0, "clock": 0.0, "t": 0.0, "yaw": 0.0, "to": 0.0}


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def render(f, rgb):
    st, c, dt, p = f.state, f.colour, f.dt, f.state["p"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(rings=[], ripe=0.0, clock=0.0, yaw=0.0, to=0.0)
    alive = min(1.0, 4 * f.energy)
    st["t"] += beats
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.4 * (round(st["clock"]) - st["clock"])
        st["kick"] = 1.0
    st["kick"] *= np.exp(-beats / 0.3)
    if s.drop:
        st.update(clock=0.0, yaw=0.0, to=0.0)
    st["sax"] = max(h.level if h.on else 0.0, st["sax"] * np.exp(-beats / 0.5))
    if h.note:
        st["ripe"] = min(1.0, st["ripe"] + 0.0011)
        st["rings"] = st["rings"][-5:] + [[0.0, h.pitch]]
    for r in st["rings"]:
        r[0] += beats
    st["rings"] = [r for r in st["rings"] if r[0] < 2.2]
    t, drops, sax = st["clock"], s.drops, st["sax"]
    calm = np.clip((s.calm - 2) / 6, 0, 1)
    dropped = drops > 0 and (s.storm > 0.5 or s.since < 24)
    act = s.scene % 4 if dropped else -1           # 0 the face, 1 eaten, 2 blushing again, 3 the face, rolling
    faces, eaten = act in (0, 3), act == 1

    # The globe. It bounces on the kick and swells with the sax.
    hop = 0.16 * st["kick"] * s.drive
    q = p - np.array([0, hop, 0], np.float32)
    far = np.sqrt(np.einsum("ij,ij->i", q, q))
    size = (1.70 + 0.10 * sax + 0.05 * np.sin(st["t"] * 0.39)) * (1 + 0.04 * (f.size - 1))
    globe = np.clip((size - far) / 0.03 + 0.5, 0, 1)
    sun, streak = st["sun"], st["streak"]

    if not faces and not eaten:
        lit = np.clip((sun + 0.12) / 0.05, 0, 1)                    # the shaded side is black
        edge = 0.97 - 0.95 * max(st["ripe"], 0.55 * (drops > 0)) - 0.10 * sax
        red = np.clip((sun - edge) / 0.04, 0, 1) * lit
        line = np.exp(-np.square((sun - edge) / 0.035)) * lit       # where the blush has got to
        shade = np.ones(len(p), np.float32)
        rim = np.zeros(len(p), np.float32)
        for i, (at, long, wide) in enumerate(st["leaves"]):
            sway = 0.10 * np.sin(st["t"] * np.pi / 8 + 2 * i)
            u, v = st["n"] @ long, st["n"] @ wide + sway
            leaf = np.abs(v) / np.maximum(0.24 * (1 - np.square(u / 0.62)), 1e-3)
            on = (st["n"] @ at > 0) & (np.abs(u) < 0.62)
            shade[on & (leaf < 1)] = 0.0
            rim += on * ((leaf < 1.25) & (leaf > 0.9) | (np.abs(v) < 0.025) & (leaf < 1))
        green = (0.46 - 0.32 * calm) * lit * (1 - red) * streak
        body = c["green"] * (green * shade)[:, None] + c["red"] * (red * shade * (0.42 + 0.35 * sax) * streak)[:, None]
        hot = 0.5 * line * shade * (0.4 + sax)
        for age, pitch in st["rings"]:                              # each note runs out from the sunny spot
            where = 1.0 - age * (0.75 + 0.35 * pitch)
            if where > edge - 0.12:
                hot += np.clip(1.5 - np.abs(sun - where) / 0.035, 0, 1) * np.exp(-age / 1.1) * 1.1 * (0.35 + 0.65 * shade)
        body += c["hot"] * np.minimum(hot, 1.3)[:, None]
        body += c["leaf"] * (np.minimum(rim, 1) * lit * 0.5)[:, None]
        rgb += body * (globe * alive)[:, None]

    elif faces:
        way = 1 if drops % 2 else -1
        if act == 0 and t < 4 and s.scene == 0:                     # right round, face over the top
            spin = turned(p, 0.0, way * 2 * np.pi * (1 - ease(t / 4)), 0.0)
        else:
            if ear.beat and ear.beats % 4 == 0:
                st["to"] += way * np.pi / 2
            st["yaw"] += (st["to"] - st["yaw"]) * (1 - np.exp(-beats / 0.35))
            tilt = 0.16 * np.sin(np.pi * t / 2)
            spin = turned(p, st["yaw"], 2 * np.pi * ease((t % 16 - 12) / 4) * (act == 3), tilt)
        z = spin[:, 2]
        front = np.abs(z) if drops >= 2 else z
        m = np.maximum(np.abs(spin).max(axis=1), 1e-3)
        on = front > 0.45 * m
        d = np.maximum(front, 1e-3)
        u, v = spin[:, 0] / d, spin[:, 1] / d
        wink = np.clip(3 * abs((t % 8) - 7.4) - 0.6, 0.12, 1)        # the left eye shuts for a moment
        left = np.hypot(u + 0.86, (v - 0.84) / wink)
        right = np.hypot(u - 0.86, v - 0.84)
        look = 0.10 * np.sin(np.pi * t / 4)
        eyes = on & ((left < 0.34) | (right < 0.34))
        pupil = (np.hypot(u + 0.86 - look, v - 0.82) < 0.12) | (np.hypot(u - 0.86 - look, v - 0.82) < 0.12)
        chew = 0.15 + 0.12 * st["kick"] + 0.10 * sax
        grin = on & (np.abs(v - (-0.98 + 0.62 * u * u)) < chew) & (np.abs(u) < 1.12) & (v < -0.2)
        gap = grin & (np.abs(u * 4 % 1 - 0.5) > 0.44)                # teeth
        pale = (eyes & ~pupil | grin & ~gap)
        skin = globe * np.clip((sun + 0.05) / 0.05, 0, 1) * streak * (0.30 + 0.35 * st["kick"] + 0.2 * sax) * ~(eyes | grin)
        rgb += c["red"] * (skin * alive)[:, None]
        rgb += c["pale"] * (pale * alive * (0.95 + 0.25 * st["kick"]))[:, None]

    else:                                                           # eaten, a bite every four beats
        got = t % 32
        flesh, gone = np.zeros(len(p), np.float32), np.zeros(len(p), bool)
        for k, near in enumerate(st["bites"]):
            age = got - 4 * k
            if age < 0:
                break
            r = 0.78 * min(1.0, age * 5 + 0.2)
            gone |= near < r
            flesh = np.maximum(flesh, (np.abs(near - r - 0.05) < 0.055 + 0.07 * np.exp(-age)) * (0.70 + 0.60 * np.exp(-age / 1.5)))
        turn = np.clip((np.cos(np.arctan2(p[:, 2], p[:, 0]) - st["t"] * np.pi / 8) + 0.75) / 0.1, 0.15, 1)
        skin = globe * ~gone * streak * turn * (0.40 + 0.30 * st["kick"] + 0.25 * sax)
        big = far < size + 0.25
        rgb += c["red"] * (skin * alive * (flesh < 0.1))[:, None] + c["pale"] * (flesh * big * alive)[:, None]

    # The leaves that came off, tumbling to the floor and out of sight
    if s.since < 3:
        for i, (at, long, wide) in enumerate(st["leaves"]):
            there = at * 1.6 + np.array([0, 0.3 - 0.55 * s.since**2, 0], np.float32)
            d = p - there
            spin = s.since * 2.5 + i
            a = d @ (long * np.cos(spin) + wide * np.sin(spin)).astype(np.float32)
            gapv = np.einsum("ij,ij->i", d, d)
            on = (gapv < 0.30) & (gapv - a * a < 0.10)
            rgb[on] = c["leaf"] * 1.2
    rgb *= min(s.light, s.hero_light)
