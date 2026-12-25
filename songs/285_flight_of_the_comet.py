"""A comet falls round a sun that burns in one corner of the cube, and every pass comes closer.

It has two tails, like a real one. The long orange dust tail lies along the edges it has flown,
and every lead note drops a white-hot knot in it. The icy gas front is a flat sheet
through the head, always square to the sun, so as the head whips round, the sheet swings across
the frame, and each kick blows another sheet off it, away from the sun.
Four passes make a visit: one that turns back at the far corner, a loop, a tilted hexagon round
the sun, then straight through it. The head creeps when it's far out and races when it's close.
Intro: only a head and a short tail in the dark. Breakdown: far from the sun, a slow head
and the thin plane of its orbit turning. First drop: it hits the sun, a shell bursts from
that corner and the comet races round the hexagon. Second drop: the comet has broken up. A string
of pieces hits corner after corner, and each hit opens a ring.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin, slab, turned

API = 1
SONG = {"title": "Flight of the Comet", "artist": "Art of Tones, Chatobaron", "bpm": 161.26, "seconds": 240}
SWATCHES = {"head": "#fff2d8", "dust": "#ff7a10", "ember": "#c41a00", "ice": "#38b8ff", "sun": "#ff2a08"}
SUNS = (6, 3, 5, 0, 7, 2, 4, 1)
TURNS = ((4, 2, 1), (1, 2, 4), (2, 1, 4), (4, 1, 2))


def path(kind, sun, turn):
    """The corners flown past. Kinds 0 to 3 come closer and closer to the sun."""
    a, b, c = TURNS[turn % 4]
    far = sun ^ 7
    return {0: [far ^ a, far, far ^ b],
            1: [far, far ^ a, far ^ a ^ b, far ^ b, far],
            2: [far ^ a, far ^ a ^ b, far ^ b, far ^ b ^ c, far ^ c, far ^ c ^ a, far ^ a],
            3: [far, far ^ a, far ^ a ^ b, sun, sun ^ a, sun ^ a ^ b, far]}[kind]


def setup(cube):
    corner = np.stack([np.linalg.norm(cube.xyz - v, axis=1) for v in cube.corner_xyz]).astype(np.float32)
    return {"corner": corner, "hero": Hero("lead", 290, 850), "score": Score(), "at": Place(cube),
            "age": np.full(cube.n, 99.0, np.float32), "knot": np.zeros(cube.n, np.float32),
            "k": 0, "s": 0.0, "path": path(0, SUNS[0], 0), "sun": SUNS[0], "act": "far",
            "aim": np.array([0.0, 1.0, 0.0]), "flare": 0.0, "thump": 0.0, "rings": [], "pulse": 9.0,
            "swing": 0.0, "burst": 99.0, "from": SUNS[0], "sunny": 0.0, "ion": 0.0}


def restart(st, act, k):
    st["act"], st["k"], st["s"] = act, k, 0.0
    st["sun"] = SUNS[(k // 4) % 8]
    st["path"] = path(k % 4, st["sun"], k // 4 + k)


def render(f, rgb):
    st, c, cube = f.state, f.colour, f.cube
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["age"][:], st["knot"][:], st["burst"] = 99.0, 0.0, 99.0
        st["rings"].clear()
        restart(st, "far", 0)
    alive = min(1.0, 4 * f.energy)
    broken = s.storm > 0.6 and s.drops >= 2 and s.drops % 2 == 0
    racing = s.storm > 0.6 and s.drops > 0
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.4)
    st["flare"] = 1.0 if h.note else st["flare"] * np.exp(-beats / 0.5)
    st["pulse"] = 0.0 if ear.beat else st["pulse"] + beats
    st["age"] += beats
    st["knot"] *= np.exp(-beats / 2.2)

    # --- the flight ---------------------------------------------------------------
    if s.drop:
        st["burst"], st["from"] = 0.0, st["sun"]
        st["age"][:] = 99.0
        restart(st, "race", st["k"] // 4 * 4 + 2)
    pieces = 5 if broken else 1
    gap = 0.75
    way = st["path"]
    leg = int(np.clip(st["s"], 0, len(way) - 1.001))
    part = min(st["s"] - leg, 1.0)
    head = cube.corner_xyz[way[leg]] * (1 - part) + cube.corner_xyz[way[leg + 1]] * part
    star = cube.corner_xyz[st["sun"]]
    dist = float(np.linalg.norm(head - star)) / 2.6
    pace = (0.20 + 0.50 / (dist + 0.45)) * (1.55 if racing else 1.0) * (0.55 + 0.45 * s.drive)
    step = min(0.6, pace * beats) * (0 if f.freeze else 1) * (alive > 0.05)
    for i in range(pieces):
        a = st["s"] - i * gap
        if racing:  # the loop is closed, so the pieces follow each other round it
            a %= len(way) - 1
        b = a + step
        for n in range(max(0, int(np.floor(a - 0.06))), min(len(way) - 1, int(np.floor(b)) + 1)):
            idx, along = cube.route(way[n], way[n + 1])
            hit = idx[(along + n > a - 0.05) & (along + n <= b)]
            st["age"][hit] = 0.0
            if h.note or st["flare"] > 0.75:
                st["knot"][hit] = 1.0
        if broken and int(np.floor(b)) > int(np.floor(a)) and 0 < int(np.floor(b)) < len(way):
            st["rings"] = st["rings"][-3:] + [[0.0, way[int(np.floor(b))]]]
    st["s"] += step
    if st["s"] >= len(way) - 1 + (pieces - 1) * gap * (not racing):
        if racing:  # round and round, turning the loop over every eight bars
            over = st["s"] - (len(way) - 1)
            kind = 2 if s.scene % 2 == 0 else 3
            st["path"] = path(kind, st["sun"], s.scene // 2 + s.drops)
            st["s"] = over
        else:
            restart(st, "far", st["k"] + 1)

    # --- the sun, one hard ball in a corner that each kick swells ---------------------
    known = s.drops > 0 or st["k"] >= 2
    st["sunny"] += (known * alive * (0.25 + 0.75 * s.drive) - st["sunny"]) * (1 - np.exp(-beats / 2))
    near = st["corner"][st["sun"]]
    size = 0.20 + 0.09 * (st["k"] % 4) + 0.16 * st["thump"] * s.drive + 0.12 * racing
    rgb += c["sun"] * (inside(near - size) * st["sunny"] * (0.45 + 0.4 * st["thump"]))[:, None]
    rgb += c["dust"] * (skin(near - size, 0.05) * st["sunny"] * 0.8)[:, None]

    # --- the gas front: a sheet through the head, square to the sun ---------------------
    to = head - star
    to = to / max(np.linalg.norm(to), 0.25)
    st["aim"] = st["aim"] + (to - st["aim"]) * (1 - np.exp(-beats / 0.5))
    aim = st["aim"] / max(np.linalg.norm(st["aim"]), 1e-3)
    down = ((cube.xyz - head) @ aim).astype(np.float32)
    st["ion"] += (known * alive * (0.35 + 0.65 * s.drive) - st["ion"]) * (1 - np.exp(-beats / 2))
    blown = inside(np.abs(down - 2.4 * st["pulse"]) - 0.09) * max(0.0, 1 - 0.7 * st["pulse"])
    front = inside(np.abs(down) - (0.05 + 0.04 * racing))
    rgb += c["ice"] * (np.maximum(front * 0.75, blown) * st["ion"] * (0.9 + 0.3 * racing))[:, None]

    # --- far out: the plane of the orbit, thin and slowly turning -----------------------
    calm = (1 - s.drive) * alive * min(1.0, s.calm / 6)
    st["swing"] += beats * 0.05
    if calm > 0.01:
        plane = turned(cube.xyz, st["swing"], 0.65 + 0.3 * np.sin(st["swing"] * 0.7))
        rgb += c["ice"] * (inside(slab(plane, 0.045)) * calm * 0.7)[:, None]
    stars = (g.grain > 0.990) * np.square(np.sin(np.pi * (g.grain * 900 + st["swing"] * 2)))
    rgb += c["ice"] * (stars * alive * (0.35 + 0.4 * calm) * (1 - s.storm))[:, None]

    # --- the hits ----------------------------------------------------------------------
    st["burst"] += beats
    if st["burst"] < 6:
        d = st["corner"][st["from"]] - 0.45 - 0.95 * st["burst"]
        rgb *= np.where(d > 0, 0.15, 1.0)[:, None]  # dark until the shell gets there
        rgb += c["dust"] * inside(np.abs(d + 0.35) - 0.35)[:, None]
        rgb += c["head"] * (skin(d, 0.07) * 1.2)[:, None]
    for ring in st["rings"]:
        ring[0] += beats
        d = st["corner"][ring[1]] - 0.9 * ring[0]
        rgb += c["ice"] * (inside(np.abs(d) - 0.09) * np.clip(1.3 - ring[0] / 1.8, 0, 1))[:, None]
    st["rings"] = [r for r in st["rings"] if r[0] < 2.4]
    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- the comet: dust tail, knots, head -----------------------------------------------
    age = st["age"]
    long = 1.1 if broken else 3.6 if racing else 2.0 + 1.0 * min(3, st["k"])
    old = np.clip(age / long, 0, 1)
    tail = np.where(age < long, (1 - old) ** 0.8, 0)
    warm = np.clip(1.25 - 1.5 * old, 0, 1)[:, None]
    show = alive * s.hero_light
    rgb += (c["ember"] * (1 - warm) + c["dust"] * warm) * (tail * show * 1.1)[:, None]
    rgb += c["head"] * (st["knot"] * (age < 6) * show * 0.9)[:, None]
    # The head is a hard ball, bigger as it nears the sun and on every note
    for i in range(pieces):
        a = st["s"] - i * gap
        way = st["path"]
        if racing:
            a %= len(way) - 1
        if not 0 <= a <= len(way) - 1:
            continue
        n = min(int(a), len(way) - 2)
        at = cube.corner_xyz[way[n]] * (n + 1 - a) + cube.corner_xyz[way[n + 1]] * (a - n)
        r = (0.13 + 0.05 / (dist + 0.4) + 0.14 * st["flare"]) * f.size * (0.8 if broken else 1)
        idx, _ = cube.route(way[n], way[n + 1])  # only this edge and its corners are close enough
        rgb[idx] += c["head"] * (inside(np.linalg.norm(cube.xyz[idx] - at, axis=1) - r) * show * 1.5)[:, None]
