"""An ant empire in a pantry. Two columns of rust-red ants march out of opposite floor corners, each
one with a white sugar crumb in front of it, along the front floor and up both front posts. Every
crumb that arrives becomes a block in a square fortress on the roof, battlements first.

The bass is the soldiers: each note shoves the columns on and swells the ants to giants. At the drop
boiling water is poured from the roof. Each kick tips another cauldron, a hard blue line that falls
down the frame and scatters the ants, and each snare snaps them back into rank and lays a block.
Scenes change who pours: the whole wall, then left and right cauldrons in turn, then the ants
answer and swarm every edge upwards while the water only comes once a bar."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Empire", "artist": "Spor/James Hadouken", "bpm": 171, "seconds": 264}
SWATCHES = {"rust": "#e0300a", "ember": "#ff7a1c", "sugar": "#fff3dc", "water": "#0a7dff", "boil": "#b4f2ff"}
CELLS = 3  # ants to an edge
BLOCKS = 7  # sugar blocks to a side of the fortress


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    # How far along its march each light is, in edges. One column a side, so both front posts are climbed.
    walk = np.full(cube.n, -1.0, np.float32)
    for legs in (((1, 5), (5, 7)), ((4, 0), (0, 1), (1, 3)), ((4, 6),), ((0, 2),), ((5, 4),)):
        for i, (a, b) in enumerate(legs):
            idx, along = cube.route(a, b)
            free = walk[idx] < 0
            walk[idx[free]] = along[free] + i
    here = np.flatnonzero((walk >= 0) & (y < 0.98))
    post = np.abs(y) < 0.98
    outer = np.where(post, np.abs(x), np.abs(y)) > 1.14
    roof = np.flatnonzero(y > 0.95)
    rx, ry, rz = x[roof], y[roof], z[roof]
    # The fortress is laid from the two front corners, where the crumbs arrive, to the middle, then back
    side = np.abs(rx) > 0.95
    front = rz > 0.95
    back = rz < -0.95
    step = lambda v: np.clip(((v + 1.35) / 2.7 * BLOCKS).astype(int), 0, BLOCKS - 1)
    ix, iz = step(rx), step(rz)
    from_side = np.minimum(ix, BLOCKS - 1 - ix)
    order = np.where(front, 2 * from_side + (rx > 0), np.where(back, 28 + 2 * from_side, 10 + 2 * (BLOCKS - 1 - iz) + (rx > 0)))
    which = np.where(front | back, ix, iz)
    cell = np.where(front | back, rx, rz) * BLOCKS / 2.7 + BLOCKS / 2
    brick = (np.abs(cell % 1 - 0.5) < 0.40) & ((which % 2 == 0) | (ry < 1.15))  # every other one is lower
    brick &= front | (np.abs(rz) < 0.98) & (ry > 1.2) & (np.abs(rx) > 1.15)  # behind the front wall, one course
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "x": x, "y": y, "z": z,
            "here": here, "walk": walk[here], "outer": outer[here], "far": np.where(z[here] > 0.9, 1.0, 0.55).astype(np.float32),
            "main": (z[here] > 0.9) | (x[here] < -0.9) & (y[here] < -0.9), "roof": roof, "order": order, "brick": brick, "rdim": np.where(front, 1.0, 0.6).astype(np.float32),
            "rand": cube.rng.uniform(-1, 1, 256).astype(np.float32), "depth": np.where(z > 0.9, 1.0, 0.6).astype(np.float32),
            "goal": 0.0, "gone": 0.0, "reach": 0.3, "built": 2.0, "panic": 0.0, "stamp": 0.0, "laid": 0.0,
            "pours": [], "n": 0, "wait": 0.0, "since": 99.0, "falls": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, span = s.ear, s.span
    beats = f.dt / span
    if f.discontinuity:
        st["pours"].clear()
        st.update(reach=0.3, built=2.0, panic=0.0, since=99.0)
    alive = min(1.0, 3 * f.energy)
    drive = s.drive
    ease = lambda to, now, slow: now + (to - now) * (1 - np.exp(-beats / slow))

    # A drop is a drop whatever the deck calls it
    st["since"] += beats
    land = s.drop or (ear.drop and st["since"] > 24 and s.since > 24)
    if land:
        st["since"], st["wait"], st["panic"] = 0.0, 3.0, 1.6
        st["falls"] += 1
        st["built"] = 6.0
        st["pours"] = [[0.0, 0, True]]
    scene = int(st["since"] // 32) % 3 if st["since"] < 900 else 0
    swarm = drive > 0.5 and scene == 2

    # --- the columns ------------------------------------------------------------
    if ear.beat:
        st["goal"] += 1.0
        st["built"] += 1.0 if drive > 0.5 else 0.5
    if h.note:
        st["goal"] += 0.5
    if st["built"] > 46:
        st["built"] = 8.0
    st["goal"] += beats * 0.35 * (1 - drive)
    st["gone"] = ease(st["goal"], st["gone"], 0.16)
    st["reach"] = min(4.0, st["reach"] + beats / 11 * (1 + 3 * (drive > 0.6)))
    st["wait"] -= beats
    if ear.snap:
        st["stamp"], st["laid"] = 1.0, 1.0
        st["panic"] *= 0.25
        st["built"] += 1
    st["stamp"] *= np.exp(-beats / 0.45)
    st["laid"] *= np.exp(-beats / 0.7)
    st["panic"] = ease(0.0, st["panic"], 0.9)

    walk = st["walk"]
    size = 0.13 + 0.15 * h.level * drive + 0.07 * st["stamp"]
    where = walk * CELLS - np.where(st["outer"] | (drive > 0.5), st["gone"], -0.5 * st["gone"] + 0.5)
    ant = np.floor(where).astype(int)
    off = where - ant - 0.40 - st["rand"][ant % 256] * min(1.0, st["panic"]) * 0.75
    body = np.abs(off) < size
    crumb = (np.abs(off - size - 0.12) < 0.08) & (st["outer"] | (drive > 0.5))
    waist = np.abs(off - 0.3 * size) > 0.022  # a dark waist, so it isn't just a dash
    out = walk < st["reach"]
    many = np.where(st["main"], 1.0, 1.0 * (drive > 0.5 and scene == 2)) * st["far"] * out
    lane = np.where(st["outer"], 1.0, 0.25 + 0.75 * drive)
    power = 0.55 + 0.45 * max(h.level * drive, st["stamp"])
    red = body * waist * many * lane * power
    hot = 0.6 * h.level * drive * (h.pitch if h.pitch < 1 else 1)
    ants = (c["rust"] * (1 - hot) + c["ember"] * hot)[None] * red[:, None]
    ants += c["sugar"][None] * (crumb * many * (0.65 + 0.35 * st["stamp"]))[:, None]

    # --- the fortress ------------------------------------------------------------
    laid = np.clip(st["built"] - st["order"], 0, 1)
    fresh = np.clip(1 - np.abs(st["built"] - st["order"] - 1) / 2.5, 0, 1)
    wall = laid * st["brick"] * st["rdim"] * (0.34 + 0.22 * drive + 0.35 * st["laid"] * drive + 0.5 * fresh)
    fort = c["sugar"][None] * wall[:, None]
    fort[:, 1:] *= np.array([0.86, 0.62], np.float32) + np.array([0.14, 0.38], np.float32) * min(1.0, 0.4 + st["laid"])

    # --- boiling water -----------------------------------------------------------
    gap = 3.2 if swarm else 0.9
    if ear.kick and drive > 0.5 and st["wait"] < 0:
        st["pours"] = st["pours"][-3:] + [[0.0, st["n"] % 2 if scene == 1 else 0, False]]
        st["n"] += 1
        st["wait"], st["panic"] = gap, 1.0
    y, x = st["y"], st["x"]
    hit = np.zeros(len(y), np.float32)
    wet = np.zeros(len(y), np.float32)
    bubbles = ((st["at"].grain + 0.9 * f.t) % 1.0) < 0.30
    for p in st["pours"]:
        p[0] += beats
        big = p[2]
        fall = 1.4 - 2.9 * (p[0] / (3.0 if big else 1.7)) ** 1.25
        over = y - fall
        if scene == 1 and not big:  # one cauldron on each side, tipped inwards
            over = over + 0.35 * (x if p[1] else -x)
            mine = (x > 0) == bool(p[1])
        else:
            over = over + 0.10 * np.sin(4 * x + 3 * p[0])
            mine = True
        fade = np.exp(-p[0] / (3.0 if big else 1.4))
        edge = (np.abs(over) < (0.24 if big else 0.15)) * mine
        tail = (over > 0) * np.clip(1.15 - over / (2.0 if big else 1.2), 0, 1) * mine
        np.maximum(hit, edge * (1.0 if big else 0.95), out=hit)
        np.maximum(wet, tail * fade, out=wet)
    st["pours"] = [p for p in st["pours"] if p[0] < (4.5 if p[2] else 2.6)]

    # --- put together: water covers, sugar and ants stay on top -----------------------
    depth = st["depth"]
    rgb += c["water"][None] * (wet * (0.55 + 0.45 * bubbles) * (st["z"] > 0.9))[:, None]
    rgb[st["roof"]] = rgb[st["roof"]] + fort * (1 - 0.8 * np.clip(2 * wet[st["roof"]], 0, 1))[:, None]
    rgb[st["here"]] = rgb[st["here"]] * np.where(red + crumb > 0, 0.1, 1.0)[:, None] + ants * (1 - 0.9 * np.clip(2.2 * (wet + hit)[st["here"]], 0, 1))[:, None]
    rgb += c["boil"][None] * (hit * depth)[:, None]
    rgb *= alive * s.light
