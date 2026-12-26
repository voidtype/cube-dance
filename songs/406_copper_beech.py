"""Copper beech leaves in a gale. Flat dark purple blades tumble end over end along the rails, showing a
rosy pink underside each time they flip, and pile up against the one post that is in the way. Every growl
of the bass turns the leaves over. At the drop the heap is kicked and spins up that post in a tight column:
the ground rails feed it, and the top rails throw the leaves back out. Between columns the gale just
blows in long streams, or one enormous leaf turns over through the whole cube. Every kick bursts more leaves
out of the heap and every snare shows all the undersides at once. The second drop has two columns, one on
each front post, turning against each other."""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Posij_Blood EP_03_Purple Foliage", "artist": "", "bpm": 172, "seconds": 291}
SWATCHES = {"leaf": "#6a0fb8", "copper": "#a3123c", "under": "#ff4a7d"}
KNOBS = {"wind": Knob(1.0, 0.2, 2.0), "heap": Knob(1.0, 0, 1.3)}
C = 1.15
MANY = 14  # leaves in the air at most


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    x, y, z = xyz.T
    rng = cube.rng
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    lane = rng.random(len(cube.runs))[run]
    # The litter: every strip is cut into blades of its own, each with a way of lying
    cell = np.floor((x + y + z) / 0.15 + 5 * lane).astype(int) % 64
    lie = rng.random((len(cube.runs), 64))[run, cell].astype(np.float32)
    lanes = [np.flatnonzero((np.abs(y - a) < 0.34) & (np.abs(z - b) < 0.34)) for a in (C, -C) for b in (C, -C)]
    posts = [(C, C), (-C, C), (C, -C), (-C, -C)]  # the front pair first
    falls = [np.flatnonzero((np.abs(x - a) < 0.34) & (np.abs(z - b) < 0.34)) for a, b in posts]
    return {"hero": Hero("stab", 180, 1500), "score": Score(), "xyz": xyz, "y": y, "lane": lane.astype(np.float32), "lie": lie,
            "lanes": lanes, "falls": falls, "posts": posts, "far": [np.hypot(x - a, z - b) for a, b in posts],
            "spinward": [(np.arctan2(z[i] - b, x[i] - a) / (2 * np.pi)).astype(np.float32) for i, (a, b) in zip(falls, posts)],
            "rail": [np.flatnonzero((s * y > 0.95) & (np.hypot(x - a, z - b) > 0.34)) for s in (1, -1) for a, b in posts],
            "at": rng.random(MANY) * 3.6 - 1.8, "way": np.array([0, 2, 1] * MANY)[:MANY], "tilt": rng.random((MANY, 3)) * 6,
            "pace": 0.75 + 0.5 * rng.random(MANY), "heap": 0.15, "over": 0.0, "goal": 0.0, "pink": 0.0, "spin": 0.0,
            "gust": 0.0, "big": 0.0, "sway": 0.0, "snap": 0.0, "bursts": [],
            "long": np.flatnonzero((np.abs(y) > 0.95) & (np.abs(z) > 0.95))}


def paint(c, side, glow):
    """Purple on top, with some copper ones, and pink where the underside shows. ``side`` is 0 to 1."""
    tone = np.where((side < 0.34)[:, None], c["under"], np.where((side > 0.82)[:, None], c["copper"] * 1.2, c["leaf"] * 1.25))
    return tone * glow[:, None]


def blade(s, c, rgb, idx, at, tilt, glow, size=1.0):
    """One flat leaf, long and thin, cut by the strips it passes over."""
    a, b = tilt[0], tilt[1]
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    p = s["xyz"][idx] - np.asarray(at, np.float32)
    along = p @ np.array([ca, sa * cb, sa * sb], np.float32)
    flat = p @ np.array([-sa, ca * cb, ca * sb], np.float32)
    wide = p @ np.array([0, -sb, cb], np.float32)
    on = np.square(along / (0.50 * size)) + np.square(flat / (0.15 * size)) + np.square(wide / (0.34 * size)) < 1
    # Which face we see depends on how far it has rolled, and it goes over hard, not in a blend
    under = np.sin(a + 0.6 * b) > 0.25
    rgb[idx[on]] = (c["under"] if under else c["leaf"] * 1.3) * glow


def column(s, c, rgb, k, way, front, glow, swap):
    """A tight whirl round one post. The ground feeds it and the top throws the leaves out again."""
    i = s["falls"][k]
    y = s["y"][i]
    turn = (way * s["spinward"][k] * 1.0 - 0.80 * y + s["spin"]) % 1.0
    on = (turn < 0.56) & (y < front)
    side = np.where(turn < 0.18 + 0.14 * swap, 0.0, 0.5)
    rgb[i] += paint(c, side, on * glow * 1.6)
    for level, flow in ((0, 1), (1, -1)):
        j = s["rail"][4 * level + k]
        far = s["far"][k][j]
        reach = far < (0.3 + 3.6 * np.clip(front - 1.2, 0, 1) if level == 0 else 9.0)
        turn = (far * 0.95 - flow * s["spin"] * 0.8 + s["lane"][j] * 0.5) % 1.0
        on = reach * (turn < 0.42) * np.clip(1.35 - 0.28 * far, 0.2, 1)
        rgb[j] += paint(c, np.where(turn < 0.12 + 0.10 * swap, 0.0, 0.5 + 0.5 * (s["lane"][j] > 0.7)), on * glow * (1.4 if level == 0 else 1.1))


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear, dt = m.ear, f.dt
    beats = dt / m.span * (0 if f.freeze else 1)
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        s.update(heap=0.15, gust=0.0, pink=0.0, big=0.0)
        s["bursts"].clear()
    down = m.storm > 0.45 and m.drops > 0
    act = (m.scene + (3 if m.drops >= 2 else 0)) % 4 if down else -1
    intro = f.track is not None and f.track.phrase is not None and f.track.phrase.kind == "intro"
    loud = m.drive > 0.6 and (down or not intro)  # an intro only has a few leaves, however loud its drums are
    gale = act == 1 or not down and loud
    y = s["y"]

    # --- each growl turns the leaves over ---------------------------------------------------
    if h.note:
        s["goal"] += 0.5
        s["pink"] = 1.0
    s["over"] += (s["goal"] - s["over"]) * (1 - np.exp(-beats / 0.35))
    s["pink"] *= np.exp(-beats / 0.9)
    s["gust"] = 1.0 if ear.kick else s["gust"] * np.exp(-beats / 0.6)
    s["snap"] = 1.0 if ear.snap and loud else s["snap"] * np.exp(-beats / 0.8)
    s["spin"] += beats * way * f.knob["wind"] * (0.26 + 0.5 * s["gust"] * m.drive)
    s["sway"] += beats * 0.4

    # --- the heap against the post -------------------------------------------------------------
    if down:
        s["heap"] *= np.exp(-beats / (0.7 if act in (0, 3) else 3.0))
    else:
        s["heap"] = min(1.0, s["heap"] + beats * (0.004 + 0.004 * m.drive))
    if s["heap"] > 0.03:
        far = s["far"][0]
        puff = 0.10 * s["gust"] * m.drive
        near = np.flatnonzero(far < 1.7)
        top = -1.35 + (1.95 + puff) * s["heap"] - (1.15 - 0.4 * s["heap"]) * np.maximum(far[near] - 0.25, 0)
        on = (y[near] < top) & (s["lie"][near] > 0.30)
        side = (s["lie"][near] * 3.7 + s["over"] * 0.30 + 0.35) % 1.0
        glow = on * alive * f.knob["heap"] * (0.30 + 0.35 * h.level + 0.35 * s["gust"] * m.drive)
        rgb[near] += paint(c, side, glow)

    # --- the columns --------------------------------------------------------------------------------
    if down:
        front = -1.3 + 2.9 * min(1.0, 0.25 + m.since / 1.5) if m.since < 16 else 1.6
        glow = (0.55 + 0.30 * h.level + 0.25 * s["gust"] + 0.5 * max(0.0, 1 - m.since / 16)) * alive
        swap = max(0.5 * s["pink"], 2.4 * s["snap"])
        if act != 2:
            column(s, c, rgb, 0, way, front, glow, swap)
        if m.drops >= 2 and act != 1 or act in (2, 3) or m.since < 16:
            column(s, c, rgb, 1, -way, front, glow, swap)
    if m.since < 2.5 and m.drops:  # the kick: blades burst out from the foot of the post
        i = np.flatnonzero(s["lie"] > 0.45)
        p = s["xyz"][i] - np.array([C, -C, C], np.float32)
        off = np.sqrt(np.square(p).sum(axis=1)) - 1.5 * m.since
        rgb[i] += c["under"] * ((np.abs(off) < 0.40) * (1.5 - 0.4 * m.since))[:, None]

    # --- every kick bursts blades out of the foot of a front post -----------------------------------------
    if ear.beat and loud:
        s["bursts"] = s["bursts"][-2:] + [[0.0, C if ear.beats % 2 or not down else -C]]
    for one in s["bursts"]:
        one[0] += beats
        if one[0] < 2:
            p = s["xyz"] - np.array([one[1], -C, C], np.float32)
            i = np.flatnonzero(np.abs(np.sqrt(np.square(p).sum(axis=1)) - 1.7 * one[0]) < 0.24)
            i = i[s["lie"][i] > 0.35]
            rgb[i] += paint(c, (s["lie"][i] * 5.3) % 1.0 * (s["snap"] < 0.4), np.full(len(i), 1.1 - 0.5 * one[0]))

    # --- the gale: streams of leaves along the rails, faster on each kick -----------------------------------
    if gale and loud:
        i = s["long"]
        turn = (s["xyz"][i, 0] * 0.62 - 0.9 * s["spin"] + 0.7 * s["lane"][i]) % 1.0
        side = np.where(turn < 0.10 + 0.30 * s["snap"], 0.0, 0.5 + 0.5 * (s["lane"][i] > 0.6))
        rgb[i] += paint(c, side, (turn < (0.42 if down else 0.26)) * alive * (0.6 + 0.4 * down) * (0.45 + 0.35 * h.level + 0.35 * s["gust"]) * np.where(s["xyz"][i, 2] > 0, 1.0, 0.6))

    # --- one enormous leaf, turning over through the whole cube ------------------------------------------
    s["big"] += ((act == 2) - s["big"]) * (1 - np.exp(-beats / 1.5))
    if s["big"] > 0.03:
        a = np.pi * s["over"] * 0.5 + 0.25 * s["sway"]
        b = 0.55 * np.sin(0.21 * s["sway"]) + 0.4
        n = np.array([np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)], np.float32)
        t = np.array([np.cos(a) * np.cos(b), -np.sin(a), np.cos(a) * np.sin(b)], np.float32)
        d = s["xyz"] @ n
        on = np.flatnonzero(np.abs(d) < 0.30 + 0.16 * s["gust"])
        ribs = ((s["xyz"][on] @ t) * 2.2 + 0.25 * s["sway"]) % 1.0 > 0.16  # dark veins across it
        glow = ribs * s["big"] * alive * (0.60 + 0.30 * h.level + 0.25 * s["gust"])
        rgb[on] += paint(c, np.where(d[on] < 0.25 * s["snap"], 0.0, 0.5), glow)

    # --- loose leaves: a few falling in a quiet part, many in the gale --------------------------------------
    calm = 1 - m.drive if not down else 0.0
    count = MANY if gale else 3 if down and act != 2 else 0 if down else 4 + 2 * loud
    speed = (0.62 + 0.75 * s["gust"]) if gale else 0.30 + 0.25 * m.drive + 0.15 * s["gust"]
    loose = []
    for i in range(count):
        dropping = i % 2 == 0 and calm > 0.5
        s["at"][i] += beats * way * f.knob["wind"] * s["pace"][i] * (0.13 if dropping else speed)
        s["tilt"][i] += beats * way * np.array([0.9, 0.5, 0]) * s["pace"][i] * (0.45 if dropping else 0.6 + 2 * speed)
        if abs(s["at"][i]) > 1.85:
            s["at"][i] = -1.8 * way
            s["way"][i] = (0, 2, 0, 2, 1, 3)[f.cube.rng.integers(0, 6)]  # mostly along the front
            s["heap"] = s["heap"] if down else min(1.0, s["heap"] + 0.012)
        u, k = s["at"][i], int(s["way"][i])
        swing = 0.13 * np.sin(2.4 * u + i)
        roll = s["tilt"][i, :2] + np.array([np.pi * s["over"] * (1 if gale or down else 0.5), 0])
        if dropping:  # rocking from side to side down a post
            a, b = s["posts"][k % 2]
            loose.append((s["falls"][k % 2], (a + swing, -u, b - swing), roll))
        else:
            loose.append((s["lanes"][k], (u, (C if k < 2 else -C) + swing, C if k % 2 == 0 else -C), roll))
    for idx, at, roll in loose:
        blade(s, c, rgb, idx, at, roll, alive * (0.75 + 0.35 * h.level), 1.0 if not gale else 1.12)
    rgb *= (0.12 + 0.88 * m.light if m.light < 1 else 1.0) * m.hero_light
