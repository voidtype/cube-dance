"""Two roads diverge in a yellow wood. One is worn smooth: a solid gold line. The other is hardly
trodden: a violet row of footprints. Both leave the same corner and never touch again until a drop.

The hero is the lead. Low notes belong to the gold path and high ones to the violet. Each note
flares that traveller's head, hurries it on, and leaves a mark on the frame that fades slowly.
On the way they pass through six scenes: the fork; wandering apart; stepping as mirror images in
opposite corners; the border (a thin sheet always halfway between them, tilting as they move);
calling out to each other, where each voice is a bubble that breaks on that border; and the near
miss, where both come down one edge, stop a hand apart and turn back.

Before a drop only the two heads are left, creeping toward one black corner. First drop: they
crash there, a rose bubble bursts out, and they race opposite ways round the cube to crash in
the far corner, over and over. Second drop: they never part again. One gold and violet rope lands
already thrown round half the frame, reels itself in, and then runs the whole cube.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, TAU, skin

API = 1
SONG = {"title": "Project 4 (Two Paths)", "artist": "Evan Pollack", "bpm": 180, "seconds": 249}
SWATCHES = {"gold": "#ffb400", "violet": "#5b1cff", "rose": "#ff2468", "bone": "#ffe6c8", "dusk": "#3f6f86"}
KNOBS = {"pace": Knob(1.0, 0.3, 2.0), "marks": Knob(0.8, 0, 1.2)}
PADS = {"meet": Pad("fire", "rose"), "border": Pad("hold", "bone")}
ACT = 48  # beats in each scene of the journey
RING = (0, 1, 3, 2, 6, 7, 5, 4)  # a walk through every corner and home again
AXES = (4, 2, 1)
HOME, MEETINGS = 5, (7, 5, 6, 3)  # they set out from 5, and the second drop brings them back to it
# Edges for the near miss: a corner, the way along, and the way each came in
NARROW = ((5, 2, 1), (3, 4, 2), (4, 1, 2), (6, 1, 4), (1, 4, 1), (4, 2, 1))


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    # Which way round its own edge each light sits, for twisting the rope
    twist = np.zeros(cube.n, np.float32)
    for path in cube.paths:
        off = xyz[path] - (xyz[path].max(axis=0) + xyz[path].min(axis=0)) / 2
        a, b = np.delete(off, np.ptp(xyz[path], axis=0).argmax(), axis=1).T
        twist[path] = np.arctan2(b, a) / TAU
    return {"hero": Hero("lead", 300, 1200), "score": Score(fade=False), "xyz": xyz, "twist": twist,
            "spot": np.asarray(cube.corner_xyz, np.float32), "rng": cube.rng, "act": 0.0, "world": -1,
            "path": [[0, 4], [0, 1]], "pos": [0.0, 0.0], "push": [0.0, 0.0], "glow": np.zeros(2), "marks": [],
            "calls": [], "middle": 0.5, "met": 99.0, "meets": 0, "was": False, "apart": 0.0, "pulse": 0.0, "forced": 0.0}


def line(f, v, corners, lo, hi, prints=False):
    """Light a walk through these corners from lo to hi, in edges. Hard ends."""
    for j in range(max(0, int(np.floor(lo))), min(len(corners) - 1, int(np.ceil(hi)))):
        idx, p = f.cube.route(corners[j], corners[j + 1])
        w = np.clip((hi - j - p) * 40 + 0.5, 0, 1) * np.clip((p + j - lo) * 40 + 0.5, 0, 1)
        if prints:
            w = w * (p * 7 % 1.0 < 0.5)
        v[idx] = np.maximum(v[idx], w)


def where(s, corners, pos):
    j = int(np.clip(np.floor(pos), 0, len(corners) - 2))
    a, b = s["spot"][corners[j]], s["spot"][corners[j + 1]]
    return a + (b - a) * min(1.0, pos - j)


def far(s, at):
    d = s["xyz"] - np.asarray(at, np.float32)
    return np.sqrt(np.einsum("ij,ij->i", d, d))


def wander(s, i):
    """Pick a way on that the other traveller isn't on."""
    path, other = s["path"][i], s["path"][1 - i]
    ways = [path[-1] ^ a for a in AXES if path[-1] ^ a != path[-2]]
    free = [w for w in ways if w not in other[-2:]] or ways
    path.append(free[int(s["rng"].integers(len(free)))])
    if len(path) > 8:
        path.pop(0)
        s["pos"][i] -= 1


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h = s["hero"]
    sc = s["score"].follow(f, h)
    ear, step = sc.ear, 0.0 if f.freeze else dt / sc.span
    tint = (c["gold"], c["violet"])
    if f.discontinuity:
        s["marks"].clear(), s["calls"].clear()
        s.update(world=-1, act=0.0, was=False, meets=0, apart=0.0, met=99.0)
    s["pulse"] = 1.0 if ear.beat else s["pulse"] * np.exp(-2.5 * step)
    s["glow"] *= np.exp(-1.3 * step)
    alive = min(1.0, 4 * f.energy)

    # --- together or apart ------------------------------------------------------
    told = f.track and f.track.phrase
    chorus = f.track.phrase.kind == "chorus" if told else sc.storm > 0.6 and sc.drops > 0
    s["forced"] = 16.0 if f.pad["meet"].pressed else max(0.0, s["forced"] - step)
    meet = alive > 0.3 and chorus or s["forced"] > 0
    if f.pad["meet"].pressed or meet and not s["was"]:
        s["met"], s["meets"] = 0.0, s["meets"] + 1
        s["marks"].clear(), s["calls"].clear()
    else:
        s["met"] += step
    if s["was"] and not meet:
        s["world"], s["act"] = -1, 0.0  # they part, and start again from the fork
    s["was"] = meet

    # --- the lead: whose note is it? ----------------------------------------------
    who = None
    if h.note:
        who = int(h.pitch > s["middle"])
        s["glow"][who] = 1.0
        s["push"][who] += 0.12
        s["middle"] += (h.pitch - s["middle"]) * 0.15

    if meet:
        together(f, rgb, s, tint, sc)
        return
    if sc.togo < 12:
        # One black corner, and two heads creeping up to it
        m = MEETINGS[s["meets"] % 4]
        gap = 0.10 + 0.9 * np.clip(sc.togo / 9, 0, 1)
        for i in (0, 1):
            corners, v = [m ^ AXES[i], m], np.zeros(f.cube.n, np.float32)
            line(f, v, corners, max(0, 1 - gap - 0.45 * min(1, sc.togo / 4)), 1 - gap, i == 1)
            rgb += (v * (0.35 + 0.4 * s["pulse"]))[:, None] * tint[i]
            head(rgb, s, where(s, corners, 1 - gap), tint[i], 0.9, 0.17)
        return

    # --- the journey ----------------------------------------------------------------
    s["act"] += step * (alive > 0.1)
    act = int(s["act"] // ACT)
    world, again = act % 6, act >= 6
    age = s["act"] % ACT
    new = world != s["world"]
    s["world"] = world
    if new:
        s["calls"].clear()
        home = HOME if act == 0 else int(s["rng"].integers(8))
        if world == 0:
            s["path"], s["pos"] = [[home, home ^ 4], [home, home ^ 1]], [0.0, 0.0]
            s["home"] = home
        elif world in (2, 4):
            s["path"][1], s["pos"][1] = [q ^ 7 for q in s["path"][0]], s["pos"][0]
    pace = f.knob["pace"] * (0.10, 0.22, 0.0, 0.13, 0.0, 0.0)[world] * (1.4 if again else 1.0)
    if world == 2 and ear.beat and ear.beats % 2 == 0:
        s["push"][0] += 0.5
    for i in (0, 1):
        # Pushes land quickly, then it settles
        move = s["push"][i] * (1 - np.exp(-7 * step))
        s["push"][i] -= move
        if world == 2 and i == 1:
            s["path"][1], s["pos"][1] = [q ^ 7 for q in s["path"][0]], s["pos"][0]
            continue
        s["pos"][i] += (move if world != 4 else 0) + pace * step * (0.3 + 0.7 * alive)
        while s["pos"][i] >= len(s["path"][i]) - 1:
            wander(s, i)

    paths, pos, size = s["path"], list(s["pos"]), 0.24
    tail = (3.2, 2.3, 1.0, 0.35, 0.6, 1.25)[world] + (0.5 if again and world in (1, 2) else 0)
    if world == 5:
        # Both come down one edge from its two ends, stop short, and turn back
        turn, u = int(age // 16), age % 16 / 16
        a, ax, side = NARROW[turn + 3 * again]
        paths = [[a ^ side, a, a ^ ax], [a ^ ax ^ side, a ^ ax, a]]
        reach = np.clip(u / 0.62, 0, 1) ** 0.7 if u < 0.75 else 1 - np.clip((u - 0.75) / 0.12, 0, 1)
        pos = [0.3 + 1.12 * reach, 0.3 + 1.12 * reach]
        if 0.6 < u < 0.75:
            pos = [q + 0.02 * s["pulse"] for q in pos]
    at = [where(s, paths[i], pos[i]) for i in (0, 1)]
    dist = [far(s, a) for a in at]
    border = dist[0] - dist[1]  # nothing where they're equally far away

    if world in (3, 4) or f.pad["border"].active:
        wide = 0.17 + 0.13 * s["pulse"] if world == 3 else 0.05
        rgb += (skin(border, wide) * (0.75 if world == 3 else 0.35) * alive)[:, None] * c["bone"]
    if world == 4:
        if who is not None and (not s["calls"] or s["calls"][-1][0] > 0.7):
            s["calls"] = s["calls"][-3:] + [[0.0, who]]
        for call in s["calls"]:
            call[0] += step
            i = call[1]
            r = 0.55 * call[0]
            mine = border < 0 if i == 0 else border > 0
            shell = skin(dist[i] - r, 0.3) * mine * np.clip(1.4 - r / 2.6, 0, 1)
            rgb += shell[:, None] * tint[i]
    if world == 0:
        # The corner they left stays as an ember
        ember = f.cube.corner[s["home"]]
        rgb[ember] += c["rose"] * (0.12 + 0.30 * s["pulse"] * sc.drive)

    for i in (0, 1):
        v = np.zeros(f.cube.n, np.float32)
        line(f, v, paths[i], pos[i] - tail, pos[i], i == 1)
        rgb += (v * (0.48 + 0.15 * s["pulse"] + 0.4 * s["glow"][i]) * max(alive, 0.3))[:, None] * tint[i]
    if who is not None and world in (1, 2, 3):
        s["marks"] = s["marks"][-9:] + [[1.0, who, skin(dist[who] - 0.14, 0.14)]]
    for mark in s["marks"]:
        mark[0] *= np.exp(-0.16 * step)
    for i in (0, 1):
        left = [m[2] * m[0] for m in s["marks"] if m[1] == i]
        if left:
            rgb += (np.max(left, axis=0) * 0.6 * f.knob["marks"])[:, None] * tint[i]
    for i in (0, 1):
        g = s["glow"][i]
        head(rgb, s, at[i], tint[i], (0.45 + 0.75 * g) * max(alive, 0.35), size + 0.20 * g, c["bone"] * 0.4 * g)


def head(rgb, s, at, tint, bright, size, hot=0.0):
    ball = np.clip((size - far(s, at)) * 25 + 0.5, 0, 1)
    rgb *= (1 - ball)[:, None]
    rgb += ball[:, None] * (tint * bright + hot)


def together(f, rgb, s, tint, sc):
    c, met, pulse = f.colour, s["met"], s["pulse"]
    rope = s["meets"] % 2 == 0
    first = MEETINGS[(s["meets"] - 1) % 4]
    if not rope:
        lap = 4 if met < 32 else 2  # they can't keep away
        k = int(met // lap) if met < 32 else 8 + int((met - 32) // lap)
        u = met % lap / lap
        # Far corner and back, by a new pair of roads each time
        turn = k // 2 % 4
        a = first ^ (0, 1, 2, 4)[turn] ^ (7 if k % 2 else 0)
        # The first crash throws them clear, so they land already well on their way
        pos = 3 * u**1.35 if met >= lap else 1.1 + 1.9 * u**1.2
        crash = u * lap
        for i in (0, 1):
            q = [a]
            for n in range(3):
                q.append(q[-1] ^ AXES[(n + i + turn) % 3])
            v = np.zeros(f.cube.n, np.float32)
            line(f, v, q, max(0, pos - 1.7), pos, i == 1)
            rgb += (v * (0.62 + 0.38 * pulse))[:, None] * tint[i]
            head(rgb, s, where(s, q, pos), tint[i], 0.9, 0.24 + 0.14 * s["glow"][i], c["bone"] * 0.35)
        d = far(s, s["spot"][a])
        big = 2.4 if met < 4 else 1.0
        burst = skin(d - 1.15 * crash, 0.26 * min(big, 1.7)) * np.clip(1.25 - crash / 3.6, 0, 1)
        rgb += burst[:, None] * c["rose"]
        core = np.clip((0.75 * big - d) * 25, 0, 1) * np.exp(-1.8 * crash)
        rgb += core[:, None] * (c["rose"] + 0.2 * c["bone"])
        return
    # One rope, longer all the time
    pos = 5 + 0.75 * met
    long = 2.2 + 2.0 * min(1.0, met / 32)
    thrown = np.exp(-max(0.0, met - 1) / 3)  # cracks out like a whip, then the tail reels in
    long += (5 - long) * thrown
    ropes = [(first, pos, long)] if met < 32 else [(first, pos, 2.6), (first ^ 7, pos, 2.6)]
    for flip, at, size in ropes:
        lo = max(0.0, at - size)
        base = int(lo)
        q = [RING[(base + j) % 8] ^ RING[0] ^ flip for j in range(int(size) + 4)]
        for j in range(int(np.ceil(at)) - base):
            idx, p = f.cube.route(q[j], q[j + 1])
            along = base + j + p
            w = np.clip((at - along) * 40, 0, 1) * np.clip((along - lo) * 40, 0, 1)
            strand = (along * 3 + s["twist"][idx] - 0.25 * met) % 1.0 < 0.5
            col = np.where(strand[:, None], tint[0], tint[1])
            wave = 0.6 + 0.4 * max(pulse, thrown) + 0.5 * s["glow"][strand.astype(int) ^ 1] * (at - along < 1.2)
            rgb[idx] = np.maximum(rgb[idx], col * (w * wave)[:, None])
        head(rgb, s, where(s, q, at - base), c["rose"], 1.0, 0.27 + 0.16 * s["glow"].max(), c["bone"] * 0.45)
    # The knot is tied: two bubbles, from this corner and the far one, lit where they cross
    beat = met % 16
    if beat < 6:
        a, b = far(s, s["spot"][first]), far(s, s["spot"][first ^ 7])
        lens = skin(np.maximum(a, b) - 1.6 - 0.45 * beat, 0.22) * np.clip(1.3 - beat / 5, 0, 1)
        core = np.clip((0.95 - a) * 25, 0, 1) * np.exp(-1.6 * beat)
        rgb += (lens + core)[:, None] * c["rose"]
