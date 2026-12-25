"""A pocket watch taken apart, and wound up again. Everything is a gear train that truly meshes.

The great wheel is brass and runs on the six edges that zigzag round the cube's diagonal. The
second wheel is blued steel and runs round one face. They share two edges, where brass teeth
fall exactly into the steel gaps, 18 teeth to 12. The smallest wheel is a corner, three spokes
turning. Every beat the escapement lets the train go by one tooth, clockwise, and it stops dead.

The lead is the watch's rubies: each note sets one jewel alight, a whole corner in red, and the
next note sets the next one round, with a pale hand pointing on from it.
Intro: one small wheel and a single tick. The other wheels are fitted one by one.
Breakdown: the watch lies in pieces. Three thin hoops float and tumble, slipping backwards.
Drop: the mainspring lets go, a white-hot end racing round and leaving brass teeth in its wake,
then the train runs at two ticks a beat and is built on a new diagonal every eight bars.
Second drop: the case is open. A steel wheel on both sides, never stopping, and the shadow of
the balance wheel swings through the works.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, skin, slab, turned

API = 1
SONG = {"title": "Clockwise", "artist": "Technimatic", "bpm": 174, "seconds": 297}
SWATCHES = {"brass": "#ff9a14", "steel": "#1450ff", "ruby": "#ff0630", "ivory": "#ffe9c4"}
TEETH = 3  # to an edge


def _loop(cube, corners):
    """How far round a loop of corners each light is, in edges, and if it's on it."""
    c, xyz = np.asarray(cube.corner_xyz), cube.xyz
    best, u = np.full(cube.n, 9.0), np.zeros(cube.n)
    for i, a in enumerate(corners):
        p, q = c[a], c[corners[(i + 1) % len(corners)]]
        way = (q - p) / np.dot(q - p, q - p)
        t = np.clip((xyz - p) @ way, 0, 0.9999)
        gap = np.linalg.norm(xyz - p - t[:, None] * (q - p), axis=1)
        near = gap < best
        best[near], u[near] = gap[near], i + t[near]
    return u.astype(np.float32), (best < 0.42).astype(np.float32)


def setup(cube):
    trains = []
    for a in (0, 5, 3, 6):  # one end of each diagonal
        b = a ^ 7
        ring = [a ^ 4, a ^ 6, a ^ 2, a ^ 3, a ^ 1, a ^ 5]
        faces = []
        for hub in (a, b):
            for i, corner in enumerate(ring):
                past = ring[(i + 2) % 6]
                if bin(corner ^ hub).count("1") == 1:
                    faces.append(_loop(cube, [corner, ring[(i + 1) % 6], past, hub]))
        small = []
        for hub in (a, b):
            c = np.asarray(cube.corner_xyz)[hub]
            axis = -c / np.linalg.norm(c)
            e = np.cross(axis, [0, 1, 0])
            e /= np.linalg.norm(e)
            off = cube.xyz - c
            turn = np.arctan2(off @ np.cross(axis, e), off @ e) / (2 * np.pi)
            small.append((turn.astype(np.float32), (np.linalg.norm(off, axis=1) < 0.72).astype(np.float32)))
        trains.append((_loop(cube, ring), faces, small, ring))
    c = np.asarray(cube.corner_xyz)
    gems = [(np.linalg.norm(cube.xyz - p, axis=1) < 0.55).astype(np.float32) for p in c]
    return {"hero": Hero("lead", 300, 1200), "score": Score(), "trains": trains, "gems": gems,
            "tick": 0.0, "goal": 0.0, "run": 0.0, "jewel": 0, "glow": np.zeros(8), "loose": 0.0,
            "hit": 0.0, "snap": 0.0, "half": False}


def cog(loop, turn, duty, shift=0.0):
    """Hard teeth on a loop. ``turn`` in teeth."""
    u, on = loop
    v = np.abs((u * TEETH - turn + shift) % 1.0 - 0.5)
    return on * np.clip((duty / 2 - v) * 14 + 0.5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["glow"][:] = 0
        st["loose"] = 0.0
    alive = min(1.0, 4 * f.energy)
    dropped = s.since < 900 and s.storm > 0.4
    second = dropped and s.drops >= 2

    # The escapement: held, then let go by a tooth
    if ear.beat:
        st["goal"] += 1
        st["half"] = True
        st["hit"] = 1.0
    if dropped and st["half"] and f.audio.beat > 0.5:
        st["goal"] += 1
        st["half"] = False
    if ear.snap:
        st["snap"] = 1.0
    st["hit"] *= np.exp(-beats / 0.45)
    st["snap"] *= np.exp(-beats / 0.5)
    st["goal"] = min(st["goal"], st["tick"] + 3)
    st["tick"] += (st["goal"] - st["tick"]) * (1 - np.exp(-beats / 0.07))
    st["run"] += beats * alive
    loose_to = float(s.calm > 6 and s.opened > 40)
    st["loose"] += (loose_to - st["loose"]) * (1 - np.exp(-beats / (3.0 if loose_to else 0.4)))
    loose = st["loose"]
    turn = st["run"] * 2 if second else st["tick"]
    act = s.opened // 32
    scene = int(s.scene)
    which = (scene + 2 * (s.drops >= 2)) % 4 if s.drops else 0
    great, faces, small, ring = st["trains"][which]
    dim = 1 - 0.35 * h.shine
    fitted = (1 - loose) * alive

    brass = np.zeros(len(rgb), np.float32)
    steel = np.zeros(len(rgb), np.float32)
    ivory = np.zeros(len(rgb), np.float32)
    if fitted > 0.01:
        hit, snap = st["hit"], st["snap"]
        if dropped:
            brass += cog(great, turn, 0.45) * (0.7 + 0.3 * hit)
            wheel = (scene * 2 + int(s.since // 16) % 2) % 3
            sides = (wheel, wheel + 3) if second else (wheel,)
            for k in sides:
                steel = np.maximum(steel, cog(faces[k], turn, 0.38, 0.5) * (0.75 + 0.25 * snap))
            if s.since < 8:  # the spring lets go: its hot end races round the wheel
                end = 2.4 + 5.6 * (s.since / 8) ** 0.6
                lag = end - great[0]
                brass *= lag > 0
                ivory += great[1] * np.clip(1.6 - lag / 0.6, 0, 1) * (lag > 0)
                steel *= 0.35 + 0.65 * min(1.0, s.since / 4) ** 2
        else:
            # Fitted one wheel at a time
            if act >= 1 or s.drops:
                steel += cog(faces[(act // 2) % 3], turn, 0.4, 0.5) * (0.3 + 0.5 * snap + 0.2 * hit)
            if act >= 3 or s.drops:
                brass += cog(great, turn, 0.3) * (0.3 + 0.6 * hit)
            else:
                gap = np.abs((great[0] * TEETH - turn - 0.5 + 9) % 18 - 9)  # the lone tick
                ivory += great[1] * (gap < 0.5) * (0.35 + 0.65 * hit)
        for k, (ang, near) in enumerate(small if act >= 2 or dropped else small[:1]):
            spokes = np.abs((ang * 3 - (1 - 2 * k) * turn / 4) % 1 - 0.5) < 0.17
            brass = np.maximum(brass, near * spokes * (0.4 + 0.6 * hit))
        if second:  # the balance wheel swings its shadow through the works
            p = turned(f.cube.xyz, 0.6, 1.2 * np.sin(st["run"] * np.pi / 4), 0.5)
            keep = np.abs(p[:, 1]) > 0.3
            brass, steel = brass * keep, steel * keep
        for a in (brass, steel, ivory):
            a *= fitted
    if loose > 0.01:  # in pieces: hoops tumbling, slipping back
        r = -st["run"] * 2 * np.pi / 128
        for i, (y, q, z, wide) in enumerate(((3, 0.7, 0.2, 0.2), (-2, 1.2, 0.9, 0.13), (5, 0.3, -0.8, 0.08))):
            p = turned(f.cube.xyz, r * y, q + r * (i + 1), z, (0, 0.55 * np.sin(r * 3 + 2 * i), 0))
            hoop = skin(slab(p, 0.0), wide) * loose * alive * 0.9
            if i == 1:
                steel += hoop
            else:
                brass += hoop * (1 - 0.35 * i / 2)
    rgb += (brass * dim)[:, None] * c["brass"]
    rgb += (steel * dim)[:, None] * c["steel"]
    np.maximum(rgb, np.minimum(ivory, 1)[:, None] * c["ivory"], out=rgb)
    rgb *= s.light

    # The jewels
    glow = st["glow"]
    if h.note:
        st["jewel"] = (st["jewel"] + 1) % 6
        glow *= 0.35
    spot = ring[st["jewel"]]
    glow *= np.exp(-beats / 0.7)
    if h.on:
        glow[spot] = max(glow[spot], 0.55 + 0.45 * h.level)
    for k in np.flatnonzero(glow > 0.03):
        lit = (st["gems"][k] * glow[k] * s.hero_light)[:, None]
        rgb *= 1 - np.minimum(1, lit * 1.5)
        rgb += lit * c["ruby"]
    if h.on:  # the hand draws itself on to the next jewel
        reach = min(1.0, h.since / (0.75 * s.span))
        far = (great[0] - st["jewel"]) % 6
        hand = great[1] * (far > 0.2) * (far < 0.2 + 0.6 * reach) * h.level * s.hero_light
        rgb *= (1 - hand)[:, None]
        rgb += hand[:, None] * c["ivory"]
