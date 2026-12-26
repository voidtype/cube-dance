"""A wooden marble run. One heavy marble of bottle-blue glass rolls along a tilted beam across the front, gathers
speed, plunges down a shaft, clacks on the floor, rolls back and is cranked up to go again, warming the wood it
touches. At the drop the gate lifts and a dozen pour down all four shafts, dropping from peg to peg and elbowing
each other out of time, while the brass pegs clack with the snare and the beams see-saw on the kick. Then the kick
tips the beams for real and packs of marbles tumble from end to end, and after that it fires them back up the shafts like a pinball table.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Shaftin'", "artist": "Skope", "bpm": 110.0, "seconds": 253}
SWATCHES = {"glass": "#0838ff", "rim": "#35b8ff", "glint": "#f0fbff", "wood": "#a8480c", "honey": "#ff9c38",
            "brass": "#ffd070"}
IN = 1.15  # metres from the middle to the centre of a beam
PEGS = np.array([1.15, 0.58, 0.0, -0.58, -1.15], np.float32)
COUNT = 12
SHAFTS = ((1, 1), (-1, 1), (1, -1), (-1, -1))
# For the see-saw: which beam (0 runs across, 2 runs back), its height, its side, place in the queue, how many share it
BEAMS = np.array([(0, 1, 1, 0, 3), (0, 1, 1, 1, 3), (0, 1, 1, 2, 3), (0, -1, 1, 0, 3), (0, -1, 1, 1, 3), (0, -1, 1, 2, 3),
                  (2, 1, 1, 0, 2), (2, 1, 1, 1, 2), (2, 1, -1, 0, 2), (2, 1, -1, 1, 2), (0, 1, -1, 0, 2), (0, 1, -1, 1, 2)], float)


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    along = np.where((ax <= ay) & (ax <= az), x, np.where((ay <= ax) & (ay <= az), y, z))
    grain = np.sin(9 * (x + y + z) - 2.4 * along + 2.2 * np.sin(2.3 * along))
    rng = cube.rng
    post = (ax > 0.95) & (az > 0.95)
    xyz = np.asarray(cube.xyz, np.float32)
    # Small neighbourhoods, so a marble only looks at the lights around it
    box = np.floor((xyz + 1.301) / 0.4341).astype(int) @ np.array([36, 6, 1])
    cells = [np.flatnonzero(box == b) for b in np.unique(box)]
    return {"hero": Hero("bass"), "score": Score(), "xyz": xyz,
            "x": x, "y": y, "z": z, "wood": np.where(grain > 0.1, 1.0, 0.12).astype(np.float32),
            "post": post, "shafts": [np.flatnonzero(post & (x * a > 0) & (z * b > 0)) for a, b in SHAFTS],
            "pegs": [[[i[np.abs(y[i] - PEGS[k] - 0.29) < w] for k in range(1, 5)] for i in map(np.flatnonzero, (
                post & (x * a > 0) & (z * b > 0) for a, b in SHAFTS))] for w in (0.05, 0.13)],
            "plank": (np.where(z > 0, 1.0, -1.0) * np.where(ax > az, z, x) / 1.3 * np.sign(y)).astype(np.float32),
            "cells": cells, "mid": np.array([xyz[i].mean(0) for i in cells]),
            "far": np.array([np.linalg.norm(xyz[i] - xyz[i].mean(0), axis=1).max() for i in cells]),
            "roll": BEAMS[:, 3] * 0.5 - 0.5, "going": np.zeros(COUNT), "warm": np.zeros(cube.n, np.float32),
            # four marbles to each front shaft and two to each back one
            "sx": np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1], np.float32),
            "sz": np.array([1] * 8 + [-1] * 4, np.float32),
            "phase": np.array([0, 1, 2, 3, 4, 5, 6, 7, 1, 3, 5, 7], float) + 0.45 * rng.random(COUNT),
            "rate": 0.88 + 0.3 * rng.random(COUNT), "lone": 0.0, "shove": 0.0, "clack": 0.0,
            "tip": 1.0, "see": 0.0, "fly": np.zeros(COUNT), "vel": np.zeros(COUNT), "spin": 0.0,
            "hits": 0, "peg": np.zeros(COUNT, int), "knock": np.zeros((4, 5))}


def _one(p):
    """Where the lone marble is, 0 to 8 beats: along, down, back, and up again."""
    if p < 3:
        u = (p / 3) ** 1.6
        return (-IN + 2 * IN * u, IN - 0.10 * (2 * u - 1), IN)
    if p < 4:
        return (IN, IN - 0.10 - (2 * IN - 0.10) * (p - 3) ** 2, IN)
    if p < 6.5:
        u = 1 - (1 - (p - 4) / 2.5) ** 1.5
        return (IN - 2 * IN * u, -IN, IN)
    u = (p - 6.5) / 1.5 * 3
    return (-IN, -IN + 2 * IN * (np.floor(u) + min(1.0, 2 * (u % 1))) / 3, IN)


def _pour(st):
    """Every marble's place: out along the top beam, down from peg to peg, and off along the floor."""
    p = st["phase"] % 8
    fall = np.clip(p - 2, 0, 4)
    step = np.minimum(fall.astype(int), 3)
    y = PEGS[step] + (PEGS[step + 1] - PEGS[step]) * (fall - step) ** 2
    out = np.where(p < 2, (p / 2) ** 2, np.where(p < 6, 1.0, (1 - np.clip((p - 6) / 2, 0, 1)) ** 1.4)) * IN
    front = st["sz"] > 0
    x = np.where(front, st["sx"] * out, st["sx"] * IN)
    z = np.where(front, IN, -out)
    return np.stack((x, y, z), 1).astype(np.float32), step + (p > 2) * 1 + (p > 6) * 1


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    x, y, z, xyz = st["x"], st["y"], st["z"], st["xyz"]
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm
    if f.discontinuity:
        st["warm"][:] = 0
        st["fly"][:] = st["vel"][:] = 0
    if ear.kick:
        st["tip"] = -st["tip"]
        st["shove"] = 1.0
    if ear.snap:
        st["hits"] += 1
    st["shove"] *= np.exp(-beats / 0.45)
    st["clack"] = 1.0 if ear.snap else st["clack"] * np.exp(-beats / 0.4)
    st["see"] += (st["tip"] - st["see"]) * (1 - np.exp(-beats / 0.18))
    st["knock"] *= np.exp(-beats / 0.4)
    st["spin"] += beats * (0.5 + st["shove"])
    pouring = s.drops > 0 and storm > 0.4 or s.drops == 0 and s.opened > 96 and drive > 0.5
    scene = (s.scene + 2 * max(0, s.drops - 1)) % 3 if pouring else -1
    push = 1 + 0.9 * st["shove"]

    # --- where the marbles are
    if scene == -1:
        before = st["lone"]
        st["lone"] = (st["lone"] + beats * (0.45 + 0.55 * drive)) % 8
        if ear.beat and drive > 0.4:  # the plunge lands with the beat
            st["lone"] += 0.3 * (np.round(st["lone"]) - st["lone"])
        if before < 4 <= st["lone"]:
            st["knock"][0, 4] = 1.0
        at = [_one(st["lone"] % 8)]
        if drive > 0.5 and s.opened > 32:  # a second one sets off half a lap behind
            at.append(_one((st["lone"] + 4) % 8))
        centres = np.array(at, np.float32)
        size = 0.36
    elif scene == 0:
        st["phase"] += beats * st["rate"] * 0.85 * push
        centres, peg = _pour(st)
        for i in np.flatnonzero(peg != st["peg"]):
            q = (0 if st["sx"][i] > 0 else 1) + (0 if st["sz"][i] > 0 else 2)
            if 0 < peg[i] < 6:
                st["knock"][q, min(4, peg[i] - 1)] = 1.0
        st["peg"] = peg
        size = 0.27
    elif scene == 1:  # the kick tips the beams and the packs tumble from end to end, top and bottom opposite ways
        st["going"] += beats * 4.2 * st["tip"] * BEAMS[:, 1] * (0.85 + 0.5 * (st["rate"] - 0.88))
        st["roll"] = st["roll"] + beats * st["going"]
        low, high = -IN + 0.5 * BEAMS[:, 3], IN - 0.5 * (BEAMS[:, 4] - 1 - BEAMS[:, 3])
        hit = (st["roll"] < low) | (st["roll"] > high)
        st["going"] = np.where(hit, -0.22 * st["going"], st["going"])
        st["roll"] = np.clip(st["roll"], low, high)
        over = BEAMS[:, 0] == 0
        centres = np.stack((np.where(over, st["roll"], BEAMS[:, 2] * IN), BEAMS[:, 1] * IN,
                            np.where(over, BEAMS[:, 2] * IN, st["roll"])), 1).astype(np.float32)
        size = 0.27
    else:  # each kick fires them up the shafts and gravity brings them down
        if ear.kick:
            odd = np.arange(COUNT) % 4 < 2
            go = odd if st["tip"] > 0 else ~odd
            st["vel"] = np.where(go | (st["fly"] < 0.3), 2.6 + 0.5 * st["rate"] + 0.12 * (np.arange(COUNT) // 2), st["vel"])
        st["vel"] -= beats * 2.3
        st["fly"] += beats * st["vel"]
        low = st["fly"] < 0
        st["vel"] = np.where(low, -0.4 * st["vel"], st["vel"])
        st["fly"] = np.clip(st["fly"], 0, 2.35)
        centres = np.stack((st["sx"] * IN, st["fly"] - IN, st["sz"] * IN), 1).astype(np.float32)
        size = 0.28
    size = float(size * (1 + 0.10 * h.level))

    # --- the wood. Beams see-saw on the kick, the shafts hum with the bass
    lifted = np.clip(0.2 - float(1.5 * st["see"]) * st["plank"], 0, 1)
    rail = 0.10 + lifted * float(0.62 * drive * (0.4 + 0.6 * st["shove"]))
    shaft = float(0.10 + 0.34 * ear.rumble * drive)
    wood = st["wood"] * np.where(st["post"], shaft, rail)
    if scene == 2:  # the shafts light up behind the marbles, like a strength tester
        for idx, (a, b) in zip(st["shafts"], SHAFTS):
            high = float(centres[(st["sx"] == a) & (st["sz"] == b), 1].max())
            wood[idx] += st["wood"][idx] * (y[idx] < high) * 0.5
    rgb += c["wood"] * (wood * np.float32(alive))[:, None]
    rgb += c["honey"] * (st["warm"] * st["wood"] * np.float32(alive * 0.55))[:, None]

    # --- brass pegs across the shafts, and the gate that holds the crowd of marbles back
    if scene >= 0:
        for q, pegs in enumerate(st["pegs"][int(scene == 1)]):  # with the shafts empty, they're big brass clappers
            for k in range(1, 5):
                on = max(st["knock"][q, k], (0.8 + 0.2 * (scene == 1)) * st["clack"] * ((k + q + st["hits"]) % 2 == 0), 0.12)
                rgb[pegs[k - 1]] += c["brass"] * float(on * alive)
    elif st["knock"][0, 4] > 0.02:
        near = np.sqrt((x - IN) ** 2 + (y + IN) ** 2 + (z - IN) ** 2)
        ring = np.abs(near - 1.3 * (1 - st["knock"][0, 4])) < 0.10
        rgb += c["brass"] * (ring * st["knock"][0, 4] * alive)[:, None]
    if scene == -1 and drive > 0.3:  # the crank and the clapper: the lift's teeth light with the snare
        teeth = st["post"] & (z > 0) & (np.floor(y / 0.22 + st["spin"]) % 2 == 0)
        rgb += c["brass"] * (teeth * st["clack"] * drive * alive * 0.55)[:, None]
    rgb *= s.light

    # --- the marbles: dark glass, a bright rim, and a glint that rolls round inside
    st["warm"] *= float(np.exp(-beats / (0.8 if scene >= 0 else 1.8)))
    best = np.full(len(x), 9.0, np.float32)
    glint = np.zeros(len(x), bool)
    turn = 2 * np.pi * st["spin"]
    close = np.linalg.norm(st["mid"][None] - centres[:, None], axis=2) < st["far"] + size + 0.06
    for i, centre in enumerate(centres):
        near = np.flatnonzero(close[i])
        if not len(near):
            continue
        idx = np.concatenate([st["cells"][k] for k in near])
        off = xyz[idx] - centre
        gap = np.sqrt(np.einsum("ij,ij->i", off, off))
        best[idx] = np.minimum(best[idx], gap)
        spot = off[:, 0] * float(np.cos(turn + i)) + off[:, 1] * float(np.sin(turn + i))
        glint[idx] |= (gap < size) & (spot > 0.45 * size)
    idx = np.flatnonzero(best < size + 0.05)  # a thin dark edge so each one stands clear of the wood
    best, glint = best[idx], glint[idx]
    ball = best < size
    st["warm"][idx] = np.maximum(st["warm"][idx], ball)
    depth = np.square(np.clip(best / float(size), 0, 1))
    body = c["glass"] * 0.95 + (c["rim"] - c["glass"] * 0.95) * np.square(depth)[:, None]
    power = float(alive * s.hero_light * (0.85 + 0.30 * h.level))
    rgb[idx] = body * (ball * power)[:, None] + c["glint"] * (glint * power * 0.75)[:, None]
