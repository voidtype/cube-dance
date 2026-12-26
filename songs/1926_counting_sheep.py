"""Counting sheep. Round cream puffs on four black legs trot in single file along the top of the frame,
each carrying its own patch of grass, up to one white gate in the middle of the front edge. One a bar, they
hop it, and every hop is higher and floatier than the last. Each sung note puffs the leader up and lets a
lilac bubble of sleep out of a post. In the breakdown the gate stands nearly alone while one sheep floats
over it in slow motion. The drop has the whole flock arrive at once and bounce round the frame in a heap,
half of them landing on each beat, while the gate comes off its hinges and drifts away after them into navy.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "DREAMER", "artist": "JEV", "bpm": 130.0, "seconds": 133}
SWATCHES = {"cream": "#FFE2A8", "wool": "#FFF8E8", "grass": "#1E8A3A", "gate": "#F2F6FF", "sleep": "#9A6BFF",
            "navy": "#0A1A6E"}

RAIL, FLOCK, STEP = 1.15, 9, 1.15   # the middle of a beam, sheep in the heap, metres between sheep
# Round the frame, seen from above, starting back left: along the left side to the front, right, back
TURNS = np.array([(-1, -1), (-1, 1), (1, 1), (1, -1), (-1, -1)], np.float32) * RAIL


def ring(w):
    """Places round the four sides. w counts sides, 0 to 4. Gives x and z."""
    w = np.asarray(w, float) % 4
    i = w.astype(int)
    return TURNS[i] + (TURNS[i + 1] - TURNS[i]) * (w - i)[..., None]


def setup(cube):
    g, p = Place(cube), cube.xyz.astype(np.float32)
    high = np.flatnonzero(p[:, 1] > 0.75)
    return {"hero": Hero("voice", 300, 950), "score": Score(), "at": g, "p": p, "high": high, "ph": p[high],
            "all": np.column_stack((p, np.ones(cube.n), np.square(p).sum(axis=1))).astype(np.float32),
            "low": np.flatnonzero(p[:, 1] < -0.9), "ground": p[:, 1] < -1.2,
            "posts": [np.flatnonzero(np.hypot(p[:, 0] - x, p[:, 2] - z) < 0.42) for x, z in TURNS[[2, 0, 3, 1]]],
            "wool": (0.86 + 0.28 * g.grain).astype(np.float32),
            "clock": 0.0, "hops": 0, "bar": -1, "puff": 0.0, "bubbles": [], "post": 0, "drift": 0.0,
            "gate": 1.0, "land": 0.0, "heap": 0.0,
            "spread": np.arange(FLOCK) * 4 / FLOCK, "tall": 0.75 + 0.25 * cube.rng.random(FLOCK)}


def render(f, rgb):
    d, c, dt = f.state, f.colour, f.dt
    h, s = d["hero"], d["score"].follow(f, d["hero"])
    ear, beats, p, g = s.ear, dt / s.span, d["p"], d["at"]
    if f.discontinuity:
        d["bubbles"].clear()
        d["heap"], d["drift"] = 0.0, 0.0
    alive = min(1.0, 4 * f.energy)
    raging = s.storm > 0.5
    scene = s.scene % 4 if raging else -1
    heap = raging and scene != 1
    calm = not raging and s.calm > 4

    # Sheep time runs with the beat, and at half speed in a breakdown
    pace = 0.5 if calm else 1.0
    d["clock"] += beats * pace
    if pace == 1.0:
        off = (f.audio.beat - d["clock"] + 0.5) % 1 - 0.5
        d["clock"] += off * min(1.0, 2.5 * beats)
    d["puff"] = 1.0 if h.note else d["puff"] * np.exp(-beats / 0.7)
    d["heap"] += (heap - d["heap"]) * (1 - np.exp(-beats / 0.25)) if not s.drop else 1 - d["heap"]
    d["land"] *= np.exp(-beats / 0.5)
    if s.drop:
        d["hops"], d["drift"] = 0, 0.0
    if s.drop or ear.beat and raging:
        d["land"] = 1.0

    # --- night ---------------------------------------------------------------------
    rgb[d["low"]] = c["navy"] * (alive * (0.24 + 0.14 * ear.rumble))

    # --- the file of sheep along the top, one over the gate each bar ----------------------
    every = 2 if scene == 1 else 4
    bar = int(d["clock"] // every)
    if bar != d["bar"]:
        d["bar"] = bar
        d["hops"] = min(d["hops"] + 1, 12)
    part = d["clock"] / every % 1
    walking = (1 - d["heap"]) * alive
    lift = 0.30 + 0.05 * d["hops"] + 0.25 * calm      # each one floatier than the last
    clear = 0.0
    if walking > 0.02:
        ph, idx = d["ph"], d["high"]
        count = 2 if calm else 6 if s.opened > 32 or s.drops or raging else 4
        body, grass, legs = (np.zeros(len(idx), np.float32) for _ in range(3))
        for j in range(6):
            # sheep j is over the gate when its place is 0. Places are metres past the gate.
            at = (part - 0.5 + (j - 3)) * STEP
            if calm and j != 3 or j < 6 - count - 1 + (count == 4):
                continue
            if at > 3.3 or at < -3.5:
                continue
            x, z = ring(1.5 + at / 2.3)
            q = np.clip(at / 1.05 + 0.5, 0, 1)
            up = lift * 4 * q * (1 - q)
            size = 0.25 + 0.10 * up + (0.07 * d["puff"] if j == 3 else 0)
            bob = 0.035 * abs(np.sin(np.pi * d["clock"] * 2)) if up == 0 else 0
            gone = np.clip((3.3 - abs(at)) * 1.5, 0, 1)
            along = np.hypot(ph[:, 0] - x, ph[:, 2] - z)
            high = ph[:, 1] - (1.21 + bob + up)
            wool = np.square(along) + np.square(high) * 1.3 < size * size * d["wool"][idx]
            np.maximum(body, wool * gone * (1.0 if j == 3 else 0.62), out=body)
            under = (ph[:, 1] < 1.05) & (along < 0.42)
            np.maximum(grass, under * gone, out=grass)
            if up < 0.12:                   # four black legs, trotting in pairs
                swing = 0.045 * np.sin(np.pi * d["clock"] * 2)
                way = ph[:, 0] - x if abs(at) < 1.15 else ph[:, 2] - z
                for foot, sign in ((-0.17, 1), (-0.07, -1), (0.07, 1), (0.17, -1)):
                    legs = np.maximum(legs, under * (np.abs(way - foot - sign * swing) < 0.026))
            if j == 3:
                clear = up / max(lift, 1e-3)
        body *= 1 - (ph[:, 1] < 1.05) * 0.999
        warm = 0.35 + 0.65 * d["puff"] if h.level > 0.1 else 0.25
        rgb[idx] += (c["cream"] * (body * (0.78 + 0.22 * d["puff"]))[:, None] + (c["wool"] - c["cream"]) * (body * warm)[:, None]
                     + c["grass"] * (grass * (1 - legs) * (1 - (body > 0)) * 0.55)[:, None]) * walking

    # --- the flock: a heap of balls, half landing on each beat --------------------------------
    if d["heap"] > 0.02:
        slow = 2 if scene == 2 else 1
        d["spread"] = d["spread"] + beats * (0.05 if scene != 3 else -0.10)
        phase = (d["clock"] / (2 * slow) + (np.arange(FLOCK) % 2) * 0.5) % 1
        jump = 4 * phase * (1 - phase)
        gather = np.exp(-s.since / 3.0) if s.since < 40 else 0.0
        mid = 1.5                                    # they all come over the gate at once
        w = d["spread"] % 4
        w = mid + ((w - mid + 2) % 4 - 2) * (1 - 0.72 * gather)
        xz = ring(w)
        y = -1.05 + 2.25 * d["tall"] * jump
        at = np.column_stack((xz[:, 0], y, xz[:, 1])).astype(np.float32)
        size = (0.40 + 0.07 * d["puff"] + 0.05 * (phase < 0.1)).astype(np.float32)
        # squared distance to each ball, in ball sizes, all in one go
        sums = np.vstack((-2 * at.T, np.square(at).sum(axis=1), np.ones(FLOCK))) / (size * size)
        near = (d["all"] @ sums.astype(np.float32)).min(axis=1)
        ball = near < d["wool"]
        core = np.clip(1.2 - near, 0, 1)
        amount = ball * np.float32(d["heap"] * alive)
        grass = (d["ground"] & ~ball) * np.float32(d["heap"] * alive * (0.16 + 0.5 * d["land"]))
        paint = np.stack((amount * np.float32(0.66 + 0.24 * d["land"]), amount * core * np.float32(0.10 + 0.45 * d["puff"]), grass), 1)
        rgb += paint @ np.array([c["cream"], c["wool"], c["grass"]], np.float32)

    # --- the gate: three white bars, or loose and floating off round the top -------------------------
    if heap:
        d["drift"] = min(d["drift"] + beats / 24, 2.4)
    elif d["drift"] > 0:
        d["drift"] = max(0.0, d["drift"] - beats / 2)
    drift = d["drift"]
    gx, gz = ring(1.5 + drift)
    up = 0.05 * np.sin(drift * 9)
    fade = np.clip(1.7 - 0.8 * drift, 0, 1) * (1 if not calm else 0.8)
    ph, idx = d["ph"], d["high"]
    side = ph[:, 0] - gx if int(1.5 + drift) % 2 else ph[:, 2] - gz
    near = (np.abs(ph[:, 0] - gx) < 0.36) & (np.abs(ph[:, 2] - gz) < 0.36) & (ph[:, 1] > 0.9)
    lean = np.abs(side + (ph[:, 1] - 1.15) * min(1.0, drift * 1.6) + up)
    bars = near & ((np.abs(lean - 0.15) < 0.035) | (lean < 0.03))
    glow = min(1.0, 0.72 + 0.28 * clear + 0.3 * d["land"] * heap)
    keep = 1 - 0.9 * (near & ~bars & (lean < 0.24)) * fade * (1 - 0.8 * clear) * (not heap)
    rgb[idx] = rgb[idx] * keep[:, None] + c["gate"] * (bars * fade * glow * alive)[:, None]
    rgb *= s.light

    # --- each sung note lets a bubble of sleep rise up a post, growing as it goes -----------------
    if h.note and alive > 0.3:
        d["bubbles"] = d["bubbles"][-7:] + [[d["post"] % 4, -0.95]]
        d["post"] += 1
    for b in d["bubbles"]:
        b[1] += beats * (0.32 if calm else 0.5)
    d["bubbles"] = [b for b in d["bubbles"] if b[1] < 0.95]
    for post, y in d["bubbles"]:
        idx = d["posts"][post]
        idx = idx[np.abs(p[idx, 1] - y) < 0.05 + 0.07 * (y + 1)]
        rgb[idx] += c["sleep"] * (np.clip(4 * (0.97 - y), 0, 1) * (0.7 if raging else 0.95) * s.hero_light)
