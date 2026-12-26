"""A real game of falling blocks is played round the cube: eight rows high, a post for every seventh
column. In the quiet, one piece at a time comes down the front in notches and twists as it falls. Before
the drop the pile is packed four rows deep in the half dark with one front post left empty, then the
long red one goes straight down the gap, the four rows blink out white and the pile slumps.
After that the game is on its highest level: each kick slams a long bar down the front posts, each snare
clears lines from the middle of the front outwards, the bass makes the pile glow and twists whatever is
falling. Every eight bars is a new level with a new pair of colours, and after the second drop the well
turns upside down at every level, so the blocks fall up and pack against the roof.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Tetris", "artist": "Bad Company UK", "bpm": 174.0, "seconds": 198}
SWATCHES = {"long": "#ff1408", "square": "#ffc400", "tee": "#b010ff", "ess": "#12e02c", "zed": "#ff6a00",
            "jay": "#1440ff", "ell": "#00d4ff", "clear": "#f4f8ff"}
NAMES = ("long", "square", "tee", "ess", "zed", "jay", "ell")
SHAPES = (((0, 0), (1, 0), (2, 0), (3, 0)), ((0, 0), (0, 1), (1, 0), (1, 1)), ((0, 0), (0, 1), (0, 2), (1, 1)),
          ((0, 0), (0, 1), (1, 1), (1, 2)), ((1, 0), (1, 1), (0, 1), (0, 2)), ((0, 0), (0, 1), (0, 2), (1, 0)),
          ((0, 0), (0, 1), (0, 2), (1, 2)))
LEVELS = ((5, 6), (3, 1), (2, 6), (4, 1), (0, 5), (2, 3))  # two colours a level, the long one stays red
ROWS, COLS = 8, 28


def setup(cube):
    x, y, z = cube.xyz.T
    third = 2.0 / 6
    row = np.where(y < -1, 0, np.where(y > 1, 7, 1 + np.clip((y + 1) / third, 0, 5.99).astype(int)))
    px, pz = np.abs(x) > 0.96, np.abs(z) > 0.96
    # Columns go round from the front left post: front, right, back, left
    along = np.where(pz & (z > 0), x, np.where(px & (x > 0), -z, np.where(pz, -x, z)))
    side = np.where(pz & (z > 0), 0, np.where(px & (x > 0), 1, np.where(pz, 2, 3)))
    col = side * 7 + 1 + np.clip((along + 1) / third, 0, 5.99).astype(int)
    post = px & pz
    col = np.where(post, np.where(z > 0, np.where(x < 0, 0, 7), np.where(x > 0, 14, 21)), col)
    up, on = (y + 1) / third % 1, (along + 1) / third % 1
    grout = np.where(post, np.where((row == 0) | (row == 7), 0.5, up), on)
    solid = np.clip((0.5 - np.abs(grout - 0.5)) * 14 - 1.0, 0, 1)
    solid[cube.diagonals] *= 0.55
    away = np.abs((np.arange(COLS) - 3.5 + 14) % 28 - 14)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "cell": row * COLS + col, "solid": solid.astype(np.float32),
            "away": away, "rng": cube.rng, **fresh()}


def fresh():
    return {"grid": np.zeros((ROWS, COLS), int), "hot": np.zeros((ROWS, COLS)), "falling": [], "tick": 0.0, "half": 0.0,
            "clear": None, "turn": 0, "flip": False, "level": 0, "packed": 0, "rest": 0.0, "slam": 0.0}


def spin(cells):
    """A quarter turn, put back against its corner."""
    a = np.array(cells)
    a = np.stack((a[:, 1], -a[:, 0]), 1)
    return [tuple(v) for v in (a - a.min(axis=0)).tolist()]


def piece(kind, col, fast=False, turns=0):
    cells = list(SHAPES[kind])
    for _ in range(turns):
        cells = spin(cells)
    return {"cells": cells, "row": ROWS - 1, "col": col, "kind": kind, "fast": fast, "age": 0.0}


def fits(grid, p, row, cells=None):
    for r, c in cells or p["cells"]:
        if row + r < 0 or row + r < ROWS and grid[row + r, (p["col"] + c) % COLS]:
            return False
    return True


def fall(s, p):
    """One notch down. True once it has locked."""
    if fits(s["grid"], p, p["row"] - 1):
        p["row"] -= 1
        return False
    for r, c in p["cells"]:
        if p["row"] + r < ROWS:
            s["grid"][p["row"] + r, (p["col"] + c) % COLS] = p["kind"] + 1
            s["hot"][p["row"] + r, (p["col"] + c) % COLS] = 1.0
    return True


def pack(s, rows, rng):
    """Fill the bottom rows, all but the front right post."""
    for r in range(s["packed"], rows):
        k = 0
        while k < COLS:
            wide = int(rng.integers(2, 5))
            s["grid"][r, k:k + wide] = int(rng.integers(1, 7)) + 1
            k += wide
        s["grid"][r, 7] = 0
        s["hot"][r] = 0.5
    s["packed"] = max(s["packed"], rows)


def render(f, rgb):
    s, c, rng = f.state, f.colour, f.state["rng"]
    if f.discontinuity:
        s.update(fresh())
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear, beats = m.ear, f.dt / m.span
    alive = min(1.0, 4 * f.energy)
    busy = max(m.drive, m.storm)
    loud = busy > 0.45
    s["hot"] *= np.exp(-beats / 0.7)
    s["slam"] *= np.exp(-beats / 1.2)
    away = s["away"]

    # --- what the game does ---
    lead = 8 if m.drive > 0.6 else 16  # beats to pack the pile in
    building = m.togo < lead and m.since > 8
    if m.drop:
        s["grid"][:], s["packed"], s["clear"] = 0, 0, None
        s["flip"] = False
        pack(s, 4, rng)
        s["falling"], s["slam"], s["level"] = [dict(piece(0, 7, True), row=6)], 1.0, s["level"] + 1
        s["turn"] = m.scene
    elif building:
        s["falling"] = [p for p in s["falling"] if p["fast"]]
        if s["packed"] == 0:
            s["grid"][:] = 0
            s["flip"], s["clear"] = False, None
        pack(s, int(np.clip((lead - m.togo) / (lead / 5), 0, 3)) + 1, rng)
    elif s["packed"] and m.since > 3:
        s["packed"] = 0
    opening = m.since < 2.2
    if loud and not building and m.scene != s["turn"] and not opening:
        s["turn"] = m.scene
        s["level"] += 1
        if m.drops >= 2:  # the well turns over
            s["flip"] = not s["flip"]
            s["grid"][:], s["falling"], s["clear"] = 0, [], None
    if ear.beat:
        s["tick"] = np.ceil(s["tick"])
    pace = 4.0 if loud else 1.0
    before = int(s["tick"])
    s["tick"] += beats * pace * (0 if f.freeze else 1)
    s["half"] += beats
    pair = LEVELS[s["level"] % len(LEVELS)]
    if not building and not opening and alive > 0.3:
        if loud:
            if ear.kick:  # a long bar slams down one front post, and the one across from it
                at = int(ear.beats // 2 % 2)
                s["falling"] += [piece(0, 7 * at, True), piece(0, 14 + 7 * at, True)]
            if s["half"] > 0.5:
                s["half"] = 0.0
                for low in (0, 7, 14 + 7 * int(rng.integers(2))):
                    s["falling"].append(piece(pair[int(rng.integers(2))], low + int(rng.integers(0, 6)), turns=int(rng.integers(4))))
            tall = (s["grid"][:, ::7] > 0).sum(axis=0).max()
            if s["clear"] is None and (ear.snap and s["half"] >= 0 and s["rest"] > 1.4 or tall > 6):
                s["clear"], s["rest"] = [3 if tall > 4 else 1, 0.0], 0.0
        elif s["half"] > 3.0:  # one at a time, down the front
            s["half"] = 0.0
            kind = int(rng.integers(0, 7))
            left = len(s["falling"]) + int(ear.beats) & 1 or rng.random() < 0.5
            s["falling"] += [piece(kind, 0 if left else 6), piece(kind, 20 if left else 13)]
            if (s["grid"][0] > 0).sum() > 20 and s["clear"] is None:
                s["clear"] = [1, 0.0]
    s["rest"] += beats
    twist = h.note and (loud or rng.random() < 0.5)
    for p in list(s["falling"]):
        p["age"] += beats
        if twist and not p["fast"]:
            turned = spin(p["cells"])
            if fits(s["grid"], p, p["row"], turned):
                p["cells"] = turned
        steps = int(s["tick"]) - before
        if p["fast"]:  # slams all the way in under a beat
            goal = ROWS - 1 - int(p["age"] * 9)
            steps = max(0, p["row"] - goal)
        for _ in range(steps):
            if fall(s, p):
                if p["fast"]:
                    s["slam"] = max(s["slam"], 0.6)
                s["falling"].remove(p)
                break
    s["falling"] = s["falling"][-40:]
    if opening and s["packed"] and m.since > 0.9 and s["clear"] is None and m.drops:
        s["clear"], s["packed"] = [4, 0.0], 0

    # --- the picture, one colour a cell ---
    paint = np.array([c[n] for n in NAMES], np.float32)
    grid = s["grid"]
    held = 0.22 + 0.5 * h.level * busy + 0.25 * s["slam"] if loud else 0.30
    if building:
        held = 0.24
    if opening:
        held = 1.0
    view = np.zeros((ROWS, COLS, 3), np.float32)
    full = grid > 0
    view[full] = paint[grid[full] - 1] * (held + 0.8 * s["hot"][full])[:, None]
    view[full] += c["clear"] * (0.45 * np.square(s["hot"][full]))[:, None]
    for p in s["falling"]:
        glow = 1.15 if p["fast"] else 0.65 + 0.5 * h.level
        for r, k in p["cells"]:
            r, k = p["row"] + r, (p["col"] + k) % COLS
            if r < ROWS:
                view[r, k] = paint[p["kind"]] * glow
        if p["fast"]:  # a red streak above it
            top = min(ROWS, p["row"] + 4)
            view[top:, p["col"]] += paint[0] * 0.28
    if s["clear"] is not None:
        rows, age = s["clear"]
        gone = age * 26  # opens from the middle of the front
        view[:rows, away < gone] = 0
        edge = (away < gone) & (away > gone - 11)
        view[:rows, edge] = c["clear"] * (1.0 if opening or loud else 0.6)
        s["clear"][1] += beats
        if gone > 26:
            grid[:-rows] = grid[rows:].copy()
            grid[-rows:] = 0
            s["hot"][:] = 0
            s["hot"][grid > 0] = 0.55  # the pile slumps
            s["clear"] = None
    if s["flip"]:
        view = view[::-1]
    lit = view.reshape(-1, 3)[s["cell"]]
    rgb += lit * (s["solid"] * alive * (m.hero_light if building else m.light))[:, None]
