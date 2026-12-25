"""Semaphore. Two flag wavers stand at opposite ends of the cube, and each arm ends in a flag that is
cut corner to corner into yellow and blue where it crosses the frame. They really spell: one sends
SIGNALZ in the naval alphabet, the other answers MEFJUS, and in the second drop EMPEROR.

Each growl of the bass throws the next letter. An arm whips round leaving its cloth fanned out
behind it, and the letter crosses to the other waver as a dash on one bare edge. The snare turns the
flags over, so yellow and blue swap. The code gets faster: a letter every bar in the intro (with one
waver alone), then half bars, then beats, then half beats.

Breakdown: the lamps go low, the arms drift round trailing long cloth, and the message hangs between
the ends.
First drop: both wavers burst out of the middle with their arms windmilling. After that they trade
letters, walk through each other, turn to a new side, and spin. Second drop: they lie down, one on
the floor and one on the ceiling, with a second pair of arms each and the code at double speed.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Mefjus - Signalz (Emperor Remix)", "artist": "", "bpm": 172, "seconds": 353}
SWATCHES = {"yellow": "#ffc400", "blue": "#0a34ff", "deep": "#0414a0", "paper": "#fff2c4"}

TURN = 2 * np.pi
# Arm positions in eighths, clockwise from straight down
CODE = {"A": (0, 1), "E": (0, 5), "F": (0, 6), "G": (0, 7), "I": (1, 3), "J": (4, 6), "L": (1, 5),
        "M": (1, 6), "N": (1, 7), "O": (2, 3), "P": (2, 4), "R": (2, 6), "S": (2, 7), "U": (3, 5),
        "Z": (6, 7)}


def fresh():
    return {"head": np.array([[0.0, 0.0], [0.0, 0.0]]), "tail": np.zeros((2, 2)), "goal": np.zeros((2, 2)),
            "count": [0, 0], "turn": 0, "since": 9.0, "place": np.array([-1.0, 1.0]), "yaw": 0.0, "pitch": 0.0,
            "flip": 1.0, "dashes": [], "second": 0.0, "steps": 0, "bright": np.ones(2)}


def setup(cube):
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": Place(cube), "w": fresh()}


def throw(w, who, words):
    """The next letter: each arm goes the short way round, the two sharing the work."""
    word = words[who]
    want = np.array(CODE[word[w["count"][who] % len(word)]]) * TURN / 8
    w["count"][who] += 1
    near = [(np.array(o) - w["goal"][who] + np.pi) % TURN - np.pi for o in (want, want[::-1])]
    w["goal"][who] += min(near, key=lambda d: np.abs(d).sum())
    w["bright"][who] = 1.0


def render(f, rgb):
    h, w, c = f.state["hero"], f.state["w"], f.colour
    s = f.state["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        w = f.state["w"] = fresh()
    beats = 0.0 if f.freeze else f.dt / s.span
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, slow):
        w[name] += (to - w[name]) * (1 - np.exp(-beats / slow))

    storm, second = s.storm > 0.5, s.drops >= 2
    floating = s.drive < 0.5 and s.since > 8
    scene = s.scene % 4 if storm else 0
    act = 3 if s.drops else min(2, s.opened // 32)
    words = ("SIGNALZ", "EMPEROR" if second else "MEFJUS")

    # --- the code, and how fast it's sent -----------------------------------------------
    gap = 8.0 if floating else (0.5 if second else 1.0) if storm else (4.0, 2.0, 1.0, 2.0)[act]
    w["since"] += beats
    ready = w["since"] > gap * 0.9
    if s.drop:
        # Burst out of the middle, every arm going right round, the two wavers opposite ways
        w["place"][:] = (-0.05, 0.05)
        w["head"] = w["goal"].copy()
        w["tail"] = w["goal"].copy()
        w["goal"] += np.array([[1.0, 1.0], [-1.0, -1.0]]) * TURN
        w["since"], w["bright"][:] = -3.0, 1.0
    elif alive > 0.3 and ready and (h.note or ear.beat or (floating and w["since"] > gap)):
        w["since"] = 0.0
        w["steps"] += 1
        who = 0 if act == 0 and not storm else w["turn"]
        w["turn"] = 1 - w["turn"]
        both = storm and scene == 3
        for one in ((0, 1) if both else (who,)):
            throw(w, one, words)
            if both:  # the long way round, so the arms spin
                w["goal"][one] += (1 - 2 * one) * TURN / 4
        w["dashes"] = w["dashes"][-5:] + [[0.0, who, float(w["goal"][who][w["steps"] % 2])]]
    if ear.snap and storm:
        w["flip"] = -w["flip"]
    big = s.since < 4
    quick = 1.6 if floating else 0.7 if big else 0.09 if storm else 0.14
    w["head"] += (w["goal"] - w["head"]) * (1 - np.exp(-beats / quick))
    w["tail"] += (w["head"] - w["tail"]) * (1 - np.exp(-beats / (0.8 if big or floating else 0.28)))
    w["bright"] *= np.exp(-beats / (6.0 if floating else 1.6))

    # --- where the wavers stand ------------------------------------------------------------
    bar = ear.beats // 4
    ends = np.array([-1.0, 1.0])
    if storm and scene == 1 and not big:
        ends = ends * (1 - 2 * (bar % 2))  # they walk through each other and back
    w["place"] += (ends - w["place"]) * (1 - np.exp(-beats / (0.55 if big or storm else 2.0)))
    ease("yaw", np.pi / 2 * ((bar // 2) % 4 if storm and scene == 2 else 0), 0.35)
    ease("pitch", np.pi / 2 if storm and second and scene != 2 else 0.0, 0.3 if not s.since < 1 else 0.02)
    ease("second", 1.0 if storm and second else 0.0, 0.3)

    pose = (round(w["yaw"], 3), round(w["pitch"], 3))
    if f.state.get("pose") != pose:  # only work out the view again when the wavers turn
        p = turned(f.cube.xyz, *pose) / np.float32(1.3)
        out = np.maximum(np.abs(p[:, 0]), np.abs(p[:, 1])) > 0.72  # flags are held at arm's length
        f.state.update(pose=pose, view=(p, np.arctan2(-p[:, 0], -p[:, 1]), out))
    p, angle, out = f.state["view"]

    # --- the letter on its way across, one dash on one edge ----------------------------------
    for d in w["dashes"]:
        d[0] += beats / (6.0 if floating else 1.0)
        if d[0] < 1.2:
            go = d[0] * 2.4 - 1.2
            a, b = w["place"][d[1]], w["place"][1 - d[1]]
            along = (p[:, 2] - a) / (b - a if abs(b - a) > 0.2 else 0.2) * 2 - 1
            side = np.cos(angle - (np.round(d[2] / (TURN / 4) - 0.5) + 0.5) * TURN / 4) > 0.72
            dash = (np.abs(along - go) < 0.20) & side & (np.abs(p[:, 2]) < 0.85)
            rgb[dash] += c["paper"] * (0.85 * alive)
    w["dashes"] = [d for d in w["dashes"] if d[0] < 1.2]

    # --- the rope: only the short way between a waver's two flags, so it draws the letter ----
    for who in (0, 1):
        if who == 0 or act or storm:
            one, two = w["head"][who]
            apart = (two - one + np.pi) % TURN - np.pi
            rope = np.flatnonzero(out & (np.abs(p[:, 2] - w["place"][who]) < 0.06))
            off = np.abs((angle[rope] - one - apart / 2 + np.pi) % TURN - np.pi)
            rope = rope[off < abs(apart) / 2]
            rgb[rope] += c["deep"] * (alive * (0.25 + 0.6 * ear.thump * s.drive))
    rgb *= s.light

    # --- the flags -----------------------------------------------------------------------------
    growl = h.level
    half = 0.24 + (0.05 if floating else 0.16 * h.pitch + 0.08 * growl)
    deep = 0.42 if storm else 0.32
    limit = 2.2 if big else 1.1
    for who in (0, 1):
        if who == 1 and not act and not storm:
            continue
        lit = alive * s.hero_light * (0.45 if floating else 0.40 + 0.35 * growl + 0.45 * w["bright"][who])
        z = p[:, 2] - w["place"][who]
        cloth = np.flatnonzero(out & (np.abs(z) < deep))  # only these few lights need the sums
        z, bearing = z[cloth], angle[cloth]
        for arm in (0, 1):
            head = float(w["head"][who][arm])
            lag = float(np.clip(w["tail"][who][arm] - head, -limit, limit))
            for twin in ((0, 1) if w["second"] > 0.5 else (0,)):
                off = (bearing - head - twin * np.pi + np.pi) % TURN - np.pi
                way = -1.0 if lag < 0 else 1.0
                back = off * way  # how far behind the pole, along the swing
                flag = np.abs(off) < half
                split = off / half + z / deep * (1 if arm else -1)
                yellow = flag & (split * w["flip"] > 0.06)
                blue = flag & (split * w["flip"] < -0.06)
                rgb[cloth[yellow]] = c["yellow"] * lit * 1.15
                rgb[cloth[blue]] = c["blue"] * lit * 1.3
                if abs(lag) > 0.06:  # cloth still in the air, in pleats
                    fan = (back >= half) & (back < half + abs(lag))
                    fan &= (back * 5.5) % 1.0 > 0.35
                    rgb[cloth[fan]] = (c["blue"] if who == 0 else c["yellow"]) * lit * 0.7
