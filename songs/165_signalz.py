"""Semaphore. Two flag wavers stand at opposite ends of the cube, and each arm ends in a flag that is
cut corner to corner into yellow and blue where it crosses the frame. They really spell: one sends
SIGNALZ in the naval alphabet, the other answers MEFJUS, and in the second drop EMPEROR.

Each growl of the bass throws the next letter. An arm whips round leaving its cloth fanned out
behind it, and the letter crosses to the other waver as a dash on one bare edge. The snare turns the
flags over, so yellow and blue swap. The code gets faster: a letter every bar in the intro (with one
waver alone), then half bars, then beats, then half beats.

Breakdown: night signalling. The cloth goes and each arm carries one paper lamp, trailing a
long blue wake, and the one who is sending draws the whole letter in blue. When the beat is back but the chorus isn't, both wavers send the same letter, mirrored.
First drop: one flag as big as the cube, cut corner to corner, on one end and then the other, beat
by beat. Then the wavers burst out of the middle, trade letters, walk through each other (paper where
their flags overlap) and string two sheets across the cube that tilt with each letter. Second drop:
yellow lines on the floor, blue ones on the ceiling, and four corner brackets between
them, two rising and two hanging, that change places on the beat. Then the wavers lie
on the floor and the ceiling with a second pair of arms each and the code at double speed.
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
            "flip": 1.0, "dashes": [], "second": 0.0, "steps": 0, "burst": False, "bright": np.ones(2)}


def setup(cube):
    q = cube.xyz.astype(np.float32) / np.float32(1.3)
    return {"still": (q, np.arctan2(-q[:, 0], -q[:, 1])), "hero": Hero("bass", 60, 260), "score": Score(), "at": Place(cube), "w": fresh()}


def throw(w, who, words):
    """The next letter: each arm goes the short way round, the two sharing the work."""
    word = words[who]
    want = np.array(CODE[word[w["count"][who] % len(word)]]) * TURN / 8
    w["count"][who] += 1
    near = [(np.array(o) - w["goal"][who] + np.pi) % TURN - np.pi for o in (want, want[::-1])]
    w["goal"][who] += min(near, key=lambda d: np.abs(d).sum())
    w["bright"][who] = 1.0


def giant(f, rgb, p, angle, s, second, alive):
    """The first four beats of a drop: a flag the size of the cube, and most of the rest black."""
    c, beat = f.colour, int(s.since)
    gone = s.since % 1.0
    lit = alive * (1.0 - 0.35 * gone)
    snap = np.exp(-4 * gone)  # the cloth cracks out along the frame and pulls back
    if not second:  # one end, then the other, the colours changing places every second beat
        end = p[:, 2] * (1 if beat % 2 == 0 else -1) > 0.30 - 0.60 * snap
        cut = np.sin(angle - TURN / 8) * (1 if beat < 2 else -1)
        rgb[end & (cut > 0.08)] = c["yellow"] * lit
        rgb[end & (cut < -0.08)] = c["blue"] * lit * 1.3
        rgb[end & (np.abs(cut) < 0.05)] = c["paper"] * lit
    else:  # brackets on the corners, two standing and two hanging, changing places
        tall = 0.35 * snap
        x, y, z = p.T
        side = (x * z > 0) == (beat % 2 == 0)
        near = np.minimum(np.abs(x), np.abs(z)) > 0.46 - 0.20 * snap
        low, high = side & near & (y < 0.05 + tall), ~side & near & (y > -0.05 - tall)
        rgb[low] = c["yellow"] * lit
        rgb[high] = c["blue"] * lit * 1.3
        # between them the ground lies in one yellow line each side and the top in one blue line each way
        rgb[(y < -0.72) & (np.abs(x) < 0.72) & ~low] = c["yellow"] * lit
        rgb[(y > 0.72) & (np.abs(z) < 0.72) & ~high] = c["blue"] * lit * 1.3
        rgb[(low & (y > -0.07 + tall)) | (high & (y < 0.07 - tall))] = c["paper"] * lit


def sheets(f, rgb, p, w, shine, growl, late):
    """Two sheets strung right through the cube. Each letter tilts them; paper where they cross."""
    c, half = f.colour, (0.13 if late else 0.10) + 0.10 * growl
    seen = np.zeros(len(p), np.int8)
    for who, flat in ((0, p[:, 0]), (1, p[:, 2])):
        a = w["head"][who][0]
        off = (flat * np.cos(a) - p[:, 1] * np.sin(a)) * w["flip"]
        lit = shine * (0.45 + 0.3 * growl + 0.35 * w["bright"][who])
        rgb[(off > 0.015) & (off < half)] = c["yellow"] * lit
        rgb[(off < -0.015) & (off > -half)] = c["blue"] * lit * 1.3
        seen += np.abs(off) < half
    rgb[seen == 2] = c["paper"] * shine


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

    storm, second = s.storm > 0.42, s.drops >= 2
    floating = s.drive < 0.5 and s.since > 8 and (s.calm > 6 or not s.drops)  # not for a drum fill
    big = s.since < 4   # the cube-sized flags
    burst = 4 <= s.since < 8
    rally = storm and s.storm < 0.7 and s.since > 24  # the beat without the chorus
    late = storm and s.scene >= 4
    order = ("trade", "strung", "spin", "walk") if second else ("trade", "walk", "strung", "spin")
    scene = "rally" if rally else order[s.scene % 4] if storm else "trade"
    strung = scene == "strung" and not big and not burst
    lamps = floating and s.drops > 0
    act = 3 if s.drops else min(2, s.opened // 32)
    words = ("SIGNALZ", "EMPEROR" if second else "MEFJUS")

    # --- the code, and how fast it's sent -----------------------------------------------
    gap = 8.0 if floating else (0.5 if second else 1.0) if storm else (4.0, 2.0, 1.0, 2.0)[act]
    w["since"] += beats
    ready = w["since"] > gap * 0.9
    if s.drop:
        w["burst"], w["since"], w["dashes"], w["flip"] = True, -7.0, [], 1.0
    if w["burst"] and s.since >= 4:
        w["burst"] = False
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
        both = scene in ("spin", "rally", "strung")
        for one in ((0, 1) if both else (who,)):
            throw(w, one, words)
            if scene == "spin":  # the long way round, so the arms spin
                w["goal"][one] += (1 - 2 * one) * TURN / 4
        if scene == "rally":  # the same letter in the mirror
            turn = -w["goal"][0] - w["goal"][1]
            w["goal"][1] += (turn + np.pi) % TURN - np.pi
        else:
            to = float(w["goal"][who][w["steps"] % 2])
            new = [[-0.3 * k, who, to + k * TURN / 4] for k in range(3 if late else 1)]  # later, three in a row
            w["dashes"] = w["dashes"][-6:] + new
    if ear.snap and storm:
        w["flip"] = -w["flip"]
    if h.note and storm:
        w["bright"] = np.maximum(w["bright"], 0.7)  # every growl shows, letter or not
    quick = 1.6 if floating else 0.7 if burst else 0.09 if storm else 0.14
    w["head"] += (w["goal"] - w["head"]) * (1 - np.exp(-beats / quick))
    w["tail"] += (w["head"] - w["tail"]) * (1 - np.exp(-beats / (0.8 if burst or floating else 0.28)))
    w["bright"] *= np.exp(-beats / (6.0 if floating else 1.6))

    # --- where the wavers stand ------------------------------------------------------------
    bar = ear.beats // 4
    ends = np.array([-1.0, 1.0])
    if scene == "walk" and not burst and not big:
        ends = ends * (1 - 2 * (bar % 2))  # they walk through each other and back
    w["place"] += (ends - w["place"]) * (1 - np.exp(-beats / (0.55 if storm else 2.0)))
    ease("yaw", np.pi / 2 * (1 if rally else (bar // 2) % 4 if scene == "spin" else 1 if late else 0), 0.35)
    ease("pitch", np.pi / 2 if storm and second and scene in ("trade", "walk") else 0.0, 0.3 if not s.since < 1 else 0.02)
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
        if 0 <= d[0] < 1.2:
            go = d[0] * 2.4 - 1.2
            a, b = w["place"][d[1]], w["place"][1 - d[1]]
            along = (p[:, 2] - a) / (b - a if abs(b - a) > 0.2 else 0.2) * 2 - 1
            side = np.cos(angle - (np.round(d[2] / (TURN / 4) - 0.5) + 0.5) * TURN / 4) > 0.72
            dash = (np.abs(along - go) < (0.32 if lamps else 0.20)) & side & (np.abs(p[:, 2]) < 0.85)
            rgb[dash] += c["paper"] * (0.85 * alive)
    if big:
        rgb[:] = 0
    w["dashes"] = [d for d in w["dashes"] if d[0] < 1.2]

    # --- the rope: only the short way between a waver's two flags, so it draws the letter ----
    for who in (0, 1):
        if (who == 0 or act or storm) and not big and not strung:
            one, two = w["head"][who]
            apart = (two - one + np.pi) % TURN - np.pi
            rope = np.flatnonzero(out & (np.abs(p[:, 2] - w["place"][who]) < (0.14 if storm else 0.08 if lamps else 0.06)))
            off = np.abs((angle[rope] - one - apart / 2 + np.pi) % TURN - np.pi)
            rope = rope[off < abs(apart) / 2]
            if lamps:  # the waver who is sending draws the whole letter in blue light, then lets it sink
                rgb[rope] += c["blue"] * (alive * (0.05 + 0.95 * w["bright"][who]))
            elif storm:  # solid, so the letter reads from the back of the crowd
                rgb[rope] += c["blue"] * (alive * (0.45 + 0.35 * w["bright"][who]))
            else:
                rgb[rope] += c["deep"] * (alive * (0.25 + 0.6 * ear.thump * s.drive))
    rgb *= s.light

    growl = h.level
    shine = alive * min(s.hero_light, 2 * s.light) * (0.7 if rally else 1.0)
    if big:
        giant(f, rgb, *f.state["still"], s, second, alive)
        return
    if strung:
        sheets(f, rgb, p, w, shine, growl, late)
        return
    # --- the flags -----------------------------------------------------------------------------
    half = (0.34 if storm and not second else 0.24) + (0.02 if lamps else 0.05 if floating else 0.16 * h.pitch + 0.08 * growl)
    deep = 0.26 if lamps else (0.34 if second else 0.44) + 0.22 * growl if storm else 0.32  # the growl lets the cloth out
    limit = 2.2 if burst or lamps else 1.1
    taken = np.zeros(len(rgb), bool)
    for who in (0, 1):
        if who == 1 and not act and not storm:
            continue
        lit = shine * (0.45 if floating else 0.40 + 0.35 * growl + 0.45 * w["bright"][who])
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
                if lamps:
                    rgb[cloth[flag]] = c["paper"] * min(1.0, lit * 2.0)
                    fan = (back >= half) & (back < half + abs(lag))
                    rgb[cloth[fan]] = c["deep"] * lit * 1.3
                    continue
                rgb[cloth[yellow]] = c["yellow"] * lit * 1.15
                rgb[cloth[blue]] = c["blue"] * lit * 1.3
                mine = cloth[flag]
                if who:
                    rgb[mine[taken[mine]]] = c["paper"] * lit  # both flags at once
                else:
                    taken[mine] = True
                if abs(lag) > 0.06:  # cloth still in the air, in pleats
                    fan = (back >= half) & (back < half + abs(lag))
                    fan &= (back * 5.5) % 1.0 > 0.35
                    rgb[cloth[fan]] = (c["blue"] if who == 0 else c["yellow"]) * lit * 0.7
