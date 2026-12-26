"""A coconut shy. Eight shaggy brown coconuts sit in teal cups on the corners, and most of the
frame is dark. Every knock in the tune is a hard cream ball that whips along an edge and raps
one, tok, so it glows and rocks and the ball skitters back. In the breakdown they only sway.
The drop knocks all eight out of their cups: they bounce down the posts and roll round the floor,
split so the white shows. Next scene they fly up and down in pairs and clack together in the
middle, and then the whole cube is one huge coconut, cracked open along a turning line of white meat.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "KNOCKIN", "artist": "Rova", "bpm": 175.0, "seconds": 137}
SWATCHES = {"husk": "#a8420c", "hair": "#3d1203", "cream": "#fff0cc", "cup": "#00a79a", "hot": "#ff8a2a"}
KNOBS = {"balls": Knob(1.0, 0, 1.5), "shag": Knob(0.5, 0, 0.9)}
PADS = {"throw": Pad("fire", "cream"), "knock off": Pad("hold", "husk")}
AIM = (6, 1, 3, 4, 7, 0, 2, 5)  # which coconut the next ball goes for
FLOOR = (0, 1, 5, 4)  # the bottom corners in walking order


def setup(cube):
    at = Place(cube)
    corner = np.asarray(cube.corner_xyz, np.float32)
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "at": at, "xyz": np.array(cube.xyz, np.float32),
            "corner": corner, "cup": np.clip(1.5 - 1.5 * np.abs(at.gaps.min(axis=1) * 2.6 - 0.60) / 0.09, 0, 1).astype(np.float32),
            "balls": [], "thrown": 0, "square": np.square(cube.xyz).sum(axis=1).astype(np.float32), "glow": np.zeros(8), "rock": np.full(8, 9.0), "way": np.zeros((8, 3)),
            "loose": 0.0, "clock": 0.0, "roll": 0.0, "turn": 0.0, "crack": 0.0,
            "husk": np.zeros(cube.n, np.float32), "hot": np.zeros(cube.n, np.float32),
            "cream": np.zeros(cube.n, np.float32), "shag": -1.0, "hair": None, "seen": np.zeros(8), "fell": 99.0}


def near(m, points, r):
    """For each point, the lights within r metres of it and how far away they are."""
    p = np.asarray(points, np.float32).reshape(-1, 3)
    d2 = (-2 * p) @ m["xyz"].T
    d2 += m["square"]
    d2 += np.square(p).sum(axis=1)[:, None]
    out = []
    for row in d2:
        k = np.flatnonzero(row < r * r)
        out.append((k, np.sqrt(np.maximum(row[k], 0))))
    return out


def loose_places(m, scene):
    """Where the eight coconuts are once they are off their cups."""
    c, beat = m["corner"] * 0.93, m["clock"]
    out = c.copy()
    if scene == 1:  # pairs on each post, meeting in the middle on the beat, posts taking turns
        for i in range(8):
            turn = beat + (0.5 if FLOOR.index(i & 5) % 2 else 0.0)
            out[i, 1] = np.sign(c[i, 1]) * (0.22 + 0.95 * abs(np.sin(np.pi * turn)))
        return out
    for i in range(8):
        k = FLOOR.index(i & 5)
        if i & 2:  # from the top: down its post and bouncing, two on the beat and two off it
            u = (beat + 0.5 * (k % 2)) % 1.0
            high = 0.85 + 1.2 * np.exp(-m["fell"] / 3)
            y = -1.0 + high * 4 * u * (1 - u)
            out[i, 1] = min(y, 1.3) if m["fell"] > 1 else 1.3 - 2.3 * m["fell"] ** 2
        else:  # rolling round the floor
            s = (k + m["roll"]) % 4
            a, b = FLOOR[int(s)], FLOOR[(int(s) + 1) % 4]
            out[i] = c[a] + (c[b] - c[a]) * (s % 1)
    return out


def render(f, rgb):
    m, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, xyz, beats = s.ear, m["xyz"], f.dt / s.span
    if f.discontinuity:
        m["balls"].clear()
        m["loose"], m["fell"], m["seen"][:] = 0.0, 99.0, 0.0
    alive = min(1.0, 4 * f.energy)
    m["clock"] += beats
    if ear.beat:
        m["clock"] += 0.5 * (round(m["clock"]) - m["clock"])
    m["fell"] += beats
    m["rock"] += beats
    m["glow"] *= np.exp(-beats / 0.7)
    m["seen"] *= np.exp(-beats / 14)
    m["crack"] = max(m["crack"] * np.exp(-beats / 0.5), ear.crack)
    m["roll"] += beats * 0.25 * (-1 if f.reverse else 1)
    m["turn"] += beats * 0.13
    off = s.storm > 0.6 or f.pad["knock off"].held
    if s.drop or f.pad["knock off"].pressed:
        m["fell"], m["loose"], m["glow"][:] = 0.0, 1.0, 1.0
    m["loose"] += (off - m["loose"]) * (1 - np.exp(-beats / (0.3 if off else 2.0)))
    loose = m["loose"]
    scene = (2 * max(0, s.drops - 1) + max(0, s.scene)) % 3 if s.drops else 0
    whole = scene == 2 and loose > 0.5

    # --- a ball for every knock -----------------------------------------------------
    if h.note or f.pad["throw"].pressed:
        i = AIM[m["thrown"] % 8]
        axis = (m["thrown"] // 2 + m["thrown"] // 8) % 3
        way = np.zeros(3)
        way[axis] = -np.sign(m["corner"][i, axis])
        m["balls"] = m["balls"][-4:] + [[0.0, i, way, False]]
        m["thrown"] += 1

    # --- the coconuts --------------------------------------------------------------
    place = m["corner"] * 0.96
    for i in range(8):
        r = m["rock"][i]
        if r < 5:
            place[i] = place[i] - m["way"][i] * 0.30 * np.exp(-r / 1.4) * np.sin(2 * np.pi * r)
    if s.drive < 0.5:  # a breakdown: they sway in their cups
        place[:, 0] += 0.10 * np.sin(np.pi / 4 * m["clock"] + np.arange(8))
    if loose > 0.01:
        place = place + (loose_places(m, scene) - place) * loose
    if m["shag"] != f.knob["shag"]:
        m["shag"], m["hair"] = f.knob["shag"], np.where(g.grain > f.knob["shag"], 1.0, 0.16).astype(np.float32)
    hair = m["hair"]
    # At the start only the ones that have been hit are there. Later all eight sit in the dark.
    there = np.clip(0.28 + 0.05 * min(6, s.opened // 16) + m["seen"] * 0.55, 0, 1) * alive
    there = there + (1.0 - there) * loose
    husk, hot, cream = m["husk"], m["hot"], m["cream"]
    husk[:], hot[:], cream[:] = 0, 0, 0
    big = 0.43 + 0.10 * loose
    if not whole:
        for i, (k, d) in enumerate(near(m, place, big)):
            lit = m["glow"][i]
            meat = np.clip((0.30 + 0.10 * m["crack"] - d) * 25, 0, 1) * loose
            body = np.clip((big - d) * 25, 0, 1) * (1 - meat)
            husk[k] += body * hair[k] * (there[i] * (0.75 + 0.35 * ear.thump * s.drive))
            hot[k] += body * lit * 0.8
            cream[k] += meat * (0.65 + 0.4 * lit + 0.3 * ear.thump)
    else:  # the whole cube is one coconut, and the crack through it opens on the snare
        a, b = m["turn"], 0.75
        n = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)], np.float32)
        d = np.abs(xyz @ n) - 0.05 - 0.24 * m["crack"]
        cream += np.clip(d * 25, 0, 1) * np.clip((0.22 - d) * 25, 0, 1) * 0.95
        husk += np.clip((d - 0.22) * 25, 0, 1) * np.clip((0.66 - d) * 25, 0, 1) * hair * (0.7 + 0.4 * ear.thump)
    # The cups. They stay where they are, empty, when the coconuts have gone
    cup = m["cup"] * alive * (0.20 + 0.30 * min(1, s.opened / 64) + 0.45 * ear.thump * s.drive)
    dim = float(s.light * (1 - 0.35 * h.shine))
    cup = cup * ((0.25 if whole else 1.0) * dim)
    husk *= dim
    hot *= dim
    cream *= dim

    # --- the balls, on top ----------------------------------------------------------
    for ball in m["balls"]:
        ball[0] += beats
        age, i, way, hit = ball
        if age >= 0.12 and not hit:
            ball[3] = True
            m["glow"][i] = m["seen"][i] = 1.0
            m["rock"][i], m["way"][i] = 0.0, way
        away = 1.5 - 1.05 * age / 0.12 if age < 0.12 else 0.45 + 1.25 * (1 - np.exp(-(age - 0.12) / 0.6))
        fade = np.clip((2.0 - age) / 1.2, 0, 1)
        if fade <= 0:
            continue
        k, d = near(m, m["corner"][i] + way * away, 0.19 * f.size)[0]
        cream[k] += np.clip((0.19 * f.size - d) * 25, 0, 1) * (fade * 1.4 * f.knob["balls"] * s.hero_light)
        if ball[3] and age < 0.5:  # tok: the bruise where it struck
            k, d = near(m, m["corner"][i] * 0.96 + way * 0.3, 0.24)[0]
            cream[k] += np.clip((0.24 - d) * 20, 0, 1) * ((1 - 2 * age) * 1.3 * s.hero_light)
    m["balls"] = [x for x in m["balls"] if x[0] < 2.0]
    for j in range(3):
        rgb[:, j] += c["husk"][j] * husk + c["hot"][j] * hot + c["cream"][j] * cream + c["cup"][j] * cup
    f.light("throw", c["cream"], 0.3 + 0.7 * h.shine)
