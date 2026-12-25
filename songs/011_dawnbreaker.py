"""Dawnbreaker: night is a skin stretched over the cube, and it tears along one edge.

Seam   One edge alone glows. Every bar the rip jolts wider, two ragged white-hot lips crawling away
       from it. Ahead of them the corners are still indigo night, behind them there is nothing.
       After eight bars the night heals and tears along another edge.
Crack  The lead synth. Each note splits the night: a filament bolts from an end of the seam along
       three edges, low notes round one end, high notes round the other, white head and rose scar.
Break  The night is whole again: a few cold stars, and one hairline of dawn that swells as the lead holds.
Drop   The seam blazes alone. Each kick throws one leaning blade of fire round one side of the cube,
       each snare throws one round the other, embers skipping between them, and the rest is black.
       Then the sun sits in the seam and two thin violet flaps of torn sky swing past it. Then the
       night is dragged off by one corner: a slanting sheet jerks down a step a beat, and only the
       corners it hasn't reached are still violet.
Again  As the drop runs on, and in the second one, blades leave two opposite posts, one along the top
       and one along the floor, and the post where they meet goes white. The corner sheets come from both
       ends. Last, the rose turns to blue morning, and the sun leaves its seam and crosses the cube.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers, inside, skin

API = 1
SONG = {"title": "Dawnbreaker (Subsonic Remix)", "artist": "Metrik", "bpm": 174, "seconds": 226}
SWATCHES = {"night": "#2408a0", "violet": "#7a18ff", "rose": "#ff1450", "ember": "#ff3000",
            "gold": "#ff9410", "hot": "#fff0c4", "sky": "#1e90ff"}
HALF = 1.3
SEAMS = (3, 4, 11, 0)  # upright, lying on top, lying across, the far upright


def zigzag(v):
    return 2 * np.abs(v % 1.0 - 0.5)


def paint(rgb, colour, light):
    """Most of the cube is dark, so only touch what's lit."""
    on = np.flatnonzero(light > 0.004)
    rgb[on] += colour * light[on, None]


def setup(cube):
    p = cube.xyz
    far, ends, line = [], [], []
    for axis in (1, 0, 2):
        a, b = [i for i in range(3) if i != axis]
        for sa, sb in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            gap = np.hypot(p[:, a] - sa * HALF, p[:, b] - sb * HALF)
            v = p[:, axis]
            line.append((gap < 0.2).astype(np.float32))
            # torn paper: big teeth, small teeth, different on every edge
            far.append(gap + 0.34 * zigzag(v * 0.9 + 0.3 * len(far)) + 0.16 * zigzag(v * 2.7 + 0.17) - 0.2)
            signs = np.zeros(3)
            signs[a], signs[b] = sa, sb
            pair = []
            for e in (-1, 1):
                signs[axis] = e
                pair.append(int(np.abs(cube.corner_xyz - signs * HALF).sum(axis=1).argmin()))
            ends.append((axis, pair))
    near = cube.corner_xyz[np.linalg.norm(p[:, None] - cube.corner_xyz[None], axis=2).argmin(axis=1)]
    return {"round": 2 * HALF - p[:, 0] - p[:, 2],  # metres from the seam, going round either side
            "right": p[:, 0] > p[:, 2], "slant": p.sum(axis=1) / np.sqrt(3), "nook": near.sum(axis=1) / np.sqrt(3),
            "teeth": 0.13 * zigzag(p[:, 1] * 2.3 + 0.2), "embers": Walkers(cube, 5),
            "hero": Hero("lead", 300, 900), "score": Score(), "at": Place(cube), "p": p,
            "far": np.array(far, np.float32), "ends": ends, "line": np.array(line), "cracks": [], "rips": [], "pull": 0.0, "landed": 0,
            "wide": 0.0, "seam": 3, "jolt": 0.0, "count": 0, "swing": 0.0, "sun": 0.0, "dawn": 0.0, "beats": 0.0}


def path(cube, ends, high, side):
    """Three edges running from one end of the seam away to the far side."""
    axis, pair = ends
    bit = (4, 2, 1)
    u, v = [bit[i] for i in range(3) if i != axis]
    if side:
        u, v = v, u
    a = pair[high]
    return [cube.route(a, a ^ u), cube.route(a ^ u, a ^ u ^ v), cube.route(a ^ u ^ v, a ^ u ^ v ^ bit[axis])]


def render(f, rgb):
    m, c, g = f.state, f.colour, f.state["at"]
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats, p = s.ear, f.dt / s.span, m["p"]
    if f.discontinuity:
        m["cracks"].clear(), m["rips"].clear()
        m["wide"] = 0.0
    alive, storm, calm = min(1.0, 3 * f.energy), s.storm, 1 - s.drive
    # after the first drop the heavy verses burn nearly as hard as the chorus
    storm = min(1.0, storm * (1.6 if s.drops else 1.0)) if storm > 0.02 else 0.0
    m["beats"] += beats
    m["jolt"] *= np.exp(-beats / 0.6)
    # a long drop grows up: one tear, then two, then full morning
    age = s.drops + s.scene // 4 if s.drops else 0
    turn, third = age >= 2, age >= 3
    scene = s.scene % 4 if s.drops else 0
    far = m["far"]

    # --- the night, and the seam that opens a jolt at a time -------------------------------
    bar = ear.beats // 4
    seam = SEAMS[bar // 8 % 4] if storm < 0.4 else m["seam"]
    if seam != m["seam"]:
        m["seam"], m["wide"] = seam, 0.0
    if ear.beat and ear.beats % 4 == 0:
        m["jolt"] = 1.0
    goal = 0.25 + 0.42 * (bar % 8) if s.drive > 0.4 else 0.12 + 0.5 * h.held
    m["wide"] += (goal - m["wide"]) * (1 - np.exp(-beats / 0.22))
    d = far[m["seam"]] - m["wide"]
    quiet = 0.75 * alive * (1 - storm)
    if quiet > 0.01:
        lip = skin(d + 0.04, 0.10 + 0.08 * m["jolt"])
        burn = np.where(d < 0, np.clip(1 + d / 0.24, 0, 1), 0)
        beat = s.drive * ear.thump
        paint(rgb, c["ember"], burn * quiet * (0.35 + 0.5 * beat))
        paint(rgb, c["hot"], lip * quiet * (0.45 + 0.35 * beat + 0.6 * m["jolt"]))
        paint(rgb, c["gold"], m["line"][m["seam"]] * quiet * (0.25 + 0.25 * beat + 0.5 * h.shine * calm))
        skinned = (far[m["seam"]] > 2.9) * (d > 0.1) * g.corner * (0.16 + 0.16 * s.drive * ear.crack)
        paint(rgb, c["night"], skinned * quiet)
        star = (g.grain > 0.982) * np.square(np.sin(0.35 * m["beats"] + 60 * g.lane + 900 * g.grain))
        paint(rgb, c["sky"], star * (d > 0.1) * calm * quiet * 0.8)

    # --- the night comes off ---------------------------------------------------------------
    if s.drop:
        m["landed"] = ear.beats
        m["rips"], m["seam"], m["cracks"] = [], 3, []
    if storm > 0.05:
        low, high = (c["rose"], c["gold"]) if not third else (c["sky"], c["gold"])
        if scene == 0:
            # blades: kick to one side, snare to the other, both at once as it lands
            if s.drop:
                m["rips"] = [[0.0, True], [0.0, False]]
            elif (ear.beat or ear.snap) and (not m["rips"] or m["rips"][-1][0] > 0.8):
                m["count"] += 1
                m["rips"] = m["rips"][-1:] + [[0.0, bool(m["count"] % 2)]]
            for blade in m["rips"]:
                blade[0] += beats
                gone, right = blade
                side = m["right"] == right
                head = 5.4 * (1 - np.exp(-gone / 1.0))
                fade = np.clip(2.3 - gone, 0, 1) * storm
                lean = 0.38 * p[:, 1] * (1 if right else -1) + m["teeth"]
                shots = [(m["round"], g.up > 0.5, high), (4 * HALF - m["round"], g.up <= 0.5, low)] if turn \
                    else [(m["round"], True, high if right else low)]
                for way, half, colour in shots:
                    q = way + lean - head  # below 0 the blade has arrived
                    cut = inside(np.abs(q + 0.42) - 0.42, 0.02) * side * half
                    paint(rgb, colour, cut * fade)
                    paint(rgb, c["hot"], inside(np.abs(q + 0.06) - 0.09) * side * half * fade)
                if turn and head > 2 * HALF:  # they meet on the post halfway round
                    hit = np.exp(-(gone - 0.66) / 0.3) * storm
                    paint(rgb, c["hot"], (np.abs(m["round"] - 2 * HALF) < 0.35) * side * g.post * hit)
            m["rips"] = [k for k in m["rips"] if k[0] < 2.3]
            blaze = max(np.exp(-s.since / 2.0), 0.3 + 0.5 * ear.thump)
            paint(rgb, c["ember"], m["line"][3] * storm * blaze)
            paint(rgb, c["hot"], m["line"][3] * storm * np.exp(-s.since / 1.2))
            m["embers"].move(beats * (0.2 + 0.8 * ear.thump))
            paint(rgb, c["gold"], m["embers"].light(0.2).max(axis=1) * storm)
        elif scene == 2:
            # the night dragged off by a corner, a jerk a beat, eight beats to cross
            step = (ear.beats - m["landed"]) % 8
            m["pull"] = step if step == 0 else m["pull"] + (step - m["pull"]) * (1 - np.exp(-beats / 0.12))
            level = 2.35 - m["pull"] * (0.36 if turn else 0.62)
            still = np.abs(m["nook"]) < level - 0.2 if turn else m["nook"] < level - 0.2
            paint(rgb, c["violet"], still * g.corner * storm * (0.35 + 0.4 * ear.crack))
            for sign, colour in ((1, high), (-1, low))[:2 if turn else 1]:
                q = sign * m["slant"] - level + m["teeth"]
                paint(rgb, colour, inside(np.abs(q - 0.24) - 0.24) * storm)
                paint(rgb, c["hot"], inside(np.abs(q) - 0.07) * storm)

        # the sun in the seam, or crossing the cube once it's morning
        m["sun"] += beats
        if scene in (1, 3):
            way = -np.cos(m["sun"] * np.pi / 16) if third or scene == 3 else 1.0
            centre = np.array([HALF * way, 0.5 * np.sin(m["sun"] * np.pi / 8), HALF * way])
            size = 0.95 + 0.25 * ear.thump
            ball = np.sqrt(np.square(p - centre).sum(axis=1)) - size
            disc = inside(ball, 0.03)
            paint(rgb, c["gold"], disc * storm * (0.35 + 0.35 * ear.thump))
            paint(rgb, c["hot"], skin(ball, 0.09) * storm * 0.9)
            # flaps of torn sky, hinged on the posts either side of the seam
            m["swing"] += ((ear.beats // 2 % 2) - m["swing"]) * (1 - np.exp(-beats / 0.35))
            for sx, sz, way in ((1, -1, 1), (-1, 1, -1)):
                angle = way * (0.25 + 1.0 * m["swing"]) + (np.pi / 4)
                nx, nz = np.cos(angle), np.sin(angle)
                off = (p[:, 0] - sx * HALF) * nx + (p[:, 2] - sz * HALF) * nz
                flap = inside(np.abs(off + 0.35 * p[:, 1] * way) - 0.11, 0.02)
                paint(rgb, c["violet"], flap * storm * 0.9)
                paint(rgb, c["hot"], flap * disc * storm)
    rgb *= s.light

    # --- the lead cracks what's left -------------------------------------------------------
    if h.note:
        m["count"] += 1
        m["cracks"] = (m["cracks"][-1:] if storm < 0.4 else []) + [[0.0, path(f.cube, m["ends"][m["seam"]], int(h.pitch > 0.45), m["count"] % 2)]]
    if m["cracks"]:
        glow = np.zeros(f.cube.n, np.float32)
        scar = np.zeros(f.cube.n, np.float32)
        for k in m["cracks"]:
            k[0] += beats
            head = 3.0 * (1 - np.exp(-k[0] / 0.7)) * 1.02
            fade = np.clip(1.25 - k[0] / (2.0 + 1.5 * calm), 0, 1)
            for i, (pixels, along) in enumerate(k[1]):
                back = head - i - along
                on = back > 0
                glow[pixels] = np.maximum(glow[pixels], on * np.clip(1.25 - back / 0.25, 0, 1) * fade)
                scar[pixels] = np.maximum(scar[pixels], on * np.clip(1 - back / 0.45, 0, 1) * fade)
        m["cracks"] = [k for k in m["cracks"] if k[0] < 5.5]
        keep = s.hero_light * alive * (1 - 0.25 * storm)
        rgb *= (1 - 0.7 * np.maximum(glow, scar) * keep)[:, None]
        paint(rgb, c["rose"], scar * keep * 0.8)
        paint(rgb, c["hot"], glow * keep)
