"""Mythos: an old star map that turns out to be alive.

The constellation. In the intro a silver point draws a figure on a black sky, edge by edge,
leaving a star at each joint. The bass makes the stars it has already set flare.
The eyes. When the figure is nearly done two eyes open beside one top corner, look about and
blink. In the black before the drop they're the only thing left.
The beast. At the drop one enormous red mouth bites the frame at a single top corner, its teeth
cut out in black, and everything it isn't touching is dark. You only see the legs that carry its
weight: a diagonal pair slams down in violet, shoots up the posts and sinks, while the lifted
feet are nothing but claws, points of starlight moving in the black. Snares run a single vertebra
down its spine. It prowls, gallops one side against the other after a comet, goes back to bare
stars, then rears up on two legs.
The second time it's a hydra, jade instead of violet, and it has no legs. Its coils are flat
bodies writhing through the cube, seen only where the frame cuts them, and they burn gold where
two of them cross. The growls come from one head, then another.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Mythos", "artist": "InsideInfo/Mefjus", "bpm": 172, "seconds": 312}
SWATCHES = {"ink": "#2434c8", "star": "#e6efff", "nebula": "#7a22ff", "jade": "#00c878",
            "throat": "#ff0c04", "eye": "#ffd21a"}
KNOBS = {"growl": Knob(1.0, 0, 1.5), "beast": Knob(1.0, 0.2, 1.5), "stars": Knob(1.0, 0, 1.5)}
PADS = {"roar": Pad("fire", "throat"), "stamp": Pad("fire", "nebula"), "eyes": Pad("hold", "eye")}

# Corners count x, y, z as bits 4, 2, 1. The pen goes round the frame, then fills in the ribs.
FIGURE = ((4, 6), (6, 2), (2, 0), (0, 1), (1, 3), (3, 7), (7, 5), (5, 4), (4, 0), (2, 3), (1, 5), (6, 7))
CUTS = (0.62, 0.36, 0.55, 0.42, 0.66, 0.35, 0.58, 0.40, 0.55, 0.64, 0.38, 0.5)
HEADS = (7, 6, 2, 3)  # the top corners, going round
STEPS = 24            # pen strokes in the whole figure


def setup(cube):
    at = Place(cube)
    order = np.full(cube.n, 99.0, np.float32)
    joints, born = [c for c in cube.corner_xyz], np.full(8, 99.0)
    for i, ((a, b), cut) in enumerate(zip(FIGURE, CUTS)):
        idx, along = cube.route(a, b)
        order[idx] = np.minimum(order[idx], 2 * i + np.where(along < cut, along / cut, 1 + (along - cut) / (1 - cut)))
        joints.append(cube.corner_xyz[a] * (1 - cut) + cube.corner_xyz[b] * cut)
        born = np.append(born, 2 * i + 1)
        born[a], born[b] = min(born[a], 2 * i), min(born[b], 2 * i + 2)
    far = np.linalg.norm(cube.xyz[:, None] - np.array(joints)[None], axis=2)
    joint = far.argmin(axis=1)
    flat = np.linalg.norm((cube.xyz[:, None] - cube.corner_xyz[list(HEADS)][None])[:, :, [0, 2]], axis=2)
    gaps = at.gaps[:, HEADS]
    for name in ("y", "arm", "around", "lane"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    # Two eyes to each head, one on either side of it along the top square
    eyes = np.zeros((cube.n, 4), np.float32)
    for i, h in enumerate(HEADS):
        for side in (4, 1):
            spot = cube.corner_xyz[h] + (cube.corner_xyz[h ^ side] - cube.corner_xyz[h]) * 0.27
            eyes[:, i] += np.exp(-np.square(np.linalg.norm(cube.xyz - spot, axis=1) / 0.17) ** 2)
    state = {
        "hero": Hero("bass", 55, 260), "score": Score(), "at": at, "order": order,
        "joint": joint, "star": np.exp(-np.square(far.min(axis=1) / 0.13)).astype(np.float32), "born": born,
        "leg": flat.argmin(axis=1), "limb": np.clip(1.6 - flat.min(axis=1) / 0.28, 0, 1), "gaps": gaps, "eyes": eyes,
        "teeth": (np.cos(2 * np.pi * 7 * gaps) > 0.35).astype(np.float32),
        "low": np.clip((-0.86 - at.y) * 14, 0, 1), "back": np.clip((at.y - 0.80) * 12, 0, 1),
        "pen": 2.0, "flare": np.zeros(20), "next": 0, "stamp": 0.0, "step": 9.0, "pair": 0, "hackle": 9.0,
        "head": 0, "turn": 0.0, "open": np.zeros(4), "look": 0.0, "awake": 0.0, "comet": 0.0, "steps": 0, "sky": 0.0,
        "coil": 0.0, "xyz": cube.xyz.astype(np.float32),
    }
    return {k: v.astype(np.float32) if getattr(v, "dtype", 0) == np.float64 and len(v) == cube.n else v
            for k, v in state.items()}


def paint(rgb, tone, much):
    rgb += np.multiply.outer(much.astype(np.float32), tone.astype(np.float32))


def render(f, rgb):
    m, c, k, dt = f.state, f.colour, f.knob, f.dt
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        m.update(pen=2.0, stamp=0.0, step=9.0, hackle=9.0, awake=0.0)
        m["flare"][:], m["open"][:] = 0, 0
    alive = min(1.0, 3.5 * f.energy)
    storm, way = float(np.clip((s.storm - 0.42) / 0.3, 0, 1)), -1 if f.reverse else 1
    hydra = s.drops >= 2 and s.drops % 2 == 0
    scene = ((3, 0, 2, 1) if s.drops >= 2 else (0, 1, 2, 3))[s.scene % 4] if s.drops else 0  # prowl, hunt, stars, rear
    hide = c["jade"] if hydra else c["nebula"]

    # --- the drop, the steps and the growls -------------------------------------------
    if s.drop or f.pad["stamp"].pressed:
        m["stamp"] = 1.0
        if s.drop:
            m["head"], m["steps"] = 0, 0
            m["open"][:] = (1, 0, 1, 0) if s.drops % 2 == 0 else (1, 0, 0, 0)  # the hydra bites from two sides
    if ear.beat:
        m["pair"] ^= 1
        m["step"], m["stamp"] = 0.0, 1.0
        m["steps"] += 1
        if storm > 0.4 and not hydra and scene != 1 and m["steps"] % 8 == 0:
            m["head"] = (m["head"] + 1) % 4  # it turns to look
    if ear.snap:
        m["hackle"] = 0.0
    m["step"] += beats
    m["hackle"] += beats
    m["stamp"] *= np.exp(-beats / 0.35)
    m["coil"] += way * beats * (0.05 + 0.32 * m["stamp"])  # it lunges on the beat
    m["sky"] += way * beats / 64
    m["comet"] = (m["comet"] + way * beats / 8) % 1
    if scene == 1 and storm > 0.4 and not hydra:
        m["head"] = int(m["comet"] * 4) % 4
    if h.note:
        have = np.flatnonzero(m["born"] <= m["pen"])
        m["next"] += 1
        m["flare"][have[(m["next"] * 5) % len(have)] if len(have) else 0] = 1.0
        if hydra:
            m["head"] = (m["head"] + (1, 2, 1, 3)[m["next"] % 4]) % 4
    m["flare"] *= np.exp(-beats / 0.7)
    goal = np.zeros(4)
    goal[m["head"]] = h.level**1.5 * (0.45 + 0.55 * np.exp(-h.since / (0.8 * s.span)))
    if hydra and s.since < 4:
        goal[[0, 2]] = max(0.7, goal.max())  # both mouths hold the first bite
    if f.pad["roar"].pressed:
        m["open"][:] = 1.0
    m["open"] += (goal - m["open"]) * (1 - np.exp(-beats / np.where(goal > m["open"], 0.08, 0.35)))

    # --- the star map -----------------------------------------------------------------
    calm = 1 - storm
    if storm > 0.5:
        m["pen"] = 1.0  # after the drop it starts a new figure
    elif not f.freeze:
        m["pen"] = min(STEPS + 1.0, m["pen"] + beats / 6 * (alive > 0.3))
    pen = STEPS + 1.0 if storm > 0.5 else m["pen"]
    bare = storm * (scene == 2) * (s.since > 4)  # the beast gone back to bones and stars
    map_ = alive * k["stars"] * max(calm, bare)
    if map_ > 0.01:
        dust = (g.grain > 0.975) * np.square(np.sin(np.pi * (m["sky"] * 16 * (0.4 + g.lane) + 9 * g.grain)))
        paint(rgb, c["star"], dust * 0.3 * map_)
        behind = pen - m["order"]
        # Only the newest lines hold. Older ones go out and leave their stars.
        drawn = np.clip(behind * 12, 0, 1) * (np.clip((4.5 - behind) * 2, 0, 1) if calm > 0.5 else 1)
        glint = np.exp(-np.square(((m["order"] - m["sky"] * 96) % 12 - 6) / 0.7))  # light sliding along the lines
        paint(rgb, c["ink"], drawn * (0.16 * calm + 0.8 * (glint > 0.4) + 0.16 * m["stamp"] * s.drive * calm) * map_)
        nib = np.exp(-np.square(behind / 0.16)) + 0.35 * np.exp(-np.clip(behind, 0, 9) / 0.4) * drawn
        paint(rgb, c["star"], nib * 1.1 * map_ * calm)
        lit = (m["born"] <= pen) * (0.42 + 1.1 * m["flare"])
        paint(rgb, c["star"], m["star"] * lit[m["joint"]] * map_)
        # A flare runs a little way down the lines that meet there
        paint(rgb, c["ink"], m["flare"][m["joint"]] * drawn * (1 - m["star"]) * 0.6 * map_)

    # --- the beast ----------------------------------------------------------------------
    body = storm * (1 - bare) * k["beast"] * alive
    if body > 0.01 and hydra:
        # Flat coils turning against each other, gold where they cross
        turn, sway = m["coil"], 0.75 + 0.3 * np.sin(m["coil"] * 0.7)
        one = inside(slab(turned(m["xyz"], turn, sway), 0.24), 0.03)
        two = np.zeros_like(one)
        if scene != 3 or s.since < 8:
            two = inside(slab(turned(m["xyz"], -0.8 * turn + 1.6, -sway), 0.24), 0.03)
            paint(rgb, c["ink"], two * (1 - one) * (0.55 + 0.6 * m["stamp"]) * body)
            paint(rgb, c["eye"], one * two * 1.3 * body)
        paint(rgb, hide, one * (1 - two) * (0.6 + 0.6 * m["stamp"]) * body)
    elif body > 0.01:
        lift = np.zeros(4)
        if scene == 1:  # a gallop: two on one side, then the other two
            up = [0, 1] if m["pair"] else [2, 3]
        else:
            up = [0, 2] if m["pair"] else [1, 3]
        lift[up] = 0.62 * np.sin(np.pi * min(1.0, m["step"])) ** 0.7
        if scene == 3:  # up on its hind legs, clawing
            up = [m["head"], (m["head"] + 1) % 4]
            lift[:] = 0
            lift[up] = 0.55 + 0.25 * np.array([1, -1]) * np.cos(np.pi * (m["steps"] + min(1.0, m["step"])))
        planted = np.ones(4)
        planted[up] = 0
        down = planted[m["leg"]]
        # The weight lands and shoots up the leg, then sinks to the knee
        limb = m["limb"] * down * np.clip((0.05 + 1.0 * m["stamp"] - g.y) * 14, 0, 1)
        paint(rgb, hide, limb * (1.0 + 0.8 * m["stamp"]) * body)
        # A lifted foot is only its claws
        foot = -0.95 + 2 * lift[m["leg"]]
        paint(rgb, c["star"], m["limb"] * (1 - down) * np.clip(1.5 - np.abs(g.y - foot) / 0.09, 0, 1) * body)
        # One bright piece of spine runs from tail to head on the snare
        tail = 1 - np.clip(m["gaps"][:, m["head"]] / 1.42, 0, 1)
        spine = np.clip(1.5 - np.abs(tail - 1.5 * m["hackle"]) / 0.07, 0, 1) * (m["hackle"] < 1)
        paint(rgb, hide, m["back"] * (1 - m["limb"]) * spine * 1.6 * body)
        # The ground cracks away from the feet that landed
        shock = np.clip(1.5 - np.abs(g.arm - 1.3 * m["step"]) / 0.14, 0, 1) * (m["step"] < 0.8)
        paint(rgb, c["ink"], m["low"] * down * shock * 1.2 * body)
    if body > 0.01 and scene == 1:  # what it's hunting
        chase = (m["comet"] + 0.125 - ((0.125 - g.around) % 1)) * way % 1
        paint(rgb, c["star"], m["low"] * (chase < 0.05) * 1.2 * body)

    rgb *= s.light * (1 - 0.35 * storm * h.shine)

    # --- the head: eyes and throat ------------------------------------------------------
    wake = float(np.clip((m["pen"] - 15) / 3, 0, 1)) * calm * alive
    wake = max(wake, storm * alive, float(f.pad["eyes"].held))
    m["awake"] += (wake - m["awake"]) * (1 - np.exp(-beats / 1.0))
    m["look"] = (m["look"] + beats) % 32
    lids = 1 - np.exp(-np.square((m["look"] % 13 - 6) / 0.3)) * calm  # a slow blink
    if calm > 0.5 and s.togo > 8 and int(m["look"]) == 31:
        m["head"], m["look"] = (m["head"] + 1) % 4, 0.0
    seen = np.zeros(4)
    seen[m["head"]] = 1.0
    if hydra and storm > 0.4:
        seen = np.maximum(seen, 0.25)
    paint(rgb, c["eye"], (m["eyes"] @ seen) * lids * m["awake"] * 1.3 * s.hero_light)

    growl = m["open"] * k["growl"] * storm * alive
    for i in np.flatnonzero(growl > 0.02):
        gap = m["gaps"][:, i]
        bite = np.exp(-s.since / 3) if s.drops else 0.0  # the first bite is the widest
        jaw = (0.10 + (0.52 + 0.33 * bite) * growl[i]) * f.size
        mouth = np.clip((jaw - gap) * 40, 0, 1)
        lips = np.clip(1.5 - np.abs(gap - jaw) / 0.025, 0, 1)
        rgb *= (1 - mouth * min(1.0, growl[i] * 3))[:, None]  # it swallows whatever's there
        flesh = mouth * (1 - m["teeth"][:, i] * (gap > 0.12))
        hot = c["throat"] + (c["eye"] - c["throat"]) * (0.18 * h.pitch * growl[i])
        paint(rgb, hot, flesh * (0.6 + 0.9 * growl[i]))
        paint(rgb, c["star"], lips * growl[i])
    f.light("roar", c["throat"], 0.2 + 0.8 * h.level * storm)
