"""Mythos: an old star map that turns out to be alive.

The constellation. In the intro a silver point draws a figure on a black sky, edge by edge,
leaving a star at each joint. The bass makes the stars it has already set flare.
The eyes. When the figure is nearly done two eyes open beside one top corner, look about and
blink. In the black before the drop they're the only thing left.
The beast. At the drop two red jaws with white fangs slam shut on one post, one from its top and
one from its foot, burning gold where they meet, and chew every other beat. After that one mouth
growls at a top corner, its teeth cut out in black. You only see the legs that carry its
weight: a diagonal pair slams down in violet, shoots up the posts and sinks, while the lifted
feet are nothing but claws, points of starlight moving in the black. Snares run a single vertebra
down its spine. It prowls, gallops one side against the other after a comet, shows its bones, struck
one by one by the growls, then rears up on two legs. Later in the chorus the lower jaw stays.
The deep. In the breakdown the lines have gone out. A scaled jade back slides under the stars and
puts them out as it passes. While it's away its necks rise solid up two opposite posts, and more eyes keep opening, until all four heads are watching.
The second time it's a hydra, jade instead of violet, and it has no legs. Its coils are flat
bodies writhing through the cube, seen only where the frame cuts them, and they burn gold where
two of them cross. The growls come from one head, then another, and later a third neck joins in.
At the end the heads shut their eyes one by one.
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
BITE = 0.82           # how far the jaws reach along the edges when they slam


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
    gaps, under = at.gaps[:, HEADS], at.gaps[:, [h ^ 2 for h in HEADS]]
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
        "teeth": (np.cos(2 * np.pi * 7 * gaps) > 0.35).astype(np.float32), "under": under,
        "fangs": (np.cos(2 * np.pi * 7 * under) > 0.35).astype(np.float32),
        "bone": np.clip(order, 0, STEPS - 1).astype(int), "struck": np.zeros(STEPS), "chew": 0.0, "jaws": 0, "deep": 0.0,
        "neck": 0, "bellow": 0.0, "roarer": 0, "foot": 0.0, "feet": 0,
        "low": np.clip((-0.86 - at.y) * 14, 0, 1), "back": np.clip((at.y - 0.80) * 12, 0, 1),
        "pen": 2.0, "flare": np.zeros(20), "next": 0, "stamp": 0.0, "step": 9.0, "pair": 0, "hackle": 9.0,
        "head": 0, "turn": 0.0, "open": np.zeros(4), "look": 0.0, "awake": 0.0, "comet": 0.0, "steps": 0, "sky": 0.0,
        "coil": 0.0, "xyz": cube.xyz.astype(np.float32),
    }
    return {k: v.astype(np.float32) if getattr(v, "dtype", 0) == np.float64 and len(v) == cube.n else v
            for k, v in state.items()}


def paint(rgb, tone, much):
    on = np.flatnonzero(much > 0.002)  # most lights are off, so only touch the lit ones
    if len(on):
        rgb[on] += np.multiply.outer(much[on].astype(np.float32), tone.astype(np.float32))


def jaw_up(rgb, c, gap, teeth, reach, much, fangs):
    """A jaw round one corner with hard sides. ``fangs`` 1 shows white teeth, 0 black ones."""
    mouth = np.clip((reach - gap) * 40, 0, 1) * much
    teeth = teeth * (gap > 0.12)
    on = np.flatnonzero(mouth > 0)
    rgb[on] *= (1 - np.minimum(1, mouth[on] * 3))[:, None]
    paint(rgb, c["throat"], mouth * (1 - teeth) * 1.5)
    if fangs:
        paint(rgb, c["star"], mouth * teeth * fangs)


def render(f, rgb):
    m, c, k, dt = f.state, f.colour, f.knob, f.dt
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        m.update(pen=2.0, stamp=0.0, step=9.0, hackle=9.0, awake=0.0)
        m["flare"][:], m["open"][:], m["struck"][:], m["chew"] = 0, 0, 0, 0.0
        m["bellow"] = m["foot"] = 0.0
    alive = min(1.0, 3.5 * f.energy)
    storm, way = float(np.clip((s.storm - 0.42) / 0.3, 0, 1)), -1 if f.reverse else 1
    hydra = s.drops >= 2 and s.drops % 2 == 0
    scene = ((3, 0, 2, 1) if s.drops >= 2 else (0, 1, 2, 3))[s.scene % 4] if s.drops else 0  # prowl, hunt, stars, rear
    late = s.drops > 0 and s.scene >= 4  # the second half of a long chorus
    hide = c["jade"] if hydra else c["nebula"]

    # --- the drop, the steps and the growls -------------------------------------------
    if f.pad["stamp"].pressed:
        m["foot"], m["feet"] = 1.0, m["pair"] ^ 1  # the two feet that are off the ground
    m["foot"] *= np.exp(-beats / 0.9)
    m["bellow"] *= np.exp(-beats / 1.1)
    if s.drop or f.pad["stamp"].pressed:
        m["stamp"] = 1.0
        if s.drop:
            m["chew"], m["jaws"] = 1.0, 0
            m["head"], m["steps"] = 0, 0
            m["open"][:] = (1, 0, 1, 0) if s.drops % 2 == 0 else (1, 0, 0, 0)  # the hydra bites from two sides
    if ear.beat:
        m["pair"] ^= 1
        m["step"], m["stamp"] = 0.0, 1.0
        m["steps"] += 1
        if s.since > 1 and s.since < 7.5 and m["steps"] % 2 == 1:
            m["chew"] = 0.85
            m["jaws"] ^= 1
        if storm > 0.4 and not hydra and scene != 1 and m["steps"] % 8 == 0:
            m["head"] = (m["head"] + 1) % 4  # it turns to look
    if ear.snap:
        m["hackle"] = 0.0
        m["struck"][m["steps"] * 7 % STEPS] = 1.0
    m["step"] += beats
    m["hackle"] += beats
    m["chew"] *= np.exp(-beats / 1.6)
    m["struck"] *= np.exp(-beats / 0.8)
    before, m["deep"] = m["deep"], (m["deep"] + way * beats / 32) % 1
    if (before < 0.5) != (m["deep"] < 0.5) and abs(before - m["deep"]) < 0.5:
        m["neck"] ^= 1  # they come up somewhere else next time
    m["stamp"] *= np.exp(-beats / 0.35)
    m["coil"] += way * beats * (0.05 + 0.32 * m["stamp"])  # it lunges on the beat
    m["sky"] += way * beats / 64
    m["comet"] = (m["comet"] + way * beats / 8) % 1
    if scene == 1 and storm > 0.4 and not hydra:
        m["head"] = int(m["comet"] * 4) % 4
    if h.note:
        have = np.flatnonzero(m["born"] <= m["pen"])
        m["next"] += 1
        m["struck"][(m["next"] * 7 + np.array((0, 5, 11, 16))) % STEPS] = 1.0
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
        m["bellow"], m["roarer"] = 1.0, (m["head"] + 1) % 2  # never a head that's busy chewing
        if hydra:
            m["roarer"] = m["jaws"] ^ 1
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
    sunk = calm > 0.5 and s.drops > 0  # after a drop the figure has gone under
    if map_ > 0.01:
        dust = (g.grain > 0.975) * np.square(np.sin(np.pi * (m["sky"] * 16 * (0.4 + g.lane) + 9 * g.grain)))
        paint(rgb, c["star"], dust * 0.3 * map_)
        behind = pen - m["order"]
        # Only the newest lines hold. Older ones go out and leave their stars.
        drawn = np.clip(behind * 12, 0, 1) * (np.clip((4.5 - behind) * 2, 0, 1) if calm > 0.5 else 1)
        drawn = drawn * (0.0 if sunk else 1.0)
        glint = np.exp(-np.square(((m["order"] - m["sky"] * 96) % 12 - 6) / 0.7))  # light sliding along the lines
        paint(rgb, c["ink"], drawn * (0.16 * calm + 0.8 * (glint > 0.4) + 0.16 * m["stamp"] * s.drive * calm) * map_)
        nib = np.exp(-np.square(behind / 0.16)) + 0.35 * np.exp(-np.clip(behind, 0, 9) / 0.4) * drawn
        paint(rgb, c["star"], nib * 1.1 * map_ * calm * (not sunk))
        lit = (m["born"] <= pen) * (0.26 + 1.2 * m["flare"])
        paint(rgb, c["star"], m["star"] * lit[m["joint"]] * map_)
        # A flare runs a little way down the lines that meet there
        paint(rgb, c["ink"], m["flare"][m["joint"]] * drawn * (1 - m["star"]) * 0.6 * map_)

    if bare > 0.01:  # its bones: every growl strikes four, a snare one more
        hit = m["struck"][m["bone"]]
        paint(rgb, hide, (hit > 0.12) * (0.25 + hit) * bare * alive)
        paint(rgb, c["star"], np.clip(hit * 3 - 2, 0, 1) * bare * alive)
    if sunk and alive > 0.01:  # something long passes under the stars
        across = turned(m["xyz"], 0.7, 0.5, 0.3)[:, 1] - (4.6 * m["deep"] - 2.3)
        back = inside(np.abs(across) - 0.42, 0.02)
        scales = back * (np.cos(across * 30) > 0.45)
        on = np.flatnonzero(back > 0)
        rgb[on] *= (1 - back[on])[:, None]
        paint(rgb, c["jade"], scales * (0.22 + 0.5 * h.level) * alive * calm)
        paint(rgb, c["jade"], np.clip(1.5 - np.abs(across - 0.42) / 0.03, 0, 1) * alive * calm)
        # Two necks rise solid out of the deep while the back is away, and go under before it returns
        rise = 2.3 * np.cos(np.pi * m["deep"]) ** 2 - 1.25
        post = m["limb"] * (m["leg"] % 2 == m["neck"])
        paint(rgb, c["jade"], post * np.clip((rise - g.y) * 14, 0, 1) * (0.75 + 0.35 * h.level) * alive * calm)
        paint(rgb, c["star"], post * np.clip(1.5 - np.abs(g.y - rise) / 0.05, 0, 1) * alive * calm)

    # --- the beast ----------------------------------------------------------------------
    body = storm * (1 - bare) * k["beast"] * alive
    if body > 0.01 and hydra:
        # Flat coils turning against each other, gold where they cross
        turn, sway = m["coil"], 0.75 + 0.3 * np.sin(m["coil"] * 0.7)
        one = inside(slab(turned(m["xyz"], turn, sway), 0.24), 0.03)
        two = np.zeros_like(one)
        if s.since >= 8:  # the second coil surfaces once the heads have struck
            two = inside(slab(turned(m["xyz"], -0.8 * turn + 1.6, -sway), 0.24), 0.03)
            paint(rgb, c["ink"], two * (1 - one) * (0.55 + 0.6 * m["stamp"]) * body)
            paint(rgb, c["eye"], one * two * 1.3 * body)
        if late:
            three = inside(slab(turned(m["xyz"], 0.6 * turn + 3.0, 1.35), 0.17), 0.03)
            both = np.maximum(one, two)
            paint(rgb, c["nebula"], three * (1 - both) * (0.7 + 0.6 * m["stamp"]) * body)
            paint(rgb, c["eye"], three * both * (1 - one * two) * 1.3 * body)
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

    if m["foot"] > 0.05:  # the stamp pad: two solid legs come down, whatever is playing
        slam = m["limb"] * (m["leg"] % 2 == m["feet"]) * np.clip((2.6 * m["foot"] - 1.0 - g.y) * 14, 0, 1)
        rgb *= (1 - np.minimum(1, slam))[:, None]
        paint(rgb, c["nebula"], slam * 1.6)

    # --- the head: eyes and throat ------------------------------------------------------
    wake = float(np.clip((m["pen"] - 15) / 3, 0, 1)) * calm * alive
    if sunk:
        wake = alive * calm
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
    elif sunk:  # first more and more heads wake, at the end they go to sleep one by one
        count = np.clip(s.calm / 20, 0, 4) if s.drops % 2 else np.clip(4 - s.calm / 10, 0, 4)
        seen = np.clip(count - np.arange(4), 0, 1)
    paint(rgb, c["eye"], (m["eyes"] @ seen) * lids * m["awake"] * 1.3 * s.hero_light)

    chew = m["chew"] * storm * alive if s.since < 12 else 0.0
    growl = m["open"] * k["growl"] * storm * alive * (1 - min(1.0, 2.5 * chew))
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
    if late and not hydra:
        i, wide = m["head"], growl[m["head"]]
        if wide > 0.05:  # the lower jaw comes up to meet it
            jaw_up(rgb, c, m["under"][:, i], m["fangs"][:, i], 0.10 + 0.6 * wide, wide, 0.0)
    if chew > 0.04:
        gape, flesh = BITE * chew**0.6 * (0.5 + 0.5 * k["growl"]), k["beast"]
        if hydra:  # two heads strike from opposite corners, then the other two
            pair = (1, 3) if m["jaws"] else (0, 2)
            for i in pair:
                jaw_up(rgb, c, m["gaps"][:, i], m["teeth"][:, i], gape, flesh, 1.0)
        else:
            i, reach = m["head"], gape
            top, foot = m["gaps"][:, i], m["under"][:, i]
            jaw_up(rgb, c, top, m["teeth"][:, i], reach, flesh, 1.0)
            jaw_up(rgb, c, foot, m["fangs"][:, i], reach, flesh, 1.0)
            meet = (top < reach) & (foot < reach)
            rgb[meet] = c["eye"] * 1.2 * flesh
    if m["bellow"] > 0.05:  # the roar pad: two opposite mouths, in any section
        for i in (m["roarer"], m["roarer"] + 2):
            jaw_up(rgb, c, m["gaps"][:, i], m["teeth"][:, i], 0.85 * m["bellow"] ** 0.6, 1.0, 1.0)
    f.light("roar", c["throat"], 0.2 + 0.8 * h.level * storm)
