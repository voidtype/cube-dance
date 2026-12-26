"""The back of a tapestry. One side of the cube is the wrong side of a cloth: loose olive and
burgundy ends of all lengths, knots, and threads that leap across long gaps on every stab. In the
breakdown the cloth turns slowly on the front post, so all you see is that post and the far edge
creeping round the frame. At the drop it swings back home the right way round: a calm, perfect gold
gate of even bars, with an ivory shuttle stepping round it a bar for each note, and the mess hanging
in shadow on the side. Later a second gate stands opposite, the gate swings on its hinge, and it is woven
upwards bar by bar.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Other Side (Extended)", "artist": "Azzecca", "bpm": 125.0, "seconds": 406}
SWATCHES = {"olive": "#7d8c12", "burgundy": "#a00a34", "gold": "#ffad1f", "ivory": "#fff3d0", "knot": "#ff6a4a"}
KNOBS = {"mess": Knob(1.0, 0, 1.5), "gold": Knob(1.0, 0.3, 1.4)}
PADS = {"tug": Pad("fire", "burgundy"), "front": Pad("hold", "gold")}
BARS = 24  # in one gate, six to a side
GROUPS = 9  # threads that leap together


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, z, v = at.x, at.z, at.up
    # The hinge is the post at x = z = 1. A cloth hanging from it lies at one angle to it.
    a, b = (1 - x).astype(np.float32), (1 - z).astype(np.float32)
    far = np.hypot(a, b)
    side = np.minimum(a, b)

    def round_gate(u):
        """0 to 1 round a square: up the near post, over the top, down, and back along the floor."""
        p, q = 2 * u - 1, 2 * v - 1
        up_down = np.abs(p) >= np.abs(q)
        lap = np.where(up_down, np.where(p < 0, v, 3 - v), np.where(q > 0, 1 + u, 4 - u))
        return (lap / 4 % 1.0).astype(np.float32)

    # Loose ends: every strip has pieces of thread of its own length, colour and group
    along = np.zeros(cube.n, np.float32)
    for part in cube.runs:
        step = np.linalg.norm(np.diff(cube.xyz[part], axis=0), axis=1)
        along[part] = np.concatenate(([0.0], np.cumsum(step)))
    length = rng.uniform(0.16, 0.55, len(cube.runs))[at.run].astype(np.float32)
    place = along / length + rng.random(len(cube.runs))[at.run].astype(np.float32)
    group = rng.integers(0, GROUPS, (len(cube.runs), 64))
    red = rng.random((len(cube.runs), 64)) < 0.5
    knots = rng.random(cube.n) > 0.985
    return {"hero": Hero("stab", 300, 1500), "score": Score(), "a": a, "b": b, "far": far, "side": side,
            "angle": np.arctan2(b, a).astype(np.float32), "lap_a": round_gate(a / 2),
            "place": place, "length": length, "run": at.run, "group": group, "red": red, "knots": knots,
            "leap": np.zeros(GROUPS), "next": 0, "turn": 0.0, "home": 0.0, "clock": 0.0, "bar": 0, "wove": 9.0,
            "on": False, "gate": 0.0, "slam": 9.0}


def bars(lap, duty, slide=0.0):
    """Even bars with hard ends."""
    d = np.abs((lap * BARS + slide) % 1.0 - 0.5)
    return np.clip((duty / 2 - d) * 12 + 0.5, 0, 1)


def shuttle(m, lap):
    """The bar being woven, and the shine left on those just done."""
    back = (m["bar"] % BARS - np.floor(lap * BARS)) % BARS
    return np.where(back == 0, np.float32(1), np.float32(0)), np.clip(1 - back / 9, 0, 1) * (back > 0)


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, beats, way = s.ear, f.dt / s.span, -1 if f.reverse else 1
    alive, thump = float(min(1.0, 4 * f.energy)), float(ear.thump)
    if f.discontinuity:
        m["leap"][:], m["on"], m["gate"], m["turn"] = 0.0, False, 0.0, 0.0
    m["clock"] += beats * way
    m["slam"] += beats
    m["wove"] += beats
    m["on"] = s.storm > (0.3 if m["on"] else 0.6)
    front = m["on"] or f.pad["front"].held
    if s.drop or f.pad["front"].pressed:
        m["slam"], m["bar"] = 0.0, 0
    m["gate"] += (front - m["gate"]) * (1 - np.exp(-beats / (0.12 if front else 3.0)))
    gate = float(m["gate"])
    scene = (max(0, s.scene) + max(0, s.drops - 1)) % 4 if front else 0

    # --- where the cloth hangs: 0 is flat on its own side, 1 is flat on the next one -------
    if front:
        goal, slow = 0.0, 0.15  # home again, the right way round
    elif s.calm > 8:  # the breakdown turns it, all the way if the deck says how long there is
        left = s.togo if s.togo < 90 else max(24.0, 104.0 - s.calm)
        goal, slow = 0.86 * (s.calm - 8) / (s.calm - 8 + left), 3.0
    else:
        goal, slow = 0.012 * (1 + np.sin(np.pi / 8 * m["clock"])), 3.0
    m["turn"] += (goal - m["turn"]) * (1 - np.exp(-beats / slow))
    turn = float(m["turn"])
    lean = float(turn * np.pi / 2)
    away = m["far"] * np.abs(np.sin(m["angle"] - lean))
    flat = max(0.0, 1 - 12 * min(turn, 1 - turn))  # lying on a side it has all that side's strips
    cloth = np.clip((0.13 + 0.17 * flat - away) * 25, 0, 1)

    # --- the wrong side -----------------------------------------------------------------------
    if h.note or f.pad["tug"].pressed:
        m["leap"][m["next"]] = 1.0
        m["next"] = (m["next"] + 4) % GROUPS  # never the neighbour: the wrong way over a long gap
        m["bar"] += way
        m["wove"] = 0.0
    m["leap"] *= np.exp(-beats / 0.8)
    hang = np.clip((0.30 - m["a"]) * 25, 0, 1) * gate * (m["b"] > 0.32) if gate > 0.01 else 0.0
    where = cloth * (1 - gate) + hang * 0.5
    k = np.flatnonzero(where > 0.01)
    if len(k) and f.knob["mess"] > 0:
        sway = 0.05 * np.sin(np.pi / 4 * m["clock"] + 2.4 * m["run"][k])
        spot = m["place"][k] + sway / m["length"][k]
        cell = np.floor(spot).astype(int) % 64
        run = m["run"][k]
        group, red = m["group"][run, cell], m["red"][run, cell]
        shown = min(GROUPS, 5 + 2 * (s.opened // 32)) if not s.drops else GROUPS
        # A few ends always hang there. The rest only show as their thread leaps
        idle = np.where(group < shown // 2, 0.75 + 0.25 * thump * float(s.drive), 0.0)
        leap = np.where(group < shown, m["leap"][group], 0.0) * float(0.35 + 0.65 * (1 - gate))
        tip = spot % 1.0
        piece = (tip < 0.72) * where[k] * alive * f.knob["mess"]
        base = piece * idle * float(s.light)
        jump = piece * leap * 1.3 * float(s.hero_light)
        for j in range(3):
            tone = np.where(red, c["burgundy"][j], c["olive"][j])
            rgb[k, j] += tone * (base + jump) + c["ivory"][j] * jump * 0.35 * (tip > 0.60)
        knot = m["knots"][k] * where[k] * float(alive * s.light * (0.5 + 0.5 * h.shine))
        rgb[k] += c["knot"] * knot[:, None]
    if turn > 0.03 and gate < 0.99:  # turning: the hem is a thin gold line, a hint of its front
        hem = np.clip((0.05 - away) * 40, 0, 1) * (m["far"] > 0.32)
        hem *= float(alive * s.hero_light * (1 - gate) * (0.35 + 0.55 * turn))
        for j in range(3):
            rgb[:, j] += c["gold"][j] * hem

    # --- the front ---------------------------------------------------------------------------------
    if gate > 0.01:
        here = np.clip((0.30 - m["b"]) * 25, 0, 1)
        if scene == 1:  # a second gate stands opposite
            here = np.maximum(here, np.clip((m["b"] - 1.70) * 25, 0, 1))
        elif scene == 2:  # it swings on its hinge, there and back every eight bars
            open_ = 0.5 - 0.5 * np.cos(2 * np.pi * float(s.since) / 32)
            off = m["far"] * np.abs(np.sin(m["angle"] - float(open_ * np.pi / 2)))
            still = max(0.0, 1 - 12 * min(open_, 1 - open_))
            swing = np.clip((float(0.14 + 0.16 * still) - off) * 25, 0, 1)
            here = np.maximum(swing, 0.22 * here)
        k = np.flatnonzero(here > 0.01)
        cover, round_ = here[k] * float(gate * f.knob["gold"]), m["lap_a"][k]
        lap, slide = round_, 0.0
        if scene == 3:  # woven upwards, a bar a beat, both posts to the middle of the top
            lap, slide = np.abs(round_ - 0.375), float(m["clock"] % 1.0)
        gold = cover * bars(lap, 0.46 + 0.26 * thump, slide) * (0.62 + 0.25 * thump)
        now, done = shuttle(m, round_)
        gold += cover * done * bars(round_, 0.8) * 0.45
        ivory = cover * now * float(0.75 + 0.5 * np.exp(-m["wove"] / 0.4))
        if m["slam"] < 2:  # it comes home: the outline shines once, unbroken
            ivory += cover * float(0.6 * np.exp(-m["slam"] / 0.5))
        for j in range(3):
            rgb[k, j] += (c["gold"][j] * gold + c["ivory"][j] * ivory) * float(s.light)
    f.light("tug", c["burgundy"], 0.3 + 0.7 * h.shine)
