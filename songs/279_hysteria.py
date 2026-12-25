"""A string pulled too tight. The fuzz bass is one long gut string stretched over the truss, and because
each edge of the cube is a hand wide, you see it really swing: out to the outer rail, in to the inner one.

Every bass note plucks it. The string jumps to its other side and a bone-white kink runs down it. It
starts as one edge alone between two pegs, then is wound over three edges, answers itself on two far
apart edges, and at last crosses seven. All the while it's wound tighter: more loops, and the colour
goes from bruise violet through blood to a sick yellow-green. Before a chorus it's drawn in to a
thin shrieking line. On the drop it SNAPS in the middle: a shock runs out from the break, both ends
recoil to their pegs through the dark, then lash out again on every beat with white tips. Eight bars
later the ends have tangled in a knot that is dragged round the cube with the string bunched up behind
it. The second drop cuts it twice, so four ends lash in pairs, and two knots chase each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, donut, skin, turned

API = 1
SONG = {"title": "Hysteria", "artist": "Muse", "bpm": 186.3, "seconds": 227}
SWATCHES = {"bruise": "#4a12ff", "blood": "#ff0f2e", "bile": "#c4ff12", "bone": "#fff1da"}

WOUND = (0, 1, 3, 2, 6, 7, 5, 4)  # over all eight corners. Its last one is next to its first.


class String:
    """The lights along a walk over the corners: ``u`` edges from its start, ``v`` -1 inner to 1 outer rail."""

    def __init__(self, cube, corners):
        far = np.full(cube.n, -1.0, np.float32)
        side = np.zeros(cube.n, np.float32)
        out = np.abs(cube.xyz)
        for k, (a, b) in enumerate(zip(corners, corners[1:])):
            lights, along = cube.route(a, b)
            axis = (4, 2, 1).index(a ^ b)
            new = far[lights] < 0
            lights, along = lights[new], along[new]
            far[lights] = k + along
            side[lights] = (out[lights].sum(axis=1) - out[lights, axis] - 2.3) / 0.36
        self.lights = np.flatnonzero(far >= 0)
        self.u, self.v = far[self.lights], np.clip(side[self.lights], -1, 1)
        self.length = len(corners) - 1
        self.corners = corners


def setup(cube):
    at = Place(cube)
    ends = [(e, e ^ 4, e ^ 6, e ^ 7) for e in (0, 3, 5, 6)]  # these four share out all twelve edges
    return {
        "hero": Hero("bass", 60, 420), "score": Score(fade=False), "at": at, "xyz": cube.xyz,
        "wound": String(cube, WOUND), "loop": String(cube, WOUND + (0,)),
        "duet": [String(cube, p) for p in ((2, 3), (4, 5), (0, 2), (5, 7))],
        "ends": [String(cube, p) for p in ends], "corner": np.asarray(cube.corner_xyz),
        "kinks": [], "side": 1.0, "swing": 0.0, "pluck": 0.0, "whip": np.zeros(4), "turn": 0, "notes": 0,
        "tight": 0.0, "reach": 1.0, "sway": 0.0, "slide": 0.0, "wring": 0.0, "peg": 0.0,
    }


def line(rgb, string, where, shape, paint, width=0.36, bright=1.0):
    """Light the rails the string is touching. ``where`` is 0-1 along it, ``shape`` how far out it swings."""
    size = string.v.shape
    where, shape = np.broadcast_to(where, size), np.broadcast_to(shape, size)
    lit = np.flatnonzero(where)
    on = np.clip(1.5 - np.abs(string.v[lit] - np.clip(shape[lit], -0.9, 0.9)) / width, 0, 1) * where[lit] * bright
    rgb[string.lights[lit]] += on[:, None].astype(np.float32) * paint


def render(f, rgb):
    m, h, g, c = f.state, f.state["hero"], f.state["at"], f.colour
    s = m["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        m["kinks"].clear()
        m["whip"][:] = 0
    alive = min(1.0, 3 * f.energy)
    chorus = s.since < 160 and s.storm > 0.7
    part = int(s.scene)
    winding = float(np.clip((8 - s.togo) / 7, 0, 1)) if not chorus else 0.0  # the last bars before it goes

    # --- what the bass does to the string ---
    if h.note:
        m["notes"] += 1
        m["side"], m["pluck"] = -m["side"], 1.0
        m["kinks"] = m["kinks"][-5:] + [[0.0, m["side"]]]
    if s.ear.beat:
        m["turn"] += 1
        m["whip"][m["turn"] % 2::2] = 1.0
        m["peg"] = 1.0
    m["pluck"] *= np.exp(-beats / 0.9)
    m["peg"] *= np.exp(-beats / 0.4)
    m["whip"] *= np.exp(-beats / 1.1)
    m["swing"] += (m["side"] - m["swing"]) * (1 - np.exp(-beats / 0.10))
    m["sway"] += beats
    for kink in m["kinks"]:
        kink[0] += beats * (1.5 + 1.0 * winding)
    act = min(3, s.opened // 32) if not s.drops else (2, 3, 1)[part % 3]
    within = (s.ear.beats % 32) / 32
    aim = 0.12 + 0.2 * act + 0.22 * within if not chorus else 0.75
    m["tight"] += (max(aim * alive, winding) - m["tight"]) * (1 - np.exp(-beats / 2))
    tight = m["tight"]
    amp = (0.25 + 0.75 * m["pluck"]) * (1 - 0.6 * winding) * alive
    heat = (c["bruise"] + (c["blood"] - c["bruise"]) * min(1, tight / 0.45)
            + (c["bile"] - c["blood"]) * np.clip((tight - 0.6) / 0.35, 0, 1))
    glow = 0.4 + 0.75 * max(h.level, m["pluck"]) * alive

    def loops(u, count, k=0):
        slack = 0.5 * (1 - alive) * np.sin(np.pi * u + 0.35 * m["sway"])
        return amp * np.sin(np.pi * count * u) * m["swing"] * (-1) ** k + slack

    def run_kinks(string, first, last):
        for at, side in m["kinks"]:
            u = first + at
            if u < last:
                gap = np.where((string.u >= first) & (string.u <= last), np.abs(string.u - u), 9.0)
                line(rgb, string, np.clip(1.5 - gap / 0.12, 0, 1), side * 0.5, c["bone"], 0.7, 1.2)

    def peg(corner, paint, much):
        near = g.gaps[:, corner] < 0.17
        rgb[near] += paint * much

    if not chorus:
        count = 1 + round(5 * tight + 2 * h.pitch) + round(8 * winding)
        if act == 2 and winding == 0:
            # Two far edges answer each other
            pair = m["duet"][2 * (part % 2):][:2]
            for k, string in enumerate(pair):
                mine = 1.0 if (m["notes"] // 4) % 2 == k else 0.22
                line(rgb, string, 1.0, loops(string.u, count, k), heat, 0.36, glow * mine)
                if mine == 1:
                    run_kinks(string, 0, 1)
                for corner in string.corners:
                    peg(corner, c["blood"], 0.7 * m["peg"] * mine)
        else:
            string = m["loop"]
            want = (1, 3, 1, 7)[act] if winding == 0 else 7 - 6 * winding
            m["reach"] += (want - m["reach"]) * (1 - np.exp(-beats / 1.5))
            first = min(5.5 - m["reach"] / 2, 8 - m["reach"])  # it always closes in on the same edge
            last = first + m["reach"]
            on = (string.u >= first) & (string.u <= last)
            line(rgb, string, on, loops(string.u - first, count), heat, 0.36, max(glow, winding))
            run_kinks(string, first, last)
            if not winding:
                for u in (first, last):
                    peg(WOUND[int(round(u)) % 8], c["blood"], 0.7 * m["peg"])
        return

    # --- it broke ---
    twice = s.drops % 2 == 0
    if s.since < 3:
        # Both ends run back to their pegs, away from the break, and the shock goes out ahead
        string, back = m["loop"], (1.9 if twice else 3.6) * (1 - (1 - s.since / 3) ** 2)
        gap = np.abs((string.u - 5.5 + 4) % 8 - 4)
        gap = np.minimum(gap, 4 - gap) if twice else gap  # the second time it goes in two places
        whip = np.sin(5 * (gap - back) - 9 * s.since) * np.exp(-(gap - back) / 1.5)
        line(rgb, string, gap > back, whip, c["blood"], 0.5)
        line(rgb, string, np.clip(1.5 - np.abs(gap - back - 0.1) / 0.14, 0, 1), 0.0, c["bone"], 1.2)
        middle = (m["corner"][WOUND[5]] + m["corner"][WOUND[6]]) / 2
        away = np.linalg.norm(m["xyz"] - middle, axis=1)
        rgb += (skin(away - 1.3 * s.since, 0.13) * (1 - s.since / 3))[:, None] * c["bile"]
        return
    if part % 2 == 0:
        # Loose ends lashing
        for k, string in enumerate(m["ends"]):
            if not twice and k in ((2, 3) if part % 4 == 0 else (0, 1)):
                continue
            lash = m["whip"][k]
            reach = 0.7 + (1.7 if twice else 2.3) * lash
            shape = np.sin(4.5 * (string.u - reach) + 2.2 * m["sway"]) * np.minimum(1, string.u) * (0.35 + 0.65 * lash)
            paint = c["blood"] if k % 2 == 0 else c["bile"]
            line(rgb, string, string.u < reach, shape + 0.4 * m["swing"] * m["pluck"], paint, 0.40, 0.45 + 0.55 * max(lash, m["pluck"]))
            line(rgb, string, np.clip(1.5 - np.abs(string.u - reach) / 0.12, 0, 1), 0.0, c["bone"], 1.2)
            peg(string.corners[0], paint, 0.25 + 0.5 * lash)
    else:
        # A knot dragged round, a tug on each note, the string bunched up near it
        m["slide"] = (m["slide"] + beats * (0.14 + 0.6 * m["pluck"])) % 8
        m["wring"] += beats * 0.7 + 0.5 * h.note
        string = m["loop"]
        for k in range(2 if twice else 1):
            u = (m["slide"] + 4 * k) % 8
            gap = (string.u - u + 4) % 8 - 4
            far = np.abs(gap)
            bunched = np.sin(7 * np.log(far + 0.12) * np.sign(gap) + 2.5 * m["sway"]) * (0.4 + 0.6 * m["pluck"])
            for side, paint in ((-1, c["blood"]), (1, c["bile"])):  # slack behind, strained ahead
                line(rgb, string, (gap * side > 0) & (far < (1.6 if twice else 2.4)), bunched, paint, 0.38, 0.3 + 0.6 * glow)
            a, b = WOUND[int(u)], WOUND[(int(u) + 1) % 8]
            here = m["corner"][a] + (m["corner"][b] - m["corner"][a]) * (u % 1)
            size = 0.40 + 0.16 * m["pluck"]
            for tilt in (0.0, 1.6):
                ring = skin(donut(turned(m["xyz"], m["wring"], tilt + 0.6 * m["wring"], 0, here), size, 0.06), 0.14)
                rgb += ring[:, None] * c["bone"]
