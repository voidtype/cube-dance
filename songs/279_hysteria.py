"""A string pulled too tight. The fuzz bass is one long gut string stretched over the truss, and because
each edge of the cube is a hand wide, you see it really swing: out to the outer rail, in to the inner one.

Every bass note plucks it. The string jumps to its other side and a bone-white kink runs down it. It
starts as one edge alone between two pegs, then is wound over three edges, answers itself on two far
apart edges, and at last crosses seven. All the while it's wound tighter: more loops, and the colour
goes from bruise violet through blood to a sick yellow-green. Between choruses it also goes dark but for
its harmonics: only the still points show, violet dots that shift along on every note. Before a chorus it's
drawn in to a thin shrieking line, then a beat of nothing.

Each chorus breaks it another way. First it SNAPS in the middle: a hard ball of bile bursts from the
break and is eaten hollow from inside, while both ends recoil to their pegs, then lash on every beat.
The second time it goes in two places, and the two bursts are white where they overlap; two knots drag
the bunched string round. The third time a blade goes through the whole cube at a slant and the halves
part, blood one side and bile the other; then great crossed hoops, and splinters flying along the frame.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers, donut, inside, skin, turned

API = 1
CROWD_TURN = 1  # its best side faces the crowd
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
        "splinters": Walkers(cube, 7), "blade": cube.xyz @ np.array([0.50, 0.72, -0.48], np.float32),
        "breaks": [np.linalg.norm(cube.xyz - (cube.corner_xyz[a] + cube.corner_xyz[b]) / 2, axis=1) for a, b in ((7, 5), (1, 3))],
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
    act = min(3, s.opened // 32) if not s.drops else ((1, 3)[s.drops > 1], 4, 2)[part % 3]
    if s.togo < 90 and act > 2:
        act = 1  # a chorus is next, so hold the long string back
    within = (s.ear.beats % 32) / 32
    aim = 0.75 if chorus else 0.05 if act == 4 else 0.12 + 0.2 * act + 0.22 * within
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
        if s.togo < 1:
            return  # one beat of nothing
        count = 1 + round(5 * tight + 2 * h.pitch) + round(8 * winding)
        if act == 4 and winding == 0:
            # Harmonics: the string is unseen but for its still points, and each note moves them on
            string = m["loop"]
            step = (string.u - m["notes"] * 0.25 - 0.04 * m["sway"]) % 1.0
            gap = np.abs(step - 0.5)
            line(rgb, string, np.clip(1.5 - gap / 0.06, 0, 1), 0.0, c["bruise"], 1.2, 0.35 + 0.65 * glow)
            hot = (string.u - m["notes"]) % 8 < 1  # one of them rings
            line(rgb, string, np.clip(1.5 - gap / 0.08, 0, 1) * hot, 0.0, c["bone"], 1.2, 0.3 + 0.9 * m["pluck"])
        elif act == 2 and winding == 0:
            # Two far edges answer each other
            pair = m["duet"][2 * (part % 2):][:2]
            for k, string in enumerate(pair):
                mine = 1.0 if (m["notes"] // 4) % 2 == k else 0.5
                line(rgb, string, 1.0, loops(string.u, count, k), heat, 0.36, glow * mine)
                if mine == 1:
                    run_kinks(string, 0, 1)
                for corner in string.corners:
                    peg(corner, c["blood"], 0.7 * m["peg"] * mine)
        else:
            string = m["loop"]
            want = (1, 3, 1, 7, 3)[act] if winding == 0 else 3 - 2 * winding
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
    way = (max(1, s.drops) - 1) % 3
    twice, blade = way > 0, way == 2
    if s.since < 2:
        hollow = 1.6 * max(0.0, s.since - 0.9)  # it holds for most of a beat, then is eaten away from the break
        if blade:
            off = np.abs(m["blade"]) - hollow * 0.8
            half = inside(np.abs(off - 0.36) - 0.36)
            side = m["blade"] > 0
            rgb += (half * side)[:, None] * c["bile"] + (half * ~side)[:, None] * c["blood"]
            face = skin(off - 0.04, 0.07) * (hollow > 0)
            rgb += face[:, None] * c["bone"]
        else:
            size = 1.6 if twice else 1.85
            burst = [inside(np.maximum(d - size, hollow - d)) for d in m["breaks"][:1 + twice]]
            if twice:
                both = burst[0] * burst[1]
                rgb += (burst[0] - both)[:, None] * c["bile"] + (burst[1] - both)[:, None] * c["blood"]
                rgb += both[:, None] * c["bone"]
            else:
                rgb += burst[0][:, None] * c["bile"]
        # Both ends run back to their pegs, away from the break
        string, back = m["loop"], (1.9 if twice else 3.6) * (1 - (1 - s.since / 2) ** 2)
        gap = np.abs((string.u - 5.5 + 4) % 8 - 4)
        gap = np.minimum(gap, 4 - gap) if twice else gap
        whip = np.sin(5 * (gap - back) - 9 * s.since) * np.exp(-np.abs(gap - back) / 1.5)
        if s.since > 0.8:
            clear = rgb[string.lights].max(axis=1) < 0.1  # never muddy the burst
            line(rgb, string, (gap > back) * clear, whip, c["blood"], 0.5)
            line(rgb, string, np.clip(1.5 - np.abs(gap - back - 0.1) / 0.14, 0, 1), 0.0, c["bone"], 1.2)
        return
    if blade and part % 4 == 2:
        # Splinters: each note throws them along the frame
        m["splinters"].move(beats * (0.10 + 1.5 * m["pluck"]))
        dots = m["splinters"].light(0.14 + 0.10 * m["pluck"])
        rgb += dots[:, :4].max(axis=1)[:, None] * c["bile"] + dots[:, 4:].max(axis=1)[:, None] * c["bone"]
    if part % 2 == 0:
        # Loose ends lashing
        for k, string in enumerate(m["ends"]):
            if (not twice or part % 4 == 2) and k in ((2, 3) if part % 4 == 0 else (0, 1)):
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
            size = (0.95 if blade else 0.40) + 0.16 * m["pluck"]
            rings = [skin(donut(turned(m["xyz"], m["wring"], tilt + 0.6 * m["wring"], 0, here), size, 0.06), 0.24 if blade else 0.14)
                     for tilt in (0.0, 1.6)]
            if blade:  # great hoops, white only where they cross
                rgb += rings[0][:, None] * c["bile"] + rings[1][:, None] * c["blood"]
                rgb += (rings[0] * rings[1])[:, None] * c["bone"]
            else:
                rgb += np.maximum(*rings)[:, None] * c["bone"]
