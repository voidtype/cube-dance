"""Turbo Love: the cube is a boost gauge. Every face is a dial, its needle on a real spring.

1. The needle (hero). Each note throws one face's needle, rosy white, to where its pitch sits on the
   dial. It overshoots and shivers, dragging a pink arc from zero. The next note takes the next face.
2. Boost. The kick fills a tank for about four bars. Tick marks catch, the redline corner burns.
3. Blow-off. When the tank is full a corner valve opens on the beat: mint jets run out along its three
   edges behind a thin shell of air, and every needle slams to zero. The song's only cold colour.
4. The turbo. A swept compressor wheel spins inside the frame, faster with the boost, seen only where
   its blades cut the truss. Then two, half a cube each; then two crossed, white where the blades meet.
5. The engine. Four posts are cylinders, fired one a beat in the order 1-3-4-2. A slug of exhaust shoots
   up the post and off along the rail, while a violet one dives down another.

Intro: one dial alone in the dark. First chorus: a dial and its twin across the cube, then shift lights, then all four dials. Breakdown: only the
needle, an ember ring of exhaust and thin blades spooling up. The big drop: all eight valves let go, an
opposite pair on each of four beats, mint against pink, white where the two blasts meet. Then the twin turbo,
dials, engine, crossed wheels.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, donut, inside, skin, turned

API = 1
SONG = {"title": "Turbo Love - Light Year Remix", "artist": "Bag Raiders/Light Year", "bpm": 126, "seconds": 215}
SWATCHES = {"neon": "#ff0a78", "plum": "#6a00c8", "red": "#ff2400", "tip": "#ffc0d8", "valve": "#50ffd0"}
KNOBS = {"needles": Knob(1.0, 0, 1.4), "wheel": Knob(1.0, 0.2, 2.0)}
PADS = {"blow off": Pad("fire", "valve"), "redline": Pad("hold", "red")}
TAU = 2 * np.pi
# The faces in the order the riff visits them: normal axis, which side, and the way "right" points
FACES = ((2, 1, 1), (0, 1, -1), (2, -1, -1), (0, -1, 1))


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    dials = []
    for axis, side, right in FACES:
        on = np.flatnonzero(p[:, axis] * side > 1.12)
        u, v = p[on, 2 - axis] * right, p[on, 1]
        value = (np.arctan2(u, v) / TAU * 360 + 135) / 270  # 0 lower left, over the top, 1 lower right
        tick = np.abs((value * 12 + 0.5) % 1 - 0.5) < 0.2
        dials.append((on, u, v, value, tick & (value > -0.03) & (value < 1.03)))
    return {"hero": Hero("lead", 320, 1150), "score": Score(), "xyz": p, "dials": dials,
            "val": np.zeros(4), "vel": np.zeros(4), "goal": np.zeros(4), "glow": np.zeros(4), "turn": -1,
            "boost": 0.0, "blow": 99.0, "valve": 0, "gaps": np.linalg.norm(p[:, None] - cube.corner_xyz[None], axis=2).astype(np.float32) / 2.6,
            "spin": 0.0, "speed": 0.0, "smoke": 0.0,
            "sweep": {0: swept(p, 0), 2: swept(p, 2)}, "idled": False, "big": False,
            "post": (np.abs(p[:, 1]) < 1.2) & (np.minimum(np.abs(p[:, 0]), np.abs(p[:, 2])) > 1.05),
            "ways": cylinders(cube), "fired": np.full(4, 99.0), "stroke": 0,
            "ridge": np.sort(np.abs(p), axis=1)[:, 1] > 1.2}


def cylinders(cube):
    """For each post, the way up it and on along the top rail, and the way down and along the bottom one."""
    ring, ways = (0, 1, 5, 4), []
    for flip in (0, 2):
        for i, low in enumerate(ring):
            a, b = low ^ flip, ring[(i + 1) % 4] ^ flip
            on, way = cube.route(a, a ^ 2)
            rail, far = cube.route(a ^ 2, b ^ 2)
            new = ~np.isin(rail, on)
            ways.append((np.concatenate((on, rail[new])), np.concatenate((way, 1 + far[new])).astype(np.float32)))
    return ways


def swept(p, axis):
    """Turns about an axis, leaning with depth so that the blades come out swept."""
    return (np.arctan2(p[:, (axis + 1) % 3], p[:, (axis + 2) % 3]) / TAU + 0.09 * p[:, axis]).astype(np.float32)


def blades(sweep, spin, count, duty):
    """A compressor wheel with hard-sided blades."""
    turn = (sweep - spin) * count % 1.0
    return np.clip((duty - turn) * 25, 0, 1) * np.clip(turn * 25, 0, 1)


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        m["val"][:] = m["vel"][:] = m["goal"][:] = m["glow"][:] = 0
        m.update(boost=0.0, blow=99.0, speed=0.0, idled=False, big=False)
        m["fired"][:] = 99.0

    # --- boost, and the valve that lets it go
    m["idled"] = m["idled"] or s.calm > 10 and s.opened > 8
    late = s.drops >= 2 or m["idled"]
    # Which picture: 0 one dial, 1 four dials, 2 shift lights, 3 the wheel, 4 two wheels, 5 the engine, 6 crossed wheels
    acts = (4, 1, 5, 6, 2, 4, 5, 6) if late else (0, 2, 1, 3)
    act = acts[s.scene % len(acts)] if s.storm > (0.62 if late else 0.25) else 0
    if late and not act and s.storm > 0.3 and s.drive > 0.4 and s.scene % 2 == 0:
        act = 2
    lost = s.calm > 4 and s.opened > 8 and not act  # the breakdown
    m["boost"] = min(1.05, m["boost"] + beats / 15 * s.drive * alive) if s.drive > 0.4 else m["boost"] * np.exp(-beats / 6)
    m["blow"] += beats
    if s.drop or m["boost"] >= 1 and ear.beat or f.pad["blow off"].pressed:
        m["blow"], m["boost"], m["valve"] = 0.0, 0.0, (m["valve"] + 3) % 8
        m["goal"][:], m["vel"][:] = 0.0, -6.0
        m["big"] = bool(s.drop and late)
        if not act:
            m["turn"] = (m["turn"] + 1) % 4  # the lone dial moves house
    boost = 1.0 if f.pad["redline"].held else min(1.0, m["boost"])
    gone = m["blow"]
    hush = np.clip((gone - 3.6) / 0.4 if m["big"] else (gone - 1.5) / 1.5, 0, 1)  # the world waits for the valve

    # In a chorus the lone dial has a twin across the cube, so that both sides of the crowd get one
    twin = act == 0 and not lost and s.opened > 0

    # --- needles: a note throws the next one, and they're all on springs
    if h.note:
        m["turn"] = i = (m["turn"] + 1) % 4 if act or lost or m["turn"] < 0 else m["turn"]
        m["goal"][i] = 0.22 + 0.7 * np.clip(h.pitch, 0, 1)
        m["glow"][i] = 1.0
        if twin:
            m["goal"][(i + 2) % 4], m["glow"][(i + 2) % 4] = m["goal"][i], 1.0
    m["goal"] *= np.exp(-beats / 2.5)
    m["glow"] *= np.exp(-beats / 1.3)
    rest = 0.55 * boost + 0.035 * ear.thump
    for _ in range(2):
        step = min(beats, 0.1) / 2
        m["vel"] += ((np.maximum(m["goal"], rest) - m["val"]) * 130 - m["vel"] * 9) * step
        m["val"] = m["val"] + m["vel"] * step
    bounce = m["val"] < 0
    m["val"][bounce], m["vel"][bounce] = 0.0, np.abs(m["vel"][bounce]) * 0.35

    k = s.storm * hush * alive
    p = m["xyz"]

    # --- the turbo itself, which coasts when the kick goes away
    aim = 0.10 + 0.34 * boost if s.drive > 0.4 else 0.03 + 0.4 * min(1, s.calm / 28) ** 2  # and spools up again
    aim *= f.knob["wheel"]
    m["speed"] += (aim - m["speed"]) * (1 - np.exp(-beats / 3))
    m["spin"] = (m["spin"] + m["speed"] * beats * (0 if f.freeze else -1 if f.reverse else 1)) % 60.0
    heat = c["neon"] * (1 - boost**3) + c["red"] * boost**3
    if act == 6:
        # Two whole wheels through each other: violet, hot, and white where a blade cuts a blade
        one = blades(m["sweep"][0], m["spin"], 3, 0.27)
        two = blades(m["sweep"][2], -m["spin"], 3, 0.27)
        both, beat = one * two, k * (0.7 + 0.4 * ear.thump)
        rgb += ((one - both) * beat)[:, None] * heat + ((two - both) * beat * 1.6)[:, None] * c["plum"]
        rgb += (both * k)[:, None] * c["tip"]
    elif act == 5:
        # The engine: one cylinder a beat, 1-3-4-2
        if ear.beat:
            m["stroke"] = (m["stroke"] + 1) % 4
            m["fired"][(0, 2, 3, 1)[m["stroke"]]] = 0.0
        for i, (on, way) in enumerate(m["ways"]):
            age = m["fired"][i % 4]
            if age < 2.6:
                back = 2.9 * (age / 2.6) ** 0.7 - way  # how far behind the front of the slug
                slug = (back > 0) & (back < (1.1 if s.scene > 5 else 0.8))
                rgb[on] += (slug * k)[:, None] * (heat if i < 4 else c["plum"] * 1.5) + ((back > 0) & (back < 0.2))[:, None] * k * 0.8 * c["tip"]
        m["fired"] += beats
    elif act in (3, 4):
        axis = 2 if (s.scene // 2) % 2 == 0 else 0
        wheel = blades(m["sweep"][axis], m["spin"], 3, 0.33 + 0.06 * ear.thump)
        if act == 4:
            wheel *= p[:, axis] > 0.12
            other = blades(m["sweep"][axis], -m["spin"], 3, 0.33 + 0.06 * ear.thump) * (p[:, axis] < -0.12)
            rgb += (other * k * (0.75 + 0.4 * ear.thump))[:, None] * c["plum"] * 1.7
        rgb += (wheel * k * (0.75 + 0.4 * ear.thump))[:, None] * heat
    elif act == 2:
        # Shift lights: blocks close in along the top and bottom rails, post to middle, as boost climbs
        flat = np.where(np.abs(p[:, 0]) > np.abs(p[:, 2]), np.abs(p[:, 2]), np.abs(p[:, 0])) / 1.3
        block = np.floor((1 - flat) * 7)
        fill = 1.5 + boost * 5.5  # never fewer than two blocks at each post
        lit = (block <= fill) & (((1 - flat) * 7 % 1) < 0.68) & (np.abs(p[:, 1]) > 1.2) & m["ridge"]
        newest = lit & (block == np.floor(fill))
        rgb += (lit * k)[:, None] * heat + (newest * k * 0.6 * ear.thump)[:, None] * c["tip"]
        if late:  # the posts join in, solid violet, from both ends to the middle
            bar = (1 - np.abs(p[:, 1]) / 1.3) * 7
            rgb += ((bar < fill) & m["post"])[:, None] * k * 1.6 * c["plum"]
    elif lost:
        # Breakdown: the wheel runs down and a ring of exhaust drifts up through the frame
        m["smoke"] = (m["smoke"] + beats / 16) % 1.0
        calm = min(1.0, (s.calm - 4) / 4) * alive
        ring = inside(donut(p - np.array([0, 3.6 * m["smoke"] - 1.8, 0], np.float32), 1.45, 0.17))
        rgb += (ring * 0.7 * calm)[:, None] * c["red"]
        rgb += (blades(m["sweep"][2], m["spin"], 3, 0.07) * 0.9 * calm)[:, None] * c["plum"]

    # --- faces of the dials: tick marks behind the needle, and the redline
    lone = max(m["turn"], 0)
    for i, (on, u, v, value, tick) in enumerate(m["dials"]):
        shown = (1.0 if act == 1 else 0.0 if act or lost else i == lone or twin and i == (lone + 2) % 4) * alive * (hush if act else 1)
        if shown:
            rgb[on] += (tick * (value < max(m["val"][i], boost)) * shown * 0.9)[:, None] * c["neon"]
            rgb[on] += (tick * (value >= 0.78) * shown * (0.15 + 0.7 * boost * ear.thump))[:, None] * c["red"]
            if twin:  # the gauge's first third is one solid post, up to its needle
                bar = (value > 0) & (value < max(m["val"][i], 0.34)) & ~tick
                rgb[on] += (bar * shown * hush * (0.55 + 0.35 * ear.thump))[:, None] * c["neon"]
        if f.pad["redline"].held:  # every dial's redline burns solid, whatever else is on
            rgb[on] += ((value >= 0.78) & (value < 1.03))[:, None] * (0.75 + 0.25 * ear.thump) * c["red"]
    rgb *= s.light * (1 - 0.45 * h.shine)

    # --- blow-off: jets down three edges, chased by a shell of air
    if m["big"] and gone < 4:
        # All eight valves, an opposite pair on each beat, each blast hollowing out behind its front
        turn, age = int(gone), gone % 1.0
        v = m["valve"] ^ (0, 3, 5, 6)[turn]
        front, tail = (0.9 if turn == 0 else 0.75) + 0.27 * age, 1.05 * age
        near, far = ((d < front) & (d > tail) for d in (m["gaps"][:, v], m["gaps"][:, 7 - v]))
        rgb += ((near & ~far)[:, None] * c["valve"] + (far & ~near)[:, None] * c["neon"] + (near & far)[:, None] * c["tip"]) * s.light
    elif gone < 4:
        d = m["gaps"][:, m["valve"]]
        big = 1.0 if s.since < 4 else 0.75
        reach, tail = 0.4 + 0.75 * min(1.0, gone / 1.3) ** 0.7, max(0.0, gone - 0.7) * 0.9
        thick = m["ridge"] | (s.since < 4) & (d < 0.6)  # a drop's jets leave the valve at the truss's full width
        jet = (d < reach) & (d > tail) & (d < 1.03) & thick
        teeth = ((d * 9 - gone * 5) % 1 < 0.62) | (d > reach - 0.12) | (s.since < 4)  # solid on a drop
        air = skin(d - 1.25 * gone, 0.045) * np.clip(1.6 - gone, 0, 1)
        rgb += ((jet & teeth) * big + air * 0.8 * big)[:, None] * c["valve"] * s.light
        if s.since < 4 or late and s.scene >= 3:  # the drop opens the far valve too, and so do the later choruses
            d = m["gaps"][:, 7 - m["valve"]]
            thick = m["ridge"] | (s.since < 4) & (d < 0.6)
            jet = (d < reach) & (d > tail) & (d < 1.03) & thick & (((d * 9 - gone * 5) % 1 < 0.62) | (s.since < 4))
            rgb += (jet * 1.0)[:, None] * c["neon"]

    # --- the needles, last
    top = f.knob["needles"] * s.hero_light * alive
    trail = 0.65 if act < 2 else 0.0  # only a dial draws its arc; over the machinery the needle flies alone
    for i, (on, u, v, value, _) in enumerate(m["dials"]):
        idle = 0.45 if act == 1 or not act and (i == lone or twin and i == (lone + 2) % 4) else 0.0
        shine = max(idle, m["glow"][i]) * top
        if shine < 0.03:
            continue
        a = (m["val"][i] * 270 - 135) / 360 * TAU
        along, off = u * np.sin(a) + v * np.cos(a), np.abs(u * np.cos(a) - v * np.sin(a))
        needle = inside(off - 0.12 - 0.07 * m["glow"][i], 0.015) * (along > 0)
        arc = (value > 0) & (value < m["val"][i]) & (m["glow"][i] > 0.05)
        rgb[on] *= (1 - 0.8 * needle * min(1, shine))[:, None]
        rgb[on] += (needle * shine)[:, None] * c["tip"] + (arc * trail * m["glow"][i] * top)[:, None] * c["neon"]
