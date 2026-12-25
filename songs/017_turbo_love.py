"""Turbo Love: the cube is a boost gauge. Every face is a dial, its needle on a real spring.

1. The needle (hero). Each note throws one face's needle, rosy white, to where its pitch sits on the
   dial. It overshoots and shivers, dragging a pink arc from zero. The next note takes the next face.
2. Boost. The kick fills a tank for about four bars. Tick marks catch, the redline corner burns.
3. Blow-off. When the tank is full a corner valve opens on the beat: mint jets run out along its three
   edges behind a thin shell of air, and every needle slams to zero. The song's only cold colour.
4. The turbo. A swept compressor wheel spins inside the frame, faster with the boost,
   seen only where its blades cut the truss. The big drop brings two, turning against each other, pink and violet: the love.

Intro: one dial, ticking over in the dark. Breakdown: the wheel coasts down, one ember ring of exhaust
drifts up. First drop: dials, shift lights, then one wheel. Second drop: the twin turbo.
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
        tick = np.abs((value * 12 + 0.5) % 1 - 0.5) < 0.13
        dials.append((on, u, v, value, tick & (value > -0.03) & (value < 1.03)))
    return {"hero": Hero("lead", 320, 1150), "score": Score(), "xyz": p, "dials": dials,
            "val": np.zeros(4), "vel": np.zeros(4), "goal": np.zeros(4), "glow": np.zeros(4), "turn": -1,
            "boost": 0.0, "blow": 99.0, "valve": 0, "gaps": np.linalg.norm(p[:, None] - cube.corner_xyz[None], axis=2).astype(np.float32) / 2.6,
            "spin": 0.0, "speed": 0.0, "smoke": 0.0,
            "sweep": {0: swept(p, 0), 2: swept(p, 2)}, "idled": False,
            "ridge": np.sort(np.abs(p), axis=1)[:, 1] > 1.2}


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
        m.update(boost=0.0, blow=99.0, speed=0.0, idled=False)

    # --- boost, and the valve that lets it go
    m["idled"] = m["idled"] or s.calm > 10 and s.opened > 8
    late = s.drops >= 2 or m["idled"]
    m["boost"] = min(1.05, m["boost"] + beats / 15 * s.drive * alive) if s.drive > 0.4 else m["boost"] * np.exp(-beats / 6)
    m["blow"] += beats
    if s.drop or m["boost"] >= 1 and ear.beat or f.pad["blow off"].pressed:
        m["blow"], m["boost"], m["valve"] = 0.0, 0.0, (m["valve"] + 3) % 8
        m["goal"][:], m["vel"][:] = 0.0, -6.0
    boost = 1.0 if f.pad["redline"].held else min(1.0, m["boost"])
    gone = m["blow"]
    hush = np.clip((gone - 1.5) / 1.5, 0, 1)  # the world waits for the valve

    # --- needles: a note throws the next one, and they're all on springs
    if h.note:
        m["turn"] = i = (m["turn"] + 1) % 4 if s.storm > 0.2 or m["turn"] < 0 or s.opened > 16 else m["turn"]
        m["goal"][i] = 0.22 + 0.7 * np.clip(h.pitch, 0, 1)
        m["glow"][i] = 1.0
    m["goal"] *= np.exp(-beats / 2.5)
    m["glow"] *= np.exp(-beats / 1.3)
    rest = 0.55 * boost + 0.035 * ear.thump
    for _ in range(2):
        step = min(beats, 0.1) / 2
        m["vel"] += ((np.maximum(m["goal"], rest) - m["val"]) * 130 - m["vel"] * 9) * step
        m["val"] = m["val"] + m["vel"] * step
    bounce = m["val"] < 0
    m["val"][bounce], m["vel"][bounce] = 0.0, np.abs(m["vel"][bounce]) * 0.35

    # --- which picture: 0 one dial, 1 four dials, 2 shift lights, 3 the wheel, 4 two wheels
    acts = (4, 1, 3, 2, 4, 3) if late else (1, 2, 3, 1)
    act = acts[s.scene % len(acts)] if s.storm > 0.25 else 0
    k = s.storm * hush * alive
    p = m["xyz"]

    # --- the turbo itself, which coasts when the kick goes away
    aim = (0.10 + 0.34 * boost) * f.knob["wheel"] if s.drive > 0.4 else 0.03
    m["speed"] += (aim - m["speed"]) * (1 - np.exp(-beats / 3))
    m["spin"] = (m["spin"] + m["speed"] * beats * (0 if f.freeze else -1 if f.reverse else 1)) % 60.0
    heat = c["neon"] * (1 - boost**3) + c["red"] * boost**3
    if act in (3, 4):
        axis = 2 if (s.scene // 2) % 2 == 0 else 0
        wheel = blades(m["sweep"][axis], m["spin"], 4, 0.24 + 0.08 * ear.thump)
        if act == 4:
            wheel *= p[:, axis] > 0.12
            other = blades(m["sweep"][axis], -m["spin"], 4, 0.24 + 0.08 * ear.thump) * (p[:, axis] < -0.12)
            rgb += (other * k * (0.6 + 0.5 * ear.thump))[:, None] * c["plum"] * 1.7
        rgb += (wheel * k * (0.6 + 0.5 * ear.thump))[:, None] * heat
    elif act == 2:
        # Shift lights: blocks close in along the top and bottom rails, post to middle, as boost climbs
        flat = np.where(np.abs(p[:, 0]) > np.abs(p[:, 2]), np.abs(p[:, 2]), np.abs(p[:, 0])) / 1.3
        block = np.floor((1 - flat) * 7)
        lit = (block <= boost * 7) & (((1 - flat) * 7 % 1) < 0.68) & (np.abs(p[:, 1]) > 1.2) & m["ridge"]
        newest = lit & (block == np.floor(boost * 7))
        rgb += (lit * k * 0.8)[:, None] * heat + (newest * k * 0.6 * ear.thump)[:, None] * c["tip"]
    elif s.calm > 4 and s.opened > 8:
        # Breakdown: the wheel runs down and a ring of exhaust drifts up through the frame
        m["smoke"] = (m["smoke"] + beats / 16) % 1.0
        calm = min(1.0, (s.calm - 4) / 4) * alive
        ring = skin(donut(p - np.array([0, 3.6 * m["smoke"] - 1.8, 0], np.float32), 1.45, 0.16), 0.12)
        rgb += (ring * 0.6 * calm)[:, None] * c["red"]
        rgb += (blades(m["sweep"][2], m["spin"], 3, 0.07) * 0.3 * calm)[:, None] * c["plum"]

    # --- faces of the dials: tick marks behind the needle, and the redline
    for i, (on, u, v, value, tick) in enumerate(m["dials"]):
        shown = (0.8 if act == 1 else 0.0 if act else 0.7 * (i == max(m["turn"], 0))) * alive * (hush if act else 1)
        if shown:
            rgb[on] += (tick * (value < max(m["val"][i], boost)) * shown * 0.55)[:, None] * c["neon"]
            rgb[on] += (tick * (value >= 0.78) * shown * (0.15 + 0.7 * boost * ear.thump))[:, None] * c["red"]
    rgb *= s.light * (1 - 0.45 * h.shine)

    # --- blow-off: jets down three edges, chased by a shell of air
    if gone < 4:
        d = m["gaps"][:, m["valve"]]
        big = 1.0 if s.since < 4 else 0.75
        reach, tail = 1.15 * min(gone, 1.6) ** 0.7, max(0.0, gone - 0.7) * 0.9
        jet = (d < reach) & (d > tail) & (d < 1.03) & m["ridge"]
        teeth = ((d * 9 - gone * 5) % 1 < 0.62) | (d > reach - 0.12)
        air = skin(d - 1.25 * gone, 0.045) * np.clip(1.6 - gone, 0, 1)
        rgb += ((jet & teeth) * big + air * 0.8 * big)[:, None] * c["valve"] * s.light
        if s.since < 4:  # the drop opens the far valve too, and the jets meet
            d = m["gaps"][:, 7 - m["valve"]]
            jet = (d < reach) & (d > tail) & (d < 1.03) & m["ridge"] & ((d * 9 - gone * 5) % 1 < 0.62)
            rgb += (jet * 1.0)[:, None] * c["neon"]

    # --- the needles, last
    top = f.knob["needles"] * s.hero_light * alive
    for i, (on, u, v, value, _) in enumerate(m["dials"]):
        idle = 0.45 if act == 1 or not act and i == max(m["turn"], 0) else 0.0
        shine = max(idle, m["glow"][i]) * top
        if shine < 0.03:
            continue
        a = (m["val"][i] * 270 - 135) / 360 * TAU
        along, off = u * np.sin(a) + v * np.cos(a), np.abs(u * np.cos(a) - v * np.sin(a))
        needle = inside(off - 0.10 - 0.05 * m["glow"][i], 0.015) * (along > 0)
        arc = (value > 0) & (value < m["val"][i]) & (m["glow"][i] > 0.05)
        rgb[on] *= (1 - 0.8 * needle * min(1, shine))[:, None]
        rgb[on] += (needle * shine)[:, None] * c["tip"] + (arc * 0.42 * m["glow"][i] * top)[:, None] * c["neon"]
