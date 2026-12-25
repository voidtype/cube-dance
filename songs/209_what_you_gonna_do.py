"""A junction at night in the rain, with its signals crossed. Go, stop, go, and nobody agrees.

Each post is a signal: red lamp at the top, amber, then green. The waterline runs round the middle
of the cube, and the puddle below it reflects the WRONG answer: red above green, green above red.
The voice works the lights. Every sung syllable is asked at another post, whose lamp flares white
hot, and the signals change with the phrase.
Intro: one signal alone, rain falling to the waterline and its reflection rising to meet it.
Breakdown: the junction is out of order, a single amber blinking. Drop: a green street and a red
street run the lights and cross, amber where they collide. Then traffic with headlights and brake
lights that really waits at red, two leaning sheets of light that cross, and a zebra crossing.
Second drop: the puddle wins, and the whole junction is upside down. Third: they finally agree.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "What You Gonna Do", "artist": "Riya, Zero T, Collette Warren", "bpm": 174, "seconds": 224}
SWATCHES = {"stop": "#ff0a12", "wait": "#ff8a00", "go": "#00f56a", "rain": "#2b62ff", "lamp": "#fff1d6"}
KNOBS = {"signals": Knob(1.0, 0, 1.5), "traffic": Knob(1.0, 0, 1.5), "rain": Knob(1.0, 0, 1.5)}
PADS = {"change": Pad("fire", "go"), "out of order": Pad("hold", "wait")}
LAMPS = ((0.81, 1.01), (0.665, 0.785), (0.525, 0.64))  # stop, wait, go, as on a real one


def setup(cube):
    at = Place(cube)
    flat = np.stack((at.x, at.y, at.z), 1)
    column = np.hypot(np.abs(at.x) - 1, np.abs(at.z) - 1) < 0.2
    deck = (np.abs(at.y) > 0.9) & ~column
    near = [np.flatnonzero((column | deck) & (at.quarter == q)) for q in range(4)]
    return {"at": at, "near": near, "wires": np.flatnonzero(at.post), "hero": Hero("voice", 280, 1100), "score": Score(), "flat": flat,
            "column": column, "axis": np.abs(flat).argmin(axis=1), "pace": 0.7 + 0.6 * at.lane,
            "deck": deck, "reach": np.zeros(4),
            # which way the signals point: 0 lets the first street go, 1 the other
            "way": 0, "changed": 99.0, "travel": np.zeros(2), "speed": np.zeros(2), "fall": 0.0,
            "flare": np.zeros(4), "ask": 0, "lean": 0.0, "rings": [], "beat": 0}


def cut_along(g, idx, fall):
    """The same slices, lying down on the road."""
    return np.sin((g.x[idx] + g.z[idx]) * 24 + 9 * fall) > -0.3


def signal(up, state):
    """One lamp out of three."""
    low, high = LAMPS[state]
    return ((up > low) & (up < high)).astype(np.float32)


def render(f, rgb):
    st, c, k, g = f.state, f.colour, f.knob, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"].clear()
        st["flare"][:] = 0
    alive = min(1.0, 4 * f.energy)
    flipped, agree = s.drops % 3 == 2, s.drops > 0 and s.drops % 3 == 0
    up = 1 - g.up if flipped else g.up
    storm, lamps = s.storm, (c["stop"], c["wait"], c["go"])
    broken = f.pad["out of order"].held or s.drops > 0 and s.calm > 10

    # --- the signals change ----------------------------------------------------------
    st["changed"] += beats
    st["beat"] += int(ear.beat)
    if h.note:
        st["ask"] = (st["ask"] + (1 if st["way"] else 3)) % 4
        st["flare"][st["ask"]] = 1.0
    if (h.note and st["changed"] > 3.5 or ear.beat and st["changed"] > 7.5 or s.drop
            or f.pad["change"].pressed):
        st["way"] ^= 1
        st["changed"] = 0.0
    amber = st["changed"] < 0.75
    st["flare"] *= np.exp(-beats / (2.2 if h.on else 0.9))

    # --- rain, and its reflection rising to meet it ------------------------------------
    st["fall"] += beats * (0.16 + 0.12 * storm)
    w = st["wires"]
    drop = (np.abs(g.up[w] - 0.5) * 2 + st["fall"] * st["pace"][w] + g.lane[w] * 7) % 1.0
    many = 0.35 + 0.25 * (s.drive < 0.5)
    wet = (drop < 0.07) * (g.lane[w] * 13 % 1 < many)
    rgb[w] += c["rain"] * (wet * alive * k["rain"] * (1 - 0.6 * storm))[:, None]
    # A snare drops something heavier in the puddle: a ring runs out across the wet square
    if ear.snap:
        st["rings"] = st["rings"][-2:] + [[0.0, *(f.cube.rng.random(2) * 1.6 - 0.8)]]
    for ring in st["rings"]:
        ring[0] += beats
        gap = np.abs(np.hypot(g.x - ring[1], g.z - ring[2]) - 1.1 * ring[0])
        rgb += c["rain"] * ((gap < 0.13) * (up < 0.07) * np.exp(-ring[0] / 1.1) * 1.3 * alive * k["rain"])[:, None]

    # --- the two streets -----------------------------------------------------------------
    act = s.scene % 3
    if storm > 0.02 and (s.drops or s.opened > 48):
        going = np.array([st["way"] == 0, st["way"] == 1]) & (not amber)
        st["speed"] += (going * (0.22 + 0.25 * ear.thump) - st["speed"]) * (1 - np.exp(-beats / 0.35))
        st["travel"] += st["speed"] * beats
        gain = 1.3 * storm * k["traffic"]
        if act == 0:  # headlights, a dark gap, tail lights. The street on red stands and brakes.
            for road, axis in enumerate((0, 2)):
                side = np.where(st["flat"][:, 2 - axis] > 0, 1, -1) * np.where(up > 0.5, 1, -1)
                car = (side * st["flat"][:, axis] * 0.7 - st["travel"][road] + 0.2 * side) % 1.0
                here = st["deck"] & (st["axis"] == axis)
                rgb += c["lamp"] * (here * (car > 0.74) * gain * (0.9 if going[road] else 0.3))[:, None]
                brake = 0.40 if going[road] else 0.7 + 0.5 * ear.thump
                rgb += c["stop"] * (here * (car > 0.22) * (car < 0.54) * gain * brake)[:, None]
        elif act == 1:  # two sheets lean across each other, amber where they collide
            st["lean"] += beats * (0.10 + 0.10 * ear.thump) * (-1 if flipped else 1)
            a = inside(slab(turned(f.cube.xyz, 0.0, 0.0, st["lean"]), 0.19), 0.015)
            b = inside(slab(turned(f.cube.xyz, 0.0, st["lean"] + 1.57, 0.0), 0.19), 0.015)
            both, glow = a * b, gain * (0.7 + 0.4 * ear.thump)
            rgb += c["go"] * ((a - both) * glow)[:, None] + c["stop"] * ((b - both) * glow)[:, None]
            rgb += (c["wait"] + 0.25 * c["lamp"]) * (both * gain * 1.3)[:, None]
        else:  # a zebra crossing: one street's stripes at a time, a step on every beat
            axis = (0, 2)[st["way"]]
            step = st["beat"] % 2
            stripe = (np.floor((st["flat"][:, axis] + 1) * 3.5).astype(int) + step + (up > 0.5)) % 2 == 0
            here = st["deck"] & (st["axis"] == axis)
            rgb += c["lamp"] * (here * stripe * gain * (0.38 + 0.5 * ear.thump))[:, None]

    # --- the crash: both streets go at once ------------------------------------------------
    if s.since < 4:
        p = s.since
        front = -1.15 + 1.15 * p if p < 2 else 1.15 * (p - 1)
        side = -1 if flipped else 1
        a, b = np.abs(side * g.x - front) < 0.16, np.abs(side * g.z - front) < 0.16
        rgb *= 0.12 + 0.88 * min(1.0, p / 4) ** 2
        fade = min(1.0, 4 - p)
        rgb += c["go"] * ((a & ~b) * fade)[:, None] + c["stop"] * ((b & ~a) * fade)[:, None]
        rgb += (c["wait"] + 0.4 * c["lamp"]) * ((a & b) * 1.3 * fade)[:, None]
    rgb *= (1 - 0.4 * h.shine) * s.light

    # --- the signals, worked by the voice -----------------------------------------------------
    lit = 1 if s.drops == 0 and s.opened < 32 else 2 if s.drops == 0 else 4
    st["reach"] += (st["flare"] * h.level - st["reach"]) * (1 - np.exp(-beats / 0.25))
    reach = st["reach"]
    for post in range(4):
        shown = 1.0 if [0, 2, 1, 3].index(post) < lit else 0.0
        flare = st["flare"][post]
        power = max(shown * (0.34 + 0.3 * storm), 0.0) + flare * (0.35 + 0.65 * h.level)
        state = 1 if amber else 2 if (post % 2) == st["way"] else 0
        other = state if agree else 1 if state == 1 else 2 - state
        if broken:  # out of order: one amber blinks over two bars, and the voice still gets through
            blink = st["beat"] % 4 < 2 if s.drive > 0.4 else (f.t / s.span) % 4 < 2
            state = other = 1
            power = 0.7 * (post == 0) * blink + flare * (0.35 + 0.65 * h.level)
        if power < 0.01:
            continue
        power *= alive * k["signals"] * s.hero_light
        idx = st["near"][post]
        here, high = st["column"][idx], up[idx]
        mirror = 1 - high + 0.018 * np.sin(high * 70 + 15 * st["fall"] + 5 * g.lane[idx])
        cut = np.sin(high * 95 + 9 * st["fall"]) > -0.35  # the puddle breaks its picture in slices
        # Singing throws the light out along the rails: the answer above, the wrong one on the wet road
        beam = ~here & (g.arm[idx] < 0.9 * reach[post])
        real = signal(high, state) * here + 0.9 * (beam & (high > 0.5))
        wrong = signal(mirror, other) * here * cut + 0.9 * (beam & (high < 0.5) & cut_along(g, idx, st["fall"]))
        rgb[idx] += (lamps[state] + c["lamp"] * 0.45 * flare) * (real * power * 1.3)[:, None]
        rgb[idx] += lamps[other] * (wrong * power * 1.1)[:, None]
    f.light("change", lamps[1 if amber else 2 if st["way"] else 0], 1.0)
