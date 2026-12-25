"""A junction at night in the rain, with its signals crossed. Go, stop, go, and nobody agrees.

Each post is a signal: red lamp at the top, amber, then green. The waterline runs round the middle
of the cube, and the puddle below it reflects the WRONG answer: red above green, green above red.
The voice works the lights. Every sung syllable is asked at another post, whose lamp flares white
hot, and the signals change with the phrase.
Intro: one signal alone, its whole post counting down: red climbs it while you wait, green drains
away while you may go. Then the next post joins with the other answer, then the stop lines.
Breakdown: the junction is out of order, a single amber blinking, and one lone car wanders the empty
streets with its headlights on. Drop: a green wall and a red wall jump the lights, one move on every
beat, and the post where they collide burns amber: the crash walks round the junction. Then traffic
that really waits at red, two leaning sheets of light that cross, a zebra crossing, and a yellow box
junction hatched across two facing sides at a time. Second drop: the puddle wins, and red and green
slosh through each other, floor to ceiling. Third: they finally agree. Every post goes green at once
and the crossing opens in all directions.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, inside, slab, turned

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
    post = (np.abs(at.x) > 0.6) & (np.abs(at.z) > 0.6)
    rail = (np.abs(at.y) > 0.6) & ~post
    near = [np.flatnonzero((column | deck) & (at.quarter == q)) for q in range(4)]
    return {"at": at, "near": near, "wires": np.flatnonzero(at.post), "hero": Hero("voice", 280, 1100), "score": Score(), "flat": flat,
            "column": column, "axis": np.abs(flat).argmin(axis=1), "pace": 0.7 + 0.6 * at.lane,
            "deck": deck, "post": post, "rail": rail, "reach": np.zeros(4),
            # which way the signals point: 0 lets the first street go, 1 the other
            "way": 0, "changed": 99.0, "travel": np.zeros(2), "speed": np.zeros(2), "fall": 0.0,
            "flare": np.zeros(4), "ask": 0, "lean": 0.0, "rings": [], "beat": 0, "swapped": False, "heard": 0.0,
            "car": Walkers(cube, 1), "road": [], "alone": 0.0}


def cut_along(g, idx, fall):
    """The same slices, lying down on the road."""
    return np.sin((g.x[idx] + g.z[idx]) * 24 + 9 * fall) > -0.3


def stepped(p, turns):
    """-1 or 1: where a wall stands that crosses over quickly on some beats. ``turns(n)`` counts its moves."""
    n = int(p)
    now, was = (1 - 2 * (turns(m) % 2) for m in (n, max(n - 1, 0)))
    go = min(1.0, (p - n) / 0.4)
    return was + (now - was) * go * go * (3 - 2 * go)


def crash(f, g, st, s, kind, size):
    """Eight beats of nobody (or everybody) stopping: green, red and amber masks, and white. ``size`` widens them."""
    p, xyz = s.since, f.cube.xyz
    white = np.zeros(len(xyz), np.float32)
    wide = (0.27 - 0.02 * p) * size
    if kind == 1:  # green takes one side, red the next, and they move in turn
        a = np.abs(g.x - 0.9 * stepped(p, lambda n: (n + 1) // 2)) < wide
        b = np.abs(g.z - 0.9 * stepped(p, lambda n: n // 2)) < wide
    elif kind == 2:  # the water tips over: floor and ceiling change places through each other
        tip = 0.27 * stepped(p, lambda n: (n + 1) // 2)
        level = turned(xyz, 0.6, 0.0, tip)[:, 1]
        high = 1.0 * stepped(p, lambda n: n // 2)
        a, b = np.abs(level - high) < 0.32 * size, np.abs(level + high) < 0.32 * size
    else:  # all green. The posts stand solid, then shutter upwards, and white stripes cross every way
        a = st["post"] & ((p < 1) | ((g.up * 1.5 - 0.5 * p) % 1.0 < 0.62 * size))
        b = np.zeros(len(xyz), bool)
        white = (st["rail"] & ((g.arm * 1.5 + 0.5 * p) % 1.0 < 0.42 * size)).astype(np.float32)
    return a & ~b, b & ~a, a & b, white


def signal(up, state, wide=0.0):
    """One lamp out of three. A sung note opens it wider."""
    low, high = LAMPS[state]
    low, high = low - wide, high + wide * (state > 0)
    return ((up > low) & (up < high)).astype(np.float32)


def render(f, rgb):
    st, c, k, g = f.state, f.colour, f.knob, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"].clear()
        st["flare"][:] = 0
        st["road"].clear()
        st["heard"], st["swapped"] = 0.0, False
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
    if s.drop:
        st["swapped"] = False
    elif f.pad["change"].pressed:  # in a crash the two walls trade colours at once
        st["swapped"] = not st["swapped"]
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

    # --- nobody about: one car wanders the empty junction, its tail light a little way behind ----
    st["alone"] += (float(broken and s.drive < 0.5) - st["alone"]) * (1 - np.exp(-beats / 1.5))
    if st["alone"] > 0.02:
        st["car"].move(0.16 * beats)
        st["road"].append(st["car"].at[0])
        st["road"] = st["road"][-240:]
        way, gone, back = st["road"], 0.0, len(st["road"]) - 1
        while back > 0 and gone < 0.62:
            gone += float(np.abs(way[back] - way[back - 1]).sum())
            back -= 1
        for there, size, tint, power in ((way[-1], 0.36, c["lamp"], 1.3), (way[back], 0.26, c["stop"], 1.2)):
            spot = np.square(f.cube.xyz - there).sum(axis=1) < size * size
            rgb[spot] += tint * (power * st["alone"] * alive * k["traffic"])

    # --- waiting: the post itself counts down. Red climbs it, green drains out of it --------------
    st["heard"] += beats * alive
    if s.drops == 0 and not broken and storm < 0.9:
        count = min(1.0, st["changed"] / 4)
        gain = alive * k["signals"] * (1 - storm) * (0.6 + 0.2 * ear.thump)
        for post in (0, 1)[:1 if st["heard"] < 48 else 2]:
            free = post == st["way"]  # neighbours never agree
            tall = 1.0 - 0.6 * count if free else 0.4 + 0.6 * count
            here = st["column"] & (g.quarter == post) & (g.up < tall)
            rgb += lamps[1 if amber else 2 if free else 0] * (here * gain)[:, None]
        if st["heard"] >= 72:  # and the street that has to wait gets stop lines drawn across it
            line = st["rail"] & (st["axis"] == (2, 0)[st["way"]]) & (g.arm < 0.3 + 0.9 * count)
            rgb += c["stop"] * (line * gain)[:, None]

    # --- the two streets -----------------------------------------------------------------
    act = (s.scene + (3, 0, 2)[s.drops % 3]) % 4 if s.drops else 0
    late = s.scene >= 4 or s.drops > 1  # it gets busier: cars take the posts, the sheets split in two
    jam = s.since < 8  # nothing else moves during a crash
    if storm > 0.02 and not jam and (s.drops or s.opened > 48):
        going = np.array([st["way"] == 0, st["way"] == 1]) & (not amber)
        st["speed"] += (going * (0.22 + 0.25 * ear.thump) - st["speed"]) * (1 - np.exp(-beats / 0.35))
        st["travel"] += st["speed"] * beats
        gain = 1.3 * storm * k["traffic"]
        if act == 0:  # headlights, a dark gap, tail lights. The street on red stands and brakes.
            for road, axis in enumerate((0, 2)):
                side = np.where(st["flat"][:, 2 - axis] > 0, 1, -1) * np.where(up > 0.5, 1, -1)
                car = (side * st["flat"][:, axis] * 0.7 - st["travel"][road] + 0.2 * side) % 1.0
                here = st["rail"] & (st["axis"] == axis)
                rgb += c["lamp"] * (here * (car > 0.74) * gain * (1.0 if going[road] else 0.4))[:, None]
                brake = 0.40 if going[road] else 0.7 + 0.5 * ear.thump
                rgb += c["stop"] * (here * (car > 0.3) * (car < 0.54) * gain * brake)[:, None]
            if late:  # and up the walls
                climb = np.where(g.quarter % 2, 1, -1) * g.up - st["travel"].sum() * 0.7
                here = st["post"] & (g.quarter % 2 == st["way"]) & (np.abs(g.y) < 0.9)
                rgb += c["lamp"] * (here * (climb % 1.0 > 0.8) * gain)[:, None]
                rgb += c["stop"] * (here * (climb % 1.0 < 0.3) * gain * 0.8)[:, None]
        elif act == 1:  # two sheets lean across each other, amber where they collide
            st["lean"] += beats * (0.10 + 0.10 * ear.thump) * (-1 if flipped else 1)
            a, b = slab(turned(f.cube.xyz, 0.0, 0.0, st["lean"]), 0.0), slab(turned(f.cube.xyz, 0.0, st["lean"] + 1.57, 0.0), 0.0)
            a, b = (inside(np.abs(d - 0.45) - 0.17 if late else d - 0.27, 0.015) for d in (a, b))
            both, glow = a * b, gain * (0.75 + 0.35 * ear.thump)
            rgb += c["go"] * ((a - both) * glow)[:, None] + c["stop"] * ((b - both) * glow)[:, None]
            rgb += (c["wait"] + 0.25 * c["lamp"]) * (both * gain * 1.3)[:, None]
        elif act == 2:  # a zebra crossing: one street's stripes at a time, a step on every beat
            axis = (0, 2)[st["way"]]
            step = st["beat"] % 2
            stripe = (np.floor((st["flat"][:, axis] + 1) * 3.5).astype(int) + step + (up > 0.5)) % 2 == 0
            here = st["rail"] & (st["axis"] == axis)
            rgb += c["lamp"] * (here * stripe * gain * (0.5 + 0.4 * ear.thump))[:, None]
            if late:  # the crossing goes on up two of the posts
                rung = (np.floor(g.up * 7).astype(int) + step) % 2 == 0
                rgb += c["go"] * (st["post"] & (g.quarter % 2 == st["way"]) & rung)[:, None] * (0.75 * gain)
            # whoever has to wait stands behind a solid red line
            line = st["rail"] & (st["axis"] == 2 - axis) & (up < 0.5)
            rgb += c["stop"] * (line * gain * 0.55)[:, None]
        else:  # a yellow box junction: hatched across two facing sides, the other two every two beats
            turn = st["beat"] // 2 % 2
            out, along = (g.x, g.z) if turn == 0 else (g.z, g.x)
            hatch = ((along + np.sign(out) * g.y) * 1.3 + 0.25 * (st["beat"] % 2)) % 1.0 < 0.5
            glow = gain * (0.75 + 0.35 * ear.thump)
            rgb += c["wait"] * ((np.abs(out) > 0.8) * hatch * glow)[:, None]
            # and somebody is stuck between them, until they all agree and it clears
            stuck = (np.abs(out) < 0.8) & st["rail"] & ((up > 0.5) == late)
            rgb += c["go" if agree else "stop"] * (stuck * gain * 0.75)[:, None]

    # --- the crash: both streets go at once ------------------------------------------------
    if jam:
        rgb *= 0.06
    rgb *= (1 - 0.4 * h.shine) * s.light
    if jam:
        p = s.since
        go, stop, hit, white = crash(f, g, st, s, 3 if agree else 2 if flipped else 1, 0.4 + 0.6 * k["traffic"])
        # Full on for the first beat, then each move lands and sinks a little
        fade = (1.0 if p < 1 else 1 - 0.35 * (p % 1.0)) * min(1.0, 8 - p) * s.light * (0.2 + 0.8 * k["signals"])
        ours, theirs = (c["stop"], c["go"]) if st["swapped"] else (c["go"], c["stop"])
        if f.pad["out of order"].held:
            ours = theirs = c["wait"]
        rgb += ours * (go * fade)[:, None] + theirs * (stop * fade)[:, None]
        rgb += (c["wait"] + 0.15 * c["lamp"]) * (hit * 1.3 * fade)[:, None] + c["lamp"] * (white * fade)[:, None]

    # --- the signals, worked by the voice -----------------------------------------------------
    lit = 1 if s.drops == 0 and s.opened < 32 else 2 if s.drops == 0 else 4
    st["reach"] += (st["flare"] * h.level - st["reach"]) * (1 - np.exp(-beats / 0.25))
    reach = st["reach"]
    st["blink"] = (st.get("blink", 0.0) + beats) % 4
    for post in range(4):
        shown = 1.0 if [0, 2, 1, 3].index(post) < lit else 0.0
        flare = st["flare"][post]
        power = max(shown * (0.4 + 0.35 * storm) * (0.15 if jam else 1.0), 0.0) + flare * (0.35 + 0.65 * h.level)
        state = 1 if amber else 2 if (post % 2) == st["way"] else 0
        other = state if agree else 1 if state == 1 else 2 - state
        if broken:  # out of order: one amber blinks over two bars, and the voice still gets through
            blink = st["beat"] % 4 < 2 if s.drive > 0.4 else st["blink"] < 2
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
        beam = ~here & (g.arm[idx] < 1.15 * reach[post])
        wide = 0.11 * flare
        real = signal(high, state, wide) * here + 0.9 * (beam & (high > 0.5))
        wrong = signal(mirror, other, wide) * here * cut + 0.9 * (beam & (high < 0.5) & cut_along(g, idx, st["fall"]))
        rgb[idx] += (lamps[state] + c["lamp"] * 0.45 * flare) * (real * power * 1.3)[:, None]
        rgb[idx] += lamps[other] * (wrong * power * 1.1)[:, None]
    f.light("change", lamps[1 if amber else 2 if st["way"] else 0], 1.0)
