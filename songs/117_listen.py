"""A stethoscope for "Listen". A cold blue disc is pressed to one corner of a dark, hissing cube, and
every syllable goes up its Y of tubing: one pulse climbs a post, splits in two, and arrives in both ears
at once, in opposite top corners.

1. The noise: sparse blue static. It hushes around the disc. In a breakdown only the instrument is left,
   with a slow ripple where it touches, and the disc slides along the floor looking for something.
2. The heart: a small red ember in one corner. Under the first beats it sends a double knock, lub-dub,
   down one single vessel. Each kick is a knock.
3. The first drop finds it. The heart is a red fist: three hard bars gripping one corner, thrown open by
   the kick and clenching shut again. The snare opens a blue fist in the opposite corner, and the rest is
   black but for one heart-monitor trace: a white dot dragging a red line along the floor, up, over and down.
   Later it's seen by ultrasound, a thin sheet turning through the frame, then as four valves in crossed pairs.
4. The second drop has two hearts in opposite corners, one red, one rose. Each beat they send one bar each
   down a single bent path, a new path every time, and where the two meet it sparks white. Two people,
   listening.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, slab, turned

API = 1
SONG = {"title": "Listen", "artist": "Pola & Bryson/goddard.", "bpm": 173.96, "seconds": 226}
SWATCHES = {"ear": "#2f7dff", "vein": "#1226d8", "blood": "#ff0a1c", "rose": "#ff2f86", "breath": "#dcf0ff"}
KNOBS = {"voice": Knob(1.0, 0, 1.4), "heart": Knob(1.0, 0.2, 1.4)}
PACE = 1.5  # edges a beat


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    # Edges walked from each corner: along the frame that's just the sum of the three offsets
    walk = [(np.abs(xyz - c).sum(axis=1) / 2.6).astype(np.float32) for c in cube.corner_xyz]

    def on(legs):
        m = np.zeros(cube.n, np.float32)
        for a, b in legs:
            m[cube.route(a, b)[0]] = 1
        return m

    def trace(b):
        """How far round the monitor's line each light is, in edges: along, up, across, down, back. -9 is off it."""
        m = np.full(cube.n, -9, np.float32)
        stops = [b, b ^ 4, b ^ 6, b ^ 7, b ^ 5, b ^ 1, b]
        for leg, (p, q) in enumerate(zip(stops, stops[1:])):
            i = cube.route(p, q)[0]
            m[i] = leg + np.clip(walk[p][i], 0, 1)
        return m

    def paths(b):
        """The six ways from one heart to the other, three edges each."""
        ways = ((1, 2, 4), (4, 2, 1), (2, 1, 4), (1, 4, 2), (4, 1, 2), (2, 4, 1))
        return [on([(b, b ^ u), (b ^ u, b ^ u ^ v), (b ^ u ^ v, b ^ 7)]) for u, v, _ in ways]

    def tubing(b):
        i = np.flatnonzero(on([(b, b ^ 2), (b ^ 2, b ^ 6), (b ^ 2, b ^ 3)]))
        return i, walk[b][i]

    floor = [i for i in range(8) if not i & 2]
    valves = [np.array(v, np.float32) for v in ((-1.3, -1.3, 0), (1.3, 1.3, 0), (1.3, -1.3, 0), (-1.3, 1.3, 0))]
    return {
        "hero": Hero("voice", 280, 950), "score": Score(), "at": Place(cube), "xyz": xyz, "walk": walk,
        "tubes": {b: tubing(b) for b in floor},
        "gaps": [ball(xyz - c, 0).astype(np.float32) for c in cube.corner_xyz.astype(np.float32)],
        "ears": [np.flatnonzero(ball(xyz - c, 0) < 1.0) for c in cube.corner_xyz],
        "vessel": [on([(c, c ^ 1), (c ^ 1, c ^ 5), (c ^ 5, c ^ 7)]) for c in range(8)],
        "valves": [ball(xyz - v, 0) for v in valves],
        "trace": {b: trace(b) for b in (5, 2, 4, 7)}, "paths": {b: paths(b) for b in (5, 2, 4, 7)},
        "monitor": 0.0, "way": 0, "met": 0, "bell": 0, "was": 0, "slide": 1.0, "said": 0, "words": [], "red": [], "blue": [],
        "throb": 0.0, "cross": 0.0, "echo": np.zeros(cube.n, np.float32), "sweep": 0.0, "ripple": 0.0,
        "clock": 0.0, "spark": 0.0,
    }


def knock(d, age, tail):
    """Lub-dub: a hard front with a tail, and a short second one close behind."""
    lub, dub = age * PACE - d, age * PACE - d - tail - 0.16
    return (np.clip(lub * 30, 0, 1) * np.clip(1 - lub / tail, 0, 1)
            + 0.7 * np.clip(dub * 30, 0, 1) * np.clip((0.17 - dub) * 30, 0, 1))


def bar(d, front, length):
    """A solid bar with two hard ends, its front this far along."""
    return np.clip((front - d) * 40, 0, 1) * np.clip((d - front + length) * 40, 0, 1)


def render(f, rgb):
    s, c, k = f.state, f.colour, f.knob
    h, g, xyz = s["hero"], s["at"], s["xyz"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["words"], s["red"], s["blue"] = [], [], []
        s["echo"][:] = 0
    alive = min(1.0, 4 * f.energy)
    s["clock"] += beats
    storm, calm = sc.storm, 1 - sc.drive
    raging = storm > 0.45
    two = sc.drops >= 2
    scene = ("duet", "valves", "duet", "scan")[sc.scene % 4] if two else ("blood", "scan", "valves", "blood")[sc.scene % 4]
    heart = (5, 2, 4, 7)[(sc.scene // 2) % 4] if raging else 5

    # --- the hiss, which hushes round the disc ---------------------------------------
    s["slide"] = min(1.0, s["slide"] + beats / 2)
    way = s["slide"] ** 2 * (3 - 2 * s["slide"])
    disc = f.cube.corner_xyz[s["was"]] * (1 - way) + f.cube.corner_xyz[s["bell"]] * way
    off = s["gaps"][s["bell"]] if way >= 1 else ball(xyz - disc.astype(np.float32), 0)
    hiss = (1 - storm) * alive * (0.25 + 0.75 * sc.drive)
    if hiss > 0.01:
        tick = (g.grain * 977 + np.floor(s["clock"] * 2 + g.lane * 2) * 0.381966) % 1.0
        rgb += c["ear"] * ((tick > 0.95) * (off > 1.0) * hiss * (0.25 + 0.6 * ear.air))[:, None]

    # --- the heart ---------------------------------------------------------------------
    if sc.drop:
        s["red"], s["blue"], s["words"] = [[0.3, True, 0]], [], []  # already half way down the first edge
        s["monitor"] = 0.0
        s["throb"] = 1.0
    elif ear.kick and (not s["red"] or s["red"][-1][0] > 0.7):
        s["red"] = s["red"][-2:] + [[0.0, False, s["way"]]]
        s["way"] = (s["way"] + 1) % 6
        s["throb"] = 1.0
    if ear.snap and raging and (not s["blue"] or s["blue"][-1] > 1.4):
        s["blue"] = s["blue"][-1:] + [0.0]
        s["cross"] = 1.0
        if scene == "duet" and (not s["red"] or s["red"][-1][0] > 0.7):
            s["red"] = s["red"][-2:] + [[0.0, False, s["way"]]]
            s["way"] = (s["way"] + 1) % 6
    s["throb"] *= np.exp(-beats / 0.55)
    s["cross"] *= np.exp(-beats / 0.55)
    s["spark"] *= np.exp(-beats / 0.4)
    for p in s["red"]:
        before, p[0] = p[0], p[0] + beats
        if before * PACE < 1.5 <= p[0] * PACE:
            s["spark"], s["met"] = 1.0, p[2]  # half way: where two hearts meet
    s["red"] = [p for p in s["red"] if p[0] < 4.5]
    s["blue"] = [b + beats for b in s["blue"] if b < 4]
    d, back = s["walk"][heart], s["walk"][heart ^ 7]
    red, blue, rose, white = (np.zeros(f.cube.n, np.float32) for _ in range(4))
    if not raging:  # one ember and one vessel, stronger as it's found
        near = min(1.0, 0.45 + sc.opened / 160)
        red += inside(s["gaps"][heart] - 0.22 - 0.2 * s["throb"]) * (0.25 + 0.75 * s["throb"]) * near
        for age, _, _ in s["red"]:
            red += knock(d, age, 0.35) * s["vessel"][heart] * near * min(1, 0.3 + sc.drive)
    elif scene == "blood":
        # Two fists, corner against corner: thrown open by the kick and the snare, then clenching
        opened = np.clip(1.6 - sc.since / 2, 0, 1)  # the drop holds it wide open for a bar
        grip = max(0.98 * opened, 0.16 + 0.80 * s["throb"])
        red += bar(d, grip, 9) * (0.55 + 0.5 * max(s["throb"], opened))
        far = 0.94 * s["cross"]
        blue += bar(back, far, 9) * (far > 0.12) * 1.1
        for age, big, _ in s["red"]:
            if big:  # and one shock runs from the heart to the far corner
                red += bar(d, 1 + age * PACE, 0.28)
        s["monitor"] = (s["monitor"] + beats * PACE) % 6
        behind = (s["monitor"] - s["trace"][heart]) % 6
        line = (s["trace"][heart] >= 0) * (sc.since > 2)
        red += line * (behind < 1.1) * (d > grip) * 0.8
        white += line * (behind < 0.13) * 1.1
    elif scene == "duet":
        for age, big, way in s["red"]:
            path = s["paths"][heart][way]
            tail = 2.6 if big else 0.6
            red += bar(d, age * PACE, tail) * (d < 1.5) * path
            rose += bar(back, age * PACE, tail) * (back < 1.5) * path
        size = 0.13 + 0.22 * s["throb"]
        red += bar(d, size, 9) * 0.8
        rose += bar(back, size, 9) * 0.8
        white += (np.abs(d - 1.5) < 0.06 + 0.34 * s["spark"]) * (s["spark"] > 0.12) * s["paths"][heart][s["met"]] * 1.2
    elif scene == "valves":
        for i, gap in enumerate(s["valves"]):
            push = s["throb"] if i < 2 else s["cross"]
            r = 0.12 + 1.0 * push
            (red if i < 2 or not two else rose)[:] += inside(gap - r) * (0.35 + 0.75 * push)
    if raging and scene == "scan":
        s["sweep"] += beats * np.pi / 8 * (-1 if f.reverse else 1)
        sheet = inside(slab(turned(xyz, 0.6, s["sweep"], 0.3), 0.10))
        s["echo"] = np.maximum(s["echo"] * np.exp(-beats / 0.8), sheet).astype(np.float32)
        spot = f.cube.corner_xyz[heart] * np.array([1, 1, 0.0])  # between two corners
        beat = inside(ball(xyz - spot, 0.45 + 0.55 * s["throb"]))
        blue += s["echo"] * (s["echo"] > 0.12) * (g.grain > 0.6) * (1 - beat) * 1.2
        red += beat * (0.25 + 0.55 * s["echo"] + 0.55 * s["throb"])
        white += sheet * 0.85
    else:
        s["echo"] *= 0.9
    power = k["heart"] * alive
    for light, name in ((red, "blood"), (blue, "vein"), (rose, "rose"), (white, "breath")):
        i = np.flatnonzero(light > 0.02)
        rgb[i] += c[name] * (np.minimum(light[i], 1.2) * power)[:, None]
    # Everything holds its breath while someone's speaking
    rgb *= (1 - (0.35 + 0.25 * calm) * h.shine) * sc.light

    # --- the stethoscope ---------------------------------------------------------------------
    if h.note:
        s["said"] += 1
        if s["said"] % 8 == 0 and s["slide"] >= 1:  # listen somewhere else
            s["was"], s["bell"] = s["bell"], (s["bell"] ^ (4 if s["said"] // 8 % 2 else 1))
            s["slide"] = 0.0
        if sc.since > 2.5 and (not s["words"] or s["words"][-1][0] > 0.9):  # the drop is the heart's
            s["words"] = s["words"][-3:] + [[0.0, s["bell"]]]
    s["ripple"] = (s["ripple"] + beats / 4) % 1.0
    lit = np.zeros(f.cube.n, np.float32)
    soft = np.zeros(f.cube.n, np.float32)
    for word in s["words"]:
        word[0] += beats
        age, b = word
        if age > 3.2:
            continue
        i, along = s["tubes"][b]
        run = age * 1.6 - along
        lit[i] += np.clip(run * 25, 0, 1) * np.clip(1 - run / 0.4, 0, 1)
        if age < 1.1:
            continue
        for e in (b ^ 6, b ^ 3):  # both ears hear it together
            i = s["ears"][e]
            soft[i] += skin(s["gaps"][e][i] - 0.12 - 0.35 * (age - 1.1), 0.06) * np.exp((1.1 - age) / 0.6)
    s["words"] = [w for w in s["words"] if w[0] < 3.2]
    quiet = max(0.0, 1 - 1.1 * storm)
    soft[s["tubes"][s["bell"]][0]] += 0.32 * h.level * quiet * way  # the tubing itself
    soft += inside(off - 0.30 - 0.10 * h.level) * (0.45 + 0.55 * h.level) * quiet
    soft += skin(off - 0.4 - 0.9 * s["ripple"], 0.05) * (1 - s["ripple"]) * calm * 0.9
    i = np.flatnonzero(lit)
    rgb[i] *= (1 - 0.8 * np.minimum(lit[i], 1))[:, None]
    voice = k["voice"] * alive * sc.hero_light
    rgb[i] += c["breath"] * (lit[i] * 1.3 * voice)[:, None]
    i = np.flatnonzero(soft > 0.01)
    rgb[i] += c["ear"] * (soft[i] * voice)[:, None]
