"""A stethoscope for "Listen". A cold blue disc is pressed to one corner of a dark, hissing cube, and
every syllable goes up its Y of tubing: one pulse climbs a post, splits in two, and arrives in both ears
at once, in opposite top corners.

1. The noise: a little blue static that hushes around the disc, and one post of tubing that fills as high as
   the voice is loud. Later the tubing splits to both ears, an ember wakes in one corner, and lub-dub runs down
   one vessel, then two. Before the drop the disc finds the heart, and everything holds its breath.
2. The first drop is the heart: red bursts out of one corner to a hard edge half way round the frame, and a
   white shock runs on to the far corner. Then it's a fist, thrown open by the kick and clenching shut, with a
   blue one across from it on the snare and a heart-monitor trace between them.
   Later: ultrasound, a thin sheet turning through the frame. Four valves, red on the kick, blue on the snare.
   And the pulse running, a fist that leaps to the next corner on every hit and leaves blue where it was.
3. The breakdown is sonar in the dark: a thin blue ball grows from the disc and a red one from the heart, lit
   only where they cut the frame, white where they cross.
4. The second drop is two hearts, red and rose in opposite corners, each with three bars wide open and one
   white-hot edge joining them. Then they send bars down a single bent path, a new one every beat, and
   where they meet it sparks white. By the end both are running, always opposite. Two people, listening.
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
        "clock": 0.0, "spark": 0.0, "fill": 0.0, "sonar": 0.0, "run": 5, "ran": 4, "leg": 0, "hop": 9.0,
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
    scene = (("duet", "valves", "run", "scan", "run") if two else ("blood", "scan", "valves", "run", "blood"))[sc.scene % 5]
    floating = sc.calm > 6 and not raging
    hush = float(np.clip((sc.togo - 1) / 3, 0, 1))  # everyone stops to listen before a drop
    heart = (5, 2, 4, 7)[(sc.scene // 2) % 4] if raging else 5

    # --- the hiss, which hushes round the disc ---------------------------------------
    s["slide"] = min(1.0, s["slide"] + beats / 2)
    way = s["slide"] ** 2 * (3 - 2 * s["slide"])
    disc = f.cube.corner_xyz[s["was"]] * (1 - way) + f.cube.corner_xyz[s["bell"]] * way
    off = s["gaps"][s["bell"]] if way >= 1 else ball(xyz - disc.astype(np.float32), 0)
    hiss = (1 - storm) * alive * hush * (not floating) * min(1.0, 0.3 + sc.opened / 160)
    if hiss > 0.01:
        tick = (g.grain * 977 + np.floor(s["clock"] * 2 + g.lane * 2) * 0.381966) % 1.0
        rgb += c["ear"] * ((tick > 0.965) * (off > 1.0) * hiss * (0.25 + 0.6 * ear.air))[:, None]

    # --- the heart ---------------------------------------------------------------------
    if sc.drop:
        s["red"], s["blue"], s["words"] = [[0.3, True, 0]], [], []  # already half way down the first edge
        s["monitor"] = 0.0
        s["throb"], s["hop"] = 1.0, 0.0
        s["run"], s["ran"] = heart, heart ^ 1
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
    s["hop"] += beats
    if raging and scene == "run" and (ear.kick and s["hop"] > 0.7 or ear.snap and s["hop"] > 0.9):
        s["ran"], s["run"] = s["run"], s["run"] ^ (1, 2, 4)[s["leg"] % 3]
        s["leg"], s["hop"], s["throb"] = s["leg"] + 1, 0.0, 1.0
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
        near = min(1.0, 0.2 + sc.opened / 130)
        red += inside(s["gaps"][heart] - 0.22 - 0.2 * s["throb"]) * (0.25 + 0.75 * s["throb"]) * near
        if sc.opened > 60 and not floating:
            ways = s["vessel"][heart] if sc.opened < 128 else np.maximum(s["vessel"][heart], s["paths"][heart][4])
            for age, _, _ in s["red"]:
                red += knock(d, age, 0.35) * ways * near
    elif scene == "blood":
        # The drop holds the heart wide open for two beats, then it snaps back to a fist
        burst = float(np.clip((2.2 - sc.since) * 3, 0, 1))
        held = float(np.clip((5 - sc.since) / 2, 0, 1))
        grip = max(0.16 + 0.80 * s["throb"], 0.98 * held + 0.64 * burst)
        red += bar(d, grip, 9) * (0.55 + 0.6 * max(s["throb"], held))
        far = 0.94 * s["cross"] * (1 - burst)
        blue += bar(back, far, 9) * (far > 0.12) * 1.1
        if sc.since < 2:  # the shock that runs on to the far corner
            white += bar(d, 1.62 + 1.1 * sc.since, 0.24) * 1.2
        s["monitor"] = (s["monitor"] + beats * PACE) % 6
        behind = (s["monitor"] - s["trace"][heart]) % 6
        line = (s["trace"][heart] >= 0) * (sc.since > 4)
        red += line * (behind < 1.1) * (d > grip) * 0.8
        white += line * (behind < 0.13) * 1.1
    elif scene == "duet":
        for age, big, way in s["red"]:
            path = s["paths"][heart][way]
            tail = 2.6 if big else 0.6
            red += bar(d, age * PACE, tail) * (d < 1.5) * path
            rose += bar(back, age * PACE, tail) * (back < 1.5) * path
        held = float(np.clip((4 - sc.since) / 2, 0, 1)) if sc.scene == 0 else 0.0
        size = max(0.13 + 0.30 * s["throb"], 1.0 * held)  # both open together on the drop
        red += bar(d, size, 9) * (0.8 + 0.4 * held)
        rose += bar(back, size, 9) * (0.8 + 0.4 * held)
        if held:  # one white-hot edge joins them, and shrinks to where they meet
            white += (np.abs(d - 1.5) < 0.52 * held) * s["paths"][heart][s["way"]] * 1.2
        white += (np.abs(d - 1.5) < 0.06 + 0.34 * s["spark"]) * (s["spark"] > 0.12) * s["paths"][heart][s["met"]] * 1.2
    elif scene == "valves":
        for i, gap in enumerate(s["valves"]):
            push = s["throb"] if i < 2 else s["cross"]
            r = 0.25 + 1.35 * push
            (red if i < 2 else rose if two else blue)[:] += inside(gap - r) * (0.4 + 0.75 * push)
            white += skin(gap - r, 0.07) * (push > 0.15) * 0.9
    elif scene == "run":
        here, there = s["walk"][s["run"]], s["walk"][s["ran"]]
        grip = 0.18 + 0.80 * s["throb"]
        red += bar(here, grip, 9) * (0.6 + 0.6 * s["throb"])
        leap = 1.8 * s["hop"]
        if two:  # the other heart always lands opposite
            rose += bar(s["walk"][s["run"] ^ 7], grip, 9) * (0.6 + 0.6 * s["throb"])
            across = s["walk"][s["ran"] ^ 7]
            white += bar(across, leap, 0.22) * (across + s["walk"][s["run"] ^ 7] < 1.03) * 1.1
        else:
            left = 0.75 * s["throb"]
            blue += bar(there, left, 9) * (left > 0.1) * (here > grip) * 1.1
        white += bar(there, leap, 0.22) * (here + there < 1.03) * 1.1  # the leap itself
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
    if floating:
        s["sonar"] = (s["sonar"] + beats / 8) % 1.0
        out, home = s["sonar"], (s["sonar"] + 0.5) % 1.0
        ping = skin(off - 0.3 - 4.3 * out, 0.10) * (1 - 0.6 * out)
        echo = skin(s["gaps"][heart] - 0.3 - 4.3 * home, 0.10) * (1 - 0.6 * home)
        both = inside(np.maximum(np.abs(off - 0.3 - 4.3 * out), np.abs(s["gaps"][heart] - 0.3 - 4.3 * home)) - 0.3)
        blue += ping * 1.1
        red += echo
        white += both * 0.8
    power = k["heart"] * alive
    for light, name in ((red, "blood"), (blue, "vein"), (rose, "rose"), (white, "breath")):
        i = np.flatnonzero(light > 0.02)
        rgb[i] += c[name] * (np.minimum(light[i], 1.2) * power)[:, None]
    # Everything holds its breath while someone's speaking
    rgb *= (1 - (0.35 + 0.15 * calm) * h.shine * (sc.since > 4)) * sc.light

    # --- the stethoscope ---------------------------------------------------------------------
    if h.note:
        s["said"] += 1
        if sc.togo < 32:
            if s["bell"] != heart and s["slide"] >= 1:  # warmer: step along the floor to the heart
                gone = s["bell"] ^ heart
                s["was"], s["bell"] = s["bell"], s["bell"] ^ (gone & 1 or gone & 4)
                s["slide"] = 0.0
        elif s["said"] % 8 == 0 and s["slide"] >= 1:  # listen somewhere else
            s["was"], s["bell"] = s["bell"], (s["bell"] ^ (4 if s["said"] // 8 % 2 else 1))
            s["slide"] = 0.0
        if sc.since > 2.5 and (not s["words"] or s["words"][-1][0] > 0.9):  # the drop is the heart's
            s["words"] = s["words"][-3:] + [[0.0, s["bell"]]]
    split = sc.opened > 60 or sc.drops > 0  # at first there's one post, later both ears
    s["fill"] = max(h.level * h.on, s["fill"] - beats * 0.7)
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
        lit[i] += (split | (along < 1.03)) * np.clip(run * 25, 0, 1) * np.clip(1 - run / 0.4, 0, 1)
        if age < 1.1:
            continue
        for e in (b ^ 6, b ^ 3) if split else ():  # both ears hear it together
            i = s["ears"][e]
            soft[i] += skin(s["gaps"][e][i] - 0.12 - 0.35 * (age - 1.1), 0.06) * np.exp((1.1 - age) / 0.6)
    s["words"] = [w for w in s["words"] if w[0] < 3.2]
    quiet = max(0.0, 1 - 1.1 * storm)
    i, along = s["tubes"][s["bell"]]  # the tubing fills as far as the voice is loud
    soft[i] += (along < (2.05 if split else 1.03) * s["fill"]) * 0.32 * quiet * hush * (way >= 1)
    soft += inside(off - 0.30 - 0.10 * h.level) * (0.45 + 0.55 * h.level) * quiet
    soft += skin(off - 0.4 - 0.9 * s["ripple"], 0.05) * (1 - s["ripple"]) * calm * 0.9 * (not floating)
    i = np.flatnonzero(lit)
    rgb[i] *= (1 - 0.8 * np.minimum(lit[i], 1))[:, None]
    voice = k["voice"] * alive * sc.hero_light ** 2
    rgb[i] += c["breath"] * (lit[i] * 1.3 * voice)[:, None]
    i = np.flatnonzero(soft > 0.01)
    rgb[i] += c["ear"] * (soft[i] * voice)[:, None]
