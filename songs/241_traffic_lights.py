"""A city from a helicopter at night, when no two traffic lights agree.

Every edge is a two-way street and every corner a junction with its own signal, each on a different
odd cycle. The cars are dots, and a dot's colour is its way ahead: green while it can roll, red as it brakes,
so strings of green pull out of a junction and bunch up red against the next one. The bass and drums
are the throttle. Nothing moves far without them.

The voice is the helicopter's searchlight: a hard white beam from overhead that swings to another
junction on each syllable, opens as he sings, and turns that signal green, letting its queue go.

In the drop all eight signals agree for once. Green runs out of every corner and collides amber mid-street, then the jam breaks into one green necklace running nose to
tail round the whole frame, with the other four streets empty. Then the city falls out of step again:
two avenues, a red sheet and a green one, turn against each other and burn amber only where they cross,
and later the signals fail, blinking amber each in its own time over a crawling red jam. From the second
drop on, the necklace runs as two convoys, green one way and red the other, that flare amber as they pass.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Traffic Lights (feat. Thom Yorke)", "artist": "Flea/Thom Yorke", "bpm": 106.85, "seconds": 133}
SWATCHES = {"stop": "#ff0a08", "go": "#00f05a", "amber": "#ff8a00", "beam": "#e4ecff"}
KNOBS = {"traffic": Knob(1.0, 0.2, 1.6), "searchlight": Knob(1.0, 0, 1.4)}
PADS = {"all green": Pad("fire", "go"), "all red": Pad("hold", "stop"), "power cut": Pad("hold", "amber")}

CARS, GAP, LINE = 64, 0.052, 0.84  # a car's length, and where the stop line is along a street
CYCLE = np.array([5, 7, 9, 11, 6, 13, 8, 10.0])  # beats, one for each junction: they drift apart
LOOP = (0, 1, 3, 2, 6, 7, 5, 4)  # once through every junction without lifting the pen


def setup(cube):
    rng, at = cube.rng, Place(cube)
    lanes, number = [], {}
    for a in range(8):
        for d in (4, 2, 1):
            b = a ^ d
            idx, along = cube.route(a, b)
            way = cube.corner_xyz[b] - cube.corner_xyz[a]
            rel = cube.xyz[idx] - cube.corner_xyz[a]
            way = way / np.linalg.norm(way)
            near = np.linalg.norm(rel - (rel @ way)[:, None] * way, axis=1) < 0.17  # stay on the street
            number[a, b] = len(lanes)
            lanes.append((idx[near], along[near]))
    to = np.array([b for (a, b) in number])
    out = np.array([[number[b, b ^ d] for d in (4, 2, 1) if b ^ d != a] for (a, b) in number])
    lap = [cube.route(a, b) for a, b in zip(LOOP, LOOP[1:] + LOOP[:1])]
    signal = [np.flatnonzero(at.corner & (at.near == j) & (at.gaps[:, j] < 0.15)) for j in range(8)]
    return {
        "hero": Hero("voice", 260, 1100), "score": Score(fade=False), "at": at, "lanes": lanes, "to": to, "out": out,
        "lap_idx": np.concatenate([i for i, _ in lap]), "lap": np.concatenate([p + n for n, (_, p) in enumerate(lap)]),
        "signal": signal, "clock": 3.0, "forced": np.zeros(8), "ping": np.zeros(8), "was": np.zeros(8, bool),
        "lane": rng.integers(0, 24, CARS), "pos": rng.random(CARS) * 0.8, "speed": np.zeros(CARS), "roll": np.ones(CARS),
        "keen": 0.8 + 0.4 * rng.random(CARS), "convoy": 0.0, "wave": 99.0, "turn": 0.0,
        "aim": np.array([0.0, -1.0, 0.0]), "target": 0, "beam": 0.0,
    }


def drive(s, beats, throttle, go, rng):
    """Move every car: up to the one in front, or the line if the light is red."""
    lane, pos = s["lane"], s["pos"]
    order = np.lexsort((-pos, lane))
    front, l, p = np.full(CARS, 9.0), lane[order], pos[order]
    same = l[1:] == l[:-1]
    front[order[1:][same]] = p[:-1][same] - GAP
    held = ~go[s["to"][lane]] & (pos <= LINE + 0.01)
    room = np.where(held, np.minimum(front, LINE), front) - pos
    want = np.minimum(throttle * s["keen"], np.maximum(room, 0) * 9)
    s["speed"] += (want - s["speed"]) * (1 - np.exp(-beats / 0.12))
    free = np.clip((room - 0.012) / 0.03, 0, 1) > 0.5  # brake lights: is there anywhere to go?
    s["roll"] += (free - s["roll"]) * (1 - np.exp(-beats / 0.10))
    pos += np.clip(s["speed"] * beats, 0, np.maximum(room, 0))
    for i in np.flatnonzero(pos >= 1):
        ways = s["out"][lane[i]]
        busy = [np.count_nonzero(lane == w) for w in ways]
        lane[i] = ways[int(rng.integers(2)) if busy[0] == busy[1] else int(np.argmin(busy))]
        pos[i] -= 1


def render(f, rgb):
    st, h, g, c = f.state, f.state["hero"], f.state["at"], f.colour
    s = st["score"].follow(f, h)
    ear, way = s.ear, 0 if f.freeze else 1
    beats = way * f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["wave"], st["forced"][:], st["ping"][:] = 99.0, 0, 0
    if s.drop or f.pad["all green"].pressed:
        st["wave"], st["ping"][:] = 0.0, 1.0
    st["wave"] += beats
    st["clock"] += beats
    st["forced"] = np.maximum(st["forced"] - beats, 0)
    wave = st["wave"]
    flow = float(np.clip((17 - wave) / 1.5, 0, 1))  # the green necklace, sixteen beats of it
    second = s.drops >= 2
    # City, avenues, city, power cut: a district every eight bars
    district = 0 if flow > 0.5 else (s.scene + (2 if second else 0)) % 4
    cut = f.pad["power cut"].held or district == 3
    avenues = district == 1 and not cut

    # --- the signals ---
    if h.note:  # each syllable sends the beam to another junction, high notes to the top ones
        step = 1 + int(h.pitch * 2.9)
        st["target"] = (LOOP.index(st["target"]) + step) % 8
        st["target"] = LOOP[st["target"]]
        st["forced"][st["target"]] = 2.5
    go = (st["clock"] / CYCLE + np.arange(8) * 0.37) % 1.0 < 0.42
    go = (go | (st["forced"] > 0) | (flow > 0.5)) & (not f.pad["all red"].held)
    st["ping"] *= np.exp(-beats / 0.8)
    st["ping"][go != st["was"]] = 1.0
    st["was"] = go
    blink = (st["clock"] / (1.5 + 0.13 * CYCLE)) % 1.0 < 0.4
    quiet = 1 - 0.55 * h.shine
    for j, idx in enumerate(st["signal"]):
        if cut:
            rgb[idx] += c["amber"] * (0.75 * blink[j] * alive * quiet)
        else:
            rgb[idx] += (c["go"] if go[j] else c["stop"]) * ((0.16 + 0.7 * st["ping"][j]) * alive * quiet)

    # --- the traffic ---
    throttle = f.knob["traffic"] * (0.10 + 0.35 * ear.rumble + 1.0 * ear.thump) * (0.35 if cut else 1.0) * alive
    drive(st, beats, throttle, go | (cut & blink), f.cube.rng)
    street = (1 - flow) * (0.22 if avenues else 1.0) * (0.35 + 0.65 * alive) * (1 - 0.35 * h.shine)
    if street > 0.02:
        half = 0.019 * f.size
        for i in range(CARS):
            idx, along = st["lanes"][st["lane"][i]]
            p = st["pos"][i]
            roll = st["roll"][i]
            a, b = np.searchsorted(along, (p - half - 0.05 * roll, p + half))
            tone = c["go"] * roll + c["stop"] * (1 - roll)
            rgb[idx[a:b]] = np.maximum(rgb[idx[a:b]], tone * street)

    # --- the drop: every light green, one necklace ---
    st["convoy"] += beats * (0.30 + 0.75 * ear.thump) * f.knob["traffic"]
    if flow > 0:
        lap, idx = st["lap"], st["lap_idx"]
        beads = lambda v, n: (v * n % 1.0) < 0.62
        # it starts as eight queues at the lights and stretches until they join up
        long = min(1.0, 0.40 + wave / 9)
        one = ((st["convoy"] - lap) % 1.0 < long) & beads(lap - st["convoy"], 5)
        if second:
            half = (lap - st["convoy"]) % 4.0 < 2.2
            other = ((lap + 0.8 * st["convoy"]) % 4.0 < 2.2) & beads(lap + 0.8 * st["convoy"], 5)
            one = half & beads(lap - st["convoy"], 5)
            both = half & ((lap + 0.8 * st["convoy"]) % 4.0 < 2.2)
            tone = one[:, None] * c["go"] + other[:, None] * c["stop"]
            tone = np.where(both[:, None], c["amber"] * (one | other)[:, None], tone)
        else:
            tone = one[:, None] * c["go"]
        rgb[idx] = np.maximum(rgb[idx], tone * flow * (0.7 + 0.3 * ear.thump) * (1 - 0.15 * h.shine))

    if wave < 3:  # the moment they agree: green runs out of all eight junctions and collides mid-street
        front, arm = wave / 1.25, g.arm
        lit = (arm < front) & (arm > front - 0.75)
        hit = (arm > 0.80) & (wave > 1.0)
        fade = min(1.0, 1.5 * (3 - wave)) * max(0.0, 1 - 0.3 * wave)
        rgb[:] = np.maximum(rgb, c["go"] * (lit * fade)[:, None])
        rgb[hit] = c["amber"] * min(1.0, 1.0 * (3 - wave))

    # --- two avenues that light where they cross ---
    st["turn"] += beats * (0.05 + 0.10 * ear.thump)
    if avenues:
        xyz, turn = f.cube.xyz, st["turn"]
        red = inside(slab(turned(xyz, 0.7 * turn, 1.25 + 0.3 * np.sin(turn)), 0.13))
        green = inside(slab(turned(xyz, 2.0 - turn, 1.0), 0.13))
        both = red * green
        level = alive * (0.55 + 0.45 * ear.thump) * quiet
        rgb += c["stop"] * ((red - both) * level)[:, None] + c["go"] * ((green - both) * level)[:, None]
        rgb += c["amber"] * (both * alive)[:, None]

    # --- the searchlight: the voice ---
    here = np.array([0.0, 2.3, 0.0])
    goal = f.cube.corner_xyz[st["target"]] * np.array([1, 0.8, 1]) - here
    goal = goal / np.linalg.norm(goal)
    aim = st["aim"] + (goal - st["aim"]) * (1 - np.exp(-beats / 0.22))
    st["aim"] = aim = aim / max(np.linalg.norm(aim), 1e-3)
    st["beam"] += (h.level * h.shine - st["beam"]) * (1 - np.exp(-f.dt / 0.07))
    if st["beam"] > 0.03:
        rel = f.cube.xyz - here
        deep = rel @ aim
        wide = np.sqrt(np.maximum(np.square(rel).sum(axis=1) - deep**2, 0))
        lit = inside(wide - (0.09 + 0.12 * st["beam"]) * deep, 0.02) * (deep > 0)
        power = (lit * min(1.0, 1.5 * st["beam"]) * f.knob["searchlight"] * s.hero_light)[:, None]
        rgb *= 1 - np.minimum(power, 1)
        rgb += c["beam"] * power
    f.light("all green", c["go"], 0.2 + 0.8 * flow)
