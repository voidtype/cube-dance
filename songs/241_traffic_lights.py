"""A city from a helicopter at night, when no two traffic lights agree.

Every edge is a two-way street and every corner a junction with its own signal, each on a different
odd cycle. The cars are dots, and a dot's colour is its way ahead: green while it can roll, red as it brakes,
so strings of green pull out of a junction and bunch up red against the next one. The bass and drums
are the throttle. Nothing moves far without them.

The voice is the helicopter's searchlight: a hard white beam from overhead that swings to another
junction on each syllable, opens as he sings, and turns that signal green. A white dash of headlights
races away from it down each of its three streets.

The city wakes one street at a time, then locks up: every signal red but the one he's singing at. The
power dips to black, and in the drop all eight signals agree for once. Eight blocks of green stand at the
corners, then run at each other and collide amber mid-street. The jam breaks into one green necklace round
the frame, then two convoys, green one way and red the other, that flare amber as they pass. After it:
two avenues, a red sheet and a green one, that burn amber only where they cross; a few late-night streets;
a power cut, blinking amber over a crawling red jam; and a roundabout, green racing round the six edges of
a tilted ring while red queues wait at one end of the cube, then the other. A later drop is a crash
instead: four junctions run green, four run red, and the convoys come first.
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
RING = (1, 3, 2, 6, 4, 5)  # the roundabout: six edges that miss two opposite corners, 0 and 7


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
    ring = [cube.route(a, b) for a, b in zip(RING, RING[1:] + RING[:1])]
    # The order the streets wake in, the same for both directions
    street = np.array([min(a, b) * 8 + max(a, b) for (a, b) in number])
    first = [min(a, b) * 8 + max(a, b) for a, b in zip(LOOP, LOOP[1:] + LOOP[:1])]
    first += [v for v in np.unique(street) if v not in first]
    return {
        "ring_idx": np.concatenate([i for i, _ in ring]), "ring": np.concatenate([p + n for n, (_, p) in enumerate(ring)]),
        "wakes": np.array([first.index(v) for v in street]), "number": number, "dash": [], "round": 0.0,
        "party": np.array([bin(j).count("1") % 2 for j in range(8)])[at.near],  # neighbours always differ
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
        st["dash"].clear()
    if s.drop or f.pad["all green"].pressed:
        st["wave"], st["ping"][:] = 0.0, 1.0
    st["wave"] += beats
    st["clock"] += beats
    st["forced"] = np.maximum(st["forced"] - beats, 0)
    wave = st["wave"]
    flow = float(np.clip((32.5 - wave) / 0.5, 0, 1))  # every light green: necklace, then convoys
    second = s.drops >= 2 and s.drops % 2 == 0
    # A district every eight bars. The jam is only ever on the way to the first drop.
    plan = ("city", "avenues", "late", "cut", "ring") if s.drops else ("city", "jam", "avenues", "cut", "ring")
    district = "green" if flow > 0.5 else plan[s.scene % 5]
    if f.pad["power cut"].held:
        district = "cut"
    cut, jam = district == "cut", district == "jam"
    avenues, ring = district == "avenues", district == "ring"
    dim = float(np.clip(s.togo - 1, 0, 1)) if s.since > 19 else 1.0  # the power dips before a drop
    # Which streets are awake: one more every seven beats at first, five that move around late at night
    wakes, awake = st["wakes"], np.ones(24, bool)
    if district == "late":
        awake = (wakes - int(st["clock"] // 8)) % 12 < 5
    elif not s.drops and district == "city":
        awake = wakes < 2 + s.opened / 7

    # --- the signals ---
    if h.note:  # each syllable sends the beam to another junction, high notes to the top ones
        step = 1 + int(h.pitch * 2.9)
        st["target"] = (LOOP.index(st["target"]) + step) % 8
        st["target"] = LOOP[st["target"]]
        st["forced"][st["target"]] = 2.5
        st["dash"] = st["dash"][-2:] + [[st["target"], 0.0]]
    go = (st["clock"] / CYCLE + np.arange(8) * 0.37) % 1.0 < (0.0 if jam else 0.42)
    go = (go | (st["forced"] > 0) | (flow > 0.5)) & (not f.pad["all red"].held)
    st["ping"] *= np.exp(-beats / 0.8)
    st["ping"][go != st["was"]] = 1.0
    st["was"] = go
    blink = (st["clock"] / (1.5 + 0.13 * CYCLE)) % 1.0 < 0.4
    quiet = 1 - 0.55 * h.shine
    for j, idx in enumerate(st["signal"]):  # a signal shows as it changes, then goes dark
        if cut:
            rgb[idx] += c["amber"] * (0.9 * blink[j] * alive * quiet)
        elif not (avenues or ring) and awake[st["to"] == j].any():
            shown = max(0.9 * (st["ping"][j] > 0.2), 0.45 if jam and j % 3 else 0.07)
            rgb[idx] += (c["go"] if go[j] else c["stop"]) * (shown * alive * quiet)

    # --- the traffic ---
    throttle = f.knob["traffic"] * (0.10 + 0.35 * ear.rumble + 1.0 * ear.thump) * (0.35 if cut else 1.0) * alive
    drive(st, beats, throttle, go | (cut & blink), f.cube.rng)
    street = (1 - flow) * (0.0 if avenues or ring else 0.6 if cut else 1.0) * (0.35 + 0.65 * alive) * (1 - 0.35 * h.shine)
    if street > 0.02:
        half = 0.019 * f.size
        for i in np.flatnonzero(awake[st["lane"]]):
            idx, along = st["lanes"][st["lane"][i]]
            p = st["pos"][i]
            roll = st["roll"][i]
            if cut or jam and st["forced"][st["to"][st["lane"][i]]] <= 0:
                roll = 0.0  # stuck, unless he's singing at the junction ahead
            a, b = np.searchsorted(along, (p - half - 0.05 * roll, p + half))
            tone = c["go"] * roll + c["stop"] * (1 - roll)
            rgb[idx[a:b]] = np.maximum(rgb[idx[a:b]], tone * street)

    # --- the drop: every light green, one necklace, then two convoys ---
    push = beats * (0.30 + 0.75 * ear.thump) * f.knob["traffic"]
    st["convoy"] += push
    if flow > 0 and wave > 1.6:
        lap, idx, ahead = st["lap"], st["lap_idx"], st["convoy"]
        beads = lambda v: (v * 5 % 1.0) < 0.55
        if second == (wave < 16.5):
            one = (lap - ahead) % 4.0 < 1.9
            two = (lap + 0.8 * ahead) % 4.0 < 1.9
            both = one & two  # they pass: a solid block of amber
            tone = (one & beads(lap - ahead))[:, None] * c["go"] + (two & beads(lap + 0.8 * ahead))[:, None] * c["stop"]
            tone = np.where(both[:, None], c["amber"], tone)
        else:  # it starts as eight queues at the lights and stretches until they join up
            one = ((ahead - lap) % 1.0 < min(1.0, 0.40 + wave / 9)) & beads(lap - ahead)
            tone = one[:, None] * c["go"]
        rgb[idx] = np.maximum(rgb[idx], tone * flow * (0.7 + 0.3 * ear.thump) * (1 - 0.15 * h.shine))

    if wave < 3.2:  # they agree: a block of green at every junction, run at each other, amber where they hit
        arm = g.arm
        back = np.clip((wave - 0.45) / 0.9, 0, 1)
        lit = (arm < 0.54 + 0.5 * back) & (arm > 0.88 * back) & (wave < 1.45)
        tone = c["go"]
        if second:  # the crash: neighbours come at each other in different colours
            tone = np.where(st["party"][:, None] > 0, c["stop"], c["go"])
        nose = lit & (arm > 0.45 + 0.5 * back)  # headlights
        rgb[lit] = (tone * np.ones((len(arm), 1)))[lit]
        rgb[nose] = c["beam"]
        if wave > 1.2:
            hit = arm > 0.72 + 0.28 * np.clip((wave - 1.6) / 1.6, 0, 1)
            rgb[hit] = c["amber"]

    # --- the roundabout, and the queue that waits for it ---
    st["round"] += push * 1.1
    if ring:
        lap, idx = st["ring"], st["ring_idx"]
        on = ((lap - st["round"]) % 3.0 < 2.1) & ((lap - st["round"]) * 4 % 1.0 < 0.6)
        bend = np.abs(lap - np.round(lap)) < 0.17  # hot where it takes the corner
        level = alive * quiet * (0.65 + 0.35 * ear.thump)
        rgb[idx] = np.maximum(rgb[idx], np.where(bend[:, None], c["amber"], c["go"]) * (on * level)[:, None])
        end = 7 * (int(st["clock"] // 8) % 2)
        for d in (4, 2, 1):
            idx, along = st["lanes"][st["number"][end, end ^ d]]
            wait = (along < 0.86) & ((along - 0.25 * st["clock"]) * 7 % 1.0 < 0.5)
            rgb[idx] = np.maximum(rgb[idx], c["stop"] * (wait * 0.9 * alive * quiet)[:, None])

    # --- two avenues that light where they cross ---
    st["turn"] += beats * (0.05 + 0.10 * ear.thump)
    if avenues:
        xyz, turn = f.cube.xyz, st["turn"]
        red = inside(slab(turned(xyz, 0.7 * turn, 1.25 + 0.3 * np.sin(turn)), 0.20))
        green = inside(slab(turned(xyz, 2.0 - turn, 1.0), 0.20))
        both = red * green
        level = alive * (0.7 + 0.3 * ear.thump) * quiet
        rgb += c["stop"] * ((red - both) * level)[:, None] + c["go"] * ((green - both) * level)[:, None]
        rgb += c["amber"] * (both * alive)[:, None]

    # --- each syllable: headlights race out of the junction he's singing at ---
    for dash in st["dash"]:
        dash[1] += beats / 1.3
        for d in (4, 2, 1):
            idx, along = st["lanes"][st["number"][dash[0], dash[0] ^ d]]
            a, b = np.searchsorted(along, (dash[1] - 0.09, dash[1] + 0.09))
            rgb[idx[a:b]] = c["beam"] * f.knob["searchlight"]
    st["dash"] = [d for d in st["dash"] if d[1] < 1]
    rgb *= dim

    # --- the searchlight: the voice ---
    here = np.array([0.0, 2.3, 0.0])
    goal = f.cube.corner_xyz[st["target"]] * np.array([1, 0.8, 1]) - here
    goal = goal / np.linalg.norm(goal)
    aim = st["aim"] + (goal - st["aim"]) * (1 - np.exp(-beats / 0.14))
    st["aim"] = aim = aim / max(np.linalg.norm(aim), 1e-3)
    st["beam"] += (h.level * h.shine - st["beam"]) * (1 - np.exp(-f.dt / 0.07))
    if st["beam"] > 0.03:
        rel = f.cube.xyz - here
        deep = rel @ aim
        wide = np.sqrt(np.maximum(np.square(rel).sum(axis=1) - deep**2, 0))
        lit = inside(wide - (0.09 + 0.12 * st["beam"]) * deep, 0.02) * (deep > 0)
        power = (lit * min(1.0, 1.5 * st["beam"]) * f.knob["searchlight"] * s.hero_light * (dim if s.togo < 0.7 else 1))[:, None]
        rgb *= 1 - np.minimum(power, 1)
        rgb += c["beam"] * power
    f.light("all green", c["go"], 0.2 + 0.8 * flow)
