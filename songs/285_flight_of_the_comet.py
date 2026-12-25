"""A comet falls round a sun that burns in one corner of the cube, and every pass comes closer.

It has two tails, like a real one. The long orange dust tail lies along the edges it has flown,
solid and sharp, and every lead note burns a hot knot in it: gold for low notes, icy for high.
Across the cube, on the edge furthest from it, a straight icy tail draws itself in step with the head.
The icy gas front is a flat sheet through the head, always square to the sun, so as the head whips
round, the sheet swings across the frame. The lead makes it thicker and each kick blows a sheet off it.
Four passes make a visit: one that turns back at the far corner, a loop, a tilted hexagon round
the sun, then straight through it. The head creeps when it's far out and races when it's close.
Every eight or sixteen bars the sky changes. Bare: only a head and its tail in the dark. Sun: one
corner burns. Front: the gas sheets. Orbit: the thin plane of its orbit turns with a planet on it.
Shower: icy meteors stream away from the sun along single strips.
Before a chorus all goes out but the head, diving down the last edge into the sun, then nothing.
First drop: the sun's corner and its three edges burn white with orange claws past their ends, then a crater opens and the blast
runs out to the far corner. In the chorus, blasts from the sun turn white where they cut the gas.
Second drop: the comet has broken up. Four icy hits of different sizes open into rings, and burn
orange where two rings cross. Then a string of pieces hits corner after corner between two sheets.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Flight of the Comet", "artist": "Art of Tones, Chatobaron", "bpm": 161.26, "seconds": 240}
SWATCHES = {"head": "#fff2d8", "dust": "#ff7a10", "ember": "#c41a00", "ice": "#38b8ff", "sun": "#ff2a08"}
SUNS = (6, 3, 5, 0, 7, 2, 4, 1)
TURNS = ((4, 2, 1), (1, 2, 4), (2, 1, 4), (4, 1, 2))


SKIES = ("bare", "sun", "front", "orbit", "shower")
BEFORE = ("bare", "bare", "sun", "sun", "front", "front", "orbit", "orbit", "shower", "shower", "front", "sun")
AFTER = ("front", "orbit", "shower", "front", "shower", "sun")
LEAVING = ("bare", "bare", "bare", "orbit", "shower", "front")
HITS = ((0, 1.5), (3, 1.25), (5, 1.05), (6, 0.8))  # which corners from the sun, and how big in metres


def path(kind, sun, turn):
    """The corners flown past. Kinds 0 to 3 come closer and closer to the sun."""
    a, b, c = TURNS[turn % 4]
    far = sun ^ 7
    return {0: [far ^ a, far, far ^ b],
            1: [far, far ^ a, far ^ a ^ b, far ^ b, far],
            2: [far ^ a, far ^ a ^ b, far ^ b, far ^ b ^ c, far ^ c, far ^ c ^ a, far ^ a],
            3: [far, far ^ a, far ^ a ^ b, sun, sun ^ a, sun ^ a ^ b, far]}[kind]


def setup(cube):
    corner = np.stack([np.linalg.norm(cube.xyz - v, axis=1) for v in cube.corner_xyz]).astype(np.float32)
    return {"corner": corner, "hero": Hero("lead", 290, 850), "score": Score(), "at": Place(cube),
            "age": np.full(cube.n, 99.0, np.float32), "knot": np.zeros(cube.n, np.float32),
            "k": 0, "s": 0.0, "path": path(0, SUNS[0], 0), "sun": SUNS[0], "act": "far",
            "aim": np.array([0.0, 1.0, 0.0]), "flare": 0.0, "thump": 0.0, "rings": [], "pulse": 9.0,
            "tone": np.zeros(cube.n, np.float32), "sky": dict.fromkeys(SKIES, 0.0), "dived": 0.0, "fall": 0.0,
            "swing": 0.0, "twin": 0.0, "burst": 99.0, "from": SUNS[0], "sunny": 0.0, "ion": 0.0}


def restart(st, act, k):
    st["act"], st["k"], st["s"] = act, k, 0.0
    st["sun"] = SUNS[(k // 4) % 8]
    st["path"] = path(k % 4, st["sun"], k // 4 + k)


def render(f, rgb):
    st, c, cube = f.state, f.colour, f.cube
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    flow = 0.0 if f.freeze else beats  # the freeze pad stops the whole sky, not just the head
    if f.discontinuity:
        st["age"][:], st["knot"][:], st["burst"] = 99.0, 0.0, 99.0
        st["rings"].clear()
        restart(st, "far", 0)
    alive = min(1.0, 4 * f.energy)
    broken = s.storm > 0.6 and s.drops >= 2 and s.drops % 2 == 0
    racing = s.storm > 0.6 and s.drops > 0
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.4)
    st["flare"] = 1.0 if h.note else st["flare"] * np.exp(-beats / 0.5)
    st["pulse"] = 0.0 if ear.beat and not f.freeze else st["pulse"] + flow
    st["age"] += flow
    st["knot"] *= np.exp(-flow / 2.2)

    # --- which sky it flies through --------------------------------------------------
    calm = (1 - s.drive) * alive * min(1.0, s.calm / 6)
    if s.drops == 0:
        act = ear.beats // 32
        now = BEFORE[act if act < 12 else 2 + (act - 2) % 10]
    else:
        now = (LEAVING if s.drops % 2 == 0 else AFTER)[s.scene % 6]
    for name in SKIES:
        goal = 0.0 if racing else float(name == now) * (1 - calm)
        goal = max(goal, calm) if name == "orbit" else goal
        st["sky"][name] += (goal - st["sky"][name]) * (1 - np.exp(-beats / 0.5))
    sky = st["sky"]

    # --- the flight ---------------------------------------------------------------
    # The last four beats before a chorus: the dive down one edge into the sun
    st["dived"] = 0.0 if s.togo > 8 else st["dived"]
    diving = s.togo < 4 and s.since > 19 and st["dived"] < 6 and not s.drop
    if diving:
        st["dived"] += beats
        if st["act"] != "dive":
            st["act"], st["s"] = "dive", 0.0
            st["path"] = [st["sun"] ^ TURNS[st["k"] // 4 % 4][0], st["sun"]]
    elif st["act"] == "dive" and not s.drop:
        restart(st, "far", st["k"] + 1)
    if s.drop:
        st["burst"], st["from"] = 0.0, st["sun"]
        st["age"][:] = 99.0
        restart(st, "race", st["k"] // 4 * 4 + 2)
    pieces = 5 if broken else 1
    gap = 0.75
    way = st["path"]
    leg = int(np.clip(st["s"], 0, len(way) - 1.001))
    part = min(st["s"] - leg, 1.0)
    head = cube.corner_xyz[way[leg]] * (1 - part) + cube.corner_xyz[way[leg + 1]] * part
    star = cube.corner_xyz[st["sun"]]
    dist = float(np.linalg.norm(head - star)) / 2.6
    pace = (0.20 + 0.50 / (dist + 0.45)) * (1.55 if racing else 1.0) * (0.55 + 0.45 * s.drive)
    step = min(0.6, pace * beats) * (0 if f.freeze else 1) * (alive > 0.05)
    if diving and not f.freeze:
        step = max(0.0, min(0.98, 1 - (s.togo - 0.5) / 3.5) - st["s"])
    for i in range(pieces):
        a = st["s"] - i * gap
        if racing:  # the loop is closed, so the pieces follow each other round it
            a %= len(way) - 1
        b = a + step
        for n in range(max(0, int(np.floor(a - 0.06))), min(len(way) - 1, int(np.floor(b)) + 1)):
            idx, along = cube.route(way[n], way[n + 1])
            hit = idx[(along + n > a - 0.05) & (along + n <= b)]
            st["age"][hit] = 0.0
            # A note burns a knot
            st["knot"][hit] = 1.0 if h.note or st["flare"] > 0.72 else 0.0
            st["tone"][hit] = np.clip(1.6 * h.pitch - 0.4, 0, 1)
        if broken and int(np.floor(b)) > int(np.floor(a)) and 0 < int(np.floor(b)) < len(way):
            st["rings"] = st["rings"][-3:] + [[0.0, way[int(np.floor(b))]]]
    st["s"] += step
    if not diving and st["s"] >= len(way) - 1 + (pieces - 1) * gap * (not racing):
        if racing:  # round and round, turning the loop over every eight bars
            over = st["s"] - (len(way) - 1)
            kind = 2 if s.scene % 2 == 0 else 3
            st["path"] = path(kind, st["sun"], s.scene // 2 + s.drops)
            st["s"] = over
        else:
            restart(st, "far", st["k"] + 1)

    # --- the sun, one hard ball in a corner that each kick swells ---------------------
    burn = max(sky["sun"], 0.45 * sky["front"], 0.3 * sky["shower"], 0.8 * racing)
    st["sunny"] += (burn * alive * (0.25 + 0.75 * s.drive) - st["sunny"]) * (1 - np.exp(-beats))
    near = st["corner"][st["sun"]]
    size = 0.20 + 0.45 * sky["sun"] + (0.12 + 0.35 * sky["sun"]) * st["thump"] * s.drive + 0.15 * racing
    ball = near - size
    rgb += c["sun"] * (inside(ball) * st["sunny"] * (0.5 + 0.4 * st["thump"]))[:, None]
    rgb += c["dust"] * (inside(np.abs(ball) - 0.05) * st["sunny"])[:, None]

    # --- the gas front: a sheet through the head, square to the sun ---------------------
    to = head - star
    to = to / max(np.linalg.norm(to), 0.25)
    st["aim"] = st["aim"] + (to - st["aim"]) * (1 - np.exp(-beats / 0.5))
    aim = st["aim"] / max(np.linalg.norm(st["aim"]), 1e-3)
    gas = max(sky["front"], float(racing)) * alive
    st["ion"] += (gas * (0.35 + 0.65 * s.drive) - st["ion"]) * (1 - np.exp(-beats))
    if st["ion"] > 0.01:
        down = ((cube.xyz - head) @ aim).astype(np.float32)
        thick = 0.07 + (0.20 + 0.08 * racing - 0.13 * broken) * h.level
        apart = 0.35 + 0.75 * np.sin(np.pi * s.since / 16) ** 2 if broken else 0.0  # broken up, it is two sheets
        front = inside(np.abs(np.abs(down) - apart) - thick)
        blown = inside(np.abs(down - 2.4 * st["pulse"]) - 0.09) * (st["pulse"] < 0.9) * (0.0 if broken else 0.8)
        sheet = np.maximum(front, blown) * st["ion"]
        rgb += c["ice"] * sheet[:, None]
        if racing and not broken:  # each kick, a blast from the sun, white where it cuts the gas
            blast = inside(np.abs(near - size - 2.8 * st["pulse"]) - 0.13) * (st["pulse"] < 1.1)
            rgb += c["dust"] * (blast * 0.9)[:, None]
            rgb += c["head"] * (blast * sheet)[:, None]

    # --- orbit: its plane, thin and turning, with a planet on it -------------------------
    st["swing"] += flow * 0.09
    if sky["orbit"] > 0.01:
        plane = turned(cube.xyz, st["swing"], 0.65 + 0.3 * np.sin(st["swing"] * 0.7))
        sheet = inside(slab(plane, 0.09)) * sky["orbit"]
        rgb += c["ice"] * (sheet * 0.9)[:, None]
        rgb += c["head"] * (sheet * (st["age"] < 2))[:, None]
        turn = st["swing"] * 2.3
        off = np.hypot(np.hypot(plane[:, 0] - 1.6 * np.cos(turn), plane[:, 2] - 1.6 * np.sin(turn)), plane[:, 1])
        rgb += c["ember"] * (inside(off - 0.75) * sky["orbit"])[:, None]

    # --- shower: meteors on single strips, all streaming away from the sun ----------------
    st["fall"] = (st["fall"] + flow * 0.30 * (0.4 + 0.6 * s.drive)) % 1000
    if sky["shower"] > 0.01:
        drop = (st["fall"] - near / 2.4 + 7 * g.lane) % 1.0
        some = (g.lane > 0.35) * sky["shower"] * alive
        rgb += c["ice"] * (((drop < 0.24) * 0.3 + (drop < 0.10) * 0.8) * some)[:, None]
    stars = (g.grain > 0.990) * np.square(np.sin(np.pi * (g.grain * 900 + st["swing"])))
    rgb += c["ice"] * (stars * alive * 0.5 * (1 - s.storm) * (sky["bare"] + sky["orbit"]))[:, None]

    # --- the icy tail: the edge furthest from the head fills as the head flies its own ------
    goal = alive * max(sky["bare"], sky["sun"], sky["front"], sky["shower"]) * min(1.0, 2 * s.drive) * (not diving)
    st["twin"] += (goal - st["twin"]) * (1 - np.exp(-beats / 0.5))
    if st["twin"] > 0.01 and not racing:
        idx, along = cube.route(way[leg] ^ 7, way[leg + 1] ^ 7)
        rgb[idx] = np.maximum(rgb[idx], c["ice"] * ((along <= 0.15 + part) * st["twin"])[:, None])
        if leg:  # the edge before it drains away from its start
            idx, along = cube.route(way[leg - 1] ^ 7, way[leg] ^ 7)
            rgb[idx] = np.maximum(rgb[idx], c["ice"] * ((along >= part) * st["twin"])[:, None])

    # --- the hits ----------------------------------------------------------------------
    for ring in st["rings"]:
        ring[0] += flow
        d = st["corner"][ring[1]] - 0.9 * ring[0]
        rgb += c["ice"] * (inside(np.abs(d) - 0.07) * np.clip(1.3 - ring[0] / 1.8, 0, 1))[:, None]
    st["rings"] = [r for r in st["rings"] if r[0] < 2.4]
    st["burst"] += beats
    t = st["burst"]
    if t < 5 and s.drops % 2:
        d = st["corner"][st["from"]]
        edge, crater = 2.72 + 0.45 * max(0.0, t - 1), 1.7 * (t - 1)
        lit = inside(d - edge) * (inside(crater - d) if t > 1 else 1.0)
        rgb *= np.where(d > crater, 0.0, 1.0)[:, None]  # nothing else until the blast has passed
        hot = inside(d - 2.6) if t < 1 else np.clip(1.4 - (d - crater) / 0.5, 0, 1)
        rgb += lit[:, None] * (c["head"] * np.multiply.outer(hot, np.ones(3)) + c["dust"] * np.multiply.outer(1 - hot, np.ones(3)))
    elif t < 5:
        rings = np.zeros(cube.n, np.float32)
        core = np.zeros(cube.n, np.float32)
        for turn, big in HITS:
            d = st["corner"][st["from"] ^ turn]
            if t < 1:
                rings += inside(d - big)
                core = np.maximum(core, inside(d - 0.72 * big))
            else:
                rings += inside(np.abs(d - big - 0.7 * (t - 1)) - 0.12)
        rgb *= 0.0 if t < 1 else np.clip((t - 3) / 2, 0, 1)
        rgb += c["ice"] * ((rings > 0.5) * (rings < 1.5) * 1.0)[:, None]
        rgb += c["head"] * core[:, None] + c["dust"] * ((rings >= 1.5) * 1.2)[:, None]
    if diving:
        rgb *= np.clip((s.togo - 2) / 2, 0, 1)
    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- the comet: dust tail, knots, head -----------------------------------------------
    age = st["age"]
    long = 1.1 if broken else 3.6 if racing or diving else 4.5
    old = np.clip(age / long, 0, 1)
    tail = np.where(age < long, np.minimum(1.0, 1.7 * (1 - old)) ** 0.8, 0)  # solid for its first half
    warm = np.clip(1.25 - 1.5 * old, 0, 1)[:, None]
    show = alive * s.hero_light * (t >= 1) * (0.0 if diving and s.togo < 0.9 and not f.freeze else 1.0)
    rgb += (c["ember"] * (1 - warm) + c["dust"] * warm) * (tail * show * 1.1)[:, None]
    knot = np.maximum(st["knot"], 0) * np.clip(3 - 2 * age / long, 0, 1) * show
    rgb += c["head"] * (knot * (1 - st["tone"]) * 0.9)[:, None] + c["ice"] * (knot * st["tone"] * 1.3)[:, None]
    # The head is a hard ball, bigger as it nears the sun and on every note
    for i in range(pieces):
        a = st["s"] - i * gap
        way = st["path"]
        if racing:
            a %= len(way) - 1
        if not 0 <= a <= len(way) - 1:
            continue
        n = min(int(a), len(way) - 2)
        at = cube.corner_xyz[way[n]] * (n + 1 - a) + cube.corner_xyz[way[n + 1]] * (a - n)
        r = (0.13 + 0.05 / (dist + 0.4) + 0.18 * st["flare"]) * f.size * (0.8 if broken else 1)
        idx, _ = cube.route(way[n], way[n + 1])  # only this edge and its corners are close enough
        rgb[idx] += c["head"] * (inside(np.linalg.norm(cube.xyz[idx] - at, axis=1) - r) * show * 1.5)[:, None]
