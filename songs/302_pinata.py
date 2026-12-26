"""A pinata on a rope. A fat block in turquoise and orange paper stripes swings from post to post on a
twist of rope, and with every brass stab a blind white stick whistles a quarter turn round the frame
and misses. The drop connects: the block bursts into eight chunks that fly into the corners, and sweets
rattle down the posts, bounce, and pile up along the floor. Later it's strung up again and chased round
the frame, split open at the waist on every kick; wrapped sweets hop along the rails; and at the
second drop there are two of them.
And the fiesta never stops while the drums do their thing: towers of coloured boxes are thrown up all four posts by the
kick, the snare claps a ring of confetti out of the middle of the front, and paper flags unroll along the roof, as many
as the bass is loud.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, box, turned

API = 1
SONG = {"title": "Bombalaya", "artist": "DNMO / Wolfy Lights", "bpm": 175.0, "seconds": 164}
SWATCHES = {"turquoise": "#00e0c0", "orange": "#ff5a00", "pink": "#ff1080", "lemon": "#ffd000", "lime": "#6cff10",
            "stick": "#ffffff", "rope": "#c08a40"}
KNOBS = {"swing": Knob(1.0, 0.3, 1.5), "sweets": Knob(1.0, 0.2, 1.5)}
PADS = {"hit": Pad("fire", "orange"), "sweets": Pad("hold", "pink")}
SCENES = ((0, 1, 2, 3), (3, 1, 0, 2))  # sweets, the chase, wrapped sweets, the lot
MANY = 9  # sweets to a post


def setup(cube):
    at, rng = Place(cube), cube.rng
    posts, flat = [], np.abs(np.abs(cube.xyz) - np.abs(cube.corner_xyz[0]))
    for x, z in ((1, 1), (-1, 1), (-1, -1), (1, -1)):  # in the order a turn goes round
        idx = np.flatnonzero((flat[:, 0] < 0.24) & (flat[:, 2] < 0.24) & (at.x * x > 0) & (at.z * z > 0))
        posts.append((idx, cube.xyz[idx, 1].astype(np.float32)[:, None]))
    rail = np.flatnonzero(~at.post & ((flat[:, 0] > 0.02) | (flat[:, 2] > 0.02)))
    along = np.where(np.abs(at.x) < np.abs(at.z), cube.xyz[:, 0], cube.xyz[:, 2])[rail]
    lap = (at.around[rail] * 24).astype(np.float32)  # 24 wrapped sweets to a lap
    floor = cube.xyz[rail, 1] < -1.05
    cell = np.floor((along + 1.3) / 0.13).astype(int) + 20 * at.edge[rail]
    # Flags under the roof: teeth of paper, their colours in turn along each side
    mid = np.where(np.abs(at.x) < np.abs(at.z), at.x, at.z)
    roof = np.flatnonzero((at.up > 0.86) & ~at.post)
    flag = (mid[roof] + 1) * 5
    tooth = np.abs(flag % 1 - 0.5) * 2 < 0.25 + 0.75 * (at.up[roof] - 0.86) / 0.14
    roof, flag = roof[tooth], flag[tooth]
    boxes = [(idx, np.floor((y[:, 0] + 1.34) / 0.27).astype(int), (y[:, 0] + 1.34) / 0.27 % 1 < 0.80) for idx, y in posts]
    near = np.where(at.z > 0, 1.0, 0.7).astype(np.float32)
    bit = np.floor((cube.xyz + 1.5) / 0.15).astype(int) @ (1, 25, 625)  # confetti comes in pieces you can see
    return {"roof": roof, "flag": flag.astype(int), "flag_at": np.abs(mid[roof]).astype(np.float32), "boxes": boxes, "near": near,
            "ring": (np.linalg.norm(cube.xyz - (0, 0, 1.3), axis=1) / 1.3).astype(np.float32), "speckle": np.flatnonzero(rng.random(16000)[bit] > 0.52),
            "dye": rng.integers(0, 5, 16000)[bit], "tower": 0.0, "towers": 0, "claps": [], "bass": 0.0,
            "hero": Hero("stab", 320, 2000), "score": Score(), "at": at, "posts": posts,
            "rail": rail, "lap": lap, "floor": floor, "chance": rng.random(400)[cell], "kind": rng.integers(0, 5, 400)[cell],
            "gap": np.abs(((along + 1.3) / 0.13) % 1 - 0.5), "corner": np.asarray(cube.corner_xyz, np.float32),
            "eighth": [(i, cube.xyz[i].astype(np.float32)) for i in
                       (np.flatnonzero((cube.xyz * np.sign(p) > -0.05).all(axis=1)) for p in cube.corner_xyz)],
            "y": np.full((4, MANY), -9.0), "v": np.zeros((4, MANY)), "tint": rng.integers(0, 5, (4, MANY)), "next": np.zeros(4, int),
            "swing": 0.0, "way": 0, "stick": 0.0, "aim": 0.0, "since": 9.0, "speed": 0.0, "pile": 0.0, "hops": 0, "hop": 0.0,
            "split": 0.0, "burst": 99.0, "orbit": 0.125}


def _pinata(cube, rgb, paper, rope, x, y, z, yaw, lean, light, gap=0.0, half=0.60):
    """The block, in paper stripes, cut in two at the waist by ``gap``, and its rope."""
    near = np.flatnonzero((np.abs(cube.xyz[:, 0] - x) < 1.2) & (np.abs(cube.xyz[:, 2] - z) < 1.2))
    p = turned(cube.xyz[near], yaw, 0.0, lean, (x, y, z))
    h = p[:, 1] - np.sign(p[:, 1]) * gap
    q = np.stack((p[:, 0], h, p[:, 2]), 1)
    solid = (box(q, half, 0.55, half) < 0) & (np.abs(p[:, 1]) > gap)
    band = (h + 0.55) / 0.22
    fringe = 0.25 + 0.75 * (band % 1 > 0.22)
    rgb[near[solid]] = paper[np.floor(band[solid]).astype(int) % len(paper)] * (fringe[solid] * light)[:, None]
    line = (p[:, 1] > 0.55 + gap) & (np.hypot(p[:, 0], p[:, 2]) < 0.75) & ((p[:, 1] * 9) % 1 > 0.45)
    rgb[near[line]] += rope * (0.30 * light)


def render(f, rgb):
    st, c, k, cube = f.state, f.colour, f.knob, f.cube
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st["y"][:] = -9.0
        st.update(pile=0.0, burst=99.0, split=0.0)
    alive = min(1.0, 3 * f.energy)
    sweet = np.stack((c["turquoise"], c["orange"], c["pink"], c["lemon"], c["lime"])) * min(1.0, k["sweets"])
    paper = np.stack((c["turquoise"], c["orange"], c["turquoise"], c["orange"], c["pink"]))
    storm = s.storm if s.drops else 0.0
    scene = SCENES[(max(1, s.drops) - 1) % 2][s.scene % 4] if storm > 0.45 else -1
    if f.pad["sweets"].held:
        scene = 0
    hit = s.drop or f.pad["hit"].pressed

    # --- what moves ---
    st["burst"] += beats
    st["since"] += beats
    st["split"] = 1.0 if ear.kick else st["split"] * np.exp(-beats / 0.5)
    note = h.note and st["since"] > 0.4
    if note:
        st["since"] = 0.0
        st["aim"] += 0.25 * way
    if hit:
        st.update(burst=0.0, pile=0.35, aim=np.floor(st["aim"]) + 1.125)  # it ends up right on the front post
        st["y"][:] = 0.9 + 0.5 * cube.rng.random((4, MANY))
        st["v"][:] = 1.5 * cube.rng.random((4, MANY))
    before = st["stick"]
    st["stick"] += (st["aim"] - st["stick"]) * (1 - np.exp(-beats / 0.28))
    st["speed"] = abs(st["stick"] - before)
    if ear.beat:
        st["hops"] += 1
        st["hop"] = 1.0
    st["hop"] *= np.exp(-beats / 0.25)
    lively = 0.35 + 0.65 * max(s.drive, storm)
    was = st["swing"]
    st["swing"] += way * beats * 0.25 * k["swing"] * lively
    if int(was * 2) != int(st["swing"] * 2) and int(st["swing"] * 2) % 4 == 0:
        st["way"] ^= 1  # it passes through the middle, and comes out the other way
    raining = scene in (0, 3)

    # --- sweets piled up along the floor, hopping on the beat ---
    st["pile"] += beats * ((0.022 if raining else -0.03) if storm > 0.3 else -0.10)
    st["pile"] = float(np.clip(st["pile"], 0, 0.9))
    if st["pile"] > 0.01:
        on = np.flatnonzero(st["floor"] & (st["chance"] < st["pile"]) & (st["gap"] < 0.36))
        jump = np.where((st["chance"][on] * 97).astype(int) % 2 == st["hops"] % 2, 0.60 + 0.40 * st["hop"], 0.50)
        rgb[st["rail"][on]] += sweet[st["kind"][on]] * (jump * alive)[:, None]

    # --- wrapped sweets hop along the rails, a place a beat, top and bottom opposite ways ---
    if scene == 2:
        step = st["hops"] - 0.9 * st["hop"] ** 2
        place = st["lap"] - np.where(st["floor"], step, -step)
        cell, w = np.floor(place), np.abs(place % 1 - 0.5)
        show = cell % 3 != 0
        body = show * (w < 0.27)
        wrap = show * (w > 0.32) * (w < 0.46) * 0.35
        tone = sweet[cell.astype(int) % 5]
        rgb[st["rail"]] += tone * ((body * (0.65 + 0.35 * h.level) + wrap) * alive)[:, None]

    # --- sweets rattling down the posts ---
    if raining and (note or ear.snap):
        for post in ((st["hops"] % 4, (st["hops"] + 2) % 4) if note else (int(cube.rng.integers(4)),)):
            for _ in range(3):
                j = st["next"][post] % MANY
                st["y"][post, j], st["v"][post, j] = 1.35 + 0.2 * cube.rng.random(), 0.0
                st["next"][post] += 1
    # in beats: gravity crosses the frame in about a beat and a half
    st["v"] -= 2.4 * beats
    st["y"] += st["v"] * beats
    low = (st["y"] < -1.24) & (st["y"] > -5)
    st["v"][low] = np.abs(st["v"][low]) * 0.62
    st["y"][low] = -1.24
    st["y"][low & (st["v"] < 0.22)] = -9.0  # that one has rolled away
    for post, (idx, y) in enumerate(st["posts"]):
        live = st["y"][post] > -5
        if live.any():
            dot = np.clip(2.2 - np.abs(y - st["y"][post][live]) / 0.06, 0, 1)
            rgb[idx] += (dot @ sweet[st["tint"][post][live]]) * (1.1 * alive)

    # --- the fiesta: as loud as the drums, before the chorus as well as in it ---
    go = s.drive * alive
    if ear.kick:
        st["tower"], st["towers"] = 1.0, st["towers"] + 1
    st["tower"] *= np.exp(-beats / 0.8)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.12)))
    if ear.snap:
        st["claps"] = st["claps"][-1:] + [0.0]
    if go > 0.3:
        i = st["roof"]
        out = st["flag_at"] < 0.05 + 0.70 * st["bass"]
        light = out * st["near"][i] * (0.35 + 0.50 * st["bass"]) * go
        rgb[i] = np.maximum(rgb[i], sweet[(st["flag"] + st["towers"] // 4) % 5] * light[:, None].astype(np.float32))
        for post, (idx, cell, solid) in enumerate(st["boxes"]):
            tall = 8.5 * st["tower"] * (1.0 if (post + st["towers"]) % 2 else 0.6)  # two high, two low, and swap
            light = solid * (cell < tall) * (0.35 + 0.45 * st["tower"]) * go * (1.0 if post < 2 else 0.7)
            rgb[idx] = np.maximum(rgb[idx], sweet[(cell + post + st["towers"]) % 5] * light[:, None].astype(np.float32))
        i = st["speckle"]
        for age in st["claps"]:
            behind = 0.75 + 1.7 * age - st["ring"][i]
            light = np.clip(behind * 10, 0, 1) * np.clip(1 - behind / 0.5, 0, 1) * min(1.0, 1.6 - age) * go
            lit = np.flatnonzero(light > 0.02)
            rgb[i[lit]] = np.maximum(rgb[i[lit]], sweet[st["dye"][i[lit]]] * light[lit, None].astype(np.float32))
    st["claps"] = [age + beats for age in st["claps"] if age + beats < 1.5]

    # --- the pinata ---
    glow = alive * (0.62 + 0.38 * st["split"])
    if scene in (1, 3):  # strung up again and chased round, the stick a post behind
        st["orbit"] += way * beats * (0.125 if scene == 1 else 0.0625)
        turn = np.floor(st["orbit"] * 4) + np.clip((st["orbit"] * 4 % 1) * 2.2, 0, 1) ** 2  # dwells on a post
        for one in range(2 if s.drops > 1 else 1):
            a = TAU * (turn / 4 + 0.125 + one / 2)
            _pinata(cube, rgb, paper if not one else paper[::-1], c["rope"], 1.45 * np.cos(a), -0.05, 1.45 * np.sin(a), a, 0.0,
                    glow, 0.26 * st["split"])
    elif scene == -1 and st["burst"] > 6:
        reach = np.sin(TAU * st["swing"])
        reach = np.sign(reach) * np.sqrt(abs(reach))  # it hangs a moment at each end
        a = TAU * (0.125 + 0.25 * st["way"])
        out = 1.5 * reach
        _pinata(cube, rgb, paper, c["rope"], out * np.cos(a), -0.55 + 0.5 * reach * reach, out * np.sin(a), 0.0,
                0.28 * reach, glow * (0.75 + 0.2 * s.drive))
    if st["burst"] < 7:  # the hit: eight chunks into the corners, and the top ones fall
        b = st["burst"]
        out = min(1.0, b * 3.0) ** 0.5
        for i, corner in enumerate(st["corner"]):
            fall = max(0.0, b - 1.5 - 0.25 * (i % 4)) if corner[1] > 0 else 0.0
            there = corner * out
            there[1] = max(-1.15, there[1] - 1.1 * fall * fall)
            size = 0.50 * float(np.clip(1.25 - b / 7, 0, 1))
            idx, xyz = st["eighth"][i]
            on = np.abs(xyz - there).max(axis=1) < size
            stripe = np.floor((xyz[on, 1] - there[1] + 0.5) / 0.17).astype(int)
            rgb[idx[on]] = sweet[(stripe + i) % 2 + (i % 3 == 2)] * alive

    # --- the stab: a stick whistling round, and everything makes way for it ---
    fly = min(1.0, st["speed"] * 60)
    rgb *= s.light * (1 - 0.35 * fly * (st["burst"] > 2))
    behind = (st["stick"] - at.around) % 1.0
    tail = 0.012 + 0.10 * fly
    blade = (behind < 0.012) + (behind >= 0.012) * np.clip(1 - behind / tail, 0, 1) ** 2 * 0.55
    on = np.flatnonzero(blade > 0.02)
    lit = blade[on] * alive * s.hero_light * (0.45 + 0.55 * max(fly, h.level))
    rgb[on] = rgb[on] * (1 - np.minimum(1, lit))[:, None] + c["stick"] * lit[:, None]
    f.light("hit", c["orange"], 0.3 + 0.7 * st["split"])
