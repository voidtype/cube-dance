"""Night in a back garden, and nothing here is asleep.

The voice is EYES. Every note opens a new pair somewhere along a dark rail: the harder it's
sung the wider they open, a snare makes the older ones blink, and they squeeze shut when it stops. Nobody ever sees the animal.
The intro is black but for those eyes and a FOX trotting a rail, two steps to a beat, white tail tip
behind it and cold blue paw prints that fade. In a breakdown a small pink LAMP glows in one corner with
MOTHS bumbling round it, and the fox walks. On the drop the lamp is kicked and swings on its cord under
the roof: a hard pink cone that slams from side to side over the frame while the fox bolts through it.
Eight bars later an OWL comes: two violet wings that beat down all four posts, and moths scatter. Then
the lamp jumps from corner to corner with a pack of three foxes after it. Each later drop starts on
the next of these three, so the second one isn't the first again.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "In The Night", "artist": "Culture Shock", "bpm": 174, "seconds": 171}
SWATCHES = {"lamp": "#ff1f7a", "fox": "#ff4a00", "tail": "#fff0dc", "eyes": "#d8ff1a",
            "paw": "#1438ff", "owl": "#5a14ff", "moth": "#ffc9a8"}

TOUR = [0, 1, 5, 4, 6, 7, 3, 2]  # the fox's round: along the ground, up a post, over the roof, down
PERCH = [2, 7, 4, 3, 6, 1, 0, 5]  # corners the loose lamp jumps to
MOTHS = 7


def setup(cube):
    slots = []  # places a pair of eyes can open: the flat rails only, so they're always level
    for a, b in ((2, 3), (6, 7), (2, 6), (3, 7), (0, 1), (4, 5), (0, 4), (1, 5)):
        px, _ = cube.route(a, b)
        px = px[~cube.corners[px]]
        ends = cube.corner_xyz[a], cube.corner_xyz[b]
        way = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
        u = (cube.xyz[px] - (ends[0] + ends[1]) / 2) @ way
        for mid in (-0.42, 0.0, 0.42):
            gap = np.abs(np.abs(u - mid) - 0.29).astype(np.float32)
            near = gap < 0.3  # an eye and the dark fur round it
            slots.append((px[near], gap[near]))
    # How far round the fox's tour each light is, in edges. 99 is off its path.
    lap = np.full(cube.n, 99.0, np.float32)
    node = np.asarray(cube.corner_xyz)
    for i, a in enumerate(TOUR):
        b, z = TOUR[(i + 1) % 8], TOUR[i - 1]
        px, along = cube.route(a, b)
        edge = ~cube.corners[px]
        lap[px[edge]] = i + along[edge]
        px, side = cube.corner[a], 2.6
        ahead, behind = (((cube.xyz[px] - node[a]) @ (node[k] - node[a])) / side**2 for k in (b, z))
        lap[px] = (i + ahead - behind) % 8
    # The beams are thick. Flatten them to their line so a dot lights all the way across.
    flat = np.array(cube.xyz, np.float32)
    big = np.abs(flat)
    beam = (big > 0.85) & ~cube.corners[:, None]
    flat = np.where(beam, np.sign(flat) * 1.3, flat).astype(np.float32)
    # Everything is kept sorted, so a frame only touches the lights that are on.
    path = np.flatnonzero(lap < 90)
    path = path[np.argsort(lap[path])]
    rails = {}  # lights near each edge, by how far along it they are
    for axis in range(3):
        a, b = (k for k in range(3) if k != axis)
        for i in (0, 1):
            for j in (0, 1):
                off = np.square(flat[:, a] - (2.6 * i - 1.3)) + np.square(flat[:, b] - (2.6 * j - 1.3))
                px = np.flatnonzero(off < 0.017)
                px = px[np.argsort(flat[px, axis])]
                rails[axis, i, j] = px, flat[px, axis], off[px]
    pts = cube.xyz.astype(np.float32)
    balls = []  # lights by distance from each perch
    for corner in PERCH:
        far = np.linalg.norm(cube.xyz - cube.corner_xyz[corner], axis=1).astype(np.float32)
        px = np.argsort(far)
        balls.append((px, far[px]))
    down = pts - np.array([0, 1.75, 0], np.float32)  # from where the lamp's cord hangs
    return {
        "path": path, "laps": lap[path], "rails": rails, "balls": balls,
        "side_x": pts[:, 0].copy(), "side_z": pts[:, 2].copy(), "drop_y": down[:, 1].copy(),
        "down2": np.square(down).sum(axis=1), "wing_y": pts[:, 1] - 0.15,
        "across": (0.75 * np.abs(pts[:, 0]), 0.75 * np.abs(pts[:, 2])),
        "lit": np.zeros(cube.n, np.float32),
        "hero": Hero("voice", 280, 900), "score": Score(), "at": Place(cube), "slots": slots,
        "perch": np.asarray(cube.corner_xyz)[PERCH].astype(np.float32),
        "order": cube.rng.permutation(len(slots)), "turn": 0,
        "open": [],            # [slot, how open, beats old]
        "run": 0.0, "step": 0.0, "prints": [], "beats": 0.0, "thump": 0.0, "blink": 0.0,
        "swing": 1.0, "side": 1.0, "hop": 0, "scatter": 0.0,
        "wob": cube.rng.uniform(0.6, 1.5, (MOTHS, 3)), "off": cube.rng.uniform(0, 6.28, (MOTHS, 3)),
    }


def blob(st, rgb, perch, r, colour):
    """A ball of light with a hard side, on one of the perches."""
    px, far = st["balls"][perch]
    n = far.searchsorted(r)
    rgb[px[:n]] += np.minimum((r - far[:n]) / 0.03, 1)[:, None] * colour.astype(np.float32)


def stretch(st, rgb, middle, half, colour):
    """A length of the tour, in edges. It may run over the end of the lap."""
    middle %= 8
    laps, colour = st["laps"], colour.astype(np.float32)
    for m in (middle - 8, middle, middle + 8):
        if m + half <= 0 or m - half >= 8:
            continue
        a, b = laps.searchsorted((m - half, m + half))
        level = np.clip((half - np.abs(laps[a:b] - np.float32(m))) / 0.012, 0, 1)
        rgb[st["path"][a:b]] += level[:, None] * colour


def draw_fox(st, rgb, c, d, bright):
    """A long body, a gap, a white brush. It bends round corners because it only knows the tour."""
    stretch(st, rgb, d - 0.17, 0.17, c["fox"] * bright)
    stretch(st, rgb, d - 0.44, 0.055, c["tail"] * 0.9 * bright)


def draw_moths(st, rgb, c, home, reach, count, bright):
    """They circle in the air, but are only seen where they settle on the frame."""
    t = st["beats"]
    wob = np.sin(st["off"] + t * st["wob"]) + 0.4 * np.sin(2.7 * st["off"] + t * 2.3 * st["wob"])
    spots = np.clip(home + wob[:count] * reach, -1.3, 1.3)
    lit = st["lit"]
    lit[:] = 0
    for k, spot in enumerate(spots):  # out to the nearest edge
        axis = int(np.abs(spot).argmin())
        i, j = (int(spot[n] > 0) for n in range(3) if n != axis)
        px, along, off = st["rails"][axis, i, j]
        a, b = along.searchsorted((spot[axis] - 0.131, spot[axis] + 0.131))
        gap = off[a:b] + np.square(along[a:b] - np.float32(spot[axis]))
        glow = np.clip((0.017 - gap) / 0.006, 0, 1) * np.float32(0.65 + 0.35 * np.sin(t * 5 + k * 2))
        lit[px[a:b]] = np.maximum(lit[px[a:b]], glow)
    px = np.flatnonzero(lit)
    rgb[px] += lit[px, None] * (c["moth"] * bright).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    if f.discontinuity:
        st["open"].clear(), st["prints"].clear()
    st["beats"] += beats
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.45)
    st["blink"] = 1.0 if ear.snap else st["blink"] * np.exp(-beats / 0.25)
    st["scatter"] = 1.0 if ear.beat else st["scatter"] * np.exp(-beats / 1.2)
    if ear.beat:
        st["side"] = -st["side"]
        if ear.beats % 4 == 0:
            st["hop"] += 1
    raging = s.storm > 0.5
    resting = s.calm > 6 and not raging
    act = (int(s.scene) + max(0, s.drops - 1)) % 3 if raging else -1
    dim = 1 - 0.45 * h.shine  # the garden gives way to the eyes
    alive = min(1.0, 0.25 + 3 * f.energy)
    kicked = float(np.exp(-max(0.0, s.since - 1) / 3))  # the drop kicks the lamp: thrown wide open, then it settles
    dim += (1 - dim) * kicked

    # --- the fox: a push with every step, so it trots and doesn't slide
    pace = 0.75 if act in (0, 2) else 0.16 if resting else 0.36
    st["step"] += beats * 2
    push = 1 + 0.85 * np.cos(2 * np.pi * st["step"])
    st["run"] += beats * pace * push * (-1 if f.reverse else 1)
    if st["step"] >= 1:
        st["step"] %= 1.0
        st["prints"].append([st["run"] - 0.2, 0.0])
        del st["prints"][:-9]
    for p in st["prints"]:
        p[1] += beats
    if act != 1:
        for where, age in st["prints"]:
            if age < 5:
                stretch(st, rgb, where, 0.022, c["paw"] * (1 - age / 5) * alive)
        draw_fox(st, rgb, c, st["run"], dim * alive)

    # --- what's out tonight
    if act == 0:
        st["swing"] += (st["side"] - st["swing"]) * (1 - np.exp(-beats / 0.22))
        lean = 0.62 * st["swing"]
        sideways = st["side_z"] if int(ear.beats // 16) % 2 else -st["side_x"]
        tilt = np.pi + lean
        deep = np.float32(np.cos(tilt)) * st["drop_y"] + np.float32(np.sin(tilt)) * sideways
        px = np.flatnonzero(deep > 0)
        deep = deep[px]
        d = np.sqrt(np.maximum(st["down2"][px] - deep * deep, 0)) - np.float32(0.6 + 0.55 * kicked) * deep  # to the cone's skin
        near = d < 0.105
        px, d = px[near], d[near]
        lit = np.clip(0.5 - d / 0.05, 0, 1)
        rim = np.clip(1.5 - np.abs(d) / 0.07, 0, 1)
        glow = lit * np.float32(min(1.0, 0.55 + 0.45 * st["thump"] + 0.45 * kicked)) + 0.5 * rim
        rgb[px] += glow[:, None] * (c["lamp"] * dim).astype(np.float32)
    elif act == 1:
        # wings up between beats, thrown down on them
        lift = 1 - 1.9 * st["thump"]
        wing = st["wing_y"] - st["across"][int(ear.beats // 16) % 2] * np.float32(lift)
        glow = np.zeros_like(wing)
        for k, w in enumerate((0.2, 0.1, 0.07)):  # the arm, then two feathers trailing under it
            glow += np.clip((w - np.abs(wing + 0.36 * k)) / 0.03, 0, 1) * (1 - 0.22 * k)
        px = np.flatnonzero(glow)
        rgb[px] += glow[px, None] * (c["owl"] * dim).astype(np.float32)
        draw_moths(st, rgb, c, np.zeros(3), 0.7 + 0.8 * st["scatter"], MOTHS, 0.9 * dim)
    elif act == 2:
        for k in (1, 2):
            draw_fox(st, rgb, c, st["run"] - k * 8 / 3, dim)
        home = st["perch"][st["hop"] % 8]
        blob(st, rgb, st["hop"] % 8, 0.75 + 0.55 * st["thump"], c["lamp"] * (0.4 + 0.6 * st["thump"]) * dim)
        draw_moths(st, rgb, c, home, 0.6, 4, 0.8 * dim)
    elif resting or s.opened >= 32:
        # once it's been kicked loose the lamp turns up on another corner every eight bars
        spot = int(st["beats"] // 32) % 8 if s.drops else 0 if resting else 1
        home = st["perch"][spot]
        glow = 0.5 + 0.12 * np.sin(st["beats"] * 0.8) + 0.3 * st["thump"]
        blob(st, rgb, spot, 0.6 + 0.12 * glow, c["lamp"] * glow * alive * dim)
        draw_moths(st, rgb, c, home, 0.75, MOTHS if resting else 3, 0.8 * alive * dim)

    if s.light < 0.9995:
        rgb *= s.light

    # --- the voice: eyes
    if h.note:
        st["turn"] += 1
        st["open"].append([int(st["order"][st["turn"] % len(st["order"])]), 0.0, 0.0])
        del st["open"][:-(5 if raging else 3)]
    keep = []
    for i, eye in enumerate(st["open"]):
        newest = i == len(st["open"]) - 1
        eye[2] += beats
        want = max(0.45, h.level) if newest and h.on else 0.55 if eye[2] < 2.5 else 0.0
        eye[1] += (want - eye[1]) * (1 - np.exp(-beats / (0.1 if want > eye[1] else 0.6)))
        if eye[1] > 0.03 or eye[2] < 1:
            keep.append(eye)
        px, u = st["slots"][eye[0]]
        half = 0.21 * eye[1] ** 0.6 * (1 if newest else 1 - 0.7 * st["blink"])
        ball = np.clip((half - u) / 0.015, 0, 1)
        ink = (c["eyes"] * (1.0 if newest else 0.55) * s.hero_light).astype(np.float32)
        rgb[px] = rgb[px] * np.float32(1 - min(1.0, 3 * eye[1])) + ball[:, None] * ink  # dark fur round them
    st["open"] = keep
    np.clip(rgb, 0, 1, out=rgb)
