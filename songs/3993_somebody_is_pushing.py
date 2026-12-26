"""A glass, six fingertips, a ring of letters, and somebody is definitely pushing. The front of the cube is the table
top. The upturned tumbler is a jade ring, seen where it crosses the frame, and the letters are groups of small
bone-coloured strokes along every edge that brighten as it comes near. Each word that's sung makes the rim flare and
burns in the letter it's over.

With no beat the glass creeps about, a letter for each word, and shies away from the top right corner, the one
everybody is staring at. With a beat it goes a letter per kick and the letters answer the snare. The drop is a great
shove: it slams into that corner, back across, and slams again, leaving a streak of jade and a shock running back
through the cube, with six thin amber lines fanned out behind it where the fingers are hanging on. Every eight bars
it changes: slamming across, spelling its way round, spinning, slamming up and down. From the second chorus there's
another glass, pushing back.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "I Wish U Would", "artist": "Martijn Ten Velden", "bpm": 126.98, "seconds": 302}
SWATCHES = {"jade": "#2fe08c", "glass": "#0a8f5c", "rim": "#d8ffe6", "bone": "#f0dfb8", "amber": "#ff8a00",
            "table": "#6a1408"}
# Where a glass can stop, across and up, going round the table. The third is the one it avoids.
STOPS = np.array([(0.0, 0.92), (0.55, 0.92), (0.92, 0.92), (0.92, 0.30), (0.92, -0.35), (0.80, -0.92), (0.15, -0.92),
                  (-0.45, -0.92), (-0.92, -0.80), (-0.92, -0.15), (-0.92, 0.45), (-0.60, 0.92)])
WORD = (9, 4, 7, 1, 10, 5, 0, 8)
WORRY = 2


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    flat = np.abs(np.stack((x, y, z), 1))
    along = np.take_along_axis(np.stack((x, y, z), 1), flat.argmin(axis=1)[:, None], 1)[:, 0]
    place = (along + 1.02) * 2.2  # four or five letters to an edge
    slot = np.floor(place).astype(int)
    stroke = np.floor((place % 1) * 6).astype(int)
    kinds = np.array([(1, 0, 1, 1, 0, 0), (1, 1, 0, 1, 0, 0), (1, 1, 1, 0, 1, 0), (1, 0, 0, 1, 1, 0), (0, 1, 1, 1, 0, 0),
                      (1, 0, 1, 0, 1, 0), (0, 1, 0, 1, 1, 0)], np.float32)
    letter = at.edge * 5 + slot
    deep = (1 - z) / 2
    return {"hero": Hero("voice", 260, 1500), "score": Score(), "x": x, "y": y, "z": z,
            "ink": kinds[(letter * 5 + at.edge) % 7, stroke], "odd": (letter % 2).astype(np.float32),
            "shade": (1 - 0.72 * np.clip(deep * 1.3, 0, 1)).astype(np.float32),
            "close": (z > -0.75).astype(np.float32), "front": (z > 0.75).astype(np.float32), "floor": np.clip((-0.80 - y) * 12, 0, 1).astype(np.float32),
            "pos": np.array([-0.5, -0.9]), "tail": np.array([-0.5, -0.9]), "hand": np.array([-0.5, -0.9]),
            "goal": np.array([-0.5, -0.9]), "aim": 0.0, "step": 8, "count": 0, "since": 9.0, "part": 1.0,
            "waves": [], "snap": 0.0, "side": 0.0, "said": 0.0, "thud": 0.0, "burst": 9.0}


def _streak(x, y, a, b):
    """How far each light is from the line between two places, and from where it ends."""
    line = b - a
    size = float(line @ line)
    if size < 1e-5:
        gap = np.hypot(x - float(b[0]), y - float(b[1]))
        return gap, gap
    how = np.clip(((x - float(a[0])) * float(line[0]) + (y - float(a[1])) * float(line[1])) / size, 0, 1)
    return (np.hypot(x - float(a[0]) - how * float(line[0]), y - float(a[1]) - how * float(line[1])),
            np.hypot(x - float(b[0]), y - float(b[1])))


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["waves"].clear()
    alive = float(min(1.0, 3 * f.energy))
    busy, storm = float(max(s.drive, s.storm)), float(s.storm)
    big = storm > 0.7
    x, y, shade = st["x"], st["y"], st["shade"]

    st["since"] += beats
    st["burst"] = 0.0 if s.drop else st["burst"] + beats
    for name, fall in (("snap", 0.40), ("thud", 0.40), ("said", 0.8)):
        st[name] *= float(np.exp(-beats / fall))
    knock = ear.beat or ear.kick and st["since"] > 0.6
    if ear.snap:
        st["snap"] = 1.0
        st["side"] = 1.0 - st["side"]
    if h.note:
        st["said"] = 1.0

    # --- where it's being pushed -------------------------------------------------------
    scene = s.scene % 4
    if s.drop:
        st["count"] = 0
    if knock:
        st["since"] = 0.0
        st["thud"] = 1.0
        n = st["count"]
        st["count"] += 1
        if big and scene == 0:  # that corner, back, and again
            st["goal"] = STOPS[WORRY] if n % 2 == 0 else STOPS[8]
        elif big and scene == 3:  # up and down, a bit further along each time
            st["goal"] = np.array([(-0.92, -0.35, 0.35, 0.92)[n // 2 % 4], 0.92 if n % 2 == 0 else -0.92])
        elif busy > 0.45:  # spelling something
            st["goal"] = STOPS[WORD[n % 8]]
        if big and scene != 2:
            st["waves"] = st["waves"][-1:] + [[0.0, float(st["goal"][0]), float(st["goal"][1])]]
    if big and scene == 2:  # spinning, faster than anyone can be pushing
        turn = 2 * np.pi * (s.since % 1024) / 4
        st["goal"] = np.array([np.sin(turn), np.cos(turn)]) * 1.02
    elif busy <= 0.45 and h.note:  # creeping, a letter for each word, but never that one
        step = (st["step"] + (1 if f.cube.rng.random() < 0.65 else -1)) % 12
        st["step"] = step = (st["step"] + 11) % 12 if step == WORRY else step
        st["goal"] = STOPS[step]
    quick = 0.07 if big else 0.14 if busy > 0.45 else 1.1
    st["pos"] = st["pos"] + (st["goal"] - st["pos"]) * (1 - np.exp(-beats / quick))
    st["tail"] = st["tail"] + (st["pos"] - st["tail"]) * (1 - np.exp(-beats / (0.42 if busy > 0.45 else 0.9)))
    st["hand"] = st["hand"] + (st["pos"] - st["hand"]) * (1 - np.exp(-beats / 0.22))
    pos = st["pos"]
    if s.togo < 8:  # everybody has started to shake
        pos = pos + 0.05 * (1 - s.togo / 8) * np.array([np.sin(19 * f.t), np.sin(23 * f.t)])

    # --- the table and the letters ---------------------------------------------------------
    table = st["floor"] * (0.25 * alive + 0.75 * max(st["thud"], 0.6 * ear.rumble) * busy)
    rgb += c["table"] * (table * shade * alive)[:, None]
    swept, gap = _streak(x, y, st["tail"], pos)
    both = [(swept, gap)]
    if s.drops >= 2 and storm > 0.4:
        both.append(_streak(x, y, -st["tail"], -pos))
        gap = np.minimum(gap, both[1][1])
    near = np.clip(1.7 - gap / 0.55, 0, 1)
    answer = np.where(st["odd"] == st["side"], 1.0, 0.0) * st["snap"] * busy
    read = (0.16 + 0.10 * busy + 0.36 * near) * st["front"] + 0.70 * answer * st["close"]
    rgb += c["bone"] * (st["ink"] * read * shade * alive)[:, None]
    if busy <= 0.6 or s.togo < 16:  # the one everyone's staring at
        stare = np.clip(1.5 - np.hypot(x - 1.0, y - 1.0) / 0.34, 0, 1) * st["front"]
        rgb += c["amber"] * (stare * alive * (1 - 0.8 * busy) * (0.25 + 0.15 * np.sin(np.pi * f.t / s.span / 2)))[:, None]

    # --- the shock, running back through the cube ------------------------------------------------
    for wave in st["waves"]:
        wave[0] += beats
        if wave[0] < 1.7:
            far = np.sqrt((x - wave[1]) ** 2 + (y - wave[2]) ** 2 + (st["z"] - 1) ** 2)
            ring = np.clip(1.5 - np.abs(far - 2.1 * wave[0]) / 0.15, 0, 1)
            rgb += c["jade"] * (ring * storm * (1 - wave[0] / 1.7))[:, None]

    # --- six fingers -------------------------------------------------------------------------------
    pull = st["hand"] - pos
    rush = float(np.hypot(*pull))
    if rush > 0.05:
        want = float(np.arctan2(pull[1], pull[0]))
        st["aim"] += float((want - st["aim"] + np.pi) % (2 * np.pi) - np.pi) * float(1 - np.exp(-beats / 0.12))
    fan = 0.27 - 0.09 * min(1.0, rush)
    hx, hy = x - float(st["hand"][0]), y - float(st["hand"][1])
    turn = (np.arctan2(hy, hx) - st["aim"] + np.pi) % (2 * np.pi) - np.pi
    one = np.clip(np.round(turn / fan + 2.5), 0, 5)
    off = np.abs(turn - (one - 2.5) * fan) * np.hypot(hx, hy)
    lines = np.clip(1.5 - off / 0.055, 0, 1)
    rgb += c["amber"] * (lines * shade * st["close"] * alive * (0.40 + 0.60 * busy))[:, None]
    if st["burst"] < 2:  # the first great shove leaves its whole path burning
        path = np.clip(1.5 - np.abs(x - y) / 0.9, 0, 1) * (1 - st["burst"] / 2)
        rgb += c["jade"] * (path * shade * 0.8)[:, None]

    rgb *= float((1 - 0.25 * h.shine) * s.light)

    # --- the glass, and whoever is singing through it --------------------------------------------------
    show = alive * float(s.hero_light)
    size = 0.44 + 0.05 * h.level + 0.06 * st["thud"] * busy
    for swept, gap in both:
        streak = np.clip((size - swept) * 12, 0, 1)
        rim = np.clip(1.5 - np.abs(gap - size) / 0.075, 0, 1)
        rgb += c["glass"] * (streak * shade * st["close"] * show * (0.35 + 0.65 * busy))[:, None]
        rgb += (c["jade"] + (c["rim"] - c["jade"]) * st["said"]) * (rim * shade * show * (0.75 + 0.35 * h.level))[:, None]
    word = np.clip(1.5 - both[0][1] / 0.42, 0, 1) * st["ink"] * st["front"]
    rgb += c["rim"] * (word * show * st["said"] * 0.9)[:, None]
    np.clip(rgb, 0, 1.2, out=rgb)
