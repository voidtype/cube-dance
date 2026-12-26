"""A salvage tug among dead satellites. A squat mustard hull noses round the front of the frame on short burns, one for
each growl of the bass, raking a hard cream search beam across it. Broken bronze panels tumble behind it on a teal line,
real solids that show only where the frame cuts them, and every eight bars another carcass is winched on.

The kick yanks the line so every wreck swells, the snare strikes white sparks off every second one. Before the drop the
beam goes narrow and the wreckage goes dark. Drop: the string has got heavier than the tug, and it's slung round and round the
front face by its own cable, cracking back the other way every four bars. Then the string whirls flat round roof and floor,
then the wrecks tear loose and slam into the frame on the kicks, then the winch hauls them up the posts hand over hand.
The second drop starts with the wrecks slamming in.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, box, turned

API = 1
SONG = {"title": "Scavenger", "artist": "Calyx, TeeBee", "bpm": 172.0, "seconds": 305}
SWATCHES = {"mustard": "#ffb800", "bronze": "#b4561a", "burn": "#ff3c00", "line": "#00d8b4", "beam": "#fff0c4", "spark": "#ffffff"}
SIDE = 1.22
SLAMS = ((0.5, 2.5, 1.0), (1.5, 3.5, 3.0), (0.0, 2.0, 1.5), (0.5, 3.5, 2.5))     # places on the front, 1 is the top middle


def place(w, flat=0):
    """A point w sides along a square. flat 0 is the front face (0 right, 1 top), else a ring at that height."""
    k = int(np.floor(w + 0.5))
    v = 2 * SIDE * (w - k)
    a, b = ((SIDE, v), (-v, SIDE), (-SIDE, -v), (v, -SIDE))[k % 4]
    return np.array([a, flat * SIDE, b] if flat else [a, b, SIDE], np.float32)


def square(a, b):
    p, q = np.maximum(np.abs(a), 1e-3), np.maximum(np.abs(b), 1e-3)
    return np.where(p >= q, np.where(a > 0, 0.5 * b / p, 2 - 0.5 * b / p), np.where(b > 0, 1 - 0.5 * a / q, 3 + 0.5 * a / q)).astype(np.float32)


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    thin = np.zeros(cube.n, bool)
    for i, run in enumerate(cube.runs):
        thin[run] = i % 2 == 0
    thin &= ~np.asarray(cube.diagonals)
    post = (np.abs(x) > 0.95) & (np.abs(z) > 0.95)
    # the only places a solid can be: the front, the roof, the floor
    parts = {}
    for name, where in ((0, z > 0.3), (1, y > 0.3), (-1, y < -0.3)):
        ids = np.flatnonzero(where)
        parts[name] = ids, p[ids], tuple(p[ids].T.copy())
    return {"parts": parts, "both": np.where(y > 0, square(x, z), (square(x, z) + 2) % 4).astype(np.float32),
            "hero": Hero("bass"), "score": Score(), "p": p, "x": x.copy(), "y": y.copy(), "z": z.copy(), "thin": thin, "post": post,
            "front": z > 0.95, "face": square(x, y), "hand": np.where(x > 0, 1.0, -1.0).astype(np.float32),
            "lean": np.where(np.abs(z) > 1.2, x - np.sign(x) * 1.25, z - np.sign(z) * 1.25).astype(np.float32),
            "tug": 1.0, "rope": [1.0] * 5, "dir": 1.0, "turn": 0.0, "burn": 0.0, "yank": 0.0, "haul": 0.0, "owed": 0.0, "slams": [], "n": 0, "look": 0.0}


def wreck(st, at, spin, half, part=0):
    """The lights inside a tumbling box, found near it only, and how deep in they are."""
    reach = 1.75 * max(half)
    ids, pts, cols = st["parts"][part]
    here = np.abs(cols[0] - at[0]) < reach
    here &= np.abs(cols[1] - at[1]) < reach
    here &= np.abs(cols[2] - at[2]) < reach
    here = np.flatnonzero(here)
    near = ids[here]
    d = box(turned(pts[here], spin, 0.7 * spin + 0.5, 0.45 * spin, at), *half)
    return near, np.clip(0.5 - d / 0.04, 0, 1), np.clip(1.4 - np.abs(d) / 0.05, 0, 1)


def add(rgb, tint, much, gain):
    """Add light only where there is some: most of the frame is dark."""
    on = np.flatnonzero(much)
    rgb[on] += np.outer(much[on], tint * gain).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y = s.ear, st["y"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(tug=1.0, rope=[1.0] * 5, slams=[], dir=1.0)
    tight = float(np.clip((13 - s.togo) / 8, 0, 1)) if s.since > 20 else 0.0      # reeled in and dark before a drop
    storm = s.storm > 0.5 and tight == 0
    scene = (int(s.scene) + 2 * (s.drops > 1)) % 4 if storm else -1
    st["burn"] *= float(np.exp(-beats / 0.5))
    st["yank"] *= float(np.exp(-beats / 0.4))
    if h.note and alive > 0.1:
        st["burn"] = 1.0
        st["owed"] += 0.30
    if ear.kick:
        st["yank"] = 1.0
        st["owed"] += 0.45
    if s.drop:
        st["slams"], st["yank"], st["burn"] = [], 1.0, 1.0
        st["rope"] = [st["tug"] - st["dir"] * 0.6 * (i + 1) for i in range(5)]    # paid out all at once: the whole string is there
    if ear.beat and int(ear.beats) % 16 == 0 and s.since > 4:
        st["dir"] = -st["dir"]                                                 # the crack of the whip
    burn, yank = st["burn"], st["yank"] * (0.35 + 0.65 * s.drive)
    lit = alive * s.light * (1 - 0.75 * tight)

    # the tug moves in burns; slung by the wrecks it goes far faster than it wants to
    pace = (0.75 + 1.1 * yank) if scene in (0, 1) else 0.05 + (0.10 + 0.30 * s.drive) * burn
    st["tug"] += float(st["dir"] * beats * pace)
    st["turn"] = float((st["turn"] + beats * (0.12 + 0.35 * s.drive + 0.6 * yank)) % 200)
    ahead, stretch = st["tug"], 0.62 if scene == 0 else 0.55
    for i, w in enumerate(st["rope"]):                                          # a rope: each is dragged by the one before
        w = float(np.clip(w, ahead - stretch, ahead + stretch))
        st["rope"][i] = ahead = w
    # how many have been picked up so far, one every eight bars
    string = (4 if scene == 1 else 5) if storm else min(5, 1 + s.opened // 32) if s.opened < 160 else 4
    flat = scene == 1
    bodies = []
    if scene in (-1, 0, 1):
        grow = (0.34 + 0.05 * (scene >= 0)) * (1 + 0.35 * yank)
        for i in range(string):
            w = st["rope"][i]
            bodies.append((place(w, 1 if flat else 0), st["turn"] * (1 if i % 2 else -1) + 1.3 * i, grow, i, 1.0, int(flat)))
            if flat:
                bodies.append((place(w + 2, -1), st["turn"] + 0.9 * i, grow, i, 1.0, -1))
        # the line between them, taut and thin
        on = st["thin"] & ((np.abs(y) > 0.95) if flat else st["front"])
        ring = st["both"] if flat else st["face"]
        ends = (st["tug"], st["rope"][string - 1])
        low, long = min(min(ends), min(st["rope"][:string])), max(max(ends), max(st["rope"][:string]))
        cable = on & ((ring - low) % 4 < long - low)
        add(rgb, c["line"], cable * 1.0, max(0.30 + 0.70 * yank, 1.2 - s.since / 4) * lit)
    elif scene == 2:
        if ear.kick or not st["slams"] and ear.beat:
            st["n"] += 1
            st["slams"] = st["slams"][-3:] + [[0.0, w, st["n"] * 3 + j] for j, w in enumerate(SLAMS[st["n"] % 4])]
        for age, w, seed in st["slams"]:
            bodies.append((place(w), seed * 1.7 + age * 0.9, 0.50 * (1 - 0.30 * age), seed, 1 - age / 2.6, 0))
        st["slams"] = [[a + beats, w, n] for a, w, n in st["slams"] if a < 2.4]
        # torn line whips along the rails on the snare
        if ear.crack > 0.05:
            whip = st["thin"] & (np.abs(y) > 0.95) & (np.abs(st["x"]) < 1.5 * (1 - ear.crack ** 2) + 0.1)
            rgb += c["line"] * (whip * ear.crack ** 0.6 * lit)[:, None]
    elif scene == 3:
        step = st["owed"] * (1 - np.exp(-beats / 0.12))
        st["owed"] -= float(step)
        st["haul"] = float((st["haul"] + step) % 90)
        cell = ((y * st["hand"] + 0.8 * st["lean"] * np.sin(st["turn"]) - st["haul"]) % 0.9) / 0.9
        body = st["post"] & (cell < 0.46)
        edge = st["post"] & (cell < 0.46) & ((cell < 0.07) | (cell > 0.39))
        rear = np.where(st["front"], 1.0, 0.45)
        add(rgb, c["bronze"], body * rear, (0.55 + 0.45 * yank) * lit)
        add(rgb, c["mustard"], edge * rear, (0.30 + 0.60 * yank) * lit)
        add(rgb, c["line"], (st["post"] & st["thin"] & st["front"] & (cell >= 0.46)) * 1.0, (0.30 + 0.70 * yank) * lit)
        if ear.crack > 0.05:
            clang = st["front"] & (np.abs(y) > 0.95) & (np.abs(np.abs(st["x"]) - 1.3 * ear.crack) < 0.16)
            rgb += c["spark"] * (clang * ear.crack ** 0.6 * lit)[:, None]
    if scene != 3:
        st["owed"] = 0.0

    # --- the search beam: a hard wedge from the tug across the front ---
    home = np.array([0, SIDE, SIDE], np.float32) if scene == 3 else place(st["tug"], 1 if flat else 0)
    st["look"] = float((st["look"] + beats * (0.10 + 0.25 * s.drive)) % (2 * np.pi))
    aim = np.arctan2(-home[1], -home[0]) + 0.85 * np.sin(st["look"]) * (1 - 0.7 * tight)
    dx, dy = st["x"] - home[0], st["y"] - home[1]
    fore, side = dx * np.cos(aim) + dy * np.sin(aim), dy * np.cos(aim) - dx * np.sin(aim)
    open_ = 0.20 + 0.10 * (scene >= 0) + 0.08 * burn - 0.10 * tight
    ray = st["front"] * np.clip(1 + (open_ * fore - np.abs(side)) / 0.03, 0, 1) * (fore > 0.55)
    add(rgb, c["beam"], ray, (0.42 + 0.28 * burn) * alive * s.hero_light)

    # --- the wrecks ---
    for at, spin, big, i, much, part in bodies:
        near, body, edge = wreck(st, at, spin, (big * 1.25, big * 0.95, big * 0.55), part)
        hit = ear.crack ** 0.7 * s.drive if (i + ear.beats // 2) % 2 == 0 else 0.0
        light = c["bronze"] * ((0.42 + 0.50 * yank + 0.6 * ray[near]) * body)[:, None]
        light = light + c["mustard"] * (edge * (0.35 + 0.55 * yank))[:, None] + c["spark"] * (edge * hit)[:, None]
        rgb[near] += (light * much * lit).astype(np.float32)

    # --- the tug, last: squat, hard, and brightest ---
    for sign in ((1, -1) if flat else (1,)):
        spot = home if sign > 0 else place(st["tug"] + 2, -1)
        near, body, _ = wreck(st, spot, 0.0, (0.48, 0.48, 0.48), sign if flat else 0)
        rgb[near] = rgb[near] * (1 - body[:, None] * s.hero_light) + (c["mustard"] * (body * (0.72 + 0.35 * burn) * alive * s.hero_light)[:, None]).astype(np.float32)
    if scene != 3:                                                              # the burn behind it
        ring = st["both"] if flat else st["face"]
        behind = ((st["tug"] - ring) * st["dir"]) % 4
        jet = ((np.abs(y) > 0.95) if flat else st["front"]) & (behind > 0.2) & (behind < 0.2 + 0.42 * burn)
        add(rgb, c["burn"], jet * 1.0, burn * alive * s.hero_light)
