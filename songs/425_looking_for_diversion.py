"""A magpie that can't concentrate.

Black dark, and one bird: a white head, a black gap, a white shoulder and a long petrol tail, darting
along the frame. Every sung note makes something glint somewhere else, a hard silver spark, and the bird
drops what it was after and goes for the new one. What it drops slides away and falls. Bit by bit a hoard
of stolen colour (silver, gold, ruby, turquoise) piles up in one bottom corner. The drop spills the nest:
trinkets pour down that one corner post, skid out along the floor and lie there winking, a fresh
handful on every beat, and every eight bars another corner gives way. When the song comes back the last time a whole flock is at
it, and the trinkets run backwards, up two opposite posts and away along the top.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Looking for Diversion", "artist": "Technimatic/Lucy Kitchen", "bpm": 174, "seconds": 272}
SWATCHES = {"white": "#f7fbff", "silver": "#b9d2f2", "petrol": "#006a78", "violet": "#3a1a9c",
            "gold": "#ffae1a", "ruby": "#ff123f", "turquoise": "#00e0c0"}
KNOBS = {"loot": Knob(1.0, 0.2, 1.5), "nerves": Knob(1.0, 0.4, 2.0)}
PADS = {"spill": Pad("fire", "gold"), "glint": Pad("fire", "white")}
MANY = 26           # trinkets for each spilling corner
NESTS = (5, 0, 4, 1)  # bottom corners. Corners are numbered x 4, y 2, z 1


def setup(cube):
    at = Place(cube)
    spills = {}
    for low in NESTS:
        a, b = cube.route(low ^ 2, low)
        legs = [(a, b.astype(np.float32))]
        legs += [(i, (w + 1).astype(np.float32)) for i, w in (cube.route(low, low ^ 4), cube.route(low, low ^ 1))]
        idx, way = np.concatenate([l[0] for l in legs]), np.concatenate([l[1] for l in legs])
        spills[low] = idx, way, np.concatenate([np.full(len(l[0]), k) for k, l in enumerate(legs)])
        # the same thing upside down, for the flock
        a, b = cube.route(low, low ^ 2)
        legs = [(a, b.astype(np.float32))]
        legs += [(i, (w + 1).astype(np.float32)) for i, w in (cube.route(low ^ 2, low ^ 6), cube.route(low ^ 2, low ^ 3))]
        idx, way = np.concatenate([l[0] for l in legs]), np.concatenate([l[1] for l in legs])
        spills[low + 8] = idx, way, np.concatenate([np.full(len(l[0]), k) for k, l in enumerate(legs)])
    rng = cube.rng
    # The hoard: chunky pieces, each strip cut into 5 cm lengths with its own colour
    piece = (at.run * 97 + np.floor((cube.xyz.sum(axis=1) + 5) / 0.055).astype(int)) % 4096
    return {"hero": Hero("voice", 260, 1200), "score": Score(), "at": at, "spills": spills,
            "xyz": cube.xyz.astype(np.float32), "where": np.asarray(cube.corner_xyz, float),
            "birds": [new_bird(i) for i in range(4)], "glints": [], "idle": 0.0, "hoard": 0.3,
            "tone": rng.integers(0, 4, 4096)[piece], "luck": rng.random(4096).astype(np.float32)[piece],
            "way": np.full((2, MANY), 9.0), "pace": np.ones((2, MANY)), "leg": np.zeros((2, MANY), int),
            "hue": rng.integers(0, 4, (2, MANY)), "next": [0, 0], "clock": 0.0, "burst": 0.0,
            "spills_so_far": 0, "strewn": 0.0}


def new_bird(i):
    return {"at": np.array([-1.3, 1.3, -1.3 if i % 2 else 1.3]), "way": np.array([1.0, 0, 0]), "path": [],
            "goal": (2 + i % 2, 6 + i % 2, 0.1), "still": 9.0}


def go_to(bird, start, axis, along, corners):
    """Fly along the frame to a place on an edge, by way of the corners."""
    here = bird["at"]
    a = int(np.linalg.norm(corners - here, axis=1).argmin())
    end = start ^ (4, 2, 1)[axis]
    goal = corners[start] + (corners[end] - corners[start]) * along
    ends = [start, end]
    b = min(ends, key=lambda q: bin(q ^ a).count("1"))
    path, now = [corners[a]], a
    for bit in (4, 1, 2):
        if (now ^ b) & bit:
            now ^= bit
            path.append(corners[now])
    bird["path"] = [np.array(p) for p in path] + [goal]
    bird["still"] = 0.0


def fly(bird, left):
    while bird["path"] and left > 1e-6:
        gap = bird["path"][0] - bird["at"]
        far = float(np.linalg.norm(gap))
        if far > 1e-6:
            bird["way"] = gap / far
        if far <= left:
            bird["at"] = bird["path"].pop(0).copy()
            left -= far
        else:
            bird["at"] = bird["at"] + gap / far * left
            left = 0


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h, at, xyz, corners = st["hero"], st["at"], st["xyz"], st["where"]
    s = st["score"].follow(f, h)
    beats = 0.0 if f.freeze else f.dt / s.span
    alive = min(1.0, 0.4 + 2 * f.energy)
    if f.discontinuity:
        st["glints"].clear()
        st["way"][:] = 9.0
        st["burst"] = 0.0
    st["clock"] += beats
    storm = s.storm if s.drops else 0.0
    spill = s.drop or f.pad["spill"].pressed
    st["spills_so_far"] += s.drop
    flock = st["spills_so_far"] > 0 and st["spills_so_far"] % 2 == 0
    st["burst"] = 1.0 if spill else st["burst"] * np.exp(-beats / 3)
    loot = np.stack([c["silver"], c["gold"], c["ruby"], c["turquoise"]])

    # Something glints, and that's that
    st["idle"] += beats
    if (h.note and st["idle"] > 0.45) or st["idle"] > 5 or f.pad["glint"].pressed:
        st["idle"] = 0.0
        start, axis, along = int(rng.integers(8)), int(rng.choice([0, 1, 1, 2])), float(rng.choice([0.0, 0.35, 0.5, 0.65]))
        end = start ^ (4, 2, 1)[axis]
        spot = corners[start] + (corners[end] - corners[start]) * along
        for g in st["glints"]:
            g["lost"] = True
        st["glints"] = st["glints"][-4:] + [{"at": spot.copy(), "age": 0.0, "lost": False, "fall": 0.0}]
        for k in range(4 if flock and storm > 0.3 else 1):
            if k == 0 or rng.random() < 0.6:
                go_to(st["birds"][k], start if k == 0 else int(rng.integers(8)), axis if k == 0 else int(rng.integers(3)), along, corners)
        st["hoard"] = min(1.0, st["hoard"] + 0.012)

    # The nest and its spill
    low = NESTS[s.scene % 4] if storm > 0.2 else NESTS[0]
    pours = [low + 8, (low ^ 5) + 8] if flock else [low, low ^ 5] if s.scene % 2 else [low]
    if spill:
        for j in range(len(pours)):
            st["way"][j] = -np.linspace(0, 1.3, MANY)
            st["pace"][j] = rng.uniform(0.7, 1.15, MANY)
            st["leg"][j] = rng.integers(1, 3, MANY)
    elif storm > 0.4 and s.ear.beat:
        for j in range(len(pours)):
            for k in range(6 if s.ear.beats % 2 else 4):
                n = st["next"][j] = (st["next"][j] + 1) % MANY
                st["way"][j, n], st["pace"][j, n], st["leg"][j, n] = -0.09 * k, rng.uniform(0.8, 1.15), rng.integers(1, 3)
    if storm > 0.4:
        st["hoard"] += (0.45 - st["hoard"]) * (1 - np.exp(-beats / 8))
    # Quick down the post, then they skid to a stop on the floor
    speed = np.where(st["way"] < 1, 0.45 + 0.75 * np.clip(st["way"], 0, 1), np.clip(0.75 * (2.05 - st["way"]), 0.05, 1))
    st["way"] = np.minimum(9.0, st["way"] + speed * st["pace"] * beats)
    if not flock or storm < 0.3:
        gap = at.gaps[:, NESTS[0] if storm < 0.2 else low]
        size = 0.08 + 0.62 * st["hoard"]
        pile = (gap < size) & (st["luck"] > 0.25 + 0.6 * gap / size)
        wink = 0.35 + 0.65 * (np.sin(0.8 * st["clock"] + 40 * st["luck"]) > 0.3)
        spots = np.flatnonzero(pile)
        rgb[spots] += loot[st["tone"][spots]] * (wink[spots] * 0.95 * alive * (1 - 0.5 * storm))[:, None]
    # What has been spilled lies strewn along the floor (or, for the flock, along the top)
    st["strewn"] += ((storm > 0.4) - st["strewn"]) * (1 - np.exp(-beats / (6 if storm > 0.4 else 2)))
    if st["strewn"] > 0.02:
        lie = (at.y > 0.9 if flock else at.y < -0.9) & ~at.post
        spots = np.flatnonzero(lie & (st["luck"] < 0.42 * st["strewn"]))
        wink = 0.25 + 0.75 * (np.sin(1.1 * st["clock"] + 60 * st["luck"][spots]) > 0.2)
        rgb[spots] += loot[st["tone"][spots]] * (wink * (0.45 + 0.45 * s.ear.air + 0.3 * st["burst"]))[:, None]
    for j, key in enumerate(pours):
        way = st["way"][j]
        on = np.flatnonzero((way > -0.05) & (way < 1.96))
        if not len(on) or storm < 0.02:
            continue
        idx, along, leg = st["spills"][key]
        half = 0.03 + 0.025 * (way[on] < 1)
        near = np.abs(along[:, None] - way[on].astype(np.float32)) < half
        near &= (leg[:, None] == 0) | (leg[:, None] == st["leg"][j][on])
        hit = near.any(axis=1)
        which = on[near.argmax(axis=1)[hit]]
        fade = np.clip((1.96 - way[which]) * 3, 0, 1)
        rgb[idx[hit]] += loot[st["hue"][j][which]] * (1.05 * fade * f.knob["loot"] * storm)[:, None]

    rgb *= s.light * (1 - 0.35 * h.shine)

    # What it's after, and what it let go
    for g in st["glints"]:
        g["age"] += beats
        if g["lost"]:
            g["fall"] += beats * 1.1
            g["at"][1] = max(-1.3, g["at"][1] - g["fall"] * beats * 1.3)
        gap = np.abs(xyz - g["at"].astype(np.float32))
        far = gap.max(axis=1)
        reach = 0.17 + 0.45 * np.exp(-g["age"] / 0.4)
        glow = np.exp(-max(0.0, g["age"] - 0.5) / (0.9 if g["lost"] else 5))
        spark = (far < reach) * (1.0 if not g["lost"] else 0.55)
        spots = np.flatnonzero(spark)
        tone = c["white"] if g["age"] < 0.4 else c["silver"]
        rgb[spots] += tone * (spark[spots] * glow * 1.2 * s.hero_light)[:, None]
    st["glints"] = [g for g in st["glints"] if g["age"] < (3 if g["lost"] else 12)]

    # The bird, last. It dashes, then sits and flicks its tail.
    for k, bird in enumerate(st["birds"][: 4 if flock and storm > 0.3 else 1]):
        dash = len(bird["path"]) > 0
        fly(bird, 2.6 * beats * 2.1 * f.knob["nerves"])
        bird["still"] += beats
        off = xyz - bird["at"].astype(np.float32)
        ahead = off @ bird["way"].astype(np.float32)
        side = np.sqrt(np.maximum(np.square(off).sum(axis=1) - ahead * ahead, 0))
        close = side < 0.24
        flick = 0.0 if dash else 0.10 * (np.sin(np.pi * st["clock"]) > 0.6)
        head = close & (ahead > -0.02) & (ahead < 0.26)
        shoulder = close & (ahead < -0.15) & (ahead > -0.42)
        tail = close & (ahead < -0.52) & (ahead > -(1.75 if dash else 1.25) - flick)
        body = close & (ahead < 0.26) & (ahead > -0.54)
        rgb[body] = 0  # the black of it is really black
        gain = s.hero_light * (1.0 if k == 0 else 0.8)
        rgb[head] = c["white"] * gain
        rgb[shoulder] = c["white"] * (0.9 * gain)
        sheen = np.clip(-(ahead[tail] + 0.52) / 1.0, 0, 1)[:, None]
        rgb[tail] = (c["petrol"] * 1.25 * (1 - sheen) + c["violet"] * sheen) * (gain * (0.75 + 0.25 * h.level))
    f.light("spill", c["gold"], 0.2 + 0.8 * storm)
