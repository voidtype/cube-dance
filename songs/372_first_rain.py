"""First rain after a drought. Cracked ochre posts stand in the dark while single silver drops slide down them,
a few, then plenty, and every sung word lands as a ripple spreading from the foot of the front face. At the drop
the rain turns round and falls upwards: each kick throws a sheet of water off the ground, each snare breaks it
open along the top front rail, and leaves climb behind it, higher every bar. The second drop starts green and flowers.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Rainfall (Praise You) (K Motionz Remix)", "artist": "Tom Santa", "bpm": 174, "seconds": 233}
SWATCHES = {"dust": "#c4600c", "silver": "#c8dcff", "leaf": "#12c22c", "moss": "#04611a", "petal": "#ffc21a"}


def setup(cube):
    at, rng = Place(cube), cube.rng
    cell = lambda v, size: np.floor((v + 1.4) / size).astype(int)
    x, y, z = cube.xyz.T
    # Rain falls in narrow lanes, the same lane on every rail it passes
    lane = cell(x, 0.13) * 40 + cell(z, 0.13)
    pick = rng.random((3, 1600)).astype(np.float32)
    # Leaves and cracks are clumps a hand wide, big enough to read from far away
    clump = (cell(x, 0.17) * 400 + cell(y, 0.17) * 20 + cell(z, 0.17)) % 8000
    leaf = rng.random(8000).astype(np.float32)[clump]
    front = np.clip((at.z + 0.75) / 1.5, 0, 1).astype(np.float32)
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "at": at,
            "many": pick[0][lane], "phase": pick[1][lane], "pace": 0.8 + 0.4 * pick[2][lane],
            "leaf": leaf, "face": 0.18 + 0.82 * front, "front": at.z > 0.6,
            "foot": np.hypot(at.x, at.up * 2) + 0.9 * (1 - at.z) / 2,
            "sky": np.hypot(at.x, (1 - at.up) * 2) + 0.9 * (1 - at.z) / 2,
            "wind": (np.arctan2(at.z, at.x) / TAU) % 1.0,
            "fall": 0.0, "green": 0.0, "sheets": [], "rings": [], "burst": 9.0, "side": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["sheets"], st["rings"], st["burst"], st["green"] = [], [], 9.0, 0.0
    alive = min(1.0, 3 * f.energy)
    up, face = g.up, st["face"]
    rising = s.drops > 0 and s.drive > 0.5  # the rain has turned round
    busy = s.drive if rising else 0.0
    scene = (s.scene + 2 * (s.drops > 1)) % 4 if rising else 0

    paint = {}  # one layer of light for each colour, mixed together at the end

    def add(amount, name):
        paint[name] = paint[name] + amount if name in paint else amount

    def pour():
        rgb[:] += np.stack(list(paint.values()), 1).astype(np.float32) @ np.stack([c[k] for k in paint])
        paint.clear()

    # --- the ground: dry and cracked, or green where the water has been
    if s.drop:
        st["green"] = 0.45 if s.drops > 1 else 0.05
        st["sheets"], st["rings"] = [], []
    if rising:
        st["green"] = min(1.1, st["green"] + beats / 48)
    elif s.drops:
        st["green"] = max(0.22, st["green"] - beats / 40)  # it dries out from the top
    dry = (g.post & (st["leaf"] > 0.70)) * (0.22 + 0.25 * ear.thump) * (1 - busy)
    add(dry * face * alive, "dust")
    grown = (up < st["green"]) & (st["leaf"] < 0.36)
    tip = grown & (up > st["green"] - 0.16)
    breathe = 0.20 + 0.42 * ear.rumble * busy
    add(grown * breathe * face * alive, "leaf" if rising else "moss")
    add(tip * (0.5 * busy) * alive, "leaf")

    # --- the rain. Down while it's calm, up and faster once it turns
    st["fall"] += beats * (0.62 if rising else -0.20 - 0.10 * s.drive)
    if rising:
        many, long = 0.36 + 0.12 * ear.air, 0.34
    else:
        many = 0.10 + 0.14 * s.drive + 0.40 * np.clip((24 - s.togo) / 20, 0, 1) * (s.togo > 3) + 0.05 * min(4, s.opened // 32)
        long = 0.20
    lift = up if scene != 1 else up + 0.5 * st["wind"]  # leaning in the wind
    where = (lift - st["fall"] * st["pace"] + st["phase"]) % 1.0
    # The head leads, the tail follows, whichever way it falls
    behind = 1.0 - where if rising else where
    streak = np.clip(1 - behind / long, 0, 1) * (st["many"] < many)
    if scene == 2:  # the two halves of the front take turns
        streak *= np.where((g.x > 0) == (ear.beats // 2 % 2 == 0), 1.15, 0.15)
    add(streak * face * alive * (0.85 if rising else 0.8), "silver")

    # --- the kick throws a sheet of water off the ground
    if ear.kick and s.drive > 0.4:
        st["side"] += 1
        st["sheets"] = st["sheets"][-3:] + [[0.0, st["side"] % 2]]
    for sheet in st["sheets"]:
        sheet[0] += beats
        age = sheet[0]
        if age > 1.8:
            continue
        fade = (1 - age / 1.8) * (1.0 if rising else 0.45)
        if rising:
            far = st["sky"] / 2.2 if scene == 3 else up
            if scene == 3:
                far = 1 - far
            gap = age * 0.95 - far
            body = np.clip(gap * 14, 0, 1) * np.clip(1 - (gap - 0.05) / 0.20, 0, 1)
            if scene == 2:
                body = body * np.where((g.x > 0) == bool(sheet[1]), 1.0, 0.25)
            add(body * fade * face * 1.15, "silver")
        else:  # before the rain turns a kick is only a splash round the foot of the posts
            add((up < 0.10 + 0.14 * age) * fade * face * alive, "dust")

    # --- the snare: the water breaks along the top and blossoms outwards
    st["burst"] = 0.0 if ear.snap and s.drive > 0.4 else st["burst"] + beats
    if st["burst"] < 1.0:
        out = np.abs(g.x) if s.drops < 2 else 1 - np.abs(g.x)
        open_ = np.clip((0.25 + 1.3 * st["burst"] - out) * 8, 0, 1) * (up > 0.86) * (1 - st["burst"])
        add(open_ * face * (1.2 if rising else 0.32), "petal" if s.drops > 1 else "silver" if rising else "dust")
        if s.drops > 1 and rising:  # flowers in the leaves
            add(((st["leaf"] < 0.13) & (up < st["green"])) * (1 - st["burst"]) * 1.1, "petal")
    pour()
    rgb *= s.light

    # --- the singer: a ripple for every word, from the ground before the drop and from the sky after it
    if h.note:
        st["rings"] = st["rings"][-3:] + [0.0]
    st["rings"] = [r + beats for r in st["rings"] if r < 4]
    middle = st["sky"] if rising else st["foot"]
    if st["rings"]:
        ring = np.zeros(g.n, np.float32)
        for r in st["rings"]:
            ring = np.maximum(ring, np.clip(1.6 - np.abs(middle - 0.15 - 0.75 * r) / 0.08, 0, 1) * np.clip(1.15 - r / 2.6, 0, 1))
        rgb *= (1 - 0.6 * ring)[:, None]
        add(ring * alive * s.hero_light * (0.85 if rising else 1.1), "petal" if rising else "silver")
    glow = np.clip(1.5 - middle / (0.25 + 0.3 * h.level), 0, 1) * h.shine * (0.25 if rising else 0.55)
    add(glow * alive * s.hero_light, "petal" if rising else "silver")
    pour()
