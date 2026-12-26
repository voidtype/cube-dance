"""A pyramid by moonlight. A solid point of coursed sandstone stands on the floor, and only the faces turned to a
turquoise star have any light on them; the other sides are plain night. The star walks round the roof, and each synth
note flares it and runs a turquoise line up the edge of the stone. The drop tips a second pyramid upside down on the
first, point to point, and gold sand pours through the waist between them: the top drains, the bottom fills, and then
the whole hourglass is turned over through the frame. Later drops turn it the other way, twice as often."""
import numpy as np
from cube_dance.songkit import Hero, Score, turned

API = 1
SONG = {"title": "My Egyptian Lover", "artist": "Nadia Oh/Space Cowboy", "bpm": 125.09, "seconds": 140}
SWATCHES = {"stone": "#e0601c", "shade": "#a03a14", "gold": "#ffc21a", "star": "#00e6cf", "white": "#d8fffa"}
COURSE = 0.30  # metres, one row of blocks


def setup(cube):
    lane = np.zeros(cube.n, np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.random()
    return {"hero": Hero("lead", 300, 1000), "score": Score(), "xyz": np.array(cube.xyz, np.float32), "lane": lane,
            "walk": 0.0, "yaw": 0.0, "join": 0.0, "fill": 0.0, "flip": 9.0, "slot": None, "sand": 0.0, "climb": 9.0,
            "storm": False}


def star_at(walk):
    """A place on the square of the roof, and which way it is walking. Whole numbers are the middles of the sides."""
    side, u = int(np.floor(walk + 0.5)) % 4, (walk + 0.5) % 1.0 * 2 - 1
    a, r = 1.15 * u, 1.15
    x, z = ((a, r), (r, -a), (-a, -r), (-r, a))[side]
    return np.array([x, r, z], np.float32), 0 if side % 2 == 0 else 2


def render(f, rgb):
    st, c, xyz = f.state, f.colour, f.state["xyz"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["flip"], st["fill"], st["slot"], st["climb"] = 9.0, 0.0, None, 9.0
    storm = st["storm"] = s.storm > (0.35 if st["storm"] else 0.7) and s.drops > 0

    # --- the hourglass: tips together in the drop, and turned over when the sand has run out
    st["join"] += (storm - st["join"]) * (1 - np.exp(-beats / (0.22 if storm else 1.5)))
    join = st["join"] if st["join"] > 0.02 else 0.0
    turns = 32 if s.drops < 2 else 16
    slot = int(s.since // turns) if storm else st["slot"]
    if s.drop:
        st["fill"], st["flip"], slot = 0.0, 9.0, 0
    elif storm and st["slot"] is not None and slot != st["slot"]:
        st["flip"], st["fill"] = 0.0, 0.0
    st["slot"] = slot
    st["flip"] += beats / 3
    over = min(1.0, st["flip"])
    st["fill"] = min(1.0, st["fill"] + beats / (turns - 4)) if storm and over >= 1 else st["fill"]
    st["yaw"] += beats * (0.035 + 0.03 * join)
    st["sand"] += beats * (1.9 + 0.5 * ear.thump)
    q = xyz
    if over < 1:
        roll = np.pi * over * over * (3 - 2 * over)
        q = turned(q, roll=roll) if s.drops % 2 else turned(q, pitch=roll)
    q = turned(q, yaw=st["yaw"])
    a, b, y = np.abs(q[:, 0]), np.abs(q[:, 2]), q[:, 1]
    side, wide = a > b, np.maximum(a, b)
    slope = 1.2 + 0.3 * join
    tip = 0.95 * (1 - join) + 0.02 + 0.05 * ear.thump * join
    deep = (tip - y) * slope - wide
    top = np.zeros(len(y), bool)
    if join:
        high = (tip - 2.6 * (1 - join) + y) * slope - wide
        top = high > deep
        deep = np.maximum(deep, high)
    solid = deep > 0

    # --- moonlight: only the faces towards the star are lit
    st["walk"] += beats * (0.03 + 0.03 * join) + (0.045 if h.note else 0.0)
    here, axis = star_at(st["walk"])
    moon = turned(here[None], yaw=st["yaw"])[0]
    moon = moon / (np.hypot(moon[0], moon[2]) + 1e-6)
    facing = np.where(side, np.sign(q[:, 0]) * moon[0], np.sign(q[:, 2]) * moon[2])
    lit = np.where(facing > 0.6, np.float32(1), np.float32(0.5) * (facing > 0.2))
    row = y / COURSE
    block = np.where(side, q[:, 2], q[:, 0]) / 0.55 + 0.5 * (np.floor(row) % 2)
    joint = (row % 1.0 > 0.16) & (block % 1.0 > 0.10)
    stone = lit * (solid & joint) * np.float32(0.62 + 0.25 * ear.thump * s.drive)
    # The sand inside: gold rises from the floor below, and the stone above empties down to its waist
    gold = np.zeros(len(y), np.float32)
    if join:
        up = np.abs(y) / 1.33  # 0 at the waist, 1 at either base
        full = np.where(top, up < 1.02 - 0.8 * st["fill"], up > 1.0 - 0.85 * st["fill"])
        gold += full * join
        stone = stone * np.where(top & ~full, np.float32(1 - 0.8 * join), np.float32(1))
    base = np.where((lit > 0.7)[:, None], c["stone"], c["shade"])
    rgb += (stone * alive)[:, None] * (base + (c["gold"] - base) * gold[:, None])

    # --- the pour, through whatever is open between the two points
    if join > 0.3 and over >= 1 and st["fill"] < 1:
        grain = (xyz[:, 1] / 0.42 + st["sand"] + 7 * st["lane"]) % 1.0
        pour = ~solid * (np.abs(xyz[:, 1]) < 0.95) * (grain < 0.30) * (1 - 2 * grain)
        rgb += (pour * (0.75 + 0.25 * ear.thump) * join * alive)[:, None] * c["gold"]
    rgb *= s.light

    # --- each note: a turquoise line climbs the edge of the stone, and the star flares
    show = alive * s.hero_light
    if h.note:
        st["climb"] = 0.0
    st["climb"] += beats
    line = np.clip(1.6 - np.abs(deep) / 0.055, 0, 1) * np.clip((st["climb"] * 2.4 - np.abs(y + 1.3)) * 6, 0, 1)
    line *= (0.25 + 0.75 * h.shine) * np.exp(-st["climb"] / 2.0)
    rgb *= (1 - line)[:, None]
    rgb += (line * show)[:, None] * c["star"]
    off = xyz - here
    flare = max(h.level * h.shine, float(np.exp(-st["climb"] / 0.6)))
    square = np.square(off)
    gap = square.sum(axis=1)
    ray = (gap - square[:, axis] < 0.073) * np.clip((0.20 + 0.75 * flare - np.abs(off[:, axis])) * 9, 0, 1)
    fall = (gap - square[:, 1] < 0.115) * np.clip((0.2 + 1.5 * flare + off[:, 1]) * 9, 0, 1) * (off[:, 1] < 0)
    ray = np.maximum(ray, 0.8 * fall) * (0.35 + 0.65 * flare)
    core = (gap < 0.058).astype(np.float32)
    rgb *= (1 - np.maximum(ray, core))[:, None]
    rgb += (ray * (1 - core) * show)[:, None] * c["star"] + (core * (0.6 + 0.4 * flare) * show)[:, None] * c["white"]
