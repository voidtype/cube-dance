"""Petrushka: two chords that can't share a stage. A white triangle and a blood-red one, both filled and
hard-edged, stand in the front frame. Every chord makes one of them jab at the other, turn and turn about, and
where they overlap they jam into a black and gold checker. When the beat goes they hang limp like straw dolls.
The drop kills the red one: it topples out of the frame, gold sawdust pouring from its corner and heaping on the
floor, while the white one swells and spins a notch on every beat. Eight bars later its violet ghost sits up on
the roof and thumbs its nose, then both are back as sails turning against each other, over marching fair bunting.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mat Zo - Illusion of Depth - 07 Petrushka", "artist": "", "bpm": 128.0, "seconds": 352}
SWATCHES = {"white": "#f4f0ff", "blood": "#ff0018", "sawdust": "#ffb01c", "ghost": "#a24bff"}
PAINTS = tuple(SWATCHES)
THIRD = 2 * np.pi / 3


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    front = np.clip((z - 0.6) * 8, 0, 1)
    side = np.where(front > 0.5, x, np.where(np.abs(x) > 0.7, z, x))  # along whichever wall this light is on
    checker = ((np.floor(x * 5) + np.floor(y * 5) + np.floor(z * 5)) % 2).astype(np.float32)
    pennant = np.abs((side * 2.5) % 1.0 - 0.5) * 2
    return {"hero": Hero("stab", 250, 2000), "score": Score(), "x": x, "y": y, "z": z, "front": front,
            "depth": 0.10 + 0.90 * front, "checker": checker, "side": side.astype(np.float32),
            "pennant": pennant.astype(np.float32), "grain": at.grain, "lane": at.lane.astype(np.float32),
            "jab": np.zeros(2), "next": 0, "turn": np.zeros(2), "goal": np.zeros(2), "beat": 0, "hit": 9.0,
            "limp": 0.0, "sway": 0.0, "pour": 0.0, "pile": 0.0, "march": 0.0, "puff": 9.0, "where": 0.0, "nose": 0.0}


def triangle(x, y, cx, cy, size, roll):
    """How deep each light is inside a triangle standing in the front frame, negative outside."""
    px, py = x - np.float32(cx), y - np.float32(cy)
    out = None
    for k in range(3):
        a = roll - np.pi / 2 + k * THIRD
        d = px * np.float32(np.cos(a)) + py * np.float32(np.sin(a))
        out = d if out is None else np.maximum(out, d)
    return size / 2 - out


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z, front, depth = m["x"], m["y"], m["z"], m["front"], m["depth"]
    if f.discontinuity:
        m["hit"] = m["puff"] = 9.0
        m["pile"] = 0.0
    alive = min(1.0, 3 * f.energy)
    busy = float(np.clip(max(s.storm, 1.3 * s.drive - 0.2), 0, 1))
    fight = s.storm > 0.4
    dead = s.since < 32
    scene = 0 if dead else 1 + (s.scene + 1) % 2 if fight else 3  # sawdust, ghost, sails, or the quarrel
    narrow = 0.35 + 0.65 * np.clip(s.togo / 12, 0, 1)
    paint = {name: np.zeros(len(x), np.float32) for name in PAINTS}

    def add(name, amount, much=1.0):
        paint[name] += amount * np.float32(much)

    # --- what each sound does
    m["hit"] += beats
    m["puff"] += beats
    if h.note:
        m["jab"][m["next"]] = 1.0
        m["next"] = 1 - m["next"]
        m["hit"] = 0.0
    m["jab"] *= np.exp(-beats / 0.55)
    if ear.beat:
        m["beat"] += 1
        if busy > 0.3:
            step = 2 if scene in (0, 2) else 1
            m["goal"] += np.array([-1.0, 1.0]) * np.pi / 12 * step
    if ear.snap:
        m["puff"], m["where"] = 0.0, -0.75 if m["beat"] % 4 < 2 else 0.75
    quick = 1 - np.exp(-beats / 0.13)
    m["turn"] += (m["goal"] - m["turn"]) * quick
    m["limp"] += ((1 - busy) - m["limp"]) * (1 - np.exp(-beats / 1.5))
    m["sway"] += beats / 8
    m["pour"] += beats * (0.55 + 0.5 * busy)
    m["march"] += beats * (0.12 + 0.13 * busy)
    m["nose"] += beats
    pile = min(1.0, s.since / 24) if dead else 0.0
    m["pile"] += (pile - m["pile"]) * (1 - np.exp(-beats / 1.0))

    # --- the two dolls
    limp = m["limp"]
    lean = 0.38 * limp * np.sin(2 * np.pi * m["sway"])
    drop_by = 0.30 * limp
    thump = ear.thump * busy
    size = [1.15 + 0.22 * m["jab"][0] + 0.12 * thump, 1.15 + 0.22 * m["jab"][1] + 0.12 * thump]
    spot = [-0.80 + 0.62 * m["jab"][0], 0.80 - 0.62 * m["jab"][1]]
    high = [-0.25 - drop_by, -0.25 - drop_by]
    roll = [m["turn"][0] * busy + lean, m["turn"][1] * busy - lean * 0.8]
    shown = [1.0, 1.0]
    if scene == 0:  # the white one takes the stage. The red one topples off it.
        swell = min(1.0, s.since / 2)
        spot[0], high[0], size[0] = -0.8 + 0.7 * swell, -0.1, 1.15 + 0.30 * swell + 0.18 * thump
        spot[1], high[1] = 0.8 + 0.25 * s.since, -0.25 - 0.10 * s.since**2
        roll[1] = -0.5 * s.since
        shown[1] = float(s.since < 5)
    elif scene == 1:  # white hunts about below while the ghost sits up on the roof
        spot[0] = 0.75 * np.sin(np.pi * (m["beat"] // 2) / 2 + 0.8) + 0.3 * m["jab"][0]
        high[0], size[0], shown[1] = -0.75, 1.1 + 0.25 * thump, 0.0
    elif scene == 2:  # sails, turning against each other
        spot, high = [-0.55 + 0.3 * m["jab"][0], 0.55 - 0.3 * m["jab"][1]], [0.25, -0.25]
        size = [1.2 + 0.2 * thump, 1.2 + 0.2 * thump]
    power = [(0.42 + 0.35 * busy + 0.55 * m["jab"][i]) * shown[i] for i in (0, 1)]
    inside = [np.clip(triangle(x, y, spot[i], high[i], size[i], roll[i]) * 16, 0, 1) for i in (0, 1)]
    both = inside[0] * inside[1] * min(shown)

    # --- the fairground round them
    if busy > 0.05:
        # Bunting: pointed flags marching along the top and foot of the frame, pushed by the bass
        flags = (np.floor(m["side"] * 2.5 + 40 - 4 * m["march"]) % 3)
        point = np.abs((m["side"] * 2.5 - 4 * m["march"]) % 1.0 - 0.5) * 2
        hung = (1 - np.abs(y)) < 0.36 * (1 - point)
        amount = hung * depth * (np.float32(0.22 + 0.55 * ear.rumble))
        add("sawdust", amount * (flags == 0), busy * narrow)
        add("blood", amount * (flags == 1), busy * narrow)
    # A puff of straw where the snare lands, on a front post
    if m["puff"] < 1.6 and busy > 0.2:
        far = np.hypot(np.abs(x - m["where"] * 1.3), y - 0.2)
        shell = np.clip(1.5 - np.abs(far - 0.15 - 0.75 * m["puff"]) * 7, 0, 1)
        add("sawdust", shell * front, 1.1 * np.exp(-m["puff"] / 0.6) * busy)
    # Sawdust: it runs out of the red one's top corner, down the front post, and heaps up
    if dead:
        stream = (1.1 * y + m["pour"] + 0.35 * m["lane"]) % 0.42 < 0.24
        run = stream * (x > 0.62) * front * (y < 1.3 - 0.04 * max(0.0, s.since - 24) * 8)
        add("sawdust", run * (0.55 + 0.45 * m["grain"]), 0.95)
        heap = -1.05 + m["pile"] * (0.75 - 0.45 * np.abs(x - 0.8))
        add("sawdust", np.clip((heap - y) * 10, 0, 1) * (0.35 + 0.65 * m["grain"]) * depth, 0.75 + 0.35 * ear.thump)
    elif limp > 0.1:  # a few stray grains in the quiet
        stray = ((0.8 * y + 0.4 * m["pour"] + m["lane"]) % 1.0 < 0.07) * (m["lane"] < 0.5)
        add("sawdust", stray * (0.3 + 0.7 * front), 0.75 * limp * alive * narrow)
    if s.since < 0.8:  # the blow: a red slash down the middle of the frame
        slash = np.clip(1.5 - np.abs(x + 0.8 * y - 2.4 + 5 * s.since) * 5, 0, 1)
        add("blood", slash * front, 1.4)

    rgb += np.stack([paint[k] for k in PAINTS], 1) @ np.stack([c[k] for k in PAINTS])
    rgb *= (1 - 0.5 * h.shine * (0.4 + 0.6 * (1 - busy))) * s.light

    # --- the hero last: the dolls stand in front of everything
    stage = alive * narrow * s.hero_light
    cover = 1 - np.clip(inside[0] * shown[0] + inside[1] * shown[1], 0, 1) * front
    rgb *= cover[:, None]
    for i, name in enumerate(("white", "blood")):
        if shown[i]:
            rgb += c[name] * (inside[i] * (1 - both) * depth * power[i] * stage)[:, None]
    if shown[1]:  # stuck in each other
        clash = both * m["checker"] * front
        rgb += c["sawdust"] * (clash * stage * (0.5 + 0.9 * np.exp(-m["hit"] / 0.5)))[:, None]
    if scene == 1:  # the ghost: a pale shape on the roof, and four fingers waggling from its nose
        seat = 0.55 * np.sin(np.pi * m["nose"] / 16)
        hop = 0.10 * abs(np.sin(np.pi * m["nose"] / 2))
        body = np.clip(triangle(x, y, seat, 0.95 + hop, 0.75 + 0.15 * m["jab"].max(), 0.25 * np.sin(np.pi * m["nose"] / 2)) * 14, 0, 1)
        angle = np.arctan2(y - 1.0, x - seat) + 0.30 * np.sin(np.pi * m["nose"])
        fingers = (np.abs((angle * 3.2) % 1.0 - 0.5) < 0.17) * (y > -0.35) * front
        rgb += c["ghost"] * ((body * depth * 1.3 + fingers * (0.45 + 0.75 * m["jab"].max())) * (1 - 0.7 * inside[0]) * stage)[:, None]
        rgb += c["white"] * (body * front * 0.35 * ear.crack * stage)[:, None]
