"""Running with the bulls at night, for a track called Run. Violet humped backs with ice-white horns
gallop across the front, legs chopping along the floor, and one scarlet scarf stays just ahead of
them. The kick throws up dust from the ground, the snare tosses the horns and the bass makes the
beasts swell and burn magenta. Every so often one turns to face you: horns up both front posts,
nostrils flaring on the floor, its charge rushing from the back of the cube to the front. When the
drums go there's only the runner, dust and horns in the dark. Before a drop a gate shuts to one red
slit. The drop bursts it from the middle and the herd pours out both ways at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Run", "artist": "Culprate & Ghostek", "bpm": 135.0, "seconds": 202}
SWATCHES = {"hide": "#4a0fff", "heat": "#ff1fb4", "horn": "#d8f0ff", "scarf": "#ff0a14", "dust": "#5a2a9c"}
SIDE = 2.6


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    big = np.maximum(np.abs(x), np.abs(z))
    a, b = x / big, z / big
    # Metres round the cube from the left front post, going right along the front
    u = np.where(b >= np.abs(a), a + 1, np.where(a >= np.abs(b), 3 - b, np.where(-b >= np.abs(a), 5 - a, 7 + b))) * SIDE / 2
    fold = np.abs((u - SIDE / 2 + 2 * SIDE) % (4 * SIDE) - 2 * SIDE)  # metres either way from the middle of the front
    return {
        "hero": Hero("bass", 45, 240), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
        "u": u.astype(np.float32), "fold": fold.astype(np.float32),
        "front": np.clip((z - 0.85) * 8, 0, 1).astype(np.float32),
        "far": (0.55 + 0.45 * (z + 1.35) / 2.7).astype(np.float32),
        "grain": cube.rng.random(cube.n).astype(np.float32),
        "run": 0.0, "herd": 0.0, "toss": 0.0, "hoof": 0.0, "rush": 9.0, "pace": 0.3, "act": 0,
        "face": 0.0, "split": 0.0, "legs": 0.0, "stamp": 0,
    }


def cut(v, hard=14.0):
    """1 where v is above 0, with a hard side."""
    return np.clip(v * hard + 0.5, 0, 1)


def beasts(st, q, gap, swell, toss):
    """Backs, bright ridges and horns of a herd running towards growing q, noses ``gap`` metres apart."""
    s = (q - st["run"] + gap * 0.6) % gap - gap * 0.6  # metres ahead of the nearest nose
    y = st["y"] - 0.10 * np.sin(st["legs"] + 1.5 * s)
    top = -1.35 + (1.75 + 0.5 * swell) * np.exp(-np.square((s + 0.5) / 0.55)) + 0.25
    body = cut(top - y) * cut(-s) * cut(s + 1.45)
    ridge = body * cut(y - top + 0.34)
    legs = np.where(y < -0.95, cut(np.sin(7.5 * s + 2 * st["legs"]) + 0.35, 3), 1.0)
    line = 0.15 + (2.3 + 0.8 * toss) * (s + 0.12)
    horn = cut(0.36 + 0.3 * toss - np.abs(y - line)) * cut(s + 0.2) * cut(0.62 + 0.3 * toss - s)
    return body * legs, ridge, horn


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rush"], st["split"], st["face"] = 9.0, 0.0, 0.0
    heard = min(1.0, 2.5 * f.energy)
    drive = s.drive * heard
    if s.opened < 8 and not s.drops:
        drive *= 0.3
    st["herd"] += (drive - st["herd"]) * (1 - np.exp(-f.dt / 0.35))
    herd = st["herd"] = max(st["herd"], 0.9 * heard) if s.since < 16 else st["herd"]

    # The gate, the burst, then a new way to run every eight bars
    gate = s.togo < 6 and s.since > 8
    burst = s.drops > 0 and s.since < 32
    act = 2 if burst else 0 if herd < 0.35 else (0, 1, 2)[(s.scene + s.drops) % 3]
    for name, on in (("split", act == 2), ("face", act == 1)):
        st[name] += (on - st[name]) * (1 - np.exp(-f.dt / (0.03 if burst else 0.2)))
    if s.drop:
        st["run"] = 0.3

    want = (0.55 + 1.35 * herd + (0.7 * np.exp(-s.since / 8) if s.drops else 0)) * heard
    st["pace"] += (want - st["pace"]) * (1 - np.exp(-f.dt / 0.3))
    st["run"] = (st["run"] + (st["pace"] + 0.7 * ear.thump * herd) * beats) % (4 * SIDE)
    st["legs"] = (st["legs"] + np.pi * (0.5 + 0.5 * herd) * beats) % (2 * np.pi)
    if ear.snap:
        st["toss"] = 1.0
    st["toss"] *= float(np.exp(-beats / 0.45))
    if ear.kick:
        st["hoof"] = 1.0
        st["stamp"] += 1
        if st["rush"] > 0.7:
            st["rush"] = 0.0
    st["hoof"] *= float(np.exp(-beats / 0.5))
    st["rush"] += beats / 1.1
    swell = h.level * herd
    toss = st["toss"] * (0.4 + 0.6 * herd)
    y, front = st["y"], st["front"]
    hide = c["hide"] * (1 - 0.65 * swell) + c["heat"] * 0.75 * swell

    # Dust: low streaks blown back off the ground, thrown up the posts by the kick
    q = st["u"] * (1 - st["split"]) + st["fold"] * st["split"] if 0.01 < st["split"] < 0.99 else st["fold"] if st["split"] > 0.5 else st["u"]
    tall = -1.1 + 0.95 * st["hoof"] * (0.35 + 0.65 * herd)
    streak = np.sin(2.6 * (q - 0.6 * st["run"])) + 0.6 * np.sin(5.2 * q - 1.1 * st["run"] + 2) + 0.9 * st["grain"]
    dust = cut(tall - y + 0.12 * streak, 6) * cut(streak - 0.35, 2) * (0.30 + 0.45 * st["hoof"]) * heard
    rgb += dust[:, None] * c["dust"]

    if st["face"] < 0.98 and not gate:
        body, ridge, horn = beasts(st, q, SIDE if st["split"] < 0.5 else 1.75, swell, toss)
        show = 1 - st["face"]
        loose = 1 + (0.9 * np.exp(-s.since / 24) if burst else 0)  # fresh out of the gate they burn brightest
        bulk = ((0.10 + 0.55 * herd) * show * loose) * st["far"]
        rgb *= 1 - (np.maximum(body, horn) * show)[:, None]
        rgb += (body * (1 - horn) * bulk)[:, None] * hide * 0.75
        rgb += (ridge * (1 - horn) * bulk * (0.6 + 0.4 * swell))[:, None] * (hide * 0.5 + c["heat"] * 0.6)
        white = horn * show * ((0.5 + 0.3 * herd + 0.35 * toss) * loose) * st["far"]
        rgb += white[:, None] * c["horn"] * s.hero_light
        if st["split"] < 0.5:  # the runner, always just ahead
            ahead = (st["u"] - st["run"] - 1.05 - 0.12 * np.sin(st["legs"]) + SIDE) % (2 * SIDE) - SIDE
            tail = cut(0.10 - np.abs(ahead)) + 0.75 * cut(-ahead) * cut(ahead + 0.5) * cut(0.16 - np.abs(y - 0.75 - 0.2 * np.sin(5 * ahead + st["legs"])))
            tail = np.minimum(tail, 1) * show
            rgb *= 1 - tail[:, None]
            rgb += tail[:, None] * c["scarf"] * heard
        else:  # where the gate was, still swinging
            post = cut(0.10 + 0.22 * st["hoof"] - st["fold"]) * st["split"] * (0.35 + 0.65 * st["hoof"])
            rgb += post[:, None] * c["scarf"]

    if st["face"] > 0.02 and not gate:
        show = st["face"]
        lift = 0.22 * np.sin(st["legs"] * 0.5) + 0.45 * toss
        tip = np.clip((y + 0.5 - lift) / 1.8, 0, 1)
        horn = cut(y + 0.45 - lift) * cut(np.abs(st["x"]) - 0.72 + 0.25 * swell) * front
        nose = cut(0.24 + 0.30 * swell - np.abs(np.abs(st["x"]) - 0.62)) * cut(-0.9 - y) * front
        # The charge: a wall of hide coming at you, quicker as it nears
        near = -1.4 + 2.9 * min(st["rush"], 1.0) ** 1.6
        wall = cut(near - st["z"]) * cut(st["z"] - near + 0.75) * (st["rush"] < 1.15)
        brow = cut(0.5 * swell + 0.22 - np.abs(st["x"])) * cut(y - 0.9) * front
        rgb += (wall * show * (1 - front * 0.6) * (0.25 + 0.6 * herd))[:, None] * hide
        rgb += (brow * show * 0.8)[:, None] * c["heat"]
        rgb *= 1 - (np.maximum(horn, nose) * show)[:, None]
        rgb += (horn * show * (0.45 + 0.55 * tip) * (0.7 + 0.3 * toss))[:, None] * c["horn"]
        rgb += (nose * show * (0.45 + 0.55 * swell))[:, None] * (c["scarf"] * 0.8 + c["heat"] * 0.3)

    rgb *= s.light
    if gate:  # shut: one slit left, trembling
        open_ = 0.06 + 0.10 * np.clip(s.togo / 6, 0, 1) + 0.05 * ear.thump
        slit = cut(open_ - np.abs(st["x"])) * front
        rgb *= 0.35
        rgb += (slit * (0.35 + 0.5 * ear.thump) * max(s.hero_light, 0.3))[:, None] * c["scarf"]
