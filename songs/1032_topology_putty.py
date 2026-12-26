"""A topologist's putty. One fat plum lump leans on the front of the cube, and all that matters is how many
holes it has. In the intro it's a slumped doughnut whose single hole wanders off round the frame. Kicks
squash it, the beat throws its belly from side to side, and brass bands roll across its skin and down the
hole. The drop pokes a second hole right through it, pop, and it dances as a pretzel with the holes
hopping on the snare. Later it grows a handle and is a coffee mug, then a pretzel with three holes. The
tune leaves pink thumbprints in it. When the beat goes it sags to the floor."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Chubby Putty feat. Beats Antique (Original Mix)", "artist": "Opiuo", "bpm": 100.0, "seconds": 321}
SWATCHES = {"plum": "#8a0fae", "shade": "#2a0440", "brass": "#e6c62e", "shine": "#fff3b8", "thumb": "#ff4f8c"}


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "x": p[:, 0], "y": p[:, 1], "z": p[:, 2],
            "roll": 0.0, "time": 0.0, "squash": 0.0, "lean": 0.0, "side": 1.0, "tall": 0.4, "rng": cube.rng,
            "holes": np.array([0.5, 2.5, 3.6]), "goal": np.array([0.5, 2.5, 3.6]), "size": np.zeros(3),
            "speed": np.zeros(3), "rim": np.zeros(3), "mug": 0.0, "prints": [], "bulge": 0.0, "rested": 0.0, "since": 0.0, "awake": False}


def round_front(u):
    """A place on the front square: 0-1 along the top, 1-2 down the right, 2-3 back along the floor, 3-4 up."""
    u = u % 4
    k, a = int(u), 2 * (u % 1) - 1
    return ((a, 1), (1, -a), (-a, -1), (-1, a))[k]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["prints"], st["size"][:], st["speed"][:] = [], 0, 0
    alive = min(1.0, 3 * f.energy)
    go = s.drive > 0.4

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- which shape it is: a new one every eight bars once the drop has landed
    # Mixed in halfway, or back from a rest, a steady beat does the same as the drop.
    pop = s.drop or s.drive > 0.6 and (s.opened >= 24 and not st["awake"] or st["rested"] > 8 and s.calm == 0)
    st["rested"] = max(st["rested"], s.calm) if s.drive < 0.6 else 0.0
    if f.discontinuity:
        st["awake"] = False
    if pop:
        st["awake"], st["since"] = True, 0.0
    st["since"] += beats
    part = int(st["since"] // 32) % 4 if st["awake"] and s.calm < 6 else -1
    mug = part == 2
    many = {-1: 1, 0: 2, 1: 1, 2: 0, 3: 3}[part]
    ease("mug", float(mug), 0.7)
    st["time"] += beats
    st["roll"] += beats * (0.25 + 0.45 * s.drive + 0.5 * ear.rumble * s.drive)
    st["squash"] = 1.0 if ear.beat and go else st["squash"] * np.exp(-beats / 0.35)
    if ear.beat and go:
        st["side"] = -st["side"]
    ease("lean", st["side"] * 0.42 * s.drive * (1 - st["mug"]), 0.16)
    ease("bulge", ear.rumble * s.drive, 0.15)
    nearly = float(np.clip(s.togo / 8, 0, 1)) if s.togo < 8 else 1.0   # it shrinks from the finger before a drop
    # the opening act stays slumped until the drop
    ease("tall", (0.42 if part < 0 else 1.0) * (0.35 + 0.65 * nearly), 0.12 if st["since"] < 2 else 1.2)

    # --- the holes: they pop open like bubble gum and hop on the snare
    hop = ear.snap and go
    if hop:
        st["goal"] += np.array([0.75, -0.75, 0.5])
        st["rim"][:] = 1.0
    elif not go:
        st["goal"] += beats * 0.09
    st["holes"] += (st["goal"] - st["holes"]) * (1 - np.exp(-beats / 0.18))
    st["rim"] *= np.exp(-beats / 0.4)
    if pop:
        st["size"][1], st["speed"][1], st["rim"][1] = 0.0, 7.0, 1.0
        st["holes"][1] = st["goal"][1] = 0.5
        st["holes"][0] = st["goal"][0] = 2.5
    step = min(beats, 0.1)
    want = np.array([0.50 if i < many else 0.0 for i in range(3)])
    st["speed"] += ((want - st["size"]) * 60 - st["speed"] * 7) * step
    st["size"] = np.clip(st["size"] + st["speed"] * step, 0, 0.9)

    # --- the lump, below zero inside
    m, sq, t = st["mug"], st["squash"], st["time"]
    lumps = 0.10 * np.sin(3.1 * x + 1.3 * t + 2 * y) + 0.10 * np.sin(2.7 * y - 1.7 * t + 2.2 * z)
    tall = st["tall"] * (1 - 0.24 * sq) + 0.14 * st["bulge"]
    wide = (1.22 + 0.22 * sq) * (1 - m) + (0.98 + 0.08 * sq) * m
    deep = 0.95 + 0.55 * sq + 0.3 * st["bulge"]
    mid = st["lean"] - 0.48 * m
    top = -1.25 + 2.55 * tall                            # it sits on the floor and grows upwards
    high = max(0.3, (top + 1.25) / 2)
    a, b, d = (x - mid) / wide, (y - (top - high)) / high, (z - 1.0) / deep
    skin = np.sqrt(np.sqrt(a**4 + b**4 + d**4)) - 1 + lumps * (0.7 + 0.6 * st["bulge"])

    bore, rims = np.full(len(x), 9.0, np.float32), np.zeros(len(x), np.float32)
    for i in range(3):
        if st["size"][i] > 0.03:
            u, v = round_front(st["holes"][i])
            gap = np.sqrt((x - u) ** 2 + (y - v * 0.95) ** 2) - st["size"][i] * (1 + 0.12 * sq)
            bore = np.minimum(bore, gap)
            rims = np.maximum(rims, np.clip(1.7 - np.abs(gap - 0.07) * 14, 0, 1) * (0.7 + 0.5 * st["rim"][i]))
    if m > 0.02:                                         # the handle, on the right-hand post
        ring = np.abs(np.hypot(x - 0.62, y + 0.05) - 0.68 - 0.08 * sq) - 0.20 * m
        skin = np.minimum(skin, np.maximum(ring, 0.3 - z))
        bore = np.minimum(bore, 0.8 + np.hypot(x + 0.9, y - 0.9))
    if many == 0 or st["size"].max() < 0.03:
        bore = np.minimum(bore, np.hypot(x + 0.5, y - 0.9))
    body = np.clip(0.5 - skin * 14, 0, 1) * np.clip(bore * 14, 0, 1)

    # --- its belly rolls: hard bands of plum, brass and nothing, all running down the nearest hole
    band = (bore * 0.95 + 0.25 * z + st["roll"]) % 1.0
    plum = np.clip(np.minimum(band, 0.52 - band) * 18, 0, 1)
    brass = np.clip(np.minimum(band - 0.60, 0.80 - band) * 18, 0, 1)
    glow = alive * (0.45 + 0.55 * s.drive)
    rgb += c["plum"] * (body * plum * glow * (0.75 + 0.3 * sq))[:, None]
    rgb += c["shade"] * (body * glow * 0.5)[:, None]
    rgb += c["brass"] * (body * brass * glow * (0.8 + 0.3 * sq))[:, None]
    # a wet edge all round it, so the outline reads from far away
    edge = np.clip(1.4 - np.abs(skin + 0.05) * 16, 0, 1) * np.clip(bore * 14, 0, 1)
    rgb += c["brass"] * (edge * glow * 0.7)[:, None]
    rgb += c["shine"] * (rims * np.clip(0.8 - skin * 5, 0, 1) * (z > -0.3) * glow)[:, None]
    rgb *= s.light

    # --- thumbprints: high notes up the posts, low ones along the floor
    if h.note:
        turn = len(st["prints"]) % 2 * 2 - 1 if st["prints"] else 1
        side = -st["prints"][-1][1] if st["prints"] else turn
        st["prints"] = st["prints"][-3:] + [[0.0, side, float(np.clip(h.pitch, 0, 1))]]
    for one in st["prints"]:
        one[0] += beats
        fade = np.exp(-one[0] / 0.45)
        if fade > 0.04:
            gap = np.sqrt((x - 0.95 * one[1]) ** 2 + (y - (1.9 * one[2] - 0.95)) ** 2 + 0.5 * (z - 1) ** 2)
            size = 0.34 * min(1.0, 0.5 + 3 * one[0])
            dab = np.clip((size - gap) * 14, 0, 1)
            rgb *= (1 - 0.8 * dab * fade)[:, None]
            rgb += c["thumb"] * (dab * fade * alive * s.hero_light * 1.1)[:, None]
