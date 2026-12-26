"""A nautilus shell cut in half, its open side to the crowd. Pearl chambers swell out of one corner
of the front face and run round it, each a third bigger than the last, sealed by thin coral walls.
Every kick grows the shell by one chamber, every snare throws the coral walls open, and the bass is
seawater standing in the chambers behind. In the intro the shell is only a few small rooms in the
corner; in a breakdown one lit room drifts outward in the dark. The drop floods the whole spiral
deep blue from the corner, then the animal jets off backwards: the chambers rush back into the
corner while bars of blue water shoot down the depth rails. The next drop shows both halves of the
shell, two spirals leaving one corner and shutting at the opposite one, and the shell rolls a
quarter turn every eight bars.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Nautilus", "artist": "The Upbeats;Shapeshifter", "bpm": 174, "seconds": 211}
SWATCHES = {"pearl": "#ffe9d6", "rose": "#ff9fb4", "coral": "#ff3a1c", "sea": "#0530ff", "foam": "#4fd8ff"}

GROW = np.log(1.36)  # each chamber is this much bigger than the one before
SEED = 0.05


def setup(cube):
    p = Place(cube)
    # How far round the front face, evenly along the edges, from the lower right corner upward
    a = np.arctan2(p.y, p.x) / (np.pi / 2) + 0.5
    side = np.floor(a)
    ang = (side + (np.tan((a - side - 0.5) * np.pi / 2) + 1) / 2) / 4 % 1.0
    front, back = p.z > 0.70, p.z < -0.70
    return {
        "hero": Hero("bass"), "score": Score(), "ang": ang.astype(np.float32),
        "front": front.astype(np.float32), "back": back.astype(np.float32),
        "rail": (~front & ~back).astype(np.float32), "deep": ((1 - p.z) / 2).astype(np.float32),
        "nacre": (0.5 + 0.5 * np.sin(9 * p.x + 7 * p.y)).astype(np.float32)[:, None],
        "phase": 0.0, "goal": 0.0, "roll": 0.0, "grown": 0.2, "wall": 0.0, "kick": 0.0, "lustre": 0.0,
        "jets": [], "scene": 0, "turns": 0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["jets"].clear()
        st["goal"] = st["phase"] = 0.0
    busy = float(np.clip(1.4 * s.drive - 0.2, 0, 1))
    alive = min(1.0, 4 * f.energy)

    # --- the shell grows, or jets backwards ---
    if s.scene != st["scene"]:
        st["scene"] = s.scene
        if s.scene and busy > 0.5:
            st["turns"] += 1
    if s.drop:
        st["turns"] += 1
        st["jets"].clear()
    back_off = s.since < 32 or s.storm > 0.6 and s.scene % 2 == 0
    way = -1 if back_off and s.drops else 1
    if ear.kick:
        st["goal"] += way * (1.5 if s.storm > 0.6 else 1.0)
        st["kick"] = 1.0
        if busy > 0.3:
            st["jets"] = st["jets"][-3:] + [0.0]
    st["goal"] += way * beats * (0.35 + 0.35 * busy)
    st["phase"] += (st["goal"] - st["phase"]) * (1 - np.exp(-dt / 0.07))
    if ear.snap:
        st["wall"] = 1.0
    if h.note:
        st["lustre"] = 1.0
    st["kick"] *= np.exp(-beats / 0.45)
    st["wall"] *= np.exp(-beats / 0.55)
    st["lustre"] *= np.exp(-beats / 0.5)
    st["roll"] += (st["turns"] / 4 - st["roll"]) * (1 - np.exp(-beats / 0.35))
    size = 1.0 if s.drops or s.opened > 64 else 0.22 + 0.78 * min(1.0, s.opened / 64)
    st["grown"] += (size - st["grown"]) * (1 - np.exp(-beats / 1.0))

    u = (st["ang"] - st["roll"]) % 1.0
    if s.drops and s.drops % 2 == 0:  # both halves of the cut shell
        u = np.abs((u + 0.5) % 1.0 - 0.5) * 2
    room = np.log((u + SEED) / SEED) / GROW - st["phase"]
    number = np.floor(room)
    part = room - number
    gap = np.minimum(part, 1 - part) * (u + SEED) * GROW  # to the nearest wall, in turns
    kind = number.astype(int) % 3
    shell = (u < st["grown"]).astype(np.float32)

    # --- rooms: one pearl, one full of water, one empty ---
    pearl = c["pearl"] + (c["rose"] - c["pearl"]) * (0.75 * st["nacre"])
    one = kind == 0
    if busy < 0.4:  # one room only, far apart, when the drums are away
        one = number.astype(int) % 6 == 0
    lit = one * shell * alive
    glow = 0.42 + 0.3 * busy * st["kick"] + (1 - busy) * 0.4 * h.level
    rgb += (lit * (st["front"] * glow + st["back"] * (0.05 + 0.4 * busy * st["kick"])))[:, None] * pearl

    water = (kind == 1) * shell * alive
    sea = c["sea"] + (c["foam"] - c["sea"]) * float(np.clip(0.75 * h.pitch * h.level + 0.25 * st["lustre"], 0, 1))
    deep = busy * (0.15 + 0.85 * h.level) + 0.25 * (1 - busy) * h.level
    water = water * (st["front"] + 0.30 * st["back"]) * deep

    # --- water shot down the depth rails ---
    for i in range(len(st["jets"])):
        st["jets"][i] += beats / 1.3
    st["jets"] = [j for j in st["jets"] if j < 1.5]
    jet = np.zeros_like(u)
    for j in st["jets"]:
        q = (j * 1.4 - st["deep"]) / 0.32
        jet = np.maximum(jet, ((q > 0) & (q < 1)) * (0.25 + 0.75 * (1 - q)))
    jet *= st["rail"] * busy * (0.55 + 0.45 * s.storm)
    rgb += jet[:, None] * (0.35 * c["foam"] + 0.65 * c["sea"])

    # --- the drop floods it from the corner outward, then it drains ---
    if s.since < 6:
        full = (u < s.since / 1.5) * float(np.clip((6 - s.since) / 3.5, 0, 1))
        edge = np.clip(1 - np.abs(u - s.since / 1.5) / 0.06, 0, 1) * (s.since < 2)
        keep = 1 - 0.75 * full * st["front"]
        rgb *= keep[:, None]
        water = np.maximum(water, full * (st["front"] + 0.4 * st["back"]))
        rgb += (edge * (st["front"] + 0.6 * st["back"]))[:, None] * c["foam"]
    rgb *= s.light
    rgb += (water * s.hero_light)[:, None] * sea

    # --- coral walls, over everything so the rooms stay apart ---
    thick = 0.007 + 0.026 * st["wall"] * (0.35 + 0.65 * busy)
    wall = np.clip(1.6 - 1.2 * gap / thick, 0, 1) * (u > 0.03) * shell
    bright = alive * (0.45 + 0.55 * st["wall"]) * s.light
    where = wall * (st["front"] + st["back"] * (0.12 + 0.6 * st["wall"] * busy))
    rgb *= (1 - wall * st["front"] * 0.9)[:, None]
    rgb += (where * bright)[:, None] * c["coral"]
    np.clip(rgb, 0, 1, out=rgb)
