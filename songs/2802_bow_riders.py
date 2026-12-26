"""Dolphins getting a free ride off a ship. Three long slick bodies hang in the front of the frame, silver
backs outside and coral bellies inside, in a square of four places. On each snare the one beside the empty
place darts into it, so they're always trading places. White wake peels off the bow along the waterline.

At the drop the ship goes full ahead and they leave the water together: up one front post, slowly over
the roof, down the other and under, with rings of spray where they break the surface. The pod's shadow
does the same the other way round behind them. Every other eight bars, and first of all at
the second drop, two pairs leap from opposite sides and cross above the crowd. The singer rolls them over: belly out, back in.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Feel Good", "artist": "Maduk", "bpm": 175, "seconds": 250}
SWATCHES = {"back": "#4f98ff", "belly": "#ff5030", "foam": "#eafcff", "aqua": "#30d6d0", "sea": "#0050a0"}

HALF = 0.25  # half a body, in edges


def _wrap(d):
    return (d + 2) % 4 - 2


def setup(cube):
    p = Place(cube)
    x, y = p.x, p.y
    post = np.abs(x) > np.abs(y)
    # Once round a face: 0-1 up the left post, 1-2 over the top, 2-3 down the right, 3-4 back underneath
    u = np.where(post, np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2), np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2))
    rim = np.maximum(np.abs(x), np.abs(y))
    front, rear = np.flatnonzero(p.z > 0.8), np.flatnonzero(p.z < -0.8)
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": p, "u": u.astype(np.float32),
            "outer": rim > (rim[front].min() + rim[front].max()) / 2, "faces": (front, rear), "side": np.abs(p.z) < 0.8,
            "corner": [np.hypot(x - sx, y + 0.75).astype(np.float32) for sx in (-1, 1)],
            "pos": np.array([0.5, 1.5, 2.5, 1.5]), "slot": np.array([0, 1, 2]), "empty": 3, "leap": False,
            "run": 0.0, "wake": 0.0, "swell": 0.0, "roll": 0.0, "rest": 0.0, "spray": np.full(2, 9.0), "stretch": 0.0}


def render(f, rgb):
    st, p, c, h = f.state, f.state["at"], f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, u = s.ear, st["u"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["leap"], st["spray"][:] = False, 9.0
    ease = lambda t: 1 - np.exp(-beats / t)
    power = max(s.storm, s.drive if s.drops else 0.45 * s.drive)
    if s.drop or power > 0.62 and not st["leap"]:
        st["leap"], st["run"] = True, 0.02
    elif power < 0.42:
        st["leap"] = False
    leap, pairs = st["leap"], s.scene % 2 == (0 if s.drops >= 2 else 1)
    st["roll"] += ((h.level > 0.62) - st["roll"]) * ease(0.18)
    st["rest"] += beats
    st["spray"] += beats

    # Where the dolphins are
    old = st["pos"].copy()
    if leap:
        st["run"] += beats / 8
        gone = st["run"] - np.array([0.0, 0.115, 0.0, 0.115] if pairs else [0.0, 0.10, 0.20, 0.0])
        way = np.array([1, 1, -1, -1] if pairs else [1, 1, 1, 1])
        fly = 4 * gone - 0.4 * np.sin(6.2832 * (gone - 0.375))  # hangs over the roof, hurries below
        goal = np.where(way > 0, fly, 3 - fly)
        st["pos"] = (old + _wrap(goal - old) * ease(0.15)) % 4
        wet = [(-1, 0.12), (1, 2.88)]
        for k, (_, line) in enumerate(wet):
            a, b = _wrap(old - line), _wrap(st["pos"] - line)
            if ((a * b < 0) & (np.abs(a - b) < 0.8)).any():
                st["spray"][k] = 0.0
    else:
        if (ear.snap and s.drive > 0.3 or h.note) and st["rest"] > (0.9 if s.drive > 0.3 else 3.5):
            # The one behind the gap darts in, or the one ahead turns back
            near = np.flatnonzero((st["slot"] - st["empty"]) % 4 == (3 if s.scene % 2 == 0 else 1))
            k = int(near[0])
            st["slot"][k], st["empty"] = st["empty"], int(st["slot"][k])
            st["rest"] = 0.0
        goal = st["slot"] + 0.5 + 0.05 * np.sin(st["swell"] * 1.3 + np.arange(3) * 2)
        st["pos"][:3] = (old[:3] + _wrap(goal - old[:3]) * ease(0.32)) % 4
        st["pos"][3] = st["pos"][1]

    # Water: a rolling surface on the four posts, and wake thrown out from the stem along the bottom
    st["swell"] += beats * (0.35 + 0.5 * power)
    st["wake"] += beats * (0.12 + 0.75 * power) + 0.12 * ear.kick * power
    sea = -0.62 + 0.10 * np.sin(p.x * 2.2 + p.z * 1.4 - st["swell"]) + 0.22 * ear.rumble * power
    d = p.y - sea
    rgb += ((d < 0) * (0.12 + 0.22 * ear.rumble))[:, None] * c["sea"]
    rgb += ((np.abs(d) < 0.07) * (0.45 + 0.4 * ear.thump * power))[:, None] * c["aqua"]
    out = np.abs(p.x) * 1.4 + (1 - p.z) * 0.7
    foam = ((out - st["wake"]) % 1 < 0.16 + 0.16 * power) & (p.y < -0.75)
    rgb += (foam * (0.30 + 0.35 * power + 0.35 * ear.thump * power))[:, None] * c["foam"]
    # Bubbles stream back along the sides
    drops = ((p.z * 1.1 + p.lane * 7 + st["wake"] * 1.3) % 1 < 0.10) & st["side"] & (p.y > -0.7)
    rgb += (drops * (0.35 + 0.5 * max(ear.air, ear.crack) * power))[:, None] * c["aqua"]
    # The bow itself: two white cheeks on the top rails, opening with each kick
    cheek = np.abs(np.abs(p.x) - 0.16 - 0.30 * power * ear.thump - 0.35 * (1 - p.z)) < 0.07
    rgb += (cheek & (p.y > 0.8))[:, None] * c["foam"] * (0.35 + 0.5 * power)
    # Spray rings where they go in and come out
    for k in range(2):
        t = st["spray"][k]
        if t < 2.2:
            ring = np.abs(st["corner"][k] - 0.15 - 0.6 * t) < 0.10
            rgb += (ring * (1 - t / 2.2) * 0.9)[:, None] * c["foam"]
    rgb *= s.light

    # The hero: the bodies cover whatever is behind them
    roll = st["roll"]
    skin = np.where(st["outer"][:, None], c["back"] * (1 - roll) + c["belly"] * roll, c["belly"] * (1 - roll) + c["back"] * roll)
    glow = 0.70 + 0.30 * max(h.level, ear.crack * power)
    count = 4 if leap and pairs else 3
    for face, idx in enumerate(st["faces"]):
        if face and not leap:
            break
        here = u[idx] if face == 0 else (3 - u[idx]) % 4  # behind, the same leap runs the other way
        for k in range(count):
            gap = np.abs(_wrap(here - st["pos"][k]))
            half = HALF * (0.8 if count == 4 else 1.0)
            body = (gap < half * 0.72) | (gap < half) & st["outer"][idx]
            part = idx[body]
            rgb[part] = skin[part] * (glow if face == 0 else 0.45 * glow) * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)
