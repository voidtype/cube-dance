"""The bubble man's biggest bubble. A huge trembling skin of pale gold is dragged through the front of the frame,
swelling and shrinking, with slow oily bands sliding over it, and two small white walkers stroll round inside it:
along the floor, up the wall, over the roof. Every kick is a step and makes the skin shiver.
The drop bursts it: a ring of dew falls down the frame and the walkers go on, on nothing, in a blue evening, each
step sending a ripple out through the air and little gold bubbles rising on the snare. The voice is what lights the
walkers up and makes them skip. The second drop is the morning after: the sky turns peach and two giant bubbles
roll round each other, brightest where they overlap.
"""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Walking On A Dream", "artist": "Empire Of The Sun", "bpm": 127, "seconds": 191}
SWATCHES = {"gold": "#ffc45a", "pearl": "#fff1cf", "mint": "#5ff0c0", "pink": "#ff7fae",
            "blue": "#1246ff", "sky": "#38b6ff", "peach": "#ff7a3c"}
SMALL = 6  # little bubbles


def setup(cube):
    at = Place(cube)
    x, y, z = (getattr(at, k).astype(np.float32) for k in "xyz")
    # How far round the front square each light is: bottom 0-1, right 1-2, top 2-3, left 3-4
    big = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-3)
    u, v = x / big, y / big
    lap = np.where(v <= -0.999, (u + 1) / 2, np.where(u >= 0.999, 1 + (v + 1) / 2,
                   np.where(v >= 0.999, 2 + (1 - u) / 2, 3 + (1 - v) / 2))).astype(np.float32)
    rng = cube.rng
    bx, bz = np.array([-1, 1, -0.35, 1, -1, 0.4], np.float32), np.array([1, 1, 1, -0.9, -0.9, 1], np.float32)
    # Only the lights a small bubble can ever touch, with how far they are from its path
    lanes = []
    for k in range(SMALL):
        side = np.square(x - bx[k]) + np.square(z - bz[k])
        idx = np.flatnonzero(side < 0.75 ** 2)
        lanes.append((idx, side[idx], y[idx]))
    ahead = np.flatnonzero(z > 0.55)
    return {
        "hero": Hero("voice", 330, 1100), "score": Score(), "lap": lap[ahead], "ahead": ahead, "lanes": lanes, "x": x, "y": y, "z": z,
        "xyz": np.stack((x, y, z), 1), "grain": rng.random(cube.n).astype(np.float32),
        "front": np.clip((z[ahead] - 0.55) * 6, 0, 1).astype(np.float32),
        "lean": (0.42 * x + 0.62 * y + 0.2 * z).astype(np.float32), "wob1": 5 * x + 3 * y, "wob2": 6 * y - 4 * z, "fore": np.clip(0.6 + 0.5 * z, 0.2, 1).astype(np.float32),
        # small bubbles keep to the posts and the front, where there's something to catch them
        "by": np.array([0.0, 0.45, 0.8, 0.2, 0.65, 0.3]), "br": np.array([0.34, 0.42, 0.3, 0.5, 0.45, 0.36], np.float32),
        "walk": 0.3, "goal": 0.3, "shiver": 0.0, "pop": 0.0, "slide": 0.0, "size": 1.0, "skip": 0.0, "blink": 0.0,
        "ripples": [], "drift": 0.0, "roll": 0.0, "print": [],
    }


def spot(lap):
    """Where on the front square that is."""
    side, a = int(lap) % 4, lap % 1.0
    return ((2 * a - 1, -1), (1, 2 * a - 1), (1 - 2 * a, 1), (-1, 1 - 2 * a))[side]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["ripples"].clear(), st["print"].clear()
        st["pop"] = 0.0
    alive = float(min(1.0, 3 * f.energy))
    storm, drive, shine, level = float(s.storm), float(s.drive), float(h.shine), float(h.level)
    x, y, z = st["x"], st["y"], st["z"]

    def ease(name, to, length):
        st[name] = float(st[name] + (to - st[name]) * (1 - math.exp(-beats / length)))

    # --- steps -------------------------------------------------------------------
    st["shiver"] *= math.exp(-beats / 0.9)
    st["blink"] *= math.exp(-beats / 0.5)
    st["skip"] *= math.exp(-beats / 0.6)
    morning = s.drops >= 2
    if ear.beat and drive > 0.3:
        st["goal"] += 0.32 if morning else 0.2
        st["shiver"] = 1.0
        px, py = spot(st["goal"])
        st["ripples"] = st["ripples"][-2:] + [[0.0, px, py]]
    elif drive <= 0.3:
        st["goal"] += 0.05 * beats  # a stroll when nothing keeps time
    if ear.snap and drive > 0.3:
        st["blink"] = 1.0
    ease("walk", st["goal"], 0.22)
    if h.note:
        st["skip"] = 1.0
        st["print"] = st["print"][-4:] + [[0.0, st["walk"] + 0.17]]

    popped = 1.0 if s.since < 4 else float(storm > 0.7)
    ease("pop", popped, 0.12 if popped > st["pop"] else 5.0)
    pop, whole = st["pop"], 1 - st["pop"]
    st["slide"] += beats * (0.09 + 0.10 * drive)
    st["drift"] += beats * (0.10 + 0.06 * morning)
    st["roll"] += beats * 0.075

    # --- the bubble ----------------------------------------------------------------
    if whole > 0.02:
        squeeze = min(1.0, 0.45 + s.togo / 14)
        ease("size", (1.36 + 0.14 * math.sin(TAU * st["roll"] * 0.8) + 0.10 * level) * squeeze, 1.0)
        a = TAU * st["roll"] * 0.5
        cx, cy = 0.28 * math.sin(a), 0.2 * math.cos(1.3 * a)
        far = np.sqrt(np.square(x - cx) + np.square(y - cy) + 0.45 * np.square(z - 0.8))
        wob = np.sin(st["wob1"] + TAU * st["slide"] * 2) + np.sin(st["wob2"] - TAU * st["slide"] * 3)
        film = st["size"] + (0.03 + 0.07 * st["shiver"]) * wob - far  # positive inside
        inner = np.clip(film * 16, 0, 1)
        skin = np.clip(1.4 - np.abs(film - 0.05) / 0.07, 0, 1)
        oil = (1.6 * film + 0.55 * y - 0.35 * x - st["slide"]) % 1.0
        gold = np.clip((0.33 - np.abs(oil - 0.35) * 2) * 9, 0, 1)
        thin = np.clip((0.15 - np.abs(oil - 0.72) * 2) * 9, 0, 1)
        mint = np.clip((0.12 - np.abs(oil - 0.88) * 2) * 9, 0, 1)
        glow = whole * alive * (0.24 + 0.30 * drive + 0.16 * st["shiver"] * drive) * st["fore"]
        inner *= glow
        rgb += c["gold"] * (inner * gold)[:, None]
        rgb += c["pink"] * (inner * thin * 0.9)[:, None]
        rgb += c["mint"] * (inner * mint * 0.8)[:, None]
        rgb += c["pearl"] * (skin * glow * (1.0 + 0.7 * st["blink"]))[:, None]

    # --- the evening, or the morning after -----------------------------------------------
    if pop > 0.02:
        lit = pop * alive * (0.45 + 0.55 * drive)
        low, high = (c["peach"], c["pink"]) if morning else (c["blue"], c["sky"])
        # long bands of evening, all leaning the way they walk
        band = np.sin(TAU * (st["lean"] - st["drift"]))
        air = np.clip((band - 0.55) * 8, 0, 1)
        rgb += low * (air * lit * (0.42 + 0.2 * st["shiver"]))[:, None]
        # each step rings outwards
        for one in st["ripples"]:
            one[0] += beats
            if one[0] < 2.6:
                gap = np.sqrt(np.square(x - one[1]) + np.square(y - one[2]) + np.square(z - 1)) - 0.95 * one[0]
                ring = np.clip(1.5 - np.abs(gap) / 0.12, 0, 1) * (1 - one[0] / 2.6)
                rgb += high * (ring * lit * 1.1)[:, None]
        if morning:  # two giants, brightest where they overlap
            a = TAU * st["roll"] * 1.7
            both = []
            for side in (1, -1):
                d = 1.12 + 0.06 * st["shiver"] - np.sqrt(np.square(x - side * 0.75 * math.cos(a)) + np.square(y - side * 0.75 * math.sin(a))
                                                      + 0.35 * np.square(z - 0.9))
                both.append(d)
                rgb += c["gold"] * (np.clip(1.5 - np.abs(d - 0.05) / 0.08, 0, 1) * lit * 0.95)[:, None]
            rgb += c["pearl"] * (np.clip(np.minimum(*both) * 16, 0, 1) * lit * (0.45 + 0.4 * st["blink"]))[:, None]
        else:  # little ones, going up
            st["by"] = (st["by"] + beats * np.array([0.05, 0.07, 0.06, 0.05, 0.08, 0.065])) % 1.0
            for k in range(SMALL):
                r = float(st["br"][k]) * (1 + 0.25 * st["blink"])
                idx, side, tall = st["lanes"][k]
                d = np.sqrt(side + np.square(tall - float(3.0 * st["by"][k] - 1.5))) - r
                rgb[idx] += c["gold"] * (np.clip(1.5 - np.abs(d + 0.05) / 0.07, 0, 1) * lit * (0.55 + 0.6 * st["blink"]))[:, None]
    if s.since < 5:  # the burst: a ring of dew comes down
        edge = 1.1 - 0.62 * float(s.since)
        drop = np.clip(1.5 - np.abs(y - edge) / 0.12, 0, 1)
        trail = np.clip((y - edge) * 9, 0, 1) * np.clip(1 - (y - edge) / 1.3, 0, 1) * (st["grain"] > 0.72)
        rgb += c["pearl"] * ((drop + 0.6 * trail) * alive * max(0.0, 1 - float(s.since) / 5))[:, None]

    rgb *= float(s.light) * (1 - 0.30 * shine)
    # --- the two walkers, last so they're always on top --------------------------------------
    lap, front, ahead = st["lap"], st["front"], st["ahead"]
    hero = alive * float(s.hero_light)
    st["print"] = [[a + beats, p] for a, p in st["print"] if a < 3]
    for age, p in st["print"]:  # a footprint for each word
        gap = np.abs((lap - p + 2) % 4 - 2)
        rgb[ahead] += (c["sky"] if pop > 0.5 else c["pink"]) * (np.clip((0.10 - gap) * 30, 0, 1) * front * hero * 0.8 * math.exp(-age))[:, None]
    stride = 0.30 + 0.05 * math.sin(math.pi * st["goal"] / 0.2)
    for k, lead in enumerate((0.0, stride)):
        size = 0.055 + 0.035 * st["skip"] + 0.02 * shine
        gap = np.abs((lap - st["walk"] - lead + 2) % 4 - 2)
        body = np.clip((size - gap) * 45, 0, 1) * front
        rgb[ahead] *= (1 - 0.9 * np.clip((size + 0.05 - gap) * 45, 0, 1) * front * hero)[:, None]  # dark air round each
        rgb[ahead] += body[:, None] * (np.ones(3, np.float32) if k else c["pearl"]) * (hero * (0.7 + 0.5 * shine))
