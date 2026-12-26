"""Raiding the boys' wardrobe for striped jumpers. One after another they're tugged down over the cube from the
middle of the roof rail, get stuck at the shoulders, wriggle left and right, then pop down to the floor. The stripes
have hard sides, no two jumpers share a width or colours, and one always covers another so they never line up.

Every kick yanks the knitting on by a stripe, the bass wriggles the two sides against each other and each snare
stretches a sleeve. Her voice is a pair of hot pink hands on the two front posts: each syllable grabs, high notes high.
The drop drags the whole pile off over one top front corner, inside out, the stripes pulled long and streaming into
that corner with white crackles of static. It swaps corners every eight bars, with a frantic changing-room scene in
between. The second drop is a fight over the jumpers: the two top front corners each pull their own half."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "À cause des garçons (Tepr Remix)", "artist": "Yelle", "bpm": 128.0, "seconds": 362}
SWATCHES = {"navy": "#1030d0", "cream": "#ffe2b0", "poppy": "#ff2008", "mint": "#18e890", "mustard": "#ffa000",
            "hand": "#ff1478", "static": "#ffffff"}
#          two stripes            repeat, how much of it is wool, start
JUMPERS = (("navy", "cream", 0.80, 0.46, 0.0), ("poppy", "cream", 1.10, 0.42, 0.3),
           ("mint", "navy", 0.66, 0.48, 0.6), ("mustard", "poppy", 1.36, 0.40, 0.1))
PILE = ("poppy", "mint", "navy", "mustard")


def setup(cube):
    g = Place(cube)
    rail = 1 - np.minimum(np.abs(g.x), np.abs(g.z))          # 0 at a post, 1 in the middle of a rail
    drape = g.y + np.sign(g.y) * rail                         # 2 at the neck, down the posts, -2 at the middle of the floor
    pull = [((np.abs(g.x - s) + np.abs(g.y - 1) + np.abs(g.z - 1)) / 2).astype(np.float32) for s in (1, -1)]
    pull.append(np.where(g.x > 0, pull[0], pull[1]))
    front = g.z > 0.72
    cell = (g.lane * 700 + (g.x + g.y + g.z) * 14).astype(int) % 1024
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "at": g, "drape": drape.astype(np.float32), "pull": pull,
            "way": np.sign(g.x).astype(np.float32), "worn": g.z > -0.72, "front": front, "cell": cell,
            "fist": [front & g.post & (g.x * s > 0.72) for s in (-1, 1)], "neck": front & (g.y > 0.72),
            "chance": cube.rng.random(1024).astype(np.float32),
            "clock": 0.0, "goal": 0.0, "tug": 0.0, "stream": 0.0, "wag": 0.0, "side": 1, "hand": 0, "grabs": [], "n": 0}


def ease(x):
    x = float(np.clip(x, 0, 1))
    return x * x * (3 - 2 * x)


def knit(c, one, v, wool=0.0):
    """The colour of every light under one jumper."""
    a, b, repeat, thick, start = one
    p = v / repeat + start
    row = np.floor(p)
    on = (p - row) < thick + wool
    pair = np.stack((c[a], c[b]))
    return pair[(row.astype(int) % 2)] * on[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["grabs"], st["clock"] = [], 0.0
    storm = s.storm > 0.6
    if ear.kick:
        st["goal"] += 1.0
    if ear.snap:
        st["side"] = -st["side"]
    st["goal"] += beats * 0.12
    st["tug"] += (st["goal"] - st["tug"]) * (1 - np.exp(-beats / 0.12))
    st["wag"] += beats * np.pi * (0.5 if s.drive > 0.5 else 0.2)
    st["stream"] += beats * (0.45 + 3.0 * np.exp(-s.since / 2)) + 0.5 * beats * ear.thump
    order = (2, 0, 3, 1) if s.drops % 2 == 0 else (0, 1, 3, 2)
    scene = order[s.scene % 4] if storm else 3
    glow = alive * (0.62 + 0.3 * ear.thump * s.drive)

    if scene < 3:
        # --- the pile dragged off over a corner
        d = st["pull"][scene]
        u = 1.9 * np.power(d + 0.02, 0.72) + st["stream"] + 0.28 * ear.rumble * np.sin(np.pi * d)
        row = np.floor(u)
        fr = u - row
        thick = np.where(st["worn"], 0.42 + 0.14 * ear.crack, 0.16)
        tone = np.stack([c[k] for k in PILE])[row.astype(int) % 4]
        rgb += tone * ((fr < thick) * glow)[:, None]
        lip = (fr < 0.09) & st["worn"]                       # the cream hem of each, inside out
        rgb[lip] = c["cream"] * glow
    else:
        # --- getting dressed: down, stuck, wriggle, pop
        quick = 8.0 if storm else 16.0 if s.drive > 0.5 else 32.0
        st["clock"] += beats / quick
        if st["clock"] >= 1:
            st["clock"] %= 1.0
            st["n"] += 1
        k = st["clock"] * 16
        stuck = float(3 <= k < 8)
        if k < 3:
            hem = 2.1 - 1.35 * ease(k / 3)
        elif k < 8:
            hem = 0.75 - 0.30 * ear.thump * s.drive
        else:
            hem = 0.75 - 2.95 * ease((k - 8) / 0.9)
        rock = (0.10 + 0.30 * ear.rumble * s.drive + 0.18 * stuck) * np.sin(st["wag"])
        v = st["drape"] + st["way"] * rock
        sleeve = 0.34 * ear.crack * s.drive * (st["way"] == st["side"])
        old, new = JUMPERS[st["n"] % 4], JUMPERS[(st["n"] + 1) % 4]
        thin = -0.24 * (1 - s.drive)                         # a breakdown leaves only the threads
        under = knit(c, old, v + st["tug"] * old[2] / 2, sleeve + thin)
        over = knit(c, new, v - hem - st["tug"] * new[2] / 2, sleeve + thin)
        worn = v > hem
        cloth = np.where(worn[:, None], over, under * 0.8)
        rgb += cloth * (st["worn"] * glow)[:, None]
        cuff = st["worn"] & (np.abs(v - hem) < 0.10)
        rgb[cuff] = c["cream"] * alive

    # --- static: crackles on the snare, thickest when the pile comes off
    much = ear.crack * s.drive * (0.10 if scene < 3 else 0.035) + 0.12 * np.exp(-s.since / 3)
    if much > 0.01:
        spark = st["chance"][(st["cell"] + 97 * int(st["wag"] * 2.5)) % 1024] < much
        rgb[spark] = c["static"] * alive
    rgb *= s.light

    # --- her hands
    if h.note:
        st["hand"] ^= 1
        st["grabs"] = st["grabs"][-3:] + [[st["hand"], float(np.clip(2.4 * h.pitch - 0.62, -0.6, 0.62)), 0.0]]
    show = alive * s.hero_light
    for one in st["grabs"]:
        one[2] += beats
    if h.shine > 0.05:
        width = 0.12 + 0.55 * h.level
        collar = st["neck"] & (np.abs(g.x) < width)
        rgb[collar] = c["hand"] * (show * min(1.0, 1.5 * h.shine))
    for hand, y, age in st["grabs"]:
        left = 1 - age / 1.6
        if left <= 0:
            continue
        gap = np.abs(g.y - (y - 0.22 * ease(age / 0.4)))
        rgb[st["fist"][hand] & (gap < 0.42)] *= 1 - left
        rgb[st["fist"][hand] & (gap < 0.32)] = c["hand"] * (show * left)
