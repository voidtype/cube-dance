"""Pop and dance music. A party in sweet-shop colours: dots that hop on the beat, a pinwheel, streamers.

Nine dots hop half an edge on every beat and land together. Eight bars later the frame is a pinwheel
that clicks round a quarter at a time, then two streamers wind up the cube. A chorus throws confetti
that falls down the posts.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, flavour

API = 1
SWATCHES = {"pink": "#ff2d8a", "sun": "#ffc400", "sky": "#12a8ff", "mint": "#19f0a0", "white": "#fff6f0"}
KNOBS = {"dots": Knob(0.30, 0.12, 0.6), "claps": Knob(0.9, 0, 1.2), "confetti": Knob(1.0, 0, 1.4)}
PADS = {"next": Pad("fire", "sky"), "confetti": Pad("fire", "pink"), "all dots": Pad("hold", "sun"), "clap": Pad("fire", "white")}
SWEETS = ("pink", "sun", "sky", "mint")


def setup(cube):
    at = Place(cube)
    # Flakes: short pieces of every post and rail that fall at their own speed
    flake = np.floor(at.up * 22 + at.lane * 7).astype(int) + 40 * at.run
    seed = np.mod(np.sin(flake * 12.9898) * 43758.5453, 1)
    return {"score": Score(), "hero": Hero("voice", 260, 1500), "at": at, "walk": Walkers(cube, 9), "hop": 0.0,
            "scene": 0, "last": None, "clap": 0.0, "side": 0, "wheel": 0.0, "wind": 0.0, "fall": 9.0, "seed": seed}


def render(f, rgb):
    st, k, at, h = f.state, f.knob, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if s.scene != st["last"] or f.pad["next"].pressed:
        st["last"], st["scene"] = s.scene, st["scene"] + 1
    turn = flavour(f, 4) + st["scene"] // 3
    sweet = [f.colour[SWEETS[(i + turn) % 4]] for i in range(4)]
    alive = min(1.0, 3 * f.energy)
    scene = (st["scene"] - 1) % 3
    way = -1 if f.reverse else 1

    if ear.beat:
        st["hop"] = 1.0
    if scene == 0 or f.pad["all dots"].held:  # a hop is quick, then they wait for the next beat
        go = min(st["hop"], beats * 3.2) * (not f.freeze)
        st["hop"] -= go
        st["walk"].move(0.5 * go + 0.05 * beats * (1 - ear.drive))
        near = st["walk"].light(k["dots"] * f.size * (1 + 0.6 * ear.thump))
        for i in range(9):
            lit = near[:, i] > 0.25
            rgb[lit] = sweet[i % 4] * (0.35 + 0.65 * near[lit, i, None]) * alive
    elif scene == 1:  # the pinwheel
        goal = ear.beats * 0.25 * way
        st["wheel"] += (goal - st["wheel"]) * (1 - np.exp(-beats / 0.12)) if abs(goal - st["wheel"]) < 2 else goal - st["wheel"]
        place = ((at.around + 0.06 * at.y - st["wheel"]) % 1.0) * 8
        blade = place.astype(int)
        for i in range(4):
            on = (blade == 2 * i) & (place % 1 < 0.45 + 0.5 * ear.thump)
            rgb[on] += sweet[i] * (0.4 + 0.6 * ear.drive) * alive
    else:  # two streamers
        st["wind"] += beats * 0.125 * way * (not f.freeze)
        for i, (lean, speed) in enumerate(((0.8, 1.0), (-0.55, -1.5))):
            band = (at.around + lean * at.up - speed * st["wind"]) % 0.5
            on = band < 0.075 + 0.05 * h.level
            rgb[on] = sweet[2 * i] * alive
            rgb[(band >= 0.13) & (band < 0.155)] = sweet[2 * i + 1] * 0.8 * alive

    # Claps: two corners across from each other
    if ear.snap or f.pad["clap"].pressed:
        st["clap"], st["side"] = 1.0, st["side"] + 1
    st["clap"] *= np.exp(-beats / 0.3)
    i = st["side"] % 4
    rgb[at.corner & ((at.near == i) | (at.near == 7 - i))] += f.colour["white"] * k["claps"] * st["clap"] * (0.3 + 0.7 * ear.drive)

    if s.drop or f.pad["confetti"].pressed:
        st["fall"] = 0.0
    st["fall"] += beats
    if st["fall"] < 16:
        seed = st["seed"]
        drop = 1.15 - (st["fall"] / 16) * (1.2 + 1.6 * seed)  # each flake's own height
        on = (np.abs((at.up - drop) % 0.6 - 0.3) < 0.045) | (st["fall"] < 0.6) & (seed > 0.55)
        fade = (1 - st["fall"] / 16) * k["confetti"]
        for j in range(4):
            rgb[on & ((seed * 97 % 4).astype(int) == j)] = sweet[j] * fade
    rgb *= s.light
