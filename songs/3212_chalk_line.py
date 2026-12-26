"""A builder's chalk line, loaded with blue. One taut string at a time is pinned between two corners and pulled back,
so it goes dark from the middle. A note of the riff lets go: two ice sparks run apart along it, bounce off the pins and
leave a powdery cobalt stripe and a puff of dust. Snap by snap a house gets ruled out. The drop twangs every string and
the house jumps up solid blue with one ice-white man in a dark doorway: head in the lintel, hands on the posts, feet on
the step. In the second drop he goes round the house from door to door."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Blue (Da Ba Dee) - Gabry Ponte Ice Pop Radio", "artist": "Eiffel 65, Gabry Ponte", "bpm": 127.99, "seconds": 283}
SWATCHES = {"cobalt": "#0030ff", "powder": "#3f7dff", "ice": "#e2f6ff", "ink": "#000c50"}
KNOBS = {"chalk": Knob(1.0, 0.2, 1.4)}
PADS = {"snap": Pad("fire", "ice"), "house": Pad("hold", "cobalt")}
# The order the lines are ruled in, corner to corner: the front first, then the depth, then the back
ORDER = [(1, 5), (5, 7), (7, 3), (3, 1), (3, 2), (7, 6), (2, 6), (5, 4), (6, 4), (1, 0), (2, 0), (0, 4)]
SIDES = [(1, 5), (5, 4), (4, 0), (0, 1)]  # the floor of each wall, left and right


def setup(cube):
    lines = [cube.route(a, b) for a, b in ORDER]
    at = Place(cube)
    pins = [np.flatnonzero(((at.gaps[:, a] < 0.42) | (at.gaps[:, b] < 0.42)) & (at.grain > 0.86)) for a, b in ORDER]
    far = [np.minimum(at.gaps[p, a], at.gaps[p, b]) for p, (a, b) in zip(pins, ORDER)]
    walls = [{"step": cube.route(a, b), "lintel": cube.route(a | 2, b | 2),
              "left": cube.route(a, a | 2), "right": cube.route(b, b | 2)} for a, b in SIDES]
    return {"hero": Hero("lead", 380, 1050), "score": Score(), "at": at, "lines": lines, "pins": pins, "far": far,
            "walls": walls, "chalk": np.zeros(12), "age": np.full(12, 99.0), "pluck": np.full(12, 0.5), "aim": 0,
            "pull": 0.0, "wait": 9.0, "sway": 0.0, "side": 0.0, "fall": 0.0}


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["chalk"][:], st["age"][:] = 0.0, 99.0
        st.update(aim=0, pull=0.0, wait=9.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    storm = max(s.storm, float(f.pad["house"].held))
    house = float(np.clip((storm - 0.45) * 3, 0, 1))
    calm = 1 - s.drive
    st["age"] += beats
    st["wait"] += beats
    st["pull"] = min(1.0, st["pull"] + beats / 1.5)
    st["chalk"] *= np.exp(-beats / (8.5 if storm < 0.3 else 1.2))

    # --- let go of the string
    if (h.note and st["wait"] > (0.9 if house < 0.5 else 0.45)) or f.pad["snap"].pressed:
        k = st["aim"]
        st["chalk"][k], st["age"][k], st["pluck"][k] = 1.0 - 0.6 * house, 0.0, 0.25 + 0.5 * np.clip(h.pitch, 0, 1)
        st["aim"], st["pull"], st["wait"] = (k + 1) % 12, 0.0, 0.0
    if s.drop:
        st["age"][:], st["pluck"][:], st["chalk"][:] = 0.0, 0.5, 0.6

    # --- the stripes that are ruled, and the dust
    lit = 1 - 0.6 * house
    rough = (0.35 + 0.65 * at.lane) * np.where(at.corner, 0.4, 1.0)
    for k, (idx, u) in enumerate(st["lines"]):
        left = st["chalk"][k]
        if left > 0.04:  # it blows away grain by grain
            stay = at.grain[idx] < 1.15 * left ** 0.8
            rgb[idx] += c["cobalt"] * ((0.35 + 0.65 * left) * stay * rough[idx] * lit * f.knob["chalk"] * (1 - 0.6 * calm))[:, None]
        age = st["age"][k]
        if age < 2.5:
            dust = (np.abs(st["far"][k] - 0.42 * min(1.0, age / 1.2)) < 0.12) * np.exp(-age / 0.8)
            rgb[st["pins"][k]] += c["powder"] * dust[:, None]
    # In a breakdown the loose chalk sifts down the posts
    st["fall"] += way * beats * 0.12
    if calm > 0.3:
        sift = (at.grain > 0.55) * ((at.up * 1.5 + st["fall"] + at.lane) % 1.0 < 0.10) * at.post
        rgb += c["powder"] * (sift * (calm - 0.3) * (0.25 + 0.6 * ear.voice))[:, None]

    # --- the house, jumping up out of the ground
    kick = ear.thump
    if house > 0.02:
        up = min(1.0, s.since * 1.4) if s.since < 4 else 1.0
        rise = up + 0.12 * np.sin(np.pi * min(1.0, s.since / 1.5)) if s.since < 1.5 else 1.0
        scene = s.scene % 3 if s.drops else 0
        roof = (at.up > 0.9) & ((at.z > -0.9) | at.corner)  # open at the back
        if scene == 0:  # roof and the front wall
            wall = (roof | at.post & (at.z > 0)) & (at.up < rise + 0.02)
        elif scene == 1:  # four windows, hung half way up, under an empty roof
            wall = at.post & (np.abs(at.up - 0.5) < 0.17) | ~at.post & roof & (at.arm > 0.55)
        else:  # the gable: the roof comes down the posts on every beat
            wall = roof | at.post & (at.up > 0.9 - 0.45 * (1 - f.audio.beat % 1.0))
        solid = wall * house * (0.55 + 0.45 * kick) * (0.8 + 0.2 * at.grain)
        rgb += c["cobalt"] * solid[:, None]
        # --- the man in the doorway
        if ear.beat:
            st["sway"] = 1.0 if st["sway"] <= 0 else -1.0
        side = (ear.beats // 8) % 4 if s.drops >= 2 else 0 if scene != 1 else (ear.beats // 16) % 4
        lean = st["sway"] * 0.08
        w = st["walls"][side]
        body = (("lintel", 0.5 + lean, 0.085, 0.20), ("step", 0.36 + lean / 2, 0.06, 0.0), ("step", 0.64 + lean / 2, 0.06, 0.0),
                ("left", 0.52 + lean, 0.08, 0.19), ("right", 0.52 - lean, 0.08, 0.19))
        idx, u = w["step"]
        rgb[idx] *= ((np.abs(u - 0.5) > 0.36) * 1.0 + (1 - house) * (np.abs(u - 0.5) <= 0.36))[:, None]
        for name, mid, half, gap in body:
            idx, u = w[name]
            off = np.abs(u - mid)
            if gap:
                rgb[idx[off < gap]] *= 1 - house
            rgb[idx[off < half]] = c["ice"] * (house * up * (0.75 + 0.25 * kick))
    rgb *= alive * s.light * (1 - 0.25 * h.shine * (1 - house))

    # --- the string itself, last: pins, the pull, then two sparks running apart
    glow = alive * s.hero_light
    if house < 0.9:
        idx, u = st["lines"][st["aim"]]
        pin = (u < 0.05) | (u > 0.95)
        hole = 0.42 * st["pull"] ** 2
        cord = (np.abs(u - 0.5) > hole) & (at.lane[idx] < 0.6)
        rgb[idx] += c["ice"] * ((pin * 0.7 + cord * (0.10 + 0.25 * st["pull"])) * glow * (1 - house))[:, None]
    for k in np.flatnonzero(st["age"] < 3.0):
        if house > 0.5 and s.since > 3 and k < 4 and (s.drops < 2 or k % 2):
            continue  # nothing runs across the man
        idx, u = st["lines"][k]
        age, fade = st["age"][k], np.exp(-st["age"][k] / 1.1)
        size = 0.075 * f.size
        for turn in (-1, 1):
            spot = st["pluck"][k] + turn * age * 0.9
            spot = 1 - abs(spot % 2.0 - 1)  # it comes back off the pin
            rgb[idx] += c["ice"] * ((np.abs(u - spot) < size) * fade * glow * (1.0 - 0.45 * house))[:, None]
    f.light("snap", c["ice"], 0.2 + 0.8 * st["pull"])
