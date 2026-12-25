"""Tomorrow, as they drew it in 1958. Four exhibits from a World's Fair that never closed.

The hero is a RAY GUN: every synth note fires three tangerine dashes out of one corner. They
zigzag along three edges, a new way each time, and light up the corner opposite when they hit. The MONORAIL is
a train of lit carriages with a headlight, gliding on a track of eight edges: alone in the intro.
The RADAR is a flat blade turning about the middle with stepped phosphor behind it, and violet
echoes that only show once it has passed over them: the breakdown is only this, tipped over.
CHROME FINS are the drop: out of the black the radar whips round once in a single beat, and behind it
stand four swept tailfins, a pinwheel of hard teal, white and violet bands. Then the exhibits
change every eight bars, a tilted SAUCER with running rim lights joins, and later they
collide: two trains against each other, fins hanging from the roof, two radars crossing.
"""
from itertools import permutations

import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score, donut, skin, turned

API = 1
SONG = {"title": "History of The Future", "artist": "Camo & Krooked", "bpm": 174.73, "seconds": 261}
SWATCHES = {"teal": "#00d8c0", "violet": "#6a18ff", "ray": "#ff3c04", "chrome": "#d8fff8", "echo": "#c040ff"}
TRACKS = ((0, 1, 3, 2, 6, 7, 5, 4), (0, 4, 6, 2, 3, 7, 5, 1))
GUNS = (2, 5, 7, 0, 6, 1, 3, 4)  # the corner each shot comes from
CAR = 0.34  # carriage and its gap, in edges


def setup(cube):
    tracks = []
    for stops in TRACKS:
        u = np.full(cube.n, -1.0, np.float32)
        for i, a in enumerate(stops):
            who, far = cube.route(a, stops[(i + 1) % 8])
            u[who] = i + np.clip(far, 0, 0.999)
        tracks.append(u)
    fins = []
    for ring in ((0, 1, 5, 4), (6, 7, 3, 2)[::-1]):
        reach = np.full(cube.n, 9.0, np.float32)
        for i, a in enumerate(ring):
            for b, long in ((ring[(i + 1) % 4], 0.82), (a ^ 2, 0.68)):  # the sweep, then the fin's height
                who, far = cube.route(a, b)
                reach[who] = np.minimum(reach[who], np.maximum(far, 0) / long)
        fins.append(reach)
    # Echoes: three sets of short marks on the frame
    echoes = []
    for _ in range(3):
        spots = cube.xyz[cube.rng.choice(np.flatnonzero(cube.edges), 13, replace=False)]
        echoes.append((np.linalg.norm(cube.xyz[:, None] - spots[None], axis=2).min(axis=1) < 0.13).astype(np.float32))
    zigzags = []
    for gun in range(8):
        for order in permutations((4, 2, 1)):
            who, far, a = [], [], gun
            for i, axis in enumerate(order):
                idx, along = cube.route(a, a ^ axis)
                who.append(idx), far.append(i + along)
                a ^= axis
            zigzags.append((np.concatenate(who), np.concatenate(far)))
    walk = np.abs(cube.xyz[:, None] - cube.corner_xyz[None]).sum(axis=2) / 2.6  # edges from each corner
    return {"hero": Hero("stab", 300, 1900), "score": Score(), "at": Place(cube), "xyz": np.array(cube.xyz, np.float32),
            "tracks": tracks, "fins": fins, "echoes": echoes, "zigzags": zigzags, "corners": [np.array(i) for i in cube.corner], "walk": walk.astype(np.float32).T.copy(),
            "shots": [], "fired": 0, "ride": 0.3, "sweep": 0.0, "clock": 0.0, "shine": 0.0, "pace": 0.5}


def train(rgb, u, head, c, body, cars=5, power=1.0):
    """Lit carriages, a white nose, and a headlight thrown half an edge ahead."""
    on = u >= 0
    back = (head - u) % 8
    rgb[on & (back < cars * CAR) & (back % CAR < 0.25)] += body * power
    rgb[on & (back < 0.09)] += c["chrome"] * power
    ahead = 8 - back
    rgb += (on * np.clip(1 - ahead / 0.45, 0, 1) * 0.35 * power)[:, None] * c["chrome"]


def radar(rgb, p, sweep, echo, c, blade, power=1.0):
    """A blade with three steps of phosphor behind it. Echoes glow until it comes round again."""
    behind = (sweep - np.arctan2(p[:, 2], p[:, 0]) / TAU) % 1.0
    glow = np.select([behind < 0.022, behind < 0.06, behind < 0.10], [1.0, 0.45, 0.2], 0.0)
    rgb += (glow * power)[:, None] * blade
    rgb[behind < 0.012] += 0.5 * power * c["chrome"]
    rgb += (echo * np.exp(-1.8 * behind) * power)[:, None] * c["echo"]


def chrome(rgb, reach, grow, slide, c, power=1.0):
    """A fin with a hard horizon in it, the way chrome was painted on car adverts."""
    fin = reach < grow
    band = (reach * 1.35 - slide) % 1.0
    rgb[fin & (band < 0.13)] += c["chrome"] * power
    rgb[fin & (band >= 0.13) & (band < 0.42)] += c["teal"] * 0.65 * power
    rgb[fin & (band >= 0.62)] += c["violet"] * 0.6 * power


def saucer(rgb, xyz, clock, c, power=1.0):
    """A tilted ring that wobbles like a dropped coin, with lights running round its rim."""
    p = turned(xyz, clock * TAU / 16, 0.42, 0.0, (0, 0.35 * np.sin(clock * TAU / 32), 0))
    rim = skin(donut(p, 1.5, 0.23), 0.13)
    lamp = ((np.arctan2(p[:, 2], p[:, 0]) / TAU * 12 + clock) % 1.0) < 0.5
    rgb += (rim * np.where(lamp, 1.0, 0.0) * power)[:, None] * c["teal"]
    rgb += (rim * np.where(lamp, 0.0, 0.8) * power)[:, None] * c["violet"]


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        st["shots"].clear()
    beats = 0.0 if f.freeze else f.dt / s.span * (-1 if f.reverse else 1)
    alive = min(1.0, 4 * f.energy)
    storm, floating = s.storm, s.calm > 6 and s.since > 16
    st["clock"] += beats
    want = 0.25 if floating else 0.45 + 0.55 * storm
    st["pace"] += (want - st["pace"]) * (1 - np.exp(-f.dt / 0.6))
    # The motor surges on each beat, so the train and the blade move with the song
    push = st["pace"] * (0.7 + 0.75 * s.ear.thump)
    st["ride"] += beats * push
    st["sweep"] += beats * (0.0625 if floating else 0.125)
    ride, sweep, clock, xyz = st["ride"], st["sweep"], st["clock"], st["xyz"]
    kick = 0.55 + 0.45 * s.ear.thump
    act = s.scene
    echo = st["echoes"][int(act) % 3]
    tipped = turned(xyz, 0.4, 0.95 + 0.25 * np.sin(clock * TAU / 64), 0.3)

    # --- the exhibits --------------------------------------------------------------
    if s.since < 2:  # the drop: one whip of the blade, and the fins are standing behind it
        turn = min(1.0, s.since / 1.0)
        around = (np.arctan2(xyz[:, 2], xyz[:, 0]) / TAU) % 1.0
        chrome(rgb, st["fins"][(s.drops + 1) % 2], 1.0, s.since * 0.5, c)
        rgb[around > turn] = 0
        if turn < 1:
            rgb[(around <= turn) & (around > turn - 0.07)] = c["chrome"]
    elif floating:
        radar(rgb, tipped, sweep, echo, c, c["teal"], 0.9)
        if s.drops:
            saucer(rgb, xyz, clock / 2, c, 0.6)
    elif s.drops == 0 and storm < 0.6:  # the intro: a train in the dark, then the radar finds it
        stage = s.opened // 32
        train(rgb, st["tracks"][0], ride, c, c["teal"], 3 + min(2, stage), 0.9)
        if stage >= 1:
            radar(rgb, xyz, sweep, echo, c, c["violet"], 0.7)
        if stage >= 3:
            train(rgb, st["tracks"][1], ride * 0.7 + 4, c, c["violet"], 3, 0.8)
    else:
        late = act >= 5 or s.drops >= 2
        look = act % 5
        breath = 0.62 + 0.3 * s.ear.thump
        if look == 0:
            chrome(rgb, st["fins"][(s.drops + 1 + act // 5) % 2], breath, clock * 0.25, c, kick)
            if late:
                train(rgb, st["tracks"][1], ride, c, c["violet"], 4, 0.8)
        elif look == 1:
            train(rgb, st["tracks"][0], ride, c, c["teal"], 4)
            train(rgb, st["tracks"][1], ride * 0.8 + 4, c, c["violet"], 4)
        elif look == 2:
            radar(rgb, tipped, sweep * 2, echo, c, c["teal"])
            if late:
                radar(rgb, xyz, -sweep * 2, st["echoes"][(act + 1) % 3], c, c["violet"])
        elif look == 3:
            saucer(rgb, xyz, clock, c, kick)
            if late:
                train(rgb, st["tracks"][0], ride, c, c["teal"], 3, 0.8)
        else:  # fins above and below take turns, two beats each
            side = int(s.ear.beats // 2 % 2)
            chrome(rgb, st["fins"][side], breath, clock * 0.25, c, kick)
            if late:
                radar(rgb, xyz, sweep * 2, echo, c, c["violet"], 0.7)

    # --- the ray gun ---------------------------------------------------------------
    st["shine"] = max(float(h.note), st["shine"] * np.exp(-f.dt / (1.2 * s.span)))
    rgb *= s.light * alive * (1 - 0.4 * st["shine"] * (s.since > 2))
    if h.note or s.drop:
        st["shots"] = st["shots"][-3:] + [[0.0, GUNS[st["fired"] % 8], st["fired"] * 5 // 3 % 6, s.drop]]
        st["fired"] += 1
    rays = np.zeros(len(rgb), np.float32)
    for shot in st["shots"]:
        shot[0] += abs(beats) * 1.5  # two beats from corner to corner
        if shot[3]:  # the drop's shot takes all six ways at once
            gap = shot[0] - st["walk"][shot[1]]
            rays = np.maximum(rays, (gap > 0) & (gap < 0.45) & (gap % 0.25 < 0.15))
        else:
            who, far = st["zigzags"][shot[1] * 6 + shot[2]]
            gap = shot[0] - far
            rays[who] = np.maximum(rays[who], (gap > 0) & (gap < 0.85) & (gap % 0.3 < 0.19))
        if shot[0] > 3:  # it hits
            hit = st["corners"][shot[1] ^ 7]
            rays[hit] = np.maximum(rays[hit], 1 - (shot[0] - 3) / 0.8)
    st["shots"] = [q for q in st["shots"] if q[0] < 3.8]
    hot = rays * s.hero_light * alive
    rgb *= (1 - rays)[:, None]
    rgb += hot[:, None] * (c["ray"])
