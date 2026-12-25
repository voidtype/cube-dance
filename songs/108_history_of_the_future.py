"""Tomorrow, as they drew it in 1958. Four exhibits from a World's Fair that never closed.

The hero is a RAY GUN: every synth note fires tangerine dashes out of one corner, from the floor for a
low note and from the roof for a high one. They zigzag along three edges, a new way each time, and light
up the corner opposite when they hit. In the intro it only spits single sparks. The MONORAIL is
a train of lit carriages with a headlight, gliding on a track of eight edges: alone in the intro.
The RADAR is a flat blade turning about the middle with stepped phosphor behind it, and violet
echoes that only show once it has passed over them: the breakdown is only this, tipped over.
CHROME FINS are the drop: out of the black four swept tailfins slam down in solid chrome for one beat,
then the radar whips round and strips them to hard teal, white and violet bands. After that the exhibits
take turns every eight bars: fins (wild), one teal train (nearly dark), the violet radar, and a tilted
SAUCER that rises and sinks. Every fourth turn goes black and the fins slam back somewhere else: floor,
roof, then half and half. Each tour adds to the exhibits: trains meet head on, blades cross, two
saucers cut each other, and wherever two of them overlap the frame turns chrome.
"""
from itertools import permutations

import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score, slab, turned

API = 1
SONG = {"title": "History of The Future", "artist": "Camo & Krooked", "bpm": 174.73, "seconds": 261}
SWATCHES = {"teal": "#00d8c0", "violet": "#6a18ff", "ray": "#ff3c04", "chrome": "#d8fff8", "echo": "#c040ff"}
TRACKS = ((0, 1, 3, 2, 6, 7, 5, 4), (0, 4, 6, 2, 3, 7, 5, 1))
GUNS = ((5, 0, 1, 4), (2, 7, 6, 3))  # the corners low and high notes come from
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
    # Two more pinwheels: half on the floor and half hanging from the roof
    half = cube.xyz[:, 0] + cube.xyz[:, 2] > 0
    fins += [np.where(half, fins[0], fins[1]), np.where(half, fins[1], fins[0])]
    tracks.append(np.where(tracks[0] >= 0, (8 - tracks[0]) % 8, -1))  # the first track, the other way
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
            "shots": [], "fired": 0, "mid": 0.5, "act": 0, "from": 0, "ride": 0.3, "sweep": 0.0, "clock": 0.0, "shine": 0.0, "pace": 0.5}


def train(rgb, u, head, c, body, cars=5, power=1.0):
    """Lit carriages, a white nose, and one lamp running ahead. Returns where the train is."""
    on = u >= 0
    back = (head - u) % 8
    cars = on & (back < cars * CAR) & (back % CAR < 0.25)
    rgb[cars] += body * power
    rgb[on & ((back < 0.09) | (back > 7.7) & (back < 7.8))] += c["chrome"] * power
    return cars


def radar(rgb, p, sweep, echo, c, blade, power=1.0):
    """A blade with three steps of phosphor behind it. Echoes step down until it comes round again."""
    behind = (sweep - np.arctan2(p[:, 2], p[:, 0]) / TAU) % 1.0
    glow = np.select([behind < 0.03, behind < 0.07, behind < 0.11], [1.0, 0.35, 0.12], 0.0)
    rgb += (glow * power)[:, None] * blade
    rgb[behind < 0.012] += 0.5 * power * c["chrome"]
    rgb += (echo * np.select([behind < 0.2, behind < 0.45], [1.0, 0.4], 0.0) * power)[:, None] * c["echo"]
    return behind < 0.11


def chrome(rgb, reach, grow, slide, c, power=1.0):
    """A fin with a hard horizon in it, the way chrome was painted on car adverts."""
    fin = reach < grow
    band = (reach * 1.35 - slide) % 1.0
    rgb[fin & (band < 0.13)] += c["chrome"] * power
    rgb[fin & (band >= 0.13) & (band < 0.42)] += c["teal"] * 0.65 * power
    rgb[fin & (band >= 0.62)] += c["violet"] * 0.6 * power


def slam(rgb, xyz, reach, beat, c):
    """One beat of solid chrome fins, then a blade goes round in a beat and leaves the bands behind it."""
    if beat < 1:
        rgb[reach < 0.72] = c["chrome"]
        return
    chrome(rgb, reach, 1.0, beat * 0.5, c)
    if beat < 2:
        around = (np.arctan2(xyz[:, 2], xyz[:, 0]) / TAU) % 1.0
        rgb[(around > beat - 1) & (reach < 0.72)] = c["chrome"] * 0.6
        rgb[(around <= beat - 1) & (around > beat - 1.07)] = c["chrome"]


def saucer(rgb, xyz, clock, c, power=1.0, second=False):
    """A tilted disc that wobbles like a dropped coin, with lights running round its rim. A second one
    tilts against it, and the frame turns chrome where they cut each other."""
    rise = 0.75 * np.sin(clock * TAU / 16)
    p = turned(xyz, clock * TAU / 16, 0.5, 0.0, (0, rise, 0))
    lamp = ((np.arctan2(p[:, 2], p[:, 0]) / TAU * 8 + clock) % 1.0) < 0.5
    disc = slab(p, 0.27) < 0
    rgb[disc & lamp] += c["teal"] * power
    rgb[disc & ~lamp] += c["violet"] * 0.55 * power
    if second:
        other = slab(turned(xyz, -clock * TAU / 16 + 1.5, 0.75, 0.0, (0, -rise, 0)), 0.27) < 0
        rgb[other] += c["violet"] * 0.9 * power
        rgb[other & disc] = c["chrome"] * power


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        st["shots"].clear()
    if f.discontinuity or s.drop or s.scene != st["act"] or s.ear.beats < st["from"]:
        st["act"], st["from"] = s.scene, s.ear.beats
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
    act, turn_beat = s.scene, s.ear.beats - st["from"]
    tour = act // 4  # each time round all four exhibits, they grow
    fins = st["fins"][(max(s.drops, 1) - 1 + tour) % 4]
    echo = st["echoes"][int(act) % 3]
    tipped = turned(xyz, 0.4, 0.95 + 0.25 * np.sin(clock * TAU / 64), 0.3)

    # --- the exhibits --------------------------------------------------------------
    if s.since < 3:  # the drop: solid chrome for a beat, then the blade strips it to colour
        slam(rgb, xyz, fins, s.since, c)
    elif floating:
        radar(rgb, tipped, sweep, echo, c, c["teal"], 0.9)
        if s.drops:
            saucer(rgb, xyz, clock / 2, c, 0.6)
    elif s.drops == 0 and storm < 0.6:  # the intro: a train in the dark, then the radar finds it
        stage = s.opened // 32
        train(rgb, st["tracks"][0], ride, c, c["teal"], 2 + min(2, stage), 0.8)
        if stage >= 2:
            radar(rgb, xyz, sweep, echo, c, c["violet"], 0.7)
    elif s.drops and storm < 0.25:  # the fair closes: the last train home
        train(rgb, st["tracks"][0], ride, c, c["teal"], 2, 0.7)
    else:
        look = act % 4
        if look == 0:
            at = turn_beat + f.audio.beat
            if tour and at < 3:
                slam(rgb, xyz, fins, at, c)
            else:  # they jump out on the beat and pull back in
                chrome(rgb, fins, 0.36 + 0.6 * s.ear.thump, clock * 0.25, c, kick)
                if tour >= 2:
                    train(rgb, st["tracks"][1], ride, c, c["violet"], 3)
        elif look == 1:  # nearly dark: one train, then two, then two on one track, meeting head on
            one = train(rgb, st["tracks"][0], ride, c, c["teal"], 4)
            if tour:
                two = train(rgb, st["tracks"][1 if tour == 1 else 2], ride + 4, c, c["violet"], 4)
                rgb[one & two] = c["chrome"]
        elif look == 2:
            one = radar(rgb, tipped, sweep * 2, echo, c, c["violet"])
            if tour:
                two = radar(rgb, xyz, -sweep * 2, st["echoes"][(act + 1) % 3], c, c["teal"])
                rgb[one & two] = c["chrome"]
        else:
            saucer(rgb, xyz, clock, c, kick, second=tour > 0)
            if turn_beat >= 30:  # lights out, the fins are coming back
                rgb[:] = 0

    # --- the ray gun ---------------------------------------------------------------
    st["shine"] = max(float(h.note), st["shine"] * np.exp(-f.dt / (1.2 * s.span)))
    rgb *= s.light * alive * (1 - 0.4 * st["shine"] * (s.since > 2))
    if h.note or s.drop:
        high = h.pitch > st["mid"]
        st["mid"] += (h.pitch - st["mid"]) * 0.2  # high and low are judged against the notes just gone
        st["shots"] = st["shots"][-2:] + [[0.0, GUNS[int(high)][st["fired"] % 4], st["fired"] * 5 // 3 % 6, s.drop]]
        st["fired"] += 1
    long = 0.85 if s.drops or storm > 0.6 else 0.25  # single sparks until the first drop
    rays = np.zeros(len(rgb), np.float32)
    for shot in st["shots"]:
        shot[0] += abs(beats) * 2  # a beat and a half from corner to corner
        if shot[3]:  # the drop's shot takes all six ways at once
            gap = shot[0] - st["walk"][shot[1]]
            rays = np.maximum(rays, (gap > 0) & (gap < 0.45) & (gap % 0.25 < 0.15))
        else:
            who, far = st["zigzags"][shot[1] * 6 + shot[2]]
            gap = shot[0] - far
            rays[who] = np.maximum(rays[who], (gap > 0) & (gap < long) & (gap % 0.3 < 0.19))
        if shot[0] > 3:  # it hits
            hit = st["corners"][shot[1] ^ 7]
            rays[hit] = np.maximum(rays[hit], 1 - (shot[0] - 3) / 0.8)
    st["shots"] = [q for q in st["shots"] if q[0] < 3.8]
    hot = rays * s.hero_light * alive
    rgb *= (1 - rays)[:, None]
    rgb += hot[:, None] * (c["ray"])
