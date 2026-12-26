"""Birds on a telephone wire. One line, slack, hangs down a post, along the floor and up the
next, with a row of small dark gaps perched on it. A peach voice travels along inside the wire as a hump, and the birds
hop as it passes underneath. At the drop they all take off, the slack snaps up tight to the
top, and the bare wire twangs: each bass note plucks it and two pulses run out both ways and bounce off the insulators. Eight bars later
the flock wheels round the cube, then the line runs on through every pole and the calls cross on it.
When the song calms down the wire sags again and the birds come back one at a time.
"""

import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Phoneline", "artist": "Pola & Bryson / Emily Makis", "bpm": 174, "seconds": 226}
SWATCHES = {"wire": "#5a4be0", "peach": "#ff8a5c", "call": "#fff0dc", "bird": "#ffd23c"}
PERCHES = np.array([0.42, 0.62, 0.76, 1.12, 1.27, 1.40, 1.62, 1.93, 2.08, 2.45, 2.58])  # along the wire, in edges


def hard(gap, edge=0.02):
    return np.clip(gap / edge + 0.5, 0, 1)


def line(cube, *stops):
    """A wire through these corners: the lights on it and how far along they are, in edges."""
    lights, along = [], []
    for i, (a, b) in enumerate(zip(stops, stops[1:])):
        idx, p = cube.route(a, b)
        keep = np.ones(len(idx), bool)
        if i:
            keep = p > 0.13  # the corner piece already belongs to the edge before
        lights.append(idx[keep])
        along.append(p[keep] + i)
    return np.concatenate(lights), np.concatenate(along).astype(np.float32)


def setup(cube):
    at = Place(cube)
    fx = cube.rng.normal(size=(26, 3))
    return {
        "hero": Hero("voice", 300, 1300), "bass": Hero("bass"), "score": Score(), "at": at,
        # The hanging wire, the way the voice takes on the far side, and the same two pulled tight
        "slack": [line(cube, 7, 5, 1, 3), line(cube, 2, 0, 4, 6)],
        "tight": [line(cube, 7, 3), line(cube, 2, 6)],
        "long": line(cube, 7, 3, 1, 5, 4, 0, 2, 6),
        "xyz": [np.ascontiguousarray(a, np.float32) for a in (at.x, at.y, at.z)],
        "birds": (fx / np.linalg.norm(fx, axis=1, keepdims=True)).astype(np.float32),
        "pace": cube.rng.uniform(0.7, 1.3, 26), "hop": np.full(len(PERCHES), 9.0), "perched": np.ones(len(PERCHES)),
        "hump": 0.0, "pulses": [], "wait": 9.0, "ring": 0.0, "wheel": 0.0, "pluck": 0, "up": 9.0,
    }


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    h, b, g = v["hero"], v["bass"], v["at"]
    s = v["score"].follow(f, h)
    beats = dt / s.span
    b.hear(f.audio, s.ear, dt, s.span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        v["pulses"] = []
        v["perched"][:] = 1.0
        v["hop"][:] = 9.0
        v["up"] = 9.0
    storm = float(np.clip((s.storm - 0.58) / 0.25, 0, 1)) if s.drops else 0.0
    light, voice = alive * s.light, alive * s.hero_light
    v["up"] += beats
    if s.drop:
        v["up"], v["pulses"], v["wait"] = 0.0, [], 0.0
        v["perched"][:] = 0.0
        v["ring"] = 1.0

    # --- the slack wire, the birds and the voice ---------------------------------------
    if storm < 1:
        calm = 1.0 - storm
        v["hop"] += beats
        # They come back one at a time, about one every two beats
        if storm < 0.3:
            home = np.clip((s.calm if s.drive < 0.5 else 24) / 2 - np.arange(len(PERCHES)), 0, 1)
            v["perched"] = np.minimum(1.0, np.maximum(v["perched"], home * 1.0))
        was = v["hump"]
        v["hump"] = (was + beats * (0.10 + 0.22 * h.level)) % 3.4
        if v["hump"] > was:
            v["hop"][(PERCHES > was + 0.12) & (PERCHES <= v["hump"] + 0.12)] = 0.0
        if h.note:  # each word startles the bird nearest to it
            v["hop"][np.abs(PERCHES - v["hump"]).argmin()] = 0.0
        u = np.clip(v["hop"], 0, 1)
        jump = 0.13 * 4 * u * (1 - u) * np.where(np.arange(len(PERCHES)) % 2, 1, -1)
        size = 0.030 * v["perched"]
        for n, (idx, p) in enumerate(v["slack"]):
            if n:  # on the far side there's only the voice, coming the other way
                far = hard(0.10 + 0.22 * h.level - np.abs(3 - p - v["hump"]))
                rgb[idx] += c["peach"] * (far * (0.30 + 0.75 * h.level) * calm * voice)[:, None]
                continue
            gap = np.zeros_like(p)
            glint = np.zeros_like(p)
            for k, perch in enumerate(PERCHES):
                off = np.abs(p - float(perch + jump[k]))
                gap = np.maximum(gap, hard(float(size[k]) - off))
                if u[k] < 1:
                    glint = np.maximum(glint, hard(0.028 - np.abs(off - 0.052)) * float(v["perched"][k]))
            off = np.abs(p - v["hump"])
            hump = hard(0.10 + 0.22 * h.level - off)
            rgb[idx] += c["wire"] * ((1 - gap) * (1 - hump) * 0.46 * calm * light)[:, None]
            rgb[idx] += c["peach"] * ((1 - gap) * hump * (0.45 + 0.75 * h.level) * calm * voice)[:, None]
            rgb[idx] += c["call"] * (glint * 0.8 * calm * voice)[:, None]

    if storm < 0.01:
        return
    # --- the bare wire ------------------------------------------------------------------
    power = storm * light
    scene = (s.scene + (2 if s.drops % 2 == 0 else 0)) % 3 if s.since > 4 else 0
    v["ring"] *= float(np.exp(-beats / 1.2))
    v["wait"] += beats
    ends = 7.0 if scene == 2 else 1.0
    if (b.note and v["wait"] > 0.9) or (s.ear.beat and v["wait"] > 1.9):
        v["wait"] = 0.0
        v["ring"] = 1.0
        v["pluck"] += 1
        start = (0.5, 0.25, 0.75, 0.4)[v["pluck"] % 4] * ends
        v["pulses"] = v["pulses"][-5:] + [[0.0, start, 1], [0.0, start, -1]]
    speed = 1.7 if scene == 2 else 0.55
    for one in v["pulses"]:
        one[0] += beats
    v["pulses"] = [one for one in v["pulses"] if one[0] < 3.2]

    wires = [v["long"]] if scene == 2 else v["tight"]
    for idx, p in wires:
        rgb[idx] += c["wire"] * ((0.50 + 0.55 * v["ring"]) * (0.45 if scene == 1 else 1.0) * power)
        for age, start, way in v["pulses"]:
            place = (start + way * age * speed) % (2 * ends)  # there and back
            place = min(place, 2 * ends - place)
            wide = (0.16 if scene == 2 else 0.07) * (1 - age / 4.5)
            rgb[idx] += c["call"] * (hard(wide - np.abs(p - place)) * (1 - age / 3.2) * 1.1 * power)[:, None]
    if scene != 2:
        # The twang shakes the four posts it hangs from: a wave of light runs down each
        for age, start, way in v["pulses"][::2]:
            if age < 1.6:
                y = 1 - 1.25 * age
                rgb[g.post] += c["peach"] * (hard(0.11 - np.abs(g.y[g.post] - y)) * (1 - age / 1.6) * 0.9 * power)[:, None]

    # --- the flock -------------------------------------------------------------------------
    v["wheel"] += beats * np.pi / 8
    fly = v["up"]
    show = 1.0 if scene == 1 else max(0.0, 1 - fly / 7) if fly < 7 else 0.0
    if show > 0:
        w = v["wheel"]
        if scene == 1:  # one dense flock wheels round, stretching and folding as it turns
            heart = np.array([1.05 * np.cos(w), 0.65 * np.sin(1.5 * w), 1.05 * np.sin(w)])
            loose = 0.38 + 0.22 * np.sin(2 * w)
            spots = heart + v["birds"] * loose
        else:  # off the wire in every direction, upwards
            rise = np.array([0, 0.45 * fly, 0])
            spots = v["birds"] * (0.55 + 0.35 * fly) * v["pace"][:, None] + rise + np.array([0, -0.7, 0])
        # Each bird sits on the frame where it's nearest to it: push it out to an edge
        big = np.abs(spots)
        order = np.argsort(big, axis=1)
        spots = np.clip(spots, -1, 1)
        rows = np.arange(len(spots))
        for j in (1, 2):
            k = order[:, j]
            spots[rows, k] = np.where(spots[rows, k] >= 0, 0.88, -0.88)
        lit = np.zeros(g.n, np.float32)
        xyz = v["xyz"]
        for x, y, z in spots.astype(np.float32)[:13]:
            d = np.abs(xyz[0] - x)
            d += np.abs(xyz[1] - y)
            d += np.abs(xyz[2] - z)
            lit[d < 0.36] = 1.0
        rgb += c["bird"] * (lit * show * (0.65 + 0.5 * h.level) * storm * voice)[:, None]

    # The voice still travels, now along the tight wire
    v["hump"] = (v["hump"] + beats * 0.09) % 3.4 if storm >= 1 else v["hump"]
    for idx, p in wires:
        spot = v["hump"] / 3.4 * ends
        wide = (0.05 + 0.13 * h.level) * (3 if scene == 2 else 1)
        rgb[idx] += c["peach"] * (hard(wide - np.abs(p - spot)) * h.level * 1.1 * storm * voice)[:, None]
