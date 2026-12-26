"""A fencing bout in one colour. Two foils of arterial red, each a single thin line, reach towards each
other round the frame. Every note is a lunge: one gives ground, they meet with a tick of pink-white, and
now and then they break off and square up on another side. In a breakdown the points touch and hold, still
but for a tremble. The drop is one lunge right through the cube, and blood spreads slowly from where it
went in, down every beam, a bright wet front with dark behind. The next hits bleed from two wounds, then
run down from above.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Blood Red - Original Mix", "artist": "Feed Me", "bpm": 140, "seconds": 350}
SWATCHES = {"artery": "#ff0818", "vein": "#6e0008", "spark": "#ffc4cc"}
# Pistes: six corners in a line, foot to foot. One foil comes from each end.
PISTES = [(1, 3, 7, 5), (4, 5, 7, 6), (0, 1, 5, 7), (5, 7, 3, 1), (2, 3, 7, 5), (3, 7, 5, 4)]
LUNGE = [(5, 1, 3, 2), (7, 5, 4, 0), (3, 7, 6, 4)]  # each goes in at its own wound
WOUNDS = [(5,), (7, 0), (3, 7, 2, 6)]


def setup(cube):
    x, y, z = cube.xyz.T
    # A foil is one strip of each beam, not the whole beam: the outermost pair
    thin = np.zeros(cube.n, bool)
    for part in cube.runs:
        p = cube.xyz[part].mean(axis=0)
        out = np.sort(np.abs(p))[1:]
        thin[part] = out.min() > 1.22 and not cube.corners[part.start]
    thin |= np.asarray(cube.corners) & (np.sort(np.abs(cube.xyz), axis=1)[:, 1] > 1.22)

    def line(path):
        """Lights along a path of corners, and how far along they are in edges."""
        ids, far = [], []
        for i, (a, b) in enumerate(zip(path, path[1:])):
            idx, along = cube.route(a, b)
            ids.append(idx), far.append(along + i)
        ids, far = np.concatenate(ids), np.concatenate(far).astype(np.float32)
        return ids, far, thin[ids]

    # How far blood has to run along the beams from each corner, in edges, with every strip at its own pace
    run = np.zeros(cube.n)
    for part in cube.runs:
        run[part] = cube.rng.random()
    walk = np.abs(cube.xyz[:, None] - cube.corner_xyz[None]).sum(axis=2) / 2.62
    walk = (walk * (0.86 + 0.34 * run[:, None])).astype(np.float32)
    drip = ((1 - cube.xyz01[:, 1]) * (0.7 + 0.7 * run)).astype(np.float32)
    return {"hero": Hero("lead", 260, 1100), "bass": Hero("bass", 45, 260), "score": Score(), "at": Place(cube),
            "pistes": [line(p) for p in PISTES], "lunges": [line(p) for p in LUNGE], "walk": walk, "drip": drip,
            "strand": run, "piste": 0, "turn": 1, "meet": 1.5, "to": 1.5, "gap": 0.5, "tick": 0.0, "ticked": 1.5,
            "hits": 0, "fresh": 9.0, "wound": 0, "bleed": 99.0, "since": 0.0, "wet": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    b = st["bass"].hear(f.audio, ear, f.dt, s.span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["bleed"], st["wet"], st["tick"] = 99.0, 0.0, 0.0
    storm = s.storm > 0.5
    still = s.calm > 6 and not storm

    # --- the drop: a lunge, and then the wound --------------------------------------------------
    if s.drop:
        st["wound"], st["bleed"], st["wet"] = (s.drops - 1) % 3, 0.0, 1.0
    elif storm and st["bleed"] > 32 and ear.beat:  # a new hit every eight bars
        st["wound"], st["bleed"], st["wet"] = (st["wound"] + 1) % 3, 0.0, 1.0
    st["bleed"] = min(99.0, st["bleed"] + beats * (0.6 + 0.8 * b.level))
    st["wet"] += ((1.0 if storm else 0.0) - st["wet"]) * (1 - np.exp(-beats / (0.3 if storm else 3.0)))
    bleed = st["bleed"]
    if st["wet"] > 0.02 and bleed < 90:
        wound = st["wound"]
        if wound == 2:
            far, pace = st["drip"], 1.45 / 28
        else:
            far, pace = st["walk"][:, WOUNDS[wound]].min(axis=1), (3.3 if wound == 0 else 2.0) / 34
        front = 0.10 + bleed * pace
        behind = front - far
        # The front is wet and bright. Behind it the beams drain to a few dark strands.
        lip = np.clip(1 - behind / 0.34, 0, 1) * (behind > 0)
        body = (behind > 0) * np.clip(1.15 - behind / 1.1, 0, 1) * (st["strand"] < 0.62)
        beat = 0.55 + 0.45 * ear.thump
        rgb += c["artery"] * (lip * st["wet"] * alive * (1.0 + 0.3 * b.level))[:, None]
        rgb += c["vein"] * (body * (1 - lip) * st["wet"] * 1.5 * beat * alive)[:, None]
        rgb += c["artery"] * (body * (1 - lip) * st["wet"] * (0.08 + 0.55 * b.level * ear.thump) * alive)[:, None]
    rgb *= s.light

    # --- the bout ----------------------------------------------------------------------------------
    st["since"] += beats
    st["tick"] *= np.exp(-beats / 0.35)
    if (h.note or b.note and not still) and st["since"] > 0.45 and not still:
        st["since"] = 0.0
        st["hits"] += 1
        if st["hits"] % 9 == 0:  # break, and square up somewhere else
            st["piste"] = (st["piste"] + 1) % len(PISTES)
            st["meet"], st["to"], st["gap"] = 1.5, 1.5, 0.7
        else:  # the one with the right of way comes forward, twice, then the other answers
            if st["hits"] % 3 == 0:
                st["turn"] = -st["turn"]
            st["to"] = float(np.clip(st["to"] + st["turn"] * (0.28 + 0.35 * h.level), 0.45, 2.55))
            st["gap"] = 0.0
            st["tick"], st["ticked"] = 1.0, st["to"]
    st["meet"] += (st["to"] - st["meet"]) * (1 - np.exp(-beats / 0.12))
    st["gap"] += ((0.0 if still else 0.34) - st["gap"]) * (1 - np.exp(-beats / (3.0 if still else 1.2)))
    if still:
        st["to"] += (1.5 - st["to"]) * (1 - np.exp(-beats / 4))
    ids, far, thin = st["pistes"][st["piste"]]
    shake = (0.012 + 0.03 * st["tick"]) * np.sin(TAU * 2.2 * f.t) + 0.02 * np.sin(TAU * 0.31 * f.t)
    left, right = st["meet"] - st["gap"] / 2 + shake, st["meet"] + st["gap"] / 2 + shake
    size = 1.15 if not still else 0.55
    a, d = left - far, far - right  # behind each point
    blade = np.maximum((a > 0) * np.clip((size - a) * 8, 0, 1), (d > 0) * np.clip((size - d) * 8, 0, 1)) * thin
    tip = np.maximum((a > -0.02) * (a < 0.09), (d > -0.02) * (d < 0.09))
    much = (1 - 0.35 * storm) * alive * s.hero_light
    rgb[ids] *= 1 - 0.8 * np.maximum(blade, tip)[:, None]
    rgb[ids] += c["artery"] * ((0.55 * blade + 0.65 * tip) * (0.7 + 0.5 * h.level) * much)[:, None]
    clash = np.clip(1.5 - np.abs(far - st["ticked"]) / 0.09, 0, 1) * st["tick"]
    rgb[ids] += c["spark"] * (clash * 1.1 * alive * s.hero_light)[:, None]
    if still:  # one held point, where they touch
        held = (np.abs(far - st["meet"] - shake) < 0.05) * min(1.0, (s.calm - 6) / 8)
        rgb[ids] += c["spark"] * (held * (0.35 + 0.4 * h.level) * alive * s.hero_light)[:, None]

    # --- the lunge itself: a white-pink line straight through, gone in two beats -----------------------
    if storm and bleed < 3:
        ids, far, _ = st["lunges"][st["wound"]]
        t = bleed / 0.45 * 3
        shaft = (far < t) * np.exp(-np.maximum(bleed - 0.4, 0) / 0.5)
        point = np.clip(1.5 - np.abs(far - min(t, 3)) / 0.12, 0, 1) * np.exp(-bleed / 0.8)
        rgb[ids] += (c["spark"] * (0.9 * point + 0.25 * shaft)[:, None] + c["artery"] * (shaft * 0.9)[:, None]) * alive
