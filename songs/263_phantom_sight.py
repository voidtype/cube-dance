"""A ghost you only see as missing light. Thin violet lines are strung on the frame, and a dark ball
haunts them: whatever it passes is wiped out, and grows back only a few beats behind it. Each note of the
lead makes it lunge, and calls up a pale splinter on the next post round, as high as the note is.
Intro: one post, then a stair, a face, being eaten. After the first drop two veils turn through each other,
green where they cross. In the deep breakdown the ghost itself shows, a cold outline like an eye in the dark.
Every drop starts black, then one hard solid stands still for a beat before it comes apart:
1 a bite out of a corner, 2 two green sheets in a cross, 3 three claw marks, 4 a green box and a violet ball
that burn pale where they meet. Odd choruses eat the lines, even ones see only what's inside the ghosts.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, box, turned

API = 1
SONG = {"title": "Phantom Sight", "artist": "KOAN Sound", "bpm": 135.0, "seconds": 288}
SWATCHES = {"violet": "#8420ff", "deep": "#4a10e0", "raw": "#ffd9f2", "sight": "#18ffb0"}
KNOBS = {"ghost": Knob(1.0, 0.5, 1.6), "wake": Knob(1.0, 0.2, 2.5)}
PADS = {"burst": Pad("fire", "raw"), "sight": Pad("hold", "sight")}
PACK = 4


def setup(cube):
    at = Place(cube)
    # Which strip of its edge or corner each light is on, so a line can be one strip thin
    rank, seen = np.zeros(cube.n, int), {}
    for part in cube.runs:
        key = (bool(at.corner[part.start]), int(at.near[part.start] if at.corner[part.start] else at.edge[part.start]))
        rank[part] = seen.get(key, 0)
        seen[key] = rank[part.start] + 1
    axis = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    along = np.take_along_axis(cube.xyz, axis[:, None], 1)[:, 0]
    x, y, z = at.x, at.y, at.z
    # The ways the lines can be strung: a stair of three edges, two rings, four posts, one face and its far rail,
    # and the sparse ones: one post, and two rails that are as far apart as they can be
    sets = np.stack([np.isin(at.edge, (0, 1, 2)), np.isin(at.edge, (2, 4)), axis == 1, np.isin(at.edge, (3, 4, 8, 9)),
                     axis != 1, np.isin(at.edge, (0, 1, 2, 5, 6, 8)), (z > 0.8), np.ones(cube.n, bool),
                     at.edge == 0, np.isin(at.edge, (8, 10))])
    return {"at": at, "hero": Hero("lead", 330, 900), "score": Score(), "walk": Walkers(cube, PACK),
            "xyz": cube.xyz.astype(np.float32), "r0": np.linalg.norm(cube.xyz, axis=1), "rank": rank,
            "along": along.astype(np.float32), "sets": sets.astype(np.float32), "where": None,
            "post": np.where(axis == 1, at.quarter, -1), "high": np.zeros(4), "glow": np.zeros(4), "slot": 0, "turn": 0.0,
            "gone": np.full(cube.n, 99.0, np.float32), "lunge": 0.0, "burst": 99.0, "flow": 0.0, "kick": 0.0}


def sheet(xyz, yaw, pitch, roll):
    """Metres from every light to a flat sheet that has been turned."""
    up = turned(np.eye(3, dtype=np.float32), yaw, pitch, roll)[:, 1]
    return xyz @ up


def solids(kind, b, xyz):
    """The two shapes of a drop, as metres from every light. They hold for a beat, then come apart."""
    go = max(0.0, b - 1)
    if kind == 0:  # a bite out of one corner, that spreads
        d = ball(xyz - np.array([1.2, 1.2, 1.2], np.float32), 2.35 + 0.75 * go)
        return d if go == 0 else np.maximum(d, -d - 0.75), None
    if kind == 1:  # two sheets in a cross, that shut like a lid
        lean = 0.72 - 0.17 * go
        return (np.abs(sheet(xyz, 0.5, 0.0, lean)) - 0.38 + 0.05 * go, np.abs(sheet(xyz, 0.5, 0.0, -lean)) - 0.38 + 0.05 * go)
    if kind == 2:  # three claw marks, that rake down and leave only their edges
        y = sheet(xyz, 0.4, 0.25, 0.62) + 0.55 * go
        d = np.abs((y + 0.55) % 1.1 - 0.55) - 0.27
        return d if go == 0 else np.abs(d) - 0.09, None
    return (box(turned(xyz, 0.4 + 0.5 * go, 0.3, 0.2, (-0.6, 0.4, 0.3)), *(1.35 - 0.1 * go,) * 3),
            ball(xyz - np.array([0.75 - 0.5 * go, -0.7 + 0.45 * go, 0.6], np.float32), 1.92 - 0.2 * go))


def render(f, rgb):
    st = f.state
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    beats = f.dt / s.span
    if f.discontinuity:
        st["gone"][:] = 99.0
        st["where"], st["burst"] = None, 99.0
    if h.note:
        st["lunge"] = 1.0
        st["slot"] = (st["slot"] + 1) % 4
        st["high"][st["slot"]] = 2.1 * np.clip(h.pitch, 0, 1) - 1.05
        st["glow"][st["slot"]] = 1.0
    if s.ear.kick:
        st["kick"] = 1.0
    if s.drop or f.pad["burst"].pressed:
        st["burst"] = 0.0
    st["lunge"] *= np.exp(-beats / 0.35)
    st["kick"] *= np.exp(-beats / 0.3)
    st["burst"] += beats
    st["glow"] *= np.exp(-beats / 0.6)
    st["turn"] += beats
    storm = s.storm > 0.6
    kind, eight = (s.drops - 1) % 4, int(min(s.since, 900) // 8)
    calm = s.calm > 4 and not storm
    seeing = f.pad["sight"].held or storm and s.drops > 0 and s.drops % 2 == 0

    # The pack walks the frame, cutting corners like something with no bones
    pace = 0.05 if calm else 0.30 if storm else 0.13
    st["walk"].move(beats * (pace + 1.1 * st["lunge"]) * np.array([1, 0.8, 1.15, 0.9]))
    goal = st["walk"].at
    if st["where"] is None:
        st["where"] = goal.copy()
    st["where"] += (goal - st["where"]) * (1 - np.exp(-beats / 0.35))
    deep = not storm and s.drops % 4 == 2  # the long breakdown: one huge ghost, seen from outside
    count = 1 if calm or deep else PACK if seeing else 3 if storm else 1 + min(1, s.opened // 64)
    size = (1.15 if calm or deep else 0.75 if seeing else 0.52 if storm else 0.68) * f.knob["ghost"] * (1 + 0.35 * st["kick"] * (not calm))
    near = np.full(len(rgb), 9.0, np.float32)
    for spot in st["where"][:count]:
        d = st["xyz"] - spot.astype(np.float32)
        near = np.minimum(near, np.sqrt(np.einsum("ij,ij->i", d, d)))
    near -= size
    b = st["burst"]
    one = two = None
    if b < 4:
        one, two = solids(kind, b, st["xyz"])
        near = np.minimum(near, one if two is None else np.minimum(one, two))
    gone = st["gone"]
    gone += beats
    gone[near < 0] = 0.0
    wake = (0.6 if storm else 1.2) * f.knob["wake"]
    there = (gone > wake).astype(np.float32)

    # The lines
    if storm:
        pick = (7, 6, 3, 5)[eight % 4]
        thin = st["rank"] < 9
    elif deep:
        pick, thin = (9, 8, 1)[int(st["turn"] // 32) % 3], st["rank"] % 3 != 1
    elif calm:
        pick, thin = (6, 9, 0, 8)[int(st["turn"] // 32) % 4], st["rank"] % 3 != 1
    elif not s.drops:
        pick = (8, 1, 0, 6, 3)[s.opened // 32 % 5]
        thin = (st["rank"] % 3 != 1) | (s.opened > 64)
    else:
        pick, thin = (0, 1, 6)[s.scene % 3], st["rank"] % 3 != 1
    line = st["sets"][pick] * thin
    st["flow"] = (st["flow"] + beats * (0.5 if storm else 0.12)) % 1.0
    if not calm:  # the bass frays each line into dashes that stream
        gap = (0.3 if storm else 0.2) * min(1.0, s.ear.rumble)
        line = line * ((st["along"] / 0.52 + st["flow"]) % 1.0 >= gap)
    c = f.colour
    bright = 0.6 if calm else 0.7 + 0.3 * st["kick"]
    bright *= 1 - 0.35 * h.shine
    alive = 0.45 + 0.55 * min(1.0, f.energy * 2.5)
    veil = not storm and s.drops % 2 == 1
    if b < 4:
        # The drop: one stark solid and nothing else for a beat, then the lines come back round it
        hit = 1.0 if b < 1 else 0.45 + 0.55 * st["kick"]
        if two is None:
            rgb[one < 0] += hit * c["raw"]
        else:
            rgb[(one < 0) & (two >= 0)] += hit * c["sight"]
            rgb[(two < 0) & (one >= 0)] += hit * c["sight" if kind == 1 else "violet"]
            rgb[(one < 0) & (two < 0)] += hit * c["raw"]
        if b > 1 and not seeing:
            rgb += (line * there * bright * alive)[:, None] * c["violet"]
    elif seeing:
        # Only what's inside a ghost can be seen: every strip of it, in hard slices
        body = (near < 0) & ((st["along"] / 0.17 - 2 * st["flow"]) % 1.0 < 0.7)
        pulse = (0.55 + 0.45 * st["kick"]) * alive
        if kind == 3:  # by now a sheet of the old violet sweeps through them, pale where it finds one
            cut = np.abs(sheet(st["xyz"], 0.10 * st["turn"], 0.0, 0.9)) < 0.42
            rgb[cut & (near >= 0)] += pulse * c["violet"]
            rgb[cut & (near < 0)] += pulse * c["raw"]
            body &= ~cut
        rgb[body] += pulse * c["sight"]
    elif deep:
        # The thing itself, one outline inside another like an eye, drifting over a few threads
        eye = (np.abs(near) < 0.10) | (np.abs(near + 0.55) < 0.06)
        rgb += (eye * (0.5 + 0.5 * h.level) * alive)[:, None] * c["sight"]
        rgb += (line * (near > 0.10) * there * 0.45 * alive)[:, None] * c["deep"]
    elif veil:
        # Two sheets turn through each other, green where they cross, and the ghost still eats them
        a = np.abs(sheet(st["xyz"], 0.4, 0.0, 0.055 * st["turn"])) < 0.24
        o = np.abs(sheet(st["xyz"], 1.3, 0.9 - 0.04 * st["turn"], 0.0)) < 0.24
        rgb += ((a ^ o) * thin * there * bright * 0.8 * alive)[:, None] * c["deep" if s.drops % 4 == 1 else "violet"]
        rgb += ((a & o) * there * bright * alive)[:, None] * c["sight"]
    else:
        if storm and kind == 2:  # the claws stay: dark scars that rake down through the lines
            rake = (sheet(st["xyz"], 0.4, 0.25, 0.62) + 0.14 * st["turn"]) % 1.1
            line = line * (rake > 0.42)
            rgb += ((rake < 0.09) * (0.35 + 0.65 * st["kick"]) * alive)[:, None] * c["raw"]
        tint = c["deep"] + (c["violet"] - c["deep"]) * (0.3 if calm else 1.0)
        rgb += (line * there * bright * alive)[:, None] * tint
    rgb *= s.light

    # The hero: each note is a pale splinter on the next post, as high as it's pitched, that lasts as it's held
    if b > 1:
        st["glow"][st["slot"]] = max(st["glow"][st["slot"]], 0.9 * h.level * h.on)
        for post in range(4):
            if st["glow"][post] > 0.04:
                mark = (st["post"] == post) & (np.abs(st["xyz"][:, 1] - st["high"][post]) < 0.12 + 0.16 * st["glow"][post])
                light = st["glow"][post]
                rgb[mark] = rgb[mark] * (1 - light) + light * s.hero_light * c["raw"]
    # and the ends the ghost has just bitten through burn with it
    if b > 4 and not seeing and not deep:
        glow = max(h.shine * h.level, st["lunge"])
        ends = (near >= 0) & (near < 0.06 + 0.1 * st["lunge"]) & (line > 0) & (not veil)
        rgb += (ends * glow * s.hero_light)[:, None] * c["raw"]
