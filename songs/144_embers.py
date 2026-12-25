"""The end of a bonfire. The frame is broken into two hundred lumps of charcoal, and each lump really
holds heat: it glows when something hot touches it and then cools through gold, orange and red to black.

The hero, the clear lead, is somebody blowing on the fire: each note sends a breath rolling over the bed
and one fat spark wandering up a post and off along the roof, higher notes further. The intro is a single
smouldering corner that slowly catches its neighbours. In the breakdown the bed breathes in and out and
cold ash sinks past it. At the drop somebody kicks the fire: the whole bed leaves the floor, flips over in
the air like a pancake and slaps down four beats later, trailing cooling coals. Later come crossed logs,
a pair of bellows, and from the second drop a bed that snaps in half and a climbing whorl. Snares light
the little blue flames that real coals have.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, box, slab, turned

API = 1
SONG = {"title": "Embers", "artist": "Comet, Curious Mind", "bpm": 174, "seconds": 194}
SWATCHES = {"coal": "#6e0600", "ember": "#ff2a00", "gold": "#ff9a1c", "spark": "#fff0c0",
            "gas": "#1450ff", "ash": "#7a78b8"}
KNOBS = {"heat": Knob(1.0, 0.4, 1.5), "sparks": Knob(1.0, 0.0, 1.5)}
PADS = {"kick the fire": Pad("fire", "gold"), "blow": Pad("fire", "spark")}
LUMPS, FLOOR = 210, -1.3
TOSS, LOGS, BELLOWS, SNAP, WHORL = range(5)
ACTS = ((TOSS, LOGS, BELLOWS, TOSS), (SNAP, WHORL, TOSS, BELLOWS), (TOSS, SNAP, LOGS, WHORL))


def setup(cube):
    rng, xyz = cube.rng, np.asarray(cube.xyz, np.float32)
    # Pick lumps spread out from each other, then give every light to its nearest one
    pick = [int(rng.integers(cube.n))]
    gap = np.linalg.norm(xyz - xyz[pick[0]], axis=1)
    for _ in range(LUMPS - 1):
        pick.append(int((gap * (0.75 + 0.25 * rng.random(cube.n))).argmax()))
        gap = np.minimum(gap, np.linalg.norm(xyz - xyz[pick[-1]], axis=1))
    far = np.linalg.norm(xyz[:, None] - xyz[pick][None], axis=2)
    two = np.partition(far, 1, axis=1)[:, :2]
    # Eight ways up: half a floor edge, a post, then along the roof
    ways = []
    for c in (0, 1, 4, 5):
        for turn in (1, 4):
            parts = [cube.route(c ^ turn, c), cube.route(c, c | 2), cube.route(c | 2, (c | 2) ^ turn ^ 5)]
            ways.append((np.concatenate([p[0] for p in parts]),
                         np.concatenate([p[1] + i for i, p in enumerate(parts)]).astype(np.float32)))
    return {"hero": Hero("lead", 420, 1050), "score": Score(), "lump": far.argmin(axis=1),
            "whole": np.clip((two[:, 1] - two[:, 0]) / 0.03, 0, 1) * (0.85 + 0.15 * rng.random(cube.n)),
            "mid": xyz[pick], "own": rng.random(LUMPS), "heat": np.zeros(LUMPS), "ways": ways, "rng": rng,
            "breaths": [], "sparks": [], "blow": 0, "hits": 0, "clock": 0.0, "gas": 0.0, "side": 0, "flight": -1,
            "kicked": 99.0, "bellows": np.zeros(2), "corners": np.asarray(cube.corner_xyz), "low": xyz[:, 1] < -0.75,
            "xyz": xyz, "lane": rng.random(len(cube.runs)), "runs": cube.runs, "pads": 99.0}


def throw(st, count, reach, size=0.05, way=None):
    for _ in range(count):
        w = int(st["rng"].integers(8)) if way is None else way
        st["sparks"].append([w, 0.7 + 0.3 * st["rng"].random(), reach * (0.7 + 0.3 * st["rng"].random()), 0.0,
                             size, 6.28 * st["rng"].random()])
    room = 5 if st["score"].storm > 0.6 else 8
    for old in st["sparks"][:-room]:  # the oldest wink out to make room
        old[2] = min(old[2], old[1] - 0.8)
    del st["sparks"][:-14]


def render(f, rgb):
    st, c, mid, own = f.state, f.colour, f.state["mid"], f.state["own"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["sparks"].clear(), st["breaths"].clear()
        st["heat"][:] = 0
        st["flight"] = -1
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    st["pads"] += beats
    clock, storm, calm = st["clock"], s.storm, 1 - s.drive
    if f.pad["kick the fire"].pressed:
        st["pads"] = 0.0
    kicked = st["pads"] < 16
    since = st["pads"] if kicked else s.since

    # --- the breath: every note blows across the bed from the next corner
    if h.note or f.pad["blow"].pressed:
        st["blow"] += 1
        k = (0, 5, 1, 4)[st["blow"] % 4]
        st["breaths"] = st["breaths"][-3:] + [[st["corners"][k], 0.0]]
        throw(st, 1, 1.4 + 1.4 * h.pitch, 0.10, 2 * (0, 3, 1, 2)[st["blow"] % 4] + st["blow"] // 4 % 2)
    # How far the fire has caught: one corner at first, all of the floor by the first drop
    caught = 0.75 + 0.95 * min(3.0, s.opened / 24) if not s.drops else 5.0
    from_first = np.linalg.norm(mid - st["corners"][0], axis=1)
    bed = (mid[:, 1] < FLOOR + 0.26 + 0.12 * own) * (from_first < caught)
    pulse = 0.5 - 0.5 * np.cos(clock * np.pi / 8)  # out and in over four bars
    want = bed * (0.24 + 0.22 * own + (0.30 * pulse + 0.12 * h.level) * calm) * (1 - 0.9 * storm)
    want = np.where(own < 0.3, 0, want)  # some lumps have gone out for good
    add = np.zeros(LUMPS)
    for b in st["breaths"]:
        b[1] += 1.5 * beats
        front = np.linalg.norm(mid - b[0], axis=1) - b[1]
        add = np.maximum(add, bed * (np.abs(front) < 0.2) * (1.0 - 0.18 * b[1]) * (1 - 0.6 * storm))
    st["breaths"] = [b for b in st["breaths"] if b[1] < 4]
    # A kick settles the pile: a different handful of coals flares each time
    if ear.beat and s.drive > 0.4:
        st["hits"] += 1
        flare = (own * 7 + st["hits"] * 3).astype(int) % 7 < 2
        add = np.maximum(add, bed * flare * (0.85 - 0.6 * storm))

    # --- the drop: the bed itself takes off
    mode = -1
    if s.drops and storm > 0.7 or kicked:
        act = ACTS[max(0, s.drops - 1) % 3]
        mode = TOSS if kicked else act[int(s.scene) % 4]
        if mode == TOSS:
            n, ph = int(since // 4), since % 4 / 4
            up = FLOOR + 2.75 * 4 * ph * (1 - ph)
            flip = np.pi * ph * (1 if n % 2 else -1)
            p = turned(mid, yaw=(n % 4) * np.pi / 2 + 0.4 * ph, roll=flip, at=(0, up, 0))
            hot = slab(p, 0.23) < 0
            if n != st["flight"]:  # it slapped down and is off again
                st["flight"] = n
                throw(st, 3, 2.4)
                hot = hot | (bed > 0)
        elif mode == LOGS:
            roll = 0.6 + 0.16 * np.sin(clock * np.pi / 8)
            yaw = clock * np.pi / 16
            one = box(turned(mid, yaw=yaw, roll=roll), 0.34, 2.4, 0.9)
            two = box(turned(mid, yaw=yaw, roll=-roll - 0.5), 0.34, 2.4, 0.9)
            turn = st["hits"] % 2
            hot = ((one if turn else two) < 0) * 1.0 + ((two if turn else one) < 0) * 0.42
        elif mode == BELLOWS:  # two corners across from each other, squeezed by kick and snare
            st["bellows"] *= np.exp(-beats / 0.9)
            if ear.beat:
                st["bellows"][0] = 1
            if ear.snap:
                st["bellows"][1] = 1
            a = (0, 1, 4, 5)[int(clock // 16) % 4]
            hot = np.zeros(LUMPS)
            for k, size in zip((a, a ^ 7), st["bellows"]):
                gap = np.abs(mid - st["corners"][k]).max(axis=1)
                hot = np.maximum(hot, gap < 0.35 + 1.75 * size)
        elif mode == SNAP:  # two halves of the bed, standing up and wheeling apart
            a = clock * np.pi / 8
            apart = 0.25 + 0.75 * abs(np.sin(clock * np.pi / 16))
            p = turned(mid, yaw=a * 0.5, roll=a)
            hot = (np.abs(np.abs(p[:, 1]) - apart) < 0.2) * np.where((p[:, 0] > 0) == (p[:, 1] > 0), 1.0, 0.0)
        else:  # the draught winds the coals up in two arms
            arm = (np.arctan2(mid[:, 2], mid[:, 0]) / np.pi + 0.55 * mid[:, 1] - clock / 8) % 1.0
            hot = arm < 0.21
        add = np.maximum(add, hot * (0.72 + 0.33 * ear.thump) * max(storm, kicked))
    else:
        st["flight"] = -1
    cool = (2.4 if calm > 0.5 else 1.3) - 0.75 * storm
    heat = st["heat"] = np.maximum(add, want + (st["heat"] - want) * np.exp(-beats * (0.8 + 0.5 * own) / cool))
    temp = np.clip(heat * f.knob["heat"], 0, 1.15)
    glow = np.empty((LUMPS, 3))
    ramp = np.array([0 * c["coal"], c["coal"] * 0.55, c["ember"] * 0.85, c["gold"], c["gold"] * 0.6 + c["spark"] * 0.4])
    for i in range(3):
        glow[:, i] = np.interp(temp, (0.16, 0.28, 0.55, 0.9, 1.15), ramp[:, i])
    glow *= (1 - 0.35 * h.shine * storm) * alive
    rgb += glow[st["lump"]] * st["whole"][:, None]

    # --- blue gas flames lick up from two corners on the snare
    st["gas"] *= np.exp(-beats / 0.45)
    if ear.snap and s.drive > 0.4:
        st["gas"], st["side"] = 1.0, st["side"] + 1
    if st["gas"] > 0.03:
        k = (0, 5, 1, 4)[st["side"] % 4]
        q = st["xyz"] - st["corners"][k]
        lick = (np.hypot(q[:, 0], q[:, 2]) < 0.34 * (1 - q[:, 1] / 1.15)) * (q[:, 1] < 1.15 * st["gas"])
        rgb[lick] = rgb[lick] * 0.15 + c["gas"] * (1.1 * st["gas"] ** 0.5 * alive)

    # --- ash sinks when the fire is left alone
    ash = calm * alive * (s.calm > 4)
    if ash > 0.02:
        lane = st["lane"]
        for i in np.flatnonzero(lane < 0.4):
            y = 1.3 - 3.2 * ((clock / 20 + lane[i] * 17) % 1.0)
            part = st["runs"][i]
            fleck = np.abs(st["xyz"][part, 1] - y - 0.1 * np.sin(5 * st["xyz"][part, 0] + clock / 3)) < 0.05
            rgb[part] += c["ash"] * (0.7 * ash * fleck)[:, None]
    rgb *= s.light

    # --- the sparks, on top of everything
    for sp in st["sparks"]:
        sp[3] += beats
        left = sp[2] + 0.4 - (sp[1] - 0.7)
        sp[1] += beats * (0.36 + 0.24 * storm) * (1 + 0.8 * np.sin(sp[3] * 2.6 + sp[5]))  # it dawdles, then darts
        life = np.clip(left / 0.5, 0, 1)
        where, along = st["ways"][sp[0]]
        d = sp[1] - along
        tail = np.where(d > 0, np.clip(1 - d / (3.5 * sp[4]), 0, 1) ** 2 * 0.6, 0) * life
        head = (np.abs(d) < sp[4] / 2) * life
        power = f.knob["sparks"] * s.hero_light
        rgb[where] = np.maximum(rgb[where], (c["spark"] * head[:, None] + c["gold"] * tail[:, None]) * power)
    st["sparks"] = [q for q in st["sparks"] if q[1] < min(2.98, q[2] + 1.1)]
