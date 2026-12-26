"""The end of a bonfire. The frame is broken into two hundred lumps of charcoal, and each lump really
holds heat: it glows when something hot touches it and then cools through gold, orange and red to black.

The hero, the clear lead, is somebody blowing on the fire: each note sends a breath rolling over the bed
and one fat spark wandering up a post and off along the roof, higher notes further. The intro is a single
smouldering corner that slowly catches its neighbours. Before a drop the fire is starved back into its
corner and goes black. Then it is kicked: first one white-hot corner blown open, next time two opposite
corners at once, last two burning logs slammed across each other, blue where they cross. After the kick the
bed flips through the air like a pancake; later come crossed logs, bellows, a bed that snaps in half, a
climbing whorl and a rake of two sheets. Between choruses the coals are dead and a thin burning line eats
along the dark frame, gold with a blue lip, and the second time two of them cross. Snares light blue flames.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, box, slab, turned

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "Embers", "artist": "Comet, Curious Mind", "bpm": 174, "seconds": 194}
SWATCHES = {"coal": "#6e0600", "ember": "#ff2a00", "gold": "#ff9a1c", "spark": "#fff0c0",
            "gas": "#1450ff", "ash": "#7a78b8"}
KNOBS = {"heat": Knob(1.0, 0.4, 1.5), "sparks": Knob(1.0, 0.0, 1.5)}
PADS = {"kick the fire": Pad("fire", "gold"), "blow": Pad("fire", "spark")}
LUMPS, FLOOR = 210, -1.3
TOSS, LOGS, BELLOWS, SNAP, WHORL, RAKE = range(6)
ACTS = ((TOSS, LOGS, BELLOWS, TOSS), (SNAP, WHORL, TOSS, LOGS, RAKE, BELLOWS), (RAKE, TOSS, WHORL, SNAP))
HOMES = (0, 5, 4)  # the corner the fire is starved back to


def setup(cube):
    rng, xyz = cube.rng, np.asarray(cube.xyz, np.float32)
    # Pick lumps spread out from each other, then give every light to its nearest one
    pick = [int(rng.integers(cube.n))]
    gap = np.linalg.norm(xyz - xyz[pick[0]], axis=1)
    for _ in range(LUMPS - 1):
        pick.append(int((gap * (0.75 + 0.25 * rng.random(cube.n))).argmax()))
        gap = np.minimum(gap, np.linalg.norm(xyz - xyz[pick[-1]], axis=1))
    far = np.sqrt(np.maximum(0, (xyz**2).sum(1)[:, None] + (xyz[pick]**2).sum(1) - 2 * xyz @ xyz[pick].T))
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
            "xyz": xyz, "lane": rng.random(len(cube.runs)), "runs": cube.runs, "pads": 99.0, "burn": 0.0,
            "gaps": np.linalg.norm(xyz[:, None] - np.asarray(cube.corner_xyz)[None], axis=2).astype(np.float32)}


def throw(st, count, reach, size=0.05, way=None):
    for _ in range(count):
        w = int(st["rng"].integers(8)) if way is None else way
        st["sparks"].append([w, 0.7 + 0.3 * st["rng"].random(), reach * (0.7 + 0.3 * st["rng"].random()), 0.0,
                             size, 6.28 * st["rng"].random()])
    room = 4 if st["score"].storm > 0.6 else 2 if st["score"].drops > 1 else 3
    for old in st["sparks"][:-room]:  # the oldest wink out to make room
        old[2] = min(old[2], old[1] - 0.8)
    del st["sparks"][:-9]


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
    # How far the fire has caught: one corner at first, most of the floor by the first drop. After that it
    # dies back between choruses, and before each drop it is starved into its corner.
    verse = float(np.clip((0.7 - storm) / 0.15, 0, 1)) if s.drops and not kicked else 0.0
    caught = 0.75 + 2.0 * min(1.0, s.opened / 88) if not s.drops else 5.0 - 3.4 * verse
    if s.togo < 16:
        caught = min(caught, 0.55 + 0.13 * s.togo)
    from_home = np.linalg.norm(mid - st["corners"][HOMES[s.drops % 3]], axis=1)
    bed = (mid[:, 1] < FLOOR + 0.26 + 0.12 * own) * (from_home < caught)
    pulse = 0.5 - 0.5 * np.cos(clock * np.pi / 8)  # out and in over four bars
    want = bed * (0.24 + 0.22 * own + (0.30 * pulse + 0.12 * h.level) * calm) * (1 - 0.9 * storm) * (1 - (0.35 if s.drops < 2 else 1.0) * verse)
    want = np.where(own < 0.36, 0, want)  # some lumps have gone out for good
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
        add = np.maximum(add, bed * flare * (0.7 - 0.45 * storm))

    # --- the drop: the bed itself takes off
    mode = -1
    cross = np.zeros(LUMPS, bool)  # coals held by two solids at once burn blue
    burst = since < 1.0 and (kicked or s.drops > 0)
    if s.drops and storm > 0.7 or kicked:
        act = ACTS[max(0, s.drops - 1) % 3]
        mode = TOSS if kicked else act[int(s.scene) % len(act)]
        if burst:  # the kick itself: hard-edged, a white-hot core in a red rim, everything else black
            kind = st["blow"] % 3 if kicked else (s.drops - 1) % 3
            grow = 0.5 * since
            if kind == 0:
                deep = 2.55 + grow - np.linalg.norm(mid - st["corners"][5], axis=1)
            elif kind == 1:
                deep = 1.9 + grow - np.linalg.norm(mid[:, None] - st["corners"][[1, 6]], axis=2).min(axis=1)
            else:
                one = 0.6 + grow - np.abs(mid[:, 1] + mid[:, 2])
                two = 0.6 + grow - np.abs(mid[:, 0] - mid[:, 2])
                deep, cross = np.maximum(one, two), np.minimum(one, two) > 0.2
            hot = np.where(deep > (0.3 if kind == 2 else 0.65), 1.0, np.where(deep > 0, 0.5, 0.0))
            st["flight"] = 0
        elif mode == TOSS:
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
            cross = (one < 0) & (two < 0)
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
        elif mode == RAKE:  # two sheets dragged through the pile, out and back, at right angles
            a = np.cos(clock * np.pi / 8)
            one = np.abs(mid[:, 0] + 0.45 * mid[:, 1] - 1.55 * a) < 0.2
            two = np.abs(mid[:, 2] - 0.45 * mid[:, 1] - 1.55 * np.sin(clock * np.pi / 8)) < 0.2
            hot, cross = one | two, one & two
        else:  # the draught winds the coals up in two arms
            arm = (np.arctan2(mid[:, 2], mid[:, 0]) / np.pi + 0.55 * mid[:, 1] - clock / 8) % 1.0
            hot = arm < 0.21
        add = np.maximum(add, hot * (1.15 if burst else (0.72 + 0.33 * ear.thump) * max(storm, kicked)))
    else:
        st["flight"] = -1
    # Between choruses: the bed is all but dead and one thin burning line eats along the frame
    st["burn"] = st["burn"] + beats if verse > 0 else 0.0
    lines = []
    if verse > 0:
        lap = int(st["burn"] // 24)
        reach = 0.15 + 4.3 * (st["burn"] % 24) / 24
        a = (HOMES[s.drops % 3] + 3 * lap) % 8
        for k in (a, a ^ 7)[:min(2, s.drops)]:
            lines.append(st["gaps"][:, k] - reach)
            back = reach - np.linalg.norm(mid - st["corners"][k], axis=1)
            add = np.maximum(add, 0.36 * verse * (back > 0) * (back < 0.4))
    cool = (2.4 if calm > 0.5 else 1.3) - 0.75 * storm
    heat = st["heat"] = np.maximum(add, want + (st["heat"] - want) * np.exp(-beats * (0.8 + 0.5 * own) / cool))
    temp = np.clip(heat * f.knob["heat"], 0, 1.15)
    glow = np.empty((LUMPS, 3))
    ramp = np.array([0 * c["coal"], c["coal"] * 0.55, c["ember"] * 0.85, c["gold"], c["gold"] * 0.25 + c["spark"] * 0.75])
    for i in range(3):
        glow[:, i] = np.interp(temp, (0.2, 0.28, 0.55, 0.9, 1.15), ramp[:, i])
    glow[cross] = c["gas"] * 1.1 + 0.25 * c["spark"]
    glow *= (1 if burst else 1 - 0.35 * h.shine * storm) * alive
    rgb += glow[st["lump"]] * st["whole"][:, None]

    for d in lines:  # a hard gold line with a blue lip, black in front of it
        rgb[(d > -0.17) & (d <= 0)] = c["gold"] * (verse * alive)
        rgb[(d > 0) & (d < 0.09)] = c["gas"] * (verse * alive)
    if len(lines) == 2:
        rgb[(np.abs(lines[0]) < 0.2) & (np.abs(lines[1]) < 0.2)] = c["spark"] * (verse * alive)

    # --- blue gas flames lick up from two corners on the snare
    st["gas"] *= np.exp(-beats / 0.45)
    if ear.snap and s.drops and storm > 0.6 and not burst:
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
        tail = np.where(d > 0, np.clip(1 - d / (2.6 * sp[4]), 0, 1) * 0.55, 0) * life
        head = (np.abs(d) < sp[4] / 2) * life
        power = f.knob["sparks"] * s.hero_light
        rgb[where] = np.maximum(rgb[where], (c["spark"] * head[:, None] + c["gold"] * tail[:, None]) * power)
    st["sparks"] = [q for q in st["sparks"] if q[1] < min(2.98, q[2] + 1.1)]
