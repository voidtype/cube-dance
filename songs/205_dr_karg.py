"""A Bavarian mad scientist's cellar. The growling bass is the creature: a stitched green thing that
squats in one corner with a limb along each of its three edges. Every growl jerks the limbs to new
lengths, and on a snare the Tesla coil in the far corner throws a violet arc along the frame into it
and it springs to the next corner. Between arcs the coil's own post, across the cube, charges up solid violet.

The intro is the bench: one flask, then a second, a third and a fourth, each with a thin line of
yellow-green, filled by drips, with a few bubbles. When the bass stops for a few bars only the
creature's heart is left, beating out along its limbs in the dark. The breakdown brews the rival: one
tilted sheet of iodine sloshes round the whole frame, and a green specimen hops from post to post, up
and down with the melody, white where the liquid covers it. On the drop the lever is thrown: arcs run from the whole top down into
the creature and the flasks burst into flying drops. The drop goes on to a Jacob's ladder and
a tumbling conical flask. The second drop has a rival, made of orange iodine, at the far end of one of
its edges. It opens with the two of them bursting into each other, and where they meet the chemicals
foam white. Late in each drop two scalpels, flat blades of light, turn a notch on every bass note.
"""
from math import cos, exp, sin

import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Dr. Karg - Abstr4ct Remix", "artist": "Loadstar, Abstr4ct", "bpm": 172, "seconds": 299}
SWATCHES = {"acid": "#a8ff00", "slime": "#1fa800", "coil": "#7a35ff", "spark": "#e2d6ff", "iodine": "#ff5a00"}
KNOBS = {"creature": Knob(1.0, 0, 1.5), "voltage": Knob(1.0, 0, 1.5), "bubbles": Knob(1.0, 0, 2)}
PADS = {"lever": Pad("fire", "spark"), "zap": Pad("fire", "coil")}
BITS = (4, 2, 1)  # flips x, y or z of a corner
DROPS = 26
TAU4 = np.arange(4) * np.pi / 2
ACID, SLIME, COIL, SPARK, IODINE = range(5)  # the rows light is mixed in, in the order of SWATCHES


def setup(cube):
    # The lights of each of the three limbs of each corner, and how far along they are
    limb = [[None] * 3 for _ in range(8)]
    for c in range(8):
        for k, bit in enumerate(BITS):
            lights, along = cube.route(c, c ^ bit)
            limb[c][k] = np.asarray(lights), np.asarray(along, np.float32)
    rng, at = cube.rng, Place(cube)
    glass = np.flatnonzero(at.post | at.corner)
    out = rng.normal(size=(DROPS, 3))
    xyz = np.asarray(cube.xyz, np.float32)
    up, quarter = at.up.astype(np.float32), at.quarter
    # Each flask's lights from the bottom up, so a bubble or a drip is a slice
    flask = [np.flatnonzero((at.post | at.corner) & (quarter == q)) for q in range(4)]
    flask = [lights[np.argsort(up[lights])] for lights in flask]
    pipe = [lights[at.post[lights]] for lights in flask]
    near = [np.flatnonzero(gap < 0.46) for gap in at.gaps.T]  # as far as the pulse in a corner gets
    x, z = at.x.astype(np.float32), at.z.astype(np.float32)
    square = np.square(xyz).sum(axis=1)
    return {"hero": Hero("bass", 60, 260), "score": Score(), "glass": glass,
            "glass_up": up[glass], "glass_post": quarter[glass], "rival": 4,
            "flask": [(lights, up[lights]) for lights in flask], "pipe": [(lights, up[lights]) for lights in pipe],
            "near": [(lights, at.gaps[lights, i].astype(np.float32)) for i, lights in enumerate(near)],
            "xyz": xyz.T.copy(), "square": square, "space": np.vstack((xyz.T, np.ones(cube.n, np.float32))),
            "crackle": np.stack((np.sin(23 * x), np.cos(23 * x))) * np.sin(19 * z) * 0.05,
            "mix": np.zeros((5, cube.n), np.float32),
            "limb": limb, "rng": rng, "chunk": rng.random((8, 512)).astype(np.float32),
            "home": 0, "reach": np.full((2, 3), 0.3), "want": np.full((2, 3), 0.3), "arcs": [],
            "ghost": np.zeros((2, cube.n), np.float32), "fill": np.full(4, 0.15), "drip": [9.0, 0], "beats": 0,
            "b_post": rng.integers(0, 4, 16), "b_y": rng.random(16), "b_pace": 0.10 + 0.15 * rng.random(16),
            "swirl": 0.0, "turn": 0.0, "crawl": 0.0, "climb": 0.0, "out": out / np.linalg.norm(out, axis=1)[:, None],
            "burst": 99.0, "flip": 1, "heart": 0.0, "acts": 0, "rest": 0.0,
            "tune": Hero("lead", 280, 900), "fury": 0.0, "quiet": 0.0, "latch": False, "gaps": at.gaps.astype(np.float32) * 2.6,
            "charge": 0.0, "spot": 0, "spot_y": 0.0, "blade": np.zeros(2), "blade_to": np.zeros(2)}


def strike(s, start, end, power=1.0, pad=False):
    """An arc from one corner to another along the frame, by a random way."""
    way = [b for b in BITS if (start ^ end) & b]
    s["rng"].shuffle(way)
    along, fork, here = *np.full((2, s["square"].size), 99.0, np.float32), start
    for i, bit in enumerate(way):
        lights, far = s["limb"][here][BITS.index(bit)]
        along[lights] = np.minimum(along[lights], i + far)
        other = BITS.index(way[i - 1]) if i else int(s["rng"].integers(3))
        lights, far = s["limb"][here][other]
        stub = far < 0.10 + 0.22 * s["rng"].random()
        fork[lights[stub]] = i + far[stub]
        here ^= bit
    along = np.minimum(along, fork)
    lights = np.flatnonzero(along < 99)
    along = along[lights]
    path = lights, along, np.minimum(along * 26, 511).astype(int)
    s["arcs"] = s["arcs"][-4:] + [[0.0, path, int(s["rng"].integers(8)), power, max(1, len(way)), pad]]


def creature(s, which, home, crawl, power, whole=False):
    """The stitched limbs of one creature, left glowing in its ghost, and its white claws."""
    ghost, claws = s["ghost"][which], []
    for k in range(3):
        (lights, d), long = s["limb"][home][k], float(s["reach"][which, k])
        seam = whole | (((d * 8 + crawl) % 1.0) < 0.68)
        body = (d < long) * np.where(d < 0.16, np.float32(power), seam * np.float32(0.9 * power))
        ghost[lights] = np.maximum(ghost[lights], body)
        claws.append(lights[np.abs(d - long) < 0.028])
    return ghost, np.unique(np.concatenate(claws))


def render(f, rgb):
    st, h, c, k = f.state, f.state["hero"], f.colour, f.knob
    s = st["score"].follow(f, h)
    ear, rng, step = s.ear, st["rng"], float(f.dt / s.span)
    alive, storm, level = min(1.0, 5 * float(f.energy)), float(s.storm), float(h.level)
    mix = st["mix"]  # how much of each colour every light gets
    mix[:] = 0
    if f.discontinuity:
        st["arcs"].clear()
        st["ghost"][:] = 0
        st.update(burst=99.0, fill=np.full(4, 0.15), beats=0, acts=0, rest=0.0, fury=0.0, quiet=0.0, latch=False)
    st["tune"].hear(f.audio, ear, f.dt, s.span)
    # Once the lever's been thrown, a few bars without bass don't send the creature back to the bench
    st["quiet"] = 0.0 if ear.drive > 0.5 else st["quiet"] + step
    st["latch"] = s.drop or st["latch"] and st["quiet"] < 24
    awake = float(st["latch"] and ear.drive > 0.55)
    st["fury"] += (awake - st["fury"]) * (1 - exp(-step / (0.4 if awake else 1.2)))
    storm = max(storm if st["quiet"] < 1.5 or s.since < 8 else min(storm, st["fury"]), st["fury"])
    calm = 1 - float(s.drive)
    raging = storm > 0.5
    scene = s.scene % 4 if raging else 0
    # The rival only wakes after a long rest, not when the bass drops out for a few bars
    st["rest"] = max(st["rest"], s.calm)
    if s.drop:
        st["acts"] += st["acts"] == 0 or st["rest"] > 40
        st["rest"] = 0.0
    second = st["acts"] >= 2
    late = raging and s.scene % 8 >= 4

    # --- what the ears set off ------------------------------------------------
    lever = s.drop or f.pad["lever"].pressed
    if lever:
        st["burst"] = 0.0
        st["home"], st["rival"] = 1, 4
        st["arcs"].clear()
        for top in (2, 3, 6, 7):
            strike(st, top, st["home"], 1.0, f.pad["lever"].pressed)
        st["want"][:] = 0.95
        st["fill"][:] = 0.05
    st["burst"] = min(99.0, st["burst"] + step)
    if ear.beat:
        st["beats"] += 1
        st["heart"] = 1.0
    if h.note and st["burst"] > 1.6:
        st["want"] = 0.14 + 0.46 * rng.random((2, 3)) * (0.5 + 0.5 * h.level)
        st["want"][:, rng.integers(3)] = 0.88
        st["flip"] = -st["flip"]
        st["blade_to"] += (0.39, -0.26)
    if (ear.snap and raging and st["burst"] > 0.9 and not (st["arcs"] and st["arcs"][-1][0] < 0.8)) or f.pad["zap"].pressed:
        st["home"] ^= BITS[int(rng.integers(3))]
        st["rival"] = BITS[int(rng.integers(3))]
        strike(st, st["home"] ^ 7, st["home"], 1.0, f.pad["zap"].pressed)
        st["charge"] = 0.0
    elif ear.beat and not raging and not st["latch"] and st["beats"] % 8 == 0 and 2 < s.togo:
        a = int(rng.choice([2, 3, 6, 7]))  # the coil being tested on the shelf
        strike(st, a, a ^ int(rng.choice([4, 1])), 0.55)
    st["heart"] *= exp(-step / 0.35)
    st["reach"] += (st["want"] - st["reach"]) * (1 - np.exp(-step / 0.07))
    st["crawl"] += st["flip"] * step * 0.6 * level
    st["swirl"] += step * (0.18 + 0.25 * float(ear.lift))
    st["turn"] += step * 0.20

    # --- the bench: liquid in four flasks ---------------------------------------
    rest = alive * (1 - storm)
    fade = 1 - float(s.light)  # what stays lit while the rest goes black before a drop
    embers = []
    bench = rest if st["acts"] == 0 else 0.0
    st["drip"][0] += step
    if ear.beat and st["drip"][0] > 1.9:
        st["drip"][0], st["drip"][1] = 0.0, (st["drip"][1] + 1) % 4
    if st["drip"][0] - step < 1.0 <= st["drip"][0] and not raging:
        st["fill"][st["drip"][1]] = min(0.55, st["fill"][st["drip"][1]] + 0.045)
    boil = calm * float(ear.lift)
    if bench > 0.01:
        full = st["fill"] + (0.95 - st["fill"]) * boil
        ang = TAU4 + st["swirl"]
        tip = 0.16 * calm * min(1.0, s.calm / 8) * np.sin(ang)
        surface = np.clip(full + tip, 0.03, 0.97)
        lights = st["glass"]
        out = (st["glass_post"] * 3 + 1) % 4 <= (s.opened + 16) // 32  # the flasks come out one by one
        deep = surface.astype(np.float32)[st["glass_post"]] - st["glass_up"]
        mix[SLIME, lights] = inside(-deep, 0.01) * (0.30 + 0.3 * np.clip(1 - 5 * deep, 0, 1)) * bench * out
        mix[ACID, lights] = skin(deep, 0.022) * bench * out
        if fade > 0.02:  # only the tops of the four liquids, as solid bars
            embers.append((ACID, lights, (np.abs(deep - 0.05) < 0.05) * out * np.float32(fade * (1 - storm) * min(1.0, 2 * alive))))
        # bubbles, only in the liquid
        st["b_y"] += step * st["b_pace"] * (0.8 + 2 * boil)
        gone = st["b_y"] > surface[st["b_post"]]
        st["b_y"][gone] = 0.0
        st["b_post"][gone] = rng.integers(0, 4, int(gone.sum()))
        size = 0.016 + 0.012 * boil
        hits = []
        for q, y in zip(st["b_post"], st["b_y"]):
            if (q * 3 + 1) % 4 > (s.opened + 16) // 32:
                continue
            lights, up = st["flask"][q]
            a, b = np.searchsorted(up, np.array((y - size, y + size), np.float32))
            hits.append(lights[a:b])
        if hits:
            mix[ACID, np.unique(np.concatenate(hits))] += bench * min(1.0, k["bubbles"])
        # one drip a time, falling faster as it goes
        fall = 1 - st["drip"][0] ** 2
        if fall > 0 and s.drive > 0.4:
            lights, up = st["pipe"][st["drip"][1]]
            mix[SPARK, lights[np.abs(up - fall) < 0.03]] += bench
        # something in the corner has a pulse
        lights, gap = st["near"][st["home"]]
        beat = np.clip(1.5 - gap / (0.10 + 0.14 * st["heart"] + 0.06 * sin(st["swirl"] * 6)), 0, 1)
        mix[IODINE, lights] += beat * (calm * bench * 0.8)

    elif rest > 0.01 and st["latch"]:  # the bass has stopped: only its heart, beating out along its limbs
        out = 1.15 - st["heart"]
        for lights, d in st["limb"][st["home"]]:
            mix[IODINE, lights] += (np.abs(d - out * 0.8) < 0.07) * (rest * (0.35 + 0.65 * st["heart"]))
            mix[IODINE, lights] += (d < 0.10) * rest
    elif rest > 0.01:  # the breakdown: a tilted sheet of the next brew, and a specimen in it
        brew = COIL if second else IODINE
        brim = max(boil, min(1.0, (st["quiet"] - 24) / 110) if st["quiet"] > 24 else 0.0)  # it rises and whips round
        st["swirl"] += step * 0.35 * brim * brim
        turn, tilt = st["swirl"] * 1.6, 0.62
        n = np.array((sin(tilt) * cos(turn), cos(tilt), sin(tilt) * sin(turn)), np.float32)
        deep = np.float32(-0.55 + 1.3 * brim) - n @ st["xyz"]
        wet = (deep > 0) & (deep < 0.42 + 0.9 * brim)
        mix[brew] += wet * np.float32((0.34 + 0.3 * brim * st["heart"]) * rest) + skin(deep, 0.06) * rest
        if ear.beat and st["beats"] % 8 == 0:
            st["spot"] = (st["spot"] + 1) % 4
        tune = st["tune"]
        if tune.note or ear.beat and tune.level < 0.2:
            st["spot_y"] = 1.9 * float(tune.pitch) - 0.95 if tune.note else 0.8 * sin(st["beats"] * 2.4)
        px, pz = ((1.2, 1.2), (-1.2, 1.2), (-1.2, -1.2), (1.2, -1.2))[st["spot"]]
        x, y, z = st["xyz"]
        size = 0.36 + 0.16 * st["heart"]
        body = np.square(x - px) + np.square(y - st["spot_y"]) + np.square(z - pz) < size * size
        mix[ACID] += (body & ~wet) * np.float32(rest)
        mix[:, body & wet] = 0
        mix[SPARK, body & wet] = rest
        if fade > 0.02:  # the skin of the liquid and the specimen
            glow = np.float32(fade * (1 - storm) * min(1.0, 2 * alive))
            embers += [(brew, slice(None), (np.abs(deep) < 0.09) * glow), (ACID, slice(None), body * glow)]

    # --- machines that take turns in the drop -----------------------------------
    if storm > 0.02 and scene == 1:  # Jacob's ladder: a crackling arc climbs, widens and snaps
        st["climb"] = (st["climb"] + step / 4) % 1.0
        up = st["climb"] ** 0.8
        for i in (0, 1) if second else (0,):
            lift = (up + 0.5 * i) % 1.0
            tilt = 0.35 * sin(st["turn"] * 3 + i * 2)
            _, y, z = st["xyz"]
            sheet = np.abs((y - (2.7 * lift - 1.35)) * cos(tilt) + z * sin(tilt)) - 0.02
            a = 40 * st["climb"]
            sheet += st["crackle"][0] * cos(a) + st["crackle"][1] * sin(a)
            mix[COIL] += skin(sheet, 0.17) * (storm * 0.9)
            mix[SPARK] += skin(sheet, 0.06) * (storm * 0.7)
    elif storm > 0.02 and scene == 2:  # a conical flask turned over and over, liquid in its fat end
        yaw, pitch = st["turn"], st["turn"] * 1.7
        axis = np.array((sin(pitch) * sin(yaw), cos(pitch), sin(pitch) * cos(yaw)), np.float32)
        y = axis @ st["xyz"]  # along the flask, from its middle
        wide = np.sqrt(np.maximum(st["square"] - y * y, 0))
        d = np.where(y > -1, wide - 0.62 * (y + 1), np.float32(9))
        mix[SLIME] += inside(d, 0.02) * (y > 0) * (storm * (0.25 + 0.35 * float(ear.thump)))
        mix[IODINE if second else ACID] += skin(d, 0.07) * (storm * 0.9)

    elif storm > 0.02 and late and scene == 0:  # two scalpels, a notch on for every bass note
        st["blade"] += (st["blade_to"] - st["blade"]) * (1 - exp(-step / 0.10))
        x, y, z = st["xyz"]
        (a, b) = st["blade"]
        one = np.abs(x * sin(a) + y * cos(a)) < 0.17
        two = np.abs(z * sin(b) + (x * 0.6 + y * 0.8) * cos(b)) < 0.17
        mix[COIL] += (one & ~two) * np.float32(storm)
        mix[IODINE if second else ACID] += (two & ~one) * np.float32(storm)
        mix[SPARK] += (one & two) * np.float32(storm)

    coil = min(1.0, 2.5 * storm - 1.0)  # not in the intro, where a little of the storm is always there
    if coil > 0 and (scene == 3 or scene == 0 and not late) and st["burst"] > 1.6:
        # The coil charges between arcs: its post fills with solid violet, away across the cube
        st["charge"] = min(1.0, st["charge"] + step / 2)
        lights, d = st["limb"][st["home"] ^ 7][1]
        top = 0.40 + 0.60 * st["charge"]
        mix[COIL, lights] += (d < top) * np.float32(coil)
        mix[SPARK, lights] += (np.abs(d - top + 0.04) < 0.04) * np.float32(coil)

    # --- the flasks burst --------------------------------------------------------
    if st["burst"] < 7:
        b = st["burst"]
        where = st["out"] * (0.5 + 1.5 * (1 - np.exp(-b / 1.2))) * 1.25
        where[:, 1] += 0.5 * b - 0.11 * b * b
        # Inside a drop of radius r where p.w - w.w/2 > (p.p - r*r)/2
        balls = np.column_stack((where, -0.5 * np.square(where).sum(axis=1))).astype(np.float32)
        far = 0.5 * (st["square"] - (0.30 * (1 - b / 7)) ** 2)
        mix[ACID] += (balls[::2] @ st["space"]).max(axis=0) > far
        mix[IODINE if second else SLIME] += (balls[1::2] @ st["space"]).max(axis=0) > far
        if second and b < 2.5:  # the two of them go off at once, and foam where they meet
            wide, hollow = 1.45 + 0.75 * b, 1.6 * max(0.0, b - 0.6)
            one, two = ((d < wide) & (d > hollow) for d in (st["gaps"][:, 1], st["gaps"][:, 5]))
            glow = np.float32(min(1.0, 2.5 - b))
            mix[:, one | two] = 0
            mix[ACID] += (one & ~two) * glow
            mix[IODINE] += (two & ~one) * glow
            mix[SPARK] += (one & two) * glow
    dim = float(s.light)

    # --- the creature, last and on top ---------------------------------------------
    show = max(storm, 0.55 * float(s.drive * h.held) * (s.opened > 32)) * alive * k["creature"]
    st["ghost"] *= exp(-step / 0.22)
    if show <= 0.02:
        mix *= dim
    else:
        first = st["burst"] < 1.6  # it wakes at full stretch and unstitched, and holds it
        power = (1.0 if first else 0.50 + 0.50 * level) * show * float(s.hero_light)
        pair = 2 if second or scene == 3 else 1
        dim *= 1 - 0.45 * level * storm * (st["burst"] > 2.5)
        mix *= dim
        for i in range(pair):
            ghost, claws = creature(st, i, st["home"] ^ (st["rival"] * i), st["crawl"], power, first)
            mix[IODINE if i else ACID] += ghost
            mix[SPARK, claws] += power
        if pair == 2:
            foam = np.minimum(st["ghost"][0], st["ghost"][1])
            mix[SPARK] += np.minimum(foam * 2, 1)
    for colour, lights, glow in embers:
        mix[colour, lights] = np.maximum(mix[colour, lights], glow)
    # --- the Tesla coil's arcs --------------------------------------------------------
    for arc in st["arcs"]:
        arc[0] += step
        age, (lights, along, cell), seed, power, long, pad = arc
        head = age * long * 4  # there in a quarter beat
        fade = exp(-max(0.0, age - 0.25) / 0.28) * power * k["voltage"] * (1.0 if pad else float(s.hero_light) * alive)
        if fade < 0.04:
            continue
        # The arc breaks up as it dies
        bits = st["chunk"][(seed + int(age * 2)) % 8][cell]
        lit = (along < head) * (bits > 0.55 + 0.35 * min(1.0, age))
        mix[COIL, lights[along < head]] += fade
        mix[SPARK, lights[lit]] += fade
    st["arcs"] = [a for a in st["arcs"] if a[0] < 2.2]
    rgb += mix.T @ np.stack([c[name] for name in SWATCHES])
