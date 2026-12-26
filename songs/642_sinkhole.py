"""Sinkhole. The floor square is a tarmac road seen by street lamp. Bass notes crack it, sodium light leaks
up through the joints, and slab after slab drops out. Once the beat is in, a length of kerb breaks off the
top on each kick, slides along to a corner, tips over it and falls down the post with gravity behind it.
In a breakdown one street lamp is left, leaning further and further until it goes over the lip. At the drop
the hole climbs: a jagged burning rim bites its way up the posts a beat at a time, rubble pouring off it
into the black below. Between bites you're falling in, past layers of clay and stone; the second time round
the whole hole tips and turns.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "Sinkhole", "artist": "Noisia", "bpm": 172.14, "seconds": 209}
SWATCHES = {"tarmac": "#6f7f92", "sodium": "#ff8a12", "clay": "#a8330c", "hot": "#ffe2a8"}
CELLS = 20  # slabs round the floor


def setup(cube):
    at, f32 = Place(cube), np.float32
    x, z = at.x, at.z
    m = np.maximum(np.maximum(np.abs(x), np.abs(z)), 1e-6)
    a, b = x / m, z / m
    q = np.where(b >= 0.9999, (a + 1) / 2, np.where(a >= 0.9999, 1 + (1 - b) / 2,
                 np.where(b <= -0.9999, 2 + (1 - a) / 2, 3 + (b + 1) / 2))) % 4
    floor = np.flatnonzero(at.up < 0.12)
    falls = []
    for c in (2, 3, 7, 6):  # the four top corners: each has two rails to tip off
        for bit in (4, 1):
            rail, u = cube.route(c ^ bit, c)
            post, d = cube.route(c, c ^ 2)
            keep = u < 0.885
            falls.append((np.concatenate((rail[keep], post)),
                          np.concatenate((u[keep], 0.885 + d)).astype(f32)))
    post = np.flatnonzero(at.post | at.corner)
    slab = (q[floor] / 4 * CELLS).astype(int) % CELLS
    return {"hero": Hero("bass"), "score": Score(), "up": at.up.astype(f32), "x": x.astype(f32), "z": z.astype(f32),
            "lane": at.lane.astype(f32), "grain": at.grain, "floor": floor, "slab": slab, "rng": cube.rng,
            "joint": np.abs((q[floor] / 4 * CELLS) % 1 - 0.5).astype(f32), "falls": falls, "post": post,
            "top": np.flatnonzero(at.up > 0.885), "jag": cube.rng.random((8, len(cube.runs)))[:, at.run].astype(f32),
            "there": np.ones(CELLS), "gone": np.zeros(CELLS), "kerbs": [], "next": 0, "lamp": 0, "lean": 0.0,
            "level": 0.0, "bites": 0, "fall": 0.0, "clock": 0.0, "hold": 8.0, "shock": 0.0, "bass": 0.0, "empty": 0.0}


def render(f, rgb):
    st, c, r = f.state, f.colour, f.state["rng"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["kerbs"].clear()
        st["there"][:], st["gone"][:] = 1, 0
    lay = {k: np.zeros(f.cube.n, np.float32) for k in c}
    alive, thump = float(min(1.0, 3 * f.energy)), float(ear.thump)
    st["bass"] = bass = float(h.level * h.shine)
    calm = s.drive < 0.5
    raging = s.storm > 0.6 and s.since < 400
    st["clock"] += beats
    up, lane = st["up"], st["lane"]
    st["shock"] *= np.exp(-beats / 0.8)

    if raging:
        scene = s.scene % 2
        n = ear.beats - s._began
        if s.drop:
            st["level"], st["shock"] = 0.0, 1.0
            st["kerbs"].clear()
        if scene == 0:
            # --- the hole climbs, a bite a beat ----------------------------------------
            step = n % 16
            goal = 0.06 + 1.02 * ((step + 1) / 16) ** 0.8
            if goal < st["level"] - 0.3:
                st["level"], st["shock"] = -0.05, 0.6
            st["level"] += (goal - st["level"]) * (1 - np.exp(-beats / 0.10))
            jag = st["jag"][step % 8]
            rim = up - (0.14 + 0.16 * bass) * (jag - 0.5)
            if s.drops >= 2 or s.scene >= 2:
                turn = st["clock"] * np.pi / 16
                rim = rim + float(0.20 * np.cos(turn)) * st["x"] + float(0.20 * np.sin(turn)) * st["z"]
            deep = float(st["level"]) - rim  # above 0 is already gone
            size = 0.11 + 0.07 * thump
            edge = (deep < 0) * np.clip(1.4 + deep * float(1.4 / size), 0, 1)
            lay["sodium"] += edge * (alive * (0.75 + 0.35 * thump))
            lay["hot"] += (deep < 0) * np.clip(1.2 + deep * 34, 0, 1) * (alive * (0.35 + 0.65 * bass))
            # what's left of the road above it: loose aggregate, one stone in nine
            left = (deep < -size) * (st["jag"][3] * 0.5 + st["grain"] * 0.5 > 0.72)
            lay["tarmac"] += left * (alive * (0.30 + 0.35 * thump))
            # rubble pours off the lip and speeds up as it goes
            for k in range(2):
                t = (st["clock"] * 0.5 + lane * 7.3 + 0.5 * k) % 1.0
                stone = np.clip(1.5 - np.abs(deep - 1.0 * t * t - 0.02) * (30 - 14 * t), 0, 1)
                lay["clay"] += stone * (1 - 0.6 * t) * (alive * 1.0)
                lay["sodium"] += stone * np.clip(1 - 2.2 * t, 0, 1) * (alive * 0.7)
        else:
            # --- falling in: layers of ground rush up past you -----------------------------
            st["fall"] += beats * (0.36 + 0.25 * thump)
            tip = 0.0
            if s.drops >= 2 or s.scene >= 2:
                turn = st["clock"] * np.pi / 8
                tip = float(0.16 * np.cos(turn)) * st["x"] + float(0.16 * np.sin(turn)) * st["z"]
            for k in range(3):
                t = (st["fall"] + k / 3) % 1.0
                kind = int(st["fall"] + k / 3) * 3 + k
                high = -0.15 + 1.3 * (1 - (1 - t) ** 1.7)
                thin = (0.09, 0.035, 0.055)[kind % 3] * (1 + 0.8 * bass)
                ring = np.clip(1.4 - np.abs(up + tip - high + 0.03 * (st["jag"][k] - 0.5)) * float(1.4 / thin), 0, 1)
                lay[("clay", "hot", "sodium")[kind % 3]] += ring * (alive * (1.15 - 0.75 * t))
        st["empty"] = 1.0
    else:
        # --- the road ------------------------------------------------------------------------
        floor, slab = st["floor"], st["slab"]
        there, gone = st["there"], st["gone"]
        if st["empty"] and s.storm < 0.5:
            there[:], gone[:], st["empty"] = 1, 0, 0.0
        if (h.note or ear.snap) and there.any() and st["clock"] > st["hold"]:
            go = r.choice(np.flatnonzero(there))
            there[go] = 0
            st["hold"] = st["clock"] + 1.8
        gone[:] = np.where(there > 0, np.maximum(gone - beats / 2, 0), gone + beats / 1.2)
        if gone.min() > 8:  # nothing left: they lay it again
            there[:] = 1
            gone[:] = 1.0 + np.arange(CELLS) * 0.12
        g = gone[slab].astype(np.float32)
        solid = (st["joint"] < 0.45 - 0.45 * np.minimum(g, 1)) * np.clip(1 - 0.7 * g, 0, 1)
        lay["tarmac"][floor] += solid * (0.55 + 0.45 * st["grain"][floor]) * (alive * (0.55 if calm else 0.8))
        leak = (st["joint"] > 0.40) * (g < 0.5)
        lay["sodium"][floor] += leak * (alive * (0.12 + 1.0 * bass))
        drop = np.clip(1 - np.abs(g - 0.25) * 4, 0, 1)
        lay["sodium"][floor] += drop * (alive * 0.9)

        # --- kerbs off the top, one a kick ------------------------------------------------------
        if ear.beat and s.drive > 0.5:
            st["next"] += 1
            st["kerbs"] = st["kerbs"][-3:] + [[0.0, (st["next"] * 3) % 8]]
        lay["tarmac"] *= float(s.light)
        lay["sodium"] *= float(s.light)

    for k in st["kerbs"]:
        k[0] += beats
        idx, along = st["falls"][k[1]]
        head = 0.42 + 0.27 * max(0.0, k[0] - 0.35) ** 2  # it holds, then it goes
        back = head - along
        body = (back > 0) * (back < 0.40)
        glow = float(alive * s.light)
        lay["tarmac"][idx] += body * (1.15 * glow)
        lay["sodium"][idx] += body * np.clip(1.5 - back * 22, 0, 1) * (1.0 * glow)
        lay["hot"][idx] += body * float(np.exp(-k[0] / 0.25) * 0.8 * glow)
    st["kerbs"] = [k for k in st["kerbs"] if k[0] < 3.6]

    # --- the last street lamp ----------------------------------------------------------------------
    if calm and not raging:
        lean = np.clip(1 - s.togo / 10, 0, 1) if s.togo < 90 else min(0.35, s.calm / 90)
        st["lean"] += (lean - st["lean"]) * (1 - np.exp(-beats / 0.6))
        idx, along = st["falls"][(2 * st["lamp"] + 1) % 8]
        head = 0.45 + 0.44 * min(1.0, st["lean"] / 0.6) + 1.2 * max(0.0, st["lean"] - 0.6) ** 1.5 * 3
        gap = along - head
        buzz = 0.85 + 0.15 * float(np.sin(st["clock"] * 9) * np.sin(st["clock"] * 2.3))
        shine = float(alive * s.hero_light * buzz)
        lay["hot"][idx] += np.clip(1.5 - np.abs(gap) * 16, 0, 1) * (1.2 * shine)
        lay["sodium"][idx] += np.clip(1 - np.abs(gap) / (0.24 + 0.25 * bass), 0, 1) * (1.1 * shine)
        # and its pool of light on the road below
        x, z = f.cube.corner_xyz[(2, 3, 7, 6)[((2 * st["lamp"] + 1) % 8) // 2]][[0, 2]]
        floor = st["floor"]
        near = np.abs(st["x"][floor] - np.sign(x)) + np.abs(st["z"][floor] - np.sign(z))
        lay["sodium"][floor] += (near < 0.55 + 0.5 * bass) * (0.60 * shine)
    elif st["lean"] > 0:
        st["lean"], st["lamp"] = 0.0, st["lamp"] + 1

    if st["shock"] > 0.02:  # the ground gives: the floor square burns, then it isn't there
        lay["hot"][st["floor"]] += float(st["shock"] * alive)
    rgb += np.stack([lay[k] for k in c], axis=1) @ np.stack([c[k] for k in c])
