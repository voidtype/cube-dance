"""Stonewalled. One whole side of the cube is a dry stone wall: rough violet slate, dark joints, no two
stones the same shade. It goes up a course at a time, each one dropping from the top and thumping down on
the beat. Across the cube a small acid-green dot backs off, charges along a rail and is flattened into a
pancake against it, and only the stones it hit light up. Then the wall comes down and a new one starts on
the next side. At the drop the dot goes through. It leaves a hole exactly its own shape with raw light in
it, and it doesn't stop: it tears round the frame punching a hole in every corner it meets, one a beat, between that wall and another across from it.
The second time there are two of them.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Stonewalled", "artist": "Noisia", "bpm": 172.0, "seconds": 218}
SWATCHES = {"slate": "#5b4fd0", "chalk": "#d9d2ff", "acid": "#4dff1c", "raw": "#fff6b0"}
COURSES = 8


def setup(cube):
    at, f32 = Place(cube), np.float32
    walls = []
    for axis, sign in ((2, 1), (0, 1), (2, -1), (0, -1)):  # the wall goes round the four sides
        side = cube.xyz[:, axis] * sign
        idx = np.flatnonzero(side > 0.97)
        along = cube.xyz01[idx, 2 - axis]
        high = cube.xyz01[idx, 1] * COURSES
        flat = np.abs(side[idx] - side[idx].min()) < 0.03  # the face the dot runs into
        near = [k for k in range(8) if cube.corner_xyz[k][axis] * sign < 0]
        far = [k ^ (4 if axis == 0 else 1) for k in near]
        walls.append({"idx": idx, "along": along.astype(f32), "high": high.astype(f32), "flat": flat,
                      "xyz": cube.xyz[idx].astype(f32), "run": list(zip(near, far))})
    return {"hero": Hero("bass"), "score": Score(), "xyz": cube.xyz.astype(f32), "corner": np.asarray(cube.corner_xyz, f32) * 0.89,
            "shade": cube.rng.random((4, COURSES + 1, 8)).astype(f32), "walls": walls,
            "gaps": [np.linalg.norm(cube.xyz - k * 0.89, axis=1).astype(f32) for k in np.asarray(cube.corner_xyz)], "rng": cube.rng,
            "clock": 0.0, "side": 0, "lane": 0, "started": 0.0, "hit": 9.0, "holes": [], "way": [0, 1], "leg": 0,
            "slip": 0.0, "bass": 0.0, "flying": False, "ready": True}


def ball(xyz, at, r):
    gap = xyz - at
    return np.clip((r - np.sqrt(np.einsum("ij,ij->i", gap, gap))) * 40 + 0.5, 0, 1)


def stones(st, wall, built, slip, side, endless=False):
    """How bright each light of the wall is, with `built` courses laid. The next one is on its way down."""
    high = wall["high"] + slip
    laid = int(built)
    drop = min(1.0, max(0.0, built - laid - 0.55) / 0.45)  # it hangs back, then falls
    out = np.zeros(len(high), np.float32)
    for falling in ((False, True) if drop > 0 and laid < COURSES else (False,)):
        lift = (COURSES - laid) * (1 - drop * drop) if falling else 0.0
        h = high - lift
        row = np.floor(h)
        here = (row == laid) if falling else ((wall["high"] if endless else high) < laid)
        r = row.astype(int) % (COURSES + 1)
        a = wall["along"] * 5.0 + 0.5 * (r % 2)
        joint = np.minimum(np.abs(h - row - 0.5) < 0.40, np.abs(a - np.floor(a) - 0.5) < 0.44)
        tone = st["shade"][side, r, a.astype(int)]
        out = np.maximum(out, here * joint * np.where(tone > 0.16, 0.30 + 0.80 * tone * tone, 0))
    return out


def render(f, rgb):
    st, c, r = f.state, f.colour, f.state["rng"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["holes"].clear()
        st["started"], st["flying"] = st["clock"], False
    st["clock"] += beats
    if ear.beat:  # keep it on the beat that's heard
        st["clock"] += 0.5 * (round(st["clock"]) - st["clock"])
    alive, thump, bass = float(min(1.0, 3 * f.energy)), float(ear.thump), float(h.level * h.shine)
    calm = s.drive < 0.5
    raging = s.storm > 0.6 and s.since < 500
    xyz = st["xyz"]
    st["hit"] += beats
    for hole in st["holes"]:
        hole[1] += beats
    slate = np.zeros(f.cube.n, np.float32)
    chalk, acid, raw = np.zeros_like(slate), np.zeros_like(slate), np.zeros_like(slate)
    turn = st["clock"] - st["started"]

    if s.drop or raging and not st["flying"]:
        st["flying"] = True
        st["started"], turn, st["hit"], st["slip"] = st["clock"], 0.0, 0.0, 0.0
        near, far = st["walls"][st["side"]]["run"][st["lane"] % 4]
        st["holes"] = [[far, 0.0, 0.85], [near, 0.0, 0.85]]  # the first and the biggest
        st["way"], st["leg"] = [near, far], 0
    elif st["flying"] and not raging:
        st["flying"], st["started"], turn = False, st["clock"], 0.0
        st["side"] = (st["side"] + 1) % 4

    wall = st["walls"][st["side"]]
    idx = wall["idx"]

    if not raging:
        # --- building, and charging --------------------------------------------------------
        if turn >= 32:  # down it comes, and they start on the next side
            st["started"], turn = st["clock"], 0.0
            st["side"], st["lane"] = (st["side"] + 1) % 4, 0
            wall = st["walls"][st["side"]]
            idx = wall["idx"]
        built = float(min(COURSES, 1 + turn / 2)) if not calm else float(COURSES)
        fall = max(0.0, turn - 30.5)
        lit = stones(st, wall, built, 5.0 * fall * fall, st["side"])
        land = float(np.exp(-(turn % 2) / 0.35)) if built < COURSES and turn > 1 and not calm else 0.0
        top = (wall["high"] < int(built)) & (wall["high"] > int(built) - 1)
        light = alive * float(s.light) * (0.35 if calm else 0.95)
        slate[idx] += lit * light * (1 + 0.25 * thump)
        chalk[idx] += (lit > 0) * top * (land * light * 1.1)

        # the dot: four beats to a charge, landing on the third
        near, far = wall["run"][st["lane"] % 4]
        a, b = st["corner"][near], st["corner"][far]
        charge = turn % 4 if not calm else (st["clock"] % 16) / 8  # in a breakdown it can hardly get up the speed
        go = 0.0 if turn < 14 and not calm else 1.0
        if charge < 2:
            t = charge / 2
            if not st["ready"]:
                st["ready"], st["lane"] = True, st["lane"] + 1
            place = 0.90 * max(0.0, t - 0.35) ** 2 / 0.4225 - 0.12 * np.sin(np.pi * min(1.0, 2 * t))
        else:
            t = (charge - 2) / 2
            if st["ready"] and go:
                st["hit"], st["ready"] = 0.0, False
            place = 0.90 * (1 - t) ** 2
        if not go:  # hopping from foot to foot while they build
            place = 0.10 + 0.10 * abs(np.sin(np.pi * turn / 2))
        spot = a + (b - a) * float(place)
        glow = alive * float(s.hero_light)
        squash = float(np.exp(-st["hit"] / 0.5)) if go else 0.0
        acid += ball(xyz, spot, 0.27 + 0.12 * bass) * (glow * (1.25 - 0.6 * squash))
        if squash > 0.03:
            gap = wall["xyz"] - b
            gap = np.sqrt(np.einsum("ij,ij->i", gap, gap))
            wide = 0.95 * min(1.0, st["hit"] * 6) * (0.4 + 0.6 * squash)
            acid[idx] += wall["flat"] * (gap < wide) * (1.5 * squash * glow)
            ring = np.abs(gap - 1.9 * st["hit"]) < 0.22  # the knock goes out through the stones
            chalk[idx] += (lit > 0) * ring * (0.9 * squash * glow)
    else:
        # --- through -------------------------------------------------------------------------------
        leg = int(turn + 1e-3)
        pair = s.drops >= 2
        while st["leg"] < leg:
            st["leg"] += 1
            was, now = st["way"]
            turns = [now ^ k for k in (4, 2, 1) if now ^ k != was]
            nxt = int(turns[int(r.integers(2))])
            st["way"] = [now, nxt]
            if st["leg"] > 1:
                st["holes"] = st["holes"][-7:] + [[now, 0.0, 0.52]] + ([[now ^ 7, 0.0, 0.52]] if pair else [])
            if st["leg"] % 32 == 0:
                st["side"], st["slip"] = (st["side"] + 1) % 4, 0.0
        if s.scene % 2 == 1:  # what's left of the wall slumps a course on every other beat
            goal = leg // 2
            st["slip"] += (goal - st["slip"]) * (1 - float(np.exp(-beats / 0.12))) if goal - st["slip"] < 3 else goal - st["slip"]
        # a wall on this side and another across from it: in through one, out through the other
        for side in (st["side"], (st["side"] + 2) % 4):
            wall = st["walls"][side]
            idx = wall["idx"]
            lit = stones(st, wall, float(COURSES), float(st["slip"]), side, True)
            slate[idx] += lit * (alive * (0.50 + 0.45 * thump))
            if s.since < 3:  # the first beats: the stones it came through fly outwards
                gap = np.minimum(st["gaps"][st["holes"][0][0]][idx], st["gaps"][st["holes"][1][0]][idx])
                chalk[idx] += (lit > 0) * (np.abs(gap - 0.6 - 1.5 * float(s.since)) < 0.32) * float(np.exp(-s.since / 0.9) * alive)
        for k, age, size in st["holes"]:
            if age > 9:
                continue
            shape = np.clip((size - st["gaps"][k]) * 40 + 0.5, 0, 1)
            slate *= 1 - shape
            chalk *= 1 - shape
            np.maximum(raw, shape * float(alive * (1.2 * np.exp(-age / 1.8) + 0.30 * np.exp(-age / 5) * (0.4 + thump))), out=raw)
        a, b = st["way"]
        t = float(turn - leg)
        for flip in ((0, 7) if pair else (0,)):
            p, q = st["corner"][a ^ flip], st["corner"][b ^ flip]
            spot = p + (q - p) * t
            # a hard-sided streak back to the corner it came from
            way = (q - p) / np.linalg.norm(q - p)
            rel = xyz - p
            on = rel @ way
            off = np.sqrt(np.maximum(np.einsum("ij,ij->i", rel, rel) - on * on, 0))
            back = t * float(np.linalg.norm(q - p)) - on
            acid += (off < 0.24) * (back > 0) * (on > -0.1) * np.clip(1.15 - back / 2.6, 0, 1) * (0.9 * alive)
            acid += ball(xyz, spot, 0.27 + 0.16 * bass) * (1.25 * alive)

    covered = np.clip(1 - acid, 0, 1)  # nothing shows through the dot
    rgb += np.stack((slate * covered, chalk * covered, acid, raw * covered), 1) @ np.stack(
        (c["slate"], c["chalk"], c["acid"], c["raw"]))
