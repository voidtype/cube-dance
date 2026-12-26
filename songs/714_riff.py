"""A shopkeeper's abacus. Every edge that lies flat is a rod with four lacquered beads, vermilion and dark oxblood,
and each note of the riff clicks one bead across, flashing ivory as it goes. The same sum runs through the rods every
bar, one bead more each time, and after four bars the frame is cleared. In a breakdown only two rods are left.
The drop is the frame picked up and shaken: every bead slams to one end, then back, along each axis in turn, and the
posts turn out to be rods too. On the second drop the strings break and the beads run round the cube in a train."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Riff", "artist": "Sander Van Doorn", "bpm": 135.0, "seconds": 423}
SWATCHES = {"lacquer": "#ff2408", "oxblood": "#5e0418", "ivory": "#fff2d8", "brass": "#c98a1e"}
BEADS, WIDE, GAP, END = 4, 0.105, 0.245, 0.84
SUM = (0, 3, 5, 6, 1, 2, 4, 7)  # the order the rods are counted in


def setup(cube):
    rod, along = np.full(cube.n, -1), np.zeros(cube.n, np.float32)
    flat, posts = [], []
    for path in cube.paths:
        axis = int(np.ptp(cube.xyz[path], axis=0).argmax())
        (posts if axis == 1 else flat).append((path, axis))
    # top rods first, so a breakdown keeps two of those
    flat.sort(key=lambda r: (-cube.xyz[r[0], 1].mean(), r[1], cube.xyz[r[0]].sum()))
    rods = flat + posts
    for i, (path, axis) in enumerate(rods):
        rod[path], along[path] = i, cube.xyz[path, axis]
    # one closed walk for the broken string: eight edges, each corner once
    order, best, u = [5, 7, 3, 2, 6, 4, 0, 1], np.full(cube.n, 9.0), np.zeros(cube.n)
    c = cube.corner_xyz * (1.16 / 1.3)
    for k, a in enumerate(order):
        go = c[order[(k + 1) % 8]] - c[a]
        t = np.clip((cube.xyz - c[a]) @ go / (go @ go), 0, 1)
        d = np.linalg.norm(cube.xyz - c[a] - t[:, None] * go, axis=1)
        near = d < best
        best[near], u[near] = d[near], (k + t[near]) % 8
    on = np.flatnonzero(rod >= 0)
    return {"hero": Hero("stab", 280, 1500), "score": Score(), "on": on, "rod": rod[on], "along": along[on],
            "axis": np.array([a for _, a in rods]), "feet": np.concatenate([cube.corner[k] for k in (0, 1, 4, 5)]),
            "string": np.where(best < 0.29, u, -1.0).astype(np.float32),
            "pos": np.tile(rest(np.zeros(12))[0], (12, 1)), "count": np.zeros(12), "hot": np.zeros((12, BEADS)),
            "step": 0, "beat": 0, "tip": np.ones(3), "turn": 0, "train": 0.0, "goal": 0.0, "lit": np.zeros(16),
            "bead": 0, "was": 0}


def rest(count):
    """Where the beads sit on each rod when this many have been counted across."""
    i = np.arange(BEADS)[None]
    left, right = -END + i * GAP, END - (BEADS - 1 - i) * GAP
    return np.where(i >= BEADS - np.asarray(count)[:, None], right, left)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 3 * f.energy)
    song = f.track
    late = bool(song and song.duration and song.elapsed is not None and song.elapsed > 0.55 * song.duration)
    broken = s.drops > 1 or late and s.drops == 1
    raging = s.storm > 0.4 and s.drops > 0
    # shake, sum, tilt / train, shake, sum
    act = (("train", "shake", "sum", "tilt") if broken else ("shake", "sum", "tilt", "sum"))[s.scene % 4] if raging else "sum"
    still = float(np.clip((s.calm - 2) / 6, 0, 1)) * (not raging)
    if f.discontinuity or s.drop:
        st["count"][:] = 0
        st["tip"][:] = 1
        st["beat"] = st["step"] = st["turn"] = 0
        st["lit"][:] = 0

    # A bare counter at first: two rods, then four, then all eight
    rods = 8 if s.drops else (2, 4, 4, 8)[min(3, s.opened // 32)]

    if ear.beat:
        st["beat"] += 1
        if act == "sum" and st["beat"] % 4 == 0:
            st["step"] = 0  # the same sum again
            if st["beat"] % 16 == 0:
                st["count"][:] = 0  # cleared, all at once
        if act == "shake":  # one axis a beat: across, along, up
            k = (0, 2, 0, 2, 1, 0, 2, 1)[st["turn"] % 8]
            st["tip"][k] *= -1
            st["turn"] += 1
            st["hot"][st["axis"] == k] = np.maximum(st["hot"][st["axis"] == k], 0.45)
        st["goal"] += 0.5
    if s.drop:
        st["tip"][:] = -1
        st["hot"][:] = 1.0

    st["hot"] *= np.exp(-beats / 0.55)
    st["lit"] *= np.exp(-beats / 0.8)
    if h.note:
        st["bead"] = (st["bead"] + 1) % 16
        st["lit"][st["bead"]] = 1.0
        r = (st["step"] % 2) * 3 if still > 0.5 else SUM[st["step"] % rods]
        st["step"] += 1
        if act == "sum":
            if st["count"][r] >= BEADS:
                st["count"][r] = 0
                st["hot"][r] = 0.8
            else:
                st["count"][r] += 1
                st["hot"][r, int(BEADS - st["count"][r])] = 1.0
        else:
            st["hot"][r, st["step"] % BEADS] = 1.0

    # Where every bead wants to be. Tipped, they fall to one end and stack there.
    if act == "shake":
        goal, slow = rest(np.where(st["tip"][st["axis"]] > 0, 0, BEADS)), 0.13
    elif act == "tilt":  # rocked like a cradle, one rod after another
        lean = np.sin(2 * np.pi * (s.since / 8 - np.arange(12) / 12))
        goal, slow = rest(np.where(lean > 0, 0, BEADS)), 0.30
    else:
        count = st["count"].copy()
        count[8:] = 0
        goal, slow = rest(count), 0.09
    # Clap snaps the two front columns to opposite stops, the bass
    # determines how far the stranded beads can rattle back.
    if act in ("shake", "tilt"):
        lift = ear.crack * (1 - 2 * (st["beat"] // 8 % 2))
        goal[8:] += (rest(np.array([4, 0, 4, 0]) if lift > 0 else np.array([0, 4, 0, 4])) - goal[8:]) * abs(lift)
        slow *= 1.22 - 0.62 * ear.rumble
    # the bead in front leaves first and the rest follow
    lag = 1 + 0.35 * np.arange(BEADS)[None]
    lag = np.where(goal.mean(1, keepdims=True) > st["pos"].mean(1, keepdims=True), lag[:, ::-1], lag)
    st["pos"] += (goal - st["pos"]) * (1 - np.exp(-beats / (slow * lag)))

    red, dark, white, brass = (np.zeros(f.cube.n, np.float32) for _ in range(4))
    if act == "train":  # the string has broken
        st["train"] += (st["goal"] - st["train"]) * (1 - np.exp(-beats / 0.16))
        v = (st["string"] - st["train"]) % 8 * 2
        k, r = np.floor(v).astype(int) % 16, np.abs(v % 1.0 - 0.5)
        body = (st["string"] >= 0) * (r < 0.27) * (k % 8 < 6)
        lit = st["lit"][k]
        odd = k % 2 == 1
        red = body * ~odd * (0.95 * (1 - 0.8 * lit))
        dark = body * odd * (0.75 * (1 - 0.8 * lit))
        white = body * lit * s.hero_light
        if s.since < 4:
            red, dark = red * (1 + 0.4 * np.exp(-s.since)), dark * (1 + 0.4 * np.exp(-s.since))
    else:
        on, rod = st["on"], st["rod"]
        d = np.abs(st["along"][:, None] - st["pos"][rod])
        i = d.argmin(1)
        d = d[np.arange(len(on)), i]
        hot = st["hot"][rod, i]
        body = np.clip((WIDE + 0.05 * hot * (act == "sum") - d) * 60, 0, 1) * (0.72 + 0.28 * (d < 0.05))
        show = np.ones(12)
        show[list(SUM[rods:])] = 0
        show[[1, 2, 4, 5, 6, 7]] *= 1 - still  # two rods left in a breakdown
        show[8:] = act in ("shake", "tilt")  # the posts carry beads only once it's picked up
        body *= show[rod]
        odd = i % 2 == 1
        red[on] = body * ~odd * (0.92 * (1 - 0.8 * hot))
        dark[on] = body * odd * (0.95 * (1 - 0.8 * hot))
        white[on] = body * hot * s.hero_light
        if act == "sum":  # the rods, thin, where a bead has just run
            wire = (st["hot"].max(1) * show)[rod] * (d >= WIDE)
            brass[on] = wire * (0.20 + 0.45 * ear.air)
    # Kicks knock the brass feet of the frame on the counter
    if act != "train":
        brass[st["feet"]] += ear.thump * s.drive * (0.55 if act == "sum" else 0.8)
    dim = alive * (1 - 0.15 * h.shine) * s.light
    paints = np.array([c["lacquer"] * dim, c["oxblood"] * dim, c["ivory"] * alive, c["brass"] * dim], np.float32)
    rgb += np.stack((red, dark, white, brass), 1).astype(np.float32) @ paints
