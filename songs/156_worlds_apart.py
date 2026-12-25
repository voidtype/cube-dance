"""Two planets that can't share a sky. Coral is a striped gas giant whose bands jump a step on every kick; Jade is
a segmented ice world that clicks round on every snare. Each is a solid ball, lit only where the frame cuts it.

Apart (intro, breakdown): they sit in opposite corners in the dark. Coral is alone at first, Jade answers later. The
voice draws a thread out of each, along the frame towards the other. It never quite gets there.
First drop: they fall round the frame in opposite directions and go through each other every eight beats. Where
they overlap is the only pale light in the show, and each meeting throws off a hard shell. Then two giants slide through
one another as thin outlines, with just the shared lens solid. Then they stand off and volley dots across the gap.
Second drop: no longer apart. They tumble as one pair, always half inside each other, wearing one tilted ring.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, ball, inside, skin

API = 1
SONG = {"title": "Worlds Apart (Extended Mix) LQD", "artist": "1991 & Goodboys", "bpm": 174, "seconds": 222}
SWATCHES = {"coral": "#ff1f3d", "rust": "#8a0a30", "jade": "#00d98b", "deep": "#00508a", "shared": "#fff0d2"}

LOOP = [7, 5, 4, 0, 1, 3, 2, 6]  # once round the frame through all eight corners
WAY = [3, 7, 5, 4]               # from Coral's home to Jade's, three edges


def on_path(corners, u, closed):
    """The point u edges along a path of corners."""
    n = len(corners)
    u = u % n if closed else min(max(u, 0.0), n - 1.001)
    i = int(u)
    return corners[i] + (corners[(i + 1) % n] - corners[i]) * (u - i)


def setup(cube):
    c = np.asarray(cube.corner_xyz, np.float32)
    xyz = np.asarray(cube.xyz, np.float32)
    # How far along the way between the homes each light is, 0-3, and 9 off it
    way, best = np.full(cube.n, 9.0, np.float32), np.full(cube.n, 0.13, np.float32)
    for i in range(3):
        a, b = c[WAY[i]], c[WAY[i + 1]]
        t = np.clip((xyz - a) @ (b - a) / np.square(b - a).sum(), 0, 1)
        d = np.linalg.norm(xyz - a - t[:, None] * (b - a), axis=1)
        way[d < best] = (i + t)[d < best]
        best = np.minimum(best, d)
    return {"hero": Hero("voice", 280, 950), "score": Score(), "xyz": xyz, "way": way,
            "loop": c[LOOP], "home": c[WAY], "mode": "", "slip": np.zeros((2, 3)), "was": None, "swell": np.zeros(2),
            "grow": np.zeros(2), "turn": np.zeros(2), "goal": np.zeros(2), "go": 0.0, "meet": 99.0,
            "spot": np.zeros(3), "dots": [], "thread": 0.0, "side": 0, "near": False}


def bands(p, r, turn):
    """Coral's stripes, across a leaning axis."""
    lean = p @ np.array([0.45, 0.80, 0.40], np.float32)
    return (lean / r * 1.6 + turn) % 1.0 < 0.55


def wedges(p, turn):
    """Jade's segments, round another axis."""
    a = np.arctan2(p @ np.array([0.0, 0.6, 0.8], np.float32), p @ np.array([0.8, -0.48, 0.36], np.float32))
    return (a / (2 * np.pi) * 5 + turn) % 1.0 < 0.5


def render(f, rgb):
    st = f.state
    h, xyz, way = st["hero"], st["xyz"], st["way"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["dots"], st["was"], st["thread"], st["meet"], st["mode"] = [], None, 0.0, 99.0, ""
    if s.drop:
        st["go"], st["dots"], st["was"] = 0.0, [], None
    st["go"] += beats
    go = st["go"]

    # Each world has its own rhythm: a kick moves Coral on, a snare turns Jade
    hits = np.array([ear.kick, ear.snap], bool)
    st["goal"] += hits * np.array([0.5, 0.5]) + beats * np.array([0.03, 0.02])
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-beats / 0.18))
    st["swell"] = np.where(hits, 1.0, st["swell"] * np.exp(-beats / 0.45))

    # Where they are
    loud = s.since < 8 or s.drive > 0.5 and (s.drops > 0 or s.storm > 0.6)
    scene = max(0, int(s.scene)) if s.drops else 0
    mode = "apart" if not loud else "pair" if s.drops >= 2 and scene % 3 != 1 else ("fall", "giants", "volley")[scene % 3]
    if mode == "fall":
        u = go / 2 - 0.45 * np.sin(go * np.pi / 4)  # they hang on to each other, then fling away
        put = np.array([on_path(st["loop"], u, True), on_path(st["loop"], -u, True)])
        size = np.array([1.2, 1.2])
    elif mode == "pair":
        gap = 0.27 + 0.13 * np.cos(go * np.pi / 4)
        put = np.array([on_path(st["loop"], go / 4 + gap, True), on_path(st["loop"], go / 4 - gap, True)])
        size = np.array([1.35, 1.35])
    elif mode == "giants":
        a = go * np.pi / 16
        way_out = np.array([np.cos(a), 0.45 * np.sin(a * 2), np.sin(a)]) * (0.75 + 0.55 * np.cos(go * np.pi / 8))
        put, size = np.array([way_out, -way_out]), np.array([1.62, 1.62])
    else:
        put = st["home"][[0, 3]].astype(float)
        size = np.array([0.85, 0.85]) if mode == "apart" else np.array([1.1, 1.1])
    if mode != st["mode"]:  # fly to the new place, except on a drop, which is a cut
        st["slip"] = st["was"] - put if st["was"] is not None else np.zeros((2, 3))
        st["mode"] = mode
    st["slip"] = st["slip"] * np.exp(-beats / 0.8)
    put = put + st["slip"]
    st["was"] = put
    # Jade only turns up after the first eight bars
    there = np.array([1.0, 1.0 if s.opened >= 32 or s.drops or s.calm > 6 or loud else 0.0])
    st["grow"] += (size * there - st["grow"]) * (1 - np.exp(-beats / (0.02 if s.since < 1 else 1.2)))
    r = st["grow"] * (1 + 0.16 * st["swell"])

    pa, pb = xyz - put[0].astype(np.float32), xyz - put[1].astype(np.float32)
    da, db = ball(pa, r[0]), ball(pb, r[1])
    ina, inb = inside(da) * (r[0] > 0.05), inside(db) * (r[1] > 0.05)
    lens = ina * inb
    coral, rust, jade, deep, shared = (f.colour[k] for k in ("coral", "rust", "jade", "deep", "shared"))
    if mode == "giants":  # outlines only
        fa, fb = skin(da, 0.09), skin(db, 0.09)
        rgb += (fa * (0.6 + 0.4 * st["swell"][0]))[:, None] * coral + (fb * (0.6 + 0.4 * st["swell"][1]))[:, None] * jade
    else:
        level = 0.6 if mode == "apart" else 0.75
        glow = level + (0.95 - level) * st["swell"]
        only_a, only_b = ina * (1 - lens), inb * (1 - lens)
        sa, sb = np.zeros(len(xyz), bool), np.zeros(len(xyz), bool)
        ia, ib = np.flatnonzero(only_a), np.flatnonzero(only_b)
        sa[ia] = bands(pa[ia], max(r[0], 0.1), st["turn"][0])
        sb[ib] = wedges(pb[ib], st["turn"][1])
        rgb += (only_a * sa * glow[0])[:, None] * coral + (only_a * ~sa * 0.5)[:, None] * rust
        rgb += (only_b * sb * glow[1])[:, None] * jade + (only_b * ~sb * 0.5)[:, None] * deep

    # Going through each other throws off a shell
    near = float(np.linalg.norm(put[0] - put[1])) < 0.35
    if mode == "fall" and near and not st["near"] or s.drop:
        st["meet"], st["spot"] = 0.0, put.mean(axis=0).astype(np.float32)
    st["near"] = near
    st["meet"] += beats
    if st["meet"] < 4 and mode != "apart":
        shell = skin(ball(xyz - st["spot"], 0.5 + 1.15 * st["meet"]), 0.13) * (1 - st["meet"] / 4)
        left = pa[:, 0] * pb[:, 0] > 0
        rgb += shell[:, None] * np.where(left[:, None], coral, jade) * 0.9
    if mode == "pair":  # one ring for both, tipping over every sixteen beats
        mid = xyz - put.mean(axis=0).astype(np.float32)
        a = go * np.pi / 8
        up = np.array([np.sin(a) * 0.7, 0.72, np.cos(a) * 0.7], np.float32)
        off = np.abs(mid @ (up / np.linalg.norm(up)))
        far = np.sqrt(np.square(mid).sum(axis=1))
        ring = np.clip(2 - off / 0.09, 0, 1) * (far > 1.45)
        rgb += (ring * (0.55 + 0.45 * st["swell"][1]))[:, None] * shared * np.array([1, 0.7, 0.45])

    # The stand-off: a kick sends a dot from Coral, a snare one from Jade
    if mode == "volley":
        st["dots"] += [[i, 0.0] for i in (0, 1) if hits[i]]
    for d in st["dots"]:
        d[1] += beats * 1.5
        u = d[1] if d[0] == 0 else 3 - d[1]
        rgb += np.clip(2 - np.abs(way - u) / 0.09, 0, 1)[:, None] * (coral, jade)[d[0]]
    st["dots"] = [d for d in st["dots"] if d[1] < 3][-10:]
    rgb *= s.light

    # The voice: the thread when they're apart, the shared light when they touch
    voice = h.level * h.shine
    if h.note:
        st["side"] ^= 1
    if mode in ("apart", "volley"):
        goal = (0.25 + 0.75 * h.held) * (1.38 if s.calm > 32 or mode == "volley" else 1.0) * (h.shine > 0.1)
        st["thread"] += (goal - st["thread"]) * (1 - np.exp(-beats / (0.7 if goal > st["thread"] else 2.0)))
        reach = st["thread"]
        for i, (u, tint) in enumerate(((way, coral), (3 - way, jade))):
            if there[i] < 1:
                continue
            line = (u >= 0) & (u < reach)
            tip = np.clip(2 - np.abs(u - reach) / 0.05, 0, 1) * (reach > 0.05)
            lit = 1.0 if st["side"] == i else 0.45
            rgb += ((line * 0.55 * voice * lit)[:, None] * tint + (tip * (0.3 + 0.7 * voice) * lit)[:, None] * shared) * s.hero_light
    shine = (0.6 + 0.4 * voice) * s.hero_light
    rgb *= (1 - lens)[:, None]
    rgb += (lens * shine)[:, None] * shared
