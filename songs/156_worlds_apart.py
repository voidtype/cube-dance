"""Two planets that can't share a sky. Coral is a striped gas giant whose bands jump a step on every kick; Jade is
a segmented ice world that clicks round on every snare. Each is a solid ball, lit only where the frame cuts it.

Apart: they sit in opposite corners in the dark. Coral is alone at first, then Jade answers, then both start stepping
from corner to corner, always as far apart as the frame allows. The voice draws a thread out of each and every
syllable runs along it as a pale dot. In the breakdown they're only crescents, and the threads reach past each other.
Before a drop they creep towards one corner and go dark.
First drop: they collide there. One hard pale ball, then it splits into a coral half and a jade half. They fall round
the frame in opposite directions and hit again every eight beats; then two giants slide through one another as thin
outlines, sharing one solid pale light; then they hop round the frame and volley dots both ways across the gap.
Second drop: they strike opposite corners at once with a ring between them, then tumble as one pair, always half
inside each other. By the end they're one world in the middle of the frame, half Coral and half Jade.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, ball, inside, skin

API = 1
SONG = {"title": "Worlds Apart (Extended Mix) LQD", "artist": "1991 & Goodboys", "bpm": 174, "seconds": 222}
SWATCHES = {"coral": "#ff1f3d", "rust": "#8a0a30", "jade": "#00d98b", "deep": "#00508a", "shared": "#fff0d2"}

LOOP = [7, 5, 4, 0, 1, 3, 2, 6]  # once round the frame through all eight corners
HEX = [3, 7, 5, 4, 0, 2]         # six edges round the frame. Three steps on is always the opposite corner
AMBER = np.array([1.0, 0.62, 0.30], np.float32)


def on_path(corners, u):
    """The point u edges along a closed path of corners."""
    n = len(corners)
    u = u % n
    i = int(u) % n
    return corners[i] + (corners[(i + 1) % n] - corners[i]) * (u - i)


def setup(cube):
    c = np.asarray(cube.corner_xyz, np.float32)
    xyz = np.asarray(cube.xyz, np.float32)
    # How far round the six edges each light is, 0-6, and which lights are on them at all
    way, best = np.zeros(cube.n, np.float32), np.full(cube.n, 0.13, np.float32)
    road = np.zeros(cube.n, bool)
    for i in range(6):
        a, b = c[HEX[i]], c[HEX[(i + 1) % 6]]
        t = np.clip((xyz - a) @ (b - a) / np.square(b - a).sum(), 0, 1)
        d = np.linalg.norm(xyz - a - t[:, None] * (b - a), axis=1)
        way[d < best] = (i + t)[d < best]
        road |= d < best
        best = np.minimum(best, d)
    return {"hero": Hero("voice", 280, 950), "riff": Hero("stab"), "score": Score(), "xyz": xyz,
            "road": np.flatnonzero(road), "way": way[road], "loop": c[LOOP], "hex": c[HEX],
            "mode": "", "slip": np.zeros((2, 3)), "was": None, "swell": np.zeros(2), "grow": np.zeros(2),
            "turn": np.zeros(2), "goal": np.zeros(2), "go": 0.0, "meet": 99.0, "big": 1.0, "spot": np.zeros(3, np.float32),
            "dots": [], "sparks": [], "thread": 0.0, "side": 0, "near": False, "pluck": 0.0, "cut": 0.0,
            "at": 0.0, "step": 0, "pace": 0.0, "start": 0}


def bands(p, r, turn):
    """Coral's stripes, across a leaning axis."""
    lean = p @ np.array([0.45, 0.80, 0.40], np.float32)
    return (lean / r * 1.6 + turn) % 1.0 < 0.55


def wedges(p, turn):
    """Jade's segments, round another axis."""
    a = np.arctan2(p @ np.array([0.0, 0.6, 0.8], np.float32), p @ np.array([0.8, -0.48, 0.36], np.float32))
    return (a / (2 * np.pi) * 5 + turn) % 1.0 < 0.5


def stage(s):
    """What the two worlds are doing."""
    if s.since < 8 or s.drive > 0.5 and (s.drops > 0 or s.storm > 0.6):
        scene = max(0, int(s.scene)) if s.drops else 0
        acts = ("pair", "giants", "one") if s.drops >= 2 else ("fall", "giants", "volley")
        return acts[scene % 3], scene >= 3
    return "ghost" if s.drops and s.calm > 4 and s.togo > 32 else "apart", False


def render(f, rgb):
    st = f.state
    h, riff, xyz, way, road = st["hero"], st["riff"], st["xyz"], st["way"], st["road"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    riff.hear(f.audio, ear, f.dt, s.span)
    coral, rust, jade, deep, shared = (f.colour[k] for k in ("coral", "rust", "jade", "deep", "shared"))
    if f.discontinuity:
        st["dots"], st["sparks"], st["was"], st["thread"], st["meet"], st["mode"] = [], [], None, 0.0, 99.0, ""
    if s.drop:
        st["go"], st["dots"], st["sparks"], st["was"] = 0.0, [], [], None
        # They hit in the corner they were creeping towards
        st["start"] = LOOP.index(HEX[(st["step"] + 1) % 6])
    st["go"] += beats
    go = st["go"]
    mode, late = stage(s)
    quiet = mode in ("apart", "ghost")

    # Each world has its own rhythm: a kick moves Coral on, a snare turns Jade
    hits = np.array([ear.kick, ear.snap], bool)
    st["goal"] += hits * 0.5 + beats * np.array([0.03, 0.02])
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-beats / 0.12))
    st["swell"] = np.where(hits, 1.0, st["swell"] * np.exp(-beats / 0.45))
    # The riff moves the light they share
    st["pluck"] *= np.exp(-beats / 0.5)
    if riff.note:
        st["pluck"] = 1.0
        st["cut"] += 0.5

    # Stepping round the six edges, always opposite each other
    st["pace"] += beats
    wait = 8 if mode == "volley" else 32 if mode == "ghost" else 16
    stepping = mode in ("volley", "ghost") or mode == "apart" and (s.opened >= 96 or s.drops)
    if stepping and s.togo > 16 and st["pace"] >= wait and (ear.beat or st["pace"] > wait + 2):
        st["step"] += 1
        st["pace"] = 0.0
    st["at"] += (st["step"] - st["at"]) * (1 - np.exp(-beats / 0.5))
    close = float(np.clip((16 - s.togo) / 15, 0, 1)) ** 1.4 if quiet else 0.0  # they creep together before a drop
    where = np.array([st["at"] + 0.62 * close, st["at"] + 3 - 1.62 * close])

    if mode == "fall":
        u = go / 2 - 0.45 * np.sin(go * np.pi / 4)  # they hang on to each other, then fling away
        put = np.array([on_path(st["loop"], st["start"] + u), on_path(st["loop"], st["start"] - u)])
        size = np.array([1.3, 1.3])
    elif mode == "pair":
        gap = 0.35 + 0.13 * np.cos(go * np.pi / 4)
        put = np.array([on_path(st["loop"], st["start"] + go / 4 + k * gap) for k in (1, -1)])
        size = np.array([1.45, 1.45])
    elif mode == "giants":
        a = go * np.pi / 16
        out = np.array([np.cos(a), 0.45 * np.sin(a * 2), np.sin(a)]) * (0.88 + 0.42 * np.cos(go * np.pi / 8))
        put, size = np.array([out, -out]), np.array([1.62, 1.62])
    elif mode == "one":
        put, size = np.zeros((2, 3)), np.array([1.80, 1.80])
    else:
        put = np.array([on_path(st["hex"], w) for w in where]).astype(float)
        size = np.full(2, {"apart": (1.15 if s.drops else 0.95) - 0.4 * close, "ghost": 1.35, "volley": 1.05}[mode])
    if mode != st["mode"]:  # fly to the new place, except on a drop or when the one world breaks up: that's a cut
        cut = st["was"] is None or st["mode"] == "one"
        st["slip"] = np.zeros((2, 3)) if cut else st["was"] - put
        if cut:
            st["grow"] = size * 1.0
        st["mode"] = mode
    st["slip"] = st["slip"] * np.exp(-beats / 0.8)
    put = put + st["slip"]
    st["was"] = put
    # Jade only turns up after the first twelve bars
    there = np.array([1.0, 1.0 if s.opened >= 48 or s.drops or not quiet else 0.0])
    st["grow"] += (size * there - st["grow"]) * (1 - np.exp(-beats / (0.02 if s.since < 1 else 1.2)))
    r = st["grow"] * (1 + (0.05 if mode == "one" else 0.16) * st["swell"])

    pa, pb = xyz - put[0].astype(np.float32), xyz - put[1].astype(np.float32)
    da, db = ball(pa, r[0]), ball(pb, r[1])
    ina, inb = inside(da) * (r[0] > 0.05), inside(db) * (r[1] > 0.05)
    lens = ina * inb
    if mode == "giants":  # bold outlines, and one solid pale shape where they share
        fa, fb = skin(da, 0.20), skin(db, 0.20)
        rgb += (fa * (0.7 + 0.3 * st["swell"][0]))[:, None] * coral + (fb * (0.7 + 0.3 * st["swell"][1]))[:, None] * jade
        # The riff knocks a single dark bite out of it, a sixth of the way on with each note
        bite = np.arctan2(xyz[:, 2], xyz[:, 0]) / (2 * np.pi) + st["cut"] / 3
        lens = lens * (bite % 1.0 > 0.14)
    elif mode == "one":  # one world, half of each, and the seam between them is what they share
        a = go * np.pi / 8
        n = np.array([np.cos(a) * 0.8, 0.6, np.sin(a) * 0.8], np.float32)
        side = xyz @ n
        hot = np.where(side > 0, bands(xyz, 1.6, st["turn"][0]), wedges(xyz, st["turn"][1]))
        level = np.where(side > 0, 0.8 + 0.2 * st["swell"][0], 0.8 + 0.2 * st["swell"][1])
        rgb += (ina * level * hot)[:, None] * np.where((side > 0)[:, None], coral, jade)
        lens = np.clip(2 - np.abs(side) / 0.09, 0, 1)
    elif mode == "ghost":  # crescents that wax and wane, one arm of the corner at a time
        for p, d, a, tint, k in ((pa, da, ina, coral, 0.0), (pb, db, inb, jade, np.pi)):
            turn = go * np.pi / 16 + k
            to = np.array([np.cos(turn), np.sin(turn * 0.5), np.sin(turn)], np.float32) * 0.6
            dark = inside(ball(p - to, 1.02))
            rgb += (a * (1 - dark) * 0.95)[:, None] * tint
        lens = lens * 0
    else:
        level = 0.65 if mode == "apart" else 0.8
        glow = level + (1.0 - level) * st["swell"]
        only_a, only_b = ina * (1 - lens), inb * (1 - lens)
        sa, sb = np.zeros(len(xyz), bool), np.zeros(len(xyz), bool)
        ia, ib = np.flatnonzero(only_a), np.flatnonzero(only_b)
        sa[ia] = bands(pa[ia], max(r[0], 0.1), st["turn"][0])
        sb[ib] = wedges(pb[ib], st["turn"][1])
        rgb += (only_a * sa * glow[0])[:, None] * coral + (only_a * ~sa * 0.5)[:, None] * rust
        rgb += (only_b * sb * glow[1])[:, None] * jade + (only_b * ~sb * 0.5)[:, None] * deep
    if mode == "fall" and late:  # the second time round each has a moon flying ahead of it
        for k, tint in ((1, coral), (-1, jade)):
            moon = on_path(st["loop"], st["start"] + k * (u + 1.0 + 0.35 * np.sin(go * np.pi / 2)))
            rgb += inside(ball(xyz - moon, 0.24))[:, None] * tint

    # Going through each other throws off a shell
    near = float(np.linalg.norm(put[0] - put[1])) < 0.35
    if mode == "fall" and near and not st["near"] and st["meet"] > 2 or s.drop:
        st["meet"], st["spot"] = 0.0, st["loop"][st["start"]] if s.drop else put.mean(axis=0).astype(np.float32)
        st["big"] = 1.0 if s.drop else 0.72
    st["near"] = near
    st["meet"] += beats
    meet = st["meet"]
    if 1.5 < meet < 5 and mode == "fall":
        shell = skin(ball(xyz - st["spot"], 0.5 + 1.15 * (meet - 1)), 0.15) * (1.25 - meet / 4)
        left = pa[:, 0] * pb[:, 0] > 0
        rgb += shell[:, None] * np.where(left[:, None], coral, jade)
    if mode == "pair" or mode == "giants" and s.drops >= 2:  # one ring for both, tipping over every sixteen beats
        mid = xyz - put.mean(axis=0).astype(np.float32)
        a = go * np.pi / 8
        up = np.array([np.sin(a) * 0.7, 0.72, np.cos(a) * 0.7], np.float32)
        off = np.abs(mid @ (up / np.linalg.norm(up)))
        ring = np.clip(2 - off / 0.09, 0, 1) * (np.square(mid).sum(axis=1) > 1.45 ** 2)
        rgb += (ring * (0.6 + 0.4 * st["swell"][1]))[:, None] * AMBER

    # The stand-off: a kick sends dots both ways round from Coral, a snare from Jade
    if mode == "volley":
        st["dots"] += [[i, 0.0, st["at"] + 3 * i] for i in (0, 1) if hits[i]]
    for d in st["dots"]:
        d[1] += beats * 1.5
        apart = np.abs((way - d[2] + 3) % 6 - 3)  # from where it set off, either way
        rgb[road] += ((apart < d[1]) & (apart > d[1] - 0.22))[:, None] * (coral, jade)[d[0]]
    st["dots"] = [d for d in st["dots"] if d[1] < 3.2][-8:]
    rgb *= s.light

    # The voice: the threads when they're apart, the shared light when they touch
    voice = h.level * h.shine
    if h.note:
        st["side"] = st["side"] ^ 1 if there[1] else 0
        if quiet or mode == "volley":
            st["sparks"].append([st["side"], 0.0])
    if quiet or mode == "volley":
        goal = (0.25 + 0.75 * h.held) * (2.2 if mode == "ghost" else 1.38) * (1 - 0.7 * close) * (h.shine > 0.1)
        st["thread"] += (goal - st["thread"]) * (1 - np.exp(-beats / (0.7 if goal > st["thread"] else 2.0)))
        reach = st["thread"]
        back = 1 if mode == "ghost" else -1  # in the breakdown they reach past each other
        far = ((way - where[0]) % 6, (back * (way - where[1])) % 6)
        for i, tint in enumerate((coral, jade)):
            if there[i] < 1:
                continue
            tip = np.clip(2 - np.abs(far[i] - reach) / 0.05, 0, 1) * (reach > 0.05)
            lit = 1.0 if st["side"] == i else 0.45
            rgb[road] += (((far[i] < reach) * 0.6 * voice * lit)[:, None] * tint
                          + (tip * (0.3 + 0.7 * voice) * lit)[:, None] * shared) * s.hero_light
        for d in st["sparks"]:  # every syllable
            d[1] += beats * 0.9
            rgb[road] += (np.abs(far[d[0]] - d[1]) < 0.075)[:, None] * shared * s.hero_light
    st["sparks"] = [d for d in st["sparks"] if d[1] < (2.9 if mode == "ghost" else 1.45)][-6:]
    shine = (0.62 + 0.38 * max(voice, st["pluck"])) * s.hero_light
    rgb *= (1 - lens)[:, None]
    rgb += (lens * shine)[:, None] * shared

    # The collision: a hard pale ball, and a beat later it's in two halves
    if meet < 2 and s.drops and (mode == "fall" or s.since < 8):
        rgb *= 0.0 if st["big"] == 1.0 else 0.5
        if s.since >= 2:  # later hits dim with the rest of the show before a drop
            coral, jade, shared = coral * s.light, jade * s.light, shared * s.light
        spot = st["spot"]
        d = xyz - spot
        gap = np.sqrt(np.square(d).sum(axis=1))
        half = (d @ np.cross(spot, (0.3, 1.0, -0.6)).astype(np.float32)) > 0
        if s.drops >= 2 and s.since < 8:  # the second time, opposite corners at once and a ring between
            other = np.sqrt(np.square(xyz + spot).sum(axis=1))
            level = np.abs(xyz @ spot) / np.linalg.norm(spot)
            if meet < 1:
                rgb[np.minimum(gap, other) < 1.5] = shared
            else:
                rgb[gap < 1.85], rgb[other < 1.85] = coral, jade
                rgb[np.minimum(gap, other) < 0.75] = shared
            rgb[level < 0.12] = AMBER
        else:
            size = 2.4 * st["big"]
            pale = gap < (size * 0.8 if meet < 1 else size * 0.35)
            rgb[gap < size] = np.where(half[:, None], coral, jade)[gap < size]
            rgb[pale] = shared
