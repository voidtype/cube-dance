"""A giant abacus. The eight level edges are rods, with fat lime beads and black beads (only a thin
rim shows) threaded on them. Every bass note flicks one bead across until it clicks against the rest,
and when a lower rod is full a red bead climbs the post to carry one to the rod above.
The intro counts on one side only, one bead at a time. The breakdown is one lost bead rolling round the
top. The drop tips the whole frame: every bead slams into one corner on the beat, the corner post rings
like a struck rod, and the frame tips again to the next corner. In between the sum is done in a hurry on
all sides, and from the second drop the frame is stood on end so the posts fill with falling beads too.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "03. Hamdi - Counting (Simula Remix)", "artist": "", "bpm": 175.0, "seconds": 263}
SWATCHES = {"lime": "#A8FF00", "hot": "#F6FFB0", "rim": "#4C8A00", "carry": "#FF2A08", "wood": "#5A2606"}

GAP, END, FAT = 0.42, 0.95, 0.19   # metres between beads, the last bead's place, half a bead
SLOT = np.arange(4) * GAP
LEFT, RIGHT = -END + SLOT, END - SLOT[::-1]
# Rods: 0-3 along x (low back, low front, high back, high front), 4-7 the posts, 8-11 along z (low left,
# high left, low right, high right). A side is its low rod, its high rod and the post a carry climbs.
SIDES = [(1, 3, 7), (10, 11, 6), (0, 2, 4), (8, 9, 5)]
LEVEL = [0, 1, 2, 3, 8, 9, 10, 11]
# The corner a tip runs to, as signs of x and z, and its post
TIPS = [(1, 1, 7), (-1, -1, 4), (1, -1, 6), (-1, 1, 5)]


def setup(cube):
    g = Place(cube)
    p = cube.xyz
    axis = np.abs(p).argmin(axis=1)
    side = (p > 0).astype(int)
    rod = np.select([axis == 0, axis == 1], [side[:, 1] * 2 + side[:, 2], 4 + side[:, 0] * 2 + side[:, 2]],
                    8 + side[:, 0] * 2 + side[:, 1])
    u = p[np.arange(cube.n), axis]
    off = np.sqrt(np.maximum(np.square(np.abs(p) - 1.15).sum(axis=1) - np.square(np.abs(u) - 1.15), 0))
    return {"hero": Hero("stab", 180, 1300), "score": Score(), "at": g, "rod": rod, "u": u.astype(np.float32),
            "fat": (FAT * (1.12 - 0.9 * np.clip(off - 0.13, 0, 0.2))).astype(np.float32),
            "x": np.tile(LEFT, (12, 1)), "v": np.zeros((12, 4)), "goal": np.tile(LEFT, (12, 1)),
            "hit": np.zeros((12, 4)), "show": np.zeros(12), "climb": np.full(4, -1.0), "ring": np.zeros(12),
            "sum": np.zeros(12, int), "turn": 0, "tip": 0, "sent": -1, "roll": 0.0, "wait": np.zeros(4)}


def push(d, rod, count):
    """Set a rod to a number: that many beads belong at the far end."""
    d["sum"][rod] = count
    d["goal"][rod] = np.where(np.arange(4) >= 4 - count, RIGHT, LEFT)


def add(d, side):
    low, high, post = SIDES[side]
    if d["wait"][side] > 0:
        return
    if d["sum"][low] < 4:
        push(d, low, d["sum"][low] + 1)
    else:                       # full: clear it and carry one up
        push(d, low, 0)
        d["climb"][side] = 0.0
        d["wait"][side] = 0.4


def tip(d, to, posts, high):
    sx, sz, post = TIPS[to % 4]
    for r in LEVEL:
        s = sx if r < 4 else sz
        d["goal"][r] = RIGHT if s > 0 else LEFT
        d["sum"][r] = 4 if s > 0 else 0
    if posts:
        d["goal"][4:8] = RIGHT if high else LEFT
    return post


def render(f, rgb):
    d, c, dt = f.state, f.colour, f.dt
    h, s = d["hero"], d["score"].follow(f, d["hero"])
    beats, ear = dt / s.span, s.ear
    if f.discontinuity:
        d["climb"][:], d["hit"][:], d["ring"][:], d["wait"][:] = -1, 0, 0, 0
    alive = min(1.0, 4 * f.energy)
    raging = s.storm > 0.5
    scene = s.scene % 4 if raging else -1
    second = s.drops >= 2
    tipping = scene in (0, 2)
    upright = second and tipping
    since = ear.beats - s._began if raging else ear.beats
    d["wait"] = np.maximum(0, d["wait"] - beats)

    # --- the sum ------------------------------------------------------------------
    if s.drop:                                   # everything is already flying: it lands on the beat
        post = tip(d, s.drops - 1, upright, False)
        d["x"] = d["goal"] - 0.18 * np.sign(d["goal"].mean(axis=1, keepdims=True) + 1e-6)
        d["v"] = 9.0 * np.sign(d["goal"] - d["x"])
        d["climb"][:] = -1
        d["ring"][post], d["sent"], d["tip"] = 1.6, 0, s.drops
    elif tipping:
        every = 4 if scene == 0 else 2
        n = since // every
        if since % every == every - 1 and f.audio.beat > 0.55 and d["sent"] != n and s.since > 1.5:
            d["sent"], d["tip"] = n, d["tip"] + 1   # let go a little early, so they land on the beat
            tip(d, d["tip"] - 1, upright, d["tip"] % 2 == 0)
        if ear.beat and since % every == 0 and s.since > 1.5:
            d["ring"][TIPS[(d["tip"] - 1) % 4][2]] = 1.0
        d["climb"][:] = -1
    elif h.note and alive > 0.2:
        act = 0 if s.drops or raging else min(3, s.opened // 32)
        if raging:
            for k in range(4):                  # all four sides in a hurry, a different one leading
                if k % 2 == d["turn"] % 2 or second:
                    add(d, k)
        elif s.drive > 0.5:
            add(d, 0)
            if act >= 1 or s.drops:
                add(d, 2)
            if act >= 2:
                add(d, 1 + 2 * (d["turn"] % 2))
        else:
            add(d, 0)
        d["turn"] += 1
    for k in np.flatnonzero(d["climb"] >= 0):
        low, high, post = SIDES[k]
        d["climb"][k] += beats / 0.8
        if d["climb"][k] >= 1:
            d["climb"][k] = -1
            push(d, high, (d["sum"][high] + 1) % 5)

    # --- beads speed up as they slide, and click when they meet -------------------------
    x, v, goal = d["x"], d["v"], d["goal"]
    way = goal - x
    moving = np.abs(way) > 1e-4
    step = min(beats, 0.2)
    v = np.where(moving, v + np.sign(way) * 11.0 * step, 0.0)
    new = x + v * step
    there = moving & ((goal - new) * way <= 0)
    fast = np.abs(v)
    d["hit"] = np.where(there & (fast > 1.2), 1.0, d["hit"] * np.exp(-beats / 0.55))
    d["v"] = np.where(there, np.where(fast > 2.5, -0.22 * v, 0.0), v)
    d["x"] = np.where(there, goal - np.sign(way) * 2e-4 * (fast > 2.5), new)

    # --- which rods can be seen ------------------------------------------------------
    want = np.zeros(12)
    if raging:
        want[LEVEL] = 1.0
        want[4:8] = float(upright)
    elif s.drive > 0.5 or s.opened < 8:
        act = min(3, s.opened // 32) if not s.drops else 2
        for k in ([0], [0, 2], [0, 1, 2, 3], [0, 1, 2, 3])[act]:
            want[SIDES[k][0]] = 1.0
            want[SIDES[k][1]] = 1.0 if act or s.drops else 0.6
    else:
        want[[1, 3, 11]] = 0.55
    d["show"] += (want - d["show"]) * (1 - np.exp(-beats / (0.15 if raging else 1.0)))
    seen = (d["show"][d["rod"]] * alive).astype(np.float32)

    u, rod, fat = d["u"], d["rod"], d["fat"]
    # the beads on a rod keep their order, so the nearest one is found by the gaps between them
    spots = d["x"].astype(np.float32)
    k = np.zeros(len(u), np.intp)
    for j in range(3):
        k += u > (0.5 * (spots[:, j] + spots[:, j + 1]))[rod]
    gap = np.abs(u - spots[rod, k])
    body = np.clip((fat - gap) * 45 + 0.5, 0, 1)
    rim = body * np.clip((gap - fat + 0.05) * 45, 0, 1)
    hit = d["hit"][rod, k].astype(np.float32)
    green = (k % 2 == 1) if raging and scene == 3 else (k % 2 == 0)
    bright = 0.74 + 0.16 * ear.thump * s.drive + 0.3 * hit
    lime = body * green * seen
    dark = rim * ~green * seen
    d["ring"] *= np.exp(-beats / 0.8)
    ring = d["ring"][rod].astype(np.float32)   # the post they slammed into rings, ends to middle
    bar = np.clip((ring * 1.3 - (1.3 - np.abs(u))) * 25, 0, 1) * (ring > 0.03)
    paint = np.stack((
        (1 - body) * seen * 0.32,              # the rod, only just there, hidden behind the beads
        lime * bright + dark * hit + bar * np.minimum(ring, 1) * 0.75,
        lime * hit * hit * 0.6 + bar * np.clip(ring - 0.55, 0, 1),
        dark * (1 - 0.5 * hit)), 1).astype(np.float32)
    rgb += paint @ np.array([c["wood"], c["lime"], c["hot"], c["rim"]], np.float32)

    # --- the breakdown: one bead lost, rolling round the top of the frame ---------------------
    calm = (1 - s.drive) * min(1.0, s.calm / 6) * (not raging) * alive
    d["roll"] = (d["roll"] + beats * 0.125 * (1 + 0.8 * h.level)) % 4
    if calm > 0.02:
        side, part = int(d["roll"]), d["roll"] % 1 * 2.5 - 1.25
        r, sign = ((3, 1), (11, -1), (2, -1), (9, 1))[side]
        on = (rod == r) * np.clip((0.24 - np.abs(u - sign * part)) * 45, 0, 1)
        rgb *= 1 - 0.6 * calm
        rgb += c["lime"] * (on * calm * (0.55 + 0.45 * h.level))[:, None]
        trail = (rod == r) * ((u - sign * part) * sign < 0) * np.clip(1 - np.abs(u - sign * part) / 1.1, 0, 1)
        rgb += c["rim"] * (trail * calm * 0.45)[:, None]
    rgb *= s.light

    # --- the carry, last, so it's always the clearest thing ----------------------------------
    for k in np.flatnonzero(d["climb"] >= 0):
        low, high, post = SIDES[k]
        q = d["climb"][k]
        at = -1.2 + 2.4 * (q * q * (3 - 2 * q))
        on = (rod == post) * np.clip((0.2 - np.abs(u - at)) * 45 + 0.5, 0, 1) * s.hero_light
        rgb *= (1 - on)[:, None]
        rgb += c["carry"] * on[:, None] + c["hot"] * (on * (np.abs(u - at) < 0.06) * 0.6)[:, None]
