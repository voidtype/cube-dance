"""A love affair packing its bags. A heart-red ball (the singer) rolls round the frame like a room it
is leaving: it swells with the voice, and wherever it has been only one thin cold line is left, with
hollow brackets where each word was sung, like the pale marks where pictures hung.

Verse: one ball, one cold line behind it, and brass suitcase latches that clack shut on the beat.
Breakdown: the ball sits in the bottom of the case, trying one corner then the next, under a slow lid.
First drop: the lid is shut and there are two hearts. They split at a corner, roll three edges by
different ways and crash together on every bar. Second drop: the other one is a hollow white outline,
and where they should meet there's a hole in the light. Third: it rolls alone and the marks stay.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, slab, turned

API = 1
SONG = {"title": "Love Is Gone - Fred Riester & Joachim Garraud Radio Edit Remix",
        "artist": "David Guetta, Chris Willis, Fred Riesterer, Joachim Garraud", "bpm": 128.0, "seconds": 199}
SWATCHES = {"heart": "#ff0a1e", "blush": "#ff5a4a", "cold": "#cfe6ff", "brass": "#ff9a1f"}
KNOBS = {"ball": Knob(1.0, 0.6, 1.5), "marks": Knob(1.0, 0.0, 1.5)}
PADS = {"embrace": Pad("fire", "heart"), "gone": Pad("hold", "cold")}
TOUR = (0, 4, 6, 2, 3, 7, 5, 1)  # once through every corner and home
WAYS = (((4, 2, 1), (1, 4, 2)), ((2, 1, 4), (4, 2, 1)), ((1, 4, 2), (2, 1, 4)))


def setup(cube):
    # The strip on the outside of each edge is the thin line that stays behind
    far = np.sort(np.abs(cube.xyz), axis=1)[:, 1:].sum(axis=1)
    thin = np.zeros(cube.n, bool)
    for path in cube.paths:
        runs = [np.arange(r.start, r.stop) for r in cube.runs if np.isin(r.start, path)]
        if runs:
            thin[max(runs, key=lambda r: round(float(far[r].mean()), 3))] = True
    return {"xyz": np.asarray(cube.xyz, np.float32), "hero": Hero("voice", 300, 1100), "score": Score(), "at": Place(cube), "thin": thin,
            "left": np.full(cube.n, 99.0, np.float32), "c": np.asarray(cube.corner_xyz, np.float32),
            "n": 0, "part": 0.0, "tour": 0.0, "marks": [], "roll": 0.0, "hug": 9.0, "hug_at": 0, "size": 0.3, "lid": 1.0,
            "far": np.full(cube.n, 9.0, np.float32), "raging": False, "act": 0}


def along(corners, start, turns, go):
    """Where a ball is after going this many edges from a corner."""
    here = start
    for t in turns:
        there = here ^ t
        if go < 1:
            return corners[here] + (corners[there] - corners[here]) * go
        here, go = there, go - 1
    return corners[here]


def render(f, rgb):
    st, c, xyz, g = f.state, f.colour, f.state["xyz"], f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 0.25 + 3 * f.energy)
    if f.discontinuity:
        st["marks"].clear()
        st["left"][:] = 99.0
        st["hug"] = 9.0
        st["raging"], st["act"] = False, 0
    # A chorus that comes back without a breakdown before it still moves the story on
    chorus = s.storm > (0.62 if st["raging"] else 0.85) and s.drops > 0
    begin = s.drop or chorus and not st["raging"]
    st["raging"] = chorus = chorus or s.drop
    st["act"] += begin
    calm = s.calm > 4 and not chorus

    # The clock steps on the beats that are heard and coasts when there are none
    st["part"] += beats
    if begin:
        st["n"], st["part"] = 0, 0.0
    elif ear.beat and st["part"] > 0.5 or st["part"] >= 1.2:
        st["n"] += 1
        st["part"] = 0.0
    part = min(1.0, st["part"])
    push = 1 - (1 - part) ** 2.2  # shoved on the beat, rolling to a stop

    # --- where the hearts are ------------------------------------------------------
    act = 3 if f.pad["gone"].held else (st["act"] - 1) % 3 + 1 if st["act"] else 0
    ghost = None
    want = (0.26 + 0.24 * h.level * h.shine + 0.05 * ear.thump * s.drive) * f.knob["ball"]
    st["size"] += (want - st["size"]) * (1 - np.exp(-f.dt / 0.05))
    r = st["size"] * f.size
    if chorus:
        bar, step = divmod(st["n"], 4)
        a, b = WAYS[bar // 2 % 3]
        start = (5, 3, 6, 0)[bar // 8 % 4] ^ (7 if bar % 2 else 0)
        go = 0.0 if step == 0 else step - 1 + push  # one beat together, three beats apart
        one = along(st["c"], start, a, go)
        two = along(st["c"], start, b, go)
        apart = bar // 8 % 2 == 1
        if apart:  # always at opposite ends of the room, never touching
            two = -one
        if step == 0 and part < 0.1 and (st["hug"] > 1 or begin):
            st["hug"], st["hug_at"] = 0.0, start
            st["far"] = ball(xyz - st["c"][start], 0)
        r = max(r + 0.12, 0.5)
        reds = [one, two] if act == 1 else [one]
        ghost = two if act == 2 else None
    else:
        st["tour"] += beats * (0.0 if calm else 0.5)
        k = int(st["tour"])
        a, b = st["c"][TOUR[k % 8]], st["c"][TOUR[(k + 1) % 8]]
        spot = a + (b - a) * (st["tour"] - k)
        if calm:
            # it settles into the case, and every four bars rolls over to the next corner of the floor
            floor = (0, 4, 5, 1)
            turn, went = divmod(s.calm / 16 + floor.index(TOUR[(k + 1) % 8] & 5), 1)
            a, b = st["c"][floor[int(turn) % 4]], st["c"][floor[(int(turn) + 1) % 4]]
            spot = a + (b - a) * np.clip(went * 4 - 3, 0, 1)
            r = r * 1.35 + 0.35 * min(1.0, (s.calm - 4) / 8)
        reds = [spot]
    if f.pad["embrace"].pressed:
        st["hug"], st["hug_at"] = 0.0, int(f.cube.rng.integers(8))
        st["far"] = ball(xyz - st["c"][st["hug_at"]], 0)
    st["hug"] += beats

    # --- what's left behind ----------------------------------------------------------
    left = st["left"]
    left += beats
    balls = [ball(xyz - p, r) for p in reds]
    for d in balls:
        left[d < 0] = 0.0
    stay = (12.0, 5.0, 4.0, 16.0)[act] if chorus or not s.drops else 14.0
    kept = np.clip((stay - left) * 2, 0, 1) * (left > 0)
    cooled = np.clip(left / 1.5, 0, 1)[:, None]
    line = st["thin"] * kept * (0.42 if chorus else 0.34) * alive * f.knob["marks"]
    rgb += (c["blush"] * (1 - cooled) + c["cold"] * cooled) * line[:, None]
    if chorus:  # the frame it rolled over is still warm, full width, until it goes cold behind it
        warm = np.clip((1.7 - left) * 6, 0, 1) * (left > 0) * (0.35 + 0.35 * ear.thump)
        rgb += c["heart"] * (warm * alive)[:, None]
    # Each word leaves the shape of the ball it was
    if h.note and not calm:
        st["marks"] = st["marks"][-6:] + [[0.0, skin(ball(xyz - reds[0], r + 0.05), 0.055)]]
    for m in st["marks"]:
        m[0] += beats
    st["marks"] = [m for m in st["marks"] if m[0] < 8]
    for age, shape in st["marks"]:
        rgb += c["cold"] * (shape * (1 - age / 8) * 0.9 * alive * f.knob["marks"])[:, None]

    # --- brass latches: two blocks on a pair of posts, clacking together on the beat ----
    if not chorus and s.drive > 0.4 and s.opened > 0:
        gap = 0.85 * np.clip(st["part"] * 1.15 - 0.15, 0, 1)
        gap = gap if part < 0.7 else gap * (1 - ((part - 0.7) / 0.3) ** 3)
        side = np.where(st["n"] // 16 % 2, g.x * g.z, -g.x * g.z) > 0  # one pair of posts, then the other
        block = g.post * side * (np.abs(np.abs(g.y) - gap) < 0.09)
        rgb += c["brass"] * (block * s.drive * alive * (0.35 + 0.75 * ear.thump))[:, None]

    # --- the suitcase: a lid hinged along the back, seen only where it cuts the frame ----
    togo = np.clip(s.togo / 16, 0, 1) if s.togo < 90 else 0.5 + 0.5 * np.cos(s.calm * np.pi / 16)
    st["lid"] += (togo - st["lid"]) * (1 - np.exp(-beats / 1.5))
    if calm:
        case = min(1.0, (s.calm - 4) / 4) * alive
        p = turned(xyz, pitch=-1.45 * st["lid"], at=(0.0, -0.45, -1.3))
        lid = skin(slab(p, 0.035), 0.09) * (p[:, 2] > -0.1)
        rgb += c["brass"] * (lid * case * 0.9)[:, None]
        base = (g.y < -0.95) * st["thin"]
        rgb += c["brass"] * (base * case * 0.35)[:, None]

    # --- the embrace: a heart bursting out of the corner they met in ---------------------
    if st["hug"] < 1.6:
        t = st["hug"]
        far = st["far"]
        big = st["n"] < 4 and chorus  # the first one of a chorus is already huge when it lands
        size = (0.9 if big else 0.35) + (1.9 if big else 1.43) * (1 - np.exp(-3.5 * t))
        fade = np.clip(1.6 - t, 0, 1) ** 1.5
        if act == 1 or act == 0:
            rgb += c["heart"] * (skin(far - size, 0.22) * fade + (0.95 if big else 0.45) * inside(far - size) * fade * (t < 1 or big))[:, None]
        elif act == 2:  # nobody's there: only the edge of it, and dark inside
            rgb *= (1 - inside(far - size) * fade)[:, None]
            if big:  # the room is full of red, and the hole eats it
                rgb += c["heart"] * (inside(np.maximum(size - far, far - size - 0.9)) * fade)[:, None]
            rgb += c["cold"] * (skin(far - size, 0.34 if big else 0.12) * fade)[:, None]
        else:
            for q in (1.0, 0.72, 0.44):  # three empty rings, spreading
                rgb += c["cold"] * (skin(far - (1.2 if big else 1.5) * size * q, 0.2 if big else 0.08) * fade * 0.9)[:, None]
    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- the hearts themselves, last ------------------------------------------------------
    st["roll"] += beats * (0.0 if calm else 3.0 if chorus else 1.4)
    glow = (0.5 + 0.7 * h.level + 0.25 * ear.thump * s.drive) * alive * s.hero_light
    for p, d in zip(reds, balls):
        body = inside(d, 0.02)
        rgb *= (1 - body)[:, None]
        q = xyz - p
        turn = np.cos(st["roll"]) * (q[:, 0] + q[:, 2]) + np.sin(st["roll"]) * q[:, 1]
        seam = np.clip(1.6 - np.abs(turn) / 0.05, 0, 1) if not calm else 0.0  # so you see it roll
        rgb += c["heart"] * (body * glow * (1 - 0.8 * seam) * 1.15)[:, None]
        rgb += c["blush"] * (inside(d + 0.6 * r, 0.05) * glow * h.level * 0.5)[:, None]
    if ghost is not None:
        d = ball(xyz - ghost, r + 0.08)
        rgb *= (1 - inside(d))[:, None]
        rgb += c["cold"] * (skin(d, 0.10) * alive * s.hero_light * 1.1)[:, None]
    f.light("embrace", c["heart"], 0.3 + 0.7 * h.level)
