"""A shift worker's punch clock. The frame is a dull orange time card, ruled into square cells. A
steel jaw drops down a post on every beat, bites a white hole out of the card and jerks back up,
deeper with each beat of the bar, and the fourth takes a double bite. Snares print a red LATE stamp
on the rails and the song's stabs ink single squares. With the beat gone the card is ejected and
the front is a clock face: one hand ticks round it, dragging an orange wedge. The drop slams the
card back in crooked. It jams, jerks to a new angle on each kick, and the jaw hammers holes right
round the frame. The second drop feeds a second card across the first and hammers from both ends."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "I Go Hard, I Go Home - Ascii.Disko Remix", "artist": "The Presets/Ascii.Disko", "bpm": 131.0, "seconds": 416}
SWATCHES = {"card": "#ff6a08", "steel": "#e6f2ff", "late": "#ff0a18", "oil": "#23405c"}
ROWS = 6  # cells along each edge


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    axis = np.abs(p).argmin(axis=1)
    along = (p[np.arange(g.n), axis] + 1) / 2 * ROWS
    k = np.clip(along.astype(int), 0, ROWS - 1)
    cell = g.edge * ROWS + k
    count = np.maximum(np.bincount(cell, minlength=12 * ROWS), 1)
    mid = np.stack([np.bincount(cell, v, 12 * ROWS) / count for v in p.T], 1)
    front = np.flatnonzero(mid[:, 2] > 0.6)
    front = front[np.argsort(np.arctan2(mid[front, 0], mid[front, 1]) % TAU)]  # clockwise from noon
    gap = np.linalg.norm((mid[front][:, None] * [1, 1, -1]) - mid[None], axis=2)
    mirror = gap.argmin(axis=1)
    post = [[[np.linalg.norm(mid - [sx, (r + 0.5) / ROWS * 2 - 1, sz], axis=1).argmin() for r in range(ROWS)]
             for sz in (1, -1)] for sx in (-1, 1)]
    return {"hero": Hero("stab"), "score": Score(), "at": g, "cell": cell, "mid": mid,
            "square": (np.abs(along - k - 0.5) < 0.40).astype(np.float32),
            "ring": front, "far": mirror, "post": np.array(post),
            "clock": np.arctan2(g.x, g.y) / TAU % 1.0, "face": np.abs(g.z) > 0.72,
            "sideways": axis == 0, "depth": np.where(g.z > 0, 1.0, 0.55).astype(np.float32),
            "hole": np.zeros(72), "hot": np.zeros(72), "ink": np.zeros(72),
            "stamp": 0.0, "work": 0.0, "tilt": 0.0, "slip": 0.0, "hand": 0.0, "step": 0, "press": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    hole, hot, ink = st["hole"], st["hot"], st["ink"]
    if f.discontinuity:
        hole[:] = hot[:] = ink[:] = 0
        st.update(work=0.0, hand=0.0, stamp=0.0, press=0.0)
    alive = min(1.0, 3 * f.energy)
    hot *= np.exp(-beats / 0.7)
    ink *= np.exp(-beats / 0.6)
    st["stamp"] *= np.exp(-beats / 0.4)
    st["press"] *= np.exp(-beats / 0.45)
    st["work"] += (float(s.drive > 0.45) - st["work"]) * (1 - np.exp(-beats / 1.2))
    work, jam = st["work"], s.since < 128 and s.storm > 0.5
    twice = s.drops % 2 == 0 and s.drops > 0
    n = ear.beats
    if s.drop:
        hole[:] = 0
        st["step"] = 0
        st["press"] = 1.0
    go = ear.beat and s.drive > 0.4
    row = (4, 3, 2, 0)[n % 4]
    side = n // 4 % 2
    if go:
        st["press"] = 1.0
        if n % 8 == 0:
            hole[:] = 0  # a fresh line of the card
        if jam:
            st["step"] += 1
            i = st["step"]
            ring = st["ring"]
            at = [(i + j * 8) % 24 for j in range(3)]
            if twice:
                at += [(-i - j * 8) % 24 for j in range(3)]
            hole[ring[at]], hot[ring[at]] = 1, 1
            hole[st["far"][at]] = 1  # seen right through the card
        bite = st["post"][:, :, [row, min(5, row + 1)] if n % 4 == 3 else [row]] if jam else \
            st["post"][side][:, [row, min(5, row + 1)] if n % 4 == 3 else [row]]
        hole[bite.ravel()], hot[bite.ravel()] = 1, 1
    if ear.snap and s.drive > 0.3:
        st["stamp"] = 1.0
    if h.note:
        col = int(np.clip(h.pitch * 1.4 * ROWS, 0, ROWS - 1))
        near = np.abs(st["mid"][:, 0] - ((col + 0.5) / ROWS * 2 - 1)) < 0.12
        ink[near & (st["mid"][:, 2] > 0.6) & (np.abs(st["mid"][:, 1]) > 0.6)] = 1

    # The card goes in from the left. On the drop it jams, a little more crooked with every kick.
    lean = (0.42, -0.30, 0.62, -0.50)[n % 4] if jam else 0.0
    slip = (0.30, -0.35, 0.1, -0.15)[n % 4] if jam else 0.0
    quick = 1 - np.exp(-beats / 0.09)
    st["tilt"] += (lean - st["tilt"]) * quick
    st["slip"] += (slip - st["slip"]) * quick
    a, b = np.cos(st["tilt"]), np.sin(st["tilt"])
    u = g.x * a + g.y * b - st["slip"]
    squeeze = float(np.clip(s.togo / 12, 0, 1))  # pulled out again before a drop
    if jam:
        half = 0.62 + 0.16 * ear.rumble
        reach = -1.3 + 5 * min(1.0, s.since / 0.8)
        card = (np.abs(u) < half) & (g.x < reach)
        if twice:
            v = g.x * a - g.y * b + st["slip"]
            card |= (np.abs(v) < 0.42) & (-g.x < reach)
        level = 0.62 + 0.35 * st["press"]
    else:
        bar = (n + (min(1.0, f.audio.beat * 3) if ear.drive > 0.4 else 0)) % 16
        card = (g.z > 0.70) & (g.x < -1.1 + 2.4 * min(1.0, bar / 6 + 0.35) * squeeze)
        level = (0.30 + 0.16 * ear.rumble + 0.10 * st["press"]) * (0.35 + 0.65 * squeeze)
    paper = st["square"] * card * (1 - hole[st["cell"]]) * st["depth"] * level * work * alive
    rgb += paper[:, None].astype(np.float32) * c["card"]

    # Snare: LATE, in red, across the rails
    if st["stamp"] > 0.03:
        up = g.y > 0 if n % 2 or twice else g.y < 0
        mark = st["sideways"] & up & (np.abs(g.x) < 0.68)
        rgb += (mark * st["depth"] * (st["stamp"] * work * alive * (1.0 if jam else 0.8)))[:, None].astype(np.float32) * c["late"]

    # The jaw: hangs at the top, falls in the last quarter of the beat, bites on the beat
    p = f.audio.beat % 1.0
    lift = 0.0 if p < 0.12 else min(1.0, (p - 0.12) / 0.2) if p < 0.72 else max(0.0, 1 - ((p - 0.72) / 0.28) ** 2)
    ahead = n + (p > 0.6)
    bite_y = ((4, 3, 2, 0)[ahead % 4] + 0.5) / ROWS * 2 - 1
    y = bite_y + (0.95 - bite_y) * lift
    here = g.post | g.corner
    if not jam:
        here = here & (g.x * (1 if ahead // 4 % 2 else -1) > 0.6)
    else:
        here = here & (np.abs(g.x) > 0.6)
    blade = here & (g.y > y) & (g.y < y + 0.42)
    arm = here & (g.y >= y + 0.42) & (np.abs(g.x) > 0.93)
    steel = work * alive * st["depth"] * (blade * 0.95 + arm * 0.22)
    rgb += steel[:, None].astype(np.float32) * c["steel"]

    # Nobody working: the clock face, one tick a beat
    rest = (1 - work) * alive
    if ear.beat or f.audio.beat_confidence < 0.4 and int(f.t / s.span) != int((f.t - f.dt) / s.span):
        st["tick"] = st.get("tick", 0) + 1
    goal = st.get("tick", 0) / 16
    st["hand"] += (goal - st["hand"]) * (1 - np.exp(-beats / 0.08))
    if rest > 0.02:
        behind = (st["hand"] - st["clock"]) % 1.0
        wedge = np.clip(1 - behind / 0.45, 0, 1) ** 1.3 * 0.55 * st["square"]
        tip = (behind < 0.035) | (behind > 0.975)
        hour = np.abs((st["clock"] * 12 + 0.5) % 1.0 - 0.5) < 0.13
        k = st["face"] * st["depth"] * rest
        rgb += (k * wedge)[:, None].astype(np.float32) * c["card"]
        rgb += (k * hour * 0.55)[:, None].astype(np.float32) * c["oil"]
        rgb += (k * tip)[:, None].astype(np.float32) * c["steel"]
    rgb *= s.light
    # Punched holes burn white, then stay black. The stabs are ink on top.
    burn = np.clip(hot * 1.25 - 0.25, 0, 1)[st["cell"]] * st["square"] * s.light * alive
    np.maximum(rgb, burn[:, None].astype(np.float32) * c["steel"], out=rgb)
    wet = np.clip(ink * 1.2 - 0.2, 0, 1)[st["cell"]] * st["square"] * s.hero_light * alive * (0.9 if s.drive > 0.4 else 0.7)
    np.maximum(rgb, wet[:, None].astype(np.float32) * c["late"], out=rgb)
