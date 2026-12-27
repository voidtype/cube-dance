"""The underside of a leaf, close up. Every pore is a slim green lens on one edge of the cube, and it breathes:
its two wet lips slide apart along the edge, leave a black mouth between them, and let out white beads of vapour
that drift off to the corners and climb the posts.

The four pores that face the crowd are the biggest. Three of them start it, then more join. Each sung or stabbed note makes the next pore gasp, with a white rim and a
puff of beads. In the breakdown the front pores sigh very slowly in a mist of beads. Then every pore on the leaf is
held shut, twelve bright seams under pressure, and the drop gapes them all in wet emerald. After that they pant
together, posts against rails, in a wave across the leaf, or as four huge mouths. The second drop starts with the
wave and has frost-white lips. The kick never flashes anything: it
pinches the front mouths nearly shut, and they spring back. The snare makes all four spit vapour.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Breathe", "artist": "InntRaw", "bpm": 131.0, "seconds": 222}
SWATCHES = {"leaf": "#06a024", "wet": "#00ff3c", "vapour": "#f0fff6", "dew": "#60ff90"}
B = 168                                   # places along an edge
POSTS, LOW, HIGH = [0, 2, 4, 6], [1, 7, 8, 9], [3, 5, 10, 11]
FRONT = [0, 2, 10, 1]                     # the four pores the crowd sees straight on
FIRST = [0, 2, 10, 1, 5, 8, 11, 7, 4, 3, 9, 6]   # the order in which pores wake, the crowd's side first
MANY = 150


def setup(cube):
    g = Place(cube)
    p = cube.xyz / 1.35
    axis = np.abs(p).argmin(axis=1)
    rows = np.arange(cube.n)
    along = p[rows, axis]
    side = np.abs(p[rows[:, None], np.array([[1, 2], [0, 2], [0, 1]])[axis]]) > 0.86   # outer or inner chord
    chord = side[:, 0] * 2 + side[:, 1]
    cell = np.clip(((along + 1) / 2 * B).astype(int), 0, B - 1)
    # A bead that runs off the end of a bottom rail goes on up the post there
    climb = np.full((12, 2), -1)
    for e in LOW:
        for k, end in enumerate((along < -0.8, along > 0.8)):
            spot = cube.xyz[(g.edge == e) & end].mean(axis=0)
            climb[e, k] = min(POSTS, key=lambda q: np.hypot(*(cube.xyz[g.edge == q].mean(axis=0) - spot)[[0, 2]]))
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "cell": (g.edge * 4 + chord) * B + cell,
            "a": np.abs((np.arange(B) + 0.5) / B * 2 - 1).astype(np.float32)[None, None],
            "line": ((np.arange(B) + 0.5) / B * 2 - 1).astype(np.float32)[None, None],
            "bow": np.array([0.0, 0.05, 0.05, 0.10], np.float32)[None, :, None],  # the lips curve round the mouth
            "front": np.isin(np.arange(12), FRONT).astype(float), "climb": climb, "open": np.zeros(12), "speed": np.zeros(12), "awake": np.zeros(12), "gasp": np.zeros(12),
            "beat": 0.0, "let": -9.0, "turn": 0, "acts": 0, "k": 0,
            "edge": np.zeros(MANY, int), "at": np.zeros(MANY), "v": np.zeros(MANY), "age": np.full(MANY, 99.0),
            "wide": np.zeros(MANY, int)}


def puff(st, rng, edges, each, fast, wide):
    """Let beads out of the mouths of these pores."""
    for e in edges:
        k = (st["k"] + np.arange(each)) % MANY
        st["k"] += each
        way = np.where(np.arange(each) % 2, -1.0, 1.0) if e not in POSTS else np.ones(each)
        st["edge"][k], st["age"][k], st["wide"][k] = e, 0.0, wide
        st["at"][k] = way * rng.uniform(0, 0.10, each)
        st["v"][k] = way * fast * rng.uniform(0.6, 1.25, each)


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        st["age"][:] = 99.0
        st["gasp"][:] = 0
    st["beat"] += b
    st["acts"] += s.drop                  # drops heard, even across a jump
    t, alive = st["beat"], min(1.0, 3 * f.energy)
    stormy = s.storm > 0.5 and s.drops > 0
    holding = s.togo < 8 and s.calm > 6 or s.light < 0.6
    scene = (s.scene + (2 if st["acts"] > 1 else 0)) % 4

    # --- which pores are awake, and how far each wants to open
    order, want, depth = np.arange(12), np.zeros(12), np.zeros(12)
    if holding:
        want[:] = 1.0
    elif stormy:
        if scene == 0:                    # the whole leaf pants together, a breath every two beats
            want[:], depth[:] = 1.0, 0.12 + 0.36 * (0.5 + 0.5 * np.cos(np.pi * t))
        elif scene == 1:                  # posts breathe in while rails breathe out
            swing = 0.5 + 0.5 * np.cos(np.pi / 2 * t)
            want[:], depth[:] = 1.0, 0.04 + 0.62 * (1 - swing)
            depth[POSTS] = 0.04 + 0.70 * swing
        elif scene == 2:                  # a wave across the leaf
            swing = 0.5 + 0.5 * np.cos(np.pi / 2 * t - 2 * np.pi * order / 6)
            want[:], depth[:] = 0.35 + 0.65 * swing, 0.68 * swing**1.5
            want[FRONT] = 0.7 + 0.3 * swing[FRONT]
        else:                             # four huge mouths
            want[POSTS], depth[POSTS] = 1.0, 0.45 + 0.35 * np.cos(np.pi * t / 2 + np.array([0, 1, 0, 1]) * np.pi)
            want[HIGH] = 0.4
            want[[10, 1]], depth[[10, 1]] = 1.0, 0.40 - 0.32 * np.cos(np.pi * t / 2 + np.array([0, 1]) * np.pi)
    elif s.drive > 0.4:                   # intro and outro: one pore, then more
        n = 3 + min(5, s.opened // 16) if not s.drops else 7
        who = FIRST[:n]
        want[who], depth[who] = 1.0, 0.05 + 0.32 * (0.5 - 0.5 * np.cos(np.pi / 4 * t + np.arange(n) * 1.9))
    else:                                 # the sigh
        who = FRONT + [FIRST[4 + st["turn"] // 8 % 8]] if s.opened > 8 else FIRST[:2]
        n = len(who)
        want[who], depth[who] = 0.9, 0.03 + 0.45 * (0.5 - 0.5 * np.cos(np.pi / 8 * t + np.arange(n) * 2.1)) ** 1.5

    if h.note and not holding:            # the next pore gasps
        st["turn"] += 1
        up = np.flatnonzero(want > 0.5)
        if len(up):
            e = int(up[st["turn"] * 5 % len(up)])
            st["gasp"][e] = 1.0
            if t - st["let"] > 1.0 or t < st["let"]:
                st["let"] = t
                puff(st, rng, [e], 2, 0.6, int(stormy))
    if ear.beat and not holding:
        up = np.flatnonzero((want > 0.5) & (st["open"] > 0.12))
        if len(up):
            some = up[(ear.beats + np.arange(len(up)) * 3) % 4 == 0] if stormy else up[ear.beats % len(up):][:1]
            puff(st, rng, some, 1 + int(stormy), 0.5 if stormy else 0.4, 0)
    if ear.snap and s.drive > 0.5 and not holding:      # the snare: all four in front spit
        for e in FRONT:
            st["gasp"][e] = max(st["gasp"][e], 0.7)
        puff(st, rng, FRONT, *((4, 0.9, 2) if stormy else (1, 0.5, 0)))
    if s.drop:
        st["speed"][:] = 3.2
        st["gasp"][:] = 1.0
        puff(st, rng, range(12), 4, 0.8, 1)
    st["gasp"] *= np.exp(-b / 0.9)

    # --- the lips are on springs, so a kick squeezes them and they bounce back
    goal = np.clip(depth + 0.20 * st["gasp"], 0, 0.60) * (1 - (0.30 + 0.45 * st["front"]) * ear.thump * s.drive)
    step = min(b, 0.12)
    st["speed"] += step * (26 * (goal - st["open"]) - 6.0 * st["speed"])
    st["open"] = np.clip(st["open"] + step * st["speed"], 0, 0.62)
    st["awake"] += (want - st["awake"]) * (1 - np.exp(-b / (0.15 if holding or s.since < 2 else 0.7)))
    mouth, a = st["open"][:, None, None] + st["bow"] * np.minimum(1, st["open"] * 5)[:, None, None], st["a"]
    thick = (0.21 + 0.13 * (s.storm if s.drops else 0) + 0.05 * st["gasp"] + 0.13 * st["front"])[:, None, None]
    lip = np.clip((a - mouth) * 60, 0, 1) * np.clip((mouth + thick - st["bow"] * 1.2 - a) * 40, 0, 1)
    rim = np.clip(1 - np.abs(a - mouth - 0.025) / 0.035, 0, 1)
    # something wet slides over them
    glint = np.clip(1 - np.abs((st["line"] * 0.8 - t * 0.25 + np.arange(12)[:, None, None] * 0.37) % 1.0 - 0.5) * 9, 0, 1)
    lit = (st["awake"] * (0.3 + 0.7 * alive))[:, None, None]
    hush = 1 - 0.45 * h.shine * (0.4 if stormy else 1.0)
    # deep green at the back of the lip, bright at the mouth
    deep = np.clip(1 - (a - mouth) / thick, 0, 1)
    leaf = lip * lit * (1 - 0.6 * deep) * 0.9 * hush
    wet = lip * lit * np.minimum(1, 1.5 * deep) * (0.7 + 0.3 * s.storm) * hush
    frost = 0.55 if st["acts"] > 1 and stormy else 0.12
    white = lit * rim * (st["gasp"][:, None, None] * 0.45 + frost * stormy) + lip * lit * glint * 0.18 * (0.4 + s.storm)

    # --- the beads
    st["age"] += b
    live = st["age"] < 7
    slow = np.exp(-st["age"] / 5)
    st["at"] += st["v"] * b * slow * (0.8 + 0.5 * ear.air)
    gone = live & (np.abs(st["at"]) >= 1)
    if gone.any():
        i = np.flatnonzero(gone)
        to = st["climb"][st["edge"][i], (st["at"][i] > 0).astype(int)]
        st["age"][i[to < 0]] = 99.0
        j = i[to >= 0]
        st["edge"][j], st["at"][j], st["v"][j] = to[to >= 0], -0.99, np.abs(st["v"][j])
        live = st["age"] < 7
    beads = np.zeros((12, 4, B), np.float32)
    i = np.flatnonzero(live)
    if len(i):
        near = ((st["at"][i] + 1) / 2 * B).astype(int)
        glow = np.clip((7 - st["age"][i]) / 3, 0, 1)
        for off in range(-4, 5):
            much = glow * (1.0 if abs(off) < 2 else np.minimum(1, 0.8 * st["wide"][i]) * (st["wide"][i] * 2 >= abs(off)))
            spot = np.clip(near + off, 0, B - 1)
            for ch in range(4):
                beads[st["edge"][i], ch, spot] = np.maximum(beads[st["edge"][i], ch, spot], much * (ch > 0))

    # --- held shut: twelve seams, trembling
    seam = 0.0
    if holding:
        tight = 0.022 + 0.016 * np.sin(t * 9 + np.arange(12) * 2)[:, None, None]
        seam = np.repeat(np.clip((tight + 0.02 - a) * 60, 0, 1), 4, axis=1)
    cell = st["cell"]
    dim = s.light
    rgb += (leaf.ravel()[cell] * dim)[:, None] * c["leaf"]
    rgb += (wet.ravel()[cell] * dim)[:, None] * c["wet"]
    rgb += ((white * dim + beads * (0.35 + 0.65 * alive) * s.hero_light).ravel()[cell])[:, None] * c["vapour"]
    if holding:
        rgb += (seam.ravel()[cell] * s.hero_light * alive)[:, None] * c["dew"]
