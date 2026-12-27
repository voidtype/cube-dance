"""The secret code game. The four posts are the four holes of a row and the cube is the board: each sung note
or chord pushes in a coloured peg, ruby, teal, ochre or white, and when a row is full small pale key pegs
answer along the floor. Wrong, wrong, nearly. Every guess stays lit and the next goes a row higher. The top
square is the shield, a thin grey line with something behind it. On the drop it swings open, down
through the whole cube, and the code has a violet in it, a colour nobody had tried. All the guesses crumble
down the posts. After that every guess is right: the whole row closes into a violet ring and rises to the
code, and the board never empties: four rows stay on the posts and keep reshuffling. The second time the board is upside
down, the code is under the floor, and the pegs fall upwards. The last time it's solved: four whole columns land at
once, each in its own colour of the code, with the white pegs saying right, right, right across the floor.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, slab, skin, turned

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "They're Wrong - Calibre Alternate Remix", "artist": "Break", "bpm": 174, "seconds": 371}
SWATCHES = {"ruby": "#e0002c", "teal": "#00b39a", "ochre": "#e88a00", "white": "#fff3e2", "violet": "#7a14ff",
            "slate": "#8fa0b8"}
NAMES = ("ruby", "teal", "ochre", "white", "violet")
ROWS = 7
STAY = 4                                       # rows that stay on the posts once the code is out
SOLVED = 16                                    # beats that the finished board stands in the last drop


def setup(cube):
    at, rng = Place(cube), cube.rng
    post = np.flatnonzero(cube.posts)
    order = {0: 0, 4: 1, 6: 2, 2: 3}               # the posts, going round
    which = np.array([order[int(e)] for e in at.edge[post]])
    high = (cube.xyz[post, 1] + 0.94) / 1.88 * ROWS   # in rows
    pace = (0.35 + rng.random(len(cube.runs)))[at.run[post]].astype(np.float32)
    chunk = rng.random((200, 40))[at.run[post] % 200, (high * 4).astype(int) % 40].astype(np.float32)

    def ring(edges, level):
        """A square of rails: which LEDs, which of the four sides, how far along it."""
        m = np.flatnonzero(np.isin(at.edge, edges) & ~cube.posts & (np.abs(cube.xyz[:, 1] - level) < 0.42))
        x, z = cube.xyz[m, 0], cube.xyz[m, 2]
        side = np.where(np.abs(x) > np.abs(z), np.where(x > 0, 0, 2), np.where(z > 0, 3, 1))
        along = np.where(np.abs(x) > np.abs(z), z, x) / 1.3
        return m, side, along.astype(np.float32)
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": at, "post": post, "which": which,
            "high": high.astype(np.float32), "pace": pace + 0.4 * chunk, "top": ring((3, 5, 10, 11), 1.2),
            "floor": ring((1, 7, 8, 9), -1.2), "pegs": np.full((ROWS, 4), -1), "age": np.full((ROWS, 4), 99.0),
            "row": 0, "col": 0, "code": np.array([0, 4, 2, 1]), "keys": 0, "said": 99.0, "gap": 9.0,
            "ruin": np.full((ROWS, 4), -1), "fall": 99.0, "turn": 0.0, "rings": [], "tune": 0.0, "rain": [], "part": 0,
            "final": False, "solved": False}


def crumble(st, rng=None):
    """All the guesses fall. With the code out, the lower rows come straight back in a new order."""
    st["ruin"], st["fall"] = st["pegs"].copy(), 0.0
    st["pegs"][:] = -1
    st["row"] = st["col"] = 0
    if rng is not None:
        for r in range(STAY):
            st["pegs"][r] = np.roll(st["code"], r + int(rng.integers(4)))
            st["age"][r] = -1.0 - 0.4 * r      # in beats: not there yet, a row at a time
        st["row"] = STAY


def chapter(f, s):
    """Which drop this is, and whether it's the last. The deck knows even if the DJ starts in the middle."""
    if f.track and f.track.phrases and f.track.elapsed is not None:
        song = f.track.phrases
        starts = [q.time for i, q in enumerate(song) if q.kind == "chorus" and not (i and song[i - 1].kind == "chorus")]
        n = sum(t < f.track.elapsed + 0.5 for t in starts)
        return max(1, n), n > 1 and n == len(starts)
    return s.drops, s.drops > 2


def render(f, rgb):
    st, c, cube = f.state, f.colour, f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, cube.rng
    alive = min(1.0, 3 * f.energy)
    paint = np.stack([c[n] for n in NAMES] + [np.zeros(3, np.float32)])
    if f.discontinuity:
        st["pegs"][:] = -1
        st["row"] = st["col"] = 0
        st["fall"], st["said"], st["rings"], st["rain"] = 99.0, 99.0, [], []
        st["part"], st["final"], st["solved"] = 0, False, False
    storm = s.storm if s.drops else 0.0
    party = storm > 0.55
    if s.drop:
        st["part"], st["final"] = chapter(f, s)
        st["code"] = rng.permutation(5)[:4]
        if 4 not in st["code"]:
            st["code"][s.drops % 4] = 4
        st["turn"] = 0.0
        crumble(st, rng)
        st["solved"] = st["final"]
        if st["solved"]:
            st["code"] = rng.permutation([0, 1, 2, 4])     # white is only for the pegs that say right
            # nothing left to guess: every column is right, all the way up
            st["pegs"][:], st["row"], st["fall"] = st["code"], ROWS, 99.0
            st["age"][:] = -0.07 * np.arange(ROWS)[:, None]
    elif st["solved"] and s.since > SOLVED:
        st["solved"] = False
        crumble(st, rng)
    solved = st["solved"]
    under = st["part"] % 2 == 0 and st["part"] > 0 and not st["final"]       # the board turned over
    post, which = st["post"], st["which"]
    high = ROWS - st["high"] if under else st["high"]

    # --- a guess: one peg a note -----------------------------------------------------------------
    st["gap"] += beats
    st["age"] += beats
    push = h.note or h.on and st["gap"] > 2.0
    if push and st["gap"] > 0.45 and not s.drop and s.since > 1.5 and not solved:
        if st["row"] >= ROWS:
            crumble(st, rng if storm > 0.3 else None)
        r, k = st["row"], st["col"]
        peg = int(st["code"][k]) if party else (int(np.clip(h.pitch * 4, 0, 3.99)) + r + k) % 4
        st["pegs"][r, k], st["age"][r, k], st["gap"] = peg, 0.0, 0.0
        st["col"] += 1
        if st["col"] == 4:                          # and the answer comes back
            st["keys"] = 4 if party else int(rng.choice([0, 1, 1, 2, 3]))
            st["said"], st["col"] = 0.0, 0
            st["row"] += 1
            if party:
                st["rings"] = st["rings"][-1:] + [[0.0, r]]

    # the rows that stay keep changing places, a post every other beat
    if party and not solved and ear.beat and ear.beats % 2 == 0 and s.since > 6:
        k = ear.beats // 2 % 4
        st["pegs"][:STAY, k] = np.roll(st["pegs"][:STAY, k], 1)
        st["age"][:STAY, k] = 0.12

    # --- the pegs --------------------------------------------------------------------------------
    r = np.clip(high.astype(int), 0, ROWS - 1)
    part = high - r
    rim = 0.05 if solved else 0.14
    peg = (part > rim) & (part < 1 - rim)
    age = st["age"][r, which]
    hot = np.exp(-np.maximum(age, 0) / 0.9)
    last = (r == (st["row"] if st["col"] else st["row"] - 1))
    keep = np.where(last, 0.62, 0.30 + 0.28 * storm)
    if solved:
        keep = 0.88 + 0.22 * ear.thump
    held = h.level * (age <= st["gap"] + 1e-6) * h.on
    glow = np.minimum(1.1, np.maximum(keep + 0.7 * hot, 1.1 * held))
    slide = np.clip(age / 0.22, 0, 1)               # it's pushed in from the middle of the hole
    peg = peg & (age >= 0) & (np.abs(part - 0.5) < 0.12 + (0.5 if solved else 0.24) * slide)
    colour = st["pegs"][r, which]
    lead = max(s.hero_light, 0.0)
    rgb[post] += paint[colour] * (peg * glow * alive * lead)[:, None]
    # the empty hole that's next
    if st["row"] < ROWS:
        wait = (r == st["row"]) & (which == st["col"]) & (np.abs(part - 0.5) < 0.05)
        rgb[post] += c["slate"] * (wait * 0.5 * alive * s.light)[:, None]

    # --- crumbling -------------------------------------------------------------------------------
    if st["fall"] < 7:
        st["fall"] += beats
        t = st["fall"]
        up = high + 0.55 * (np.maximum(t - 0.4 * (1 - st["pace"] / 1.8), 0) ** 2) * st["pace"]
        rr = up.astype(int)
        ok = (rr < ROWS) & (up % 1.0 > 0.14) & (up % 1.0 < 0.86)
        was = np.where(ok, st["ruin"][np.minimum(rr, ROWS - 1), which], -1)
        rgb[post] += paint[was] * (0.85 * alive * s.light * np.clip((7 - t) / 3, 0, 1))

    # --- the shield and the code behind it --------------------------------------------------------
    m, side, along = st["floor"] if under else st["top"]
    if party or s.since < 24:
        st["tune"] += beats
        shift = (int(st["tune"]) // 4 if s.scene % 2 else 0)
        who = st["code"][(side + shift) % 4]
        length = 0.70 if solved else 0.62 + 0.24 * max(ear.rumble, ear.thump)
        open_ = np.clip((s.since - 0.05) / 0.4, 0, 1)
        block = np.abs(along) < length * open_
        new = who == 4                             # the colour nobody tried
        beat = 0.55 + 0.45 * ear.thump
        dim = 1 - 0.35 * h.shine
        rgb[m] += paint[who] * (block * np.where(new | solved, 1.15 if not solved else 0.9 + 0.2 * ear.thump, 0.75 * beat * dim) * storm * alive * s.light)[:, None]
        # and drops of it run down the posts on the beat
        if ear.beat and s.since > 6 and s.scene % 2 == 1:
            st["rain"] = st["rain"][-5:] + [[0.0, ear.beats % 4]]
    else:
        # shut: a thin grey line, with a glimmer of violet leaking out along its lower lip
        lip = np.abs(cube.xyz[m, 1]) < 1.06
        leak = np.abs((along + 0.35 * st["tune"]) % 2 - 1) < 0.16
        st["tune"] += beats * 0.25
        rgb[m] += c["slate"] * (lip * 0.15 * alive * s.light)[:, None]
        rgb[m] += c["violet"] * (lip * leak * (0.25 + 0.75 * (1 - s.drive)) * alive * s.light)[:, None]
    if s.since < 3.2:                              # over it goes
        t = np.clip(s.since / 3.0, 0, 1)
        lift = np.pi / 2 * t ** 1.3
        sgn = -1 if under else 1
        hinge = np.array([0, 1.25 * sgn, -1.3])
        q = turned(cube.xyz, pitch=lift * sgn, at=hinge)
        plate = skin(slab(q, 0.05), 0.07) + (np.abs(q[:, 1]) < 0.07)
        rgb += c["white"] * (np.clip(plate, 0, 1) * np.clip(4 * (1 - t), 0, 1) * 0.9 * alive)[:, None]
    for drop in st["rain"]:
        drop[0] += beats
        y = ROWS - 5.5 * drop[0] ** 1.3
        lit = (which == drop[1]) & (np.abs(high - y) < 0.36)
        rgb[post] += paint[st["code"][drop[1]]] * (lit * 0.8 * storm * alive)[:, None]
    st["rain"] = [d for d in st["rain"] if d[0] < 1.5]

    # --- right! the row closes into a ring and goes up to the code ---------------------------------
    for ring in st["rings"]:
        ring[0] += beats
        y = (ring[1] + 0.5 + 3.5 * max(0.0, ring[0] - 0.3) ** 1.4)
        lit = np.abs(high - y) < 0.20
        rgb[post] += c["violet"] * (lit * 1.1 * alive * s.light)[:, None]
    st["rings"] = [g for g in st["rings"] if g[1] + 3.5 * max(0.0, g[0] - 0.3) ** 1.4 < ROWS + 1]

    # --- solved: white pegs, right, right, right, two sides of the floor and then the other two ---------
    if solved:
        m, side, along = st["floor"]
        now = int(s.since)
        dot = np.abs((along * 2.0) % 1.0 - 0.5) < 0.18
        rgb[m] += c["white"] * (dot * ((side + now) % 2 == 0) * (1.1 * np.exp(-(s.since - now) / 0.7)) * alive)[:, None]

    # --- the answer: little key pegs, one side after another ----------------------------------------
    st["said"] += beats
    if st["said"] < 5:
        m, side, along = st["top"] if under else st["floor"]
        turn = np.clip((st["said"] - 0.25 * side) * 6, 0, 1) * np.clip((5 - st["said"]) / 1.5, 0, 1)
        dot = np.abs(along) < np.where(side < st["keys"], 0.15, 0.035)
        rgb[m] += c["white"] * (dot * turn * np.where(side < st["keys"], 0.85, 0.35) * alive * lead)[:, None]
