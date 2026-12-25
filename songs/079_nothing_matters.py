"""A chess game played on the frame until nothing matters but one black king in white light.

The board is the frame, five squares to an edge. While the drums play, ivory and ebony pieces make one move a
beat: single steps, then rooks that draw whole edges, then knights that turn a corner. Captures burst claret
and the piece stays gone, so the board empties as the song goes on. The singer is the queen: a gold sheet
through the cube that takes a new rank, file or diagonal with each syllable and glides with her pitch.
Rooks and knights leave their whole file lit, and the other side answers across the board.
In a breakdown two opposite faces are a chess clock. Only one side runs, and her voice punches it over. Each
sitting puts the clock on another pair of faces: front and back, floor and roof, then left and right.

The drop: giant squares swap once, twice, then shut down to one hard pool of white checkerboard with a hole in
it. The hole is the king. He steps on the beat, the lamp hunts after him and the bass flips the squares under
him. Later claret sheets give check, he meets his double, then he turns white and
charges down whole files, two solid posts across a claret board. By the second drop
the empty squares have filled with claret and the whole board tips over a quarter turn every bar.
"""

import numpy as np

from cube_dance.songkit import Hero, Place, Score, inside, skin, turned

API = 1
SONG = {"title": "Nothing Matters (Noisia Remix)", "artist": "Mark Knight; Skin", "bpm": 172, "seconds": 398}
SWATCHES = {"ivory": "#fff2dc", "ebony": "#3a22e0", "claret": "#e00626", "brass": "#ff9a14", "felt": "#00753a"}
SQUARE = 0.65  # metres
ARMY = 12
SHEETS = ((1, 0, 0), (0, 0, 1), (0.707, 0, 0.707), (0, 1, 0), (0.707, 0, -0.707), (0.707, 0.707, 0))


def _step(rng, at, last=None):
    """A neighbouring square that is still on the frame, and not the one just left."""
    ways = []
    for axis in range(3):
        for d in (-1, 1):
            to = at.copy()
            to[axis] += d
            if abs(to[axis]) <= 2 and np.count_nonzero(np.abs(to) == 2) >= 2:
                if last is None or (to != last).any():
                    ways.append(to)
    return ways[rng.integers(len(ways))]


def _slide(rng, at, skip=-1):
    """As far as a rook can go: to the end of an edge. Returns the square and the axis used."""
    free = [a for a in range(3) if a != skip and np.count_nonzero(np.abs(np.delete(at, a)) == 2) == 2]
    if not free:
        return at.copy(), skip
    axis = free[rng.integers(len(free))]
    to = at.copy()
    to[axis] = -2 if at[axis] > 0 else 2
    return to, axis


def _deal(st):
    """Set the pieces out, evenly spread, black king first."""
    rng = st["rng"]
    squares = [np.array(p) for p in np.ndindex(5, 5, 5)]
    squares = [p - 2 for p in squares if np.count_nonzero(np.abs(p - 2) == 2) >= 2]
    st["men"] = []
    for i, j in enumerate(rng.permutation(len(squares))[:ARMY]):
        at = squares[j]
        st["men"].append({"path": [at, at, at], "age": 9.0, "black": i % 2 == 0, "king": i == 0})
    st["hits"] = []


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    rng = np.random.default_rng(79)
    st = {
        "queen": Hero("voice", 300, 1250), "bass": Hero("bass"), "score": Score(), "at": Place(cube),
        "xyz": np.asfortranarray(cube.xyz, dtype=np.float32), "rng": rng, "turn": 0, "acts": 0,
        "sittings": [  # dial, faces, and the button at twelve o'clock
            (np.arctan2(a, b) / (2 * np.pi) % 1.0, (c > 1.0, c < -1.0), (b > 0.9) & (np.abs(a) < 0.45))
            for a, b, c in ((x, y, z), (x, -z, y), (z, y, x))
        ],
        "sitting": 2, "sat": 99.0, "resting": False,
        "clock": [0.0, 0.0], "side": 0, "sheet": 0, "where": 0.0, "bright": 0.0,
        "king": np.array([2, -2, 2]), "was": np.array([2, -2, 1]), "gone": 9.0,
        "lamp": np.array([1.3, -1.3, 1.3]), "flip": 0, "punch": 0.0, "tip": 0.0, "tips": 0,
    }
    _deal(st)
    return st


def _squares(p, size=SQUARE):
    """True on the light squares of a board that fills space."""
    x, y, z = (np.floor(part / np.float32(size) + 0.5).astype(np.int32) for part in p.T)
    return ((x + y + z) & 1).astype(np.float32)


def _block(xyz, a, b, half):
    """A hard-sided bar covering both squares and everything between."""
    on = None
    for part, p, q in zip(xyz.T, a, b):
        mid, wide = np.float32((p + q) / 2), np.float32(abs(p - q) / 2 + half)
        hit = np.abs(part - mid) < wide
        on = hit if on is None else on & hit
    return on


def _gap(xyz, to, square=False):
    """Metres from a point, or the same measured in squares, so it grows as a box."""
    x, y, z = (part - np.float32(v) for part, v in zip(xyz.T, to))
    if square:
        return np.maximum(np.maximum(np.abs(x), np.abs(y)), np.abs(z))
    return np.sqrt(x * x + y * y + z * z)


def _along(path, u):
    """Where a piece is on its move, 0 to 1. Knights and rooks may have two legs."""
    a, b, c = (np.asarray(p, float) * SQUARE for p in path)
    one, two = np.abs(b - a).sum(), np.abs(c - b).sum()
    far = np.clip(u, 0, 1) * (one + two)
    if far <= one:
        return a + (b - a) * (far / one if one else 0), 0
    return b + (c - b) * ((far - one) / two), 1


def _game(f, rgb, st, s, beats, power):
    """One move a beat. The board thins out as the song goes on."""
    rng, men, c, xyz = st["rng"], st["men"], f.colour, st["xyz"]
    if s.ear.beat and s.drive > 0.4:
        st["turn"] += 1
        style = (st["turn"] // 32) % 4  # steps, rooks, knights, then both sides at once
        if len(men) < 3:  # with the board nearly empty, what's left crosses it wall to wall
            style = 1
        for n in range(2 if style == 3 else 1):
            mine = [m for m in men if m["black"] == ((st["turn"] + n) % 2 == 0)] or men
            man = mine[rng.integers(len(mine))]
            at = man["path"][2]
            if style in (0, 3):
                mid = _step(rng, at, man["path"][0])
                to = _step(rng, mid, at) if style == 3 else mid
            elif style == 1:
                mid, _ = _slide(rng, at)
                to = mid
            else:
                mid, axis = _slide(rng, at)
                to, _ = _slide(rng, mid, axis)
                to = mid + np.sign(to - mid) * 2
            man["path"], man["age"], man["far"] = [at, mid, to], 0.0, style in (1, 2)
        # Down to three before the first drop, and to the king alone after the second
        if st["turn"] % 24 == 0 and len(men) > (3 if s.drops == 0 else 1):
            lost = men.pop(1 + rng.integers(len(men) - 1))
            st["hits"].append([lost["path"][2] * SQUARE, 0.0])
    for man in men:
        man["age"] += beats
        u, far = min(1.0, man["age"] / 0.55), man.get("far", False)
        head, leg = _along(man["path"], 1 - (1 - u) ** 2)
        tail, tail_leg = _along(man["path"], np.clip((man["age"] - (3.0 if far else 0.5)) / 0.9, 0, 1))
        knee = np.asarray(man["path"][1], float) * SQUARE
        fresh = np.exp(-man["age"] / 1.5)
        tint = c["ebony"] if man["black"] else c["ivory"]
        if leg != tail_leg:
            trail = _block(xyz, tail, knee, 0.13) | _block(xyz, knee, head, 0.13)
        else:
            trail = _block(xyz, tail, head, 0.13)
        if far and man["age"] < 3.9:  # the long files stand solid for a bar, and are answered from across
            rgb[trail] += tint * (0.35 * power)
            if man["age"] > 0.5:
                back = _block(xyz, -tail, -knee, 0.13) | _block(xyz, -knee, -head, 0.13)
                rgb[back] += c["ivory" if man["black"] else "ebony"] * (0.7 * power)
        size = 0.32 if man["king"] else 0.29
        rgb[trail] += tint * (0.75 * power * min(1.0, 2 * fresh + 0.2))
        rgb[_block(xyz, head, head, size)] += tint * ((0.4 + 0.6 * fresh) * power)
        if man["king"]:  # a crown of light either side of the black
            alone = max(0, 5 - len(men)) / 4  # the fewer are left, the more of the lamp is his
            if alone:
                gap = _gap(xyz, head)
                pool = inside(gap - 0.6 - (1.0 + 0.35 * s.ear.thump) * alone) * _squares(xyz)
                rgb += (pool * (0.25 + 0.45 * alone) * power)[:, None] * c["ivory"]
                rgb[_block(xyz, head, head, size)] = tint * power
            rgb[_block(xyz, head, head, 0.40) & ~_block(xyz, head, head, 0.32)] += c["ivory"] * (0.8 * power)
    for hit in st["hits"]:
        hit[1] += beats
        gap = _gap(xyz, hit[0], True)  # square, like everything on a board
        rgb += (skin(gap - 0.6 * hit[1], 0.14) * (power * max(0.0, 1 - hit[1] / 4)))[:, None] * c["claret"]
    st["hits"] = [h for h in st["hits"] if h[1] < 4]


def _clock(f, rgb, st, s, beats, power):
    """Two faces, two clocks, one running. What's left of the time is felt green."""
    c = f.colour
    if st["queen"].note and st["queen"].since < 0.01 and st["punch"] > 3.5:
        st["side"], st["punch"] = 1 - st["side"], 0.0
    st["punch"] += beats
    dial, faces, button = st["sittings"][st["sitting"]]
    st["clock"][st["side"]] += beats / 16
    for i, face in enumerate(faces):
        run = i == st["side"]
        hand = np.floor(st["clock"][i] * 32) / 32 % 1.0  # it ticks, it doesn't sweep
        gap = (dial - hand + 0.5) % 1.0 - 0.5
        left = face & (dial > hand)
        rgb[left] += c["felt"] * (power * (0.75 if run else 0.18))
        rgb[face & (np.abs(gap) < 0.035)] = c["ivory"] * (power * (1.0 if run else 0.4))
        if run and st["punch"] < 1.5:  # the button on top goes down
            rgb[face & button] = c["claret"] * power


def _king(f, rgb, st, s, beats, power):
    c, xyz, bass = f.colour, st["xyz"], st["bass"]
    late, scene = s.drops >= 2, (s.scene + (2 if s.drops >= 2 else 0)) % 4
    if s.ear.beat:
        old = st["king"]
        st["king"], st["was"], st["gone"] = _step(st["rng"], old, st["was"]), old, 0.0
        if s.ear.beats % 4 == 0:
            st["tips"] += late
    if bass.note:
        st["flip"] ^= 1
    st["gone"] += beats
    st["tip"] += (st["tips"] - st["tip"]) * (1 - np.exp(-beats / 0.35))
    hop = min(1.0, st["gone"] / 0.3)
    king = (st["was"] + (st["king"] - st["was"]) * hop) * SQUARE
    st["lamp"] = st["lamp"] + (king - st["lamp"]) * (1 - np.exp(-beats / 0.7))
    board = turned(xyz, roll=st["tip"] * np.pi / 2, yaw=0.35 * np.sin(st["tip"] * np.pi)) if late else xyz

    if s.since < 4:  # giant squares swap on each beat, then the last of them closes on the king
        big = ((board > 0).sum(axis=1) + int(s.since)) & 1
        reach = 3.8 if s.since < 2 else 3.8 - 1.4 * (s.since - 2)
        on = big * inside(_gap(xyz, king, True) - reach)
        fall = 0.55 + 0.45 * np.exp(-2.5 * (s.since % 1))
        rgb += (on * fall * power)[:, None] * c["ivory"]
        if late:
            rgb += ((1 - big) * 0.7 * (1 - s.since % 1) * inside(_gap(xyz, king, True) - reach) * power)[:, None] * c["claret"]
        rgb[_block(xyz, king, king, 0.42)] = 0
        return

    light = _squares(board)
    light = light if st["flip"] else 1 - light
    growl = 0.5 + 0.5 * bass.level
    reach = 1.7 + 0.5 * bass.level
    top, end = st["king"] * SQUARE, st["king"] * SQUARE  # the file he is moving along, wall to wall
    axis = int(np.argmax(np.abs(st["king"] - st["was"])))
    top[axis], end[axis] = 1.3, -1.3
    if scene == 3:  # colours reversed: he is the only white thing, and the board is claret embers
        near = _gap(xyz, -st["lamp"])
        rgb += (light * inside(near - 2.0 - 0.8 * bass.level) * growl * 0.8 * power)[:, None] * c["claret"]
        for side in (1, -1):  # he charges, and the whole file is his
            rgb[_block(xyz, side * top, side * end, 0.2)] = c["ivory"] * (0.8 * power)
        rgb[_block(xyz, st["was"] * SQUARE, king, 0.36)] = c["ivory"] * power
        return
    for side in (1, -1) if scene == 2 else (1,):
        pool = inside(_gap(xyz, side * st["lamp"]) - reach * (0.85 if scene == 2 else 1))
        rgb += (pool * light * growl * power)[:, None] * c["ivory"]
        if late:
            rgb += (pool * (1 - light) * (0.3 + 0.5 * s.ear.crack) * power)[:, None] * c["claret"]
        him = _block(xyz, side * king, side * king, 0.42)
        rgb[him] = 0  # nothing there but black
        rim = _block(xyz, side * king, side * king, 0.52) & ~him
        rgb[rim] = c["ivory"] * power if not late else c["claret"] * power
    if scene == 0:  # the other king's rook, one solid post straight across the board
        rgb[_block(xyz, -top, -end, 0.2)] = c["claret"] * power
    if scene == 1:  # check! A sheet comes at him, a new side each bar
        bar = int(s.since % 4)  # a whole face lit first, then a step a beat until it is on him
        axis = int(s.since // 4) % 3
        far = -1.2 if king[axis] >= 0 else 1.2
        go = far * (1 - 2 * bar / 3)
        sheet = np.abs(xyz[:, axis] - go) < 0.2
        rgb[sheet & ~_block(xyz, king, king, 0.52)] = c["claret"] * power


def render(f, rgb):
    st, c = f.state, f.colour
    queen, bass = st["queen"], st["bass"]
    s = st["score"].follow(f, queen)
    bass.hear(f.audio, s.ear, f.dt, s.span)
    beats = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        _deal(st)
        st.update(turn=0, acts=0, clock=[0.0, 0.0], tip=0.0, tips=0)
    if s.drop:
        st["men"], st["hits"] = [], []
    alive = 0.4 + 0.6 * min(1.0, 3 * f.energy)
    storm = s.storm > 0.6 or s.since < 20
    rest = not storm and s.calm > 4
    st["sat"] += beats
    if rest and not st["resting"] and st["sat"] > 16:
        st["sitting"], st["sat"] = (st["sitting"] + 1) % 3, 0.0
    if rest and st["sat"] > 64:  # a long breakdown moves the clock too
        st["sitting"], st["sat"] = (st["sitting"] + 1) % 3, 0.0
    st["resting"] = rest
    if storm:
        _king(f, rgb, st, s, beats, alive)
    elif rest:
        _clock(f, rgb, st, s, beats, alive)
    else:
        if not st["men"]:  # a new game, with half the army
            _deal(st)
            st["men"] = st["men"][: 6 if s.drops < 2 else 4]
        _game(f, rgb, st, s, beats, alive)
    rgb *= s.light

    # The queen: rank, file or diagonal, wherever her voice is
    if queen.note and st["bright"] < 0.75:
        st["sheet"] = (st["sheet"] + 1 + st["rng"].integers(2)) % len(SHEETS)
    st["bright"] += (queen.level * queen.shine - st["bright"]) * (1 - np.exp(-f.dt / 0.06))
    st["where"] += (np.clip(2 * queen.pitch - 1, -1, 1) * 1.15 - st["where"]) * (1 - np.exp(-beats / 0.4))
    show = st["bright"] * (0.0 if storm else 1.0) * s.hero_light * alive
    if show > 0.03:
        sheet = inside(np.abs(st["xyz"] @ np.array(SHEETS[st["sheet"]], np.float32) - st["where"]) - 0.11) * show
        rgb *= (1 - 0.6 * show) * (1 - sheet)[:, None]
        rgb += sheet[:, None] * c["brass"]
