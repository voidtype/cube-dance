"""A navigator's parallel rulers walking over a chart. Two straight lines, one chart magenta and one sea green,
always at the same angle. One lies still along an edge while the other swings away: its two ends run along the
frame as a pair of points, joined to the still one by pale arms, until it lies flat again. Then the other goes.
In a breakdown they take long slow steps and leave their ink behind. At the drop the arms fall off and the lines
fly to opposite edges, and still turn, tilt and stop at exactly the same instant. Later they roll round the frame,
or spin like needles on two facing sides, but they never stop being parallel.
At the second drop each ruler is a whole set of parallel edges: they start as one in the middle and slam apart on the
first beat, magenta to one side and green to the other, then both sets turn a quarter together every bar while the snares
send white copies across between them. The ink is wiped for the beat before a drop."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Parallel", "artist": "Technimatic", "bpm": 174.0, "seconds": 292}
SWATCHES = {"magenta": "#ff1470", "green": "#00e89a", "paper": "#fff4ea"}
KNOBS = {"ink": Knob(1.0, 0, 1.5), "width": Knob(1.0, 0.6, 1.8)}
PADS = {"turn": Pad("fire", "paper")}
R = 1.22                                       # the middle of an edge truss
AROUND = [(-1, -1), (1, -1), (1, 1), (-1, 1)]  # the four parallel edges, in order


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "at": Place(cube), "xyz": xyz,
            "sq": np.square(xyz).sum(axis=1), "a": np.array([-1.0, -1.0, 1.0]), "b": np.array([-1.0, 1.0, 1.0]),
            "axis": 0, "move": None, "q": 1.0, "took": 1.0, "since": 9.0, "steps": 0, "apart": False,
            "ink_a": np.zeros(cube.n, np.float32), "ink_b": np.zeros(cube.n, np.float32), "echo": [],
            "pump": 0.0, "stop": 0.0, "angle": 0.0, "angle_to": 0, "wide": 0.0,
            "sides": np.abs(xyz[:, 2]) > 1.0, "copies": []}


def unit(i, sign=1.0):
    u = np.zeros(3)
    u[i] = sign
    return u


def pose(corner, axis, move, q):
    """Where a ruler is: a point, and its direction."""
    p = corner * R
    if move is None:
        return p, unit(axis, -corner[axis])
    kind, other = move
    if kind == "slide":
        p = p.copy()
        p[other] *= 1 - 2 * q
        return p, unit(axis, -corner[axis])
    turn = q * np.pi / 2
    return p, unit(axis, -corner[axis] * np.cos(turn)) + unit(other, -corner[other] * np.sin(turn))


def line(st, p, u, width):
    """Light within ``width`` metres of an endless line."""
    xyz = st["xyz"]
    along = xyz @ u.astype(np.float32) - float(p @ u)
    off = st["sq"] - 2 * (xyz @ p.astype(np.float32)) + float(p @ p) - along * along
    return np.clip((width - np.sqrt(np.maximum(off, 0))) / 0.035, 0, 1)


def link(st, p, q, width):
    """The same for the piece between two points."""
    way = q - p
    long = float(np.sqrt(way @ way))
    if long < 0.05:
        return np.zeros(len(st["xyz"]), np.float32)
    way = way / long
    along = st["xyz"] @ way.astype(np.float32) - float(p @ way)
    return line(st, p, way, width) * (along > 0) * (along < long)


def finish(st):
    """Put the rulers down where their move was taking them."""
    for who, move in (st["move"] or {}).items():
        kind, other = move
        if kind == "slide":
            st[who] = st[who].copy()
            st[who][other] *= -1
    if st["move"] and any(m[0] == "turn" for m in st["move"].values()):
        st["axis"] = next(m[1] for m in st["move"].values() if m[0] == "turn")
    if st["move"]:
        st["stop"] = 1.0
    st["move"], st["q"] = None, 1.0


def walk(st):
    """The next step: one stays, the other goes round to the next edge."""
    i = st["axis"]
    m, n = [j for j in range(3) if j != i]
    ia, ib = (AROUND.index((int(st[w][m]), int(st[w][n]))) for w in "ab")
    gap = (ia - ib) % 4
    st["steps"] += 1
    same = m if st["a"][m] == st["b"][m] else n
    # Side by side: turn onto another heading, together. Never one that points away from the crowd.
    if gap in (1, 3) and st["steps"] >= 7 and same != 2:
        st["steps"] = 0
        return {"a": ("turn", same), "b": ("turn", same)}
    tries = [("a", 1), ("b", 1), ("a", -1), ("b", -1)]
    if gap in (2, 3):
        tries = [tries[k] for k in (1, 0, 3, 2)]
    for who, way in tries:                     # never onto each other, and never both away from the crowd
        at = ia if who == "a" else ib
        rest = ib if who == "a" else ia
        here, there = AROUND[at], AROUND[(at + way) % 4]
        if there != AROUND[rest] and (n != 2 or max(there[1], AROUND[rest][1]) > 0):
            break
    return {who: ("slide", m if here[0] != there[0] else n)}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    if f.discontinuity:
        st["ink_a"][:] = 0
        st["ink_b"][:] = 0
        st["echo"].clear()
    alive = min(1.0, 3.5 * f.energy)
    storm = float(np.clip((s.storm - 0.6) / 0.25, 0, 1)) if s.drops else 0.0
    st["pump"] = 1.0 if ear.kick else st["pump"] * np.exp(-beats / 0.45)
    st["stop"] *= np.exp(-beats / 0.6)
    st["since"] += beats

    # --- the arms come off for the drop, and go back on after it ---------------------
    apart = storm > 0.5
    if s.drop or apart != st["apart"]:
        finish(st)
        st["b"] = -st["a"]
        if not apart and not s.drop:
            st["b"][st["axis"]] = st["a"][st["axis"]]
        st["apart"] = apart or s.drop
        st["since"], st["stop"] = (9.0, 1.0) if s.drop else (0.0, 0.0)
        st["steps"] = 0
    apart = st["apart"]
    scene = (s.scene + 2 * (s.drops > 1)) % 4 if apart else -1
    sets = bool(apart and s.drops and s.drops % 2 == 0 and s.scene % 2 == 0)  # the second drop's own move
    if sets:
        scene = 0

    # --- when to move: a sung note or a snare, never a step in silence ------------------
    if st["move"]:
        st["q"] += beats / st["took"]
        if st["q"] >= 1:
            finish(st)
    cue = h.note or ear.snap or f.pad["turn"].pressed
    least = 0.9 if apart else 1.8 if s.drive > 0.5 else 3.5
    late = st["since"] > (2.1 if apart else 4 if s.drive > 0.5 else 8) and (ear.beat or h.on)
    if alive > 0.15 and st["since"] > least and (cue or late) and not st["move"]:
        st["since"], st["q"] = 0.0, 0.0
        st["took"] = 0.42 if apart else 0.9 if s.drive > 0.5 else 2.6
        if not apart:
            st["move"] = walk(st)
        elif scene == 2:
            st["angle_to"] += 1
        else:
            others = [j for j in range(3) if j != st["axis"]]
            if scene == 1:                     # rolling: round and round the same way
                m, n = others
                at = AROUND.index((int(st["a"][m]), int(st["a"][n])))
                here, there = AROUND[at], AROUND[(at + 1) % 4]
                st["move"] = {"a": ("slide", m if here[0] != there[0] else n)}
            else:                              # turning on one end
                if rng.random() < 0.5:         # hold it by the other end
                    st["a"] = st["a"].copy()
                    st["a"][st["axis"]] *= -1
                st["move"] = {"a": ("turn", 1 if st["axis"] == 0 else 0)}
            st["b"] = -st["a"]
    q = min(1.0, st["q"])
    q = q * q * (3 - 2 * q)

    # --- where they are ----------------------------------------------------------------------
    move = st["move"] or {}
    width = (0.27 if apart else 0.2) * k["width"]
    st["angle"] += (st["angle_to"] * np.pi / 8 - st["angle"]) * (1 - np.exp(-beats / 0.12))
    if scene == 2:                             # needles on two facing sides
        axis = (ear.beats // 16) % 3
        m, n = [j for j in range(3) if j != axis]
        ua = ub = unit(m, np.cos(st["angle"])) + unit(n, np.sin(st["angle"]))
        pa = unit(axis, R)
        pb, width = -pa, 0.30 * k["width"]
    else:
        pa, ua = pose(st["a"], st["axis"], move.get("a"), q)
        if apart:
            pb, ub = -pa, ua
        else:
            pb, ub = pose(st["b"], st["axis"], move.get("b"), q)
    # A moving ruler is only two points, so make them bigger
    going_a = 0.10 * ("a" in move) * np.sin(np.pi * q)
    going_b = 0.10 * ("b" in move or apart and "a" in move) * np.sin(np.pi * q)
    one, two = line(st, pa, ua, width + going_a), line(st, pb, ub, width + going_b)
    if sets:                                   # all the parallel edges of two facing sides, front and back
        bar, part = divmod(s.since, 4.0)
        turn = min(1.0, part / 0.7) if bar else 0.0
        turn = (max(bar - 1, 0) + turn * turn * (3 - 2 * turn)) * np.pi / 2
        xyz = st["xyz"]
        over = xyz[:, 0] * float(np.cos(turn)) + xyz[:, 1] * float(np.sin(turn))
        out = R * (1 - max(0.0, 1 - s.since / 0.9) ** 2)  # slammed apart on the first beat
        one = st["sides"] * np.clip((0.27 - np.abs(over + out)) / 0.035, 0, 1)
        two = st["sides"] * np.clip((0.27 - np.abs(over - out)) / 0.035, 0, 1)

    # --- the ink they leave ---------------------------------------------------------------------
    keep = np.exp(-beats / (0.65 if apart and scene != 3 else 1.6 if apart else 1.0 if s.drive > 0.5 else 3.5))
    for name, now, tone in (("ink_a", one, "magenta"), ("ink_b", two, "green")):
        ink = st[name]
        ink *= keep if s.togo > 1.05 or s.drop else 0.0
        np.maximum(ink, now, out=ink)
        rgb += c[tone] * (ink * ink * k["ink"] * alive * (0.42 + 0.25 * ear.rumble * storm))[:, None]

    # --- the arms ----------------------------------------------------------------------------------
    if not apart:
        for end in (0.0, 2 * R):
            arm = link(st, pa + end * ua, pb + end * ub, 0.12)
            rgb += c["paper"] * (arm * alive * (0.4 + 0.45 * h.level))[:, None]

    # --- each snare in the drop throws a copy of both lines across the next side, still parallel
    if apart and not sets and ear.snap and scene != 2 and len(st["echo"]) < 3 and not (st["echo"] and st["echo"][-1][0] < 0.5):
        still = [j for j in range(3) if j != st["axis"]]
        st["echo"].append([0.0, st["a"].copy(), st["axis"], int(still[int(rng.integers(2))])])
    for e in st["echo"]:
        e[0] += beats / 1.2
    st["echo"] = [] if sets else [e for e in st["echo"] if e[0] < 1]
    for age, corner, axis, over in st["echo"]:
        p, u = pose(corner, axis, ("slide", over), age)
        both = line(st, p, u, 0.24) + line(st, -p, u, 0.24)
        rgb += c["paper"] * (both * storm * (1 - age) * 0.8)[:, None]
    if sets and ear.snap and len(st["copies"]) < 2:
        st["copies"].append(0.0)
    st["copies"] = [v + beats / 1.2 for v in st["copies"] if v + beats / 1.2 < 1] if sets else []
    for age in st["copies"]:                   # white copies cross from side to side, still parallel
        gap = np.abs(np.abs(over) - out * abs(1 - 2 * age))
        rgb += c["paper"] * (st["sides"] * np.clip((0.15 - gap) / 0.035, 0, 1) * (1 - 0.6 * age) * 0.9)[:, None]
    rgb *= s.light

    # --- the rulers themselves -----------------------------------------------------------------------
    show = alive * max(s.hero_light, 0.0)
    base = 0.68 + 0.30 * h.level + (0.25 + 0.2 * storm) * st["pump"]
    if sets:
        base = max(base, 0.85)
    white = 0.34 * st["stop"] + 0.15 * h.shine
    if sets:
        white = 0.5 * np.exp(-s.since / 0.8) + 0.08 * h.shine  # keep the two colours clear
    hold_a = 1.0 if apart or "a" not in move else 1.25
    hold_b = 1.0 if apart or "b" not in move else 1.25
    clear = np.maximum(one, two)
    rgb *= (1 - 0.8 * clear * show)[:, None]
    for shape, tone, much in ((one, "magenta", hold_a), (two, "green", hold_b)):
        rgb += (c[tone] + (c["paper"] - c[tone]) * min(0.8, white)) * (shape * show * base * much)[:, None]
    f.light("turn", c["paper"], 0.3 + 0.7 * st["stop"])
