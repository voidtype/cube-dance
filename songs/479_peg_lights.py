"""A peg-light board. A hand pushes glowing pegs into a black grid, one a beat, turquoise, coral and warm
white, always with its mirror twin. When the bass gets going the pegs line up as four solid bars that
chase round the front like a pinwheel, uprights on the beat and rails between. After a breakdown the
drop tips the whole board: every peg comes loose and rains down the posts, slides along the rails to
whichever side is lower, and heaps up along the bottom until the next tip throws the heap away.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lights and Music", "artist": "Cut Copy", "bpm": 125.98, "seconds": 277}
SWATCHES = {"turquoise": "#00e0c0", "coral": "#ff4a38", "warm": "#ffd08a"}
KNOBS = {"pegs": Knob(1.0, 0.5, 1.4)}
PADS = {"tip": Pad("fire", "coral")}
STEP = 0.2  # a peg and its gap


def setup(cube):
    at, rng = Place(cube), cube.rng
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)  # the way each strip runs
    u = p[np.arange(cube.n), axis].astype(np.float32)
    cell = np.clip(np.floor((p + 1) / STEP), 0, 9).astype(int)
    cell[:, 0] = np.minimum(cell[:, 0], 9 - cell[:, 0])  # each peg has a twin across the middle
    _, peg = np.unique(cell @ np.array([100, 10, 1]), return_inverse=True)
    many = int(peg.max()) + 1
    orders = np.stack([rng.permutation(many) for _ in range(4)]) / many
    solid = np.abs((u + 1) / STEP % 1 - 0.5) < 0.34
    corner = np.abs(p).min(axis=1) > 0.72
    solid |= corner
    # How far along its bar each light is: up the left, across the top, down the right, back underneath
    bar = np.select([(axis == 1) & (at.x < 0), (axis == 1), (axis == 0) & (at.y > 0), axis == 0],
                    [at.y, -at.y, at.x, -at.x], at.z)
    along = np.floor((bar + 1) / STEP) * STEP / 2
    return {"hero": Hero("voice", 380, 1300), "score": Score(), "axis": axis, "u": u, "peg": peg, "y": at.y,
            "order": orders[:, peg].astype(np.float32), "paint": rng.integers(0, 3, (4, many))[:, peg],
            "solid": solid.astype(np.float32), "along": along.astype(np.float32), "upright": axis == 1,
            "dim": np.where(at.z > 0.6, 1.0, np.where(at.z < -0.6, 0.16, 0.6)).astype(np.float32),
            "lane": np.asarray(at.run) % 29, "dice": rng.random((64, 29)).astype(np.float32),
            "colours": rng.integers(0, 3, (64, 29)), "full": 0.14, "round": 0, "fresh": 1.0, "age": 9.0,
            "mode": "fill", "rested": False, "loose": False, "tilt": 0.0, "lean": 1, "slid": np.zeros(3),
            "push": 0.0, "bars": np.zeros(2), "step": 0, "heap": 0.0, "tip": 99.0, "calm": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    paints = np.stack((c["turquoise"], c["coral"], c["warm"]))
    st["rested"] = st["rested"] or s.calm > 12
    st["tip"] += beats
    st["age"] += beats
    if f.discontinuity:
        st.update(rested=False, loose=False, tip=99.0)
    if s.drop or f.pad["tip"].pressed:
        st["loose"] = st["rested"] or f.pad["tip"].pressed
        st["rested"], st["tip"], st["heap"] = False, 0.0, 0.0
        st["slid"][:] = 0
    busy = s.drive > (0.35 if st["mode"] != "fill" else 0.6) and (s.drops > 0 or s.opened > 72)
    mode = "rain" if st["loose"] and (busy or st["tip"] < 16) else "bars" if busy or st["tip"] < 16 else "fill"
    if mode != st["mode"]:
        st["mode"] = mode
        if mode == "fill":
            st["full"], st["loose"], st["round"] = 0.2, False, st["round"] + 1
    if ear.beat:
        st["step"] += 1
    if ear.kick:
        st["push"] = 1.0
    st["push"] *= np.exp(-beats / 0.35)
    solid, dim, size = st["solid"], st["dim"], f.knob["pegs"]

    if mode == "fill":
        # --- one more peg on every beat, and on every word sung
        if (ear.beat or h.note) and st["age"] > 0.4:
            st["age"] = 0.0
            st["fresh"] = st["full"]
            st["full"] += 0.018
            if st["full"] > 0.72:  # sweep the board and start another pattern
                st["full"], st["fresh"], st["round"] = 0.2, 0.15, st["round"] + 1
        order, paint = st["order"][st["round"] % 4], st["paint"][st["round"] % 4]
        there = order < st["full"]
        new = there & (order >= st["fresh"])
        # each beat a different third of the pegs winks
        wink = paint == st["step"] % 3
        level = there * (0.36 + 0.44 * wink * max(st["push"], 0.7 * h.level) + 0.12 * ear.voice)
        level = np.where(new, 1.0, level) * solid * dim
        rgb += level[:, None] * paints[paint]
        rgb += (new * solid * dim * np.exp(-st["age"] / 0.5))[:, None] * c["warm"]

    elif mode == "bars":
        # --- the pinwheel: uprights jump on the beat, rails on the next
        for k in range(2):
            mine = st["step"] % 2 == k
            goal = (0.62 + 0.45 * st["push"]) if mine else 0.24 + 0.2 * ear.rumble
            st["bars"][k] += (goal * size - st["bars"][k]) * (1 - np.exp(-beats / (0.08 if mine else 0.3)))
        flip = s.scene % 2 == 1
        along = 0.9 - st["along"] if flip else st["along"]
        reach = np.where(st["upright"], st["bars"][0], st["bars"][1]).astype(np.float32)
        lit = along < reach
        tip = lit & (along >= reach - STEP / 2)
        swap = s.scene // 2 % 2
        one, two = (c["coral"], c["turquoise"]) if swap else (c["turquoise"], c["coral"])
        level = lit * solid * dim * (0.55 + 0.4 * st["push"])
        rgb += (level * st["upright"])[:, None] * one
        rgb += (level * ~st["upright"])[:, None] * two
        rgb += (tip * solid * dim * (0.5 + 0.5 * h.level))[:, None] * c["warm"]

    else:
        # --- the board is tipped: pegs fall down the posts and slide to the lower side
        if ear.beat and st["step"] % 8 == 0:
            st["lean"] = -st["lean"]
            st["heap"] = 0.0
        st["tilt"] += (st["lean"] - st["tilt"]) * (1 - np.exp(-beats / 0.5))
        pace = beats * (0.35 + 1.15 * st["push"])
        st["slid"] += np.array([-st["tilt"] * 0.9, 1.0, -0.6]) * pace
        st["heap"] = min(0.9, st["heap"] + 0.1 * beats)
        u = (st["u"] + st["slid"][st["axis"]].astype(np.float32)) / (STEP * 1.35)
        which = np.floor(u)
        inside = np.abs(u - which - 0.5) < 0.36
        which = which.astype(int) % 64
        roll, colour = st["dice"][which, st["lane"]], st["colours"][which, st["lane"]]
        lit = inside & (roll < 0.62 * size)
        level = lit * (0.55 + 0.45 * st["push"]) * dim
        if st["tip"] < 1.5:  # the moment it goes, everything is loose at once
            level = np.maximum(level, inside * dim)
        rgb += level[:, None] * paints[colour]
        # the heap along the bottom, deepest on the low side
        deep = -1.0 + 1.3 * st["heap"] * (1 + 0.5 * st["tilt"] * np.where(st["upright"], np.sign(st["along"] - 9), 0))
        pile = (st["y"] < np.minimum(deep, -0.2)) & (st["solid"] > 0)
        paint = st["paint"][0]
        rgb[pile] = paints[paint[pile]] * (dim[pile] * (0.6 + 0.4 * ear.thump))[:, None]
    rgb *= s.light
    # the last thing left before a drop is a single row of warm pegs along the bottom
    if s.light < 0.9:
        row = (st["y"] < -0.75) & ~st["upright"] & (st["solid"] > 0) & (dim == 1)
        rgb[row] += c["warm"] * 0.5 * (1 - s.light) * s.hero_light
