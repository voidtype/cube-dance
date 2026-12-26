"""A station departures board. The frame is cut into rows of black flaps: a kick sends a clatter down the board,
a snare sends one back up, and each flap folds shut on what it showed and drops open on something new. Before the
drop there are only slivers of lemon that soon turn blank again. The singer types the destination along the top line,
one block for each syllable. At the drop every row turns over to the same lit line and the board never stops clapping:
striped, zipped, halved and hollowed. The second time the last call is in orange.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sub Focus, Pola & Bryson, Kelli-Leigh - Waiting - VIP", "artist": "", "bpm": 174.0, "seconds": 253}
SWATCHES = {"lemon": "#ffe100", "paper": "#f4f6ff", "call": "#ff5a00", "off": "#000000"}
KNOBS = {"clatter": Knob(1.0, 0.4, 2.0), "slivers": Knob(1.0, 0, 2)}
ROWS, COLS, TYPE = 12, 8, 9
BLANK, SLIVER, LEMON, PAPER, CALL = range(5)
FILL = np.array([0.0, 0.26, 0.90, 0.90, 0.90], np.float32)


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    upright = (np.abs(x) > 0.71) & (np.abs(z) > 0.71)
    r = np.clip((1 - y) / 2 * ROWS, 0, ROWS - 0.001)
    post = (x > 0).astype(int) + 2 * (z < 0)
    lie = np.where(np.abs(x) < 0.71, x, z)
    col = np.clip((lie + 0.71) / 1.42 * COLS, 0, COLS - 0.001)
    along_x = np.abs(x) < 0.71
    rail = 4 * (y < 0) + np.where(along_x, 2 * (z < 0), 1 + 2 * (x > 0))
    cell = np.where(upright, post * ROWS + r.astype(int), 4 * ROWS + rail * COLS + col.astype(int))
    many = 4 * ROWS + 8 * COLS
    mid = np.zeros((many, 3))
    size = np.maximum(np.bincount(cell, minlength=many), 1)
    for j, v in enumerate((x, y, z)):
        mid[:, j] = np.bincount(cell, v, many) / size
    top = (y > 0.71) & (z > 0.71)
    return {
        "voice": Hero("voice", 280, 1100), "score": Score(), "cell": cell,
        "v": np.where(upright, r % 1, col % 1).astype(np.float32),
        "mid": mid, "order": (1 - mid[:, 1]) / 2 + 0.03 * mid[:, 0], "row": np.clip(((1 - mid[:, 1]) / 2 * ROWS).astype(int), 0, ROWS - 1),
        "isfront": mid[:, 2] > 0.7, "face": np.where(z > 0.71, 1.0, 0.55).astype(np.float32),
        "odds": cube.rng.random((64, many)), "roll": 0,
        "now": np.zeros(many, int), "was": np.zeros(many, int), "age": np.full(many, 9.0),
        "waves": [], "count": 0,
        "line": np.where(top, np.clip((x + 1) / 2 * TYPE, 0, TYPE - 0.001), -1.0), "topline": top,
        "typed": np.zeros(TYPE), "caret": 0,
    }


def wanted(m, s, drive, slivers, count):
    """What every flap should show if it were turned now."""
    mid, row, n = m["mid"], m["row"], len(m["now"])
    m["roll"] = (m["roll"] + 1) % 64
    odds = m["odds"][m["roll"]]
    if s.storm < 0.6 or drive < 0.5:
        # Slivers of a destination, hardly ever a whole one
        some = np.where(m["isfront"], 0.30 + 0.45 * drive, 0.12 + 0.30 * drive) * slivers
        show = np.where(odds < some, SLIVER, BLANK)
        return np.where(odds < some * 0.42 * drive, LEMON, show)
    late = s.drops > 1 and s.drops % 2 == 0
    main, other = (CALL, PAPER) if late else (LEMON, PAPER)
    scene = (s.scene + late * 2) % 4
    if s.since < 8:  # the drop: the whole board says it, but for one black row in three that jumps along
        lit = (row + count) % 3 != 0
        second = np.zeros(n, bool)
    elif scene == 0:  # every row the same line, and each clap swaps lit rows for black ones
        lit = (row // 2 + count) % 2 == 0
        second = (row // 2 + count) % 6 == 0
    elif scene == 1:  # a zip: left and right climb against each other
        side = np.where(mid[:, 0] > 0, count, -count)
        lit = (row + side) % 4 < 2
        second = (row + side) % 8 == 1
    elif scene == 2:  # half a board at a time
        lit = (mid[:, 0] > 0) == (count % 2 == 0)
        lit = np.where(np.abs(mid[:, 1]) > 0.75, (np.floor((mid[:, 0] + 1) * 2 + 0.01) + count) % 2 == 0, lit)
        second = odds < 0.18
    else:  # all of it lit but for a wide black gap that falls
        lit = (row - count * 2) % 6 < 3
        second = (row - count * 2) % 6 == 2
    lit = lit & (m["isfront"] | (odds < 0.75))
    return np.where(lit, np.where(second, other, main), BLANK)


def paint(rgb, how, colour):
    on = np.flatnonzero(how > 0.004)  # most lights are off, so skip them
    rgb[on] += how[on, None].astype(np.float32) * (colour if colour.ndim == 1 else colour[on])


def render(f, rgb):
    m, c, k, dt = f.state, f.colour, f.knob, f.dt
    v = m["voice"]
    s = m["score"].follow(f, v)
    ear, step, drive = s.ear, dt / s.span, s.drive
    alive = 1.0 if s.since < 3 else min(1.0, 3 * f.energy)
    if f.discontinuity:
        m["waves"].clear()
        m["now"][:] = m["was"][:] = BLANK
        m["typed"][:] = 0

    # --- hands on the board: a wave turns each flap as it passes ---
    fast = 2.0 * k["clatter"]  # boards a beat
    start = None
    if s.drop:
        m["waves"].clear()
        start = 1
    elif ear.kick or (ear.beat and not m["waves"] and drive < 0.5):
        start = 1
    elif ear.snap:
        start = -1
    if start and (s.drop or not m["waves"] or m["waves"][-1]["at"] > 0.30):
        m["count"] += 1
        goal = wanted(m, s, drive, k["slivers"], m["count"])
        m["waves"] = m["waves"][-3:] + [{"at": 0.0, "way": start, "goal": goal, "pace": 3.0 if s.drop else 1.0}]
    m["age"] += step
    for w in m["waves"]:
        before, w["at"] = w["at"], w["at"] + step * fast * w["pace"] * (1.0 if drive > 0.5 else 0.45)
        order = m["order"] if w["way"] > 0 else 1 - m["order"]
        turn = (order >= before - 0.05 * (before == 0)) & (order < w["at"])
        turn &= (m["now"] != w["goal"]) | (w["goal"] > BLANK) & (drive > 0.5)
        m["was"][turn], m["now"][turn], m["age"][turn] = m["now"][turn], w["goal"][turn], 0.0
    m["waves"] = [w for w in m["waves"] if w["at"] < 1.1]
    # Left alone, a flap always falls back to blank
    rest = 1.6 if s.storm < 0.6 else 5.0
    tired = (m["age"] > rest + 1.5 * m["odds"][0]) & (m["now"] > BLANK)
    m["was"][tired], m["now"][tired], m["age"][tired] = m["now"][tired], BLANK, 0.0

    # --- the flaps themselves ---
    a = np.clip(m["age"] / (0.24 if drive > 0.5 else 0.7), 0, 1)
    closing = a < 0.4
    shown = np.where(closing, m["was"], m["now"])
    tall = FILL[shown] * np.where(closing, 1 - a / 0.4, (a - 0.4) / 0.6)
    glow = 0.42 + (0.18 + 0.20 * ear.rumble) * drive * s.storm + 0.55 * np.exp(-m["age"] / 0.35) * (0.4 + 0.6 * drive)
    ink = np.stack((c["off"], c["lemon"], c["lemon"], c["paper"], c["call"]))
    tint = (ink[shown] * glow[:, None]).astype(np.float32)
    lit = (m["v"] > 0.08) & (m["v"] < 0.08 + tall[m["cell"]])
    paint(rgb, lit * m["face"] * alive, tint[m["cell"]])
    # The edge of a moving flap catches the light
    lip = np.abs(m["v"] - 0.08 - tall[m["cell"]]) < 0.09
    paint(rgb, lip * ((a > 0.02) & (a < 0.95))[m["cell"]] * m["face"] * alive * (0.18 + 0.32 * drive), c["paper"])
    rgb *= s.light

    # --- the singer types along the top line ---
    m["typed"] *= np.exp(-dt / ((5.0 if v.on else 1.6) * s.span))
    if v.note:
        if m["caret"] == 0:
            m["typed"][:] = 0
        m["typed"][m["caret"]] = 1.0
        m["caret"] = (m["caret"] + 1) % TYPE
    if m["typed"].max() > 0.05:
        top = m["topline"]
        p = m["line"][top]
        block = m["typed"][p.astype(int)] * (p % 1 > 0.10) * (p % 1 < 0.90)
        new = p.astype(int) == (m["caret"] - 1) % TYPE
        rgb[top] *= 0.12
        rgb[top] += c["paper"] * (block * (0.50 + 0.5 * new * v.level) * alive * s.hero_light)[:, None].astype(np.float32)
