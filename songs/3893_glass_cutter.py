"""A cat burglar and a pane of glass. The front of the cube is a sheet of night, and a diamond point on a
short arm scribes a circle in it, clockwise, round and round. Each lap lays the silver line thinner and
brighter, and every note of the keys opens an arc of clean cut to both sides of the point. After seven laps
the disc pops. At the drop warm museum gold pours through the hole, each kick pushes the round hole open from
the middles of the frame to its corners, each snare drives the cut disc back down the sides, and the disc
itself rolls along the floor, or spins down like a dropped coin and rings. The second drop starts with the coin.
"""
from math import cos, exp, sin

import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "01 - Circles (7 edit)", "artist": "", "bpm": 164.98, "seconds": 209}
SWATCHES = {"night": "#0a24c8", "silver": "#dcecff", "ice": "#2c86ff", "gold": "#ff8a08", "lamp": "#ffb030"}
LAP = 4.0  # beats for the point to go round
LAPS = 7


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    f = np.flatnonzero(z > 1.0)  # the pane: everything on the crowd's side
    s = np.flatnonzero((np.abs(z) <= 1.0) & (np.minimum(np.abs(x), np.abs(y)) > 0.99))
    b = np.flatnonzero(z < -1.0)
    X, Y = x[f], y[f]
    square = np.maximum(np.abs(X), np.abs(Y))
    return {
        "hero": Hero("lead", 300, 1250), "score": Score(), "at": Place(cube),
        "f": f, "s": s, "b": b, "x": X, "y": Y, "all": (x, y, z), "bx": x[b], "by": y[b],
        "deep": (1.02 - z[s]) / 2.04, "round": np.hypot(X, Y), "bround": np.hypot(x[b], y[b]),
        "inner": (square < 1.09).astype(np.float32), "wide": (1.4 - square) / 0.4,
        "turn": (np.arctan2(X, Y) / TAU % 1.0).astype(np.float32),  # clockwise from the top, as the crowd sees it
        "lace": cube.corners[f].astype(np.float32),
        "point": 0.0, "laps": 0.0, "cut": np.zeros(len(f), np.float32), "arc": [9.0, 0.0, 0.0], "clock": 0.0,
        "kick": 9.0, "snare": 9.0, "pop": 9.0, "coin": 0.0, "side": 0,
    }


def lay(rgb, amount, colour):
    """Put light on top where it's brighter, so colours stay clean."""
    np.maximum(rgb, amount[:, None] * colour, out=rgb, casting="same_kind")


def clip(a):
    return np.clip(a, 0.0, 1.0)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    drive, storm, level, shine = float(max(s.drive, 0.9 * s.ear.drive)), float(s.storm), float(h.level), float(h.shine)
    x, y, turn, rnd = st["x"], st["y"], st["turn"], st["round"]
    if f.discontinuity:
        st["cut"][:] = 0
        st.update(kick=9.0, snare=9.0, pop=9.0, laps=0.0, arc=[9.0, 0.0, 0.0])
    alive = min(1.0, 3 * float(f.energy))
    busy, second = drive > 0.45, s.drops >= 2
    act = (s.scene + second) % 3
    for k in ("clock", "kick", "snare", "pop"):
        st[k] += beats
    if busy and ear.beat:
        st["kick"] = 0.0
        st["side"] += 1
    if busy and ear.snap and st["snare"] > 0.9:
        st["snare"] = 0.0

    # --- the diamond goes round, and its line gets thinner and brighter with every lap
    pace = (0.45 + 0.55 * drive + 0.4 * storm) / LAP
    st["point"] = point = (st["point"] + beats * pace) % 1.0
    st["laps"] += beats * pace
    if st["laps"] >= LAPS or s.drop:
        st["laps"], st["pop"] = 0.0, 0.0
        st["cut"] *= 0.1
    done = st["laps"] / LAPS
    behind = (point - turn) % 1.0
    line = np.maximum(st["inner"], clip((st["wide"] - 1.0 + 3 * (0.33 - done)) * 9) * 0.6)
    st["cut"] *= exp(-beats / 7)
    np.maximum(st["cut"], (behind < 0.03 + beats * pace) * line, out=st["cut"], casting="same_kind")
    front = np.zeros((len(x), 3), np.float32)
    lay(front, st["cut"] * ((0.30 + 0.35 * done) * alive * (1 - 0.5 * drive)), c["ice"])
    # the pane: one slanting reflection slides over the glass in the quiet
    slant = (0.75 * x + 0.55 * y + 0.18 * st["clock"]) % 2.6
    lay(front, clip((0.26 - np.abs(slant - 0.6)) * 14) * (alive * (0.55 - 0.30 * drive)), c["night"])

    if drive > 0.05:
        # kick: the round hole opens from the middle of each edge towards the corners, which stay dark
        k = st["kick"]
        hole = 1.02 + 0.40 * (1 - exp(-k * 4))
        beam = exp(-k * 1.5) * drive
        gold = clip((hole - rnd) * 14)
        if act == 1:  # half the light at a time, left and right in turn
            gold = gold * np.where((x > 0) == (st["side"] % 2 > 0), 1.0, 0.12)
        elif act == 2:  # and top and bottom against the sides
            gold = gold * np.where((np.abs(x) > np.abs(y)) == (st["side"] % 2 > 0), 1.0, 0.12)
        front *= (1 - np.minimum(1.0, 1.6 * beam) * gold)[:, None]  # gold stays gold
        lay(front, gold * (beam * (0.65 + 0.35 * storm)), c["gold"])
        # snare: the lacing chinks and the disc is pushed out of the back
        q = st["snare"]
        if q < 1.5:
            lay(front, st["lace"] * (exp(-q * 3.5) * drive * 0.9), c["silver"])
            shove = clip(1.4 - np.abs(st["deep"] - q * 1.5 + 0.1) * 5)
            rgb[st["s"]] = shove[:, None] * (c["silver"] * (drive * 0.95))
        # bass: the disc of glass, out of its hole
        low = drive * (0.40 + 0.60 * float(ear.rumble))
        if act == 1 or second and s.since < 32:  # spinning down like a coin
            st["coin"] += beats * (0.20 + 0.10 * storm)
            X, Y, Z = st["all"]
            lean, a = 0.55 + 0.30 * sin(TAU * st["clock"] / 32), TAU * st["coin"]
            coin = clip(1.5 - np.abs(Y - X * (lean * cos(a)) - Z * (lean * sin(a))) * 7.5)
            lay(rgb, coin * low, c["ice"])
            lay(front, coin[st["f"]] * low, c["ice"])
        else:  # rolling along the floor and back, with notches in it to show the turn
            where = 1.25 * (1 - 2 * abs(st["clock"] / 8 % 2 - 1))
            for px, py, idx, part, gain in ((x, y, None, where, 1.0), (st["bx"], st["by"], st["b"], -where, 0.6)):
                dx, dy = px - part, py + 0.55
                wheel = clip((0.90 - np.hypot(dx, dy)) * 14)
                wheel = wheel * np.where(np.cos(np.arctan2(dx, dy) * 3 - part * 3.3) > -0.4, 1.0, 0.1)
                if idx is None:
                    lay(front, wheel * low, c["ice"])
                else:
                    rgb[idx] = np.maximum(rgb[idx], (wheel * low * gain)[:, None] * c["ice"])

    # --- the pop: gold pours out through the hole and down the sides
    p = st["pop"]
    if p < 8 and (busy or s.since < 8):
        big = s.since < 8
        flow = exp(-p / (3.5 if big else 0.8)) * alive * (1.0 if big else 0.5)
        lay(front, clip((1.02 + 0.45 * (1 - exp(-p * 2)) - rnd) * 9) * flow, c["gold"])
        if big:
            run = clip(1.6 - np.abs(st["deep"] - (p * 0.5) % 1.3) * 3.5)
            rgb[st["s"]] = np.maximum(rgb[st["s"]], (run * flow)[:, None] * c["lamp"])
            rgb[st["b"]] = np.maximum(rgb[st["b"]], (clip((1.35 - st["bround"]) * 9) * flow * 0.6)[:, None] * c["gold"])

    rest = float(s.light) * (1 - 0.3 * shine)
    rgb *= rest
    front *= rest
    # --- the hero: the point, and the arc each note opens
    arc = st["arc"]
    arc[0] += beats
    if h.note:
        arc = st["arc"] = [0.0, point, 0.05 + 0.06 * float(h.pitch)]
    gap = np.abs((turn - arc[1] + 0.5) % 1.0 - 0.5)
    glow = clip((arc[2] * (1 - exp(-arc[0] * 6)) + 0.012 - gap) * 70) * exp(-arc[0] / 0.7)
    glow = np.maximum(glow, clip(1 - behind / 0.10) ** 2 * (0.8 + 0.2 * level))
    if act == 2 and busy:  # a partner on the other side of the circle
        glow = np.maximum(glow, clip(1 - ((behind + 0.5) % 1.0) / 0.10) ** 2)
    lit = float(s.hero_light)
    front *= (1 - 0.9 * lit * glow)[:, None]
    lay(front, glow * (alive * lit), c["silver"])
    rgb[st["f"]] = front
