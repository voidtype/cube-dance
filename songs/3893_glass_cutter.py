"""A cat burglar and a pane of glass. The front of the cube is a sheet of night, and a diamond point on a
short arm scribes a circle in it, clockwise, round and round. Each lap lays the silver line thinner and
brighter, and every note of the keys opens an arc of clean cut to both sides of the point. After seven laps
the disc pops. At the drop warm museum gold pours through the hole, each kick pushes the round hole open from
the middles of the frame to its corners, each snare drives the cut disc back down the sides, and the disc
itself rolls along the floor, or spins down like a dropped coin and rings. The second drop starts with the coin.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "01 - Circles (7 edit)", "artist": "", "bpm": 164.98, "seconds": 209}
SWATCHES = {"night": "#0a24c8", "silver": "#dcecff", "ice": "#4aa0ff", "gold": "#ff9a1c", "lamp": "#ffc860"}
LAP = 4.0  # beats for the point to go round
LAPS = 7


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)).T
    return {
        "hero": Hero("lead", 300, 1250), "score": Score(), "at": Place(cube),
        "x": x, "y": y, "z": z,
        "front": (z > 1.0).astype(np.float32), "back": (z < -1.0).astype(np.float32),
        "side": (np.abs(z) < 1.03).astype(np.float32) * (np.minimum(np.abs(x), np.abs(y)) > 0.99),
        "square": np.maximum(np.abs(x), np.abs(y)), "round": np.hypot(x, y),
        "turn": (np.arctan2(x, y) / TAU % 1.0).astype(np.float32),  # clockwise from the top, as the crowd sees it
        "lace": cube.diagonals.astype(np.float32),
        "point": 0.0, "laps": 0.0, "cut": np.zeros(cube.n, np.float32), "arcs": [], "clock": 0.0,
        "kick": 9.0, "snare": 9.0, "pop": 9.0, "count": 0, "coin": 0.0,
    }


def add(rgb, amount, colour):
    rgb += amount[:, None] * colour


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, front, back, side, turn, square, rnd = (s.ear, st["front"], st["back"], st["side"], st["turn"], st["square"], st["round"])
    x, y, z = st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["cut"][:] = 0
        st["arcs"].clear()
        st.update(kick=9.0, snare=9.0, pop=9.0, laps=0.0)
    alive, drive = min(1.0, 3 * f.energy), s.drive
    second = s.drops >= 2
    act = (s.scene + second) % 3
    st["clock"] += beats
    for k in ("kick", "snare", "pop"):
        st[k] += beats
    if ear.beat and drive > 0.4:
        st["kick"] = 0.0
        st["count"] += 1
    if ear.snap and st["snare"] > 0.9 and drive > 0.4:
        st["snare"] = 0.0

    # --- the diamond goes round, and its line gets thinner and brighter with every lap
    pace = (0.55 + 0.45 * drive + 0.4 * s.storm) / LAP
    st["point"] = (st["point"] + beats * pace) % 1.0
    st["laps"] += beats * pace
    if st["laps"] >= LAPS or s.drop:
        st["laps"], st["pop"] = 0.0, 0.0
        st["cut"] *= 0.15
    done = st["laps"] / LAPS
    line = np.clip((1.40 - 0.31 * done - square) * 30, 0, 1)
    behind = (st["point"] - turn) % 1.0
    st["cut"] *= np.exp(-beats / 14)
    np.maximum(st["cut"], (behind < 0.03 + beats * pace) * front * line, out=st["cut"])
    st["cut"] *= np.where(front * line > 0.02, 1, np.exp(-beats / 1.5)).astype(np.float32)

    # --- the pane: a slanting reflection slides over the glass
    slant = (0.75 * x + 0.55 * y + 0.18 * st["clock"]) % 1.9
    sheen = np.clip((0.55 - np.abs(slant - 0.6)) * 14, 0, 1) * front
    add(rgb, sheen * alive * (0.30 + 0.16 * drive), c["night"])
    add(rgb, st["cut"] * alive * (0.16 + 0.34 * done), c["ice"])

    if drive > 0.05:
        # kick: the round hole opens from the middle of each edge towards the corners
        k = st["kick"]
        hole = 1.02 + 0.62 * (1 - np.exp(-k * 3.2))
        gold = np.clip((hole - rnd) * 12, 0, 1) * np.exp(-k * 1.25)
        rim = np.clip(1.4 - np.abs(rnd - hole) * 11, 0, 1) * np.exp(-k * 1.0)
        add(rgb, (front + 0.45 * back) * gold * drive * (0.62 + 0.25 * s.storm), c["gold"])
        add(rgb, front * rim * drive * 0.6, c["lamp"])
        # snare: the disc is pushed through, front to back, and the lacing chinks
        q = st["snare"]
        if q < 1.6:
            gone = (1.35 - z) / 2.7 - q * 1.5
            shove = np.clip(1.3 - np.abs(gone + 0.12) * 5, 0, 1) * side
            add(rgb, shove * drive * 0.95, c["silver"])
            add(rgb, st["lace"] * front * np.exp(-q * 4) * drive * 0.8, c["silver"])
        # bass: the disc, out of its hole
        low = drive * (0.35 + 0.65 * ear.rumble)
        if act == 1 or second and s.since < 32:  # spinning down like a coin
            st["coin"] += beats * (0.20 + 0.10 * s.storm)
            lean = 0.55 + 0.30 * np.sin(TAU * st["clock"] / 32)
            a = TAU * st["coin"]
            off = y - lean * (x * np.cos(a) + z * np.sin(a))
            coin = np.clip(1.5 - np.abs(off) * 8.5, 0, 1)
            add(rgb, coin * (0.55 + 0.45 * front) * low, c["gold"])
            add(rgb, np.clip(1.3 - np.abs(off) * 24, 0, 1) * low * 0.5, c["lamp"])
        else:  # rolling along the floor and back, with a notch in it to show the turn
            way = st["clock"] / 8 % 2
            where = 1.25 * (1 - 2 * abs(way - 1))
            dx, dy = x - where, y + 0.55
            wheel = np.clip((0.95 - np.hypot(dx, dy)) * 14, 0, 1)
            notch = 0.25 + 0.75 * (np.cos(np.arctan2(dx, dy) * 3 - where * 3 / 0.95) > -0.45)
            add(rgb, wheel * notch * (front + 0.5 * back) * low, c["gold"])
            if act == 2:  # and a second one up on the top edge, going the other way
                dx, dy = x + where, y - 0.55
                wheel = np.clip((0.95 - np.hypot(dx, dy)) * 14, 0, 1)
                add(rgb, wheel * (front + 0.5 * back) * low * 0.75, c["ice"])

    # --- the pop: gold pours out through the hole and down the sides
    p = st["pop"]
    if p < 8:
        big = s.since < 8
        wide = 1.0 + 1.0 * (1 - np.exp(-p * 1.1))
        pour = np.clip((wide - rnd) * 9, 0, 1) * (front + side * np.clip((z + 1.35) / 2.7 - 0.9 + p * 0.5, 0, 1) + 0.5 * back)
        add(rgb, pour * np.exp(-p / (3.0 if big else 0.9)) * alive * (1.0 if big else 0.45), c["gold"])

    rgb *= (1 - 0.35 * h.shine) * s.light
    # --- the hero: the point, and the arc each note opens
    if h.note:
        st["arcs"] = st["arcs"][-3:] + [[0.0, st["point"], 0.05 + 0.10 * h.pitch]]
    shown = np.zeros_like(x)
    for i, arc in enumerate(st["arcs"]):
        arc[0] += beats
        gap = np.abs((turn - arc[1] + 0.5) % 1.0 - 0.5)
        reach = arc[2] * (1 - np.exp(-arc[0] * 5)) + 0.02
        fade = np.exp(-arc[0] / 0.9)
        shown = np.maximum(shown, np.clip((reach - gap) * 60, 0, 1) * fade)
    st["arcs"] = [a for a in st["arcs"] if a[0] < 4]
    tail = np.exp(-behind / 0.075)
    point = np.maximum(np.clip(1.5 - np.abs((turn - st["point"] + 0.5) % 1.0 - 0.5) * 45, 0, 1), 0.75 * tail)
    if act == 2 and drive > 0.4:  # a partner on the other side of the circle
        point = np.maximum(point, np.exp(-((behind + 0.5) % 1.0) / 0.06))
    glow = np.maximum(shown, point * (0.75 + 0.25 * h.level)) * front
    keep = 1 - 0.85 * np.minimum(glow, 1)
    rgb *= (keep * s.hero_light + 1 - s.hero_light)[:, None]
    add(rgb, glow * alive * s.hero_light * 1.1, c["silver"])
