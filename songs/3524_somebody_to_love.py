"""Babies in parachutes, coming down on a sleeping giant. Each baby is a fat peach dot swinging under a
nappy-white canopy. The floor is her body: a hip on one side, a shoulder on the other, a dark waist between, lifting
with each breath. Where feet land, blush runs out over the skin. The voice puffs the canopies, one a syllable.
At the drop she rolls over: the curve heaves across the cube and throws the whole creche back up to the roof, where
every canopy pops open at once. Then they rain, bounce on her, fly holding hands, and she rolls again."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Somebody to Love - Main Club Mix", "artist": "Boogie Pimps", "bpm": 130.49, "seconds": 314}
SWATCHES = {"nappy": "#fff6ea", "peach": "#ff6f52", "tan": "#b45a16", "blush": "#ff1f5a", "dusk": "#2a5bff"}
KNOBS = {"babies": Knob(1.0, 0.3, 1.4), "body": Knob(1.0, 0.2, 1.4)}
PADS = {"roll over": Pad("fire", "tan"), "puff": Pad("fire", "nappy")}
MANY = 6
ACROSS = np.linspace(-1.4, 1.4, 57)
POSTS = np.array([[1.22, 1.22], [-1.22, -1.22], [-1.22, 1.22], [1.22, -1.22], [0.0, 1.22], [1.22, 0.0]], np.float32)


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    low = np.flatnonzero(xyz[:, 1] < -0.85)
    # The lights each baby can reach: those round its own post or rail, and the roof for the ring
    reach = [np.flatnonzero(np.hypot(xyz[:, 0] - px, xyz[:, 2] - pz) < 0.95) for px, pz in POSTS]
    reach.append(np.flatnonzero(xyz[:, 1] > 0.35))
    return {"round": [(k, *xyz[k].T.copy()) for k in reach], "hero": Hero("voice", 280, 1300), "score": Score(), "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
            "low": low, "roof": np.flatnonzero(xyz[:, 1] > 1.0), "clock": 0.0, "phase": np.zeros(MANY), "puff": np.zeros(MANY), "next": 0,
            "ripples": [], "roll": 9.0, "way": 1.0, "breath": 0.0, "fling": 9.0, "from": np.zeros(MANY), "at": np.zeros(MANY),
            "show": np.zeros(MANY)}


def ring(p):
    """A place on the roof square, 0 to 4 round it."""
    p = p % 4
    k, u = int(p), (p % 1) * 2 - 1
    return [(u, 1), (1, -u), (-u, -1), (-1, u)][k]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, a, span = s.ear, f.audio, s.span
    beats = dt / span
    x, y, z = st["x"], st["y"], st["z"]
    if f.discontinuity:
        st["ripples"].clear()
        st["roll"], st["fling"] = 9.0, 9.0
    alive = float(min(1.0, 4 * f.energy))
    storm, calm = s.storm > 0.6, s.drive < 0.5
    st["clock"] += beats
    if a.bpm:
        st["clock"] += ((a.beat - st["clock"] + 0.5) % 1 - 0.5) * min(1.0, 6 * dt)
    clock = st["clock"]
    scene = s.scene % 4 if storm else -1

    # --- her body ---------------------------------------------------------------------
    if s.drop or f.pad["roll over"].pressed:
        st["roll"], st["fling"], st["from"] = 0.0, 0.0, st["at"].copy()
    elif scene == 3 and ear.beat and st["roll"] > 3.9:
        st["roll"] = 0.0
    was = st["roll"]
    st["roll"] += beats
    long = 2.0
    if was < long <= st["roll"]:
        st["way"] = -st["way"]
    st["fling"] += beats
    way, roll = st["way"], min(1.0, st["roll"] / long)
    st["breath"] += beats / (8 if calm else 4)
    breath = 0.5 - 0.5 * np.cos(2 * np.pi * st["breath"])

    def skin(px):
        """How high the body is, at this place from side to side."""
        u = px * way
        high = 0.86 * np.exp(-np.square((u - 1.15) / 0.62)) + 0.52 * np.exp(-np.square((u + 1.2) / 0.45))
        high = high * float(1 + 0.45 * breath) - 1.36 + float(0.10 * ear.thump * (not calm))
        if roll < 1:  # rolling over: a hill that crosses from the hip to the other side
            hill = 1.2 - 2.4 * roll
            high = high * (1 - 0.3 * np.sin(np.pi * roll)) + 2.1 * float(np.sin(np.pi * min(1, roll * 1.05)) ** 0.7) * np.exp(-np.square((u - hill) / 0.55))
        return high

    deep = np.interp(x, ACROSS, skin(ACROSS)).astype(np.float32) - y
    here = np.flatnonzero(deep > -0.05)  # nothing of her is above the skin
    deep = deep[here]
    body = np.clip(deep / 0.03 + 0.5, 0, 1) * np.clip(1.15 - deep / 0.55, 0, 1)  # sinks into shadow under the curve
    rim = np.clip(1.6 - np.abs(deep - 0.05) / 0.06, 0, 1)
    strength = f.knob["body"] * alive * (0.75 if calm else 1.0) * (1.9 if st["roll"] < long else 1.0)
    rgb[here] += c["tan"] * (((0.34 + 0.12 * breath) * body + 0.75 * rim) * float(strength))[:, None].astype(np.float32)

    # A little evening sky along the roof while she sleeps
    if calm:
        roof = st["roof"]
        rgb[roof] += c["dusk"] * float(0.28 * alive * min(1.0, s.calm / 8))

    # --- the babies -----------------------------------------------------------------------
    act = s.opened // 16
    count = MANY if storm or s.drops and not calm else 4 if s.drops else (1, 2, 4, 6)[min(3, act)]
    lap = 4.0 if storm else 16.0 if calm else 8.0
    puff = st["puff"]
    puff *= np.exp(-dt / (0.45 * span))
    if h.note or f.pad["puff"].pressed:
        puff[st["next"] % count] = 1.0
        st["next"] += 1
    st["show"] += ((np.arange(MANY) < count) - st["show"]) * (1 - np.exp(-dt / 0.25))
    centres = []
    for i in range(MANY):
        px, pz = POSTS[i]
        turn = (clock / lap + (i * 0.25 if i < 4 else 0.125 + 0.5 * (i - 4))) % 1.0
        ground = float(skin(np.float32(px)))
        landed = False
        lean = 0.16 * float(np.sin(np.pi * clock / (4 if calm else 2) + 1.7 * i))
        open_, baby = 1.0, None
        if scene == 1:  # bouncing on her, one side and then the other
            hop = (clock / 2 + 0.5 * (i % 2)) % 1.0
            high = ground + 0.30 + 1.75 * 4 * hop * (1 - hop)
            open_ = 0.35 + 0.65 * min(1.0, max(0.0, (hop - 0.35) * 4))
            landed = hop < st["phase"][i] - 0.5
            st["phase"][i] = hop
        elif scene == 2:  # holding hands round the roof
            place = clock / 4 + i * 4 / MANY
            rx, rz = ring(place)
            bx, bz = ring(place - 0.27)
            px, pz, high, lean = 1.22 * rx, 1.22 * rz, 1.02 + 0.10 * np.sin(np.pi * clock + i * np.pi), 0.0
            baby = (1.22 * bx, 1.2, 1.22 * bz)
        elif scene == 3:  # riding the roll
            high = max(ground + 0.55, 0.15 + 0.35 * np.sin(np.pi * clock / 4 + i))
        else:
            high = 1.30 - (1.0 - ground) * turn
            open_ = min(1.0, turn * 9 + 0.1, (1 - turn) * 9 + 0.15)
            landed = turn < st["phase"][i] - 0.5
            st["phase"][i] = turn
        if st["fling"] < 3.0:  # thrown back up, and pop
            up = 1 - (1 - min(1.0, st["fling"] / 0.6)) ** 2
            thrown = float(st["from"][i] + (1.02 - st["from"][i]) * up)
            back = float(np.clip(st["fling"] - 2.0, 0, 1))
            high = thrown + (high - thrown) * back
            pop = min(1.0, max(0.0, (st["fling"] - 0.4) * 7))
            open_ = 0.12 + pop * (1.0 + 0.45 * np.exp(-max(0.0, st["fling"] - 0.55) * 2.0))
            landed, baby = False, None
        if landed and st["show"][i] > 0.5:
            st["ripples"] = st["ripples"][-3:] + [[0.0, float(px), float(pz)]]
        st["at"][i] = high
        high = high + 0.14 * puff[i]
        # lean along the rail it is nearest
        side = (px + lean, pz) if i % 2 else (px, pz + lean)
        size = 0.50 * open_ * (1 + 0.30 * puff[i])
        centres.append((i, side, float(high), float(size), baby))

    # --- blush where they land ---------------------------------------------------------------
    low = st["low"]
    for one in st["ripples"]:
        one[0] += beats
        far = np.hypot(x[low] - one[1], z[low] - one[2])
        wave = np.clip(1.5 - np.abs(far - 1.15 * one[0]) / 0.13, 0, 1) * float(np.exp(-one[0] / 1.2))
        rgb[low] += c["blush"] * (1.1 * wave * float(alive))[:, None].astype(np.float32)
    st["ripples"] = [one for one in st["ripples"] if one[0] < 4]

    rgb *= s.light
    quiet = 0.55 if calm else 0.72
    for i, (px, pz), high, size, baby in centres:
        light = float(st["show"][i] * alive * f.knob["babies"] * s.hero_light)
        if light < 0.02:
            continue
        near, nx, ny, nz = st["round"][i if baby is None else MANY]
        away = np.square(nx - np.float32(px)) + np.square(nz - np.float32(pz))
        dy = ny - np.float32(high)
        far = np.sqrt(away + np.square(dy))
        # a dome with a hard flat hem
        dome = np.clip((size - far) / 0.03 + 0.5, 0, 1) * np.clip((dy + 0.04) / 0.03, 0, 1)
        white = dome * (quiet + 0.6 * float(puff[i])) * light
        if baby is None:
            fat = np.sqrt(away + np.square(dy + 0.36))
        else:
            fat = np.sqrt(np.square(nx - np.float32(baby[0])) + np.square(ny - np.float32(baby[1])) + np.square(nz - np.float32(baby[2])))
        dot = np.clip((0.17 - fat) / 0.03 + 0.5, 0, 1) * light
        # the gap between them is where the strings are
        clear = np.clip((0.62 - np.abs(dy + 0.05)) / 0.05, 0, 1) * (away < 0.6) * light
        rgb[near] *= (1 - 0.9 * clear)[:, None].astype(np.float32)
        rgb[near] += c["nappy"] * white[:, None].astype(np.float32) + c["peach"] * (1.1 * dot)[:, None].astype(np.float32)
    f.light("roll over", c["tan"], 0.3 + 0.7 * breath)
