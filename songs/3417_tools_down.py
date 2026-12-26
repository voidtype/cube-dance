"""The tool wall at knock-off time. The front of the cube is a flat board of workshop yellow with four black shadows
painted on it: spanner, saw, square and mallet. On the beat a steel tool flies in from the back and is slapped into its
own shadow, one job after another, but the square's place always stays empty. The drop is the whistle: every hook
lets go, steel crashes down the posts and piles up as a rattling silver heap on the floor, and the empty shadows
hop round the board without their tools. Later the board goes out and the shadows dance alone, cut out in yellow.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Tools Down", "artist": "The Presets", "bpm": 130, "seconds": 273}
SWATCHES = {"board": "#ffc400", "steel": "#b4d4ff", "spark": "#ffffff", "oil": "#ff5a00"}
HOME = np.array([3.50, 0.34, 1.00, 1.66])  # spanner, saw, square, mallet: places round the board, a corner is a whole number
SQUARE = 2
JOBS = (0, 1, 3, 2)  # the order they're hung in. The square never comes.


def shape(kind, d, outer):
    """Which lights of the board a tool covers. ``d`` is edges from its middle, ``outer`` the outside strip."""
    a = np.abs(d)
    if kind == 0:  # a spanner: a thin shank with a jaw at each end
        return (a < 0.34) & (outer | (a > 0.21))
    if kind == 1:  # a saw: a straight back, and teeth
        return (a < 0.32) & (outer | (d * 14 % 1 < 0.5))
    if kind == 2:  # a square: two arms round the corner
        return (a < 0.27) & (outer | (a < 0.19))
    return ((a < 0.30) & ~outer) | ((d > 0.10) & (d < 0.30))  # a mallet: a handle and a head


def setup(cube):
    xyz = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = xyz.T
    boards = []
    for axis, sign in ((2, 1), (0, 1), (2, -1), (0, -1)):  # front, then round
        i = np.flatnonzero(sign * cube.xyz[:, axis] > 1.25)
        across = xyz[i, 2 - axis] * (sign if axis == 2 else -sign)  # left to right, seen from outside
        up = xyz[i, 1]
        top = np.abs(up) >= np.abs(across)
        u = np.where(top, np.where(up > 0, (across + 1) / 2, 2.5 - across / 2), np.where(across > 0, 1.5 - up / 2, 3.5 + up / 2))
        outer = np.maximum(np.abs(across), np.abs(up)) > 0.885
        deep = []  # the rails a tool flies in along: the top one or bottom one nearest each place
        for h in HOME:
            n = int(round(h)) % 4
            cx, cy = ((-1, 1), (1, 1), (1, -1), (-1, -1))[n]
            other = xyz[:, 2 - axis] * (sign if axis == 2 else -sign)
            k = np.flatnonzero((other * cx > 0.72) & (y * cy > 0.72))
            deep.append((k, (sign * xyz[k, axis] + 1) / 2))
        boards.append((i, (u % 4).astype(np.float32), outer, deep))
    floor = np.flatnonzero(y < -0.72)
    lumps = np.floor((x[floor] + z[floor] * 1.7 + 4) * 7).astype(int) % 48
    post = np.flatnonzero(cube.posts | (cube.corners & (y < 0)))
    which = (x[post] > 0) * 2 + (z[post] > 0)
    return {"hero": Hero("stab", 300, 1400), "score": Score(), "boards": boards, "rng": cube.rng, "floor": floor, "lumps": lumps,
            "height": ((y[floor] + 1.04) / 0.32).astype(np.float32), "post": post, "which": which, "post_y": y[post],
            "hung": np.full(4, -1.0), "job": 0, "wall": 0, "place": HOME.copy(), "goal": HOME.copy(), "falls": [],
            "heap": 0.0, "pile": cube.rng.random(48), "rattle": 9.0, "since": 9.0, "swing": 0.0, "hop": 9.0, "bar": 0}


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    o = s["score"].follow(f, h)
    ear, beats, rng = o.ear, f.dt / o.span, s["rng"]
    if f.discontinuity:
        s["falls"].clear()
        s["hung"][:] = -1
        s.update(heap=0.0, wall=0, job=0)
        s["place"][:] = s["goal"][:] = HOME
    alive = min(1.0, 4 * f.energy)
    wild = o.storm > 0.5
    calm = not wild and o.drive < 0.4
    for name in ("rattle", "since", "hop", "swing"):
        s[name] += beats
    s["wall"] = o.scene // 2 % 4 if wild else 0
    i, u, outer, deep = s["boards"][s["wall"]]
    alone = wild and (o.scene + (o.drops >= 2)) % 2 == 1  # only the shadows are lit

    # --- hanging up tools, and the whistle
    if o.drop:
        for n in range(14):
            s["falls"].append([n % 4, float(rng.uniform(0.6, 2.6)), float(rng.uniform(0.10, 0.26)), 0.0])
        s["hung"][:] = -1
        s["since"], s["rattle"], s["heap"] = 0.0, 0.0, 0.15
    elif not wild and ear.beat and alive > 0.2:
        s["bar"] += 1
        if not calm or s["bar"] % 2 == 0:
            tool = JOBS[s["job"] % 4]
            if s["job"] % 8 == 0:
                s["hung"][:] = -1  # a new day
            if s["job"] % 8 < 4 and tool != SQUARE:
                s["hung"][tool] = 0.0
            s["job"] += 1
    s["hung"][s["hung"] >= 0] += beats

    # --- the shadows hop on the beat once the tools have gone
    if wild:
        if ear.beat or h.note and s["hop"] > 0.45:
            s["hop"] = 0.0
            n = ear.beats
            if n % 8 == 0:
                s["goal"] += 1.0  # all of them, one side further on
            else:
                s["goal"][n % 4] += 0.28 * (1 if n // 4 % 2 else -1)
    else:
        s["goal"] = HOME + 4 * np.round((s["goal"] - HOME) / 4)
    s["place"] += (s["goal"] - s["place"]) * (1 - np.exp(-beats / 0.09))
    jig = 0.05 * np.sin(s["hop"] * 12) * np.exp(-s["hop"] * 2.5) if wild else 0.0

    masks = [shape(k, (u - s["place"][k] - jig * (1 if k % 2 else -1) + 2) % 4 - 2, outer) for k in range(4)]
    gone = masks[0] | masks[1] | masks[2] | masks[3]
    pulse = np.exp(-s["hop"] * 3) if wild else 0.6 * ear.thump
    if alone:
        rgb[i[gone]] = c["board"] * (alive * (0.65 + 0.35 * pulse))
    else:
        level = 0.26 if calm else 0.44 + 0.22 * pulse
        rgb[i[~gone]] = c["board"] * (alive * level)

    # --- the heap on the floor, and what's falling on it
    if wild:
        if ear.kick and s["since"] > 0.9:
            s["since"] = 0.0
            for _ in range(2):
                s["falls"].append([int(rng.integers(0, 4)), 1.5, float(rng.uniform(0.08, 0.2)), 0.0])
    else:
        s["heap"] = max(0.0, s["heap"] - beats / 12)
    if s["heap"] > 0.01:
        if ear.kick:
            s["rattle"] = 0.0
            k = rng.integers(0, 48, 14)
            s["pile"][k] = rng.random(14)
        pile = s["pile"][s["lumps"]]
        up = 0.05 * np.exp(-s["rattle"] * 4) * np.sin(s["rattle"] * 30)
        lit = (pile < 0.6 * s["heap"]) & (s["height"] < 0.35 + s["heap"] + up)
        shine = 0.30 + 0.55 * (pile < 0.17) + 0.3 * np.exp(-s["rattle"] * 4)
        k = s["floor"][lit]
        rgb[k] = np.maximum(rgb[k] * 0.2, c["steel"] * (shine[lit] * alive)[:, None])
    for q in s["falls"]:
        q[3] += beats
        y = q[1] - 1.5 * q[3] - 3.2 * q[3] ** 2
        on = (s["which"] == q[0]) & (np.abs(s["post_y"] - y) < q[2])
        rgb[s["post"][on]] = c["spark"] if q[3] < 0.3 else c["steel"]
        if y < -1:
            s["heap"], s["rattle"], q[3] = min(1.0, s["heap"] + 0.05), 0.0, 99.0
    s["falls"] = [q for q in s["falls"] if q[3] < 50]
    rgb *= o.light

    # --- the steel: it flies in, lands with a spark, and hangs there
    glow = alive * o.hero_light
    for k in np.flatnonzero(s["hung"] >= 0):
        t = s["hung"][k]
        if t < 0.25:
            j, p = deep[k]
            rgb[j[np.abs(p - t / 0.25) < 0.13]] = c["steel"] * glow
        else:
            hit = np.exp(-(t - 0.25) * 2.2)
            rgb[i[masks[k]]] = (c["steel"] * (0.34 + 0.2 * h.level) * (1 - hit) + c["spark"] * hit) * glow
    if not wild:  # the empty place: its edge glows a little when its turn comes round
        turn = np.exp(-(s["swing"] % 4) * 0.8) if calm else 1.0 * (s["job"] % 4 == 0) * ear.thump
        d = np.abs((u - HOME[SQUARE] + 2) % 4 - 2)
        rgb[i[np.abs(d - 0.27) < 0.022]] = c["oil"] * ((0.35 + 0.65 * turn) * glow)
    if calm:  # one tool left on its hook, swinging
        d = u - HOME[1] - 0.12 * np.sin(s["swing"] * 1.571)
        rgb[i[shape(1, (d + 2) % 4 - 2, outer)]] = c["steel"] * ((0.45 + 0.55 * h.level) * glow)
