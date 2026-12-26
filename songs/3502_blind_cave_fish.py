"""A blind cave fish feeling its way through black water. There is no fish to see, only the dotted
line of pearl pores along its flank, running round the waist of the frame, up one post and down the
next. Every kick is a knock somewhere in the dark: one small cold light, and the line dents there,
the pores shoved apart round a black gap that travels from tail to nose. The voice is touch, and
opens a stretch of pores wide. In the breakdown the pores drift far apart. The drop is another fish:
a dull rose line close beside the first on every post, and wherever one is dented the other bulges.
Later the rose one turns to face it, then they circle head to tail. The second time rose leads.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Feel The Vibe", "artist": "Axwell", "bpm": 128, "seconds": 426}
SWATCHES = {"pearl": "#f2eadb", "rose": "#d8305c", "water": "#0b5a78", "touch": "#ffffff"}

# Two ways round the cube that share the four posts and split the eight rails between them
PEARL = (0, 1, 3, 7, 5, 4, 6, 2)
ROSE = (2, 3, 1, 5, 7, 6, 4, 0)


def flank(cube, corners):
    """The lights along a closed path of eight edges, and how far along each is, 0 to 8."""
    best, along = np.full(cube.n, 9.0), np.zeros(cube.n)
    for i, a in enumerate(corners):
        p, q = cube.corner_xyz[a], cube.corner_xyz[corners[(i + 1) % 8]]
        t = np.clip((cube.xyz - p) @ (q - p) / float((q - p) @ (q - p)), 0, 1)
        gap = np.linalg.norm(cube.xyz - p - t[:, None] * (q - p), axis=1)
        near = gap < best
        best[near], along[near] = gap[near], i + t[near]
    idx = np.flatnonzero(best < 0.3)
    return idx, along[idx].astype(np.float32)


def setup(cube):
    rails = np.flatnonzero(cube.rails)
    return {"hero": Hero("voice", 330, 1350), "score": Score(), "pearl": flank(cube, PEARL), "rose": flank(cube, ROSE),
            "rails": rails, "nose": 2.6, "long": 2.6, "gap": 0.115, "lag": 0.0, "rose_long": 0.0, "mode": -1,
            "dents": [], "touches": [], "knocks": [], "turn": 0}


def pores(u, nose, way, length, gap, dents, touches, push, shift=0.0, fat=1.0):
    """Which lights the dotted line is on, how bright, and how touched. ``push`` 1 dents, -1 bulges."""
    behind = (way * (nose - u)) % 8.0
    on = np.flatnonzero(behind < length)
    behind = behind[on]
    at = np.arange(max(2, int(length / gap)) + 1) * gap + shift * gap
    home, size, felt = at, np.full(len(at), 0.021), np.zeros(len(at))
    for where, deep in dents:
        d = home - where
        if push > 0:      # shoved apart, leaving a black gap with big pores at its lips
            at = at + 0.40 * min(deep, 1.0) * np.sign(d + 1e-6) * np.exp(-np.abs(d) / 0.42)
            size = size + 0.016 * deep * np.exp(-np.square(d / 0.16))
        else:             # drawn together into one fat lump
            at = at - 0.80 * min(deep, 1.0) * d * np.exp(-np.square(d / 0.42))
            size = size + 0.040 * deep * np.exp(-np.square(d / 0.24))
    for where, age in touches:
        t = np.exp(-age / 0.7) * np.clip(1.6 - np.abs(home - where) / 0.24, 0, 1)
        felt = np.maximum(felt, t)
    size = (size + 0.020 * felt) * fat
    k = np.clip(np.searchsorted(at, behind), 1, len(at) - 1)
    left, right = behind - at[k - 1], at[k] - behind
    k = np.where(np.abs(left) < np.abs(right), k - 1, k)
    off = np.abs(behind - at[k])
    dot = np.clip(1.5 - off / size[k], 0, 1)
    taper = 0.35 + 0.65 * np.clip(1.15 - behind / max(length, 0.1), 0, 1)  # the tail is fainter
    return on, dot * taper, felt[k]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["dents"], st["touches"], st["knocks"] = [], [], []
        st.update(rose_long=0.0, mode=-1)
    rng = f.cube.rng
    storm = s.storm > 0.5 and s.drops > 0
    float_ = s.drive < 0.4 and not storm

    def ease(name, to, over):  # over is in beats
        st[name] += (to - st[name]) * (1 - np.exp(-beats / over))

    # --- what the two fish are doing: a new way of being together every eight bars
    mode = (s.scene + (s.drops > 1) * 2) % 4 if storm else -1
    if s.drop:
        st["long"], st["rose_long"] = 6.6, 2.5
        st["dents"] = [[5.0, 1.3], [2.6, 1.3]]
        st["touches"] = [[x, -0.4] for x in (0.2, 1.4, 3.8, 6.0)]
        st["lag"] = 2.0
    elif mode != st["mode"]:
        st["rose_long"] = min(st["rose_long"], 1.2)  # it slips away and comes back another way
    st["mode"] = mode
    grown = 2.2 + 0.7 * min(3, s.opened // 32)
    ease("long", {-1: 5.2 if float_ else grown, 0: 6.6, 1: 5.0, 2: 3.7, 3: 3.0}[mode], 3)
    ease("rose_long", {-1: 0.0, 0: 6.6, 1: 5.0, 2: 3.7, 3: 3.0}[mode], 1.6)
    ease("lag", {2: 4.0, 3: 0.5}.get(mode, 0.0), 1.5)
    ease("gap", 0.30 if float_ else 0.125, 4)
    st["nose"] = (st["nose"] + beats * (0.07 if float_ else 0.16 if not storm else (0.2, 0.12, 0.35, 0.5)[mode])) % 8.0

    # --- a kick is a knock in the dark, and the line feels it there
    if ear.beat and s.drive > 0.35 or ear.kick and float_ and len(st["knocks"]) < 1:
        st["turn"] += 1
        back = (0.55 + 0.4 * rng.random()) * st["long"]
        st["dents"] = st["dents"][-3:] + [[back, 0.0]]
        spot = (st["nose"] - back) % 8.0
        # the knock comes from the rail across from that place, on the side the fish isn't
        idx, u = st["rose"]
        rail = np.floor(spot / 2) * 2 + 0.25 + 0.5 * rng.random()
        st["knocks"] = st["knocks"][-2:] + [[rail, 0.0]]
    for d in st["dents"]:
        d[0] -= beats * (1.5 if not storm else 2.0)
        d[1] += (1.0 - d[1]) * (1 - np.exp(-beats / 0.08))
    st["dents"] = [d for d in st["dents"] if d[0] > -0.5]
    if h.note:
        st["touches"] = st["touches"][-4:] + [[(1.0 - float(np.clip(h.pitch, 0, 1))) * 0.8 * st["long"] + 0.1, 0.0]]
    for t in st["touches"]:
        t[1] += beats * (0.35 if h.on and t is st["touches"][-1] else 1.0)
    st["touches"] = [t for t in st["touches"] if t[1] < 3]

    # --- the knocks, small and cold
    idx, u = st["rose"]
    for k in st["knocks"]:
        k[1] += beats
        spot = np.clip(1.5 - np.abs(u - k[0]) / (0.05 + 0.05 * k[1]), 0, 1) * np.exp(-k[1] / 0.45)
        rgb[idx] += c["water"] * (spot * (1.0 - 0.6 * storm))[:, None]

    alive = 0.35 + 0.65 * min(1.0, 3 * f.energy)
    second = s.drops > 1
    # --- the other fish. Side by side they share a body, so it feels the same knocks inside out
    if st["rose_long"] > 0.3:
        way = -1 if mode == 1 else 1
        nose = st["nose"] + (st["lag"] if second else -st["lag"]) if way > 0 else -st["nose"]
        dents = [(d[0], d[1]) for d in st["dents"]]
        on, dot, felt = pores(u, nose, way, st["rose_long"], st["gap"], dents, st["touches"] if second else [], -1, 0.5, 1.75)
        rgb[idx[on]] += c["rose"] * (dot * (1.45 + 0.6 * felt) * alive)[:, None]
    rgb *= s.light

    # --- the fish itself, and the voice on it
    idx, u = st["pearl"]
    on, dot, felt = pores(u, st["nose"], 1, st["long"], st["gap"], st["dents"], st["touches"], 1, 0.0, 1.0 + 0.4 * storm)
    idx = idx[on]
    quiet = 0.62 - 0.17 * h.shine + 0.33 * storm
    line = c["pearl"] * (dot * quiet * alive)[:, None] + c["touch"] * (dot * felt * 0.9)[:, None]
    rgb[idx] = np.maximum(rgb[idx], line * s.hero_light)
