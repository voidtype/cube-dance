"""The kid nobody picks at the school gym. One mustard dot sits alone on the floor bench while
denim-blue dots pair off and swap partners round the top. When the voice sings, his light reaches
along the bench to the empty seat, and on the big notes up the post where she'd come down.

At the chorus she's there all at once: pink fires down all four posts from ceiling to floor and the whole
gym floor floods mustard, and the two trade places on the kick and the snare for eight bars, him and her, him
and her. Then the bench becomes a seesaw: a tilted hoop of light, mustard on his side and
pink on hers, that tips on the beat with the two of them riding its ends. The second chorus swings
the seesaw round the hall. In the quiet verse the gym is empty and she comes down one sung word at a
time, and in the last chorus everybody rides: two seesaws cross and the blue dots jump on.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Teenage Dirtbag", "artist": "Wheatus", "bpm": 189.3, "seconds": 242}
SWATCHES = {"mustard": "#ffb000", "denim": "#1450d8", "pink": "#ff2a86", "floor": "#7a3a00"}
KNOBS = {"seesaw": Knob(1.0, 0.2, 1.6), "voice": Knob(1.0, 0, 1.4), "crowd": Knob(1.0, 0, 1.4)}
PADS = {"she sits": Pad("fire", "pink"), "everybody": Pad("hold", "denim")}
H = 1.3


def ring(u, y):
    """Points round a level square. Each whole number of u is a corner, 0 to 1 is the bench side."""
    u = np.asarray(u, np.float32) % 4
    x = np.interp(u, [0, 1, 2, 3, 4], [-H, H, H, -H, -H])
    z = np.interp(u, [0, 1, 2, 3, 4], [H, H, -H, -H, H])
    return np.stack((x, np.broadcast_to(y, u.shape), z), 1).astype(np.float32)


def dots(xyz, at, size):
    """Hard round lights at each point, brightest wins."""
    gap = np.zeros((len(xyz), len(at)), np.float32)
    for k in range(3):
        d = np.subtract.outer(xyz[:, k], at[:, k])
        gap += d * d
    return np.clip(2.2 - 2.2 * np.sqrt(gap) / np.asarray(size, np.float32), 0, 1)


def setup(cube):
    p = np.asarray(cube.xyz, np.float32).copy()
    front = p[:, 2] > 1.02
    bench = front & (p[:, 1] < -1.02)
    hers = front & (p[:, 0] > 1.02)
    # from his seat along the bench, then up her post
    way = np.full(cube.n, 99.0, np.float32)
    way[bench] = p[bench, 0] + 0.75
    way[hers] = np.maximum(way[hers] * (way[hers] < 50), 0) * 0 + 2.05 + p[hers, 1] + H
    both = bench & hers
    way[both] = p[both, 0] + 0.75
    g = Place(cube)
    return {"hero": Hero("voice"), "score": Score(), "at": g, "poles": np.flatnonzero((g.post | g.corner) & (g.up > 0.14)),
            "ground": np.flatnonzero(g.up <= 0.14), "roof": np.flatnonzero((g.up > 0.9) & ~g.post & ~g.corner),
            "hot": np.zeros(2), "count": 0, "p": p, "way": way,
            "bench": bench.astype(np.float32), "hers": hers.astype(np.float32), "top": (p[:, 1] > 1.05),
            "reach": 0.0, "steps": 0.0, "swing": 1.0, "tip": 1.0, "yaw": 0.0, "clock": 0.0, "sit": 99.0,
            "swap": 1.0, "stomp": 0.0, "walked": 0.0, "hop": 0.0}


def slam(f, rgb, st, s, beats):
    """The chorus lands: pink posts and mustard floor, together once and then taking turns."""
    c, g = f.colour, st["at"]
    p = s.since
    if s.drop:
        st["count"], st["hot"][:] = 0, 1.0
    elif s.ear.beat and p > 0.6:
        st["count"] += 1
        st["hot"][st["count"] % 2] = 1.0  # odd beats are the snare: his floor. Even ones the kick: her posts
    st["hot"] *= np.exp(-beats / 0.75)
    hers, his = st["hot"]
    y = g.y[st["poles"]]
    if p < 2:  # a white-hot head runs down inside the first two beats
        head = 1.05 - 2.1 * min(1.0, p / 1.6)
        hers = max(hers, 0.75)
    else:      # then each kick drops a short one
        head = 1.05 - 2.4 * (1 - hers) if hers > 0.3 else -9.0
    level = 0.07 + 0.98 * hers
    if s.drops >= 2 and p >= 2:  # later choruses: two posts a kick, opposite corners, swapping
        mine = (g.quarter[st["poles"]] + st["count"] // 2) % 2 == 0
        level = np.where(mine, level, 0.07 + 0.35 * hers)
    rgb[st["poles"]] += c["pink"] * (np.ones(len(y), np.float32) * level)[:, None]
    rgb[st["poles"]] += np.float32((1.0, 0.75, 0.85)) * ((np.abs(y - head) < 0.16) * 0.8)[:, None]
    rgb[st["ground"]] += c["mustard"] * (0.07 + 1.0 * his)
    # and the crowd up top jumps with the snare, all of them in the last chorus
    n = g.around[st["roof"]] * 8 + (0.5 if st["count"] % 4 > 1 else 0.0)
    crowd = (n % 1 < (0.75 if s.drops >= 3 else 0.42)) * (0.35 + 0.75 * his)
    rgb[st["roof"]] += c["denim"] * (crowd * f.knob["crowd"])[:, None]


def render(f, rgb):
    st, k, c, p = f.state, f.knob, f.colour, f.state["p"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        st.update(reach=0.0, steps=0.0, sit=99.0)
    beats = f.dt / s.span
    ease = lambda rate: 1 - np.exp(-beats * rate)
    st["clock"] += beats * (0.25 + 0.75 * min(1, 2 * f.energy))
    st["sit"] += beats
    if f.pad["she sits"].pressed:
        st["sit"] = 0.0
    lonely = s.calm > 8 and s.storm < 0.5
    party = s.storm > 0.5 and s.drops > 0 and not lonely
    last = (s.drops >= 3 and party) or f.pad["everybody"].active
    half = (s.ear.beats // 2) % 2
    if party and s.since % 64 < 32 and s.since < 900:
        slam(f, rgb, st, s, beats)
        st["sit"], st["walked"] = 0.0, 0.0
        rgb *= max(s.light, 0.0)
        return
    st["stomp"] = max(s.ear.thump, st["stomp"] * np.exp(-beats * 1.2))

    # --- the others, up on the top rail --------------------------------------------------
    turn = (s.ear.beats // 8) % 2 * 2 - 1
    st["swap"] += (turn - st["swap"]) * ease(1.3)
    n = np.arange(8)
    u = n / 2 + 0.145 * st["swap"] * (-1.0) ** n + (0.02 * st["clock"] if s.scene % 2 else 0.17)
    y = np.full(8, H, np.float32)
    crowd = (0.25 + 0.75 * min(1, 1.5 * f.energy)) * k["crowd"]
    if last:      # everyone jumps down onto the floor rail and bounces
        y[:] = np.where(n % 2 == half, H, -H)
    size = 0.25 + 0.08 * st["stomp"] * (n % 2 == half)
    if lonely:
        crowd *= 0.0
    if crowd > 0.01:
        rgb += (dots(p, ring(u, y), size * f.size).max(axis=1) * crowd)[:, None] * c["denim"]

    # --- the bench turned seesaw ---------------------------------------------------------
    riding = np.clip(st["sit"] / 1.0, 0, 1) if party else 0.0
    his = np.array([-0.75, -H, H], np.float32)
    her = np.array([0.75, -H, H], np.float32)
    if riding > 0:
        goal = 1.0 if half else -1.0
        st["swing"] += (goal - st["swing"]) * ease(1.6)
        lift = min(1.0, st["sit"] / 24)
        tilt = st["swing"] * (0.30 + 0.32 * lift) * k["seesaw"]
        mid = -0.85 + 0.75 * lift
        if s.drops == 2 or s.drops >= 3:
            st["yaw"] += beats * np.pi / 32
        else:
            st["yaw"] = 0.0
        ca, sa = np.cos(st["yaw"]), np.sin(st["yaw"])
        side = p[:, 0] * ca + p[:, 2] * sa * (s.drops > 1)
        gap = np.abs(p[:, 1] - np.maximum(mid + side * tilt, -1.25)) * np.cos(np.arctan(tilt))
        thick = 0.20 + 0.07 * st["stomp"]
        band = np.clip(2 - 2 * gap / (2 * thick), 0, 1) * riding
        mine = side < 0
        under = p[:, 1] < np.maximum(mid + side * tilt, -1.25)  # the light it stands on
        band = np.maximum(band, 0.42 * (0.6 + 0.4 * st["stomp"]) * under * riding)
        rgb += (band * mine)[:, None] * c["mustard"] + (band * ~mine)[:, None] * c["pink"]
        if last:
            gap2 = np.abs(p[:, 1] - np.minimum(0.35 - side * tilt, 1.25)) * np.cos(np.arctan(tilt))
            rgb += (np.clip(2 - gap2 / 0.12, 0, 1) * riding * 0.8)[:, None] * c["denim"]
        # they ride opposite posts, whichever have come round to the ends
        corners = np.array([[-H, -H], [H, -H], [H, H], [-H, H]], np.float32)
        far = corners[:, 0] * ca + corners[:, 1] * sa * (s.drops > 1) + 0.01 * corners[:, 1]
        a, b = corners[far.argmin()], corners[far.argmax()]
        his = np.array([a[0], mid + far.min() * tilt, a[1]], np.float32)
        her = np.array([b[0], mid + far.max() * tilt, b[1]], np.float32)
        his[1], her[1] = np.clip(his[1], -H, H), np.clip(her[1], -H, H)

    pink = 0.0
    if riding > 0:
        pink = 1.0
    elif lonely:      # a word, a step
        if h.note:
            st["steps"] = min(st["steps"] + 1, 40)
        st["walked"] += (st["steps"] - st["walked"]) * ease(1.5)
        head = H - 2 * H * min(0.5, st["walked"] / 45)
        her, pink = np.array([H, head, H], np.float32), 0.35 + 0.65 * h.level
        rgb += (st["hers"] * (p[:, 1] > head) * 0.22)[:, None] * c["pink"]
    if not lonely:
        st["walked"] = 0.0

    rgb *= 1 - 0.35 * h.shine * (riding == 0)
    rgb *= s.light

    # --- his voice, reaching for the empty seat -------------------------------------------
    goal = (0.25 + 2.3 * h.level * (0.55 + 0.45 * h.held)) * k["voice"] if h.on else 0.0
    st["reach"] += (goal - st["reach"]) * ease(3.0 if goal > st["reach"] else 0.9)
    st["hop"] = 1.0 if h.note else st["hop"] * np.exp(-beats * 1.4)
    glow = np.zeros(len(p), np.float32)
    if riding == 0:
        w = st["way"]
        glow = (np.abs(w) < 90) * (w > 0) * (w < st["reach"]) * (0.22 + 0.78 * np.exp(-3 * np.abs(st["reach"] - w)))
        rgb += (glow * 0.85 * s.hero_light)[:, None] * c["mustard"]
    big = 0.42 if riding else 0.33
    lit = dots(p, np.stack((his, her)), np.array([big + 0.10 * st["hop"], big + 0.05 * h.level]) * f.size)
    rgb += (lit[:, 0] * (0.75 + 0.45 * st["hop"]) * s.hero_light)[:, None] * c["mustard"]
    if pink:
        rgb += (lit[:, 1] * pink * 1.2 * s.hero_light)[:, None] * c["pink"]
