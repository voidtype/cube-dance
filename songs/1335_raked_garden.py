"""A stone garden after rain. Fine silver lines are raked one after another round three mossy stones
that sit on the front of the frame: one low on the left, one on the top rail, one halfway up the right
post. Every clear note of the keys drops into the gravel and a white ring opens from one of the stones.

Then a gust brings down the maples. Vermilion leaves blow along the top rail, tumble down the posts and
skid away over the floor, and the raked lines start to flow round the stones like the river they stood
for. The kick presses the lines wide and wakes a stone, the snare is the gust that shoves the leaves.
Every eight bars the leaves are caught by the current and go round the front square in a procession. In
the second fall the river runs backwards and the leaves are blown up from the floor, half of them gold.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "14 - Hugh Hardie - Kyoto City", "artist": "", "bpm": 174.0, "seconds": 335}
SWATCHES = {"silver": "#aebccb", "rain": "#f2fbff", "maple": "#ff2408", "gold": "#ffa010", "moss": "#3f8f2c"}
LEAVES = 9
IN = 0.88  # the middle of a truss beam, out of 1
STONES = np.array([[-IN, -IN, IN], [0.30, IN, IN], [IN, -0.12, IN]], np.float32)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    far = np.stack([np.sqrt(np.square(p - q).sum(1)) for q in STONES])
    near = far.min(0)
    straight = 0.95 + np.abs(0.62 * at.x + 0.55 * at.y - 0.56 * at.z + 0.4)
    rake = np.where(near < 0.95, near, straight).astype(np.float32)
    rng = cube.rng
    return {"hero": Hero("lead", 360, 980), "score": Score(), "at": at, "p": p, "far": far,
            "stone": (far < np.array([[0.34], [0.30], [0.30]])).astype(np.float32),
            "rake": rake * 2.7, "rows": 0.4, "flow": 0.0, "rings": [], "next": 0, "gust": 0.0,
            "wake": np.zeros(3), "turn": 0, "lap": 0.0,
            "s": np.arange(LEAVES) / LEAVES * 3.0, "side": np.where(np.arange(LEAVES) % 2, 1.0, -1.0),
            "deep": np.arange(LEAVES) % 4 == 3, "pace": 0.8 + 0.4 * rng.random(LEAVES),
            "spin": rng.random(LEAVES) * 6.0, "falls": np.arange(LEAVES)}


def square(u):
    """A place on the front square, u goes from 0 to 4 clockwise from the top left."""
    u = u % 4.0
    k, v = u.astype(int), 2 * (u % 1.0) - 1
    x = np.choose(k, (v, np.ones_like(v), -v, -np.ones_like(v)))
    y = np.choose(k, (np.ones_like(v), -v, -np.ones_like(v), v))
    return np.stack((x * IN, y * IN, np.full_like(v, IN)), 1)


def tumble(st):
    """Along the top to a front post, down it, and away over the floor."""
    s, side = st["s"], st["side"]
    a, b, c = np.clip(s, 0, 1), np.clip(s - 1, 0, 1), np.clip(s - 2, 0, 1)
    off = 1.75 * ((1 - a) + c)
    x = np.where(st["deep"], side * IN, side * (IN - off))
    z = np.where(st["deep"], IN - off, IN)
    return np.stack((x, IN - 2 * IN * b, z), 1)


def render(f, rgb):
    st, col, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["rings"].clear()
        st.update(rows=0.4, gust=0.0)
    beats = dt / s.span
    alive = min(1.0, 4 * f.energy)
    storm, second = s.storm, s.drops >= 2 and s.drops % 2 == 0
    busy = float(max(storm, 0.75 * s.drive)) if s.drops else 0.6 * s.drive
    # No leaf falls before the gust: the garden stays silver and green until the chorus
    river = float(np.clip((storm - 0.5) / 0.25, 0, 1))
    silver, rain, maple, gold, moss = lay = np.zeros((5, g.n), np.float32)

    # --- raking, then the river --------------------------------------------------------
    if s.calm > 12 and st["rows"] > 7 and s.since > 40:
        st["rows"] = 0.4  # a breakdown is a clean garden
    st["rows"] += beats * (0.055 if s.drive < 0.5 else 0.12)
    st["rows"] = 8.5 if river > 0.5 else min(8.5, st["rows"])
    st["flow"] += beats * river * (0.42 + 0.5 * st["gust"]) * (-1 if second else 1)
    row = st["rake"] - st["flow"]
    wide = 0.24 - 0.09 * river + 0.17 * ear.thump * river
    line = (row % 1.0 < wide) & (st["rake"] < st["rows"])
    silver += line * (0.46 + 0.20 * river + 0.35 * ear.thump * river)
    if river < 0.5:  # the rake itself, a bright tooth at the newest row
        silver += (np.abs(st["rake"] - st["rows"]) < 0.14) * (0.65 * (1 - 2 * river))

    # --- the stones ----------------------------------------------------------------------
    st["wake"] *= np.exp(-beats / 0.8)
    if ear.kick:
        st["turn"] = (st["turn"] + 1) % 3
        st["wake"][st["turn"]] = 1.0
    for k in range(3):
        on = st["stone"][k]
        lay *= 1 - on
        moss += on * (0.40 + 0.75 * st["wake"][k])

    # --- the leaves ------------------------------------------------------------------------
    st["gust"] *= np.exp(-beats / 0.7)
    if ear.snap:
        st["gust"] = 1.0
    if river > 0.02:
        st["s"] += beats * (0.34 + 0.95 * st["gust"]) * st["pace"]
        gone = st["s"] >= 3
        st["falls"] = st["falls"] + gone
        st["side"] = np.where(gone, -st["side"], st["side"])
        st["s"] %= 3.0
        st["lap"] += beats * (0.16 + 0.42 * st["gust"]) * (-1 if second else 1)
        st["spin"] += beats * (0.9 + 1.6 * st["gust"])
        if s.scene % 2 and storm > 0.4:
            where = square(st["lap"] + np.arange(LEAVES) * 4 / LEAVES)
        else:
            where = tumble(st)
            if second:
                where = where * np.array([1, -1, 1])
        size = 0.25 * (0.72 + 0.40 * np.abs(np.cos(st["spin"]))) * (0.4 + 0.6 * river)
        p = st["p"]
        for i in range(LEAVES):
            q, r = where[i], float(size[i])
            gap = np.abs(p[:, 0] - q[0]) + np.abs(p[:, 1] - q[1]) + 0.55 * np.abs(p[:, 2] - q[2])
            leaf = gap < 1.45 * r
            lay[:, leaf] = 0
            tone = gold if (second and i % 2) or i == 4 else maple
            tone[leaf] = (0.80 + 0.35 * st["gust"]) * min(1.0, 2 * river)
            rain[gap < 0.35 * r] = 0.30 * st["gust"]  # wet, it catches the light when it turns
    rgb += lay.T @ np.stack([col[k] for k in ("silver", "rain", "maple", "gold", "moss")])
    rgb *= alive * s.light * (0.55 + 0.45 * busy) * (1 - 0.25 * h.shine)

    # --- the keys: a drop falls in and a ring opens ------------------------------------------
    if h.note:
        st["next"] = (st["next"] + 1) % 3
        st["rings"] = st["rings"][-3:] + [[0.0, st["next"]]]
    for ring in st["rings"]:
        ring[0] += beats / 2.2
        t = ring[0]
        if t < 1:
            rim = np.abs(st["far"][ring[1]] - 0.15 - 1.5 * t) < 0.10
            rgb[rim] = rgb[rim] * t + col["rain"] * (1.1 * (1 - t) * alive * s.hero_light)
