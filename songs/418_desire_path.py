"""A path trodden through tall grass. The edges are hatched with straw-green blades that stand square until someone
unseen walks by: then they tilt over, dim, and stay bent, so its way through the dark shows only as slanted grass
and a few glowing footprints, one for every chord. In the breakdown the wind combs the field and the blades slowly
stand up again. The drop parts the grass in one long cut, corner to far corner, with teal light on its floor, and
every blade is thrown away from it. Each eight bars cuts another way, and the later drops cut two at once."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Emerging Path", "artist": "KOAN Sound", "bpm": 166.0, "seconds": 284}
SWATCHES = {"straw": "#e8c34a", "blade": "#6fd01a", "moss": "#1f4a10", "path": "#00e0c0", "print": "#b6fff0"}
PITCH = 0.48  # metres from blade to blade


def setup(cube):
    g, xyz = Place(cube), np.array(cube.xyz, np.float32)
    # Along each edge a blade is a bar across its strips. How far a strip sits from the
    # middle of the edge says how far that part of the blade moves as it leans.
    axis = np.abs(xyz).argmin(axis=1)
    rows = np.arange(cube.n)
    along = xyz[rows, axis]
    side = np.zeros(cube.n, np.float32)
    for k in range(3):
        side += np.where(axis != k, xyz[:, k] - np.sign(xyz[:, k]) * 1.15, 0)
    cell = np.floor(along / PITCH) + 40 * g.edge
    tone = np.random.default_rng(7).random(4000)[cell.astype(int) % 4000].astype(np.float32)
    return {"hero": Hero("stab", 320, 1700), "score": Score(), "at": g, "xyz": xyz, "along": along.astype(np.float32),
            "side": side, "tone": tone, "sway": (2 * np.pi * (0.208 * g.x + 0.11 * g.z + 0.09 * g.y)).astype(np.float32),
            "gold": 1.2 * np.square(tone), "square": np.square(xyz).sum(axis=1), "axis": axis,
            "bent": np.zeros(cube.n, np.float32), "way": np.ones(cube.n, np.float32),
            "path": [0, 4], "on": 0.3, "prints": [], "cuts": [], "wave": 9.0, "wind": 0.0, "pulse": [], "count": 0,
            "field": 0.0, "far": np.full(cube.n, 9.0, np.float32)}


def away(st, at):
    return np.sqrt(np.maximum(st["square"] - 2 * (st["xyz"] @ np.asarray(at, np.float32)) + float(np.dot(at, at)), 0))


def cut(st, cube, start, order):
    """Three edges from a corner to the one farthest from it."""
    legs, at, far = [], start, np.full(cube.n, 9.0, np.float32)
    for i, turn in enumerate(order):
        idx, along = cube.route(at, at ^ turn)
        legs.append((idx, ((along + i) / 3).astype(np.float32)))
        a, k = cube.corner_xyz[at], (4, 2, 1).index(turn)
        off = st["xyz"] - a
        off[:, k] = np.maximum(np.abs(st["xyz"][:, k]) - 1.3, 0)
        far = np.minimum(far, np.sqrt(np.square(off).sum(axis=1)))
        at ^= turn
    return legs, far


ORDERS = ((4, 2, 1), (1, 2, 4), (2, 4, 1), (4, 1, 2), (1, 4, 2), (2, 1, 4))


def render(f, rgb):
    st, c, cube = f.state, f.colour, f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["prints"], st["cuts"], st["pulse"], st["scene"], st["wave"] = [], [], [], -1, 9.0
        st["bent"][:] = 0
    storm = s.storm > 0.6 and s.since < 400

    # --- the walker nobody sees: a stride on every chord, and a slow drift between
    st["on"] += beats * (0.10 + 0.14 * s.drive) + (0.16 if h.note else 0)
    if st["on"] >= 1:
        here, was = st["path"][1], st["path"][0]
        ways = [here ^ d for d in (4, 2, 1) if here ^ d != was]
        st["path"], st["on"] = [here, int(ways[int(cube.rng.integers(len(ways)))])], st["on"] % 1.0
    a, b = cube.corner_xyz[st["path"][0]], cube.corner_xyz[st["path"][1]]
    foot = a + (b - a) * st["on"]
    near = away(st, foot)
    if h.note and not storm:
        st["prints"] = st["prints"][-5:] + [[0.0, near.copy()]]
    trod = near < 0.36
    st["bent"] *= np.exp(-beats / (30 if s.drive > 0.5 else 12))
    st["bent"][trod] = np.minimum(1.0, st["bent"][trod] + beats * 4)
    k = int(np.argmax(np.abs(b - a)))
    st["way"][trod] = np.sign((b - a)[k])

    # --- the cut
    scene = s.scene if storm else -1
    if storm and (s.drop or scene != st.get("scene", -1)):
        n = st["count"] = st["count"] + 1
        start = (0, 5, 3, 6, 1, 4, 2, 7)[n % 8]
        st["cuts"] = [cut(st, cube, start, ORDERS[n % 6])]
        if s.drops >= 3 or s.drops == 2 and scene > 0:
            st["cuts"].append(cut(st, cube, start ^ 2, ORDERS[(n + 3) % 6]))
        st["far"] = np.minimum.reduce([x[1] for x in st["cuts"]])
        st["wave"], st["pulse"] = 0.0, []
        st["bent"][:] = 0
    st["scene"] = scene
    st["wave"] += beats
    st["field"] += (storm - st["field"]) * (1 - np.exp(-beats / (0.1 if storm else 2.0)))
    open_ = st["field"]

    # --- the grass
    st["wind"] += beats * (0.12 + 0.2 * (1 - s.drive))
    gust = np.sin(st["sway"] - np.float32(2 * np.pi * (st["wind"] % 1.0)))
    lean = 0.35 * gust * (1.3 - s.drive) + 1.5 * st["bent"] * st["way"]
    thrown = 0.0
    if open_ > 0.02:
        shove = np.clip((st["wave"] * 2.2 - st["far"]) * 3, 0, 1)
        lean = lean + open_ * shove * (1.1 + 0.6 * ear.thump) * np.where(st["axis"] == 1, 1, np.sign(st["along"] + 1e-3))
        thrown = np.clip(1 - np.abs(st["far"] - 0.35 - 0.8 * ((st["wave"] % 2.0) * 1.0)) / 0.16, 0, 1)
    bar = (st["along"] + st["side"] * lean * 2.4) / PITCH % 1.0
    width = 0.50 + 0.1 * ear.thump * s.drive
    blade = ((bar < width) * (0.35 + 0.65 * bar / width)).astype(np.float32)  # dark root, bright tip
    # Only the patch round the walker catches the light, until the drop
    reach = 1.25 + 0.35 * s.drive + 0.2 * h.level
    patch = np.clip((reach - near) * 5, 0, 1)
    brush = np.clip(1 - np.abs(near - 0.55) / 0.2, 0, 1) * h.shine
    # a few stand in moonlight when the beat is gone
    moon = (st["tone"] > 0.55) * np.clip(gust * 2.5 - 0.5, 0, 1) * (1 - s.drive)
    seen = np.maximum(patch, 0.9 * moon) * (1 - 0.72 * st["bent"]) * (0.75 + 0.6 * brush)
    if open_ > 0.02:
        tall = (st["far"] > 0.42) * (st["far"] < 1.5) * (st["tone"] > 0.2) * (0.62 + 0.8 * thrown + 0.15 * ear.crack)
        seen = seen * (1 - open_) + tall * open_
    tip = np.clip(st["gold"] + 0.6 * brush + 0.4 * thrown * open_, 0, 1)[:, None]
    rgb += (blade * seen * alive)[:, None] * (c["blade"] * (1 - tip) + c["straw"] * tip)
    rgb *= s.light

    # --- footprints: one hard bar of light for each chord, left behind on the trodden ground
    show = alive * s.hero_light
    for p in st["prints"]:
        p[0] += beats
        if p[0] < 6:
            here = (p[1] < 0.17) * (np.exp(-p[0] / 0.5) * 0.9 + 0.45 * (1 - p[0] / 6))
            rgb *= (1 - 0.9 * (p[1] < 0.24))[:, None]
            rgb += (here * show)[:, None] * (c["print"] if p[0] < 0.4 else c["path"])

    # --- the floor of the cut, with every chord running along it
    if h.note and storm:
        st["pulse"] = st["pulse"][-3:] + [0.0]
    st["pulse"] = [x + beats for x in st["pulse"] if x < 2.4]
    if open_ > 0.02:
        for legs, _ in st["cuts"]:
            for idx, along in legs:
                drawn = np.clip((st["wave"] * 1.3 - along) * 14, 0, 1)
                floor = 0.42 + 0.25 * h.level
                rgb[idx] *= (1 - drawn * open_)[:, None]
                rgb[idx] += (drawn * floor * open_ * show)[:, None] * c["path"]
                hot = np.clip(1 - np.abs(st["wave"] * 1.3 - along) / 0.06, 0, 1)
                for x in st["pulse"]:
                    hot = np.maximum(hot, np.clip((0.07 - np.abs(along - x * 0.55)) * 40, 0, 1) * drawn)
                rgb[idx] += (hot * open_ * show)[:, None] * c["print"]
