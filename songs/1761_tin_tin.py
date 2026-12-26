"""A tiny cup and a tiny spoon. The cup is one thin white china line round the floor, with dark coffee swirling under
it, and a silver sliver goes round, ringing the rim a little off from where you expect. Overhead hangs his list, a row
of gold dashes: each phrase he sings lights one politely and crosses it off. Between verses the cup is lifted to the
lips, or a second spoon goes round the other way. The drop is barely a drop: he puts the spoon down, one tick runs out
along every edge as a hair of silver, and a brown ring is left drying where the cup was."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tin Tin Por Tin Tin", "artist": "João Gilberto", "bpm": 177.24, "seconds": 220}
SWATCHES = {"china": "#fff1df", "silver": "#b9d4ff", "coffee": "#8c3206", "gold": "#ffa030"}
ITEMS = 20      # things on his list
STAIN = 26.0    # beats the brown ring takes to dry


def paint(rgb, colour, light):
    """Add light only where there is some."""
    i = np.flatnonzero(light)
    rgb[i] += colour * light[i, None].astype(np.float32)


def setup(cube):
    g = Place(cube)
    y = np.asarray(g.y, np.float32)
    rail = ~g.post & ~g.corner
    rim = float(y[rail & (y < -0.5)].max())        # the upper line of the floor beams
    shelf = float(y[rail & (y > 0.5)].min())       # the lower line of the top beams
    # One hair of light along each edge, and one through each corner piece
    hair, seen = np.zeros(cube.n, bool), set()
    for part in cube.runs:
        i = part.start
        key = ("c", int(g.near[i])) if g.corner[i] else ("e", int(g.edge[i]))
        if key not in seen:
            seen.add(key)
            hair[part] = True
    around = np.asarray(g.around, np.float32)
    floor = [k for k in range(8) if not k & 2]
    angle = {k: float(np.arctan2(cube.corner_xyz[k][2], cube.corner_xyz[k][0]) / (2 * np.pi) % 1) for k in floor}
    shelf_line = (np.abs(y - shelf) < 0.05) & ((around * ITEMS) % 1.0 > 0.22) & ((around * ITEMS) % 1.0 < 0.78)
    return {"hero": Hero("voice", 220, 900), "tin": Hero("stab", 500, 2000), "score": Score(fade=False),
            "y": y, "x": np.asarray(g.x, np.float32), "z": np.asarray(g.z, np.float32), "around": around,
            "gaps": np.asarray(g.gaps, np.float32), "grain": np.asarray(g.grain), "rim": rim, "hair": hair,
            "angle": angle, "shelf": shelf_line, "item": (around * ITEMS).astype(int) % ITEMS,
            "theta": 0.1, "ticks": [], "tick_gap": 9.0, "left": np.ones(ITEMS), "said": np.zeros(ITEMS), "next": 0,
            "sung": 9.0, "scene": -1, "lift": 0.0, "down": 999.0, "corner": 0, "clock": 0.0}


def apart(a, b):
    """How far round from one angle to another, -0.5 to 0.5 of a lap."""
    return (a - b + 0.5) % 1.0 - 0.5


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    tin = st["tin"].hear(f.audio, s.ear, f.dt, s.span)
    beats = min(0.5, f.dt / s.span)
    y, around, rim = st["y"], st["around"], st["rim"]
    if f.discontinuity:
        st.update(ticks=[], down=999.0, scene=-1)
        st["left"][:] = 1
    alive = min(1.0, 5 * f.energy)
    st["down"] += beats
    st["clock"] += beats
    st["sung"] += beats
    st["tick_gap"] += beats

    if s.drop:                                   # the spoon goes down on the nearest corner
        st["down"] = 0.0
        st["corner"] = min(st["angle"], key=lambda k: abs(apart(st["angle"][k], st["theta"])))
        st["ticks"] = []
        st["left"][:] = 1
    if s.scene != st["scene"]:                   # a new verse, a new list
        st["scene"] = s.scene
        if st["left"].sum() < ITEMS * 0.4:
            st["left"][:] = 1
    part = s.scene % 3
    away = st["down"] < STAIN + 2

    # --- his list, overhead
    if h.note and st["sung"] > 1.4 and f.energy > 0.05:
        st["sung"] = 0.0
        k = st["next"] % ITEMS
        st["next"] += 1
        st["left"][k], st["said"][k] = 0.0, 1.0
    now = (st["next"] - 1) % ITEMS
    st["said"] *= np.exp(-beats / 0.8)
    if h.on and st["sung"] < 4:
        st["said"][now] = max(st["said"][now], 0.4 + 0.6 * h.level)    # it glows for as long as he holds the word
    row = (0.20 * st["left"] + 1.25 * st["said"])[st["item"]]
    paint(rgb, c["gold"], st["shelf"] * (row * alive))

    # --- the cup
    want = 1.0 if part == 1 and not away else 0.0
    st["lift"] += (want - st["lift"]) * (1 - np.exp(-beats / 5.0))
    tip = 0.22 * st["lift"] * np.sin(st["clock"] * np.pi / 16)
    level = rim + 0.95 * st["lift"] + tip * st["x"]
    back = np.clip((st["down"] - STAIN - 2) / 8, 0, 1)                # drawn again in one go, like a new cup set down
    start = st["angle"][st["corner"]]
    drawn = (around - start) % 1.0 < back if back < 1 else True
    line = np.abs(y - level) < 0.045 + 0.06 * st["lift"]
    if not away:
        paint(rgb, c["china"], (line & drawn) * ((0.62 + 0.2 * s.ear.rumble) * alive))

    # --- the spoon, or two of them
    lilt = 1 + 0.7 * np.sin(st["clock"] * np.pi)                       # pushed and let go, never quite even
    st["theta"] = (st["theta"] + beats * lilt / 16) % 1.0
    if not away:
        hands = [(st["theta"], 1)] + ([(-st["theta"] % 1.0, -1)] if part == 2 else [])
        if tin.note and st["tick_gap"] > 0.45:
            st["tick_gap"] = 0.0
            st["theta"] = (st["theta"] + 0.012) % 1.0
            st["ticks"] = st["ticks"][-4:] + [[0.0, (t + 0.03 * d) % 1.0] for t, d in hands]
        ring = np.exp(-st["tick_gap"] / 0.35)
        for t, d in hands:
            off = apart(around, t) * d                                 # ahead of the spoon is positive
            low = y < level + 0.05
            wake = low & ~line & (off < 0) & (off > -0.26)
            paint(rgb, c["coffee"], wake * np.clip(1 + off / 0.26, 0, 1) * ((0.55 + 0.5 * s.ear.rumble) * alive))
            handle = np.abs(off - 0.035 * (y - level)) < 0.024
            stick = handle & (y > level - 0.3) & (y < level + 1.15)
            rgb[stick] *= 0.2
            paint(rgb, c["silver"], stick * ((0.75 + 0.6 * ring) * alive))
    for one in st["ticks"]:
        one[0] += beats
        ripple = np.abs(np.abs(apart(around, one[1])) - 0.02 - 0.075 * one[0]) < 0.016
        paint(rgb, c["silver"], (line & ripple) * (1.4 * np.exp(-one[0] / 0.9) * alive))
    st["ticks"] = [one for one in st["ticks"] if one[0] < 3]

    # --- the spoon is put down: one tick along every edge, and the ring it leaves
    age = st["down"]
    if age < STAIN + 6:
        far = st["gaps"][:, st["corner"]]
        front = 0.45 + age * 1.1
        hair = st["hair"] & (far < front)
        paint(rgb, c["silver"], hair * (1.2 * np.exp(-age / 9.0) * alive))
        paint(rgb, c["silver"], (np.abs(far - front) < 0.11) * (1.4 * alive))
        # Wet at first, then it dries in spots, with a gap where the lip was
        wet = min(1.0, 0.7 + age / 5)
        dry = max(0.0, age - 6) / STAIN
        gap = np.abs(apart(around, start + 0.38)) > 0.055
        stain = (y < rim + 0.05) & gap & (st["grain"] > dry)
        paint(rgb, c["coffee"], stain * (0.95 * wet * alive))
        # The spoon lies along one side of the floor and catches the light when he sings
        idx, along = f.cube.route(st["corner"], st["corner"] ^ 4)
        lying = idx[(along > 0.18) & (along < 0.72) & (y[idx] > rim - 0.05)]
        rgb[lying] = c["silver"] * ((0.5 + 0.6 * h.level) * alive)
