"""A vow of silence. One candle burns at the foot of one post of a dark stone nave, and the singer
is its flame: her voice draws it up the post, and each syllable lets go a spark that climbs and
parts along the two rails above. Kicks are the footsteps of hooded monks carrying tapers in single
file round the floor, and the nave's bays pass by as bare stone arches. In the breakdown a blade of
moonlight leans through the dark. Before the drop everything goes out except the candle.

Then the flame catches the roof. A rose window ignites petal by petal, both ways from the candle:
twelve panes of cobalt, ruby, gold and green held in black lead, turning one pane a beat, while the
coloured light it lets through falls down the posts to the floor. Later the window rolls from wall
to wall. At the second drop there are two of them, facing each other and turning opposite ways,
and by the third that pair wheels round the nave every bar, its panes trading places on the snare,
with the first window burning whole above them.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, skin, slab, turned

API = 1
SONG = {"title": "Silence - Dimension Remix", "artist": "Delerium, Sarah McLachlan, John Summit, Dimension",
        "bpm": 174, "seconds": 247}
SWATCHES = {"flame": "#ff8a1c", "core": "#ffe6b0", "wick": "#2038ff", "stone": "#6b5a8c", "moon": "#5c8cff",
            "cobalt": "#0a2cff", "ruby": "#ff0830", "gold": "#ffa000", "green": "#00c86a"}
KNOBS = {"flame": Knob(1.0, 0.3, 1.5), "window": Knob(1.0, 0.2, 1.4)}
PADS = {"ignite": Pad("fire", "gold"), "hush": Pad("hold", "wick")}
PANES = 12
GLASS = ("cobalt", "ruby", "cobalt", "gold", "cobalt", "green")  # twice round
POSTS = ((-1, 1), (1, 1), (1, -1), (-1, -1))  # where the candle is carried, in order


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    # The candle's path: 0-1 up its post, 1-2 out along both rails above it
    climb = []
    for sx, sz in POSTS:
        dx, dz = np.abs(at.x - sx) / 2, np.abs(at.z - sz) / 2
        way = np.full(cube.n, 9.0, np.float32)
        rail = (at.up > 0.86) & (np.minimum(dx, dz) < 0.09)
        way[rail] = 1 + np.maximum(dx, dz)[rail]
        post = (dx < 0.13) & (dz < 0.13)
        way[post] = at.up[post]
        climb.append(way)
    # A window for each face: which lights hold its glass, and the angle of each, 0-1
    windows = {}
    for name, axis, sign in (("roof", 1, 1), ("floor", 1, -1), ("east", 0, 1), ("north", 2, -1), ("west", 0, -1), ("south", 2, 1)):
        u, v = [j for j in range(3) if j != axis]
        windows[name] = (np.flatnonzero(p[:, axis] * sign > 0.80),
                         (np.arctan2(p[:, v], p[:, u]) / (2 * np.pi) % 1.0).astype(np.float32))
    floor = np.where(at.up < 0.07)[0]
    # Distance round the square of the floor, 0-4
    x, z = at.x[floor], at.z[floor]
    side = np.argmax(np.stack((-z, x, z, -x)), axis=0)
    walk = side + np.choose(side, ((x + 1) / 2, (z + 1) / 2, (1 - x) / 2, (1 - z) / 2))
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "xyz": cube.xyz, "climb": climb,
            "windows": windows, "floor": floor, "walk": walk, "post": at.post | at.corner,
            "tall": 0.12, "sparks": [], "step": 0.0, "steps": 0, "turn": 0.0, "turns": 0, "time": 0.0,
            "falls": [], "bay": 9.0, "lit": 99.0, "from": 0.0, "swap": 0}


def window(f, rgb, name, turn, bright, lit=99.0, start=0.0, only=None):
    """Stained glass on one face, in hard panes with black lead between them."""
    where, angle = f.state["windows"][name]
    a = angle[where]
    spot = (a * PANES - turn) % PANES
    pane = spot.astype(int)
    glass = np.array([f.colour[GLASS[i % 6]] for i in range(PANES)], np.float32)[pane]
    lead = np.abs(spot - pane - 0.5) < 0.37
    away = np.abs((a - start + 0.5) % 1 - 0.5) * 2  # 0 by the candle, 1 on the far side
    on = lead * (away < lit) * bright
    if only is not None:
        on = on * np.where(pane % 2 == only, 1.0, 0.06)
    hot = np.clip(1 - (lit - away) / 0.3, 0, 1) if lit < 2 else 0 * a
    rgb[where] += on[:, None] * (glass * (1 - hot[:, None]) + f.colour["core"] * hot[:, None])


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["sparks"].clear(), st["falls"].clear()
        st.update(bay=9.0, lit=99.0, tall=0.12)
    st["time"] += beats
    t = st["time"]
    who = s.scene % 4 if s.since < 900 else (s.opened // 64) % 4
    climb = st["climb"][who]
    sx, sz = POSTS[who]
    storm = float(np.clip((s.storm - 0.6) / 0.25, 0, 1))
    if s.drop or f.pad["ignite"].pressed:
        st["lit"], st["from"] = 0.22, np.arctan2(sz, sx) / (2 * np.pi) % 1.0
        st["falls"].clear()
    st["lit"] = min(99.0, st["lit"] + beats * 0.42)
    if f.pad["ignite"].pressed or st["lit"] < 2:
        storm = 1.0

    if ear.beat:
        st["steps"] += 1
        st["turns"] += 1
        if storm > 0.5:
            st["falls"].append([0.0, st["steps"]])
        if st["steps"] % 2 == 0:
            st["bay"] = 0.0
    if ear.snap:
        st["swap"] ^= 1
    # A footstep: quick, then still
    ease = 1 - np.exp(-beats / 0.13)
    st["step"] += (st["steps"] - st["step"]) * ease
    st["turn"] += (st["turns"] - st["turn"]) * ease
    st["bay"] += beats

    act = (s.opened // 32) % 4 if s.since > 900 else 1 + s.scene % 3
    calm = float(np.clip(1.3 - 2 * s.drive, 0, 1)) * (1 - storm)
    walkers = (1 - storm) * (1 - calm) * min(1.0, 3 * f.energy)

    # --- the procession: tapers in single file, one step a kick ---
    if walkers > 0.02:
        head = st["step"] * 0.25
        for i in range((2, 4, 5, 6)[act]):
            gap = np.abs((st["walk"] - head + 0.42 * i + 2) % 4 - 2)
            rgb[st["floor"]] += (np.clip(2.2 - gap / 0.035, 0, 1) * walkers * (0.9 if i == 0 else 0.5))[:, None] * c["flame"]
        # --- the bays of the nave going by, bare stone arches ---
        if act >= 1 and st["bay"] < 2:
            deep = 1.0 - 2.0 * int(st["bay"] * 2) / 3
            arch = (np.abs(g.z * sz - deep) < 0.055) & (g.up > 0.05)
            rgb[arch] += c["stone"] * (0.75 * walkers * (1 - 0.3 * st["bay"]))
        # --- the window before it's lit: a pane shows itself every beat, then they're gone ---
        if act >= 2:
            where, angle = st["windows"]["roof"]
            pane = (angle[where] * PANES).astype(int)
            seen = (pane * 5 % PANES) < st["steps"] % 16 - 3
            held = np.abs(angle[where] * PANES - pane - 0.5) < 0.30
            glass = np.array([c[GLASS[i % 6]] for i in range(PANES)], np.float32)[pane]
            rgb[where] += (seen & held)[:, None] * glass * (0.38 * walkers)

    # --- the breakdown: one blade of moonlight leaning through the dark ---
    if calm > 0.02 and s.since < 900:
        blade = slab(turned(st["xyz"], 0.045 * t, 0.95, 0.0, (0, 0.45 * np.sin(t * 0.05), 0)), 0.0)
        rgb += (skin(blade, 0.085) * calm * 0.6)[:, None] * c["moon"]

    # --- the rose window ---
    if storm > 0.02:
        power = storm * f.knob["window"] * (0.72 + 0.28 * ear.thump) * (1 - 0.3 * h.shine)
        turn, lit, start = st["turn"], st["lit"], st["from"]
        scene = s.scene % 3
        if s.drops >= 2 and s.since < 900:
            # From the third drop on, the pair wheels round the nave every bar and only half of each burns
            last = s.drops >= 3
            cross = st["steps"] // 4 % 2 if last else scene == 1
            pair = ("north", "south") if cross else ("east", "west")
            only = st["swap"] if last or scene == 2 else None
            window(f, rgb, pair[0], turn, power, lit, 0.25, only)
            window(f, rgb, pair[1], -turn, power, lit, 0.25, None if only is None else 1 - only)
            if last:  # and the first window is still burning above them, whole
                window(f, rgb, "roof", turn, power, lit, start)
        elif scene == 0:
            window(f, rgb, "roof", turn, power, lit, start)
            if lit > 0.6:  # its light lands on the stones a beat later
                window(f, rgb, "floor", turn, power * 0.75, lit - 0.4, start)
        elif scene == 1:
            wall = ("east", "north", "west", "south")[st["steps"] // 4 % 4]
            window(f, rgb, wall, turn, min(1.0, power * 1.2))
        else:
            window(f, rgb, "roof", turn, power, only=st["swap"])
        # What the glass lets through falls down the posts, a pane at a time
        roof = s.drops < 2 and scene != 1
        for one in st["falls"]:
            one[0] += beats
            if roof:
                y = 0.88 - 0.88 * min(1.0, one[0] / 1.5) ** 1.4
                pane = st["post"] & (np.abs(g.up - y) < 0.13) & (g.up < 0.86)
                stain = np.array([c[GLASS[(one[1] + 3 * q) % 6]] for q in range(4)], np.float32)
                rgb[pane] = stain[g.quarter[pane]] * power
        st["falls"][:] = [one for one in st["falls"] if one[0] < 1.6]

    rgb *= s.light * (1 - 0.97 * f.pad["hush"].held)

    # --- the candle, last: the voice is its flame ---
    near = climb < 2.1
    want = 0.13 + ((0.25 + 0.6 * h.pitch) * h.level ** 1.5 * h.shine)
    st["tall"] += (want - st["tall"]) * (1 - np.exp(-beats / (0.18 if want > st["tall"] else 0.7)))
    waver = 0.014 * np.sin(t * 2.3) + 0.010 * np.sin(t * 5.1 + 1)
    tip = st["tall"] + waver
    if h.note:
        st["sparks"].append(tip)
    dim = 1.0 - 0.18 * ear.thump * s.drive
    power = f.knob["flame"] * s.hero_light if s.hero_light > 0.15 else 0.15
    # Even in the dark before the drop, the wick keeps a glow
    way = climb[near]
    body = np.clip((tip - way) / 0.025, 0, 1)
    part = np.clip(way / max(tip, 0.05), 0, 1)
    light = np.outer(np.clip(1 - part * 7, 0, 1), c["wick"]) + np.outer(np.clip(part * 7, 0, 1), c["flame"])
    light += np.outer(np.clip((part - 0.45) * 2.2, 0, 1), c["core"] * 0.8)
    here = rgb[near] * (1 - body[:, None]) + body[:, None] * light * (power * dim)
    for i, spot in enumerate(st["sparks"]):
        spark = np.clip(1.7 - np.abs(way - spot) / 0.045, 0, 1) * np.clip((2.0 - spot) * 2, 0, 1)
        here += np.outer(spark * power * (1 - 0.5 * storm), c["core"] * (1 - storm) + c["flame"] * storm)
        st["sparks"][i] = spot + 0.55 * beats
    st["sparks"][:] = [v for v in st["sparks"][-6:] if v < 2]
    rgb[near] = here
    np.clip(rgb, 0, 1, out=rgb)
