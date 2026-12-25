"""A vow of silence. One candle burns at the foot of one post of a dark stone nave, and the singer
is its flame: her voice draws it up the post, and each syllable lets go a spark that climbs and
parts along the two rails above. When she opens up the flame tears loose from its wick, cut off
aslant below, and springs like a stone vault from the head of the post out along both rails. The empty nave answers her: a cold echo of each syllable hops from
post to post, a beat at a time, as high as she sang it. Kicks are the footsteps of hooded monks
carrying tapers in single file round the floor, and the nave's bays pass by as bare stone arches.
The breakdown shows one thing at a time beside the candle: a blade of moonlight leaning through the
dark, then the moon itself going round the nave with a gold slice cut in it, then a pane of stained
glass on the walls for each syllable, and at last the flame alone with one monk circling. Before the drop everything goes out except the candle.

Then the flame catches the roof. A rose window strikes white-hot, all at once, and its light crashes
down the posts; then it cools petal by petal, both ways from the candle, into twelve panes of cobalt,
ruby, gold and green held in black lead, turning one pane a beat. Later the window rolls from wall
to wall. At the second drop there are two of them, white panes between coloured ones, facing each other and turning opposite ways, and
arches of light fly from one to the other, ruby where they pass. By the third that pair wheels round
the nave every bar with the first window whole above it, lit by the dawn, and a flame on every post sings with her.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, slab, turned

API = 1
SONG = {"title": "Silence - Dimension Remix", "artist": "Delerium, Sarah McLachlan, John Summit, Dimension",
        "bpm": 174, "seconds": 247}
SWATCHES = {"flame": "#ff8a1c", "core": "#ffe6b0", "wick": "#2038ff", "stone": "#8a6cc8", "moon": "#5c8cff",
            "cobalt": "#0a2cff", "ruby": "#ff0830", "gold": "#ffa000", "green": "#00c86a"}
KNOBS = {"flame": Knob(1.0, 0.3, 1.5), "window": Knob(1.0, 0.2, 1.4)}
PADS = {"ignite": Pad("fire", "gold"), "hush": Pad("hold", "wick")}
PANES = 12
GLASS = ("cobalt", "ruby", "cobalt", "gold", "cobalt", "green")  # twice round
DAWN = ("gold", "ruby", "gold", "core", "gold", "ruby")  # the roof at the third drop: the sun is up behind it
POSTS = ((-1, 1), (1, 1), (1, -1), (-1, -1))  # where the candle is carried, in order


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    # The candle's path: 0-1 up its post, 1-2 out along both rails above it
    climb, slant = [], []
    for sx, sz in POSTS:
        dx, dz = np.abs(at.x - sx) / 2, np.abs(at.z - sz) / 2
        way = np.full(cube.n, 9.0, np.float32)
        rail = (at.up > 0.84) & (np.minimum(dx, dz) < 0.13)
        way[rail] = 1 + np.maximum(dx, dz)[rail]
        post = (dx < 0.13) & (dz < 0.13)
        way[post] = at.up[post]
        climb.append(way)
        slant.append(np.where(post, (dx - dz) / 0.13 * 0.11, 0).astype(np.float32))  # the torn foot of the flame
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
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "xyz": cube.xyz, "climb": climb, "slant": slant,
            "windows": windows, "floor": floor, "walk": walk, "post": at.post | at.corner,
            "tall": 0.12, "sparks": [], "step": 0.0, "steps": 0, "turn": 0.0, "turns": 0, "time": 0.0,
            "falls": [], "bay": 9.0, "burn": 99.0, "from": 0.0, "swap": 0,
            "echoes": [], "sung": [], "wall": 0}


def window(f, rgb, name, turn, bright, burn=99.0, start=0.0, only=None, dark=0.06, panes=GLASS):
    """Stained glass on one face, in hard panes with black lead between them. ``burn`` is beats since
    it was struck: white-hot at first, then the panes cool one by one, both ways from the candle."""
    where, angle = f.state["windows"][name]
    a = angle[where]
    spot = (a * PANES - turn) % PANES
    pane = np.minimum(spot.astype(int), PANES - 1)
    glass = np.array([f.colour[panes[i % 6]] for i in range(PANES)], np.float32)
    on = (np.abs(spot - pane - 0.5) < 0.37) * np.float32(bright)
    if only is not None:
        on = on * np.where(pane % 2 == only, 1.0, dark)
    if burn < 5:
        middle = (np.arange(PANES) + 0.5 + turn) / PANES
        away = np.abs((middle - start + 0.5) % 1 - 0.5) * 2  # 0 by the candle, 1 on the far side
        glass[burn < 1.0 + 0.5 * np.floor(away * 6)] = f.colour["core"]
    rgb[where] += on[:, None] * glass[pane]


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        for trail in ("sparks", "falls", "echoes", "sung"):
            st[trail].clear()
        st.update(bay=9.0, burn=99.0, tall=0.12)
    st["time"] += beats
    t = st["time"]
    who = s.scene % 4 if s.since < 900 else (s.opened // 64) % 4
    climb = st["climb"][who]
    sx, sz = POSTS[who]
    storm = float(np.clip((s.storm - 0.6) / 0.25, 0, 1))
    if s.drop or f.pad["ignite"].pressed:
        st["burn"], st["from"] = 0.0, np.arctan2(sz, sx) / (2 * np.pi) % 1.0
        st["falls"].clear(), st["sung"].clear()
    else:
        st["burn"] = min(999.0, st["burn"] + beats)
    burn = st["burn"]
    if burn < 5:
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

    act = min(3, s.opened // 32) if s.since > 900 else 1 + s.scene % 3
    calm = float(np.clip(1.3 - 2 * s.drive, 0, 1)) * (1 - storm)
    # A long breakdown has chapters: blade, moon, sung glass, then the monks come back
    chapter = int(s.calm // 32) if s.since < 900 else 0
    # The monks are gone before the moonlight comes, and the other way round
    walkers = (1 - storm) * max(float(np.clip((0.4 - calm) / 0.3, 0, 1)), 0.8 * (chapter >= 4)) * min(1.0, 3 * f.energy)
    moonlit = float(np.clip((calm - 0.4) / 0.3, 0, 1)) * (s.since < 900)
    alone = chapter >= 4

    # --- the procession: tapers in single file, one step a kick ---
    if walkers > 0.02:
        head = st["step"] * 0.25
        for i in range(1 if alone else (2, 4, 5, 6)[act]):
            gap = np.abs((st["walk"] - head + 0.42 * i + 2) % 4 - 2)
            rgb[st["floor"]] += (np.clip(2.2 - gap / 0.035, 0, 1) * walkers * (0.9 if i == 0 else 0.5))[:, None] * c["flame"]
        # --- the bays of the nave going by, bare stone arches ---
        if act >= 1 and st["bay"] < 2 and not alone and (s.since > 900 or act == 1):
            deep = 1.0 - 2.0 * int(st["bay"] * 2) / 3
            arch = (np.abs(g.z * sz - deep) < 0.055) & (g.up > 0.05)
            rgb[arch] += c["stone"] * (0.75 * walkers * (1 - 0.3 * st["bay"]))
        # --- the window before it's lit: a pane shows itself every beat, then they're gone ---
        if act >= 2 and not alone:
            where, angle = st["windows"]["roof"]
            pane = (angle[where] * PANES).astype(int)
            seen = (pane * 5 % PANES) < st["steps"] % 16 - 3
            held = np.abs(angle[where] * PANES - pane - 0.5) < 0.30
            glass = np.array([c[GLASS[i % 6]] for i in range(PANES)], np.float32)[pane]
            rgb[where] += (seen & held)[:, None] * glass * (0.38 * walkers)

    # --- the empty nave answers: each syllable hops on round the posts, a beat at a time ---
    if h.note and s.since > 900 and s.opened >= 16 and storm < 0.5:
        st["echoes"].append([0.0, 0.16 + 0.68 * h.pitch, who])
    for one in st["echoes"][-5:]:
        one[0] += beats
        hop = int(one[0])
        if 1 <= hop <= 3 and one[0] - hop < 0.85:
            ex, ez = POSTS[(one[2] + hop) % 4]
            stone = (g.x * ex > 0.7) & (g.z * ez > 0.7) & (np.abs(g.up - one[1] + 0.05 * hop) < 0.085)
            rgb[stone] += c["moon"] * ((1.0, 0.7, 0.45)[hop - 1] * (1 - storm))
    st["echoes"][:] = [one for one in st["echoes"][-5:] if one[0] < 4]

    # --- the breakdown: a blade of moonlight leaning through the dark, and later the moon itself ---
    if moonlit > 0.02:
        if chapter < 2:
            blade = slab(turned(st["xyz"], 0.045 * t, 0.95, 0.0, (0, 0.45 * np.sin(t * 0.05), 0)), 0.10)
            beam = inside(blade, 0.012)
            if chapter == 0:
                rgb += (beam * moonlit * 0.9)[:, None] * c["moon"]
            else:
                way = -0.09 * t
                moon = inside(ball(st["xyz"] - np.array((1.45 * np.cos(way), 0.75 * np.sin(t * 0.031), 1.45 * np.sin(way)), np.float32), 1.40), 0.012) * moonlit
                both = moon * (beam > 0.02)
                rgb += (moon - both)[:, None] * c["cobalt"] + both[:, None] * c["gold"]
        # Her syllables hang on the walls as panes of glass, more of them the longer it lasts
        if h.note and chapter in (2, 3):
            st["wall"] += 1
            st["sung"].append([0.0, (int(h.pitch * 11.9) + 5 * st["wall"]) % PANES, ("east", "south", "west", "north")[st["wall"] % 4]])
    st["sung"][:] = st["sung"][-(1 + chapter):] if chapter in (2, 3) else []
    for one in st["sung"]:
        one[0] += beats
        where, angle = st["windows"][one[2]]
        pane = where[np.abs(angle[where] * PANES - one[1] - 0.5) < 0.37]
        rgb[pane] = c["core"] if one[0] < 0.5 else c[GLASS[one[1] % 6]] * 0.8
    st["sung"][:] = [one for one in st["sung"] if one[0] < 12]

    # --- the rose window ---
    if storm > 0.02:
        power = storm * f.knob["window"] * (1.0 if burn < 1.5 else (0.76 + 0.24 * ear.thump) * (1 - 0.25 * h.shine))
        turn, start = st["turn"], st["from"]
        scene = s.scene % 3
        if s.drops >= 2 and s.since < 900:
            # From the third drop on, the pair wheels round the nave every bar and only half of each burns
            last = s.drops >= 3
            cross = st["steps"] // 4 % 2 if last else scene == 1
            pair = ("north", "south") if cross else ("east", "west")
            strike = burn < 1 and not last
            only = 0 if strike else st["swap"] if last or scene == 2 else None
            window(f, rgb, pair[0], turn, power, burn, 0.25, only, 0.0)
            window(f, rgb, pair[1], -turn, power, burn, 0.25, only if only is None or strike else 1 - only, 0.0)
            if strike:  # white panes, and between them the coloured ones are already burning
                window(f, rgb, pair[0], turn, power, only=1, dark=0.0)
                window(f, rgb, pair[1], -turn, power, only=1, dark=0.0)
            if last:  # and the first window is still burning above them, whole
                window(f, rgb, "roof", -turn, power, burn, start, panes=DAWN)
            else:  # an arch of light leaves each window and they pass in the middle of the nave
                deep = 1 - (burn % 4) / 2
                over = g.z if cross else g.x
                arch = (np.abs(np.abs(over) - abs(deep)) < 0.07) & (np.abs(over) < 0.8)
                rgb[arch] = c["ruby"] if abs(deep) < 0.2 else c["core"]
        elif scene == 0:
            window(f, rgb, "roof", turn, power, burn, start)
            if burn < 2.5:  # its light crashes down the posts
                shaft = st["post"] & (g.up < 0.84) & (g.up > 0.84 - burn * 1.1) & (g.up < 0.84 - (burn - 1) * 0.6)
                rgb[shaft] = c["gold"]
            elif burn > 3:  # and stays on the stones, colder
                window(f, rgb, "floor", turn, power * 0.75)
        elif scene == 1:
            wall = ("east", "north", "west", "south")[st["steps"] // 4 % 4]
            window(f, rgb, wall, turn, min(1.0, power * 1.2))
        else:
            window(f, rgb, "roof", turn, power, only=st["swap"])
        # What the glass lets through falls down the posts, a pane at a time
        roof = s.drops < 2 and scene != 1
        for one in st["falls"]:
            one[0] += beats
            if roof and burn > 2.5:
                y = 0.88 - 0.88 * min(1.0, one[0] / 1.5) ** 1.4
                pane = st["post"] & (np.abs(g.up - y) < 0.13) & (g.up < 0.86)
                stain = np.array([c[GLASS[(one[1] + 3 * q) % 6]] for q in range(4)], np.float32)
                rgb[pane] = stain[g.quarter[pane]] * power
        st["falls"][:] = [one for one in st["falls"] if one[0] < 1.6]

    rgb *= s.light * (1 - 0.97 * f.pad["hush"].held)

    # --- the candle, last: the voice is its flame ---
    near = climb < 2.1
    want = 0.24 + 0.16 * calm + ((0.25 + 0.6 * h.pitch) * h.level ** 1.5 * h.shine) * 0.88
    st["tall"] += (want - st["tall"]) * (1 - np.exp(-beats / (0.18 if want > st["tall"] else 0.7)))
    waver = 0.014 * np.sin(t * 2.3) + 0.010 * np.sin(t * 5.1 + 1)
    tip = st["tall"] + waver
    tip += (0.14 - tip) * f.pad["hush"].held  # hushed, the flame sinks to its wick, so the pad shows even when she sings alone
    # Past half way up it lets go of the wick and runs out along the vault, so it's never just a lit post
    tip = min(tip, 0.5) + 2.2 * max(0.0, min(tip, 0.98) - 0.5)
    foot = float(np.clip(1.15 * (tip - 0.55), 0, 0.60))
    if h.note:
        st["sparks"].append(tip)
    dim = 1.0 - 0.18 * ear.thump * s.drive
    power = f.knob["flame"] * s.hero_light if s.hero_light > 0.15 else 0.15
    # From the third drop on, a flame on every post sings with her, leaping to the roof as it lands
    if s.drops >= 3 and s.since < 900 and storm > 0.02:
        high = max(0.12 + 0.62 * (st["tall"] + waver - 0.12), 0.9 - 0.25 * burn)
        for k in range(1, 4):
            way = st["climb"][(who + k) % 4]
            low = way < high
            rgb[low] = np.where((way[low] > 0.55 * high)[:, None], c["core"], c["flame"]) * (power * storm * 0.85 * (1 - 0.97 * f.pad["hush"].held))
    # Even in the dark before the drop, the wick keeps a glow
    way = climb[near]
    body = np.clip((tip - way) / 0.025, 0, 1)
    if foot > 0:
        cut = foot + st["slant"][who][near] * min(1.0, foot * 5)
        body *= np.maximum(np.clip((way - cut) / 0.02, 0, 1), way < 0.06)
    part = np.where(way < 0.06, 0, np.clip((way - foot) / max(tip - foot, 0.05), 0, 1))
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
