"""A storyteller with an eye patch. One top corner is a heavy-lidded gold eye. Every syllable sends a
word running along the frame, the eye slides after the newest one, and the flat black patch on the
other top corner swallows it. When a line ends, the eye narrows to a slit on the punchline.
The drop flips the patch up on its strap. Under it is a cut diamond, and each snare throws a new set
of stiff ice-white splinters from that corner across the brown velvet dark. Later there's a gold rope
chain that swings with the bass, a staring match, and for the second drop a diamond in both corners.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Street Talkin'", "artist": "Slick Rick;OutKast", "bpm": 101.71, "seconds": 221}
SWATCHES = {"gold": "#ffa318", "honey": "#ffd070", "leather": "#a04410", "velvet": "#3c1406", "ice": "#dff2ff", "facet": "#6fb8ff"}
KNOBS = {"eye": Knob(1.0, 0.3, 1.4), "splinters": Knob(1.0, 0.2, 1.4)}
EYE, PATCH = np.array([1.3, 1.02, 1.3], np.float32), np.array([-1.3, 1.3, 1.3], np.float32)
SETS = 8


def _path(cube, stops, start):
    u = np.full(cube.n, 99.0, np.float32)
    for i, (a, b) in enumerate(zip(stops, stops[1:])):
        idx, along = cube.route(a, b)
        u[idx] = np.minimum(u[idx], i + along)
    return u - start


def _splinters(cube, corner, rng):
    """Eight sets of five flat blades through a corner, hard-sided and wider the further they get."""
    d = cube.xyz - corner
    far = np.sqrt((d * d).sum(axis=1))
    away = d / np.maximum(far, 1e-3)[:, None]
    sets = np.zeros((SETS, cube.n), np.float32)
    for one in sets:
        for blade in range(5):
            v = rng.normal(size=3)
            while np.abs(v / np.linalg.norm(v)).min() < 0.2:  # never lying along an edge
                v = rng.normal(size=3)
            v /= np.linalg.norm(v)
            one[:] = np.maximum(one, np.clip((0.085 - np.abs(away @ v)) * 90, 0, 1) * (1.0 if blade < 3 else 0.6))
    return far.astype(np.float32), sets


def _add(rgb, colour, light):
    """Add a colour only where there's light, which is most often not many places."""
    lit = np.flatnonzero(light)
    rgb[lit] += np.multiply.outer(np.asarray(light)[lit].astype(np.float32), np.asarray(colour, np.float32))


def setup(cube):
    p, at = cube.xyz, Place(cube)
    gem_far, gem_sets = _splinters(cube, PATCH, cube.rng)
    eye_far, eye_sets = _splinters(cube, np.array([1.3, 1.3, 1.3]), cube.rng)
    d = p - EYE
    wide = np.hypot(d[:, 0], d[:, 2])
    side = _path(cube, (3, 1, 5, 7), 0.0)
    ring = _path(cube, (1, 5, 4, 0, 1), 0.0)
    chain = np.minimum(np.abs(side - 1.5), 9.0)  # from the middle of the front rail, up both posts
    back = (p[:, 2] < -0.9) | (p[:, 0] < -0.9)
    return {"hero": Hero("voice", 250, 1300), "score": Score(), "at": at, "wide": wide.astype(np.float32),
            "deep": d[:, 1].astype(np.float32), "gem_far": gem_far, "gem_sets": gem_sets, "eye_far": eye_far, "eye_sets": eye_sets,
            "strap": (p[:, 1] - 1.12 - 0.42 * (p[:, 2] - 1.3) + 0.26 * (p[:, 0] + 1.3)).astype(np.float32),
            "chain": chain, "side": side, "ring": ring, "back": back, "back_ring": ring % 1.0,
            # mouth in the middle of the front rail on the floor; one way straight to the patch, one past the eye
            "ways": [(_path(cube, (5, 1, 3), 0.5), (5, 1, 3), 1.28), (_path(cube, (1, 5, 7, 3), 0.5), (1, 5, 7, 3), 2.28)],
            "words": [], "said": 0, "line": 0, "slit": 0.0, "gaze": np.array([0.0, -0.3, 0.0]), "open": 0.6,
            "flip": 0.0, "set": 0, "shot": 9.0, "eye_set": 3, "eye_shot": 9.0, "gulp": 0.0, "swing": 0.0, "sweep": 0.0, "cut": 0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, f.cube.xyz
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["words"].clear()
        st.update(line=0, slit=0.0, flip=0.0, shot=9.0, eye_shot=9.0)

    # --- the story ---------------------------------------------------------------
    raised = s.drops > 0 and (s.since < 16 or s.storm > 0.4)
    order = (0, 1, 2, 3) if s.drops < 2 else (4, 3, 2, 1)
    scene = order[s.scene % 4] if raised else -1
    gem = scene in (0, 2, 4)
    st["flip"] += ((1.0 if gem else 0.0) - st["flip"]) * (1 - np.exp(-beats / 0.16))
    if h.note:
        st["said"] += 1
        st["line"] += 1
        way = (st["said"] // 5) % 2
        st["words"] = st["words"][-6:] + [[0.0, way, 0.07 + 0.05 * (st["said"] % 3)]]
    # The line has ended: that was the punchline
    if h.since > 0.75 * s.span and st["line"] >= 5:
        st["line"], st["slit"] = 0, 1.6
    st["slit"] = max(0.0, st["slit"] - beats)
    st["gulp"] *= np.exp(-beats / 0.35)
    st["shot"] += beats
    st["eye_shot"] += beats
    st["swing"] += beats / 4
    if s.drop or ear.snap and st["shot"] > 0.7:
        st["set"], st["shot"], st["cut"] = (st["set"] + 1) % SETS, 0.0, st["cut"] + 1
    if ear.kick and st["eye_shot"] > 0.7:
        st["eye_set"], st["eye_shot"] = (st["eye_set"] + 3) % SETS, 0.0

    # --- velvet: a dark brown nap along the far rails ---------------------------------
    _add(rgb, c["velvet"], st["back"] * (0.16 + 0.20 * (g.lane > 0.5)) * alive)

    # --- the strap and the patch -------------------------------------------------------
    flip = st["flip"]
    lift = 1.7 * flip
    hole = st["gem_far"] if flip < 0.02 else np.sqrt(np.square(xyz - PATCH - np.array([0, lift, -0.5 * flip], np.float32)).sum(axis=1))
    strap = np.abs(st["strap"] - lift) < 0.055
    _add(rgb, c["leather"], strap * 0.75 * alive * (1 - flip))

    # --- the gold rope chain, a U of links on the front that swings on the bass -------------
    swing = np.sin(2 * np.pi * st["swing"]) * (0.10 + 0.10 * ear.rumble)
    pendant = None
    if scene in (1, 3):
        links = ((st["side"] + swing) * 11 % 1.0 < 0.56) * (st["chain"] < 1.05 + 0.10 * ear.thump)
        _add(rgb, c["gold"], links * (0.50 + 0.5 * ear.thump))
        if scene == 3:  # the big one: a second loop round the floor, and a heavy pendant going round
            loop = ((st["back_ring"] - swing) * 11 % 1.0 < 0.56) * (st["ring"] < 9) * (st["chain"] > 0.6)
            _add(rgb, c["leather"], loop * (0.55 + 0.45 * ear.thump))
            pendant = (0.5 + st["swing"]) % 4
            near = np.abs((st["ring"] - pendant + 2) % 4 - 2) * (st["ring"] < 9) + 9.0 * (st["ring"] > 9)
            _add(rgb, c["ice"], (near < 0.13) * 1.0)
    elif scene < 0:  # in the verse only the pendant shows, in time with the kick
        _add(rgb, c["gold"], (np.abs(st["side"] - 1.5 - 1.6 * swing) < 0.06) * ear.thump * alive)

    # --- the diamond's splinters ----------------------------------------------------------
    if gem:
        reach = 0.3 + 14 * st["shot"]
        glint = np.where(st["shot"] < 0.5, 1.0, max(0.45, 1.0 - 0.35 * (st["shot"] - 0.5)))
        rays = st["gem_sets"][st["set"]] * (st["gem_far"] < reach) * glint
        _add(rgb, (c["ice"] * 0.75 + c["facet"] * 0.25), rays * k["splinters"] * (0.6 if scene == 2 else 1.0))
        if scene == 4:  # the good eye wears one as well, and answers on the kick
            reach = 0.3 + 14 * st["eye_shot"]
            rays = st["eye_sets"][st["eye_set"]] * (st["eye_far"] < reach) * max(0.3, 1 - 0.5 * st["eye_shot"])
            _add(rgb, c["gold"], rays * k["splinters"] * 0.9)
    if scene == 2:  # the staring match: a hard gold look, swept over the far side
        st["sweep"] += beats / 8
        a = 2 * np.pi * st["sweep"]
        look = np.array([-0.75 + 0.35 * np.sin(a), -0.55 + 0.45 * np.cos(a), -0.75 - 0.35 * np.sin(a)])
        look /= np.linalg.norm(look)
        d = xyz - np.array([1.3, 1.3, 1.3], np.float32)
        beam = (d @ look.astype(np.float32)) > st["eye_far"] * (0.955 - 0.02 * h.level)
        _add(rgb, c["gold"], beam * (0.65 + 0.35 * h.level))

    # --- the words: hard dashes on their way to be swallowed ----------------------------
    keep, newest = [], None
    for word in st["words"]:
        word[0] += beats * (1.0 if scene != 1 else 1.5)
        u, stops, end = st["ways"][word[1]]
        if word[0] > end:
            st["gulp"] = 1.0
            continue
        keep.append(word)
        newest = word
        if not gem:
            dash = np.abs(u - word[0]) < word[2]
            _add(rgb, c["honey"], dash * s.hero_light * alive * (1.0 if word is st["words"][-1] else 0.6))
    st["words"] = keep
    rgb *= s.light

    # The patch eats whatever light is behind it, and only its rim shows
    if flip < 0.95:
        rgb *= np.clip((hole - 0.50) * 30, 0, 1)[:, None]
        rim = np.abs(hole - 0.54 - 0.06 * st["gulp"]) < 0.045
        _add(rgb, c["leather"], rim * (0.75 + 0.6 * st["gulp"]) * alive * s.light)
    if gem:  # and the cut stone itself: whole facets on or off, changing with every hit
        facet = (g.lane * 7.3 + st["cut"] * 0.381) % 1.0
        stone = (st["gem_far"] < 0.75) * np.where(facet > 0.35, 1.0, 0.22)
        _add(rgb, (c["ice"] * (0.75 + 0.25 * ear.crack)), stone * s.light)

    # --- the eye, last ----------------------------------------------------------------------
    if pendant is not None:
        i = int(pendant)
        ring = f.cube.corner_xyz[[1, 5, 4, 0, 1]]
        there = ring[i] + (ring[i + 1] - ring[i]) * (pendant - i)
    elif newest is not None:
        stops = st["ways"][newest[1]][1]
        w = min(newest[0] + 0.5, len(stops) - 1.001)
        a, b = f.cube.corner_xyz[stops[int(w)]], f.cube.corner_xyz[stops[int(w) + 1]]
        there = a + (b - a) * (w % 1.0)
    else:
        there = np.array([1.3, -1.3, 1.3])
    off = there - np.array([1.3, 1.3, 1.3])
    axis = int(np.abs(off).argmax())  # look down the arm that points that way
    goal = np.zeros(3)
    goal[axis] = np.sign(off[axis]) * min(0.40, 0.16 + 0.12 * abs(off[axis]))
    st["gaze"] = st["gaze"] + (goal - st["gaze"]) * (1 - np.exp(-beats / 0.18))
    want = 0.05 if st["slit"] > 0 or scene == 0 and st["shot"] < 0.5 else 0.45 + 0.35 * h.held + 0.2 * (scene in (1, 3))
    st["open"] += (want - st["open"]) * (1 - np.exp(-beats / (0.07 if want < st["open"] else 0.25)))
    wink = st["open"]
    tall = 0.05 + 0.62 * wink
    long = 0.80 + 0.25 * (1 - min(1.0, wink * 2))  # a slit is longer than an open eye
    shape = np.sqrt(np.square(st["wide"] / long) + np.square(st["deep"] / tall))
    ball = (shape < 1.0) * (st["deep"] < 0.10 + 0.34 * np.clip(wink * 1.6 - 0.9, 0, 1))  # the lid hangs over the top
    lid = (st["wide"] < 0.62) * (st["deep"] > 0.10) * (1 - ball)
    iris = np.sqrt(np.square(xyz - EYE - st["gaze"].astype(np.float32)).sum(axis=1))
    slit = max(0.0, 1 - wink * 4)
    glow = ball * (0.34 + 0.66 * slit + 0.16 * h.level)
    ring = ball * (iris < 0.25) * (iris > 0.10) * (1 - slit)
    level = k["eye"] * alive * s.hero_light
    hide = (st["wide"] < 0.85) * (st["deep"] > -0.75) * (0.9 - 0.4 * (scene == 4))
    rgb *= (1 - hide)[:, None]
    _add(rgb, c["gold"], glow * level * (1 - 0.95 * (ball * (iris < 0.25) * (1 - slit))))
    _add(rgb, c["honey"], ring * level * (0.85 + 0.35 * h.level) + slit * ball * 0.5 * level)
    _add(rgb, c["leather"], lid * 0.22 * level)
