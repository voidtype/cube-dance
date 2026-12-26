"""A goldfish that knows your face. A great copper fish with a trailing red veil, longer than a post and an edge
together, swims round the front of the cube over a little deep blue water, always after the warm white fingertip
that taps on the glass. A sung word sends one wide pale ring through the whole frame. Every eight bars something
happens: the bowl magnifies it into a huge scaled fish that crosses the whole front, then it spins on its tail and
whips its veil round all four posts, and then it slowly pales, forgets, and is gone. For a bar there is only the
fingertip. Then it remembers, and bursts back.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Remember Me - Sure Is Pure 7 Inch Edit", "artist": "Blue Boy", "bpm": 101.11, "seconds": 229}
SWATCHES = {"copper": "#ff5200", "gold": "#ffac20", "pale": "#b08078", "veil": "#ff1a10", "water": "#0a3cff",
            "ring": "#bfe4ff", "finger": "#ffe9c8"}
KNOBS = {"swim": Knob(1.0, 0.3, 1.6), "water": Knob(1.0, 0.0, 1.5)}
PADS = {"tap": Pad("fire", "finger"), "remember": Pad("hold", "copper")}
LAP = {5: 7, 7: 3, 3: 1, 1: 5, 6: 7, 4: 5, 2: 3, 0: 1}  # round the front of the bowl
NEXT = {7: (3, 5, 1), 5: (1, 7, 3), 3: (7, 1, 5), 1: (5, 3, 7), 6: (3, 1), 4: (1, 3)}  # where the finger goes
# How far behind the nose, how big, and if it's veil
BODY = [(0.42 * i, r, i > 5) for i, r in enumerate((0.27, 0.36, 0.40, 0.38, 0.34, 0.29, 0.30, 0.34, 0.37, 0.40, 0.42, 0.42, 0.40))]


def setup(cube):
    at = Place(cube)
    corner = np.asarray(cube.corner_xyz, np.float32)
    return {"hero": Hero("voice", 260, 1300), "score": Score(fade=False), "at": at,
            "xyz": np.asarray(cube.xyz, np.float32), "corner": corner, "gaps": (at.gaps * 2.6).astype(np.float32),
            "square": np.square(np.asarray(cube.xyz, np.float32)).sum(axis=1), "low": np.flatnonzero(cube.xyz[:, 1] < -0.2),
            "came": 1, "to": 5, "along": 0.0, "trail": [np.array(corner[k], float) for k in (7, 3, 1)],
            "memory": 1.0, "finger": 7, "was": 7, "slide": 1.0, "tapped": 9.0, "ring": None, "flare": 0.0,
            "spin": 0.0, "slosh": 0.0, "beat": 0.0, "age": 0.0, "gone": False}


def _swim(st, step):
    """Along the frame, corner by corner, towards the finger. At the finger, on round the front."""
    st["along"] += step
    if st["along"] < 1:
        return
    st["trail"] = st["trail"][-7:] + [st["corner"][st["to"]].astype(float)]
    came, here = st["came"], st["to"]
    ways = [here ^ b for b in (4, 2, 1) if (here ^ st["finger"]) & b and here ^ b != came]
    there = ways[0] if ways else LAP[here]
    if there == came:
        there = here ^ 2 if here ^ 2 != came else here ^ 4
    st["came"], st["to"], st["along"] = here, there, 0.0


def _behind(points, far):
    """Points this many metres back along where it has been."""
    way = np.array(points[::-1])
    gone = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1) + 1e-6)))
    return np.stack([np.interp(far, gone, way[:, j]) for j in range(3)], 1).astype(np.float32)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at, xyz, corner = st["hero"], st["at"], st["xyz"], st["corner"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, 0.0 if f.freeze else min(f.dt / s.span, 0.5)
    if f.discontinuity:
        st.update(ring=None, flare=0.0, memory=1.0, age=0.0, gone=False)
    alive = min(1.0, 3 * f.energy)
    st["age"] += beats
    if s.drop:
        st["age"], st["flare"] = 0.0, 1.0
    turn, into = divmod(st["age"], 32)
    act = int(turn) % 3
    scene = "swim"
    if act == 0 and into >= 24:
        scene = "huge"
    elif act == 1 and into >= 24:
        scene = "spin"
    elif act == 2 and into >= 28:
        scene = "gone"
    if f.pad["remember"].held:
        scene = "swim"
    if st["gone"] and scene != "gone":  # it knows you!
        st["flare"] = 1.0
    st["gone"] = scene == "gone"
    fading = act == 2 and 14 < into < 28
    st["memory"] += ((0.25 if fading else 1.0) - st["memory"]) * (1 - np.exp(-beats / (7 if fading else 0.3)))
    st["flare"] *= np.exp(-beats / 4)
    st["beat"] = 1.0 if ear.beat or ear.kick else st["beat"] * np.exp(-beats / 0.35)
    st["slosh"] += beats

    # --- the finger: a tap on a word, and it goes somewhere new ---
    st["tapped"] += beats
    st["slide"] = min(1.0, st["slide"] + beats * 3)
    tap = f.pad["tap"].pressed or s.drop
    if h.note and st["tapped"] > 1.9 or tap:
        st["tapped"] = 0.0
        if st["ring"] is None or tap:
            st["ring"] = [0.0, st["finger"]]
        ways = NEXT[st["finger"]]
        st["was"], st["slide"] = st["finger"], 0.0
        st["finger"] = ways[0] if f.cube.rng.random() < 0.6 else ways[-1] if len(ways) < 3 else ways[1]
    ease = st["slide"] ** 2 * (3 - 2 * st["slide"])
    finger = corner[st["was"]] + (corner[st["finger"]] - corner[st["was"]]) * ease

    # --- a little deep water, tipping, and one wide ring through the frame ---
    if scene != "gone":
        i = st["low"]
        tip = TAU * st["slosh"] / 8
        wet = i[at.y[i] < -0.84 + 0.12 * np.sin(tip) * at.x[i] + 0.06 * np.cos(tip) * at.z[i]]
        rgb[wet] = c["water"] * ((0.26 + 0.16 * ear.rumble) * k["water"] * alive)
        if st["ring"]:
            ring = st["ring"]
            ring[0] += beats
            i = np.flatnonzero(np.abs(st["gaps"][:, ring[1]] - 1.45 * ring[0]) < 0.24)
            rgb[i] = c["ring"] * (float(np.clip(1.2 - ring[0] / 4, 0, 1)) * 0.75 * alive)
            if ring[0] > 3.4:
                st["ring"] = None
    else:
        st["ring"] = None

    # --- the fish ---
    far = int(st["to"] != st["finger"])
    _swim(st, beats * (0.62 + 0.30 * far + 0.5 * st["flare"]) * k["swim"])
    m = st["memory"]
    skin = c["pale"] * (1 - m) + c["copper"] * m
    belly = c["pale"] * (1 - m) + c["gold"] * m
    fin = c["pale"] * 0.6 * (1 - m) + c["veil"] * m
    glow = alive * min(1.0, 0.88 + 0.12 * st["beat"]) * (0.45 + 0.55 * m)

    if scene == "swim":
        here = corner[st["came"]] + (corner[st["to"]] - corner[st["came"]]) * st["along"]
        grow = 1 + 0.25 * st["flare"] + 0.06 * st["beat"]
        spots = _behind(st["trail"] + [here.astype(float)], np.array([b[0] for b in BODY]))
        gaps = st["square"][:, None] - 2 * (xyz @ spots.T) + np.square(spots).sum(axis=1)
        for j in range(len(BODY) - 1, -1, -1):  # the tail first, the nose on top
            back, size, veil = BODY[j]
            size *= grow
            near = np.flatnonzero(gaps[:, j] < size * size)
            off, gap = xyz[near] - spots[j], gaps[near, j]
            if veil:  # it opens and shuts in folds
                fold = np.sin(16 * off.sum(axis=1) + 9 * back - TAU * st["slosh"]) > -0.45
                rgb[near] = fin * (np.where(fold, 1.0, 0.18) * glow * (1.08 - 0.09 * back))[:, None]
            else:
                rgb[near] = np.where((gap > 0.55 * size * size)[:, None], belly, skin) * glow
        eye = gaps[:, 0] if m > 0.4 else None
        if eye is not None:
            rgb[(eye < 0.0196) & (eye > 0.0049)] = 0
            rgb[eye <= 0.0049] = c["finger"] * alive
    elif scene == "huge":  # the bowl magnifies it: scales as big as hands, right across the front
        way = 1 if int(turn) % 6 < 3 else -1
        x = (xyz[:, 0] * way) - (-2.3 + 5.2 * (into - 24) / 8)
        i = np.flatnonzero((xyz[:, 2] > -0.9) & (x < 1.6) & (x > -3.6))
        x, y = x[i], xyz[i, 1] - 0.10 * np.sin(TAU * st["slosh"] / 4)
        body = np.square(x / 1.5) + np.square(y / 1.75) < 1
        scale = (x * 2.6 + 0.5 * (np.floor(y * 2.6) % 2)) % 1 > 0.22
        tail = ~body & (x < -1.0) & (np.abs(y) < 0.35 - 0.75 * (x + 1.0))
        rays = np.sin(9 * y + 3 * np.sin(TAU * st["slosh"] / 2)) > -0.35
        j = np.flatnonzero(body)
        rgb[i[j]] = np.where((y[j] < -0.6)[:, None], belly, skin) * (np.where(scale[j], 1.0, 0.25) * glow)[:, None]
        j = np.flatnonzero(tail & rays)
        rgb[i[j]] = fin * glow
    elif scene == "spin":  # on its tail, the veil flung right round the posts
        st["spin"] += beats * (0.22 + 0.22 * st["beat"])
        q = (2 * (at.around - st["spin"] / 2 + 0.16 * at.y)) % 1.0
        i = np.flatnonzero(q < 0.62)
        q = q[i]
        fold = np.sin(40 * q) > -0.5
        tone = np.where((q < 0.17)[:, None], skin, fin * np.where(fold, 1.0, 0.15)[:, None])
        rgb[i] = np.where((q < 0.05)[:, None], belly, tone) * glow

    # --- the hero: a fingertip on the glass ---
    press = float(np.exp(-st["tapped"] / 0.4))
    gap = np.square(xyz - finger).sum(axis=1)
    i = np.flatnonzero(gap < (0.21 + 0.13 * press) ** 2)
    rgb[i] = c["finger"] * (alive * (0.60 + 0.4 * max(press, h.shine)))
    f.light("tap", c["finger"], 0.3 + 0.7 * press)
    np.clip(rgb, 0, 1, out=rgb)
