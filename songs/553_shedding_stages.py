"""A rocket shedding its stages.

The cube's posts are the hull: a silver column in three stages, standing on orange thrust that the bass drives.
The silver of the bottom stage drains as it burns. Then it lets go, tumbles away as a slanting slab and goes dark,
and the next one lights higher up, with a longer flame hanging under it.

The drop throws off everything that's left. Only the little capsule on the top front beam still flies, and it
fires by itself: slugs of mauve flame punch down the empty front posts and splash in along the floor. Later it
slides about, leaning on one jet, and the flame winds round the frame. The second drop has two capsules, which
come in from the sides, dock, and fire in turn. A breakdown is the capsule coasting past a spent stage.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, box, turned

API = 1
SONG = {"title": "Rocket Soul", "artist": "Plump DJs", "bpm": 134.0, "seconds": 408}
SWATCHES = {"silver": "#c3d2e2", "thrust": "#ff6a08", "ember": "#8c1c00", "mauve": "#b44cff", "core": "#ffd9f6"}
SILVER, THRUST, EMBER, MAUVE, CORE = range(5)
BURN = 24  # beats of fuel in a stage


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    column = (np.abs(x) > 1.0) & (np.abs(z) > 1.0)
    top, bottom = ~column & (y > 1.0), ~column & (y < -1.0)
    middle = np.minimum(np.abs(x), np.abs(z))  # how far along its beam a light is from the middle
    up = (y + 1.35) / 2.7
    seam = np.minimum(np.abs(up - 1 / 3), np.abs(up - 2 / 3)) * 2.7
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "p": p, "x": x, "up": up,
            "column": column.astype(np.float32), "bottom": bottom.astype(np.float32), "top": top,
            "way": np.where(bottom, 1.35 - middle, 0).astype(np.float32),  # in from the posts, along the floor
            "seam": np.where(seam < 0.045, 0.0, 1.0).astype(np.float32), "flange": (column & (seam >= 0.045) & (seam < 0.10)),
            "near": np.where(z > 0, 1.0, 0.26).astype(np.float32), "nose": top & (z > 1.0), "back": z < 0,
            "right": x > 0, "cap": [(column & (up > 0.88) & (z > 0) & (x * k > 0)) for k in (-1, 1)],
            "stage": 0, "fuel": 1.0, "rise": 0.0, "coast": 0.0, "junk": [], "clock": 0.0, "slugs": [], "shots": 0,
            "puff": np.zeros(2), "side": 0, "slide": 0.0, "float": 0.0, "slam": 0.0, "flame": 0.0}


def _let_go(s, stage, kick):
    """A spent stage: its age in beats, the height it left from, and which way it turns."""
    s["junk"] = s["junk"][-2:] + [[0.0, (stage + 0.5) * 0.9 - 1.35, kick]]


def render(f, rgb):
    st, h = f.state, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    up, near, column = st["up"], st["near"], st["column"]
    if f.discontinuity:
        st.update(stage=0, fuel=1.0, rise=0.0, coast=0.0, junk=[], slugs=[], slam=0.0)
    alive, drive, storm = float(min(1.0, 3 * f.energy)), float(s.drive), float(s.storm)
    level, thump = float(h.level), float(ear.thump)
    flying = bool(s.drops and storm > 0.72 and drive > 0.4)  # the capsule on its own
    adrift = drive < 0.45 and s.calm > 3
    st["clock"] += beats
    st["slam"] *= float(np.exp(-beats / 1.5))
    st["puff"] *= float(np.exp(-beats / 0.5))
    st["flame"] += (level - st["flame"]) * (1 - float(np.exp(-beats / 0.25)))
    ink = np.zeros((5, len(up)), np.float32)

    if s.drop:
        for stage in range(min(st["stage"], 2), 3):
            _let_go(st, stage, 1 if stage % 2 else -1)
        st.update(stage=3, slugs=[], shots=0, slide=0.0, slam=1.0)

    # --- the rocket ---------------------------------------------------------------------
    if not flying and not adrift:
        if st["stage"] > 2:  # nothing left but the capsule. Another rocket stands up under it.
            st["coast"] += beats
            if st["coast"] > 8:
                st.update(stage=0, fuel=1.0, rise=0.0, coast=0.0)
        else:
            st["rise"] = min(1.05, st["rise"] + beats / 10)
            st["fuel"] -= beats * (0.4 + 0.6 * drive) / BURN
            if st["fuel"] <= 0:
                _let_go(st, st["stage"], 1 if st["stage"] % 2 else -1)
                st.update(stage=st["stage"] + 1, fuel=1.0, slam=0.6)
    stage = st["stage"]
    if stage < 3 and not flying:
        foot = max(stage / 3, 0.10)
        here = (up - stage / 3) * 3  # 0 to 1 up the stage that's burning
        built = up < st["rise"]
        burning = (here < 1) & (up > foot)
        full = np.where(here < st["fuel"], 0.62 + 0.25 * thump * drive, 0.0)
        hull = np.where(burning, full, np.where(here >= 1, 0.26, 0.0)) * built
        dim = 0.35 if adrift else 1.0
        ink[SILVER] += hull * column * near * st["seam"] * (alive * dim)
        ink[SILVER] += st["flange"] * built * (up > foot) * near * (0.75 * alive * dim)
        ink[EMBER] += burning * (here >= st["fuel"]) * column * near * (0.5 * alive * dim)
        # what it stands on: the lower the hull has burnt, the longer the flame
        down = np.where(st["bottom"] > 0, foot * 2.7 + st["way"], (foot - up) * 2.7)
        long = (0.45 + 0.55 * stage + 1.5 * st["flame"]) * (0.3 if adrift else 0.4 + 0.6 * drive) * min(1.0, st["rise"] * 2)
        lit = (down > 0) * (down < long) * (column + st["bottom"]) * near
        diamond = np.where((down * 1.7 - st["clock"] * 1.5) % 1.0 < 0.55, 1.0, 0.30)
        hot = np.clip(1 - down / (0.35 * long + 0.05), 0, 1)
        power = alive * (0.55 + 0.35 * thump)
        ink[THRUST] += lit * diamond * (1 - 0.5 * hot) * power
        ink[CORE] += lit * hot * diamond * (0.8 * power)

    # --- spent stages, tumbling away ------------------------------------------------------
    if adrift:
        st["float"] += beats
    kept = []
    for one in st["junk"]:
        one[0] += beats
        age, high, turn = one
        if age > 9:
            continue
        kept.append(one)
        q = turned(st["p"], roll=turn * 0.16 * age, pitch=0.11 * age, at=(turn * 0.10 * age, high - 0.045 * age**1.6, 0.05 * age))
        slab = box(q, 1.42, 0.36, 1.42) < 0
        glow = (1 - age / 9) ** 1.3 * alive * (0.6 if flying else 1.0)  # out of the flame's way
        ink[SILVER] += slab * near * (0.75 * glow * glow)
        ink[EMBER] += slab * near * (0.8 * glow)
    st["junk"] = kept
    if adrift:  # one of them hangs there, turning over
        w = st["float"]
        q = turned(st["p"], roll=0.55 * np.sin(0.07 * w) + 0.045 * w, pitch=0.3, at=(0, 0.35 * np.sin(0.05 * w) - 0.1, 0))
        ink[SILVER] += (np.abs(q[:, 1]) < 0.17) * near * (0.42 * alive * (0.6 + 0.4 * level))

    # --- the capsule firing by itself --------------------------------------------------------
    two = s.drops >= 2 and flying
    scene = s.scene % 3 if flying else 0
    if flying:
        st["slide"] += beats
        if s.drop or ear.beat:
            st["shots"] += 1
            only = 0  # both posts
            if two and scene == 0 or scene == 1:
                only = 1 if st["shots"] % 2 else -1
            st["slugs"] = st["slugs"][-4:] + [[0.35 if s.drop else 0.0, only, 1.0 if s.since < 1 else 0.85]]
    x, right = st["x"], st["right"]
    fire = np.zeros(len(up), np.float32)
    white = np.zeros(len(up), np.float32)
    lag = 0.0
    if scene == 2:  # the flame winds round the frame, a post at a time
        lag = st["at"].quarter * 0.42
    fall = np.where(st["bottom"] > 0, 2.7 + st["way"], (1 - up) * 2.7)
    left = []
    for slug in st["slugs"]:
        slug[0] += beats
        age, only, much = slug
        if age > 4.2:
            continue
        left.append(slug)
        head = 1.75 * (age - lag)  # metres down from the nozzle
        behind = head - fall
        body = (behind > 0) * (behind < 1.05) * much
        tip = (behind > 0) * (behind < 0.20) * much
        if only:
            side = np.where(right == (only > 0), 1.0, 0.0)
            body, tip = body * side, tip * side
        fire, white = np.maximum(fire, body), np.maximum(white, tip)
    st["slugs"] = left
    if left:
        where = (column + st["bottom"]) * np.where(st["back"], 0.9 if scene == 2 else 0.30, 1.0)
        ink[MAUVE] += fire * where * (0.95 * alive)
        ink[CORE] += white * where * alive
    if flying:  # the bass keeps a short flame burning at the nozzles
        pilot = (fall < 0.30 + 1.0 * st["flame"]) * column * ~st["back"]
        ink[MAUVE] += pilot * (0.45 * alive)

    rgb += ink.T @ np.stack([f.colour[k] for k in SWATCHES])
    rgb *= float(s.light)

    # --- the capsule, always there at the front, last so it stays on top -------------------------
    shine = np.zeros(len(up), np.float32)
    if flying and two:
        apart = 0.95 * max(0.0, 1 - st["slide"] / 6) + 0.27  # they come in from the sides and dock
        places, half = (-apart, apart), 0.24
    elif flying and scene == 1:
        places, half = (0.75 * np.sin(np.pi * st["slide"] / 8),), 0.34
    elif adrift or stage > 2:
        places, half = (0.7 * np.sin(0.10 * st["clock"]),), 0.30
    else:
        places, half = (0.0,), 0.30
    if ear.snap:  # little jets at the shoulders keep it straight
        st["side"] ^= 1
        st["puff"][st["side"]] = 1.0
    for place in places:
        gap = np.abs(x - place)
        shine = np.maximum(shine, st["nose"] * (gap < half) * (gap > 0.055))
    bright = alive * float(s.hero_light) * (0.95 if flying else 0.45 + 0.35 * level)
    rgb += f.colour["silver"] * (shine * bright)[:, None]
    for k, mask in enumerate(st["cap"]):
        rgb[mask] += f.colour["core"] * float(st["puff"][k] * 0.7 * alive * s.hero_light)
    if st["slam"] > 0.03 and flying:
        rgb[st["nose"]] += f.colour["core"] * float(st["slam"] * alive)
