"""A giant too big to see is stomping on the cube, and all you get is boots, cracks and dust.

A hazard-yellow boot (a sole, a toe along the floor and a shaft up the post) falls down a post and lands on
the beat. A hard concrete ring runs out from it across the floor, and each time it passes the foot of a post,
dust is thrown up that post and falls back under gravity. Every sung syllable pulls a red bootlace along one more
edge, knotted in the crossed lacing of the corners.
Intro: one foot in the dark, then two, then it turns. Breakdown: the boot hangs overhead, slowly turning, while
the dust sinks and the laces are tied. First drop: both feet at once, a striped tread print and dust to the
ceiling. Then a march, a whole sole rolling heel to toe, two bare legs, and a steel toecap that crashes through.
Second drop: a second giant answers upside down, stomping on the ceiling, so its dust falls. Third: both feet hit the ceiling, and the dust pours down.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, inside, skin, turned

API = 1
SONG = {"title": "Stomp Your Feet - 1991 Remix", "artist": "Hannah Laing/Marlon Hoffstadt/Caroline Roxy/1991",
        "bpm": 174, "seconds": 209}
SWATCHES = {"hazard": "#ffb400", "concrete": "#a9b8c8", "dust": "#c4612a", "lace": "#ff1038", "night": "#152a5c"}
KNOBS = {"weight": Knob(1.0, 0.4, 1.5), "dust": Knob(1.0, 0.0, 1.6)}
PADS = {"stomp": Pad("fire", "hazard"), "jump": Pad("fire", "lace")}

FEET = (0, 5, 1, 4)              # floor corners, each across from the last or beside it
THREAD = (2, 3, 1, 5, 7, 6, 4, 0)  # a way round all eight corners along eight edges
SPEED = 0.95                     # edges a ring covers in a beat
BINS = 72


def setup(cube):
    at = Place(cube)
    flat = cube.xyz01[:, [0, 2]]
    foot = np.array([[k >> 2 & 1, k & 1] for k in FEET], np.float32)
    off = np.abs(flat[:, None] - foot[None])          # lights, feet, (x, z)
    away = np.hypot(off[..., 0], off[..., 1]).T.astype(np.float32)
    column = off.max(axis=2).T < 0.13                 # the post over each foot, with its corner pieces
    toe = ((off[..., 1] < 0.10) & (off[..., 0] < 0.40)).T
    posts = np.flatnonzero(column.any(axis=0))
    return {
        "hero": Hero("voice", 330, 1100), "score": Score(), "at": at, "away": away, "column": column, "toe": toe,
        "posts": posts, "which": column.argmax(axis=0)[posts],
        "bin": np.clip((at.up[posts] * BINS).astype(int), 0, BINS - 1),
        "far": np.hypot(*(foot[:, None] - foot[None]).transpose(2, 0, 1)),
        "kickup": cube.rng.random((4, 20)).astype(np.float32), "stomps": [], "laces": [], "step": 0, "tie": 0,
        "turn": 0.0, "print": 9.0, "motes": 0.0, "hang": 0.0, "diagonal": np.asarray(cube.diagonals),
    }


def stomp(st, foot, weight=1.0, roof=False):
    st["stomps"] = st["stomps"][-9:] + [[0.0, foot, weight, roof]]


def boot(st, foot, high, roof=False):
    """Sole, and the rest, of a boot held this far off the ground (1 is an edge)."""
    y = (1 - st["at"].up if roof else st["at"].up) - high
    shaft = st["column"][foot] & (y > -0.01) & (y < 0.36)
    toe = st["toe"][foot] & (y > -0.01) & (y < 0.13)
    return (shaft | toe) & (y < 0.055), shaft | toe


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, big = s.ear, f.knob["weight"]
    if f.discontinuity:
        st["stomps"], st["laces"], st["print"] = [], [], 9.0
    beats = f.dt / s.span
    phase = float(f.audio.beat) % 1.0
    storm, scene = s.storm > 0.5, s.scene % 4
    act = min(3, s.opened // 32) if not s.drops else 3
    walking = s.drive > 0.4 and f.energy > 0.05
    twins = s.drops >= 2
    way = -1 if f.reverse else 1

    # --- which foot is next, and whether it lands on this beat ---------------------------
    def plan(n):
        """(feet, on the roof, every how many beats) for the n-th beat."""
        if storm:
            if scene == 1 or scene == 3:
                return (), False, 4
            roof = twins and n % 2 == 1
            return (FEET.index((0, 5, 1, 4)[n % 4]),), roof, 1
        if act == 0:
            return ((0,) if n % 2 == 0 else ()), False, 1
        if act == 1:
            return ((0, 2)[n % 2],), False, 1
        return (((0, 2), (2, 1), (1, 3), (3, 0))[n // 8 % 4][n % 2],), False, 1

    for one in st["stomps"]:
        one[0] += beats
    st["stomps"] = [one for one in st["stomps"] if one[0] < 4.5]
    st["print"] += beats
    if s.drop or f.pad["jump"].pressed:
        st["print"], st["stomps"], st["step"] = 0.0, [], 0
        for foot in range(4):
            stomp(st, foot, 1.9, twins and (s.drops > 2 or foot % 2 == 1))
    elif ear.beat and walking and s.since > 3.5:
        st["step"] += 1
        for foot in plan(st["step"])[0]:
            stomp(st, foot, 1.25 if storm else 0.9, plan(st["step"])[1])
        if storm and scene == 1 and st["step"] % 4 == 0 or storm and scene == 3 and st["step"] % 4 == 0:
            for foot in (0, 2, 1, 3):
                stomp(st, foot, 0.9, twins and scene == 3)
    if f.pad["stomp"].pressed:
        stomp(st, int(f.cube.rng.integers(4)), 1.5)

    # --- the boot: falling through the last part of a beat, then planted -----------------
    planted = 0.0
    if walking and not (storm and scene in (1, 3)) and s.since > 3.5:
        nxt, roof, _ = plan(st["step"] + 1)
        fall = np.clip((phase - 0.35) / 0.65, 0, 1)
        for foot in nxt if fall > 0 else ():
            sole, whole = boot(st, foot, 0.72 * (1 - fall**2), roof)
            rgb[whole] += c["hazard"] * (0.30 * big)
            rgb[sole] += c["hazard"] * (0.8 * big)
    for age, foot, weight, roof in st["stomps"]:
        if age < 0.85 or weight > 1.5 and age < 2.5:
            sole, whole = boot(st, foot, 0.0, roof)
            glow = big * (1.0 if age < 0.5 else 0.55)
            rgb[whole] += c["hazard"] * (0.75 * glow)
            rgb[sole] += c["concrete"] * (0.8 * glow)

    # --- concrete rings on the ground, and the dust they throw up the posts --------------
    low = at.up < 0.13
    high = at.up > 0.87
    cloud = np.zeros((4, BINS), np.float32)
    for age, foot, weight, roof in st["stomps"]:
        gap = st["away"][foot] - age * SPEED
        ring = np.clip(1.6 - np.abs(gap) / (0.055 * weight), 0, 1) * (high if roof else low)
        rgb += c["concrete"] * (ring * (1.15 * np.exp(-age / 1.5) * big))[:, None]
        for post in range(4):
            gone = age - st["far"][foot, post] / SPEED
            if gone <= 0:
                continue
            up = weight * np.exp(-0.7 * st["far"][foot, post])
            speed = (0.25 + 0.95 * st["kickup"][post]) * up
            rise = 0.06 + speed * 1.35 * gone - 0.42 * gone**2
            alive = rise > 0.03
            spot = np.clip((rise[alive] * BINS).astype(int), 0, BINS - 1)
            cloud[post, BINS - 1 - spot if roof else spot] += np.exp(-gone / (1.3 if weight > 1.5 else 1.8)) * (gone < 3)
    cloud = np.minimum(cloud, 1.0)
    cloud[:, 1:] = np.maximum(cloud[:, 1:], 0.8 * cloud[:, :-1])
    rgb[st["posts"]] += c["dust"] * (cloud[st["which"], st["bin"]] * 1.25 * f.knob["dust"])[:, None]

    # --- the landing of a drop: the print of a tread, wiped outward -----------------------
    if st["print"] < 4:
        p = st["print"]
        along = np.where(np.abs(at.x) > np.abs(at.z), at.z, at.x)
        tread = ((np.abs(along) * 5 - p * 0.8) % 1.0 < 0.5) & (np.abs(along) > p / 4)
        where = at.up < 0.05
        if twins:
            where = where | (at.up > 0.95)
        rgb[tread & where] += c["hazard"] * 1.1

    # --- what else the giant does in a chorus -----------------------------------------------
    xyz = f.cube.xyz
    n = st["step"]
    bar = (n % 4 + phase) / 4
    if storm and s.since > 3.5:
        if scene == 1:  # a sole as big as the floor, hinged at the heel, slams flat every bar
            lift = np.sin(np.pi * bar**0.7) * 1.05 if bar < 1 else 0
            side = n // 4 % 4
            run = ((at.x, at.z, -at.x, -at.z)[side] + 1) / 2   # 0 at the heel
            sheet = at.up * np.cos(lift) - run * np.sin(lift)
            if twins:
                sheet = np.where(at.up > 0.5, (1 - at.up) * np.cos(lift) - (1 - run) * np.sin(lift), sheet)
            hit = np.abs(sheet - 0.03) < 0.045
            rgb[hit] += c["hazard"] * big
            below = (sheet < -0.02) & ((at.up * 14 % 1.0) < 0.28)
            rgb[below] += c["night"] * 0.9
        elif scene == 2:  # bare legs: two posts, each lit from the ankle up, taking turns
            for foot in range(2):
                pair = (foot, foot + 2)[n // 16 % 2]
                raised = 0.55 * np.sin(np.pi * phase) if n % 2 == foot else 0.0
                leg = st["column"][pair] & (at.up > raised + 0.38) & (at.up * 9 % 1.0 < 0.72)
                rgb[leg] += c["concrete"] * (0.65 * big)
        elif scene == 3:  # a steel toecap crashes down through the cube, once a bar
            drop = bar**2.2
            height = 1.75 - 2.9 * drop
            solid = turned(xyz, st["turn"] * 0.5, 0.35 * (1 - drop), 0.3 * (1 - drop), (0, height, 0))
            d = box(solid, 1.55, 0.42, 1.55)
            rgb += c["concrete"] * (skin(d, 0.07) * 1.2 * big)[:, None]
            rgb += c["hazard"] * (inside(d) * (np.abs(at.x + at.z + at.up) * 3 % 1.0 < 0.42) * 0.75)[:, None]
    st["turn"] += way * beats * 0.07

    # --- the breakdown: one boot hangs in the air, and the dust comes down --------------------
    float_ = np.clip(s.calm / 4, 0, 1) * (1 - storm)
    st["hang"] += (float_ - st["hang"]) * (1 - np.exp(-beats / 3))
    if st["hang"] > 0.02:
        near = np.clip(1 - s.togo / 32, 0, 1) if s.togo < 90 else 0.0
        solid = turned(xyz, st["turn"] * 1.4, 0.30 * np.sin(st["turn"] * 2.2), 0.42 + 0.1 * np.sin(st["turn"]),
                       (0, 0.35 + 0.75 * near + 0.12 * np.sin(st["turn"] * 3), 0))
        d = box(solid, 1.5, 0.30, 1.5)
        rgb += c["hazard"] * (inside(d) * 0.55 * st["hang"])[:, None]
        rgb += c["concrete"] * (skin(d, 0.05) * 0.5 * st["hang"])[:, None]
        st["motes"] += way * beats * 0.035
        mote = (at.up + st["motes"] * (0.6 + at.lane) + 7 * at.lane) * 5 % 1.0
        rgb += c["dust"] * ((mote < 0.09) * (at.lane < 0.6) * at.post * 0.7 * st["hang"])[:, None]

    rgb *= s.light * (1 - 0.3 * h.shine)

    # --- the voice pulls the lace along one more edge, and ties it off at the corner -------------
    if h.note and (not st["laces"] or st["laces"][-1][0] > 0.9):
        st["tie"] += way
        st["laces"] = st["laces"][-1:] + [[0.0, st["tie"] % 8]]
    f.light("stomp", c["hazard"], 0.25 + 0.75 * ear.thump)
    for lace in st["laces"]:
        newest = lace is st["laces"][-1]
        lace[0] += beats * (0.5 if newest and h.on and lace[0] > 0.6 else 1.0)
        glow = np.exp(-max(0.0, lace[0] - 0.6) / (0.7 if newest else 0.3)) * s.hero_light
        if glow < 0.04:
            continue
        for a, b in ((THREAD[lace[1]], THREAD[(lace[1] + 1) % 8]),):
            idx, along = f.cube.route(a, b)
            head = lace[0] / 0.4
            drawn = (along < head) & ((along * 6 + 0.5 * (at.run[idx] % 2)) % 1.0 < 0.55)
            rgb[idx[drawn]] = rgb[idx[drawn]] * (1 - glow) + c["lace"] * (1.15 * glow)
            tip = np.abs(along - head) < 0.06
            rgb[idx[tip]] += c["concrete"] * glow
            if head > 1:
                knot = f.cube.corner[b]
                knot = knot[st["diagonal"][knot]]
                rgb[knot] += (c["lace"] + 0.35 * c["concrete"]) * glow
