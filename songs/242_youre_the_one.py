"""One spotlight looks through a crowd for somebody.

The crowd is some forty small teal dots standing on the frame, swaying. The voice works the spotlight:
each phrase swings its hard-edged pool of tungsten light to another face, which stays warm for a while
after it's been looked at. The intro starts with a handful of people and fills up. In the breakdown the
crowd sinks away and the spot closes to a pinhole on one person, the last light left before the drop.

The drop is the finding. Everybody goes dark but one, who burns crimson, and rings of teal close in on
that one spot from all over the cube, landing on the beat. It moves on every eight bars: the search again,
then the One goes for a walk with the spot following, then a bright bobbing crowd with a hole round the
One. From the second drop there are two of them, crimson and mint. Rings leave each for the other, and
where they cross the frame burns white. Then both go walking, and at every drop after that they swap ends.
Before a drop the crowd slips off one by one, and the find lands huge, with its rings already out.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Walkers, inside, skin

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "You're the One", "artist": "Zero T", "bpm": 174.0, "seconds": 291}
SWATCHES = {"crowd": "#0f7f9c", "spot": "#ffc983", "one": "#ff1838", "other": "#2dffb0", "white": "#fff3e4"}
KNOBS = {"crowd": Knob(1.0, 0, 1.6), "spot size": Knob(0.6, 0.3, 1.0)}
PADS = {"look": Pad("fire", "spot"), "alone": Pad("hold", "one")}
PEOPLE = 44


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    # Everybody stands clear of everybody else
    who = [int(cube.rng.integers(cube.n))]
    far = np.linalg.norm(xyz - xyz[who[0]], axis=1)
    for _ in range(PEOPLE - 1):
        who.append(int((far * (0.8 + 0.2 * cube.rng.random(cube.n))).argmax()))
        far = np.minimum(far, np.linalg.norm(xyz - xyz[who[-1]], axis=1))
    home = xyz[who]
    near = np.linalg.norm(xyz[:, None] - home[None], axis=2).argmin(axis=1)
    # People sway along the edge they stand on
    way = np.zeros((PEOPLE, 3), np.float32)
    way[np.arange(PEOPLE), np.abs(home).argmin(axis=1)] = 1
    return {"hero": Hero("voice", 300, 900), "score": Score(), "xyz": xyz,
            "x": xyz[:, 0].copy(), "y": xyz[:, 1].copy(), "z": xyz[:, 2].copy(), "home": home, "near": near,
            "far2": np.square(xyz).sum(axis=1), "rel": (xyz - home[near]) * (0.3 + 0.7 * way[near]),  # as wide as the edge, so they show from afar
            "way": way, "phase": cube.rng.random(PEOPLE), "order": cube.rng.permutation(PEOPLE),
            "warm": np.zeros(PEOPLE), "nod": np.zeros(PEOPLE), "target": 0, "spot": home[0].copy(), "seen": [],
            "size": 0.4, "one": 0, "other": 1, "rings": [], "looked": 99.0, "sway": 0.0, "found": 0.0,
            "walk": Walkers(cube, 2), "trail": [], "pulse": 0.0, "scene": -1, "from": 0, "rng": cube.rng}


def gap(xyz, at):
    """Metres from each light to a point."""
    d = xyz - np.asarray(at, np.float32)
    return np.sqrt(np.einsum("ij,ij->i", d, d))


def close_to(st, at, reach):
    """The few lights within reach of a point, and how far each is."""
    x, y, z = (np.float32(v) for v in at)
    i = np.flatnonzero((np.abs(st["x"] - x) < reach) & (np.abs(st["y"] - y) < reach) & (np.abs(st["z"] - z) < reach))
    return i, gap(st["xyz"][i], at)


def look(st, crowd):
    """Choose someone else: not too near, and not anyone looked at lately."""
    away = np.linalg.norm(st["home"] - st["home"][st["target"]], axis=1)
    ok = (st["order"] < crowd) & (away > 0.9) & (away < 2.9)
    ok[st["seen"]] = False
    if ok.any():
        st["target"] = int(st["rng"].choice(np.flatnonzero(ok)))
        st["seen"] = st["seen"][-5:] + [st["target"]]
        st["looked"] = 0.0


def render(f, rgb):
    st, c, xyz = f.state, f.colour, f.state["xyz"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["rings"].clear(), st["trail"].clear()
        st["warm"][:] = st["nod"][:] = 0
    calm = s.calm > 14  # a gap in the drums isn't a breakdown
    if s.drop:
        st["from"] = 0.0
    tick = s.drop or int(st["from"] + beats) > int(st["from"])  # our own beat, for when the kick rests
    st["from"] += 0.0 if s.drop else beats
    scene = int(st["from"] // 32)
    pair = s.drops >= 2
    if s.drops and not calm:
        mode = (("found", "hunt", "walk", "crowd") if s.drops == 1 else ("pair", "crowd", "walk", "hunt"))[scene % 4]
    else:
        mode = "calm" if calm else "hunt"
    if f.pad["alone"].held:
        mode = "found"
    crowd = min(PEOPLE, 9 + s.opened // 4) if not s.drops else PEOPLE

    # --- who is being looked at
    st["looked"] += beats
    fresh = s.drop or (scene, mode) != st["scene"]
    st["scene"] = (scene, mode)
    if fresh and mode in ("found", "pair", "crowd"):
        # The One stands on a post, where every side of the floor can see them
        close = np.linalg.norm(st["home"] - st["home"][st["target"]], axis=1) + 9 * (st["way"][:, 1] < 0.5)
        st["one"] = int(close.argmin())
        there = np.linalg.norm(st["home"] - st["home"][st["one"]], axis=1)
        st["other"] = int((there * (st["way"][:, 1] > 0.5)).argmax())
        if s.drops > 2 and s.drops % 2:
            st["one"], st["other"] = st["other"], st["one"]
        st["rings"] = [2.0, 1.0] if s.since < 1 else []  # a drop lands with the rings already on their way
    if fresh and mode == "walk":
        st["trail"].clear()
    st["found"] = 1.0 if s.drop else st["found"] * np.exp(-beats / 1.5)
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * np.exp(-beats / 0.45)
    wait = 6 if mode == "calm" else 0.9
    if f.pad["look"].pressed or mode in ("hunt", "calm") and h.note and st["looked"] > wait and s.togo > 6:
        look(st, crowd)
    elif mode == "hunt" and ear.beat and st["looked"] > 7.5:
        look(st, crowd)

    # --- the crowd
    st["sway"] += beats
    st["warm"] *= np.exp(-beats / 5)
    st["nod"] *= np.exp(-beats / 0.6)
    if ear.snap or ear.beat:
        st["nod"][st["order"] % 2 == ear.beats % 2] = 1.0
    slow = np.sin(2 * np.pi * (st["sway"] / (16 if calm else 8) + st["phase"]))
    off = st["way"] * (0.10 * slow + 0.07 * st["nod"] * s.drive)[:, None]
    near = st["near"]
    body = gap(st["rel"], off[near])
    if s.drops and not calm:
        crowd = PEOPLE * np.clip((s.togo - 1) / 15, 0, 1)  # they slip off one by one before a drop
    here = np.clip(crowd - st["order"], 0, 1)
    glow = {"found": 0.0, "pair": 0.0, "walk": 0.45, "crowd": 0.95, "hunt": 0.7, "calm": 0.5}[mode]
    each = here * (glow * (0.55 + 0.45 * st["nod"] * s.drive) + 0.12 * (glow > 0) * ear.air)
    if calm:
        each = each * (0.5 + 0.5 * slow)
    size = (0.10 if calm else 0.12) + 0.05 * (mode == "crowd") * (1 + st["nod"])
    dot = inside(body - size[near] * f.size, 0.015)
    rgb += c["crowd"] * (dot * (each * (1 - np.minimum(1, st["warm"])))[near] * f.knob["crowd"] * alive)[:, None]
    rgb += c["spot"] * (dot * (here * st["warm"] * 0.55 * (glow > 0))[near] * alive)[:, None]

    # --- the found one, and rings that close in on it
    at = st["home"][st["one"]] + off[st["one"]]
    two = st["home"][st["other"]] + off[st["other"]]
    if mode == "walk":
        st["walk"].move(beats * np.array([0.5, 0.375]))
        at, two = st["walk"].at
        if tick:
            st["trail"] = st["trail"][-5:] + [[at.copy(), two.copy(), 0.0]]
        for mark in st["trail"]:  # a footprint a beat
            mark[2] += beats
            left = max(0.0, 1 - mark[2] / 6)
            for where, colour in ((mark[0], c["one"]), (mark[1], c["other"]))[:1 + pair]:
                i, d = close_to(st, where, 0.4)
                rgb[i] += colour * (skin(d - 0.3, 0.07) * left)[:, None]
    if mode in ("found", "pair") and tick and not calm:
        st["rings"] = st["rings"][-3:] + [0.0]
    st["rings"] = [r + beats for r in st["rings"] if r + beats < (3 if mode == "found" else 4)]
    if mode in ("found", "pair") and st["rings"]:
        d1, d2 = gap(xyz, at), gap(xyz, two)
        a, b = np.zeros_like(d1), np.zeros_like(d1)
        for r in st["rings"]:
            if mode == "found":  # three beats from the far corner to the One
                a = np.maximum(a, inside(np.abs(d1 - 1.35 * (3 - r)) - 0.10 - 0.03 * (3 - r)) * (0.45 + 0.25 * r))
            else:
                a = np.maximum(a, inside(np.abs(d1 - 1.0 * r) - 0.13) * (1 - r / 5))
                b = np.maximum(b, inside(np.abs(d2 - 1.0 * r) - 0.13) * (1 - r / 5))
        if mode == "found":
            rgb += c["crowd"] * ((1.15 + 0.7 * st["found"]) * a)[:, None]
        else:
            both = np.minimum(a, b)
            loud = 1 + st["found"]
            rgb += c["one"] * (0.6 * loud * (a - both))[:, None] + c["other"] * (0.45 * loud * (b - both))[:, None]
            rgb += c["white"] * (1.6 * both)[:, None]

    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- the spotlight, last so it's on top
    goal = st["home"][st["target"]] if mode in ("hunt", "calm") else at
    st["spot"] += (goal - st["spot"]) * (1 - np.exp(-beats / (1.6 if calm else 0.22)))
    wide = f.knob["spot size"] * f.size
    closing = np.clip(s.calm / 48, 0, 1) if calm else 0.0
    if s.togo < 8 and calm:
        closing = 1.0
    goal = wide * (1 - 0.62 * closing) * (0.85 + 0.3 * h.level)
    if mode in ("found", "pair", "walk"):
        goal = 0.40 + 0.14 * st["pulse"]
    if mode == "crowd":
        goal = 0.55 + 0.1 * st["pulse"]
    st["size"] += (goal - st["size"]) * (1 - np.exp(-beats / 0.15))
    show = s.hero_light * alive
    if mode in ("hunt", "calm"):
        # It's a cone from the middle of the cube, so a swing cuts across whatever is on the way
        aim = st["spot"] / max(0.3, float(np.linalg.norm(st["spot"])))
        along = xyz @ aim
        ray = np.sqrt(np.maximum(0, st["far2"] - along**2))
        pool = np.where(along > 0, ray - st["size"] * along / 1.8, 9.0)
        lit = inside(pool)
        power = 0.55 + 0.45 * h.level
        rgb *= (1 - lit)[:, None]
        rgb += c["spot"] * ((lit * power + 0.5 * skin(pool, 0.04)) * show)[:, None]
        # the face in the light
        face = inside(gap(xyz, st["home"][st["target"]] + off[st["target"]]) - 0.13) * lit
        rgb += c["white"] * (face * (0.5 + 0.7 * h.level) * show)[:, None]
        if st["looked"] > 0.3:
            st["warm"][st["target"]] = 1.0
    else:
        def person(where, colour, r):
            i, d = close_to(st, where, r + 0.4)
            body, out = inside(d - r), rgb[i]
            if mode == "crowd":  # nobody stands within a step of the One
                out *= np.clip((d - r - 0.35) / 0.03, 0, 1)[:, None]
            out *= (1 - body)[:, None]
            out += colour * (body * (0.95 + 0.3 * h.level) * show)[:, None]
            out += c["white"] * (inside(d - 0.17 - 0.08 * h.level) * (0.3 + 0.6 * h.level) * show)[:, None]
            out += c["spot"] * (skin(d - r - 0.12, 0.05) * (0.5 + 0.5 * st["pulse"]) * show)[:, None]
            rgb[i] = out
        person(at, c["one"], 0.55 + 0.16 * st["pulse"] + 0.9 * st["found"])
        if pair:
            person(two, c["other"], 0.50 + 0.14 * st["pulse"] + 0.8 * st["found"])
    f.light("look", c["spot"], 0.3 + 0.7 * h.level)
