"""A health inspector on something strong. A counter of tidy pastel dots runs along the frame, and a big round
magnifying glass drifts round the front of it. Under the glass the dots balloon into fat jellied sweets of lilac,
peach and aqua, and what it has passed stays swollen for a while. Every note of the tune hops the glass along and
lights up what is under it. When the big tune lands the glass inspects itself: lenses open inside lenses, then two
pass through each other, then four sit on the corners and bob. In the breakdown only what the glass sees is there."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Inspector Norse", "artist": "Todd Terje", "bpm": 119.98, "seconds": 400}
SWATCHES = {"lilac": "#8a48ff", "peach": "#ff6a38", "aqua": "#12dcc0", "glass": "#e8fbff", "lemon": "#fff0a8"}
KNOBS = {"glass": Knob(1.0, 0.6, 1.5), "sweets": Knob(1.0, 0.5, 1.5)}
PADS = {"inspect": Pad("fire", "glass")}
PITCH = 0.26  # metres from one dot to the next


def setup(cube):
    at = Place(cube)
    xyz = np.array(cube.xyz, np.float32)
    axis = np.abs(xyz).argmin(axis=1)
    near = np.where(at.z > 0.85, 1.0, np.where(at.z > -0.85, 0.55, 0.30))
    return {"hero": Hero("lead", 300, 900), "score": Score(), "at": at, "xyz": xyz, "axis": axis,
            "row": np.arange(cube.n), "near": near.astype(np.float32), "fat": np.zeros(cube.n, np.float32),
            "walk": 0.6, "goal": 0.6, "bob": 0.0, "pop": 0.0, "burst": [], "hop": 0, "spin": 0.0, "clap": 0.0}


def rail(q):
    """A place on the front square, q goes once round for 1. The glass's middle rides here."""
    a = 2 * np.pi * q
    x, y = np.cos(a), np.sin(a)
    m = 1.12 / max(abs(x), abs(y)) ** 0.8
    return np.array([x * m, y * m], np.float32)


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st["fat"][:] = 0
        st["burst"].clear()
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive

    # The glass drifts, and hops on for every note
    st["goal"] += way * beats * (0.022 + 0.018 * drive)
    if h.note:
        st["goal"] += way * 0.035
        st["pop"] = 1.0
        st["hop"] += 1
    st["pop"] *= np.exp(-beats / 0.55)
    st["walk"] += (st["goal"] - st["walk"]) * (1 - np.exp(-beats / 0.18))
    st["spin"] += way * beats / 16
    if ear.snap:
        st["clap"] = 1.0
    st["clap"] *= np.exp(-beats / 0.35)
    st["bob"] += (ear.beats % 2 - st["bob"]) * (1 - np.exp(-beats / 0.13))
    bob, pop, thump = st["bob"], st["pop"], ear.thump * drive
    q, big = st["walk"], k["glass"] * f.size
    act = 3 if s.drops else min(3, s.opened // 48)

    # Each lens: middle, radius, how much it magnifies. Later ones look at what the earlier ones show
    main = (rail(q), (0.66 + 0.10 * thump + 0.10 * pop) * big, 2.7)
    if storm > 0.5:
        scene = s.scene % 4
        if scene == 0:
            lift = np.array([0.0, 0.16 * (2 * bob - 1)], np.float32)
            lenses = [(lift, (1.22 + 0.10 * thump) * big, 1.5), (-lift, (0.80 - 0.10 * bob) * big, 1.9),
                      (rail(q) * 0.45, 0.30 * big, 1.7)]
        elif scene == 1:
            lenses = [(rail(st["spin"] * 2), (0.84 + 0.10 * thump) * big, 2.2), (rail(0.5 - st["spin"] * 2), (0.74 + 0.10 * pop) * big, 1.9)]
        elif scene == 2:
            lenses = [(np.array([x, y + 0.18 * (bob if x * y > 0 else 1 - bob)], np.float32),
                       (0.42 + 0.26 * (bob if x * y > 0 else 1 - bob)) * big, 2.5)
                      for x in (-1.15, 1.15) for y in (-1.2, 1.1)]
        else:
            lenses = [(rail(q), (1.15 + 0.12 * thump) * big, 1.8), (rail(q) * 0.9, (0.36 + 0.12 * pop) * big, 1.9)]
    elif act >= 2 and drive > 0.4:  # a colleague comes in from the other side
        lenses = [main, (rail(q + 0.5), (0.48 + 0.10 * bob) * big, 2.2)]
    else:
        lenses = [main]

    see = st["xyz"].copy()
    under = np.zeros(f.cube.n, np.float32)
    rim = np.zeros(f.cube.n, np.float32)
    for mid, r, m in lenses:
        d = np.hypot(see[:, 0] - mid[0], see[:, 1] - mid[1])
        rim = np.maximum(rim, np.clip(1.6 - np.abs(d - r) / 0.032, 0, 1))
        hit = d < r
        see[hit, 0] = mid[0] + (see[hit, 0] - mid[0]) / m
        see[hit, 1] = mid[1] + (see[hit, 1] - mid[1]) / m
        see[hit, 2] /= m
        under += hit
    deep = np.minimum(under, 1)

    # A landing: glasses open one after another from where the inspector stands
    if s.drop or f.pad["inspect"].pressed:
        st["burst"] = [[-float(j), rail(q)] for j in range(4)]
    for b in st["burst"]:
        b[0] += beats
        if b[0] > 0:
            d = np.hypot(st["xyz"][:, 0] - b[1][0], st["xyz"][:, 1] - b[1][1]) - 1.5 * b[0]
            rim = np.maximum(rim, np.clip(1.6 - np.abs(d) / 0.07, 0, 1) * np.clip(2.4 - b[0], 0, 1))
            st["fat"] = np.maximum(st["fat"], (np.abs(d) < 0.15) * 1.0)
    st["burst"] = [b for b in st["burst"] if b[0] < 2.4]

    # What it has inspected stays swollen for a couple of bars
    st["fat"] = np.maximum(st["fat"] * np.float32(np.exp(-beats / 5.0)), deep * 0.9)
    u = see[st["row"], st["axis"]] / PITCH + 20
    n = np.floor(u).astype(int)
    off = np.abs(u - n - 0.5) * PITCH
    kind = (n + st["at"].edge) % 3
    turn = (n + st["at"].edge + ear.beats) % 2  # every other dot jumps on the kick
    size = (0.024 + 0.030 * st["fat"] * drive + 0.034 * thump * turn + 0.022 * ear.rumble * drive
            + 0.012 * deep) * k["sweets"]
    shape = np.clip((size - off) / 0.010 + 0.5, 0, 1)
    core = np.clip(1 - off / size, 0, 1)
    plain = (0.16 + 0.44 * drive) * (1 - 0.35 * h.shine * drive) * st["near"]
    glow = np.where(deep > 0, 0.72 + 0.28 * thump, plain * (0.8 + 0.7 * st["fat"] + 0.5 * thump * turn))
    glow = glow * np.where(deep > 0, 0.35 + 0.65 * st["near"], 1.0)
    jelly = np.stack((c["lilac"], c["peach"], c["aqua"]))[kind]
    lit = shape * glow * alive * (0.55 + 0.45 * core)
    rgb += jelly * lit[:, None]
    # the clap wipes the counter: a clean line along the front top and bottom, between the dots
    counter = (st["at"].z > 0.85) * (np.abs(st["at"].y) > 0.9) * (st["axis"] == 0)
    rgb += c["aqua"] * (counter * (1 - shape) * st["clap"] * drive * 0.55 * alive)[:, None]
    rgb *= s.light

    # The tune: the glass itself, and the sweets under it lit from inside
    tune = (0.35 * h.shine + 0.9 * pop) * alive * s.hero_light
    front = 0.25 + 0.75 * st["near"]
    rgb += c["lemon"] * (deep * shape * core * tune * front)[:, None]
    rgb += c["glass"] * (rim * front * (0.50 + 0.5 * pop + 0.2 * thump) * alive * s.hero_light)[:, None]
    f.light("inspect", c["glass"], 0.3 + 0.7 * pop)
