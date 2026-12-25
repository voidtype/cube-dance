"""A white bowl, one crack, and a boat on milk. Each note of the strings sends a glint down a hairline
of gold that starts in a single top corner and creeps on a little further every time, for the whole song.
Around it: a rim that wobbles like a spun plate, a small boat with a mast leaving a dark wake in the milk
along the floor, and cobalt flowers painted on the corners by the snare. In the breakdown the china goes
and only the gold hangs there. At the chorus the bowl comes apart in slow motion: big white shards with
gold sides turn and drift in the dark, and later settle back together, mended with gold. If it breaks
again there's no china left, only the gold seams.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Porcelain", "artist": "Moby", "bpm": 190.06, "seconds": 242}
SWATCHES = {"china": "#e8f0ff", "milk": "#9db8e8", "gold": "#ff9a14", "cobalt": "#0b35ff", "lamp": "#ff5a2a"}

# The crack: from corner, to corner, and how far along (in edges) it gets there. Bit 2 is up.
CRACK = [(7, 5, 0.0), (5, 4, 1.0), (7, 6, 0.7), (4, 6, 2.0), (5, 1, 1.6), (6, 2, 2.4), (1, 3, 2.7), (2, 0, 3.4)]
LONG = 4.4
SHARDS = 7
TAU = 2 * np.pi


def fracture(cube, at):
    """When the crack reaches each light. It hops between the strips of an edge, so it's jagged."""
    when = np.full(cube.n, 99.0, np.float32)
    for a, b, start in CRACK:
        idx, p = cube.route(a, b)
        bins = (p * 26).astype(int)
        lane = -1
        for k in range(27):
            here = idx[bins == k]
            if len(here):
                lanes = np.unique(at.run[here])
                if lane not in lanes or cube.rng.random() < 0.2:
                    lane = cube.rng.choice(lanes)
                here = here[at.run[here] == lane]
                when[here] = np.minimum(when[here], start + k / 26)
    return when


def setup(cube):
    at, rng = Place(cube), cube.rng
    xyz = cube.xyz.astype(np.float32)
    # shards: cells round seeds that sit out on the frame
    seeds = np.array([[1.1, 1.0, .5], [-1.0, 1.2, .9], [-.9, .7, -1.1], [.8, .3, -1.2],
                      [1.0, -1.1, .9], [-1.2, -.7, .5], [-.3, -1.2, -1.0]], np.float32)
    # the floor as a loop, 0-1 by distance round the square, for the boat
    x, z = xyz[:, 0], xyz[:, 2]
    m = np.maximum(np.abs(x), np.abs(z)) + 1e-6
    u, v = x / m, z / m
    loop = np.where(v >= .999, u, np.where(u >= .999, 2 - v, np.where(v <= -.999, 4 - u, 6 + v)))
    return {"hero": Hero("voice", 300, 1250), "score": Score(fade=False), "at": at, "xyz": xyz,
            "crack": fracture(cube, at), "seeds": seeds, "loop": ((loop + 1) / 8 % 1).astype(np.float32),
            "floor": xyz[:, 1] < -1.0, "turn": rng.uniform(-1, 1, (SHARDS, 3)),
            "grown": 0.5, "to": 0.5, "glints": [], "boat": 0.0, "wob": 0.0, "flowers": [], "spot": 0,
            "open": 0.0, "tumble": 0.0, "bare": 0.0, "wash": 0.0, "tap": 0.0, "gold": 0.0, "ripple": 9.0}


def shards(st, amount, tumble, lit):
    """White inside, gold along each broken side."""
    white, side = np.zeros(len(st["xyz"]), np.float32), np.zeros(len(st["xyz"]), np.float32)
    seeds = st["seeds"]
    half = np.square(seeds).sum(1) / 2
    for i in range(SHARDS):
        if lit[i] < 0.02:
            continue
        w = st["turn"][i] * tumble
        p = turned(st["xyz"], w[0], w[1], w[2], at=seeds[i] * amount * 0.35) if amount > .01 else st["xyz"]
        score = p @ seeds.T - half
        mine = score[:, i].copy()
        score[:, i] = -99
        deep = mine - score.max(axis=1) - 0.22 * amount  # metres or so inside the cell
        white = np.maximum(white, (deep > 0.24) * lit[i])
        side = np.maximum(side, ((deep > 0) & (deep <= 0.24)) * lit[i])
    return white, side


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["glints"].clear(), st["flowers"].clear()
        st.update(grown=0.5, to=0.5, open=0.0, tumble=0.0)
    alive = min(1.0, 4 * f.energy)

    def ease(name, goal, n):
        st[name] += (goal - st[name]) * (1 - np.exp(-beats / n))

    chorus = s.since < 900 and s.storm > 0.45
    calm = s.calm > 6
    ease("bare", 1.0 if calm else 0.0, 3)
    ease("wash", h.level, 1.5)
    st["tap"] = 1.0 if ear.beat else st["tap"] * np.exp(-beats / 1.2)
    st["ripple"] = 0.0 if ear.beat and st["ripple"] > 3 else st["ripple"] + beats
    china = alive * (1 - st["bare"])
    act = s.opened // 32 if not chorus else 0
    look = act % 4

    # --- chorus: the bowl comes apart, then every other scene it settles, mended
    mended = s.scene % 2 == 1
    ease("open", (0.25 if mended else 1.0) if chorus else 0.0, 1.2 if s.since < 8 else 6)
    st["tumble"] += beats * 0.035 * (1 if chorus else 0)
    if s.drop:
        st["tumble"], st["open"] = 0.0, 0.45  # already in pieces when it lands
        st["to"] = LONG
    if chorus:
        turn = int(s.since // 4)
        show = np.array([1.0 if (i * 3 + turn) % SHARDS < (3 if mended else 4) else 0.0 for i in range(SHARDS)])
        st["lit"] = st.get("lit", show) + (show - st.get("lit", show)) * (1 - np.exp(-beats / 0.8))
        white, side = shards(st, st["open"], 0.25 + st["tumble"], st["lit"])
        # A second break is only the mended seams, no china left
        body = (0.34 + 0.4 * st["tap"]) * s.storm * alive * (s.drops < 2)
        rgb += (white * body)[:, None] * c["china"]
        rgb += (side * s.storm * alive * (0.65 + 0.35 * st["wash"]))[:, None] * c["gold"]
    else:
        # --- the rim: a tilted hoop, wobbling like a plate that was spun
        st["wob"] += beats / 16
        a = TAU * st["wob"]
        lean = 0.42 if look != 1 else 0.7
        tilt = g.y - lean * (np.cos(a) * g.x + np.sin(a) * g.z) - (0.1 if look != 1 else 0.0)
        if look in (0, 1, 3):
            rim = np.abs(tilt) < 0.11
            rgb += (rim * china * (0.4 + 0.6 * st["wash"]))[:, None] * c["china"]
        if look == 1:  # the side of the bowl below the rim, in throwing rings
            rings = (tilt < -0.2) & (tilt > -0.95) & (np.sin(tilt * 21) > 0.45)
            rgb += (rings * china * (0.16 + 0.3 * st["tap"]))[:, None] * c["milk"]
        # --- milk on the floor with a boat on it
        if look in (0, 2, 3) and s.opened >= 4:
            st["boat"] = (st["boat"] + beats / 32) % 1
            behind = (st["boat"] - st["loop"]) % 1
            near = np.minimum(behind, 1 - behind)
            wake = np.clip((behind - 0.05) / 0.22, 0, 1) * (near > 0.055)
            swell = np.clip(1 - np.abs(near * 8 - st["ripple"] * 1.1) * 2.5, 0, 1)
            milk = st["floor"] * wake * (0.13 + 0.45 * swell)
            rgb += (milk * china)[:, None] * c["milk"]
            hull = st["floor"] & (near < 0.038)
            mast = (near < 0.05) & (g.y < 0.35) & ~st["floor"]
            rgb += (hull * alive * 0.95 + mast * alive * 0.6)[:, None] * c["lamp"]

    # --- cobalt flowers, painted on one corner per snare
    if ear.snap and not chorus and not calm and (not st["flowers"] or st["flowers"][-1][1] > 1.5):
        st["spot"] = (st["spot"] + 3) % 8
        st["flowers"].append([st["spot"], 0.0])
    for flower in st["flowers"]:
        k, age = flower
        reach = 0.32 * min(1.0, (age + 0.15) / 0.8)
        gap = g.gaps[:, k]
        petals = (gap < reach) & ((gap > reach - 0.12) | (gap < 0.09))
        rgb += (petals * np.exp(-age / 2.2) * china * 1.0)[:, None] * c["cobalt"]
        flower[1] += beats
    st["flowers"] = [q for q in st["flowers"] if q[1] < 7]

    # --- the hero: a glint down the gold crack with each note, and the crack goes on a little
    if h.note:
        st["to"] = min(LONG, st["to"] + 0.045)
        if not st["glints"] or st["glints"][-1] > 0.35:
            st["glints"].append(0.0)
    ease("grown", st["to"], 0.8)
    when, grown = st["crack"], st["grown"]
    there = when < grown
    rgb[there] *= 0.15  # dark china either side, so the line stays clean
    line = there * (0.45 + 0.55 * st["wash"])
    tip = np.clip(1 - np.abs(when - grown + 0.05) / 0.12, 0, 1) * there
    glint = np.zeros(g.n, np.float32)
    for i, d in enumerate(st["glints"]):
        glint = np.maximum(glint, np.clip(1 - np.abs(when - d) / 0.16, 0, 1) * there)
        st["glints"][i] = d + beats * 0.8
    st["glints"] = [d for d in st["glints"] if d < grown + 0.2]
    rgb += (line * alive)[:, None] * c["gold"]
    rgb += (np.maximum(glint, tip * h.shine) * alive)[:, None] * np.array([1.0, 0.85, 0.55], np.float32)
    np.clip(rgb, 0, 1, out=rgb)
