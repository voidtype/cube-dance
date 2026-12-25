"""A white bowl, one crack, and a boat on milk. Each note of the strings sends a glint down a hairline
of gold that starts in a single top corner and creeps on a little further every time, for the whole song.
Around it: a rim that wobbles like a spun plate, a small boat with a mast leaving a dark wake in the milk
along the floor, and cobalt flowers painted on the corners by the snare. In the breakdown the china goes
and only the gold hangs there. In the last beats before the chorus the milk drains, the gold runs back up
to its corner and it goes dark. Then the bowl bursts: big white shards with gold sides turn in the dark
while a lamp flies through them, and china it touches turns cobalt. Next the shards settle, mended, and
a turning blade of glaze cuts them instead. A second break is cobalt china that the lamp turns white.
Afterwards the bowl stands level and still, thrown in gold rings.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, slab, turned

API = 1
SONG = {"title": "Porcelain", "artist": "Moby", "bpm": 190.06, "seconds": 242}
SWATCHES = {"china": "#e8f0ff", "milk": "#9db8e8", "gold": "#ff9a14", "cobalt": "#0b35ff", "lamp": "#ff5a2a"}

# The crack: from corner, to corner, and how far along (in edges) it gets there. Bit 2 is up.
CRACK = [(7, 5, 0.0), (5, 4, 1.0), (7, 6, 0.7), (4, 6, 2.0), (5, 1, 1.6), (6, 2, 2.4), (1, 3, 2.7), (2, 0, 3.4)]
LONG = 4.4
SHARDS = 7
TAU = 2 * np.pi


def fracture(cube, at):
    """When the crack reaches each light. It hops between the strips of an edge, so it's jagged.
    Also the same for the whole width of the edge, for the notes."""
    when, wide = np.full(cube.n, 99.0, np.float32), np.full(cube.n, 99.0, np.float32)
    for a, b, start in CRACK:
        idx, p = cube.route(a, b)
        wide[idx] = np.minimum(wide[idx], start + p)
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
    return when, wide


def setup(cube):
    at, rng = Place(cube), cube.rng
    crack, wide = fracture(cube, at)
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
            "crack": crack, "wide": wide, "hush": 0.0, "waited": 0.0, "seeds": seeds, "loop": ((loop + 1) / 8 % 1).astype(np.float32),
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
    # the breath before it breaks. If the deck loops there, the light comes back
    near_it = s.togo < 4 and s.since > 20
    st["waited"] = st["waited"] + beats if near_it else 0.0
    ease("hush", 1.0 if near_it and st["waited"] < 6 else 0.0, 0.5)
    if s.drop:
        st["hush"] = 0.0
    hush = 1 - st["hush"]
    st["tap"] = 1.0 if ear.beat and ear.beats % 2 == 0 else st["tap"] * np.exp(-beats / 1.2)
    st["ripple"] = 0.0 if ear.beat and st["ripple"] > 3 else st["ripple"] + beats
    china = alive * (1 - st["bare"]) * hush
    act = s.opened // 32 if not chorus else 0
    look = act % 4 if not s.drops else 4  # 4 is after the break, mended
    glazed = act // 4 % 2 == 1  # the second time round the plates are blue

    # --- chorus: the bowl comes apart, then every other scene it settles, mended
    mended = s.scene % 2 == 1
    ease("open", (0.25 if mended else 1.0) if chorus else 0.0, 1.2 if s.since < 8 else 6)
    st["tumble"] += beats * 0.035 * (1 if chorus else 0)
    if s.drop:
        st["tumble"], st["open"] = 0.0, 0.45  # already in pieces when it lands
        st["to"] = st["grown"] = LONG
        st["tap"] = 1.0
        st.pop("lit", None)
    if chorus:
        turn = int(s.since // 4)
        show = np.array([1.0 if (i * 3 + turn) % SHARDS < (3 if mended else 4) else 0.0 for i in range(SHARDS)])
        st["lit"] = st.get("lit", show) + (show - st.get("lit", show)) * (1 - np.exp(-beats / 0.8))
        white, side = shards(st, st["open"], 0.25 + st["tumble"], st["lit"])
        hit = np.exp(-max(0.0, s.since - 1) / 2) if s.since < 16 else 0.0
        body = max(hit, 0.42 + 0.33 * st["tap"]) * s.storm * alive
        a = TAU * s.since / 16
        if mended:  # a blade of glaze, turning
            d = slab(turned(st["xyz"], a / 2, 0.9, 0.0), 0.3)
        else:  # the lamp, flying round and up and down
            d = ball(st["xyz"] - np.array([1.15 * np.cos(a), 0.9 * np.sin(2 * a), 1.15 * np.sin(a)], np.float32), 0.85)
        painted = d < 0
        shell = (np.abs(d) < 0.07) & (white < 0.05)
        first, second = ("china", "cobalt") if s.drops % 2 else ("cobalt", "china")
        rgb += (white * body * ~painted)[:, None] * c[first]
        rgb += (white * painted * s.storm * alive)[:, None] * c[second]
        rgb += (shell * s.storm * alive * 0.9)[:, None] * c["lamp"]
        rgb += (side * s.storm * alive * (0.65 + 0.35 * st["wash"]))[:, None] * c["gold"]
    else:
        # --- the rim: a tilted hoop, wobbling like a plate that was spun
        st["wob"] += beats / (16 if look != 3 else 8)
        a = TAU * st["wob"]
        lean = (0.42, 0.7, 0.42, 0.55, 0.0)[look]
        tilt = g.y - lean * (np.cos(a) * g.x + np.sin(a) * g.z) - (0.0 if look == 1 else 0.45 if look == 4 else 0.1)
        plate = c["cobalt"] if glazed else c["china"]
        if look != 2:
            rim = np.abs(tilt) < (0.11 if look != 3 else 0.15)
            if look == 3:  # two plates spinning against each other, coral where they cross
                other = np.abs(g.y + lean * (np.cos(a) * g.x - np.sin(a) * g.z) + 0.1) < 0.15
                both = rim & other
                rgb += (other * ~both * china * 0.9)[:, None] * (c["china"] if glazed else c["cobalt"])
                rgb += (both * china)[:, None] * c["lamp"]
                rim = rim & ~both
            rgb += (rim * china * (0.55 + 0.45 * st["wash"]))[:, None] * plate
        if look in (1, 4):  # the side of the bowl below the rim, in throwing rings
            rings = (tilt < -0.2) & (tilt > -0.95) & (np.sin(tilt * 21) > 0.45)
            rgb += (rings * china * (0.25 + 0.4 * st["tap"]))[:, None] * (c["gold"] if look == 4 else c["milk"])
        # --- milk on the floor with a boat on it
        if look in (0, 2) and s.opened >= 4:
            st["boat"] = (st["boat"] + beats / 32) % 1
            behind = (st["boat"] - st["loop"]) % 1
            near = np.minimum(behind, 1 - behind)
            wake = np.clip((behind - 0.05) / 0.22, 0, 1) * (near > 0.055)
            swell = np.clip(1 - np.abs(near * 8 - st["ripple"] * 1.1) * 2.5, 0, 1)
            milk = st["floor"] * wake * ((0.13 if look == 0 else 0.3) + 0.5 * swell)
            rgb += (milk * china)[:, None] * c["milk"]
            hull = st["floor"] & (near < 0.038)
            mast = (near < 0.05) & (g.y < 0.35) & ~st["floor"]
            rgb += ((hull * 0.95 + mast * 0.6) * alive * hush)[:, None] * c["lamp"]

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
        st["to"] = min(LONG, st["to"] + 0.015)
        if not st["glints"] or st["glints"][-1] > 0.35:
            st["glints"].append(0.0)
    ease("grown", 0.3 if near_it and st["waited"] < 6 else st["to"], 0.8)
    when, grown = st["crack"], st["grown"]
    there = when < grown
    rgb[there] *= 0.15  # dark china either side, so the line stays clean
    line = there * (0.45 + 0.55 * st["wash"]) * (0.25 + 0.75 * hush)
    tip = np.clip(1 - np.abs(when - grown + 0.05) / 0.12, 0, 1) * there
    glint = np.zeros(g.n, np.float32)
    for i, d in enumerate(st["glints"]):
        glint = np.maximum(glint, np.clip(1 - np.abs(when - d) / 0.16, 0, 1) * there)
        glint = np.maximum(glint, (np.abs(st["wide"] - d) < 0.05) * (d < grown))  # a bead, the edge's full width
        st["glints"][i] = d + beats * 0.8
    st["glints"] = [d for d in st["glints"] if d < grown + 0.2]
    rgb += (line * alive)[:, None] * c["gold"]
    rgb += (np.maximum(glint, tip * h.shine) * alive * (0.2 + 0.8 * hush))[:, None] * np.array([1.0, 0.85, 0.55], np.float32)
    np.clip(rgb, 0, 1, out=rgb)
