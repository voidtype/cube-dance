"""Strawberry runners, and a punnet tipped over.

Quiet parts: one thin green shoot arches out of a corner, hangs in the air, touches down on the next corner
and roots there with a flash of leaves, then sends out the next. Behind it a pale blossom opens on each edge
it crossed and swells into a small red cone pricked with gold. The voice picks the fruit: each note lights
one berry. The oldest growth dies away, so there is only ever one runner's worth.
Drop: the punnet tips. The whole top ring is berries, they come loose and pour down all four posts for a bar,
roll along the floor into one corner and land there in a white-gold flash. Three shoots burst out of the heap and
run right round the frame, leaving fat ripe berries lit behind them. Every eight bars the punnet tips again
into another corner. The second drop is upside down: they fall upwards and land in a corner of the roof.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Wild Strawberries", "artist": "PNAU", "bpm": 119.99, "seconds": 235}
SWATCHES = {"shoot": "#2fe03a", "leaf": "#0c9a3c", "berry": "#ff0a24", "seed": "#ffd98a", "blossom": "#ffeedd"}

ROUND = (0, 1, 3, 2, 6, 7, 5, 4)  # once through all eight corners and home again, an edge at a time
HEAPS = ((5, 0, 1, 4), (7, 2, 3, 6))  # where the punnet tips: floor corners, then top ones


def gauge(gap):
    """The size a hanging cone needs to reach each light, from the offsets to its middle."""
    across = np.hypot(gap[:, 0], gap[:, 2])
    return np.maximum(gap[:, 1] / 0.35, (1.5 * across - 0.7 * gap[:, 1]) / 0.55)


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    corner = np.array(cube.corner_xyz, np.float32)
    radius = np.sqrt(np.square(xyz).sum(1))
    # A shoot is thin: only the three outermost strips of an edge
    thin = np.zeros(cube.n, bool)
    for path in cube.paths:
        mine = np.zeros(cube.n, bool)
        mine[path] = True
        strips = [r for r in cube.runs if mine[r].all()]
        for r in sorted(strips, key=lambda r: -radius[r].mean())[:3]:
            thin[r] = True
    pairs = [(a, a | bit) for a in range(8) for bit in (1, 2, 4) if not a & bit]
    middles, near = [], []
    for a, b in pairs:
        at = (corner[a] + corner[b]) / 2
        size = gauge(xyz - at)
        on = np.flatnonzero(size < 2.7)
        middles.append(at)
        near.append((on, size[on]))
    return {"hero": Hero("voice", 400, 1400), "score": Score(), "cube": cube, "xyz": xyz, "corner": corner,
            "thin": thin, "edge": {p: i for i, p in enumerate(pairs)}, "pairs": pairs, "middles": middles,
            "near": near, "seed": (xyz.sum(1) + 9) % 0.36 < 0.085,  # clear gold ticks, staggered from strip to strip
            "bars": np.abs(xyz[:, 1]) > 1.0, "posts": (np.abs(xyz[:, 0]) > 1.0) & (np.abs(xyz[:, 2]) > 1.0),
            "late": 0.5 * cube.rng.random(8)[(xyz[:, 0] > 0) * 1 + (xyz[:, 2] > 0) * 2].astype(np.float32),
            "lane": Place(cube).lane.astype(np.float32), "tufts": [np.array(c) for c in cube.corner],
            "far": [np.abs(xyz - c).sum(1) for c in corner],
            "plants": [], "grown": 0.0, "flare": np.zeros(12), "pick": 0, "tipped": 99.0,
            "heap": 5, "scene": -1, "wild": False, "starts": 0, "pop": 0.0}


def plant(st, root, turn):
    """A runner from one corner. ``turn`` picks which edge it leaves by."""
    def bits(v):
        return sum(1 << ((k + turn) % 3) for k in range(3) if v >> k & 1)

    way = [root ^ bits(v) for v in ROUND]
    leds, when, berries = [], [], []
    for k in range(8):
        a, b = way[k], way[(k + 1) % 8]
        on, along = st["cube"].route(a, b)
        keep = st["thin"][on]
        leds.append(on[keep])
        when.append(k + along[keep])
        berries.append(st["edge"][(min(a, b), max(a, b))])
    return {"way": way, "leds": np.concatenate(leds), "when": np.concatenate(when).astype(np.float32), "berries": berries}


def tip(st, heap):
    """Shake every berry loose towards one corner, and get three new shoots ready there."""
    st.update(tipped=0.0, heap=heap, grown=0.0, plants=[plant(st, heap, k) for k in range(3)])


def pour(rgb, st, c, power):
    """Berries leave one ring, fall along the posts and roll across the other ring into the corner."""
    t, xyz = st["tipped"], st["xyz"]
    way = 1 if st["corner"][st["heap"]][1] < 0 else -1  # -1 falls upwards
    fallen = 1.3 - way * xyz[:, 1]  # 0 at the ring they leave, 2.6 at the one they reach
    red = st["bars"] & (fallen < 1.3) & (st["lane"] * 1.2 + 0.4 * st["late"] > t - 0.6)
    head = 0.9 * np.maximum(t + 0.25 - st["late"], 0) ** 1.5
    drop = head[:, None] - np.array([0.0, 1.9, 3.8], np.float32)  # three waves of them
    red |= st["posts"] & ((fallen[:, None] < drop) & (fallen[:, None] > drop - 1.25)).any(1)
    if t > 1.6:
        edge = 5.4 * (1 - ((t - 1.6) / 2.4) ** 1.6)  # the last of them roll home
        red |= st["bars"] & (fallen > 1.3) & (st["far"][st["heap"]] < edge + 0.2) & (st["far"][st["heap"]] > edge - 2.2)
    on = np.flatnonzero(red)
    paint(rgb, on, st["seed"][on], c, 1.0, power, 0.5)


def grow(clock, each):
    """Edges covered: a quick leap, a hang, and it touches down on the beat."""
    k, part = divmod(clock / each, 1.0)
    return k + 1 - (1 - part) ** 2.2


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(plants=[], tipped=99.0, wild=False, scene=-1)
    sizes, ripe = np.zeros(12), np.zeros(12)

    # --- which garden we're in ---------------------------------------------------
    st["tipped"] += beats
    st["grown"] += beats
    last = s.togo < 33 and s.since > 8  # calm down for the eight bars before a drop
    if s.drop or s.storm > 0.6 and not st["wild"] and not last:
        shake = True
    elif st["wild"] and (s.storm < 0.3 or last):
        st.update(wild=False, plants=[], tipped=99.0)
        shake = False
    else:
        shake = st["wild"] and s.scene != st["scene"] and s.storm > 0.45
    if not st["wild"] and not shake and not st["plants"]:
        st["starts"] += 1
        st.update(grown=0.0, plants=[plant(st, (1, 5, 3, 7)[st["starts"] % 4], 1)])
    wild = st["wild"]
    wait = 4.0 if wild else 0.0  # the shoots leave as the berries land
    head = grow(st["grown"] - wait, 2 if wild else 8) if st["grown"] > wait else 0.0
    tail = 2.6 if wild else 3.8
    keep = 3.6 if wild else 3.8  # how long berries last

    def fruit():
        for p in st["plants"]:
            for k, i in enumerate(p["berries"]):
                if head > k + 0.5:
                    age = (head - k - 0.5) % 8
                    size = min(1.0, age / (0.5 if wild else 1.2)) * min(1.0, max(0.0, (keep + 0.4 - age) / 0.4))
                    if size > sizes[i]:
                        sizes[i], ripe[i] = size, min(1.0, max(0.0, age / (0.5 if wild else 1.6) - 0.25))

    fruit()
    if shake:
        st.update(wild=True, scene=s.scene)
        heaps = HEAPS[0 if s.drops % 2 or not s.drops else 1]
        tip(st, heaps[s.scene % 4])
        wild, head = True, 0.0
        sizes[:] = 0

    # --- shoots ---------------------------------------------------------------------
    green = (0.85 + 0.15 * ear.thump if wild else 0.62) * s.light
    for p in st["plants"]:
        if head <= 0:
            break
        behind = head - p["when"]
        behind = np.where(behind >= 0, behind % 8, 99.0)
        stem = (behind < tail) * np.clip((tail - behind) / 0.5, 0, 1)
        tender = np.clip(1.4 - behind / 0.10, 0, 1)
        rgb[p["leds"]] += (stem * green)[:, None] * c["shoot"] + (0.8 * tender * s.light)[:, None] * c["blossom"]
        for k, corner in enumerate(p["way"]):  # roots where it touched down
            if head >= k and (k or not wild):
                age = (head - k) % 8
                if age < tail:
                    leaf = 0.16 + 0.75 * np.exp(-age * 5)
                    on = st["tufts"][corner]
                    rgb[on] = np.maximum(rgb[on], leaf * s.light * c["leaf"])

    # --- the voice picks the fruit -----------------------------------------------------
    st["flare"] *= np.exp(-beats / 0.9)
    st["pop"] = max(st["pop"] * np.exp(-beats / 0.6), 1.0 if h.note else 0.0, 0.5 * h.level)
    out = np.flatnonzero(sizes > 0.3)
    if h.note and len(out):
        st["pick"] += 1
        st["flare"][out[st["pick"] % len(out)]] = 1.0
    for i in np.flatnonzero(sizes > 0.05):
        on, need = st["near"][i]
        big = sizes[i] * (2.2 if wild else 1.5) * (1.0 + 0.22 * st["flare"][i] + (0.10 * ear.thump if wild else 0))
        m = on[need < big]
        paint(rgb, m, st["seed"][m], c, ripe[i], ((0.9 if wild else 0.7) + (0.1 if wild else 0.3) * st["flare"][i]) * s.hero_light, st["flare"][i])

    # --- the punnet --------------------------------------------------------------------
    tipped = st["tipped"]
    if tipped < 4.0:
        pour(rgb, st, c, s.hero_light)
    if 2.5 < tipped < 20:
        heap = min(1.0, (tipped - 2.5) / 1.5) * np.clip((20 - tipped) / 10, 0, 1)
        land = np.exp(-(tipped - 4.0) / 0.9) if tipped >= 4.0 else 0.0
        m = np.flatnonzero(st["far"][st["heap"]] < 1.4 * heap * (0.86 + 0.14 * ear.thump) + 0.9 * land)
        paint(rgb, m, st["seed"][m], c, 1.0, (0.7 + 0.3 * max(ear.thump, st["pop"])) * s.hero_light, st["pop"])
        if land > 0.05:  # they land: white gold
            rgb[m] += (c["seed"] - rgb[m]) * land * s.hero_light


def paint(rgb, leds, seed, c, ripe, bright, flare):
    """Red flesh with gold seeds, or still a pale blossom."""
    flesh = c["blossom"] * 0.7 + (c["berry"] - c["blossom"] * 0.7) * ripe
    rgb[leds] = bright * (flesh + 0.12 * flare * c["seed"])
    pips = leds[seed]
    rgb[pips] = bright * (0.85 + 0.15 * flare) * c["seed"]
