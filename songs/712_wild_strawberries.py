"""Strawberry runners, and a punnet tipped over.

Quiet parts: one thin green shoot arches out of a corner, hangs in the air, touches down on the next corner
and roots there with a flash of leaves, then sends out the next. Behind it a pale blossom opens on each edge
it crossed and swells into a small red cone pricked with gold. The voice picks the fruit: each note lights
one berry. The oldest growth dies away, so there is only ever one runner's worth.
Drop: the punnet tips. Every berry comes loose, rolls down the frame and piles up in one corner, where the
heap bounces on the kick, and three shoots burst out of it at once along its three edges. Every eight bars
the punnet tips again into another corner; after the next breakdown it tips upwards and they pile on top.
"""
import numpy as np

from cube_dance.songkit import Hero, Score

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
        on = np.flatnonzero(size < 1.3)
        middles.append(at)
        near.append((on, size[on]))
    return {"hero": Hero("voice", 400, 1400), "score": Score(), "cube": cube, "xyz": xyz, "corner": corner,
            "thin": thin, "edge": {p: i for i, p in enumerate(pairs)}, "pairs": pairs, "middles": middles,
            "near": near, "seed": cube.rng.random(cube.n) > 0.90, "tufts": [np.array(c) for c in cube.corner],
            "far": [np.abs(xyz - c).sum(1) for c in corner],
            "plants": [], "grown": 0.0, "flare": np.zeros(12), "pick": 0, "rolling": [], "tipped": 99.0,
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


def tip(st, heap, sizes):
    """Shake every berry loose. Each goes along its edge, then falls, then rolls home."""
    goal = st["corner"][heap]
    st["rolling"] = []
    loose = np.argsort(-sizes, kind="stable")[:8]  # the ripe ones, and enough others to fill a punnet
    for i in loose:
        a, b = st["pairs"][i]
        first = {4: 0, 2: 1, 1: 2}[a ^ b]
        order = [first] + [k for k in (1, 0, 2) if k != first]
        spots, at = [st["middles"][i].copy()], st["middles"][i].copy()
        for k in order:
            at = at.copy()
            at[k] = goal[k]
            spots.append(at)
        st["rolling"].append((np.array(spots), 0.09 * len(st["rolling"])))
    st.update(tipped=0.0, heap=heap, grown=0.0, plants=[plant(st, heap, k) for k in range(3)])


def grow(clock, each):
    """Edges covered: a quick leap, a hang, and it touches down on the beat."""
    k, part = divmod(clock / each, 1.0)
    return k + 1 - (1 - part) ** 2.2


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(plants=[], rolling=[], tipped=99.0, wild=False, scene=-1)
    sizes, ripe = np.zeros(12), np.zeros(12)

    # --- which garden we're in ---------------------------------------------------
    st["tipped"] += beats
    st["grown"] += beats
    if s.drop or s.storm > 0.6 and not st["wild"]:
        shake = True
    elif st["wild"] and s.storm < 0.3:
        st.update(wild=False, plants=[], rolling=[], tipped=99.0)
        shake = False
    else:
        shake = st["wild"] and s.scene != st["scene"] and s.storm > 0.45
    if not st["wild"] and not shake and not st["plants"]:
        st["starts"] += 1
        st.update(grown=0.0, plants=[plant(st, (1, 5, 3, 7)[st["starts"] % 4], 1)])
    wild = st["wild"]
    head = grow(max(0.0, st["grown"] - (2.5 if wild else 0.0)), 4 if wild else 8) if st["grown"] > (2.5 if wild else 0) else 0.0
    tail = 2.6 if wild else 3.8

    def fruit():
        for p in st["plants"]:
            for k, i in enumerate(p["berries"]):
                if head > k + 0.5:
                    age = (head - k - 0.5) % 8
                    size = min(1.0, age / (0.5 if wild else 1.2)) * min(1.0, max(0.0, (tail + 0.4 - age) / 0.4))
                    if size > sizes[i]:
                        sizes[i], ripe[i] = size, min(1.0, max(0.0, age / (0.5 if wild else 1.6) - 0.25))

    fruit()
    if shake:
        st.update(wild=True, scene=s.scene)
        heaps = HEAPS[0 if s.drops % 2 or not s.drops else 1]
        tip(st, heaps[s.scene % 4], sizes)
        wild, head, tail = True, 0.0, 2.6
        sizes[:] = 0

    # --- shoots ---------------------------------------------------------------------
    green = (0.55 + 0.40 * ear.thump if wild else 0.62) * s.light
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
        big = sizes[i] * (1.0 + 0.22 * st["flare"][i] + (0.10 * ear.thump if wild else 0))
        m = on[need < big]
        paint(rgb, m, st["seed"][m], c, ripe[i], (0.7 + 0.3 * st["flare"][i]) * s.hero_light, st["flare"][i])

    # --- the punnet --------------------------------------------------------------------
    if st["tipped"] < 16:
        home = 0
        for spots, wait in st["rolling"]:
            legs = np.abs(np.diff(spots, axis=0)).sum(1)
            gone = 1.1 * max(0.0, st["tipped"] - wait) ** 2  # it falls: slow, then fast
            if gone >= legs.sum():
                home += 1
                continue
            k = int(np.searchsorted(np.cumsum(legs), gone, side="right"))
            gone -= legs[:k].sum()
            at = spots[k] + (spots[k + 1] - spots[k]) * (gone / max(legs[k], 1e-6))
            m = np.flatnonzero(gauge(st["xyz"] - at) < 1.15)
            paint(rgb, m, st["seed"][m], c, 1.0, s.hero_light, 0.5)
        heap = home / max(1, len(st["rolling"])) * np.clip((16 - st["tipped"]) / 10, 0, 1)
        if heap > 0.02:
            reach = 1.25 * heap * (0.86 + 0.14 * ear.thump)
            m = np.flatnonzero(st["far"][st["heap"]] < reach + 0.15)
            paint(rgb, m, st["seed"][m], c, 1.0, (0.6 + 0.4 * max(ear.thump, st["pop"])) * s.hero_light, st["pop"])


def paint(rgb, leds, seed, c, ripe, bright, flare):
    """Red flesh with gold seeds, or still a pale blossom."""
    flesh = c["blossom"] * 0.7 + (c["berry"] - c["blossom"] * 0.7) * ripe
    rgb[leds] = bright * (flesh + 0.12 * flare * c["seed"])
    pips = leds[seed]
    rgb[pips] = bright * (0.65 + 0.35 * flare) * c["seed"]
