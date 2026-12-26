"""Ikra is roe. Tight clusters of glossy beads pack into the corners, one corner at first and then
all eight: orange-red ones that glow, and black ones that are only a wet rim and a highlight. Each
has a dark dot inside that twitches, and on every bass note one cluster swells and all the dots
turn to look at it. In the breakdown a few beads drift and blink.

The drop bursts the lot, every bead a ring flying open, and a shoal of silver slivers pours out.
It swims against a thin teal current and turns as one on the snare, with a flash of its sides. Then
giant eggs sit in four corners with the shoal threading between them, then a hunter, a hole in the
dark, splits it in two. The second drop hatches two shoals, which pass through each other.
The front is the glass of the tank: the first four clusters pack its corners, the black ones flash violet on the
snare, the shoals sweep to and fro across it and puff up on the kick. Before a drop the roe shrinks back tight.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ikra - Original Mix", "artist": "Gydra", "bpm": 174, "seconds": 295}
SWATCHES = {"roe": "#ff3208", "yolk": "#ff8a1e", "wet": "#5a48d8", "silver": "#dcefff", "teal": "#00798c"}
TURN = np.array([5, 3, 7, 1, 6, 0, 4, 2])  # the order corners fill, the front ones first, always jumping across


def setup(cube):
    g = Place(cube)
    xyz = np.array(cube.xyz, np.float32)
    # Pack beads along the frame, never closer than a bead apart, thickest in the corners
    spots = []
    for i in cube.rng.permutation(cube.n):
        if g.arm[i] < 0.78 and all(np.abs(xyz[i] - p).max() > 0.17 for p in spots):
            if not spots or np.min(np.linalg.norm(np.array(spots) - xyz[i], axis=1)) > 0.25:
                spots.append(xyz[i])
    spots = np.array(spots, np.float32)
    far = np.stack([np.linalg.norm(xyz - p, axis=1) for p in spots], 1)
    bead = far.argmin(axis=1)
    corner = np.linalg.norm(spots[:, None] - np.asarray(cube.corner_xyz)[None], axis=2)
    home, out = corner.argmin(axis=1), corner.min(axis=1)
    m = len(spots)
    off, gap = xyz - spots[bead], far.min(axis=1).astype(np.float32)
    some = np.flatnonzero(gap < 0.14)  # the lights that can be part of a bead
    shine = (np.abs(off[:, 1] - 0.055) + np.abs(off[:, 0] - 0.02) + np.abs(off[:, 2] - 0.02) < 0.045)[some]
    return {"some": some, "r": gap[some], "b": bead[some], "o": off[some].T.copy(), "shine": shine,
            "axes": xyz.T.copy(), "flow": xyz @ np.array([0.62, 0.28, 0.73], np.float32) * 0.8 + g.lane.astype(np.float32),
            "thin": g.lane < 0.55, "lane5": (5 * g.lane).astype(np.float32), "arm": np.minimum(1, g.arm).astype(np.float32),
            "hero": Hero("bass", 45, 260), "score": Score(), "at": g, "xyz": xyz, "bead": bead,
            "gap": gap, "spots": spots, "home": home, "out": out,
            "black": np.isin(home, (1, 2, 4, 7)) ^ (cube.rng.random(m) < 0.12), "size": np.zeros(m),
            "luck": cube.rng.random(m), "dot": np.zeros((m, 3)), "aim": np.zeros((m, 3)),
            "corners": np.asarray(cube.corner_xyz), "swell": np.zeros(8), "next": 0, "clock": 0.0, "burst": 99.0,
            "spin": 0.0, "swim": 0.0, "way": 1.0, "head": 0.0, "goal": 0.0, "flash": 0.0, "orbit": 0.6, "rest": 9.0,
            "current": 0.0, "bump": 0.0, "blink": 0.0}


def add(rgb, tone, much):
    rgb += np.multiply.outer(np.asarray(much, np.float32), np.asarray(tone, np.float32))


def away2(st, p):
    """Squared distance from every light to a point."""
    x, y, z = st["axes"]
    return (x - np.float32(p[0]))**2 + (y - np.float32(p[1]))**2 + (z - np.float32(p[2]))**2


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    db = 0.0 if f.freeze else dt / s.span
    if f.discontinuity:
        st.update(clock=0.0, burst=99.0)
        st["size"][:] = 0
    alive = min(1.0, 3 * f.energy)
    st["clock"] += db * (alive > 0.15)
    clock, xyz = st["clock"], st["xyz"]
    st["bump"] = 1.0 if ear.beat else st["bump"] * np.exp(-db / 0.4)
    st["blink"] = 1.0 if ear.snap else st["blink"] * np.exp(-db / 0.4)
    st["burst"] += db
    loose = s.drops > 0 and s.storm > 0.5
    calm = s.calm > 4
    if s.drop:
        st["burst"], st["clock"], st["goal"] = 0.0, 0.0, 0.0

    # Something for the bass to do: one cluster swells, and every dot looks that way
    st["swell"] *= np.exp(-db / 0.7)
    st["rest"] += db
    if h.note and st["rest"] > 0.45:
        st["rest"], st["next"] = 0.0, st["next"] + 1
        count = 8 if s.drops else int(min(8, 1 + clock // 8))
        who = TURN[st["next"] % (4 if st["next"] % 3 else count)]  # two in three are at the front
        st["swell"][who] = 1.0
        look = st["corners"][who] - st["spots"]
        st["aim"] = 0.045 * look / (np.linalg.norm(look, axis=1, keepdims=True) + 0.3)
    st["dot"] += (st["aim"] - st["dot"]) * (1 - np.exp(-db / 0.12))

    # --- the roe ------------------------------------------------------------------------------
    burst = st["burst"]
    if not loose or burst < 6:
        home = st["home"]
        if burst < 6:
            size = st["size"]
        else:
            full = clock / 8 - np.argsort(TURN)[home] if not s.drops else np.full(len(home), clock / 8)
            reach = np.clip(0.45 + 0.45 * full, 0, 1.15 if not calm else 0.8)
            reach = reach * (0.35 + 0.65 * float(np.clip(s.togo / 16, 0, 1)))  # they huddle before a drop
            grown = (full > 0) & (st["out"] < reach)
            if calm:  # only a few left, opening and shutting slowly
                grown &= np.sin(clock * np.pi / 8 + 40 * st["luck"]) > np.where(st["spots"][:, 2] > 0.8, -0.2, 0.4)
            size = st["size"] = st["size"] + (grown - st["size"]) * (1 - np.exp(-db / (0.3 + 1.2 * st["luck"])))
        if burst >= 6:
            b, r, i = st["b"], st["r"], st["some"]
            swell = st["swell"][home]
            body = r < ((0.118 + 0.025 * swell + 0.012 * st["bump"] * s.drive) * size).astype(np.float32)[b]
            black = st["black"][b]
            twitch = (st["dot"] + 0.022 * np.sin(clock * 7 + 50 * st["luck"])[:, None] * (st["luck"][:, None] < 0.5)).astype(np.float32)
            ox, oy, oz = st["o"]
            dot = (ox - twitch[b, 0])**2 + (oy - twitch[b, 1])**2 + (oz - twitch[b, 2])**2 < 0.042**2
            lit = ((0.50 + 0.20 * st["bump"] * s.drive + 0.9 * swell) * alive * s.hero_light).astype(np.float32)[b]
            warm = (body & ~black & ~dot) * lit
            light = np.multiply.outer(warm, c["roe"])
            light += np.multiply.outer(warm * (r > 0.075) * 0.5, c["yolk"])
            light += np.multiply.outer((body & black & (r > 0.060)) * lit * 1.1, c["wet"])
            light += np.multiply.outer((body & black) * lit * 0.9 * np.float32(st["blink"] * s.drive), c["wet"])
            light += np.multiply.outer((body & black & st["shine"]) * lit * 1.2, c["silver"])
            rgb[i] += light
        else:  # each skin flies open, the corners first
            t = np.float32(burst) - 0.35 * st["arm"]
            on = np.maximum(t, 0)
            ring = (np.abs(st["gap"] - 0.05 - 0.13 * np.sqrt(on)) < 0.042) * (t > -0.4)
            much = ring * np.exp(-on / 2.2)
            black = st["black"][st["bead"]]
            add(rgb, c["roe"] * 1.15, much * ~black)
            add(rgb, c["yolk"] * 0.5, much * ~black * np.exp(-on / 0.7))
            add(rgb, c["wet"] * 1.2, much * black)

    # --- the current -----------------------------------------------------------------------------
    st["current"] += db * (0.35 if loose else 0.12)
    if loose or calm:
        thread = ((st["flow"] + np.float32(st["current"] % 1)) % 1.0 < 0.14) & st["thin"]
        add(rgb, c["teal"], thread * (0.55 + 0.3 * ear.air) * alive)
    rgb *= s.light
    if not loose:
        return

    # --- the shoal ---------------------------------------------------------------------------------
    scene = s.scene % 4
    if ear.snap and st["flash"] < 0.3:  # they turn as one
        st["goal"] += np.pi * (0.5 if s.drops < 2 else 0.75)
        st["way"] = -st["way"]
        st["flash"] = 1.0
    st["flash"] *= np.exp(-db / 0.7)
    st["head"] += (st["goal"] - st["head"]) * (1 - np.exp(-db / 0.35))
    st["swim"] += db * (1.1 + 1.0 * h.level)
    st["orbit"] += st["way"] * db * np.pi / 6
    pour = min(1.0, burst / 1.5)
    shoals = 2 if s.drops >= 2 or scene == 3 else 1
    a, turn = st["orbit"], st["head"]
    shape = np.zeros(g.n, np.float32)
    head = np.zeros(g.n, np.float32)
    for n in range(shoals):
        sign = 1 - 2 * n
        around = sign * a + np.pi * n
        # to and fro across the front, nearer and further, never round the back
        mid = np.array([(1.15 if shoals == 2 else 0.75) * np.cos(around), 0.80 * np.sin(clock * np.pi / 12 + 2 * n), 0.95 + 0.35 * np.sin(around)]) * pour
        size = (1.75 if shoals == 1 else 1.25) + 0.30 * st["flash"] + 0.12 * h.level + 0.22 * st["bump"]
        size *= 0.55 + 0.45 * pour  # they come out of the middle
        d = np.array([0.75 * np.cos(sign * turn + 0.6), 0.48, 0.75 * np.sin(sign * turn + 0.6)], np.float32)
        body = away2(st, mid) < size * size
        line = (xyz @ d) * 3.4 + np.float32(-st["swim"] % 1) + st["lane5"]
        cut = line % 1.0
        fish = body * (cut > 0.44)
        shape = np.maximum(shape, fish)
        head = np.maximum(head, fish * (cut > 0.88))
    if scene == 2:  # the hunter: nothing but a hole, with a cold edge
        way = np.array([1.3 * np.sin(clock * np.pi / 8), 0.9 * np.cos(clock * np.pi / 12), 1.2])
        near = np.sqrt(away2(st, way))
        shape *= near > 0.95
        head *= near > 0.95
        rgb *= (near > 0.95)[:, None]
        jaw = (near > 0.68) * (near < 0.95)
        add(rgb, c["roe"], jaw * (0.35 + 0.9 * h.level))
    glint = 0.42 + 0.35 * h.level + 0.65 * st["flash"]
    rgb *= (1 - 0.85 * shape)[:, None]
    add(rgb, c["silver"], shape * glint + head * 0.5)

    if scene == 1:  # giant eggs, each with its dot, in four corners
        for n, k in enumerate((7, 1, 4, 2) if s.drops >= 2 else TURN[:4]):
            swell = max(st["swell"][k], st["swell"][k ^ 6], 0.5 * st["bump"])
            dist = np.sqrt(away2(st, st["corners"][k]))
            big = 0.62 + 0.20 * swell
            look = st["corners"][k] * (0.82 + 0.10 * np.sin(clock * 2.1 + n))
            pupil = away2(st, look) < 0.26**2
            egg = (dist < big) & ~pupil
            rgb *= (dist > big + 0.10)[:, None]
            add(rgb, c["roe"], egg * (0.32 + 0.75 * swell))
            add(rgb, c["yolk"], egg * (dist > big - 0.10) * (0.4 + 0.8 * swell))
