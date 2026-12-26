"""A shape that only exists from one spot. A picture of one enormous solid cube, standing on its point, is
projected on to the frame from where the crowd stands, one side deep purple, one tangerine, one dark plum.
Then every edge's piece of the picture is slid out of place, front against back, so all you see is broken
slashes. Each note of the synth pulls one edge's piece home and lights it, and every eight bars the whole
lot nearly agrees, and doesn't.

At the drop it clicks: one solid cube, held for a wobble. Then the angle slips and it's scrap again, and
every half bar it's rebuilt from the wrong side of the room. Later drops and later scenes rebuild it
differently: solid, as two wire cubes one inside the other, or cut in slices that slide apart.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Anamorphic", "artist": "Joker", "bpm": 140.0, "seconds": 430}
SWATCHES = {"purple": "#7410ff", "tangerine": "#ff6a00", "seam": "#ffd9b8", "plum": "#b400c8"}
SPOTS = [(33, 9), (213, 9), (123, 9), (303, 9)]  # degrees round and up: the crowd's spot, then the wrong ones

UPRIGHT = -TAU / 4  # one wide side low in front, two above it, left and right


def seen_from(xyz, around, up, far=6.0):
    """Where each light sits in the picture for an eye at this spot, in metres at the cube's middle."""
    a, b = np.radians(around), np.radians(up)
    eye = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    right = np.array([np.cos(a), 0, -np.sin(a)])
    depth = far - xyz @ eye
    return ((xyz @ right) * far / depth).astype(np.float32), ((xyz @ np.cross(eye, right)) * far / depth).astype(np.float32)


def setup(cube):
    at, rng = Place(cube), cube.rng
    spots = [seen_from(cube.xyz, *spot) for spot in SPOTS]
    slide = []
    for px, py in spots:  # each piece slides along its own edge, near ones against far ones
        way = np.zeros((12, 2))
        for e in range(12):
            on = at.edge == e
            q = np.stack((px[on], py[on]), 1)
            line = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][0]
            way[e] = line * (1 if e % 2 else -1)
        slide.append(way)
    return {
        "hero": Hero("lead", 330, 1100), "score": Score(), "edge": at.edge, "spots": spots, "slide": slide,
        "far": rng.uniform(0.7, 1.5, 12), "lost": rng.uniform(-0.6, 0.6, (12, 2)), "order": rng.permutation(12),
        "snap": np.zeros(12), "tone": np.zeros(12), "next": 0, "clock": 0.0, "drift": 0.0,
        "on": np.zeros(12),
    }


def solid(X, Y, half, turn):
    """A cube standing on its point: which of its three near sides each light is on (or -1), and how close to a seam."""
    side = np.full(len(X), -1, np.int8)
    seam = np.zeros(len(X), np.float32)
    k = TAU / 3 * np.arange(3) + turn
    axes = np.stack((np.sqrt(2 / 3) * np.cos(k), np.full(3, np.sqrt(1 / 3)), np.sqrt(2 / 3) * np.sin(k)), 1)
    axes *= np.where(axes[:, 2:] < 0, -1, 1)
    axes = axes.astype(np.float32)
    for i in range(3):
        n, a, b = axes[i], axes[(i + 1) % 3], axes[(i + 2) % 3]
        if n[2] < 0.03:
            continue
        # follow the line of sight to this side, then see if it lands inside
        u = X * (a[0] - n[0] * a[2] / n[2]) + Y * (a[1] - n[1] * a[2] / n[2]) + half * a[2] / n[2]
        v = X * (b[0] - n[0] * b[2] / n[2]) + Y * (b[1] - n[1] * b[2] / n[2]) + half * b[2] / n[2]
        rim = np.maximum(np.abs(u), np.abs(v))
        hit = rim <= half
        side[hit] = i
        seam[hit] = rim[hit] / half
    return side, seam


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = min(f.dt / s.span, 0.5)
    alive = min(1.0, 0.3 + 3 * f.energy)
    if f.discontinuity:
        st["snap"][:] = 0
    if s.drop:
        st["clock"] = 0.0
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.6 * (round(st["clock"]) - st["clock"])
    st["drift"] += beats
    clock = st["clock"]
    storm = s.storm > 0.6
    calm = s.drive < 0.4 and s.calm > 4 and not storm

    # Each note brings one piece home
    st["snap"] *= np.exp(-beats / (2.5 if h.on else 0.55))
    if h.note:
        e = st["order"][st["next"] % 12]
        st["next"] += 1
        st["snap"][e], st["tone"][e] = 1.0, h.pitch
    snap = st["snap"]

    # --- how far from making sense ---
    spot, turn, half, look, shown = 0, UPRIGHT, 1.12, 0, 0.42
    if storm:
        look = (max(0, s.drops - 1) + s.scene) % 3
        if s.since < 8:
            off = smooth((s.since - 5) / 2.5)
            turn = UPRIGHT + 0.30 * np.sin(TAU * s.since / 2) * np.exp(-s.since / 2.5) * (s.since > 1)
            shown, look = 1.0 - 0.5 * off, 0 if s.since < 5 else look
        else:
            half_bar, k = int(clock // 2), clock % 2
            spot = (1, 2, 3, 0)[half_bar % 4]
            off = 1 - smooth(k / 0.28) if k < 1.3 else smooth((k - 1.3) / 0.6)
            turn = UPRIGHT + TAU / 6 * half_bar  # the other way up each time
            shown = 0.45 + 0.55 * (1 - off)
        many = 12
    else:
        b = clock % 32
        off = 1 - 0.82 * np.exp(-(((b - 29.5) / 2.0) ** 2))
        turn = UPRIGHT + 0.25 * np.sin(TAU * st["drift"] / 64)
        many = 2 if calm else min(9, 3 + 2 * (s.opened // 32))
        if off < 0.6:
            many = 12
        shown = 0.42 if calm else 0.60 + 0.25 * (1 - off)
    half *= 1 + 0.05 * ear.rumble
    st["on"] += ((np.argsort(st["order"]) < many) - st["on"]) * (1 - np.exp(-beats / (0.05 if s.since < 1 else 0.5)))

    # --- slide every edge's piece of the picture ---
    e = st["edge"]
    px, py = st["spots"][spot]
    away = off * (1 - np.clip(snap * 1.5, 0, 1)) if not storm else np.full(12, off)
    move = np.sin(TAU * (st["drift"] / 12 + st["far"])) * st["far"]
    shift = (st["slide"][spot] * move[:, None] + st["lost"]) * away[:, None]
    X, Y = px + shift[e, 0].astype(np.float32), py + shift[e, 1].astype(np.float32)
    if look == 2:  # sliced, and the slices slide
        gap = 0.55 * (0.35 + 0.65 * off) * np.sin(TAU * clock / 4)
        X = X + np.where(np.floor(Y / 0.42) % 2 > 0, gap, -gap).astype(np.float32)
    lit = (st["on"] * shown * (0.85 + 0.15 * ear.thump) * s.light)[e]
    if not storm:
        lit = np.maximum(lit, (snap * 1.05 * s.hero_light)[e])
    else:  # the synth still picks out one edge at a time
        lit = lit * (1 + 0.45 * snap[e] * h.level)
    lit = lit * alive

    # --- paint it ---
    if look == 1:  # two wire cubes, one inside the other, breathing against each other
        breath = 0.5 - 0.5 * np.cos(TAU * clock / 4)
        for size, tint, lean in ((1.05 - 0.30 * breath, "tangerine", 0.0), (0.45 + 0.32 * breath, "purple", 1.05)):
            side, seam = solid(X, Y, size * 1.05, turn + lean)
            rgb += np.outer(lit * (side >= 0) * (seam > 0.74), c[tint])
        return
    side, seam = solid(X, Y, half, turn)
    paint = np.stack((c["purple"], c["tangerine"], c["plum"] * (0.10 if not storm else 0.12 + 0.33 * (1 - off)), np.zeros(3, np.float32)))
    if not storm:  # scrap is only the slashes: a band of each side, not all of it
        lit = lit * np.where(seam > 0.55, 1.0, 0.12 + 0.88 * (snap[e] > 0.3))
    rgb += paint[side] * lit[:, None]
    line = np.clip((seam - 0.93) / 0.02, 0, 1) * (side >= 0)
    rgb += np.outer(line * lit * 0.75, c["seam"])
