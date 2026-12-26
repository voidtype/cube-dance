"""A see-through samba shaker as big as a room. A few hundred seeds in mango and leaf green lie in a drift against the
back wall, rattling, then get flung to the front and back again, each at its own loose pace, and pile up on whichever
face stops them, whose corners knock as they land. Four pale fingers grip the middle and squeeze on the kick. On the
drop the box goes end over end: the seeds pour from roof to floor, burst up again and never settle, and later it's
shaken side to side as well.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "E Samba (Club Mix)", "artist": "Junior Jack", "bpm": 124.98, "seconds": 433}
SWATCHES = {"mango": "#ff8a10", "leaf": "#38e038", "palm": "#ffc4a0", "knock": "#ffe060"}
SEEDS, STEPS = 330, 220
BIT = (4, 2, 1)                                       # corner numbers hold one bit for each of x, y, z


def setup(cube):
    rng = cube.rng
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    lanes = {}
    for a in range(8):
        for bit in BIT:
            pixels, _ = cube.route(a, a ^ bit)
            pixels = pixels[~cube.corners[pixels]]
            lanes[a, a ^ bit] = [pixels[run[pixels] == r] for r in np.unique(run[pixels])]

    def strip(a, b):
        some = lanes[a, b]
        return some[int(rng.integers(len(some)))]

    # Each seed's road: from its place on one wall, along that wall to a corner, down the length of the box, out along
    # the other wall to its place there. A seed is one number from 0 to 1 on that road.
    roads = np.zeros((3, SEEDS, STEPS), np.int32)
    for axis in range(3):
        others = [k for k in range(3) if k != axis]
        for i in range(SEEDS):
            a = int(rng.integers(8)) & ~BIT[axis]
            if axis != 1 and rng.random() < 0.45:     # it lies deeper at the bottom
                a &= ~2
            z = a | BIT[axis]
            side = [BIT[others[int(k)]] for k in rng.integers(0, 2, 2)]
            first, last = strip(a, a ^ side[0]), strip(z, z ^ side[1])
            n, m = (int(len(v) * rng.uniform(0.02, 0.98)) + 1 for v in (first, last))
            road = np.concatenate((first[:n][::-1], strip(a, z), last[:m]))
            # The walls take a fifth of the road each, however far out the seed's place is
            t = np.linspace(0, 1, STEPS)
            middle = len(road) - len(first[:n]) - len(last[:m])
            roads[axis, i] = road[np.interp(t, (0, 0.2, 0.8, 1), (0, len(first[:n]), len(first[:n]) + middle, len(road) - 1)).astype(int)]
    p = (cube.xyz / np.abs(cube.xyz).max(axis=0)).astype(np.float32)
    away = np.sort(np.abs(p), axis=1)[:, 0]           # how far from the middle of its own edge
    along = np.abs(p).argmin(axis=1)
    small = np.take_along_axis(p, along[:, None], 1)[:, 0]
    grip = [np.flatnonzero(~cube.corners & (along == k) & (away < 0.36)) for k in range(3)]
    ends = [[np.concatenate([cube.corner[k] for k in range(8) if bool(k & bit) == far]) for far in (False, True)] for bit in BIT]
    return {"hero": Hero("stab", 300, 1600), "score": Score(), "roads": roads, "rng": rng, "who": np.arange(SEEDS),
            "w": rng.uniform(0, 0.03, SEEDS), "v": np.zeros(SEEDS), "pull": rng.uniform(9, 26, SEEDS), "hue": rng.random(SEEDS) < 0.55,
            "far": False, "axis": 2, "grip": grip, "finger": small, "ends": ends, "knock": np.zeros(2), "beats": 0, "squeeze": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, rng = s.ear, st["rng"]
    b = 0.0 if f.freeze else min(0.12, f.dt / s.span)
    alive = min(1.0, 3 * f.energy)
    wild = s.storm > 0.5
    if f.discontinuity:
        st["v"][:] = 0
        st["knock"][:] = 0
        st["beats"] = 0
    w, v = st["w"], st["v"]

    # --- which way the box is held, and when it's thrown ---
    axis = 2 if not wild else (1, 1, 0, 1)[s.scene % 4] if s.drops % 2 else (0, 1, 2, 1)[s.scene % 4]
    if s.drop:
        axis, st["far"], st["beats"] = 1, False, 0    # over it goes: they're all at the roof, and the floor's down there
        w[:] = rng.uniform(0.9, 1.0, SEEDS)
        v[:] = 0
    st["axis"] = axis
    if ear.beat:
        st["beats"] += 1
        every = 1 if wild else 2 if s.drive > 0.6 and s.opened > 64 else 4
        if st["beats"] % every == 0 and not s.drop:
            st["far"] = not st["far"]
            st["pull"][:] = rng.uniform(9, 26, SEEDS)  # never the same bunch in front twice
    if ear.snap or h.note:                            # the rattle in between
        some = rng.random(SEEDS) < (0.4 if wild else 0.3)
        v[some] += (-1 if st["far"] else 1) * rng.uniform(0.8, 2.6, int(some.sum()))
    pull = st["pull"] * (1.3 if wild else 0.8) * (1 if st["far"] else -1)
    v += pull * b
    v *= np.exp(-b / 1.2)
    w += v * b
    for k, hit in enumerate((w < 0, w > 1)):
        if hit.any():
            hard = float(np.abs(v[hit]).sum()) / SEEDS
            st["knock"][k] = min(1.0, st["knock"][k] + 0.35 * hard)
            v[hit] *= -0.22
    np.clip(w, 0, 1, out=w)
    st["knock"] *= np.exp(-b / 0.28)

    # --- the hand ---
    st["squeeze"] = max(st["squeeze"] * np.exp(-b / 0.3), float(ear.kick))
    grip = st["grip"][axis]
    finger = (st["finger"][grip] + 0.36) / 0.18
    held = np.abs(finger % 1 - 0.5) < 0.26 + 0.14 * st["squeeze"]
    rgb[grip] += np.outer(held, c["palm"] * ((0.13 + 0.17 * st["squeeze"]) * alive)).astype(np.float32)

    # --- the wall that stops them ---
    for k in (0, 1):
        if st["knock"][k] > 0.03:
            rgb[st["ends"][axis][k]] += c["knock"] * np.float32(0.75 * st["knock"][k] * alive)
    rgb *= np.float32(s.light)

    # --- the seeds, each a hard dot with a short smear behind it ---
    road = st["roads"][axis]
    shade = np.where(st["hue"][:, None], c["mango"], c["leaf"]).astype(np.float32)
    moving = np.clip(np.abs(v) / 4, 0, 1)
    bright = (0.75 + 0.35 * h.level) * alive * s.hero_light
    for back, power in ((0.050, 0.28), (0.025, 0.55)):
        at = road[st["who"], (np.clip(w - np.sign(v) * back * moving, 0, 1) * (STEPS - 1)).astype(int)]
        rgb[at] = np.maximum(rgb[at], shade * (power * moving * bright)[:, None].astype(np.float32))
    at = road[st["who"], (w * (STEPS - 1)).astype(int)]
    for off in (-1, 0, 1):
        rgb[np.clip(at + off, 0, len(rgb) - 1)] = shade * np.float32(bright)
