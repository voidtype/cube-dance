"""Pick-up sticks. Sixteen long banded sticks, turmeric, brick, bottle blue and bare wood, lie in a tangle of
slanting lines against the cube, most of them on the front, each one hiding what's under it. On every snare one
is lifted clear, dead straight: a pale bar rising the whole height of the front or sliding across it post to
post, while the rest dim and hold their breath. Kicks rattle the pile, the bass fattens the sticks and slides
their bands. Before a drop only a few are left and one trembles. Then the lot rattles flat to the floor, is
snatched up in one twisted fist on a front post and thrown down as a completely different mess. It does it
again every eight bars. After the second drop two are lifted at a time, crossing, and the pile leans further.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sticks", "artist": "Foreign Concept, Enei, Magugu", "bpm": 172, "seconds": 226}
SWATCHES = {"turmeric": "#ff9d00", "brick": "#d8290f", "bottle": "#0048d8", "wood": "#d99a5c", "clear": "#fff0cc"}
KNOBS = {"thickness": Knob(1.0, 0.6, 1.6), "rattle": Knob(1.0, 0, 2)}
PADS = {"lift": Pad("fire", "clear"), "drop them": Pad("fire", "turmeric")}

N, T = 16, 1.15  # sticks, and metres from the middle to the middle of an edge
# Edges to lean on: the axis it runs along, then where it is on the other two. The front ones come first.
EDGES = [(0, (-T, T)), (0, (T, T)), (1, (-T, T)), (1, (T, T)), (0, (T, T)), (1, (-T, T)), (1, (T, T)), (0, (-T, T)),
         (1, (-T, T)), (1, (T, T)), (2, (-T, T)), (2, (T, T)), (2, (-T, -T)), (2, (T, -T)), (1, (-T, -T)), (1, (T, -T))]


def mess(rng, lean):
    """Where both ends of every stick are after a throw, shape (sticks, 2, 3)."""
    out = np.zeros((N, 2, 3), np.float32)
    for i, slot in enumerate(np.concatenate((rng.permutation(10), 10 + rng.permutation(6)))):
        axis, fixed = EDGES[slot]
        middle, half = rng.uniform(-0.35, 0.35), rng.uniform(0.75, 1.15)
        others = [a for a in range(3) if a != axis]
        out[i, :, axis] = np.array([middle - half, middle + half]) * rng.choice([-1, 1])
        for a, at in zip(others, fixed):
            tilt = rng.uniform(0.5, 1.0) * lean * rng.choice([-1, 1])
            out[i, :, a] = at + np.array([-tilt, tilt]) + rng.uniform(-0.07, 0.07)
    return out


def setup(cube):
    rng = cube.rng
    flat = np.zeros((N, 2, 3), np.float32)
    for i in range(N):  # everything on the floor, most of it along the front
        middle, half = rng.uniform(-0.6, 0.6), rng.uniform(0.5, 0.9)
        ends = np.array([middle - half, middle + half])
        if i < 10:
            flat[i, :, 0], flat[i, :, 2] = ends, T + rng.uniform(-0.15, 0.15)
        else:
            flat[i, :, 2], flat[i, :, 0] = ends, T * (1 if i % 2 else -1)
        flat[i, :, 1] = -T + rng.uniform(-0.13, 0.13)
    turn = np.arange(N) * 2 * np.pi / N
    fist = np.zeros((N, 2, 3), np.float32)
    for e, (up, twist) in enumerate(((-1.4, 0.0), (1.4, 2.0))):
        fist[:, e] = np.stack((0.21 * np.cos(turn + twist), np.full(N, up), T + 0.21 * np.sin(turn + twist)), 1)
    xyz = cube.xyz.astype(np.float32)
    piles = [mess(rng, 0.2) for _ in range(6)] + [mess(rng, 0.34) for _ in range(6)]
    return {"hero": Hero("bass", 50, 240), "score": Score(), "xyz": xyz, "square": np.square(xyz).sum(1)[:, None],
            "front": xyz[:, 2] > 0.95, "row": np.arange(cube.n), "piles": piles, "flat": flat, "fist": fist,
            "ends": piles[0].copy(), "goal": piles[0].copy(), "jolt": np.zeros((N, 2, 3), np.float32),
            "pace": rng.uniform(0.75, 1.3, N).astype(np.float32), "dye": np.arange(N) % 4, "rng": rng,
            "pile": 0, "fall": 99.0, "side": 1, "lifts": [], "gap": 9.0, "count": 0, "slide": 0.0, "breath": 1.0,
            "shown": np.zeros(N, np.float32), "tick": 0, "shake": 0.0}


def render(f, rgb):
    q, c, k = f.state, f.colour, f.knob
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, q["rng"]
    if f.discontinuity:
        q["lifts"].clear()
        q["fall"] = 99.0
    alive = min(1.0, 4 * f.energy)
    busy = s.drive > 0.5
    second = s.drops >= 2
    building = s.togo < 8

    # The whole lot goes: to the floor, up in a fist, down as another mess
    if ear.beat:
        q["tick"] += 1
    if s.drop:
        q["tick"] = 0
    if s.drop or f.pad["drop them"].pressed or (busy and not building and ear.beat and q["tick"] % 32 == 30):
        q["fall"], q["side"] = 0.0, -q["side"]
        q["pile"] = (q["pile"] + 1) % 6
        q["lifts"].clear()
    before, q["fall"] = q["fall"], q["fall"] + beats
    pile = q["piles"][q["pile"] + (6 if second else 0)]
    if q["fall"] < 0.55:
        q["goal"][:] = q["flat"]
    elif q["fall"] < 1.25:
        q["goal"][:] = q["fist"]
        q["goal"][:, :, 0] += T * q["side"]
    elif before < 1.25:
        q["goal"][:] = pile
    elif ear.beat and s.drive > 0.25 and q["fall"] > 4:  # one stick settles somewhere new on each beat
        i = q["tick"] * 5 % N
        q["goal"][i] = q["piles"][(q["pile"] + q["tick"] // N + 1) % 6 + (6 if second else 0)][i]
    rate = 9.0 if q["fall"] < 3 else 5.0
    q["ends"] += (q["goal"] - q["ends"]) * (1 - np.exp(-beats * rate * q["pace"]))[:, None, None]

    # A kick rattles them
    if ear.kick:
        q["jolt"][:] = rng.uniform(-0.17, 0.17, (N, 2, 3)) * k["rattle"] * (0.4 + 0.6 * s.drive)
    q["jolt"] *= np.exp(-beats / 0.22)
    ends = q["ends"] + q["jolt"]
    # and one trembles by itself when it's quiet
    q["shake"] += beats
    nerves = max(1 - s.drive, 1.0 if building else 0.0)
    ends[0, 1] += np.float32(0.10 * nerves * np.sin(q["shake"] * 2 * np.pi * 3.0))

    # Snare: one is picked clean out
    q["gap"] += beats
    if (ear.snap and q["gap"] > 0.9 and q["fall"] > 2 and not building) or f.pad["lift"].pressed:
        q["gap"], q["breath"] = 0.0, 0.3 + 0.15 * s.drive
        for _ in range(2 if second and busy else 1):
            q["count"] += 1
            q["lifts"].append([0.0, q["count"] % 2, q["count"] // 2 % 2, q["count"] * 3 % N])
    q["breath"] += (1 - q["breath"]) * (1 - np.exp(-beats / 0.6))

    # How many are out: a few in a quiet part, all of them at full weight
    out = 5 if building else 4 + 12 * np.clip((s.drive - 0.2) * 2, 0, 1)
    want = (np.arange(N) < out).astype(np.float32)
    for lift in q["lifts"]:
        want[lift[3]] = 0
    q["shown"] += (want - q["shown"]) * (1 - np.exp(-beats * 8))

    a, along = ends[:, 0], ends[:, 1] - ends[:, 0]
    long2 = np.square(along).sum(1) + 1e-6
    reach = q["xyz"] @ along.T - (a * along).sum(1)
    t = np.clip(reach / long2, 0, 1)
    gap2 = q["square"] - 2 * (q["xyz"] @ a.T) + np.square(a).sum(1) - 2 * t * reach + t * t * long2
    thick = (0.12 + 0.06 * s.drive + 0.05 * h.level * s.drive + (0.06 if q["fall"] < 1.6 else 0)) * k["thickness"] * q["shown"]
    on = gap2 < np.square(thick)
    top = on.argmax(1)  # the first stick covers those under it
    lit = on[q["row"], top]
    q["slide"] += beats * (0.05 + 0.35 * h.level * s.drive)
    mark = (t[q["row"], top] * 1.6 + q["slide"]) % 0.8 < 0.09
    dyes = np.stack((c["turmeric"], c["brick"], c["bottle"], c["wood"]))
    if second:
        dyes = dyes[[2, 1, 2, 0]]
    shade = dyes[q["dye"]] * (0.45 + 0.4 * s.drive + 0.35 * ear.thump * s.drive)
    paint = np.where(mark[:, None], c["clear"] * 0.8, shade[top])
    rgb += paint * (lit * q["breath"] * alive)[:, None]
    rgb *= s.light

    # The lifted ones, on top of everything: dead straight, slow, right across the front
    for lift in q["lifts"]:
        lift[0] += beats / 1.7
        p = min(1.0, lift[0])
        at = (-1.17 + 2.34 * p * p * (3 - 2 * p)) * (1 if lift[2] == 0 else -1)
        axis = 1 if lift[1] else 0  # up or down the front, or from side to side
        d = np.abs(q["xyz"][:, axis] - at)
        bar = (d < 0.2) & q["front"]
        rgb[bar] = 0
        other = q["xyz"][:, 1 - axis]
        band = (np.abs(np.abs(other) - 0.75) < 0.09) | (np.abs(d - 0.17) < 0.03)
        rgb[bar] = np.where(band[bar, None], dyes[q["dye"][lift[3]]], c["clear"]) * (alive * s.hero_light * (0.5 + 0.5 * s.drive))
    q["lifts"][:] = [v for v in q["lifts"][-4:] if v[0] < 1.12]
    np.clip(rgb, 0, 1, out=rgb)
