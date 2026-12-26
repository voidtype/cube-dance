"""Net curtains down a quiet street. Small lit windows sit on the posts and along the roof, each
veiled in fine white mesh, and one mustard dot slouches round the pavement with his hands in his
pockets.

Windows near him lift the net at one corner, a finger's width, and drop it when he stops to look.
Each guitar note twitches one more curtain, higher notes higher up. The chorus catches them all:
every net flies open on a warm room with a dark nosy head in it, he takes a bow in the middle of
the road, and they all fall shut together. After that they gossip, two sides of the street taking
turns, and by the second chorus the rooms are rose pink and he's skipping.
"""
import numpy as np
from cube_dance.program import Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Freaking Out the Neighborhood", "artist": "Mac DeMarco", "bpm": 143.3, "seconds": 173}
SWATCHES = {"net": "#c9d6ea", "room": "#ffb04a", "rose": "#ff5a78", "mustard": "#e8a800", "dusk": "#2a1a5e"}
PADS = {"caught": Pad("fire", "room"), "look": Pad("fire", "mustard")}
HALF = 0.25  # half a window, metres


def setup(cube):
    xyz = np.asarray(cube.xyz)
    x, y, z = xyz.T
    axis = np.abs(xyz).argmin(axis=1)
    row = np.arange(cube.n)
    along = xyz[row, axis]
    rest = np.array([(1, 2), (0, 2), (0, 1)])[axis]
    one, two = xyz[row, rest[:, 0]] > 0, xyz[row, rest[:, 1]] > 0
    edge = axis * 4 + one * 2 + two
    rng = cube.rng
    window, u, where = np.full(cube.n, -1), np.zeros(cube.n), []
    for e in range(12):
        a, i, j = e // 4, e // 2 % 2, e % 2
        if a != 1 and not (i if a == 0 else j):
            continue  # the pavement
        o = [k for k in range(3) if k != a]
        # no two houses quite alike
        for middle in ((-0.62, 0.42) if e % 2 else (-0.40, 0.66)) if a == 1 else (-0.52, 0.52):
            here = (edge == e) & (np.abs(along - middle) < HALF)
            window[here] = len(where)
            u[here] = (along[here] - middle) / HALF
            p = np.zeros(3)
            p[a], p[o[0]], p[o[1]] = middle, 1.15 * (2 * i - 1), 1.15 * (2 * j - 1)
            where.append(p)
    where = np.array(where)
    idx = np.flatnonzero(window >= 0)
    # the pavement as one loop, 0 to 4 sides
    side = np.where(np.abs(z) > np.abs(x), np.where(z > 0, 0, 2), np.where(x > 0, 1, 3))
    step = np.choose(side, [x, -z, -x, z]) / 2.6 + 0.5
    path = (side + np.clip(step, 0, 1)) % 4
    street = np.flatnonzero(y < -0.95)
    n = len(where)
    return {
        "hero": Hero("lead", 330, 1100), "score": Score(fade=False), "rng": rng, "n": n, "where": where,
        "idx": idx, "win": window[idx], "u": u[idx].astype(np.float32),
        "thread": (np.round(along[idx] / 0.0167).astype(int) % 3 != 0), "order": rng.random(n),
        "street": street, "path": path[street].astype(np.float32), "low": y[street].astype(np.float32),
        "open": np.zeros(n), "speed": np.zeros(n), "peek": np.zeros(n), "side": np.ones(n),
        "home": np.zeros(n), "clock": 0.0, "walk": 0.35, "beat": 0, "pace": 0.0, "look": 9.0, "show": 99.0,
        "scene": 0, "head": np.zeros(n), "rose": 0.0,
    }


def spot(p):
    """Where on the ground a place on the pavement is."""
    k, r = int(p) % 4, (p % 1 - 0.5) * 2.6
    return np.array([(r, 1.3), (1.3, -r), (-r, -1.3), (-1.3, r)][k])


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st["peek"][:] = st["open"][:] = st["speed"][:] = 0
        st["show"], st["look"] = 99.0, 9.0
    st["clock"] = (st["clock"] + beats) % 4096
    chorus = s.storm > 0.7
    caught = s.drop or chorus and s.scene != st["scene"] and s.since > 24 or f.pad["caught"].pressed
    st["scene"] = s.scene
    if caught:
        st["show"] = 0.0
    before = st["show"]
    st["show"] = min(99.0, before + beats)
    all_out = st["show"] < 7.5
    late = s.drops > 1

    # --- him ---
    if s.ear.beat:
        st["beat"] += 1
        if st["beat"] % 24 == 20 and not all_out:
            st["look"] = 0.0
    if f.pad["look"].pressed:
        st["look"] = 0.0
    st["look"] += beats
    looking = st["look"] < 2.5
    slouch = 0.6 + 0.4 * np.cos(st["clock"] * 2 * np.pi)
    pace = 0.0 if looking or 1.5 < st["show"] < 7.5 else (0.26 if chorus and late else 0.13) * slouch
    if f.energy < 0.04:
        pace *= 0.4
    st["pace"] += (pace - st["pace"]) * (1 - np.exp(-beats / 0.15))
    st["walk"] = (st["walk"] + st["pace"] * beats) % 4
    him = spot(st["walk"])
    away = np.linalg.norm(st["where"][:, [0, 2]] - him, axis=1)

    # --- who is home, and who's peeking ---
    turn = st["beat"] // 16
    home = ((st["order"] + 0.38 * turn) % 1.0 < (0.62 if s.drive > 0.5 else 0.4)) | (away < 0.9) | (st["show"] < 10)
    st["home"] += (home - st["home"]) * (1 - np.exp(-beats / 0.25))
    st["peek"] *= np.exp(-beats / 0.9)
    if h.note and not looking and not all_out:
        near = np.argsort(away)[:8]
        near = near[np.argsort(st["where"][near, 1] + 0.01 * away[near])]
        k = near[min(7, int(np.clip(h.pitch, 0, 0.999) * 8))]
        st["peek"][k], st["home"][k], st["side"][k] = 1.0, 1.0, 1 if st["rng"].random() < 0.5 else -1
    want = np.where(st["peek"] > 0.25, 0.30 + 0.25 * st["peek"], 0.0)
    want = np.maximum(want, np.where(away < 1.35, 0.17, 0.0))
    heads = np.zeros(st["n"])
    if looking:
        want[:] = 0.0
    elif chorus and not all_out:  # over the road and back
        talk = (st["where"][:, 0] + st["where"][:, 2] > 0) == (st["beat"] // 2 % 2 == 0)
        if late:  # the gossip runs along behind him
            talk = away < 1.9
        want = np.where(talk, np.maximum(want, 0.62), want)
        heads = talk * 1.0
    if all_out:
        want = np.where(away < st["show"] * 6, 1.0, want)
        heads[:] = st["show"] > 0.5
    # nets fly up fast, and swing once when they drop
    pull = (want - st["open"]) * 90 - st["speed"] * 13
    small = min(beats, 0.08)
    st["speed"] += pull * small
    st["open"] = np.clip(st["open"] + st["speed"] * small, 0, 1)
    st["head"] += (heads - st["head"]) * (1 - np.exp(-beats / 0.15))
    st["rose"] += ((chorus and late) - st["rose"]) * (1 - np.exp(-beats / 2))

    # --- the windows ---
    win, u = st["win"], st["u"]
    drawn = u * st["side"][win]
    bare = np.clip((drawn - (1 - 2 * st["open"][win])) / 0.08 + 0.5, 0, 1) * (st["open"][win] > 0.03)
    folds = 0.72 + 0.28 * np.sin(u * 8 + 1.2 * np.sin(st["clock"] * 0.4 + win) + win)
    net = (1 - bare) * folds * np.where(st["thread"], 0.30, 0.06)
    turned = np.sign(st["where"][:, 0] * him[1] - st["where"][:, 2] * him[0]) * 0.22  # every head turns after him
    nod = turned + 0.10 * np.sin(st["clock"] * np.pi + st["order"] * 6)
    face = np.clip((0.34 - np.abs(u - nod[win])) / 0.08 + 0.5, 0, 1) * st["head"][win]
    bars = np.clip((np.abs(u) - 0.88) / 0.05, 0, 1)
    room = c["room"] * (1 - st["rose"]) + c["rose"] * st["rose"]
    warm = bare * (0.85 + 0.15 * s.ear.thump) * (1 - 0.97 * face) * (1 - 0.6 * bars)
    lit = st["home"][win]
    part = (net * lit)[:, None] * c["net"] + ((warm + 0.10 * (1 - bare)) * lit)[:, None] * room
    rgb[st["idx"]] += part

    # --- the pavement: his shadow, then the man himself ---
    gap = (st["path"] - st["walk"] + 2) % 4 - 2
    low = st["low"]
    shade = np.clip(1 + gap / 0.42, 0, 1) * (gap < 0)
    big = 0.055 * f.size
    height, bright = 9.0, 0.95
    if 2 < st["show"] < 7:  # the bow: down he goes, arms out, and up again
        bow = np.sin(np.pi * np.clip((st["show"] - 2) / 4.5, 0, 1))
        big, height = big + 0.13 * bow, -0.95 - 0.28 * bow
    elif looking:
        big, bright = big * 1.25, 1.15
    body = np.clip((big - np.abs(gap)) / 0.008 + 0.5, 0, 1) * (low < height)
    light = np.zeros((len(gap), 3), np.float32)
    light += (0.5 * shade * (1 - body))[:, None] * c["dusk"]
    light += (body * bright)[:, None] * c["mustard"]
    if all_out and st["show"] > 0.8:  # hats thrown at his feet
        toss = np.clip(1.5 - np.abs(np.abs(gap) - 0.16 - 0.11 * (st["show"] - 0.8)) / 0.018, 0, 1)
        light += (0.8 * toss)[:, None] * room
    rgb[st["street"]] += light
