"""The last sentry on a wall. His torch burns alone at one top corner, over battlements you can barely see.
Each synth stab lifts it, and half a beat later another torch blinks back out of the dark: first from the
corner furthest away, then nearer each time, and every one that answers leaves a coal burning. At the drop
raw white spears of light, a barbed head on a thin shaft, fly along the frame from every corner that
answered to the sentry's. Then he throws them back, then the watch passes from corner to corner. In the
second drop a second sentry stands at the opposite corner and the two of them trade volleys.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "I'm Not Alone - Extended Mix", "artist": "Calvin Harris", "bpm": 131, "seconds": 268}
SWATCHES = {"flame": "#ff5200", "core": "#ffc766", "coal": "#b80a00", "wall": "#a00020", "spear": "#f2f6ff"}
POST = 6  # corners are numbered 0-7: 4 is right, 2 is up, 1 is front
WATCH = (6, 3, 7, 2)  # who has the watch as it's passed on


def setup(cube):
    at = Place(cube)
    ax, ay, az = np.abs(cube.xyz).T
    low = [(v > 0.99) & (v < 1.15) for v in (ax, ay, az)]
    paths = {}
    for a in range(8):
        for b in range(8):
            turns = [d for d in (4, 1, 2) if (a ^ b) & d]
            for way in (0, 1):
                here, idx, far, thin = a, [], [], []
                for n, d in enumerate(turns[::-1] if way else turns):
                    i, along = cube.route(here, here ^ d)
                    keep = (along > 0.0) if n == 0 else (along > 0.11)  # a corner belongs to the edge before it
                    i, along = i[keep], along[keep]
                    here ^= d
                    idx.append(i), far.append(along + n)
                    side = [k for k in (0, 1, 2) if k != (4, 2, 1).index(d)]
                    thin.append(low[side[0]][i] ^ low[side[1]][i])
                if idx:
                    idx, far, thin = np.concatenate(idx), np.concatenate(far).astype(np.float32), np.concatenate(thin)
                    go = np.argsort(far, kind="stable")
                    paths[a, b, way] = (idx[go], far[go], thin[go])
    order = {a: sorted((b for b in range(8) if b != a), key=lambda b: (-bin(a ^ b).count("1"), b)) for a in range(8)}
    x, y, z = at.x, at.y, at.z
    side = np.abs(x) >= np.abs(z)
    along = np.where(side, z, x)
    teeth = (y > 0.9) & at.post.__invert__() & ((along * 3.5 + 0.25) % 1 < 0.5) & ((np.abs(x) > 0.97) | (np.abs(z) > 0.97))
    close = []  # the lights round each corner, all a torch can reach
    for k in range(8):
        i = np.flatnonzero(at.gaps[:, k] < 0.5)
        close.append((i, at.gaps[i, k].astype(np.float32), 30 * at.lane[i], 50 * at.lane[i]))
    return {
        "close": close, "hero": Hero("stab", 320, 1900), "score": Score(), "paths": paths, "order": order,
        "teeth": teeth, "along": along,
        "me": POST, "asked": 0, "blinks": [], "coals": np.zeros(8), "flare": 0.0, "hits": np.zeros(8),
        "spears": [], "throw": 0, "gap": 9.0, "pace": 0.0, "was": 9.0,
    }


def torch(near, size, t):
    """A flame in a corner: hard sided, with tongues that lick along the edges it touches."""
    _, gap, one, two = near
    return gap < size * (0.72 + 0.28 * np.sin(9.0 * t + one) * np.sin(5.3 * t + two))


def add(rgb, near, on, tone):
    rgb[near[0][on]] += tone


def render(f, rgb):
    g, c = f.state, f.colour
    h = g["hero"]
    s = g["score"].follow(f, h)
    ear, beats, storm = s.ear, f.dt / s.span, s.storm
    if not s.drops and f.track:
        storm = 0.0
    if f.discontinuity:
        g["blinks"], g["spears"], g["me"], g["asked"] = [], [], POST, 0
        g["coals"][:] = 0
    alive = min(1.0, 3 * f.energy)
    scene = s.scene % 4
    twin = s.drops > 1
    fighting = storm > 0.3
    t = f.t / s.span * 0.5

    # --- who has the watch ---------------------------------------------------------------
    if fighting and scene == 2:
        g["me"] = WATCH[(ear.beats // 4) % 4]
    elif g["me"] != POST:
        g["me"] = POST
    me, far = g["me"], g["order"][g["me"]]
    g["flare"] *= np.exp(-beats / 0.5)
    g["hits"] *= np.exp(-beats / 0.4)
    g["gap"] += beats

    # --- a stab, and an answer from the dark -------------------------------------------------
    ask = h.note and g["gap"] > (0.45 if fighting else 0.95) or not fighting and ear.beat and ear.beats % 4 == 0 and g["gap"] > 3.5
    if ask and alive > 0.2 and not f.freeze:
        g["gap"], g["flare"] = 0.0, 1.0
        if not fighting:
            g["blinks"] = g["blinks"][-3:] + [[far[g["asked"] % 7], -0.5]]
            g["asked"] += 1
    ember = (1 - storm) * alive
    for one in g["blinks"]:
        one[1] += beats
        if one[1] < 0:
            continue
        near = 3 - bin(one[0] ^ me).count("1")  # 0 is the far corner, 2 is next door
        glow = np.clip((1.1 - one[1]) / 0.5, 0, 1) * ember
        spot = g["close"][one[0]]
        add(rgb, spot, torch(spot, 0.12 + 0.07 * near, t), c["flame"] * (glow * (0.75 + 0.2 * near)))
        add(rgb, spot, spot[1] < 0.05 + 0.03 * near, c["core"] * glow)
        g["coals"][one[0]] = 1.0
    g["blinks"] = [one for one in g["blinks"] if one[1] < 1.1]
    g["coals"] *= np.exp(-beats / 24)
    for k in np.flatnonzero(g["coals"] > 0.1):
        if k != me:
            add(rgb, g["close"][k], g["close"][k][1] < 0.085, c["coal"] * (g["coals"][k] * alive * 0.6))

    # --- the battlements -------------------------------------------------------------------
    built = np.clip(s.opened / 32, 0.25, 1) if s.drive > 0.3 else 1.0
    # He paces: a lamp goes to and fro along the wall, and lights the teeth it passes
    g["pace"] += beats / 8
    lamp = 1.0 - 2 * np.abs(g["pace"] % 2 - 1)
    lit = np.abs(g["along"] - lamp) < 0.16
    teeth = g["teeth"] * (0.16 + 0.34 * ear.thump * s.drive + 0.75 * lit) * built
    rgb += c["wall"] * (teeth * alive * (1 - 0.35 * storm))[:, None]

    # --- spears -----------------------------------------------------------------------------
    away = scene == 1  # he throws them back
    if s.drop:
        g["spears"] = [[k, me, i % 2, 0.0] for i, k in enumerate(far)]
        g["throw"], g["was"] = 0, 0.0
    g["was"] += beats
    if fighting and s.since > 1.2 and (ear.beat or h.note) and g["was"] > 0.42 and not f.freeze:
        g["was"] = 0.0
        n = g["throw"]
        g["throw"] += 1
        if scene == 3 and n % 4 == 0:
            volley = far[1:7]  # all but the furthest, at once
        else:
            volley = (far[n % 7], far[(n + 3) % 7], far[(n + 5) % 7])[: 2 + (n % 2 == 0)]
        for k in volley:
            g["spears"].append([me, k, n % 2, 0.0] if away else [k, me, n % 2, 0.0])
        if twin:
            other = me ^ 7
            k = g["order"][other][(n + 2) % 7]
            g["spears"].append([other, k, n % 2, 0.0] if n % 4 < 2 else [me, other, n % 2, 0.0])
        g["spears"] = g["spears"][-14:]
    hot, tail = np.zeros(f.cube.n, np.float32), np.zeros(f.cube.n, np.float32)
    for one in g["spears"]:
        before = one[3]
        one[3] += beats / 0.5  # edges
        if one[0] == one[1]:
            continue
        idx, dist, thin = g["paths"][one[0], one[1], one[2]]
        long = bin(one[0] ^ one[1]).count("1")
        if before < long <= one[3]:
            g["hits"][one[1]] = 1.0
        i, j = np.searchsorted(dist, (one[3] - 1.7, one[3]))
        idx, dist, thin = idx[i:j], dist[i:j], thin[i:j]
        back = one[3] - dist
        tip = (back > 0) & (back < 0.07) & thin
        barb = (back >= 0.07) & (back < 0.22)
        shaft = (back >= 0.22) & (back < 1.05) & thin
        hot[idx] = np.maximum(hot[idx], tip * 1.0 + barb * 1.0 + shaft * 0.8)
        rest = (back >= 1.05) & (back < 1.7) & thin
        tail[idx] = np.maximum(tail[idx], rest * (1.7 - back) / 0.65)
    g["spears"] = [one for one in g["spears"] if one[3] < bin(one[0] ^ one[1]).count("1") + 1.7]
    show = max(storm, 0.0)
    rgb *= (1 - hot * show)[:, None]
    rgb += c["spear"] * (hot * show)[:, None]
    rgb += c["flame"] * (tail * show)[:, None]
    for k in np.flatnonzero(g["hits"] > 0.05):  # where they land, the fire jumps up
        add(rgb, g["close"][k], g["close"][k][1] < 0.12 + 0.36 * g["hits"][k], c["flame"] * (g["hits"][k] * show * 0.9))
    rgb *= s.light

    # --- his torch ----------------------------------------------------------------------------
    up = max(g["flare"], 0.8 * h.level * h.held)
    for k in ((me, me ^ 7) if twin and fighting else (me,)):
        size = 0.19 + 0.17 * up + 0.10 * storm
        spot = g["close"][k]
        burn = spot[0][torch(spot, size * f.size, t)]
        heart = spot[0][spot[1] < 0.45 * size]
        level = (0.6 + 0.4 * up) * alive * s.hero_light
        rgb[burn] = np.maximum(rgb[burn], c["flame"] * level)
        rgb[heart] = np.maximum(rgb[heart], c["core"] * min(1.0, 1.15 * level))
