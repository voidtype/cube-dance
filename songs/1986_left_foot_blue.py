"""A party mat game of tangled limbs. Big flat spots of red, yellow, blue and green sit round the front of the
frame and the floor, and a white spinner ticks round them. Every vocal chop stops it on a spot: a long bare
apricot arm or leg stretches out of an impossible corner, bends at the joints and slaps down on it, and the
others have to hold on, trembling. At the drop the lot falls in one heap, except for one leg up the front post
with its foot still on blue. Chops throw an arm out of the pile and it flops back. The second drop has the mat
on the ceiling, so the heap falls up.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "MY BODY", "artist": "JEV", "bpm": 130, "seconds": 97}
SWATCHES = {"red": "#ff1408", "yellow": "#ffc400", "blue": "#0038ff", "green": "#00c22a",
            "apricot": "#ff8a4a", "tan": "#d8562a", "white": "#fff4e6"}
RING = (1, 3, 7, 5)  # the front corners, clockwise as the crowd sees them
SPOTS = ("red", "yellow", "blue", "green")
LONG = 0.95  # a limb, in edges


def _add(rgb, colour, light):
    """Add one colour where there's light, and leave the rest alone."""
    i = np.flatnonzero(light)
    rgb[i] += np.multiply.outer(light[i].astype(np.float32), np.asarray(colour, np.float32))


def _leg(cube, out, a, b, base, skip=0.0):
    """Write how far each light on the edge a to b is from the hand, starting part of the way along."""
    idx, p = cube.route(a, b)
    d = base + p - skip
    ok = d > -0.09
    out[idx[ok]] = np.minimum(out[idx[ok]], d[ok])


def _limbs(cube, a, b, u):
    """Every way a limb can come to the spot that is u of the way from a to b."""
    found = []
    for near, far, gone in ((a, b, u), (b, a, 1 - u)):
        for t in (4, 2, 1):
            r = near ^ t
            if r == far:
                continue
            for t2 in (4, 2, 1):
                if t2 == t:
                    continue
                d = np.full(cube.n, 99.0, np.float32)
                _leg(cube, d, far, near, 0.0, 1 - gone)
                _leg(cube, d, near, r, gone)
                _leg(cube, d, r, r ^ t2, gone + 1)
                i = np.flatnonzero(d <= LONG)
                found.append((i, d[i]))
    return found


def setup(cube):
    at = Place(cube)
    c = cube.corner_xyz
    spot, ways = [], []
    for i in range(4):
        a, b = RING[i], RING[(i + 1) % 4]
        for u in (0.0, 1 / 3, 2 / 3):
            gap = np.linalg.norm(cube.xyz - (c[a] + (c[b] - c[a]) * u), axis=1)
            spot.append(np.clip((0.31 - gap) / 0.03, 0, 1))
            ways.append(_limbs(cube, a, b, u))
    floor = []
    for a, b in ((5, 4), (4, 0), (0, 1)):
        for u in (0.25, 0.75):
            gap = np.linalg.norm(cube.xyz - (c[a] + (c[b] - c[a]) * u), axis=1)
            floor.append(np.clip((0.31 - gap) / 0.03, 0, 1))
    turn = (np.arctan2(at.x, at.y) + 3 * np.pi / 4) / (2 * np.pi) % 1.0 * 12  # spots round the front, from bottom left
    lean = 2.1 * at.x + 1.3 * at.z + 4.6 * at.up + 0.9 * at.lane
    return {"hero": Hero("voice", 300, 1400), "score": Score(), "at": at, "mat": np.array(spot + floor, np.float32).T.copy(), "ways": ways, "turn": turn[at.z > 0.72], "front": np.flatnonzero(at.z > 0.72), "lean": lean,
            "limbs": [], "hand": 0.0, "stop": 9.0, "called": 0, "heap": 0.0, "jolt": 0.0, "throw": [], "who": 0,
            "flare": np.zeros(12), "shake": 0.0, "roll": 0.0,
            "left": at.post & (at.x < 0) & (at.z > 0), "right": at.post & (at.x > 0) & (at.z > 0),
            "gone": [np.linalg.norm(cube.xyz - c[i], axis=1) for i in range(8)]}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    dt, beats, alive = f.dt, f.dt / s.span, min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["limbs"], st["throw"] = [], []
        st["flare"][:] = 0
        st["heap"] = 0.0
    paint = np.array([c[n] for n in SPOTS])
    skins = (c["apricot"], c["tan"])
    st["jolt"] = 1.0 if s.ear.beat else st["jolt"] * np.exp(-beats / 0.35)
    st["flare"] *= np.exp(-beats / 0.9)
    st["stop"] += beats
    st["shake"] += beats * 6
    heap_on = s.since < 24 or s.storm > 0.6
    st["heap"] += (heap_on - st["heap"]) * (1 - np.exp(-beats / (0.12 if heap_on else 1.0)))
    heap = st["heap"]
    game = 1 - heap

    # The spinner runs round the front and waits a moment on whatever it called
    if st["stop"] > 0.45:
        st["hand"] = (st["hand"] + beats * 3.0) % 12
    if s.drop:
        st["limbs"], st["throw"] = [], []
    if h.note and not heap_on:
        held = [one["k"] for one in st["limbs"] if one["go"]]
        k = int(round(st["hand"])) % 12
        while k in held:
            k = (k + 1) % 12
        st["hand"], st["stop"], st["called"] = float(k), 0.0, k
        st["flare"][k] = 1.0
        ways = st["ways"][k]
        st["limbs"].append({"k": k, "d": ways[int(f.cube.rng.integers(len(ways)))], "out": 0.0, "go": True, "skin": st["who"] % 2})
        st["who"] += 1
        keep = [one for one in st["limbs"] if one["go"]]
        for one in keep[:-2]:
            one["go"] = False  # only so many arms and legs
    elif h.note:
        st["throw"] = st["throw"][-1:] + [[0.0, st["who"] % 3]]
        st["who"] += 1

    # --- the mat ---------------------------------------------------------------
    if game > 0.02:
        glow = 0.42 + 0.20 * st["jolt"] * s.drive
        level = np.full(18, 0.32)
        level[:12] = glow + 0.8 * st["flare"]
        tint = paint[np.arange(18) % 4] * (level * game * alive)[:, None]
        rgb += st["mat"] @ tint.astype(np.float32)
    # the spinner, a hard white block with its tail
    if game > 0.05:
        off = (st["turn"] - st["hand"] + 6) % 12 - 6
        ptr = (np.abs(off) < 0.30) * 0.9 + ((off < -0.5) & (off > -0.72)) * 0.5
        rgb[st["front"]] += np.multiply.outer(ptr * (st["stop"] > 0.45) * game * alive * (0.5 + 0.5 * s.drive), c["white"]).astype(np.float32)

    # --- the heap ---------------------------------------------------------------
    over = s.drops % 2 == 0 and s.drops > 0  # the second one falls up
    up = 1 - g.up if over else g.up
    if heap > 0.02:
        fall = min(1.0, (s.since / 1.0) ** 2)
        high = 0.15 + 0.05 * np.sin(3.1 * g.x + 2 * g.z) + 0.05 * st["jolt"]
        pile = np.clip((high * (0.3 + 0.7 * fall) - up) * 40, 0, 1)
        st["roll"] += beats * 0.12 + 0.25 * (s.ear.beat)
        i = np.flatnonzero(pile)
        band = (st["lean"][i] + 0.6 * np.floor(st["roll"])) % 3.0
        seam = (band % 1.0) < 0.55  # a dark crease between one limb and the next
        skin = np.array([c["apricot"], c["tan"], c["apricot"] * 0.55], np.float32)[band.astype(int)]
        sock = g.lane[i] > 0.80
        skin[sock] = paint[g.run[i][sock] % 4] * 1.3
        rgb[i] += skin * (pile[i] * seam * (0.40 + 0.40 * st["jolt"]) * heap * alive).astype(np.float32)[:, None]
        # limbs still on their way down in the first beat
        if s.since < 1.2:
            low = 1 - fall
            drop = (np.abs(up - low - 0.12 * g.lane) < 0.13) & g.post
            _add(rgb, c["apricot"], drop * 1.0)

    rgb *= s.light
    if heap < 0.5:
        rgb *= 1 - 0.30 * h.shine

    # --- arms and legs -------------------------------------------------------------
    strain = sum(one["go"] for one in st["limbs"])
    still = []
    for n, one in enumerate(st["limbs"]):
        one["out"] = min(1.0, one["out"] + beats / 0.40) if one["go"] else one["out"] - beats / 0.6
        if one["out"] <= 0:
            continue
        still.append(one)
        reach = 1 - (1 - one["out"]) ** 2
        i, d = one["d"]
        edge = LONG * (1 - reach) - 0.09
        slip = 0.03 * (strain - 1) * np.sin(st["shake"] + 2 * n) * one["go"]
        on = d >= edge + slip
        i, d = i[on], d[on]
        joint = 1 - 0.85 * (np.abs(d - 0.60) < 0.05)  # elbow or knee
        new = one is st["limbs"][-1]
        light = joint * (0.34 + 0.34 * new + 0.10 * st["jolt"] * s.drive)
        tone = np.multiply.outer(light, skins[one["skin"]])
        palm = d < edge + slip + 0.26  # a hand or a foot takes the colour of its spot
        tone[palm] = paint[one["k"] % 4] * (0.75 + 0.45 * new)
        nails = d < edge + slip + 0.07
        tone[nails] = c["white"] * (0.5 + 0.5 * new)
        fade = game * s.hero_light * alive
        rgb[i] = rgb[i] * (1 - fade) + (tone * fade).astype(np.float32)  # it lies on top of what's under it
    st["limbs"] = still

    if heap > 0.02:
        # One foot is still on blue. It changes post every eight bars.
        side = s.scene % 2
        post = st["left"] if side else st["right"]
        foot = (1 if side else 5) if over else (3 if side else 7)
        gap = st["gone"][foot]
        leg = post & (up > 0.16)
        knee = 1.0 * (np.abs(up - 0.56) > 0.03)
        rgb *= (1 - 0.9 * leg * heap)[:, None]
        _add(rgb, c["apricot"], leg * (gap > 0.45) * knee * (0.60 + 0.30 * st["jolt"]) * heap * s.hero_light * alive)
        disc = gap < 0.42 + 0.22 * st["jolt"] + 0.10 * h.shine
        rgb *= (1 - disc * heap)[:, None]
        _add(rgb, c["blue"], disc * heap * 1.15 * s.hero_light * alive)
        _add(rgb, c["white"], (gap < 0.16) * heap * 0.7 * s.hero_light * alive)
        # A chop throws an arm out of the pile: up the other post, along the far beam, or up behind
        rest = []
        for one in st["throw"]:
            one[0] += beats
            t = one[0] / (1.5 if h.on else 1.2)
            if t >= 1:
                continue
            rest.append(one)
            high = 0.24 + 0.62 * np.sin(np.pi * t ** 0.6)
            other = st["right"] if side else st["left"]
            where = other if one[1] != 2 else g.post & (g.z < 0)
            arm = where & (up < high) & (up > high - 0.42)
            hand = where & (np.abs(up - high) < 0.11)
            _add(rgb, c["tan"], arm * 0.8 * heap * s.hero_light * alive)
            rgb[hand] = paint[(0, 1, 3)[one[1]]] * (1.2 * heap * s.hero_light * alive)
        st["throw"] = rest
    np.clip(rgb, 0, 1, out=rgb)
