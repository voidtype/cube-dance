"""Seven bramble canes, one for each note of the riff: dark green stems, with blood red kept for thorns and hits.
A lone white dot paces the front of the floor. Each note throws a thorny cane up one side of the cube, over the top
and down, till its tip stabs the floor and roots, and the dot has less room to pace. With seven rooted it's caged,
until eight bars are up, the cage falls and the riff starts building it again. When the guitars break loose the dot
walks straight out and canes snap wherever it goes.

Before the chorus nearly all of it withers: two thin stems creep up one post while the dot walks in the dark. The
drop shoots brambles out of the floor and slams the cage shut, post after post inside a beat, white thorns bursting
along them, and then its sides swing open and shut on the kick. After that the guitars find the cage torn: four
broken stumps with white ends, and the dot climbing out over the top."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "1-01 The White Stripes - Seven Nation Army", "artist": "", "bpm": 123.21, "seconds": 257}
SWATCHES = {"stem": "#0b8f2c", "blood": "#e00012", "sap": "#ff3a20", "white": "#ffffff"}
# Corner to corner: up, over the top one way or another, and down
WAYS = ((1, 3, 7, 5), (4, 6, 2, 0), (5, 7, 3, 2, 0), (0, 2, 3, 1), (4, 6, 7, 3, 1), (1, 3, 2, 6, 4), (5, 7, 6, 4))
# The cage: its posts in order round the cube, and the rail over each side, from one post to the next
POSTS = ((1, 3), (5, 7), (4, 6), (0, 2))
RAILS = ((3, 7), (7, 6), (6, 2), (2, 3))
SLAM = (1, 0, 2, 3)                    # the order the posts go up in, the nearest first
STUMPS = (0.62, 0.86, 0.40, 0.70)      # how much of each post is left once it's torn
ESCAPE = (5, 7, 3, 2, 6, 7, 5, 1)      # over the top and down again


def cane(cube, way, number):
    lights, metres, own, thorn = [], [], [], []
    for leg, (a, b) in enumerate(zip(way, way[1:])):
        idx, along = cube.route(a, b)
        axis = (4, 2, 1).index(a ^ b)
        off = np.delete(cube.xyz[idx] - np.sign(cube.corner_xyz[a]) * 1.15, axis, axis=1)
        strand = (off[:, 0] > 0) * 2 + (off[:, 1] > 0)
        # it winds round the frame: a different side of the truss on every edge
        mine = strand == (number * 3 + leg * 2 + 1) % 4
        m = 2.6 * (leg + along)
        spike = (m * 2.1 + 0.13 * number) % 1.0 < 0.10 + 0.05 * (np.abs(off).sum(axis=1) < 0.3)
        keep = mine | spike
        lights.append(idx[keep]), metres.append(m[keep]), own.append(mine[keep]), thorn.append(spike[keep])
    idx, m, own, thorn = (np.concatenate(v) for v in (lights, metres, own, thorn))
    return {"idx": idx, "m": m.astype(np.float32), "long": 2.6 * (len(way) - 1),
            "xyz": cube.xyz[idx].astype(np.float32),
            "few": cube.xyz[idx][::14].astype(np.float32), "own": own.astype(np.float32), "spine": (thorn & ~own).astype(np.float32),
            "head": -1.0, "cut": None, "gone": 0.0, "hot": 9.0}


def bramble(cube, a, b, number):
    """One bar of the cage: two thin stems, and thorns all the way round it."""
    idx, along = cube.route(a, b)
    axis = (4, 2, 1).index(a ^ b)
    off = np.delete(cube.xyz[idx] - np.sign(cube.corner_xyz[a]) * 1.15, axis, axis=1)
    strand = (off[:, 0] > 0) * 2 + (off[:, 1] > 0)
    stem = (strand == number % 4) | (strand == 3 - number % 4)
    thorn = (along * 7 + 0.31 * strand) % 1.0 < 0.17
    keep = stem | thorn
    return {"idx": idx[keep], "m": along[keep].astype(np.float32), "stem": (stem & ~thorn)[keep].astype(np.float32),
            "one": ((strand == number % 4) & ~thorn)[keep].astype(np.float32), "thorn": thorn[keep].astype(np.float32)}


def chorus(track, span):
    """Beats to the next chorus, and whether there has been one. The deck knows, if there is a deck."""
    if track is None or track.elapsed is None or not track.phrases:
        return 999.0, False
    starts = [p.time - track.elapsed for p in track.phrases if p.kind == "chorus"]
    return min((v / span for v in starts if v > 0), default=999.0), any(v <= 0 for v in starts)


class Dot:
    """Strides along the edges, half an edge a beat, and never turns straight back."""

    def __init__(self, cube, rng):
        self.corner, self.rng = np.asarray(cube.corner_xyz), rng
        self.home(1, 5)

    def home(self, a, b):
        self.a, self.b, self.half, self.step = a, b, 1, 1.0

    def stride(self):
        self.half += 1
        self.step = 0.0
        if self.half >= 2:
            turns = [self.b ^ d for d in (4, 2, 1) if self.b ^ d != self.a]
            self.a, self.b, self.half = self.b, int(turns[int(self.rng.integers(2))]), 0

    def climb(self, count):
        """Go where it's told instead: half an edge a beat round the way out."""
        i = count // 2 % len(ESCAPE)
        self.a, self.b, self.half, self.step = ESCAPE[i], ESCAPE[(i + 1) % len(ESCAPE)], count % 2 + 1, 0.0

    def at(self, beats):
        self.step = min(1.0, self.step + beats / 0.45)
        go = 1 - (1 - self.step) ** 3
        here = (self.half - 1 + go) / 2
        if here < 0:  # still arriving at the corner
            here = 0.0
        a, b = self.corner[self.a], self.corner[self.b]
        return a + (b - a) * here


def setup(cube):
    x, y, z = cube.xyz.T
    return {"hero": Hero("bass", 70, 260), "score": Score(), "at": Place(cube),
            "canes": [cane(cube, w, i) for i, w in enumerate(WAYS)],
            "posts": [bramble(cube, a, b, i) for i, (a, b) in enumerate(POSTS)],
            "rails": [bramble(cube, a, b, i + 1) for i, (a, b) in enumerate(RAILS)],
            "mode": "", "up": np.zeros(4), "over": np.zeros(4), "beat": 0, "shut": 99.0, "sprout": 0.0, "hurt": 0.0, "next": 0, "pulse": 0,
            "dots": [Dot(cube, cube.rng), Dot(cube, cube.rng)], "prints": [], "xyz": cube.xyz.astype(np.float32),
            "guitar": 0.0, "slow": 0.0, "wild": False, "wait": False, "times": 0, "pace": 0.0, "way": 1.0,
            "out": 0.0, "burst": 0.0, "stab": [], "floor": y < -0.95, "front": (y < -0.95) & (z > 0.95), "rest": 9.0}


def guitars(f, st):
    """How much of the sound is loud guitar and cymbals, against the bass line. No level needed."""
    wave = f.audio.wave
    if wave is None or len(wave) < 64:
        now = 0.36 if f.state["score"].storm > 0.5 else 0.14
    else:
        mono = np.asarray(wave).mean(axis=1)
        spec = np.square(np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)))
        high, low = np.sqrt(spec[70:400].sum()), np.sqrt(spec[9:50].sum())
        now = float(high / (high + low + 0.05))
    st["guitar"] += (now - st["guitar"]) * (1 - np.exp(-f.dt / 0.55))
    st["slow"] += (now - st["slow"]) * (1 - np.exp(-f.dt / 1.6))


def snap(one, where):
    """Break a cane at the point nearest to somewhere."""
    if one["head"] > 0.4 and one["cut"] is None:
        gap = np.square(one["xyz"] - where).sum(axis=1)
        one["cut"], one["gone"] = float(one["m"][gap.argmin()]), 0.0


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    canes, dots = st["canes"], st["dots"]
    if f.discontinuity:
        for one in canes:
            one.update(head=-1.0, cut=None)
        st["prints"].clear(), st["stab"].clear()
        st.update(mode="", up=np.zeros(4), over=np.zeros(4), sprout=0.0)
        st.update(wild=False, wait=False, next=0, guitar=0.0, slow=0.0, out=0.0)
    guitars(f, st)
    alive = min(1.0, 3 * f.energy)

    # --- the guitars break loose, or calm down ---------------------------------------------------
    if not st["wild"] and (s.opened > 12 and st["guitar"] > 0.31 and st["slow"] > 0.215 or s.drop):
        st["wait"] = True
    if st["wild"] and st["slow"] < 0.23 and s.since > 16:
        st["wild"] = False
        for d in dots:
            d.home(1, 5)
        for one in canes:
            snap(one, np.array([0, 1.3, 0]))
        st["next"] = 0
    out = st["wait"] and (ear.beat or s.drop)
    if out or (s.drop and st["wild"]):
        if out:
            st["times"] += 1
            dots[0].home(1, 5), dots[1].home(4, 0)
        st["wild"], st["wait"], st["burst"] = True, False, 1.0
        for i, one in enumerate(canes):  # every cane is there, and most of them go at once
            one.update(head=one["long"], cut=None, hot=0.0)
            if i % 2 == 0 and (out or i < 3):
                snap(one, dots[0].at(0) + np.array([0, 0.4 * i, 0]))
    wild = st["wild"]
    # --- which picture the loud part gets ------------------------------------------------------------
    coming, been = chorus(f.track, s.span)
    was = st["mode"]
    if s.drop:
        st["mode"], st["shut"], st["beat"] = "cage", 0.0, 0
        st["up"][:], st["over"][:] = 0.0, 0.0
    elif was == "cage" and (wild or s.since < 16):
        pass
    elif coming < 40 and (wild or was == "strip"):
        st["mode"] = "strip"
    elif wild and (been or s.drops):
        st["mode"] = "torn"
    else:
        st["mode"] = ""
    mode = st["mode"]
    if mode == "torn" and was != mode:
        st["beat"], st["up"][:] = 0, 0.0
    if mode and mode != was:                 # the canes go: withered, or it's another cage now
        for one in canes:
            if mode == "strip":
                snap(one, np.array([one["xyz"][0, 0], 1.3, one["xyz"][0, 2]]))
            else:
                one.update(head=-1.0, cut=None)
        st["stab"].clear()
    st["shut"] += beats
    st["hurt"] = 1.0 if h.note else st["hurt"] * np.exp(-beats / 0.5)
    st["out"] += (wild - st["out"]) * (1 - np.exp(-beats / 0.3))
    st["burst"] *= np.exp(-beats / 0.8)

    # --- the riff throws canes --------------------------------------------------------------------
    rooted = sum(o["head"] >= o["long"] and o["cut"] is None for o in canes)
    st["rest"] += beats
    if ear.beat and not wild and s.opened % 32 == 0:  # the cage falls, and it all starts again
        for one in canes:
            snap(one, np.array([one["xyz"][0, 0], 1.3, one["xyz"][0, 2]]))
        st["next"] = 0
        st["rest"] = -1.5
    if h.note and not mode and st["rest"] > (0.25 if wild else 0.8) and f.energy > 0.06:
        st["rest"] = 0.0
        free = [i for i in range(7) if canes[(st["next"] + i) % 7]["head"] < 0]
        if free:
            i = (st["next"] + free[0]) % 7
            canes[i].update(head=0.0, cut=None, hot=0.0)
            st["next"] = i + 1
            if wild and len(free) > 3:
                canes[(i + 3) % 7].update(head=0.0, cut=None, hot=0.0) if canes[(i + 3) % 7]["head"] < 0 else None
        else:  # all seven are up: the note runs through one of them
            canes[st["pulse"] % 7]["hot"] = 0.0
            st["pulse"] += 1
    walkers = (dots[:1] if mode else dots[:2 if st["times"] % 2 == 0 else 1]) if wild else []
    if ear.beat:
        st["beat"] += 1
        for d in walkers:
            d.climb(st["beat"] - 1) if mode == "torn" else d.stride()
    places = [d.at(beats) for d in walkers]
    for number, one in enumerate(canes):
        if one["head"] < 0:
            continue
        m = one["m"]
        one["hot"] += beats
        was = one["head"]
        one["head"] = min(one["long"], was + beats * one["long"] / (0.9 if not wild else 0.5))
        if was < one["long"] <= one["head"]:
            st["stab"].append([0.0, WAYS[number][-1]])
        for place in places:
            if one["cut"] is None and one["head"] >= one["long"]:
                if np.square(one["few"] - place.astype(np.float32)).sum(axis=1).min() < 0.07:
                    snap(one, place.astype(np.float32))
        up = m < one["head"]
        tip = np.clip(1 - (one["head"] - m) / 0.5, 0, 1) * up * (one["head"] < one["long"])
        fresh = np.exp(-one["hot"] / (0.7 if not wild else 1.4))
        run = np.clip(1.4 - np.abs(m - one["hot"] * one["long"] / 0.9) / 0.8, 0, 1) * (one["head"] >= one["long"])
        stem = one["own"] * up * np.float32((0.42 if wild else 0.20) + (0.14 if wild else 0.08) * ear.thump)
        glow = one["own"] * np.float32(0.6 * fresh) + one["spine"] * np.float32((0.55 if wild else 0.25) + 0.75 * fresh)
        glow = np.maximum(glow, run * 1.1) * up
        ends = 0.0
        if one["cut"] is not None:
            one["gone"] += beats
            back = np.abs(m - one["cut"]) - one["gone"] * 2.4 - 0.18  # metres from the cut end
            ends = np.clip(1 - np.abs(back - 0.16) / 0.30, 0, 1) * (back > 0)
            glow, stem = glow * (back > 0) * 1.25, stem * (back > 0)
            if back.max() <= 0:
                one["head"], one["cut"] = -1.0, None
                continue
        light = c["stem"] * (stem * (1 - np.minimum(glow, 1)))[:, None] + c["blood"] * np.minimum(glow, 1.15)[:, None] + c["sap"] * tip[:, None]
        light += c["white"] * np.minimum(1.0, 0.95 * ends + 0.35 * tip)[:, None]
        rgb[one["idx"]] = np.maximum(rgb[one["idx"]], light * alive)

    # --- before the chorus: two thin stems creep up one post, and nothing else grows
    st["sprout"] += ((mode == "strip") - st["sprout"]) * (1 - np.exp(-beats / (1.5 if mode == "strip" else 0.1)))
    if st["sprout"] > 0.02:
        one = st["posts"][1]
        for part, lag in ((one["one"], 0.0), (one["stem"] - one["one"], 0.22)):
            top = max(0.12, 1.02 - coming / 42 - lag)
            tip = np.clip(1 - np.abs(one["m"] - top) / 0.03, 0, 1) * part
            grown = (one["m"] < top) * part
            rgb[one["idx"]] += (c["stem"] * grown[:, None] * 0.6 + c["sap"] * tip[:, None]) * np.float32(st["sprout"])
        prick = one["thorn"] * (one["m"] < 1.0 - coming / 42)
        rgb[one["idx"]] += c["blood"] * (prick * np.float32(0.9 * st["hurt"] * st["sprout"]))[:, None]

    # --- the drop: the cage slams shut post by post, then its sides swing on the kick
    if mode == "cage":
        shut, n = st["shut"], st["beat"]
        turn = n % 4 if n // 8 % 2 == 0 else -n % 4
        white = np.exp(-shut / 1.6)
        for i in range(4):
            if shut < 4:
                goal, rail = shut > SLAM[i] * 0.22, shut > 0.75
            else:                              # two sides open: the post between them drops, with both their rails
                goal, rail = i != (turn + 1) % 4, i not in (turn, (turn + 1) % 4)
            st["up"][i] += (goal - st["up"][i]) * (1 - np.exp(-beats / (0.07 if goal else 0.16)))
            st["over"][i] += (rail - st["over"][i]) * (1 - np.exp(-beats / (0.10 if rail else 0.16)))
            for one, high, middle in ((st["posts"][i], st["up"][i], 0), (st["rails"][i], st["over"][i], 1)):
                if high < 0.03:
                    continue
                m = one["m"] if not middle else 2 * np.minimum(one["m"], 1 - one["m"])  # rails close from both ends
                there = m < high * 1.04
                tip = np.clip(1 - np.abs(m - high) / 0.08, 0, 1) * (high < 0.95)
                hot = one["thorn"] * there * np.float32(0.55 + 0.45 * ear.thump)
                light = c["stem"] * (one["stem"] * there * np.float32(0.62 + 0.30 * ear.thump + 0.4 * white))[:, None]
                light += c["blood"] * (hot * (1 - white) + 0.8 * tip)[:, None]
                light += c["white"] * np.minimum(1.0, one["thorn"] * there * np.float32(white) + tip * np.float32(0.6 * white))[:, None]
                rgb[one["idx"]] = np.maximum(rgb[one["idx"]], light * np.float32(alive))

    # --- the last loud part: the cage torn open, broken stumps with white ends
    if mode == "torn":
        for i, one in enumerate(st["posts"]):
            st["up"][i] += (STUMPS[i] - st["up"][i]) * (1 - np.exp(-beats / 0.3))
            high = st["up"][i] + 0.05 * ear.thump * (1 if i % 2 else -1)
            split = np.where(one["one"] > 0, high, high * 0.72)     # its two stems tore at different heights
            there = one["m"] < split
            end = np.clip(1 - (split - one["m"]) / 0.10, 0, 1) * there * one["stem"]
            light = c["stem"] * (one["stem"] * there * np.float32(0.50 + 0.30 * ear.thump))[:, None]
            light += c["blood"] * (one["thorn"] * (one["m"] < high * 0.72) * np.float32(0.25 + 0.75 * st["hurt"]))[:, None]
            light += c["white"] * (end * np.float32(0.35 + 0.65 * ear.crack))[:, None]
            rgb[one["idx"]] = np.maximum(rgb[one["idx"]], light * np.float32(alive))

    # A tip goes into the ground: the corner it hits flares
    for one in st["stab"]:
        one[0] += beats
        rgb[f.cube.corner[one[1]]] += (0.7 * c["blood"] + 0.3 * c["sap"]) * (np.exp(-one[0] / 0.35) * alive)
    st["stab"] = [v for v in st["stab"] if v[0] < 2][-5:]
    rgb *= s.light

    # --- the white dot ------------------------------------------------------------------------------
    xyz, show = st["xyz"], s.hero_light * alive
    if ear.beat:
        st["way"] = -st["way"]
    room = 0.92 - 0.13 * rooted
    st["pace"] += (st["way"] * room - st["pace"]) * (1 - np.exp(-beats / 0.22))
    if st["out"] < 0.95:
        jitter = 0.05 * h.level * (rooted >= 6) * np.sin(40 * f.t)
        gap = np.abs(xyz[:, 0] - st["pace"] - jitter) * st["front"] + 9 * ~st["front"]
        rgb += c["white"] * (np.clip((0.17 - gap) * 25, 0, 1) * show * (1 - st["out"]))[:, None]
    for i, place in enumerate(places):
        gap = np.sqrt(np.square(xyz - place.astype(np.float32)).sum(axis=1))
        clear = np.clip((gap - (0.50 if mode != "torn" else 0.40)) * 12, 0, 1)
        rgb *= clear[:, None]  # it stands in its own hole in the brambles
        size = 0.36 + 0.10 * ear.thump + 0.5 * st["burst"]
        near = np.flatnonzero(gap < size)
        rgb[near] += c["white"] * (np.clip((size - gap[near]) * 14, 0, 1) * show * st["out"])[:, None]
        if ear.beat:
            st["prints"] = st["prints"][-6 - 4 * (mode == "torn"):] + [[0.0, np.flatnonzero(gap < 0.27)]]
    for one in st["prints"]:  # where it trod
        one[0] += beats
        rgb[one[1]] += c["white"] * (0.6 * np.exp(-one[0] / (3.0 if mode == "torn" else 1.3)) * (one[0] > 0.3) * show)
    st["prints"] = [v for v in st["prints"] if v[0] < 9]
