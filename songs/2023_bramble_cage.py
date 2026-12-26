"""Seven bramble canes, one for each note of the riff. Black, blood red and white, nothing else.
A lone white dot paces the front of the floor. Each note throws a thorny red cane up one side of the cube,
over the top and down, till its tip stabs the floor and roots, and the dot has less room to pace. With seven
rooted it's caged, and every note runs through one of them as a hot red pulse, until eight bars are up, the cage
falls and the riff starts building it again. When the guitars break loose
the dot walks straight out, half an edge a stride, and any cane it comes near snaps there: the ends glow
white and whip back to their roots, while the riff keeps throwing new ones. The second time two dots walk."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "1-01 The White Stripes - Seven Nation Army", "artist": "", "bpm": 123.21, "seconds": 257}
SWATCHES = {"blood": "#e00012", "sap": "#ff3a20", "white": "#ffffff"}
# Corner to corner: up, over the top one way or another, and down
WAYS = ((1, 3, 7, 5), (4, 6, 2, 0), (5, 7, 3, 2, 0), (0, 2, 3, 1), (4, 6, 7, 3, 1), (1, 3, 2, 6, 4), (5, 7, 6, 4))
FLOOR = (1, 5, 4, 0)  # the ring the dot paces, starting in the middle of the front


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
            "canes": [cane(cube, w, i) for i, w in enumerate(WAYS)], "next": 0, "pulse": 0,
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
    if h.note and st["rest"] > (0.25 if wild else 0.8) and f.energy > 0.06:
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
    walkers = dots[:2 if st["times"] % 2 == 0 else 1] if wild else []
    if ear.beat:
        for d in walkers:
            d.stride()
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
        glow = one["own"] * np.float32((0.45 if wild else 0.11) + (0.14 if wild else 0.05) * ear.thump + 0.6 * fresh)
        glow = glow + one["spine"] * np.float32((0.25 if wild else 0.05) + 0.75 * fresh)
        glow = np.maximum(glow, run * 1.1) * up
        ends = 0.0
        if one["cut"] is not None:
            one["gone"] += beats
            back = np.abs(m - one["cut"]) - one["gone"] * 2.4 - 0.18  # metres from the cut end
            ends = np.clip(1 - np.abs(back - 0.16) / 0.30, 0, 1) * (back > 0)
            glow = glow * (back > 0) * 1.25
            if back.max() <= 0:
                one["head"], one["cut"] = -1.0, None
                continue
        light = c["blood"] * np.minimum(glow, 1.15)[:, None] + c["sap"] * tip[:, None]
        light += c["white"] * np.minimum(1.0, 0.95 * ends + 0.35 * tip)[:, None]
        rgb[one["idx"]] = np.maximum(rgb[one["idx"]], light * alive)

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
        clear = np.clip((gap - 0.50) * 12, 0, 1)
        rgb *= clear[:, None]  # it stands in its own hole in the brambles
        size = 0.36 + 0.10 * ear.thump + 0.5 * st["burst"]
        near = np.flatnonzero(gap < size)
        rgb[near] += c["white"] * (np.clip((size - gap[near]) * 14, 0, 1) * show * st["out"])[:, None]
        if ear.beat:
            st["prints"] = st["prints"][-6:] + [[0.0, np.flatnonzero(gap < 0.27)]]
    for one in st["prints"]:  # where it trod
        one[0] += beats
        rgb[one[1]] += c["white"] * (0.6 * np.exp(-one[0] / 1.3) * (one[0] > 0.3) * show)
    st["prints"] = [v for v in st["prints"] if v[0] < 4.5]
