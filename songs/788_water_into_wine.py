"""Water into wine. The four posts are tall stone jars, and what's in them is the show.

The dirty organ is the hero. It shudders the water: hard bars of pale blue stand in the jars, jump with
each note and tip the surface from side to side. The jars fill one at a time, then a thin burgundy thread
drops into each and blooms downwards. Between times one full jar is poured into the next, round the rim.
Every kick knocks the table: liquid lunges out of the jars' feet along the floor and meets in the middle, and
the backbeat throws it over the rims. Before the drop water and wine never mix for long.
In the breakdown the water is clear and nearly still, a thread hangs over one jar after another, and rings
glide out over the floor from every note. Silence empties the jars.
The drop is the miracle: every jar turns at once, heaves against its neighbour and slops over the rim,
crawling along the top rails in thick dark red and lying in pools underneath. It never turns back: wine stays
thick, brimming and spilt to the end, and only another long breakdown brings clear water again.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, TAU

API = 1
SONG = {"title": "Waters Of Nazareth", "artist": "Jus†ice", "bpm": 123.98, "seconds": 265}
SWATCHES = {"water": "#4fb4ff", "glint": "#dcf6ff", "wine": "#b40024", "lip": "#ff2038", "thread": "#e0104a"}
KNOBS = {"shudder": Knob(1.0, 0, 1.6), "slosh": Knob(1.0, 0, 2)}
PADS = {"miracle": Pad("fire", "lip"), "still": Pad("hold", "water")}
RING = (7, 3, 2, 6)  # the top corners, going round


def setup(cube):
    xyz = cube.xyz
    jars = []
    for c in RING:
        x, _, z = cube.corner_xyz[c]
        dx, dz = xyz[:, 0] - x, xyz[:, 2] - z
        i = np.flatnonzero(np.maximum(np.abs(dx), np.abs(dz)) < 0.27)
        # sideways across the outside of the jar, so a tipped surface can be seen from any side
        side = ((dx * -np.sign(z) + dz * np.sign(x)) * 1.4)[i]
        jars.append((i, cube.xyz01[i, 1].astype(np.float32), side.astype(np.float32),
                     cube.rng.random(len(cube.runs)).astype(np.float32)))
    run = np.zeros(cube.n, int)
    for k, part in enumerate(cube.runs):
        run[part] = k
    jars = [(i, y, u, lane[run[i]]) for i, y, u, lane in jars]
    rims = [cube.route(RING[k], RING[(k + 1) % 4]) for k in range(4)]
    pools = [cube.route(RING[k] - 2, RING[(k + 1) % 4] - 2) for k in range(4)]
    lane = cube.rng.random(len(cube.runs)).astype(np.float32)
    return {"hero": Hero("bass", 60, 420), "score": Score(), "weight": Weight(), "jars": jars, "rims": rims, "pools": pools,
            "rlane": [lane[run[i]] for i, _ in rims], "plane": [lane[run[i]] for i, _ in pools],
            "level": np.zeros(4), "wine": np.zeros(4), "tip": np.zeros(4), "swing": np.zeros(4),
            "thread": np.full(4, 9.0), "spill": 0.0, "pool": 0.0, "clock": 0.0, "bars": 0.0, "goal": 0.0,
            "flip": 1.0, "wet": 999.0, "red": False, "slop": np.zeros((2, 2)), "knocks": 0,
            "organ": Hero("stab", 400, 2000), "rings": np.full(6, 9.0), "next": 0}


SHARE = 0.55  # bass this record has for its loudness when it is all there


class Weight:
    """Whether the low end is there. This record is so loud all the way that only its bass tells."""

    def __init__(self):
        self.top = 1e-3  # kept through a jump, it's the same record
        self.clear()

    def clear(self):
        self.now = self.slow = self.calm = self.since = self.loud = 0.0
        self.peak = self.quick = self.hush = 0.0
        self.here = 1.0
        self.gone = self.back = False

    def hear(self, f, beats):
        wave, dt = f.audio.wave, f.dt
        low = f.audio.bass * 0.3
        if wave is not None and len(wave) >= 64:
            mono = np.asarray(wave).mean(axis=1)
            low = float(np.sqrt(np.square(np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 512))[2:14]).sum())) / len(mono)
            rms = float(np.sqrt(np.square(mono).mean()))
            self.loud = _ease(self.loud, rms, dt, 0.9)
            self.quick = _ease(self.quick, rms, dt, 0.03)
            self.peak = max(self.loud, self.peak * np.exp(-dt / 40), 2e-3)
            self.here = float(np.clip(self.quick / (0.22 * self.peak) - 0.15, 0, 1))  # 0 in a real silence
        self.since += dt
        self.now = _ease(self.now, low, dt, 0.06)
        self.slow = _ease(self.slow, low, dt, 0.9)
        self.top = max(self.slow, self.top * np.exp(-dt / 200), SHARE * self.loud, 1e-3)
        self.calm = self.calm + beats if self.gone else 0.0
        self.back = False
        if not self.gone and self.top > 0.004 and self.slow < 0.30 * self.loud and self.since > 2:
            self.gone = True
        elif self.gone and (self.hush > 0.4 and self.quick > 0.35 * self.peak or self.now > 0.7 * self.top or self.slow > 0.36 * self.loud and self.slow > 0.3 * self.top):
            self.back, self.gone, self.since = self.calm > 8 or self.hush > 0.4, False, 0.0  # after a real silence it always counts
        self.hush = self.hush + dt if self.quick < 0.12 * self.peak else 0.0 if self.quick > 0.35 * self.peak else self.hush
        return self


def _ease(now, to, dt, slow):
    return now + (to - now) * (1 - np.exp(-dt / slow))


def _tell(st, calm, still):
    """Where the story is: how full each jar is, how red, and what's going on at the rim."""
    q = st["clock"]
    level, wine = np.full(4, 0.12), np.zeros(4)
    pour = None
    spill = 0.0
    threads = np.zeros(4, bool)
    beat = 0.5 - 0.5 * np.cos(np.pi * q)  # up for a beat, down for a beat
    heave = np.array([1, -1, 1, -1]) * (2 * beat - 1)
    red = st["red"]  # the miracle has happened
    if still or calm > 0 and not red:
        c = calm
        level[:] = 0.42
        k = int(c // 8)
        for j in range(4):
            wine[j] = 0.0 if k <= j else 0.22
        if k < 4:
            threads[k] = True
        elif c % 8 < 4:
            threads[k % 4] = True
        return level, wine, spill, pour, threads
    if red:
        act = (0, 3, 2, 4)[int(st["wet"] // 32) % 4]
        way = 1
    else:
        act = (1, 5, 2, 3, 6, 5, 2, 4)[int(q // 32) % 8]
        way = 0
    here = (st["wet"] if way else q) % 32
    if act == 0:  # over the rim
        level = 0.74 + 0.22 * heave
        if here < 3:  # all of them at once, to the brim
            level[:] = 1.1  # so a tipped surface still covers the brim
        wine[:] = 1
        spill = 0.66 if here < 8 else 0.44
    elif act == 1:  # fill them, one at a time
        level = np.clip((here - 4 * np.arange(4)) / 4, 0, 1) * 0.6 + 0.2 + 0.1 * heave * (here > 16)
    elif act == 2:  # neighbours heave against each other
        level = 0.5 + 0.34 * heave * np.array([1, 1, -1, -1]) * np.array([1, -1, 1, -1])
        wine[:] = 1 if way else (1, 0, 1, 0)
    elif act in (3, 4):  # one full jar goes round
        level[:] = 0.3
        p = here / 4
        k, part = int(p), p % 1
        step = 1 if act == 3 else -1
        a, b = (step * k) % 4, (step * (k + 1)) % 4
        level[a] = 0.3 + 0.65 * (1 - np.clip((part - 0.25) / 0.5, 0, 1))
        level[b] = 0.3 + 0.65 * np.clip((part - 0.5) / 0.5, 0, 1)
        wine[a], wine[b] = part < 0.75, part > 0.5  # the wine travels, the rest is water
        if way:
            wine[:] = 1
        pour = (a, step, part)
    elif act == 5:  # a thread into each
        level[:] = 0.68
        wine = np.clip((here - 8 * np.arange(4) - 3) / 6, 0, 1) * 0.8
        threads = (here >= 8 * np.arange(4)) & (here < 8 * np.arange(4) + 7)
    elif act == 6:  # two opposite jars, brim full, change over every eight beats
        up = int(here // 8) % 2
        level[up::2] = 0.9
        level[1 - up::2] = 0.26
        wine[1 - up::2] = 1
    if red and act:  # still spilt, and the jars never run low
        level = np.maximum(level, 0.45)
        spill = 0.36
    return level, wine, spill, pour, threads


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = dt / s.span
    if f.discontinuity:
        st.update(clock=0.0, wet=999.0, red=False, spill=0.0, pool=0.0)
        st["level"][:] = 0
        st["wine"][:] = 0
        st["thread"][:] = 9
        st["rings"][:] = 9
        st["slop"][:] = 0
    if f.freeze:
        beats = 0.0
    w = st["weight"]
    if f.discontinuity:
        w.clear()
    w.hear(f, beats)
    st["organ"].hear(f.audio, s.ear, dt, s.span)
    alive = (1.0 if st["wet"] < 4 else min(1.0, 4 * f.energy)) * w.here
    st["clock"] += beats * (alive > 0.2)
    st["wet"] = min(9999.0, st["wet"] + beats)
    if w.calm > 16 and st["wet"] > 16:  # a new long breakdown. A short dip changes nothing
        st["wet"], st["red"] = 999.0, False
    if w.back and not st["red"] or f.pad["miracle"].pressed:
        st["wet"], st["red"] = 0.0, True
        st["wine"][:] = 1
        st["level"][:] = np.maximum(st["level"], 0.6)
        st["swing"] += np.array([9, -9, 9, -9]) * f.knob["slosh"]
        st["spill"] = 0.3
        st["slop"][:, 0] = 1
        alive = 1.0
    still = f.pad["still"].held
    level, wine, spill, pour, threads = _tell(st, w.calm, still)
    red = st["red"]
    quiet = still or w.gone and not red
    st["level"] = _ease(st["level"], level * min(1, alive * 2), dt, s.span * (1.6 if quiet else 0.22))
    st["wine"] = _ease(st["wine"], wine, dt, s.span * (0.25 if st["wet"] < 2 else 0.7))
    # a kick knocks liquid out along the floor, every other one and the snare throw it over the rims
    slop = st["slop"]
    slop[:, 0] *= np.exp(-beats / 0.5)
    if s.ear.kick and not quiet:
        slop[1, 0] = 1
        st["knocks"] += 1
    if not quiet and (s.ear.snap or s.ear.kick and st["knocks"] % 2 == 0):
        slop[0, 0] = 1
    slop[:, 1] = _ease(slop[:, 1], slop[:, 0], dt, 0.04)
    st["rings"] += beats / 5
    if quiet and (st["organ"].note and st["rings"].min() > 0.1 or st["clock"] % 2 < beats):
        st["rings"][st["next"]] = 0.0
        st["next"] = (st["next"] + 1) % 6
    # the surface swings like water in a bucket. Each organ note gives it a shove
    if h.note:
        st["flip"] = -st["flip"]
        st["goal"] += 0.5
        st["swing"] += st["flip"] * (0.5 if quiet else 2.6) * f.knob["slosh"] * np.array([1, -1, -1, 1])
    if s.ear.kick:
        st["swing"] += np.sign(st["swing"] + 1e-6) * 1.2 * f.knob["slosh"]
    step = min(dt, 0.05)
    st["swing"] += (-(TAU * 1.0 / s.span / 2) ** 2 * st["tip"] - 3.2 * st["swing"]) * step
    st["tip"] = np.clip(st["tip"] + st["swing"] * step, -0.42, 0.42)
    st["bars"] = _ease(st["bars"], st["goal"], dt, 0.045)
    st["thread"] = np.where(threads, np.where(st["thread"] > 8, 0.0, np.minimum(st["thread"] + beats / 3, 1.0)), 9.0)

    loud = np.clip(st["organ"].level if quiet else h.level, 0, 1) * (0.7 if quiet else 1) * f.knob["shudder"]
    count = (5 + 5 * h.pitch) * (0.5 if red else 1)  # wine is thick: slow, wide bars with hardly a gap
    base, jump = (0.45, 0.2 + 0.45 * loud) if red else (0.09, 0.42 + 0.65 * loud)
    water, glint, red, lip = c["water"], c["glint"], c["wine"], c["lip"]
    for k, (i, y, u, lane) in enumerate(st["jars"]):
        top = st["level"][k] + st["tip"][k] * u + (0 if quiet else 0.09 * s.ear.thump)
        deep = top - y
        if st["level"][k] < 0.02:
            body = np.zeros_like(y)
        else:
            body = np.clip(0.5 + deep / 0.012, 0, 1)
        # bars that stand in the liquid and jump half a step with every note
        wave = np.cos(TAU * (deep * count + st["bars"]))
        bars = np.clip(0.75 + wave * 3, 0, 1)
        lit = body * (base + jump * bars) * alive
        skin = np.clip(1.6 - np.abs(deep - 0.02) / 0.022, 0, 1) * body * alive
        # wine goes down from the surface in fingers
        reach = st["wine"][k] * (0.65 + 0.7 * lane) * 1.55
        full = 0.4 * st["wine"][k] ** 4  # wine all the way to the foot, also when a kick lifts the surface
        turned = np.clip((reach * max(st["level"][k], 0.05) + full - deep) / 0.03, 0, 1) * min(1.0, st["wine"][k] * 12)
        col = water + turned[:, None] * (red - water)
        edge = glint + turned[:, None] * (lip - glint)
        rgb[i] += lit[:, None] * col * (1 + 0.35 * turned[:, None]) + skin[:, None] * edge
        if st["thread"][k] < 8:  # a thin line falling, curling as it goes
            foot = 1.03 - st["thread"][k] * (1.03 - st["level"][k])
            path = 0.09 * np.sin(y * 9 + st["clock"] * 0.8)
            line = np.clip(1.5 - np.abs(u - path) / 0.05, 0, 1) * (y > np.maximum(foot, top))
            bead = np.clip(1.5 - np.abs(y - foot) / 0.03, 0, 1) * (y > top)
            rgb[i] = np.maximum(rgb[i], (np.maximum(line * 0.8, bead) * alive)[:, None] * c["thread"])

    # thick red over the rim, a lurch on every beat, then pools below
    kick = s.ear.thump
    st["spill"] = _ease(st["spill"], spill * (0.75 + 0.25 * kick), dt, s.span * (0.3 if st["wet"] < 4 else 1.2 if spill else 0.8))
    st["pool"] = _ease(st["pool"], 0.36 if spill and st["wet"] > 4 else 0.0, dt, s.span * 5)
    for low, (parts, lanes, far, dim) in enumerate(((st["rims"], st["rlane"], st["spill"], 1.0), (st["pools"], st["plane"], st["pool"], 0.7))):
        for k, ((i, t), lane) in enumerate(zip(parts, lanes)):
            far = far if k == 0 or st["wet"] < 8 else far * 0.5  # most of it is spilt at the front
            reach = max(far, (0 if quiet else 0.10) + (0.64 if k == 0 else 0.24) * float(slop[low, 1]))
            if reach < 0.015:
                continue
            gap = reach * (0.7 + 0.5 * lane) - np.minimum(t, 1 - t)
            wet = np.clip(gap / 0.012, 0, 1)
            nose = np.clip(1.5 - np.abs(gap - 0.03) / 0.03, 0, 1)
            red_here = np.where(t < 0.5, st["wine"][k], st["wine"][(k + 1) % 4])[:, None] > 0.4
            add = (wet * (0.5 + 0.35 * kick) * (1.5 if st["wet"] < 32 else 1.0) * dim * alive)[:, None] * np.where(red_here, red, water)
            add += (nose * 0.9 * dim * alive)[:, None] * np.where(red_here, lip, glint)
            rgb[i] = np.maximum(rgb[i], add)
    rings = st["rings"][st["rings"] < 1] if quiet else ()
    if len(rings):  # still water on the floor, and rings that glide in from the jars
        for i, t in st["pools"]:
            near = np.minimum(t, 1 - t)[:, None] * 2
            ring = (np.clip(1.5 - np.abs(near - rings) / 0.06, 0, 1) * (1 - 0.6 * rings)).max(axis=1)
            rgb[i] = np.maximum(rgb[i], ((0.13 + 0.85 * ring) * alive)[:, None] * water)
    if pour is not None:
        a, step, part = pour
        i, t = st["rims"][a if step > 0 else (a - 1) % 4]
        t = t if step > 0 else 1 - t
        head, tail = np.clip(part / 0.55, 0, 1) * 1.05, np.clip((part - 0.42) / 0.5, 0, 1) * 1.05
        on = ((t < head) & (t > tail)).astype(np.float32) * alive
        nose = np.clip(1.5 - np.abs(t - head) / 0.03, 0, 1) * (part < 0.55) * alive
        rgb[i] = np.maximum(rgb[i], (on * 1.0)[:, None] * red + nose[:, None] * lip)
