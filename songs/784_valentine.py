"""Cupid's arrow, in waltz time. While the band plays, pairs of darts pass each other on the front. When the bass goes
quiet only one is left: a short rose-gold dart with a white tip flies along a single edge in three
beats, sticks in the corner and quivers whenever the organ plays, then is worked loose and flies on round the front.
The edge it flies along is a plucked bowstring, trembling in more and more loops with each note. When the bass lands,
a volley is loosed at all eight corners at once and they are left bristling with pink flights, bleeding wine red up
the edges with every bass note. After that the darts dance: partners pass on opposite edges, two rings of three waltz
round the cube's waist, then they come three at a time into one corner. In a quiet moment only one is left, aiming.
"""
from collections import deque
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Valentine", "artist": "Jus\u2020ice", "bpm": 208.98, "seconds": 176}
SWATCHES = {"gold": "#ff8a50", "blush": "#ff1450", "tip": "#fff2e6", "wine": "#5c0018"}
KNOBS = {"length": Knob(0.42, 0.2, 0.55), "bristle": Knob(1.0, 0, 1.4)}
PADS = {"volley": Pad("fire", "blush")}
VOLLEY = 1.5  # beats a loosed volley flies for
WAIST = ((0, 4, 6, 7, 3, 1), (0, 1, 5, 7, 6, 2))  # six corners, each an edge from the next. One dart of each is always in front


class Heavy(Score):
    """Score, plus a drop on the very hit where the bass lands at half as much again as it has been for three seconds."""

    def __init__(self, wait=5.0):
        super().__init__(fade=False)
        self.wait = wait
        self.clean()

    def clean(self):
        self.past = deque()
        self.fast = self.slow = self.full = self.share = self.heard = self.thin = 0.0
        self.went, self.count, self.hush = 999.0, 0, False

    def follow(self, f, hero=None):
        super().follow(f, hero)
        if f.discontinuity:
            self.clean()
        dt, wave = f.dt, f.audio.wave
        self.drop = False
        if dt <= 0:
            return self
        low, part = 0.3 * f.audio.bass, float(f.audio.bass)
        if wave is not None and len(wave) > 40:
            mono = np.asarray(wave, float).mean(axis=1)
            total = np.cumsum(mono)
            low = float(np.sqrt(np.mean(np.square((total[20:] - total[:-20]) / 20))))
            part = low / (float(np.sqrt(np.mean(np.square(mono)))) + 1e-3)  # how much of the sound is bass
        self.heard += dt
        self.went = min(999.0, self.went + dt / self.span)
        self.fast += (low - self.fast) * (1 - np.exp(-dt / 0.3))
        self.slow += (low - self.slow) * (1 - np.exp(-dt / 2.0))
        self.full = max(self.slow, self.full * np.exp(-dt / 90))
        self.share += (part - self.share) * (1 - np.exp(-dt / 0.6))
        self.thin = self.thin + dt / self.span if self.share < 0.35 else 0.0
        self.hush = self.heard > 4 and self.went * self.span > 1.5 and self.fast < (0.6 if self.hush else 0.45) * self.full
        self.past.append((self.heard, low))
        while self.past[0][0] < self.heard - 3:
            self.past.popleft()
        before = max((v for at, v in self.past if at < self.heard - 0.15), default=9.0)
        if (self.heard > self.wait and self.went * self.span > 9 and part > 0.55 and f.energy > 0.1
                and low > 1.5 * before + 0.01):
            self.drop, self.went, self.count, self.hush, self.thin = True, 0.0, self.count + 1, False, 0.0
        return self


def setup(cube):
    ways = {(a, a ^ b): cube.route(a, a ^ b) for a in range(8) for b in (4, 2, 1)}
    at = Place(cube)
    ends = []  # for each of the three ways into a corner: lights, how far along, and which corner, for all eight at once
    for turn in (4, 2, 1):
        got = [(idx[along > 0.55], along[along > 0.55]) for idx, along in (ways[(k ^ turn, k)] for k in range(8))]
        ends.append((np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got]),
                     np.concatenate([np.full(len(g[0]), k) for k, g in enumerate(got)])))
    return {"ends": ends, "quiet": 0, "soft": False, "near": at.near, "gap": at.gaps.min(axis=1).astype(np.float32), "trail": np.zeros(cube.n, np.float32),
            "loops": 2, "swell": 0.0, "hero": Hero("lead", 600, 1500), "score": Heavy(12.0), "ways": ways,
            "clock": 0.0, "bar": -1, "at": 1, "to": 3, "darts": [], "stuck": np.zeros((8, 3)),
            "hit": np.zeros(8), "pluck": 0.0, "tremble": 0.0, "since": 7, "lone": 0.0, "thud": 9.0}


def draw(rgb, way, head, size, gain, c, shut=False):
    """A dart: white tip, gold shaft, two pink flights. Once it's in, only the tail end shows."""
    idx, along = way
    back = head - along
    near = np.flatnonzero((back > -0.03) & (back < size + 0.16))
    idx, back = idx[near], back[near]
    if np.ndim(gain):
        gain = gain[near][:, None]
    shaft = np.clip(back * 45 + 1, 0, 1) * np.clip((size - back) * 45, 0, 1)
    tip = shaft * np.clip((0.075 - back) * 45, 0, 1) * (not shut)
    tail = back - size
    flight = ((tail > 0) & (tail < 0.045) | (tail > 0.07) & (tail < 0.105)).astype(np.float32)
    rgb[idx] += (c["gold"] * (0.8 * (shaft - tip))[:, None] + c["tip"] * (1.5 * tip)[:, None]
                 + c["blush"] * (1.15 * flight)[:, None]) * gain


def string(rgb, way, loops, gain, c):
    """The bowstring along an edge, standing in this many loops."""
    idx, along = way
    wave = np.abs(np.sin(np.pi * loops * along)) > 0.45
    rgb[idx] += c["wine"] * (wave * gain)[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, ways, stuck = s.ear, st["ways"], st["stuck"]
    if f.discontinuity:
        st["darts"].clear()
        stuck[:] = 0
        st["trail"][:] = 0
        st["hit"][:] = 0
        st.update(clock=0.0, bar=-1, since=7, thud=9.0)
    beat = s.span
    while beat > 0.42:  # the waltz counts at the quick tempo, whichever one the ear has found
        beat /= 2
    step = 0.0 if f.freeze else f.dt / beat
    st["clock"] += step
    if ear.kick:  # lean the bar towards the heavy ONE
        off = (st["clock"] + 1.5) % 3 - 1.5
        if abs(off) < 0.7:
            st["clock"] -= 0.25 * off
    st["pluck"] = 1.0 if h.note else st["pluck"] * np.exp(-step / 0.9)
    if h.note:
        st["loops"] = 2 + (st["loops"] - 1) % 4
    st["tremble"] += step
    st["trail"] *= np.exp(-step / 1.1)
    st["swell"] += (max(ear.rumble, ear.thump) - st["swell"]) * (1 - np.exp(-f.dt / 0.07))
    st["hit"] *= np.exp(-step / 1.1)
    st["thud"] += step  # beats since a volley landed
    darts = st["darts"]
    loose = s.drop or f.pad["volley"].pressed
    if loose:
        st.update(clock=0.0, bar=0, since=0)
        darts.clear()
        for k in range(8):
            for turn in (4, 2, 1):  # three into every corner, so two cross on every edge
                darts.append([k ^ turn, k, 0.0, VOLLEY])
        stuck *= 0.2
        st["lone"] = 0.0
    if s.hush and not st["soft"]:  # the first lone dart leaves as soon as the bass does
        st.update(clock=3.0 * (st["bar"] + 1), quiet=0)
    st["soft"] = s.hush
    bar = int(st["clock"] // 3)
    fresh = bar > st["bar"]
    part = st["since"] // 8  # which dance
    if fresh:
        st["bar"] = bar
        st["since"] += 1
        part = st["since"] // 8
        st["quiet"] = st["quiet"] + 1 if s.hush else 0
        dance = 9 if s.hush else (0, 1, 2, 3)[part % 4]
        if dance == 0:  # four more volleys, then half of one every bar, even corners and then odd
            for k in range(8):
                if st["since"] < 5 or bin(k).count("1") % 2 == bar % 2:
                    turn = (4, 2, 1)[(k + bar) % 3]
                    darts.append([k ^ turn, k, 0.0, 2.0])
        elif dance == 1 or dance == 3 and bar % 2:  # partners pass on opposite edges of the front, and behind it
            turn, a = (2, 4)[bar % 2 if dance == 1 else bar // 2 % 2], (1, 7, 3, 5)[bar // 2 % 4]
            for k in (a, a ^ 6, a ^ 1, a ^ 7):
                darts.append([k, k ^ turn, 0.0, 3.0])
        elif dance == 2:  # two rings of three waltz round the waist
            for ring in WAIST:
                for k in range(3):
                    j = (bar + 2 * k) % 6
                    darts.append([ring[j], ring[(j + 1) % 6], 0.0, 3.0])
        elif dance == 3:  # three at a time into one front corner, and into the one across from it
            k = (3, 5, 7, 1)[bar // 2 % 4]
            for turn in (4, 2, 1):
                darts.append([k ^ turn, k, 0.0, 2.5])
                darts.append([k ^ 6 ^ turn, k ^ 6, 0.0, 2.5])
        elif dance == 9 and st["quiet"] % 3 == 1:  # one dart alone: fly, quiver, work it loose
            here = st["to"]
            st["at"], st["to"] = here, here ^ (2 if here ^ 2 != st["at"] else 4)  # on round the front face
            darts.append([st["at"], st["to"], 0.0, 3.0])
    alone = s.hush
    st["lone"] += ((1.0 if alone else 0.0) - st["lone"]) * (1 - np.exp(-step / 2))
    # how long a dart stays in: a bar on its own, much longer when they're bristling
    stuck *= np.exp(-step / (2.2 if s.hush else 26.0 if part % 4 != 2 else 6.0))
    if st["since"] > 7:
        stuck[::2] *= np.exp(-step / 2.5)  # after the volley the bristles belong to the front

    alive = min(1.0, 4 * f.energy)
    size = f.knob["length"] * f.size
    # the bristles: short stubs of gold with a pink end, in time with one-two-three
    count = st["clock"] % 3
    pulse = np.exp(-(count % 1) / 0.35) * (1.0 if count < 1 else 0.45)
    wound = np.clip(stuck.max(axis=1), 0, 1) * (1 - st["lone"])
    thud = float(np.clip(1.6 - st["thud"], 0, 1))  # held for half a beat, gone a beat later
    reach = np.maximum(0.10 + 0.26 * st["swell"], 0.38 * min(1.0, 2 * thud)) * wound
    bleed = np.clip((reach[st["near"]] - st["gap"]) * 25, 0, 1) * wound[st["near"]]
    rgb += (bleed * (0.5 + 0.7 * max(st["swell"], thud) + 0.5 * thud) * alive)[:, None] * c["wine"]
    rgb += (st["trail"] * 0.3 * alive)[:, None] * c["blush"]  # where darts have just flown
    stub = 0.15 + 0.13 * np.exp(-max(0, st["since"] - 6) / 4) * (st["since"] < 40)  # they go in deeper as time passes
    for j, (idx, along, whose) in enumerate(st["ends"]):
        v = stuck[:, j] * f.knob["bristle"]
        v = v * (v > 0.05)
        if v.any():
            shake = 0.02 * st["pluck"] * np.sin(5.5 * st["tremble"] + 2 * np.arange(8) + j)
            gain = v * (0.7 + 0.6 * pulse) * (1 - 0.7 * st["lone"])
            draw(rgb, (idx, along), 1.0 + shake[whose], stub, gain[whose], c, True)
    for k in range(8):
        if st["hit"][k] > 0.03:  # the thud where it lands
            rgb[f.cube.corner[k]] += c["blush"] * (0.9 * st["hit"][k])
    glow = float(np.exp(-max(0.0, st["thud"] - 0.5) / 1.2))
    if glow > 0.03:  # a whole volley lands white and cools to blush
        for idx in f.cube.corner:
            rgb[idx] = rgb[idx] * (1 - glow) + (c["blush"] * 1.1 + c["tip"] * (1.4 * thud * thud)) * glow
    # the dart on its own marks its target with a low glow that the organ plucks
    keep = []
    for d in darts:
        d[2] += step
        go, long = d[2], d[3]
        way = ways[(d[0], d[1])]
        if go < long:
            head = go / long
            head = -0.05 + 1.05 * (0.25 * head + 0.75 * head**1.7)  # the string lets go
            if f.reverse:
                way = ways[(d[1], d[0])]
            draw(rgb, way, head, size, alive, c)
            idx, along = way
            if long != VOLLEY:  # a volley leaves the gaps between its darts dark
                st["trail"][idx[along < head - size]] = 1.0
            if alone:
                string(rgb, way, st["loops"], alive * (0.4 + 1.1 * st["pluck"]), c)
                rgb[f.cube.corner[d[1]]] += c["wine"] * (0.35 + 1.0 * st["pluck"])
            keep.append(d)
            continue
        if go - step < long:
            st["hit"][d[1]] = 1.0
            turn = (4, 2, 1).index(d[0] ^ d[1])
            if long == VOLLEY:
                st["thud"] = 0.0
            if not alone or long == VOLLEY:
                stuck[d[1], turn] = 1.0
                draw(rgb, way, 1.0, size, alive, c)  # the bristle takes over on the next frame
        if alone and long != VOLLEY and go < 9.2:  # quivering, then pulled back out
            after = go - long
            swing = np.exp(-after / 1.6) + 0.8 * st["pluck"]
            out = np.clip((after - 3.6) / 2.4, 0, 1)
            head = 1.0 + 0.035 * swing * np.sin(6.0 * after) - 0.30 * out * out
            fade = np.clip((9.2 - go) * 1.5, 0, 1)
            string(rgb, way, st["loops"], alive * fade * (0.4 + 1.1 * st["pluck"]), c)
            draw(rgb, way, head, size, alive * fade * (0.75 + 0.6 * st["pluck"]), c)
            rgb[f.cube.corner[d[1]]] += c["blush"] * (0.55 * st["pluck"] * fade)
            keep.append(d)
    st["darts"] = keep[-40:]
    f.light("volley", c["blush"], 0.3 + 0.7 * st["pluck"])
