"""A bee working up a foxglove. One post of the cube is the stem, hung with six purple bells, and
nothing else is lit. A fat striped bee backs out of one bell, grumbles and climbs into the next; the
bell she's in bulges, hums and shows its cream landing spots with every buzz of the bass. When the
last one is done she flies along the top rail and down to the next stem.
In a breakdown the bells close and only the landing spots run up inside them, one after another,
while she circles overhead. As the sound brightens into a build, two stems open from the ground up.
The drop is the flower wide open: whole posts of bright magenta petals, more petals unrolling along the
floor from the foot of each one, and the yellow bee crossing over the top. It stays open while the bass
is there, and the old bells fall off like thimbles and roll away along the bottom rails. Each drop opens
another pair of stems, and the last ones all four, with two bees.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "05. Bumblebee", "artist": "", "bpm": 125.97, "seconds": 219}
SWATCHES = {"bell": "#8a12d8", "lip": "#ff4fd0", "cream": "#ffe9b0", "bee": "#ffa400", "stem": "#1c8a24", "petal": "#ff28c0"}

BELLS = 6
BASS = 0.23                                    # share of low end that makes a hit a drop, not a chord
TOP = np.linspace(-0.62, 1.22, BELLS)          # where each bell hangs from, metres
LONG = np.linspace(0.46, 0.27, BELLS)          # the ones at the tip are small
WALK = (7, 3, 2, 6)                            # the four stems by top corner, each next to the last
PAIRS = ((0, 1), (0, 3), (1, 3), (0, 1, 2, 3))  # which stems open, drop by drop


def setup(cube):
    xyz, stems = cube.xyz, []
    for top in WALK:
        c = cube.corner_xyz[top]
        idx = np.flatnonzero(np.hypot(xyz[:, 0] - c[0], xyz[:, 2] - c[2]) < 0.56)
        idx = idx[(np.abs(xyz[idx, 0] - c[0]) < 0.4) & (np.abs(xyz[idx, 2] - c[2]) < 0.4)]
        floor = [cube.route(top - 2, (top - 2) ^ turn) for turn in (4, 1)]
        off = np.abs(xyz[idx][:, [0, 2]] - c[[0, 2]] * 0.885)
        stems.append({"idx": idx, "y": xyz[idx, 1].copy(), "wide": off.max(axis=1),
                      "grain": cube.rng.random(len(idx)).astype(np.float32),
                      "floor": [(i, (p * 2.6).astype(np.float32)) for i, p in floor]})
    return {"hero": Hero("bass", 60, 420), "score": Score(), "low": Impact(1.35, 0.3, 8.0, 12.0), "drops": 0, "since": 999.0,
            "air": 0.0, "top": 1e-3, "unfurl": 0.0, "build": False, "stems": stems, "clock": 0.0,
            "buzz": 0.0, "kick": 0.0, "stem": 0, "slot": 0.0, "fly": -1.0, "wait": 0.0, "seen": 0.0, "roam": 0.0}


class Impact:
    """Hears the moment the weight lands, and the gap before it, from nothing but the sound.

    ``hit``   True on the frame it lands: louder than anything in the last few beats.
    ``age``   beats since then, 999 before the first.   ``count``  how many so far.
    ``heavy`` 0-1, the full weight is there.   ``hush``  0-1, it has just gone quiet.
    ``gone``  beats since the full weight left.   ``bass``  how much of the sound is low.
    ``dark``  the same as hush, but it lets go when the quiet turns out to be a long one.
    """

    def __init__(self, ratio=1.35, share=0.3, quiet=8.0, gap=12.0, low=0.5, dip=0.72, back=9.0):
        self.ratio, self.share, self.quiet, self.gap, self.low, self.dip = ratio, share, quiet, gap, low, dip
        self.back, self.full = back, 1e-3  # back: this share of full weight straight after a hush is a hit too
        self.clear()

    def clear(self):
        self.fast = self.loud = self.bass = self.dark = self.still = self.usual = self.clock = self.heavy = self.hush = self.gone = 0.0
        self.past, self.hit, self.age, self.count = [], False, 999.0, 0

    def hear(self, wave, dt, span):
        self.hit = False
        if wave is None or len(wave) < 64 or dt <= 0:
            return self
        beats = dt / span
        self.clock, self.age = self.clock + beats, min(999.0, self.age + beats)
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024))[7:35] / len(mono)
        rms = float(np.sqrt(np.square(mono).mean()))
        deep = float(np.sqrt(np.square(spec).sum()))
        self.bass += (min(1.5, deep / (rms + 1e-4)) - self.bass) * (1 - np.exp(-dt / 0.06))
        now = self.low * deep + (1 - self.low) * rms
        self.fast += (now - self.fast) * (1 - np.exp(-dt / 0.05))
        self.loud += (now - self.loud) * (1 - np.exp(-dt / 0.30))
        self.usual += (self.loud - self.usual) * (1 - np.exp(-beats / (4 if self.loud > self.usual else 16)))
        self.full = max(self.fast, self.full * np.exp(-dt / 900))
        self.past = [one for one in self.past if one[0] > self.clock - self.quiet]
        before = max((v for at, v in self.past if at < self.clock - 0.75), default=9.0)
        recent = max((v for at, v in self.past if at > self.clock - 2.2), default=0.0)
        self.past.append((self.clock, self.fast))
        lands = self.age > self.gap and self.fast > max(self.ratio * before, self.share * self.full)
        self.still = self.still + beats if self.hush > 0.5 else max(0.0, self.still - 2 * beats)
        if self.clock > self.quiet and (lands or self.still > 1 and self.age > 6 and self.fast > self.back * self.full):
            self.hit, self.age, self.count = True, 0.0, self.count + 1
        on = recent > 0.62 * self.full or self.age < 2
        self.gone = 0.0 if on else self.gone + beats
        self.heavy += (on - self.heavy) * (1 - np.exp(-beats / (0.15 if on else 1.0)))
        quiet = float(np.clip((self.dip - self.loud / (self.usual + 1e-4)) / 0.15, 0, 1)) if self.age > 6 else 0.0
        self.hush += (quiet - self.hush) * (1 - np.exp(-beats / (0.5 if quiet > self.hush else 0.12)))
        if self.hit:
            self.hush, self.still, self.heavy = 0.0, 0.0, 1.0
        self.dark = self.hush * float(np.clip((13 - self.still) / 4, 0, 1))
        return self


def bell(p, k, y0, size, buzz, tumble=0.0):
    """A thimble hanging from y0: how much body, lip and spots each light of a stem gets."""
    long = LONG[k] * size
    v = (y0 - p["y"]) / max(long, 1e-3)        # 0 at the crown, 1 at the lip
    if tumble % 1.0 > 0.5:
        v = 1 - v
    on = (v > 0) & (v < 1)
    body = on * (0.45 + 0.75 * v)
    lip = (v > 0.80) & on
    spots = on & (v > 0.15) & (v < 0.8) & (np.floor(v * 7).astype(int) % 2 == 0) & (p["grain"] > 0.45)
    return body * (1 + 0.9 * buzz), lip, spots


def bee_at(cube, s):
    """Where she is: in a bell, or on the top rail and down to the next stem."""
    a = cube.corner_xyz[WALK[s["stem"] % 4]] * 0.885
    b = cube.corner_xyz[WALK[(s["stem"] + 1) % 4]] * 0.885
    if s["fly"] >= 0:
        u = s["fly"]
        if u < 1:
            u = u * u * (3 - 2 * u)
            return a + (b - a) * u + np.array([0, 0.12, 0]), b - a
        there = b.copy()
        there[1] = 1.15 - (u - 1) * 1.95
        return there, np.array([0, -1.0, 0])
    k = int(s["slot"])
    there = a.copy()
    there[1] = TOP[k] - 0.6 * LONG[k]
    if s["slot"] % 1 > 0.7:                    # backing out, then up
        u = (s["slot"] % 1 - 0.7) / 0.3
        up = TOP[min(k + 1, BELLS - 1)] - 0.6 * LONG[min(k + 1, BELLS - 1)] if k < BELLS - 1 else 1.25
        dip = 0.30 * np.sin(np.pi * min(1, u * 1.6)) * (u < 0.62)
        there[1] += (up - there[1]) * max(0.0, (u - 0.35) / 0.65) - dip
    return there, np.array([0, 1.0, 0])


def draw_bee(cube, rgb, c, there, way, size, loud, t):
    d = cube.xyz - np.asarray(there, np.float32)
    gap = np.sqrt(np.einsum("ij,ij->i", d, d))
    near = np.flatnonzero(gap < size * 1.9)
    way = way / (np.linalg.norm(way) + 1e-6)
    along = d[near] @ way.astype(np.float32)
    g = gap[near]
    fur = np.clip((size - g) / 0.03, 0, 1)
    stripe = np.floor((along / size + 1) * 2.5 + 0.2).astype(int) % 2 == 0
    rgb[near] *= (1 - np.clip((size * 1.5 - g) / 0.05, 0, 1))[:, None]   # she's black, so she cuts a hole
    rgb[near] += c["bee"] * (fur * stripe * (1.0 + 0.5 * loud))[:, None]
    wing = (np.abs(g - size * 1.55) < 0.05) & (np.abs(along) < size * 0.8)
    rgb[near] += c["cream"] * (wing * (0.10 + 0.45 * loud))[:, None]


def render(f, rgb):
    st, c, cube, dt = f.state, f.colour, f.cube, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(clock=0.0, slot=0.0, fly=-1.0, stem=0, buzz=0.0, drops=0, since=999.0, unfurl=0.0)
        st["low"].clear()
    low = st["low"].hear(f.audio.wave, dt, s.span)
    drop = low.hit and low.bass > BASS
    st["since"] = 0.0 if drop else min(999.0, st["since"] + beats)
    st["drops"] += drop
    # A build is bright rather than loud: how much there is above 600 Hz
    if f.audio.wave is not None and len(f.audio.wave) >= 64 and dt > 0:
        mono = np.asarray(f.audio.wave).mean(axis=1)
        high = float(np.sqrt(np.square(np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024))[150:512]).sum())) / len(mono)
        st["air"] += (high - st["air"]) * (1 - np.exp(-dt / 0.40))
        st["top"] = max(st["air"], st["top"] * np.exp(-dt / 200))
    bright = st["air"] / st["top"]
    st["build"] = low.clock > 8 and (bright > 0.55 if st["build"] else bright > 0.74 and low.gone > 6)
    st["unfurl"] += (st["build"] - st["unfurl"]) * (1 - np.exp(-beats / (0.8 if st["build"] else 0.25)))
    alive = min(1.0, 4 * f.energy)
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.4 * (round(st["clock"]) - st["clock"])
        st["kick"] = 1.0
    if drop:
        st["clock"], st["stem"], st["slot"], st["fly"] = 0.0, PAIRS[min(3, st["drops"] - 1)][0], BELLS - 0.01, 0.0
    st["kick"] *= np.exp(-beats / 0.35)
    st["buzz"] = max(h.level if h.on else 0.0, st["buzz"] * np.exp(-beats / 0.25))
    buzz, t = st["buzz"], st["clock"]
    storm = st["since"] < 8 or st["drops"] > 0 and low.heavy > 0.5 or s.storm > 0.5 and s.opened > 160
    calm = np.clip((s.calm - 3) / 4, 0, 1)

    # She works a bell every two beats, one a beat in the drop, and only while there's sound
    pace = (0.5 if storm else 0.25) * alive
    if st["fly"] >= 0:
        st["fly"] += beats * pace * 1.6
        if st["fly"] >= 2:
            st["fly"], st["slot"] = -1.0, 0.0
            st["stem"] += 1
    else:
        st["slot"] += beats * pace
        if st["slot"] >= BELLS:
            st["slot"], st["fly"] = BELLS - 0.01, 0.0
    st["roam"] = (st["roam"] + beats / 8) % 4
    here = st["stem"] % 4
    inside = int(st["slot"]) if st["fly"] < 0 and st["slot"] % 1 < 0.72 else -1

    # Which stems are in flower, and how far round each one is
    pair = PAIRS[min(3, max(0, st["drops"] - 1))]
    second = len(pair) == 4
    if storm:
        if int(st["since"] // 32) % 2 and not second:     # every eight bars the next pair along
            pair = {(0, 1): (1, 3), (0, 3): (0, 1), (1, 3): (0, 3)}[pair]
        show = {n: 1.0 for n in pair}
    else:
        show = {here: 1.0}
        if st["fly"] >= 0:
            show[(here + 1) % 4] = min(1.0, st["fly"])
    for n, seen in show.items():
        if seen <= 0:
            continue
        p = st["stems"][n]
        idx, y = p["idx"], p["y"]
        body, lip, spots = (np.zeros(len(idx), np.float32) for _ in range(3))
        turn = (t - (n * 2 if second else (n // 2) * 4)) if storm else 0.0
        turn = turn % 8 if turn >= 0 or st["drops"] > 1 else 0.0
        shake = 0.5 + 0.5 * np.sin(p["grain"] * 40 + f.t * 55)     # a hum: each light on its own
        for k in range(BELLS):
            y0, size, hum, gone, tum = TOP[k], 1.0, 0.0, 0.0, 0.0
            if storm:
                gone = turn - 0.5 - 0.5 * k
                hum = np.exp(-abs(gone + 0.25) / 0.35)
                if gone > 0:
                    down = 1.5 * gone * gone
                    y0, tum = TOP[k] - down, gone * 1.6
                    land = np.sqrt((TOP[k] + 1.0) / 1.5)
                    if gone > land:                                 # rolling away along the floor
                        far, go = 0.15 + 0.95 * (gone - land), 1 - (gone - land) / 2.4
                        if go > 0:
                            for i, q in p["floor"]:
                                z = np.abs(q - far) / 0.24
                                on = z < 1
                                rim = on & (z > 0.62)
                                rgb[i] += (c["bell"] * on[:, None] * 1.3 + c["lip"] * rim[:, None]) * min(1.0, 2 * go)
                        grow = np.clip((turn - 6.3 - 0.18 * k) / 0.7, 0, 1)
                        if grow <= 0:
                            continue
                        y0, size, tum = TOP[k], grow, 0.0
            elif n == here and k == inside:
                hum = buzz
                size = 1.0 + 0.35 * buzz
            a, b, e = bell(p, k, y0 + (size - 1) * 0.1 * (size > 1), size, hum, tum)
            lit = 1.25 if storm else (0.17 + 0.10 * st["kick"] * s.drive + 0.6 * hum) * (1 - 0.7 * low.dark)
            lit *= 1 - 0.75 * calm * (1 - hum)
            body += a * lit * (1 - 0.45 * hum * shake)
            lip += b * lit * (0.8 + 0.6 * hum)
            guide = 0.0
            if calm > 0:                                            # landing lights, bell by bell
                guide = calm * np.clip(1.6 - abs((t / 2) % (BELLS + 1) - k - 0.5) * 1.6, 0, 1)
            spots += e * np.maximum(hum * (n == here or storm), guide)
        thin = (p["wide"] < 0.19) & (np.floor(y * 24).astype(int) % 2 == 0)
        out = c["bell"] * body[:, None] + c["lip"] * (0.75 * lip)[:, None] + c["cream"] * (0.9 * spots)[:, None]
        out += c["stem"] * (thin * (body < 0.02) * (0.13 + 0.12 * st["kick"] * s.drive))[:, None]
        rgb[idx] += out * seen * alive
    # The flower open: whole posts of petals, and more of them along the floor
    wide = 1.0 if storm else st["unfurl"]
    if wide > 0.02:
        burst = float(np.exp(-st["since"] / 4)) if storm else 0.0
        power = (0.78 + 0.35 * burst + 0.10 * st["kick"]) * alive if storm else 0.72 * alive
        reach = (0.45 + 0.85 * min(1.0, st["since"] / 1.5) + 0.5 * burst if storm else 1.1 * st["unfurl"]) * (0.8 + 0.2 * st["kick"])
        for n in pair if storm else (0, 1):
            p = st["stems"][n]
            v = (p["y"] + 1.3) / 2.6
            leaf = (v * 5 - 0.25 * t * storm + 0.5 * (n % 2)) % 1.0
            gap = 0.72 + 0.28 * burst                      # solid on the hit, then petal by petal
            on = (leaf < gap) * (v < (1.02 if storm else wide * 1.1))
            tone = np.where((leaf < 0.16)[:, None], c["bell"], c["petal"])
            rgb[p["idx"]] = np.maximum(rgb[p["idx"]] * (1 - 0.5 * on)[:, None], tone * (on * power)[:, None])
            for i, q in p["floor"]:
                leaf = (q * 2.1 - 0.5 * t * storm) % 1.0
                on = (q < reach) & (leaf < 0.70 + 0.3 * burst)
                tone = np.where((leaf < 0.16)[:, None], c["bell"], c["petal"])
                rgb[i] = np.maximum(rgb[i], tone * (on * power)[:, None])
    rgb *= s.light

    # The bee, last. In a breakdown she leaves the flower and circles over it.
    size = 0.36 * f.size
    if calm > 0.5 and not storm and st["unfurl"] < 0.3:
        a, b = (cube.corner_xyz[WALK[(int(st["roam"]) + j) % 4]] * 0.94 for j in (0, 1))
        there, way = a + (b - a) * (st["roam"] % 1), b - a
    else:
        there, way = bee_at(cube, st)
    if alive > 0.05:
        before = rgb.copy() if s.hero_light < 1 else None
        draw_bee(cube, rgb, c, there, way, size, buzz, f.t)
        if storm and second:
            draw_bee(cube, rgb, c, there * np.array([-1, 1, -1]), way * np.array([-1, 1, -1]), size, buzz, f.t)
        if before is not None:
            rgb *= s.hero_light
            rgb += before * (1 - s.hero_light)
