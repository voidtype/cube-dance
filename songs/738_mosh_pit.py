"""A mosh pit seen from the balcony. Rough crimson and white specks shove each other along the floor edges,
and every growl is somebody's elbow. Then an unseen hand pushes them back: the middle of every side goes bare
and the crowd is packed, seething, into the corners. Everybody freezes.

At the drop two walls of people charge from opposite sides, crimson and white, and smash into each other in
the middle in a spray of specks, once every bar, with ragged fronts. Every eight bars they face each other a
new way, and in between one post stands up alone among three stumps: the finger. In the second drop the walls
come from floor and ceiling too.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01 Dog Blood - Middle Finger Pt. 2", "artist": "", "bpm": 126.0, "seconds": 295}
SWATCHES = {"crimson": "#f00a24", "white": "#fff4ee", "bruise": "#5a0fa8"}
MANY, BINS, LANES = 56, 256, 4


class Story(Score):
    """Score, for a song whose deck may not know its parts: it also feels the bass come back.

    ``hit`` the drop, ``acts`` how many, ``age`` beats since, ``fury`` 0-1 the drop section,
    ``chapter`` every eight bars, ``strain`` 0-1 as a breakdown goes on.
    """

    def _clear(self):
        super()._clear()
        self.hit, self.acts, self.age, self.fury, self.chapter, self.strain = False, 0, 999.0, 0.0, 0, 0.0
        self.fast = self.all = self.peak = self.top = self.heard = self.rest = self.begun = 0.0
        self.past = []  # the bass over the last beat and a half, as (when, how much)

    def follow(self, f, hero=None):
        super().follow(f, hero)
        beats, wave = f.dt / self.span, f.audio.wave
        if f.track and f.track.phrase:
            self.hit, self.acts, self.age, self.fury, self.chapter = self.drop, self.drops, self.since, self.storm, self.scene
            self.strain = float(np.clip(1 - self.togo / 40, 0, 1)) if self.togo < 90 else 0.0
            return self
        self.age = min(999.0, self.age + beats)
        self.heard += beats
        self.hit = False
        if wave is not None and len(wave) >= 64 and beats > 0:
            mono = np.asarray(wave).mean(axis=1)
            part = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024))[7:30] / len(mono)
            low, loud = float(np.sqrt(np.square(part).sum())), float(np.sqrt(np.square(mono).mean()))
            k = 1 - np.exp(-beats / 0.25)
            self.fast += (low - self.fast) * k
            self.all += (loud - self.all) * k
            self.peak *= np.exp(-beats / 32)
            self.past.append((self.heard, self.fast))
            while self.past[0][0] < self.heard - 1.5:
                self.peak = max(self.peak, self.past.pop(0)[1])
            self.top = max(self.fast, self.top * np.exp(-beats / 600))
        # The bass is back: clearly more than it has been, and as strong as this song gets
        into = max(self.heard, (getattr(f.track, "elapsed", None) or 0) / self.span)  # beats into the song
        full = self.heard > 8 and self.fast > 0.6 * self.all and f.energy > 0.15
        due = full and into > 60 and self.fast > max(1.3 * self.peak, 0.6 * self.top)
        if (due or full and not self.acts and self.heard > 64) and self.age > 30:
            self.hit, self.age, self.begun, self.fury = True, 0.0, self.ear.beats, 1.0
            self.acts += 1
        goal = float(self.acts > 0 and (self.age < 16 or self.top > 0 and self.fast > 0.38 * self.top))
        self.fury += (goal - self.fury) * (1 - np.exp(-beats / (1 if goal else 5)))
        self.chapter = (self.ear.beats - self.begun) // 32
        self.rest = self.rest + beats if self.drive < 0.45 and self.age > 16 else 0.0
        self.strain = min(1.0, max(0.0, self.rest - 8) / 56)
        return self


def setup(cube):
    g, rng = Place(cube), cube.rng
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    # How far round the floor square each light is, 0 to 4, a corner at every whole number
    a = np.where(np.abs(z) >= np.abs(x), np.where(z < 0, 0.5 + x / 2, 2.5 - x / 2), np.where(x > 0, 1.5 + z / 2, 3.5 - z / 2)) % 4
    lane = (g.lane * 97).astype(int) % LANES
    rough = rng.random((LANES * 2, 64)).astype(np.float32)
    cell = lambda v: ((v + 1) * 31.9).astype(int).clip(0, 63)
    return {
        "hero": Hero("bass"), "score": Story(), "axes": (x, z, y), "up": g.up.astype(np.float32),
        "bin": lane * BINS + (a / 4 * BINS).astype(int) % BINS, "floor": np.flatnonzero(g.up < 0.15),
        "s": rng.random(MANY) * 4, "v": np.zeros(MANY), "lane": rng.integers(0, LANES, MANY),
        "size": rng.integers(2, 6, MANY), "red": rng.random(MANY) < 0.62, "tall": rng.random(MANY).astype(np.float32),
        "ragged": [rough[lane * 2, cell(v)] for v in (y + 0.3 * z, y + 0.3 * x, x * 0.7 + 0.3 * z)],
        "grain": g.grain, "post": g.post | (g.corner), "quarter": g.quarter, "a": a.astype(np.float32),
        "open": 0.0, "calm": 0.0, "bar": 0.0, "hit": 9.0, "elbow": 0.0, "finger": 0.0, "who": 0, "sprays": 0,
        "fist": 0.0, "rng": rng,
    }


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    p = s["score"].follow(f, h)
    ear, beats, rng = p.ear, f.dt / p.span, s["rng"]
    if f.discontinuity:
        s.update(hit=9.0, open=0.0)
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    storm, up = p.fury, s["up"]
    s["calm"] += ((p.drive < 0.45) - s["calm"]) * (1 - np.exp(-beats / 3))
    calm = s["calm"] * (1 - storm)
    still = p.togo < 4 and storm < 0.5  # one bar where nobody moves

    # --- the crowd on the floor ------------------------------------------------------------
    near = 0.65 * p.strain
    push = 0.0 if storm > 0.3 else max(0.55 * calm, min(1.0, 1.6 * near))
    s["open"] += (push - s["open"]) * (1 - np.exp(-beats / 1.5))
    if not still:
        if h.note or ear.beat:  # someone shoves, and everyone near is thrown off
            at = rng.random() * 4
            gap = (s["s"] - at + 2) % 4 - 2
            s["v"] += np.sign(gap) * np.exp(-np.abs(gap) / 0.5) * (1.6 + 1.6 * h.level)
            s["elbow"] = 1.0
        s["v"] += rng.standard_normal(MANY) * np.sqrt(max(beats, 0)) * (0.5 + 0.9 * f.energy)
        s["v"] *= np.exp(-beats / 0.45)
        s["s"] = (s["s"] + s["v"] * beats) % 4
    s["elbow"] *= np.exp(-beats / 0.35)
    corner = np.round(s["s"])
    where = (corner + (s["s"] - corner) * (1 - 0.72 * s["open"])) % 4
    red, white = np.zeros(LANES * BINS, np.float32), np.zeros(LANES * BINS, np.float32)
    b = (where / 4 * BINS).astype(int)
    for k in range(5):
        on = s["size"] > k
        spot = s["lane"][on] * BINS + (b[on] + k) % BINS
        np.add.at(red, spot[s["red"][on]], 1.0)
        np.add.at(white, spot[~s["red"][on]], 1.0)
    i = s["floor"]
    crowd = (0.55 + 0.45 * s["elbow"]) * (1 - 0.75 * storm) * alive * (0.45 if still else 1.0)
    own = np.maximum(p.light, 0.5 * still * p.hero_light)
    rgb[i] += c["crimson"] * (np.minimum(red[s["bin"][i]], 1) * crowd)[:, None]
    rgb[i] += c["white"] * (np.minimum(white[s["bin"][i]], 1) * crowd * 0.9)[:, None]
    # Pushed back, they climb each other up the corners
    if s["open"] > 0.05:
        pile = 0.10 + 0.38 * s["open"] * (0.75 + 0.25 * s["elbow"])
        flick = s["grain"] * 7 + (0 if still else np.floor(s["bar"] * 6 + s["quarter"]) * 0.37)
        seethe = (flick % 1.0 < 0.30) & s["post"]
        body = seethe * np.clip((pile - up) * 20, 0, 1) * s["open"] * crowd
        rgb += np.where((s["grain"] > 0.7)[:, None], c["white"], c["crimson"]) * (body * 0.8)[:, None]
    if calm > 0.05:  # a bruised light far above
        rgb += c["bruise"] * (np.clip((up - 0.95) * 30, 0, 1) * calm * (0.25 + 0.3 * ear.voice) * alive)[:, None]

    # --- the walls ----------------------------------------------------------------------------
    if p.hit:
        s["bar"], s["hit"] = 3.0, 9.0
    was = s["bar"]
    s["bar"] += beats
    if ear.beat and not p.hit:
        s["bar"] += 0.3 * (np.round(s["bar"]) - s["bar"])
    if storm > 0.3 and np.floor(s["bar"] / 4) > np.floor(was / 4):
        s["hit"], s["sprays"] = 0.0, s["sprays"] + 1
    s["hit"] += beats
    scene = p.chapter % 4
    if storm > 0.03:
        axis = (0, 1, 0, 1)[scene]
        if p.acts >= 2:
            axis = (2, 0, 2, 1)[scene]
        t = s["bar"] % 4
        # Stand a beat, charge in one, hold in the crush, fall back
        out = np.interp(t, (0, 0.7, 2.0, 3.0, 4.0), (0.0, 0.16, 1.0, 1.0, 0.0))
        out = out if t < 3 else 1 - (t - 3) ** 1.7
        v, rag = s["axes"][axis], s["ragged"][axis]
        for sign, name in ((-1, "crimson"), (1, "white")):
            d = v * sign - out  # 0 at the front of this wall, and people behind it
            body = np.clip((d + 0.10 * rag + 0.02) * 25, 0, 1) * np.clip((0.12 + 0.30 * rag * (t >= 3) + 0.05 - d) * 14, 0, 1)
            packed = 0.55 + 0.45 * ((s["grain"] * 5 + np.floor(s["bar"] * 4) * 0.31) % 1.0 > 0.35)
            rgb += c[name] * (body * packed * (0.55 + 0.35 * s["elbow"] + 0.3 * (t >= 3)) * storm * alive)[:, None]
        q = s["hit"]
        if q < 1.6:  # bodies thrown out from the crush
            fly = np.clip(1.5 - np.abs(np.abs(v) - 0.85 * q ** 0.6) * 7, 0, 1)
            bits = (s["grain"] * 13 + s["sprays"] * 0.37) % 1.0 < 0.45
            crush = np.clip(1.5 - np.abs(v) * 7, 0, 1) * np.exp(-q / 0.35)
            rgb += c["white"] * ((fly * bits * np.exp(-q / 0.6) + crush) * storm * alive)[:, None]

    rgb *= own

    # --- the finger: one post up, three knuckles ------------------------------------------------
    if h.note:
        s["fist"] = 1.0
        if storm < 0.3 or scene % 2:
            s["who"] = (s["who"] + 1) % 4 if s["finger"] < 0.2 else s["who"]
    s["fist"] *= np.exp(-beats / 0.5)
    want = 1.0 if h.on and (p.acts or p.opened > 16 or calm > 0.5) else 0.0
    s["finger"] += (want * h.level - s["finger"]) * (1 - np.exp(-beats / (0.10 if want else 0.35)))
    up_ = s["finger"]
    if up_ > 0.03 and not still:
        mine = s["quarter"] == s["who"]
        reach = np.where(mine, up_ * (0.55 + 0.5 * max(h.pitch, storm)), up_ * 0.24)
        hand = s["post"] * np.clip((reach - up) * 30, 0, 1)
        tip = s["post"] * mine * np.clip(1.5 - np.abs(up - reach) * 18, 0, 1)
        gain = p.hero_light * alive * (0.5 + 0.5 * s["fist"]) * (0.75 if storm > 0.3 else 0.9)
        rgb *= (1 - 0.5 * mine * hand)[:, None]
        rgb += c["crimson"] * (hand * gain * (0.35 + 0.65 * mine))[:, None] + c["white"] * (tip * gain)[:, None]
