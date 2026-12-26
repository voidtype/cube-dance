"""A desert snake throwing itself sideways. Three slanted bars of sand-gold are its body on the ground:
one at a time they lift off, vanish into the air and land one stride over, never sliding, and each landing
leaves a J-shaped print that cools on the lower edges. In a breakdown it lies buried under a cold blue
night: only its eyes and a rattle on one post, faster as the drop gets closer.

The drop is the strike. A copper line shoots across the cube from corner to corner, then coils flat round
one post. Every growl of the bass springs the coil open and throws the head out along a rail and back; the
snare shakes the rattle on the post across from it. Every eight bars it strikes at another post. From the
second drop there are two snakes, copper and venom green, on opposite posts, striking at each other.
Whenever the bass is at full weight their tracks open across the whole frame: slanted copper bars that widen
with the growl and jump a stride on each kick. Before a drop everything narrows to a thin cold rim.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01. Mefjus & Camo & Krooked - Sidewinder", "artist": "", "bpm": 172.0, "seconds": 206}
SWATCHES = {"sand": "#ffae2e", "copper": "#ff4a0c", "print": "#8a2c06", "night": "#1f2cc8",
            "bone": "#fff0d2", "venom": "#9cff1e"}
POSTS = (5, 1)  # bottom corners in the order they are struck at: the two posts the crowd sees best
STRIDE = 0.74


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
        due = full and into > 60 and self.fast > max(1.3 * self.peak, 0.7 * self.top)
        if (due or full and not self.acts and self.heard > 240) and self.age > 30:
            self.hit, self.age, self.begun, self.fury = True, 0.0, self.ear.beats, 1.0
            self.acts += 1
        goal = float(self.acts > 0 and (self.age < 16 or self.top > 0 and self.fast > 0.38 * self.top))
        self.fury += (goal - self.fury) * (1 - np.exp(-beats / (1 if goal else 5)))
        self.chapter = (self.ear.beats - self.begun) // 32
        self.rest = self.rest + beats if self.drive < 0.45 and self.age > 16 else 0.0
        self.strain = min(1.0, max(0.0, self.rest - 8) / 56)
        return self


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    up = g.up.astype(np.float32)
    column = {}
    for c in (0, 1, 4, 5):  # all the lights standing over each bottom corner
        cx, _, cz = cube.corner_xyz[c]
        idx = np.flatnonzero((np.abs(cube.xyz[:, 0] - cx) < 0.36) & (np.abs(cube.xyz[:, 2] - cz) < 0.36))
        turn = np.arctan2(cube.xyz[idx, 2] - cz * 0.88, cube.xyz[idx, 0] - cx * 0.88) / (2 * np.pi)
        column[c] = (idx, up[idx], turn.astype(np.float32))
    return {
        "hero": Hero("bass", 80, 420), "score": Story(), "column": column, "up": up, "z": z,
        "slant": ((0.86 * x + 0.5 * z) / 1.36).astype(np.float32),
        "track": ((0.86 * x + 0.5 * z + 0.9 * up) / (1.36 * STRIDE)).astype(np.float32),
        "weight": 0.0, "stride": 0.0, "gone": 0.0,
        "ground": np.clip((0.17 - up) * 30, 0, 1).astype(np.float32),
        "stand": np.clip((up - 0.14) * 30, 0, 1).astype(np.float32) * (up < 0.72),
        "bars": [-STRIDE, 0.0, STRIDE], "from": [-STRIDE, 0.0, STRIDE], "fly": [9.0, 9.0, 9.0], "turn": 0,
        "prints": [], "clock": 0.0, "grain": g.grain, "rattle": 0.0, "coil": 0.0, "spin": 0.0,
        "dart": 9.0, "far": 1.0, "side": 0, "spot": 0, "strike": 99.0, "path": None, "calm": 0.0,
    }


def _to(corner, goal):
    """The way along the edges from one corner to another, up and over so it crosses the cube."""
    legs, at = [], corner
    for d in (2, 4, 1, 2):
        if d == 2 or (at ^ goal) & d:
            legs.append((at, at ^ d))
            at ^= d
    return legs


def _snake(f, s, rgb, home, colour, phase, power, show):
    """A coil on a post, and a head that darts out along the ground or the top."""
    idx, up, turn = s["column"][home]
    open_ = 0.10 + 0.075 * s["coil"]  # how far apart the turns are
    level = (up - 0.03 - turn * open_) / open_
    ring = np.abs((level + s["spin"] * phase) % 1.0 - 0.5) * 2
    tall = 5.2 * open_ + 0.05
    body = np.clip((ring - 0.45) * 7, 0, 1) * np.clip((tall - up) * 25, 0, 1)
    rgb[idx] += colour * (body * (0.42 + 0.6 * s["coil"]) * show)[:, None]
    rgb[idx] += f.colour["bone"] * (np.clip(1 - np.abs(up - tall) * 22, 0, 1) * power * show)[:, None]
    # out and back in a beat
    d = s["dart"]
    if d < 1.0:
        out = s["far"] * np.sin(np.pi * min(1.0, d) ** 0.55)
        base = home if s["side"] % 2 == 0 else home | 2
        way = base ^ (4 if (s["side"] // 2) % 2 == 0 else 1)
        i, along = f.cube.route(base, way)
        tongue = np.clip((out - along) * 25, 0, 1)
        head = np.clip(1.5 - np.abs(along - out) * 14, 0, 1)
        rgb[i] += colour * (tongue * 0.75 * show)[:, None]
        rgb[i] += f.colour["bone"] * (head * 1.1 * show)[:, None]


def render(f, rgb):
    s, c, a = f.state, f.colour, f.audio
    h = s["hero"]
    p = s["score"].follow(f, h)
    ear, beats = p.ear, f.dt / p.span
    if f.discontinuity:
        s["prints"].clear()
        s.update(strike=99.0, dart=9.0, coil=0.0)
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    s["calm"] += ((p.drive < 0.45) - s["calm"]) * (1 - np.exp(-beats / 3))
    # How much of the bass is there right now, whatever part of the song this is
    full = min(1.0, max(0.0, (ear.rumble - 0.2) / 0.3)) * min(1.0, max(0.0, (f.energy - 0.45) / 0.3))
    s["weight"] += (full - s["weight"]) * (1 - np.exp(-beats / (0.2 if full > s["weight"] else 1.5)))
    weight = s["weight"]
    calm, storm = s["calm"] * (1 - weight), max(p.fury * (1 - 0.7 * s["calm"] * (1 - weight)), weight)
    hush = min(1.0, p.calm / 24) * (1 - weight)  # the longer the quiet, the less is left
    walk = max(0.45, 1 - 1.25 * storm)

    # --- the walk: one bar at a time leaves the ground and comes down a stride away ---
    s["clock"] += beats
    slow = 4.0 if calm > 0.6 else 1.0
    if ear.beat and calm < 0.6 or s["clock"] >= slow * 1.15:
        s["clock"] = 0.0
        k = s["turn"] % 3
        s["turn"] += 1
        s["from"][k] = s["bars"][k]
        s["bars"][k] += STRIDE
        if s["bars"][k] > 1.2:
            s["bars"][k] -= 3 * STRIDE
        s["fly"][k] = 0.0
    seen = 1 if p.opened < 32 and not p.acts else 3  # it starts with a single bar
    slant, ground, up = s["slant"], s["ground"], s["up"]
    for one in s["prints"]:
        one[0] += beats
    s["prints"] = [one for one in s["prints"] if one[0] < 6][-6:]
    if walk > 0.02:
        for age, at, side in s["prints"]:
            cool = np.exp(-age / 2.2) * walk * (1 - 0.6 * calm) * alive
            stem = np.clip(2 - np.abs(slant - at) * 26, 0, 1) * ground
            hook = np.clip(2 - np.abs(slant - at - 0.13) * 9, 0, 1) * (s["z"] * side > 0.4) * (up < 0.30)
            rgb += c["print"] * (np.maximum(stem, hook * 0.8) * cool)[:, None]
        for k in range(seen):
            was, s["fly"][k] = s["fly"][k], s["fly"][k] + beats / slow
            t = s["fly"][k]
            if t < 0.62:  # in the air: it shows only as a slanted rung on the posts it passes
                q = t / 0.62
                at = s["from"][k] + (s["bars"][k] - s["from"][k]) * q
                tall = 0.12 + 0.50 * np.sin(np.pi * q)
                line = np.clip(1.6 - np.abs(up - tall - 0.16 * s["z"]) * 24, 0, 1) * s["stand"]
                line *= np.abs(slant - at) < 0.5
                rgb += c["sand"] * (line * 0.6 * walk * alive)[:, None]
                continue
            at = s["bars"][k]
            if was < 0.62:
                s["prints"].append([0.0, at, 1 if s["turn"] % 2 else -1])
            slam = np.exp(-(t - 0.62) / 0.35)
            bar = np.clip(2.2 - np.abs(slant - at + 0.25 * up) * 17, 0, 1) * np.maximum(ground, (up < 0.36 + 0.2 * slam) * 0.8)
            tone = c["sand"] + (c["bone"] - c["sand"]) * (0.5 * slam)
            rgb += tone * (bar * (0.42 + 0.75 * slam) * walk * (1 - 0.65 * calm) * alive)[:, None]

    # --- the tracks: slanted bars over the whole frame, as wide as the bass is loud ----
    if weight > 0.03:
        if ear.kick:
            s["stride"] += 0.5
        s["gone"] += (s["stride"] - s["gone"]) * (1 - np.exp(-beats / 0.12)) + 0.06 * beats
        s["stride"] += 0.06 * beats
        off = np.abs((s["track"] - float(s["gone"])) % 1.0 - 0.5) * 2
        wide = 0.10 + 0.30 * ear.rumble + 0.12 * ear.thump
        bars = np.clip((float(wide) - off) * 12, 0, 1)
        lit = np.flatnonzero(bars > 0)
        tone = c["print"] + (c["copper"] - c["print"]) * (0.35 + 0.65 * ear.thump)
        rgb[lit] += tone * (bars[lit] * 0.75 * weight)[:, None]

    # --- night: a cold rim over the desert, and the rattle -----------------------------
    if calm > 0.02:
        low = np.clip(1 - np.abs(up - 0.985) * 40, 0, 1)
        rgb += c["night"] * (low * 0.8 * calm * (1 - storm) * alive * (1 - 0.6 * hush))[:, None]
    lift = max(ear.lift, p.strain) * calm
    if ear.snap:
        s["rattle"] = 1.0
    s["rattle"] *= np.exp(-beats / 0.45)
    shake = max(s["rattle"] * (0.35 + 0.65 * storm), 0.25 * calm + 0.75 * lift)

    # --- the strike ----------------------------------------------------------------------
    if p.hit:
        s["scene"] = 0
    if storm > 0.3 and (p.hit or p.chapter != s.get("scene", 0)):
        s["scene"] = p.chapter
        old = POSTS[s["spot"] % 2]
        s["spot"] += 1
        s["path"], s["strike"] = _to(old, POSTS[s["spot"] % 2]), 0.0
    home = POSTS[s["spot"] % 2]
    away = home ^ 4
    s["strike"] += beats
    if h.note:
        s["dart"], s["far"] = 0.0, 0.45 + 0.55 * h.pitch
        s["side"] += 1
    s["dart"] += beats
    s["coil"] += (h.level * h.on - s["coil"]) * (1 - np.exp(-beats / (0.08 if h.on else 0.5)))
    s["spin"] += beats * (0.12 + 0.6 * s["coil"])

    idx, tall, turn = s["column"][away]
    scale = np.floor((tall - 0.55) * 22)
    tail = (tall > 0.58) * (((scale + np.floor(s["clock"] * 7)) % 2) == 0)
    rgb[idx] += (c["bone"] * 0.5 + c["sand"] * 0.5) * (tail * shake * 0.85 * alive * (1 - 0.6 * hush))[:, None]
    rgb *= p.light * (1 - 0.35 * h.shine * (1 - calm))

    show = p.hero_light * alive
    if storm > 0.03:
        t = s["strike"]
        arrive = np.clip((t - 1.0) * 3, 0, 1)
        two = p.acts >= 2
        _snake(f, s, rgb, home, c["copper"], 1, 0.9, show * storm * arrive)
        _snake(f, s, rgb, home ^ 5, c["copper"], 1, 0.4, show * storm * arrive * 0.6)  # and its shadow behind
        if two:
            _snake(f, s, rgb, away, c["venom"], -1, 0.9, show * storm * arrive * (0.45 if s["side"] % 2 else 1.0))
        if s["path"] and t < 4:
            for j, (start, end) in enumerate(s["path"]):
                i, along = f.cube.route(start, end)
                here = along + j
                front, back = 4.2 * t, 4.2 * max(0.0, t - 0.8)
                line = np.clip((front - here) * 12, 0, 1) * np.clip((here - back) * 5, 0, 1)
                tip = np.clip(1.5 - np.abs(here - front) * 6, 0, 1)
                rgb[i] += c["copper"] * (line * 1.2 * p.hero_light)[:, None] + c["bone"] * (tip * p.hero_light)[:, None]
    else:  # before the drop the growl only shows as two eyes, low on one post
        idx, tall, turn = s["column"][home]
        eyes = np.clip(1.6 - np.abs(tall - 0.30 - 0.12 * h.pitch) * 22, 0, 1)
        rgb[idx] += c["copper"] * (eyes * (0.15 + 1.1 * h.level * h.shine) * show)[:, None]
