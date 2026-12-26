"""Tantalus, for a song called Desire. Three fat crimson fruits with gold hearts hang from the top bar over a pool of
teal water. In the verses the water wells up the front posts for seven beats and shies away on the eighth, and on each
snare a fruit is let down a front post, almost touches it and is snatched back. Twice, on its own, the middle
fruit breaks and splashes up both posts.
Before the bass lands the pool drains and the fruit goes out. Then the curse breaks: the water leaps to the roof
within a beat and surges every bar, level, then sloshing from post to post, while the fruit rains into it.
The next time the same want is upside down: a blazing ceiling of water, and gold fruit shot up at it from the floor."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Desire (Extended Mix)", "artist": "Sub Focus & Dimension", "bpm": 174, "seconds": 264}
SWATCHES = {"deep": "#0070ff", "teal": "#00f0c0", "crest": "#d8fff4", "fruit": "#ff0a30", "gold": "#ffb020"}

# Seconds of warning, how sure it must be, and the sound of the run-up
MOMENTS_BPM = (174,)
MOMENTS = {
    "smash": (3.1, 0.75, "JOGKIUOQOLKKQLJLOUQNMWHIOQMNNRONOJKJOLSOOFQMMFPLNKRSMFJMQHOLPROPCHHJANKNMKKNPLNK"),
    "land": (7.8, 0.84, "GJSMHRMJLPICISJGIRLNKNMSISNKQOJKOQOQMJTQXNKJQIHMXKHOOAEFJCHLGJQONNOPLQONPMRSJLSQ"),
    "again": (2.4, 0.78, "KSPPNNJMLNFIMSKMNNJMOQDIMPINOPQPMGRNNIPMNEONKTOQNHMLNJKJMOLPNHLMPONIMMRLOPRNAFPN"),
    "more": (3.5, 0.79, "JNMNSJGIKLOPIIOOXLMMNNKNYQHMORJMJNNMIRONSRNPJNPMSKPLKLRNJOPOKLLIHIKLHJMLKJIJGLMM"),
    "either": (0.8, 0.84, "ISMLXNPMUNPMROMKSNKKPJJLPLHMKACFKHIJMLSPSSPOISPPJMSRJNROELQOKLROKLNOMQKOEGEHIQHK"),
    "crash": (3.19, 0.80, "NROTNRPSNNNQMIPOJHPOFIONBEONAENMNMNNOPPMNSMLMMKJMOLKPOJIQMLIRNJHQOIIRKHKQNJIOONR"),
    "flip": (7.8, 0.84, "HKLLFMJKCFHHFSMIGPLNPQMPHTMMROMMOLPNJGPNWOLKPJKMYNLNNEIJJHKMKKQNSOONLRNMSMOQMNPP"),
}


class Recall:
    """Knows a few moments of this song by ear. Each is the shape of the five seconds of sound before it, in four
    bands of pitch. When it hears one it counts down to the moment, and keeps the beat from there."""
    CUT = ((1, 6), (6, 18), (18, 44), (44, 97))

    def __init__(self, bpm, **moments):
        self.bpm, self.names = bpm, list(moments)
        self.lead, self.need = (np.array([m[k] for m in moments.values()], float) for k in (0, 1))
        shape = np.array([[ord(c) - 77 for c in m[2]] for m in moments.values()], float).reshape(len(moments), 20, 4)
        shape -= shape.mean(axis=1, keepdims=True)
        self.shape = shape / np.sqrt(np.square(shape).sum(axis=(1, 2), keepdims=True))
        self.window = np.hanning(192)
        self.clear()

    def clear(self):
        self.now, self.power, self.pos = 0.0, np.zeros(4), 0.0
        self.when, self.what = np.linspace(-20, -10, 640), np.full((640, 4), -4.0)
        self.left, self.best = np.full(len(self.names), np.inf), np.zeros(len(self.names))
        self.beat, self.span, self.hits = False, 60 / self.bpm, ()

    def hear(self, f, hit=False):
        if f.discontinuity:
            self.clear()
        rate = getattr(f.track, "rate", 0) if f.track else 0
        if not 0.7 < (rate or 0) < 1.4:
            near = [r for r in ((f.audio.bpm or 0) * m / self.bpm for m in (1, 2, 0.5)) if 0.92 < r < 1.08]
            rate = near[0] if near and abs(near[0] - 1) > 0.02 else 1.0
        self.span = 60 / self.bpm / rate
        dt = f.dt * rate
        self.hits, self.beat = (), False
        if dt <= 0:
            return self
        self.now += dt
        before = np.floor(self.pos)
        self.pos += f.dt / self.span
        if hit:  # lean towards the hits that land near a beat
            off = self.pos - np.rint(self.pos)
            self.pos -= 0.12 * off if abs(off) < 0.22 else 0.0
        was, self.left = self.left, self.left - dt
        wave = f.audio.wave
        if wave is not None and len(wave) == 192:
            spec = np.square(np.abs(np.fft.rfft(np.asarray(wave).mean(axis=1) * self.window)))
            self.power += (np.array([spec[a:b].sum() for a, b in self.CUT]) - self.power) * (1 - np.exp(-dt / 0.12))
            if self.now - self.when[-1] > 0.012:
                self.when[:-1], self.what[:-1] = self.when[1:].copy(), self.what[1:].copy()
                self.when[-1], self.what[-1] = self.now, np.log10(self.power + 1e-4)
            at = self.now - 0.25 * np.arange(19, -1, -1)
            heard = np.stack([np.interp(at, self.when, self.what[:, b]) for b in range(4)], 1)
            heard -= heard.mean(axis=0)
            np.maximum(heard, -1.5, out=heard)
            score = (self.shape * heard).sum(axis=(1, 2)) / (np.sqrt(np.square(heard).sum()) + 0.15)
            sure = (score > self.need) & (score > self.best)
            self.best[sure], self.left[sure] = score[sure], self.lead[sure]
        self.hits = tuple(n for n, a, b in zip(self.names, was, self.left) if a > 0 >= b)
        old = self.left < -6
        self.left[old], self.best[old] = np.inf, 0.0
        if self.hits:
            self.pos = 0.0
        self.beat = bool(self.hits) or np.floor(self.pos) > before
        return self

    def togo(self, *names):
        """Beats until the nearest of these, 99 when none is coming."""
        left = [t for n, t in zip(self.names, self.left) if n in names and 0 < t < 90]
        return min(left) * self.bpm / 60 if left else 99.0


class Weight:
    """How loud and how low it really is, and the moment the bass lands."""

    def __init__(self):
        self.peak, self.top, self.low, self.slow, self.fast = 0.5, 0.34, 0.0, 0.05, 0.0
        self.amp, self.held, self.since = 0.3, 0.0, 0.0
        self.slam = False

    def hear(self, f, beats):
        wave, dt = f.audio.wave, f.dt
        self.since += beats
        self.slam = False
        if wave is None or len(wave) < 64 or dt <= 0:
            self.amp += (min(1.0, f.energy) - self.amp) * 0.2
            return self
        mono = np.asarray(wave).mean(axis=1)
        loud = float(np.sqrt(np.square(mono).mean()))
        total = np.cumsum(mono)
        low = float(np.sqrt(np.square((total[16:] - total[:-16]) / 16).mean()))
        self.fast += (low - self.fast) * (1 - np.exp(-dt / 0.05))
        self.top = max(self.fast, self.top * np.exp(-dt / 300))
        self.held = self.held + dt if self.fast > 0.5 * self.top else 0.0
        self.slam = self.held > 0.12 and self.slow < 0.36 * self.top and self.since > 14
        self.slow += (low - self.slow) * (1 - np.exp(-dt / 0.7))
        self.peak = max(0.3, self.peak * np.exp(-dt / 200), self.peak + (loud - self.peak) * (1 - np.exp(-dt / 0.4)))
        self.amp += (min(1.0, loud / self.peak) - self.amp) * (1 - np.exp(-dt / 0.35))
        self.low = min(1.0, self.fast / self.top)
        if self.slam:
            self.since = 0.0
        return self


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    side = (np.abs(z) < 0.80) & (np.abs(x) > 0.8)
    front = z > 0.75
    return {
        "hero": Hero("voice", 300, 1400), "score": Score(), "ears": Weight(), "mind": Recall(*MOMENTS_BPM, **MOMENTS),
        "x": x, "y": y, "u": np.where(side, z, x), "front": front,
        "post": (np.abs(x) > 0.75) & (np.abs(z) > 0.75), "right": x > 0,
        "calm": np.where(front, 1.0, np.where(side & (z > 0.05), 0.55, 0.06)).astype(np.float32),
        "wild": np.where(front, 1.0, np.where(side, 0.60, 0.10)).astype(np.float32), "spread": 0.0,
        "lane": (0.5 * (x > 0) + 0.25 * (z < 0)).astype(np.float32),
        "water": -0.8, "flow": 0.0, "tilt": 0.0, "fall": 0.0, "dip": np.zeros(2), "turn": 0,
        "since": 999.0, "over": False, "past": False, "raging": False, "smash": 99.0, "dim": 1.0, "glow": 0.0, "sway": 0.0,
    }


def render(f, rgb):
    s, c = f.state, f.colour
    score = s["score"].follow(f, s["hero"])
    ear, mind = score.ear, s["mind"].hear(f, score.ear.kick or score.ear.snap)
    beats = f.dt / mind.span
    w = s["ears"].hear(f, beats)
    if f.discontinuity:
        s.update(since=999.0, over=False, raging=False, water=-0.8, smash=99.0, dim=1.0)
    s["since"] += beats
    since_ = s["since"]
    s["smash"] += beats
    # The two landings end alike. If only the end of one was heard, go by whether the first has been already.
    late = "either" in mind.hits and since_ > 2
    big = "land" in mind.hits or "flip" in mind.hits or late
    if big or w.slam and s["since"] > 14 or "again" in mind.hits or "more" in mind.hits:
        s["over"] = "flip" in mind.hits or late and s["past"] or s["over"] and "land" not in mind.hits
        s["since"], s["raging"], w.since = 0.0, True, 0.0
    if "smash" in mind.hits or "crash" in mind.hits:
        s["smash"], s["over"], s["past"] = 0.0, False, "crash" in mind.hits
    since, broke = s["since"], s["smash"]
    if since > 12 and w.slow < 0.42 * w.top:
        s["raging"] = False  # the bass has gone again
    raging = s["raging"]
    over = s["over"]
    beat = int(mind.pos) % 8
    part = mind.pos % 1.0
    y = -s["y"] if over else s["y"]
    x, u = s["x"], s["u"]
    loud = w.amp ** 1.2

    # Held under: the pool drains and the fruit goes out, until the bass comes
    togo = mind.togo("land", "flip", "either")
    little = mind.togo("smash", "crash", "again", "more")
    want = 0.05 if togo < 1.9 else 0.22 if little < 2.4 else 1.0
    s["dim"] += (want - s["dim"]) * (1 - np.exp(-beats / (0.3 if want < s["dim"] else 0.05)))
    drained = togo < 2.4

    # The water: it wants, and shies away. Once the bass is in it surges right up, every bar.
    scene = int(mind.pos // 32) % 3
    tilt = 0.0
    if drained:
        goal, quick = -1.35, 0.45
    elif raging and since < 3:
        goal, quick = 1.35, 0.16
    elif raging:
        step = beat % 4
        if scene == 0:    # one great heave a bar
            goal, quick = (1.25, 0.7, 0.15, -0.25)[step], 0.24
        elif scene == 1:  # it slops from one post to the other
            goal, quick, tilt = 0.30, 0.3, (0.95, 0.6, -0.95, -0.6)[step]
        else:             # two quick ones and a long one
            goal, quick = (0.9, -0.1, 1.25, 0.4, 0.9, -0.1, 1.25, -0.4)[beat], 0.18
    elif broke < 9:       # the splash of the one that fell
        goal, quick = 1.3 - 0.07 * broke if beat % 2 == 0 else 0.95 - 0.06 * broke, 0.16
    else:
        goal = -0.62 if beat == 7 else -0.45 + (0.65 + 0.35 * w.amp) * beat / 6
        quick = 0.2 if beat == 7 else 0.7
    s["water"] += (goal - s["water"]) * (1 - np.exp(-beats / quick))
    s["tilt"] += (tilt - s["tilt"]) * (1 - np.exp(-beats / 0.25))
    s["flow"] += beats * (0.25 + 0.4 * w.low + 0.5 * raging)
    flow = s["flow"]
    kick = ear.thump * (0.4 + 0.6 * w.amp)
    level = s["water"] + s["tilt"] * x
    under = y - level - 0.10 * kick - (0.04 + 0.08 * kick) * np.sin(5 * u + 2.1 * flow)
    wet = np.clip(-under / 0.03, 0, 1)
    bands = np.sin(7.5 * y + 2.2 * np.sin(3.1 * u + 0.8 * flow) - 2.6 * flow)
    bands = np.clip((bands + (0.12 if raging else 0.60 if broke < 9 else 0.10) + 0.4 * w.low) * 4, 0, 1)
    power = 1.0 if raging or broke < 9 else 0.55 + 0.35 * loud
    fine = min(1.0, 5 * f.energy)
    s["spread"] += (float(raging) - s["spread"]) * (1 - np.exp(-beats / (0.1 if raging else 2.0)))
    near = s["calm"] + (s["wild"] - s["calm"]) * s["spread"]  # the drop goes right round, the wanting is out front
    pool = wet * (0.12 + 0.88 * bands) * power * near * fine
    deep = np.clip(-under * 0.75 - 0.1, 0, 1)
    if over:  # the ceiling is lit through, the depth of it is near white
        rgb += (pool * deep)[:, None] * (0.45 * c["crest"] + 0.55 * c["teal"]) + (pool * (1 - deep))[:, None] * c["deep"]
    else:
        rgb += (pool * (1 - deep))[:, None] * c["teal"] + (pool * deep)[:, None] * c["deep"]
    crest = np.clip(1.6 - np.abs(under) / (0.07 + 0.06 * raging), 0, 1) * power * near * fine
    rgb += crest[:, None] * c["crest"]

    # The bough: three fat ones across the whole depth of the bar
    s["sway"] += beats * 0.25
    s["glow"] += ((s["hero"].level if s["hero"].on else 0.0) - s["glow"]) * (1 - np.exp(-beats / 0.4))
    if ear.snap:
        s["turn"] ^= 1
        s["dip"][s["turn"]] = 1.0
    s["dip"] *= np.exp(-beats / 0.8)
    shake = 0.05 * np.sin(np.pi * s["sway"]) + 0.12 * ear.crack * (1 if s["turn"] else -1)
    place = (u - shake + 0.30) % 0.60 - 0.30
    size = 0.20 + 0.03 * s["glow"] + 0.03 * ear.crack
    hang = np.clip((y - 0.70) * 20, 0, 1)
    gap = np.abs(place) + 0.10 * np.clip(0.95 - y, 0, 0.3) * 3
    if broke < 9:  # the middle one bursts along the bar and is gone, then grows back
        burst = min(1.0, broke * 1.4)
        shell = np.abs(np.abs(x) - 1.0 * burst)
        gone = np.abs(x) < 0.32
        gap = np.where(gone, gap + 0.4 * max(0.0, 1 - broke / 9), gap)
        gap = np.where(s["front"], np.minimum(gap, shell + 0.25 * min(1.0, broke / 4)), gap)
    ripe = hang * np.clip((size - gap) * 18, 0, 1) * (np.abs(u) < 0.86)
    core = ripe * (gap < 0.36 * size)
    # and the ones that are let down, or fall
    if raging:
        s["fall"] += beats * (0.5 if not over else 0.75)
        away = np.abs((y + 2 * s["fall"] + 2 * s["lane"]) % 1.0 - 0.5)
        big_ = 0.20
        dry = y > (level if since > 4 else -0.9)
    else:
        s["fall"] = 0.0
        reach = np.maximum(0.15, 0.95 - np.maximum(level, -0.6))
        away = np.abs(y - (1.0 - s["dip"][s["right"].astype(int)] * (reach - 0.15)))
        big_ = 0.21
        dry = y > level
    drop = np.where(s["post"] & dry, np.clip((big_ - away) * 20, 0, 1), 0)
    core = np.maximum(core, drop * (away < 0.36 * big_))
    ripe = np.maximum(ripe, drop)
    rgb *= (1 - 0.97 * ripe)[:, None]
    shine = (0.62 + 0.38 * max(loud, s["glow"])) * near * fine
    skin_, heart = (c["gold"], c["fruit"]) if over else (c["fruit"], c["gold"])
    rgb += ((ripe - core) * shine)[:, None] * skin_ + (core * shine)[:, None] * heart
    # Each one that goes in throws up gold
    if raging or broke < 3:
        hit = ear.crack if raging else max(0.0, 1 - broke / 3)
        splash = np.clip(1.3 - np.abs(under - 0.30 * (1 - hit)) / 0.12, 0, 1) * hit * s["post"]
        rgb += splash[:, None] * c["gold"]
    np.clip(rgb, 0, 1, out=rgb)
    rgb *= score.light * s["dim"]
