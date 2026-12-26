"""Tantalus, for a song called Desire. Crimson fruit with gold hearts hangs along the top edge over a
pool of teal water. The water creeps up the posts for seven beats and shies away on the eighth, and on
each snare a fruit dips down a front post, almost touches it and is snatched back.
The drop breaks the curse: the pool leaps to the roof, then heaves up and down every bar while the
fruit rains into it. The next drop is the same want upside down: water on the ceiling, fruit falling up.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Desire (Extended Mix)", "artist": "Sub Focus & Dimension", "bpm": 174, "seconds": 264}
SWATCHES = {"deep": "#0068a0", "teal": "#00d8b0", "crest": "#c8fff0", "fruit": "#ff0c34", "gold": "#ffb428"}


class Weight:
    """How loud and how low it really is, and the moment the bass lands, even if no deck says so."""

    def __init__(self):
        self.peak, self.top, self.low, self.slow, self.fast = 0.5, 0.10, 0.0, 0.05, 0.0
        self.amp, self.held, self.since = 0.3, 0.0, 0.0
        self.slam = False

    def hear(self, f, span):
        wave, dt = f.audio.wave, f.dt
        self.since += dt / span
        self.slam = False
        if wave is None or len(wave) < 64 or dt <= 0:
            self.amp += (min(1.0, f.energy) - self.amp) * 0.2
            self.low = f.audio.bass
            return self
        mono = np.asarray(wave).mean(axis=1)
        loud = float(np.sqrt(np.square(mono).mean()))
        total = np.cumsum(mono)
        n = max(2, len(mono) // 12)
        low = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
        self.fast += (low - self.fast) * (1 - np.exp(-dt / 0.05))
        self.top = max(self.fast, self.top * np.exp(-dt / 200))
        self.held = self.held + dt if self.fast > 0.5 * self.top else 0.0
        self.slam = self.held > 0.12 and self.slow < 0.32 * self.top and self.since > 24
        self.slow += (low - self.slow) * (1 - np.exp(-dt / 1.6))
        self.peak = max(0.3, self.peak * np.exp(-dt / 200), self.peak + (loud - self.peak) * (1 - np.exp(-dt / 0.4)))
        self.amp += (min(1.0, loud / self.peak) - self.amp) * (1 - np.exp(-dt / 0.35))
        self.low = min(1.0, self.fast / self.top)
        if self.slam:
            self.since = 0.0
        return self


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    side = (np.abs(z) < 0.88) & (np.abs(x) > 0.88)
    u = np.where(side, z, x).astype(np.float32)
    return {
        "hero": Hero("voice", 300, 1400), "score": Score(), "ears": Weight(), "y": y.astype(np.float32), "u": u,
        "bough": np.abs(y) > 0.86, "post": (np.abs(x) > 0.8) & (np.abs(z) > 0.8),
        "which": (x > 0).astype(int) ^ (z < 0).astype(int),
        "lane": np.array([0.0, 0.5])[(x > 0).astype(int)] + 0.25 * (z < 0),
        "near": (0.55 + 0.45 * np.clip(z + 0.6, 0, 1)).astype(np.float32),
        "water": -0.8, "flow": 0.0, "sway": 0.0, "fall": 0.0, "dip": np.zeros(2), "turn": 0,
        "drops": 0, "since": 999.0, "flip": 0.0, "began": 0, "glow": 0.0,
    }


def render(f, rgb):
    s, c = f.state, f.colour
    score = s["score"].follow(f, s["hero"])
    ear, span, w = score.ear, score.span, s["ears"].hear(f, score.span)
    beats = f.dt / span
    if f.discontinuity:
        s.update(since=999.0, drops=0, water=-0.8)
        s["dip"][:] = 0
    s["since"] += beats
    if (score.drop or w.slam) and s["since"] > 20:
        s["since"], s["began"] = 0.0, ear.beats
        s["drops"] += 1
        w.since = 0.0
    since = s["since"]
    heavy = float(np.clip(w.slow / w.top / 0.38, 0, 1)) if w.top > 0.09 else 0.35  # is the bass in?
    if since < 8:
        heavy = 1.0
    raging = heavy > 0.62 and s["drops"] > 0
    over = s["drops"] % 2 == 0 and s["drops"] > 0  # the second time round, upside down
    y = -s["y"] if over else s["y"]
    u = s["u"]
    beat = (ear.beats - s["began"]) % 8

    # The water: it wants, and shies away. In the drop it heaves right up, every bar.
    if since < 2.5:
        goal, quick = 1.25, 0.18
    elif raging:
        wide = (0.75, 0.2, -0.25, -0.55, 0.3, -0.1, -0.4, -0.7)[beat] if s["score"].scene % 2 else \
               (0.95, 0.35, -0.2, -0.6)[beat % 4]
        goal, quick = wide, 0.30
    else:
        goal = -0.88 if beat == 7 else -0.8 + (0.55 + 0.5 * w.amp) * beat / 6
        quick = 0.22 if beat == 7 else 0.9
    s["water"] += (goal - s["water"]) * (1 - np.exp(-beats / quick))
    s["flow"] += beats * (0.25 + 0.6 * w.low + 0.5 * raging)
    flow = s["flow"]
    level = s["water"] + 0.16 * ear.thump * (0.4 + 0.6 * w.amp)
    surface = level + (0.05 + 0.10 * ear.thump) * np.sin(5 * u + 2.1 * flow)
    under = y - surface
    wet = np.clip(-under / 0.03, 0, 1)
    bands = np.sin(8.5 * y + 2.4 * np.sin(3.1 * u + 0.8 * flow) - 1.7 * flow)
    shut = 0.5 - 0.5 * w.low  # the bass opens the bands of light wider
    bands = np.clip((bands - shut) * 5, 0, 1)
    loud = w.amp ** 1.4
    power = 0.18 + 0.82 * loud * (0.7 + 0.3 * heavy)
    pool = wet * (0.10 + 0.9 * bands) * power * s["near"]
    deep = np.clip(-under * 0.8, 0, 1)
    rgb += (pool * (1 - deep))[:, None] * c["teal"] * 0.8 + (pool * deep)[:, None] * c["deep"] * 0.85
    crest = np.clip(1.6 - np.abs(under) / (0.045 + 0.05 * heavy), 0, 1) * power
    rgb += crest[:, None] * c["crest"] * 0.9

    # The bough: fruit all along the top, shivering sideways as the snare plucks it.
    s["sway"] += beats * 0.25
    s["glow"] += ((s["hero"].level if s["hero"].on else 0.0) - s["glow"]) * (1 - np.exp(-beats / 0.4))
    if ear.snap:
        s["turn"] ^= 1
        s["dip"][s["turn"]] = 1.0
    s["dip"] *= np.exp(-beats / 0.75)
    shake = 0.05 * np.sin(np.pi * s["sway"]) + 0.10 * ear.crack * (1 if s["turn"] else -1)
    gap = np.abs((u - shake + 0.25) % 0.5 - 0.25)
    size = 0.115 + 0.035 * s["glow"] + 0.03 * ear.crack
    ripe = np.where(s["bough"] & (y > 0), np.clip((size - gap) * 25, 0, 1), 0) * (1 - 0.85 * wet)
    core = ripe * (gap < 0.34 * size)
    # and the ones that fall
    if raging:
        s["fall"] += beats * 0.5
        away = np.abs((y + 2 * s["fall"] + 2 * s["lane"]) % 1.0 - 0.5)
        big = 0.17
        dry = y > (level if since > 6 else -0.7)  # the first of them can be seen going down through it
    else:
        s["fall"] = 0.0
        reach = np.maximum(0.1, 0.95 - max(level, -0.6))  # nearly down to the water, never in it
        low = 1.0 - s["dip"] * (reach - 0.22)
        away = np.abs(y - low[s["which"]])
        big = 0.15 + 0.05 * s["dip"][s["turn"]]
        dry = y > level + 0.05
    drop = np.where(s["post"] & dry, np.clip((big - away) * 25, 0, 1), 0)
    ripe = np.maximum(ripe, drop)
    core = np.maximum(core, drop * (away < 0.36 * big))
    rgb *= (1 - ripe)[:, None]
    shine = (0.22 + 0.85 * loud + 0.2 * s["glow"]) * s["near"]
    rgb += ((ripe - core) * shine)[:, None] * c["fruit"] + (core * shine)[:, None] * c["gold"]
    # Each one that goes in throws up gold
    if raging:
        splash = np.clip(1 - np.abs(under - 0.22 * (1 - ear.crack)) / 0.10, 0, 1) * ear.crack
        rgb += splash[:, None] * c["gold"] * 0.9
    np.clip(rgb, 0, 1, out=rgb)
    rgb *= score.light
