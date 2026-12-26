"""Two warm wax figures softening. A rose one and an amber one lean in from opposite sides of the cube, each holding
the rails between them with soft fingers, on one slow shared pulse. Left quiet for long they melt down to a single dim blob.

When the weight lands the wax lets go, a different way each time. First it floods: gold up the posts on one side, hot pink
on the other, over the whole floor, sloshing on the pulse. Then it pours: pink wax comes over the roof and down
all four corners in long round-ended runs, into an amber pool. Then the two press through each other and come out in each
other's colour. After eight bars of any of them the pair is back, still pressing, and every chord sends a warm ripple through.
"""

from math import exp

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "9365305_Make_Love_Extended_Mix", "artist": "", "bpm": 124.0, "seconds": 269}
SWATCHES = {"rose": "#ff1450", "amber": "#ff8a00", "peach": "#ffc9a0", "plum": "#4a0238"}
KNOBS = {"melt": Knob(1.0, 0.2, 2.0), "glow": Knob(1.0, 0.3, 1.5), "lean": Knob(0.0, -0.5, 0.6)}
PADS = {"press": Pad("fire", "peach"), "touch": Pad("hold", "rose")}


def setup(cube):
    rng = cube.rng
    return {"hero": Hero("stab", 300, 1800), "score": Score(fade=False), "land": Land(1.35), "at": Place(cube),
            "xyz": cube.xyz.astype(np.float32), "lumps": rng.random((2, 4)) * TAU,
            "drip": rng.random(cube.n).astype(np.float32), "lane": rng.random(len(cube.runs)),
            "turn": 0.0, "to": 0, "pose": 0, "press": 1.0, "swapped": 0, "reach": 0.9, "slow": 0.0, "swell": 0.0,
            "ripples": [], "big": 0.0, "want": 0.0, "rest": 99.0, "times": 0, "scene": 0, "crossed": False, "run": 0.0, "act": 0.0}


def _pose(p, n, turn):
    """Which way the pair faces: across, front to back, then one above the other. Rolls between them."""
    a = turn * np.pi / 2
    x, y, z = p.T
    if n % 3 == 0:  # across, turning to front and back
        return x * np.cos(a) + z * np.sin(a), y, z * np.cos(a) - x * np.sin(a)
    if n % 3 == 1:  # front and back, turning to up and down
        return z * np.cos(a) + y * np.sin(a), y * np.cos(a) - z * np.sin(a), -x
    return y * np.cos(a) + x * np.sin(a), y * np.sin(a) - z * np.cos(a), z * np.sin(a) - x * np.cos(a)


def _body(depth, long, big, edge=0.05):
    """A soft body: a bright skin, fading into its middle, with a hard front and back. 0 to 1."""
    solid = np.clip(depth / edge, 0, 1) * np.clip((long - depth) / edge, 0, 1)
    return solid * (0.42 + 0.20 * big + (0.58 - 0.20 * big) * np.exp(-np.clip(depth, 0, 9) * 4.5)), solid


def _melt(v, c, w, pulse, thump):
    """The wax let go: how bright each light is, and in which colour. A flood from the floor or a pour from the roof."""
    x, y, z = v["xyz"].T
    at, age = v["at"], w.since
    high = y + 1.3  # metres from the floor
    lane = at.lane
    side = (x + 0.25 * np.sin(3 * z + v["slow"]) > 0) ^ bool(w.count // 16 % 2)
    if w.turn % 3 == 0:  # flood: two tides of wax that swap sides every four bars
        level = 0.55 + 1.85 * min(1.0, age / 0.5) + 0.30 * np.exp(-age / 4) - 0.5 * min(1.0, age / 12)
        level = level - 0.75 * (1 - pulse) * min(1.0, age / 6)
        top = level * (0.72 + 0.28 * np.sin(lane * 40 + side * 2)) + 0.12 * np.sin(2.4 * (x - z) + v["slow"] * TAU)
        depth = top - high
        body = np.clip(depth / 0.05, 0, 1) * (0.62 + 0.38 * np.exp(-np.maximum(depth, 0) / 0.25))
        return body * (0.85 + 0.15 * thump), np.where(side[:, None], c["amber"], c["rose"]), np.clip(1 - np.abs(depth - 0.08) / 0.10, 0, 1)
    # pour: down the corners in separate runs, each with a fat round end, over and over
    off = np.minimum(np.abs(x), np.abs(z))
    run = 3.4 * np.clip((age - 0.25 * lane) / 1.6, 0, 1) ** 1.3 if age < 8 else None
    if run is None:
        run = 3.4 * ((age - 8) / 8 + lane) % 5.2
    down = 2.6 - high + 0.9 * (1.3 - off) * (high < 2.2)  # further from the corner comes later
    depth = run - down
    long = 9.0 if age < 8 else 2.4
    drip = (depth > 0) * (depth < long) * (0.60 + 0.40 * np.exp(-np.maximum(depth, 0) / 0.30))
    roof = (high > 2.2) * np.clip(1.5 - np.maximum(off - 0.2, 0) * 0.3, 0, 1) * (0.55 + 0.3 * thump)
    pool = (high < 0.35) * (off < 1.35 * min(1.0, max(0.0, age - 1.2) / 2)) * (0.45 + 0.35 * pulse)
    hue = np.where((pool > drip)[:, None], c["amber"], c["rose"])
    return np.maximum(np.maximum(drip, roof), pool), hue, (depth > 0) * np.clip(1 - np.abs(depth - 0.10) / 0.12, 0, 1)


class Land:
    """Hears the weight of the track arrive. There's no map of this song on the deck, so the ear has to do it.

    ``drop`` is True on the frame it lands, ``drops`` counts them, ``since`` is beats since, ``count`` whole beats
    since, ``storm`` 0-1 while the weight lasts, ``cut`` the light left while the bottom has just fallen out, and
    ``turn`` picks a new version of the drop each time. It carries on over jumps, so a cue never repeats itself.
    """

    def __init__(self, leap=1.35, rest=40, floor=0.62, hold=1.0, box=16, keep=0.45, least=0.02):
        self.leap, self.rest, self.floor, self.hold, self.box = leap, rest, floor, hold, box
        self.keep, self.least, self.turn = keep, least, -1
        self.clear()

    def clear(self):
        self.past, self.clock, self.top, self.now, self.wide, self.low, self.gap = [], 0.0, 1e-3, 0.0, 0.0, 0.0, 0.0
        self.since, self.quiet, self.drops, self.count, self.storm, self.hush, self.cut = 999.0, 0.0, 0, 0, 0.0, 0.0, 1.0
        self.hit, self.drop, self.heavy = 9.0, False, False

    def follow(self, f, s):
        if f.discontinuity:
            self.clear()
        beats, wave, self.drop = f.dt / s.span, f.audio.wave, False
        x = f.audio.bass * 0.3
        if wave is not None and len(wave) >= 64:  # only the bottom end
            total = np.cumsum(np.asarray(wave, np.float32).mean(axis=1))
            x = float(np.sqrt(np.square((total[self.box:] - total[:-self.box]) / self.box).mean()))
        self.clock += beats
        self.since = min(999.0, self.since + beats)
        self.past.append((self.clock, x))
        while self.past[0][0] < self.clock - 14:
            self.past.pop(0)
        self.now = max(v for at, v in self.past if at > self.clock - 1.1)  # the loudest hit of the last beat
        before = max((v for at, v in self.past if at < self.clock - 0.6), default=9.0)
        self.top = max(self.now, self.top * np.exp(-beats / 1500))
        back = self.gap > 0 and x > 0.8 * self.top  # straight back in after a gap
        leapt = x > self.leap * before and x > self.floor * self.top
        due = self.since > self.rest or self.since > 8 and x > 2.5 * self.hit  # or far bigger than the last one
        if self.clock > 24 and due and x > self.least and (back or leapt):
            self.drop = self.heavy = True
            self.since, self.count, self.low, self.hit = 0.0, 0, 0.0, x
            self.drops += 1
            self.turn += 1
        self.wide += (self.now - self.wide) * (1 - np.exp(-beats / 2))
        if self.since > 10:
            self.heavy = self.heavy and self.wide > self.keep * self.top
        self.quiet = 0.0 if self.heavy else self.quiet + beats
        self.count += s.ear.beat and self.since > 0.5
        self.storm += (self.heavy - self.storm) * (1 - np.exp(-beats / (0.05 if self.heavy else 3)))
        self.low = self.low + beats if self.since > 8 and self.now < 0.55 * before else 0.0
        gone = self.low > self.hold and f.energy > 0.02
        self.gap = 2.0 if gone else self.gap - beats
        self.hush += (gone - self.hush) * (1 - np.exp(-beats / (0.15 if gone else 0.4)))
        if self.drop:
            self.hush = 0.0
        self.cut = 1 - 0.94 * self.hush * float(np.clip(2 - self.low / 8, 0, 1))
        return self


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v["ripples"], v["press"] = [], 1.0
    w = v["land"].follow(f, s)
    want, lands = float(w.heavy), w.drop
    v["times"] = w.drops
    melting = w.heavy and w.turn % 3 != 2 and w.since < 32
    v["big"] += (want - v["big"]) * (1 - exp(-beats / (0.05 if want > v["big"] else 2.0)))
    big = v["big"]

    # --- the shared pulse, and the swelling of each chord
    v["slow"] = (v["slow"] + beats / 2) % 64
    pulse = 0.5 + 0.5 * np.cos(TAU * v["slow"])
    v["swell"] += (h.level - v["swell"]) * (1 - exp(-beats / (0.15 if h.level > v["swell"] else 0.9)))
    if h.note and h.since == 0 and (not v["ripples"] or v["ripples"][-1] > 0.35):
        v["ripples"] = v["ripples"][-4:] + [0.0]
    v["ripples"] = [r + beats * 0.75 for r in v["ripples"] if r < 2.6]

    # --- pressing through each other, and rolling over between
    v["turn"] = min(1.0, v["turn"] + beats / 3) if v["to"] else 0.0
    if v["turn"] >= 1:
        v["pose"], v["to"], v["turn"] = v["pose"] + 1, 0, 0.0
    if lands or f.pad["press"].pressed:
        v["crossed"] ^= big > 0.5 and v["press"] > 0.5
        v["press"], v["swapped"], v["act"] = 0.0, v["swapped"] + 1, 0.0
    v["act"] += beats
    if big > 0.5 and v["act"] > 16 and v["press"] >= 1:  # again, and every other time from a new side
        v["press"], v["swapped"], v["act"], v["crossed"] = 0.0, v["swapped"] + 1, 0.0, not v["crossed"]
        v["to"] = int(v["swapped"] % 2 == 0)
    if big < 0.3 and s.scene != v["scene"] and s.scene % 2 == 0:
        v["to"] = 1
    v["scene"] = s.scene
    v["press"] = min(1.0, v["press"] + beats / 7)

    ease = v["turn"] ** 2 * (3 - 2 * v["turn"])
    a, b, d = _pose(v["xyz"], v["pose"], ease)
    # How far each reaches in from its own side. They lean closer as the song opens up, and never quite rest
    acts = min(3, s.opened // 32)
    close = 0.92 + 0.07 * acts + 0.12 * f.energy + k["lean"]
    if s.calm > 8:
        close = 1.36  # the breakdown: just touching, softest of all
    if f.pad["touch"].held:
        close = 1.55
    v["reach"] += (close - v["reach"]) * (1 - exp(-beats / 6))
    reach = v["reach"] + 0.08 * pulse + 0.16 * v["swell"]
    sag = 0.20 * k["melt"] * (1 + 0.8 * (s.calm > 8))
    n1 = np.sin(b * 2.1 + v["lumps"][0, 0] + 0.35 * v["slow"]) * np.cos(d * 1.7 + v["lumps"][0, 1])
    n2 = np.sin(b * 1.9 + v["lumps"][1, 0] - 0.30 * v["slow"]) * np.cos(d * 2.0 + v["lumps"][1, 1])
    low = -v["xyz"][:, 1] / 1.3
    layer = np.sign(b) * (0.5 if v["times"] >= 2 else 0.0)  # cut in two: one half goes first
    past = v["press"]
    if big > 0.02 or past < 1:
        go = np.clip(past * (1.6 if v["times"] >= 2 else 1.0) - 0.3 * (layer + 0.5) * (v["times"] >= 2), 0, 1)
        go = go * go * (3 - 2 * go)
        beyond = 0.05 * pulse + 0.10 * v["swell"]
        splash = 0.80 * np.sin(np.pi * np.clip((v["act"] - 5.5) / 6, 0, 1)) ** 2  # they land on the far side
        front1 = (-1.45 + reach) * (1 - big) + big * (-0.35 + 1.30 * go + beyond * (1 - 2 * go) + splash)
        long = 0.60 + 0.16 * big + 0.18 * np.sin(np.pi * go)
    else:
        front1, long = -1.45 + reach, 0.60
    front2 = front1 + sag * (low + 0.7 * n2)
    front1 = front1 + sag * (low + 0.7 * n1)
    skin1, solid1 = _body(front1 - a, long, big)
    skin2, solid2 = _body(front2 + a, long, big)
    # Once through, each stands where the other was, in the other's colour
    one, two = (c["amber"], c["rose"]) if v["crossed"] else (c["rose"], c["amber"])
    alone = float(np.clip((w.quiet - 6) / 12, 0, 1)) if not w.heavy else 0.0
    alone = max(alone, w.hush)
    skin2, solid2 = skin2 * (1 - alone), solid2 * (1 - alone)  # one dim blob is all that's left
    skin1 = skin1 * (1 - 0.45 * alone)
    warm = k["glow"] * (0.55 + 0.15 * pulse + 0.12 * ear.thump + 0.50 * big)
    both = solid1 * solid2
    rgb += (skin1 * warm * (1 - both))[:, None] * one + (skin2 * warm * (1 - both))[:, None] * two

    # --- wax running down the posts behind them
    v["run"] = (v["run"] + beats * (0.05 + 0.03 * k["melt"])) % 100
    at = v["at"]
    head = (v["run"] * (0.7 + 0.6 * at.lane) + at.lane * 7) % 1.5
    drop_ = head - (1 - at.up)
    wax = at.post * (at.lane < 0.20) * np.clip(1 - drop_ / 0.32, 0, 1) * (drop_ > 0) * (1 - 0.4 * big)
    rgb += (wax * 0.6 * (1 - solid1) * (1 - solid2))[:, None] * np.where((a < 0)[:, None], one, two)
    rgb *= w.cut
    if melting:  # over the whole of the pair
        body, hue, lip = _melt(v, c, w, pulse, ear.thump)
        rgb *= 0.0
        rgb += (body * k["glow"])[:, None] * hue
        rgb += (lip * (0.35 + 0.5 * h.level) * k["glow"])[:, None] * c["peach"]
        return

    # --- the chords: where they touch, and the ripple running back through both
    glow = w.cut * (1 - 0.6 * alone) * k["glow"]
    rgb += (both * glow * (0.40 + 0.40 * v["swell"] + 0.15 * ear.thump))[:, None] * c["peach"]
    gap = np.abs(a)
    any_ = np.maximum(solid1, solid2)
    for r in v["ripples"]:
        ring = np.clip(1.4 - np.abs(gap - r * 0.9) / 0.09, 0, 1) * (1 - r / 2.7)
        rgb += (ring * any_ * glow * 0.75)[:, None] * c["peach"]
    lips = np.clip(1 - np.abs(front1 - a) / 0.09, 0, 1) + np.clip(1 - np.abs(front2 + a) / 0.09, 0, 1)
    rgb += (lips * glow * (0.12 + 0.85 * h.level))[:, None] * c["peach"]
    f.light("press", c["peach"], 0.3 + 0.7 * (1 - past))
    f.light("touch", one, 0.3 + 0.5 * pulse)
