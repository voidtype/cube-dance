"""A chat-up line in a photo booth. Four flat flashes go off up one post, and each one freezes a new
pose in bubblegum on the rest of the frame, hard-edged against black, while a pleated grey curtain
swishes across the ankles. When the low end leaves, the booth goes dark but for one post of dim
dashes, a print waiting in the bath, and then not even that.
The drop is the flash itself: the front post, the floor and the top beam go off as one white frame, and
as it dies there are pink prints on all four posts, strips of winking frames that keep sliding out and
later run on along the floor. The second drop flashes twice, the second time from the back.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, inside, slab, turned

API = 1
SONG = {"title": "03 - Hey Baby (Instrumental Mix)", "artist": "", "bpm": 128.0, "seconds": 427}
SWATCHES = {"gum": "#ff3f9e", "blush": "#ffb3d6", "flash": "#fff4fa", "plum": "#4a0a3a", "curtain": "#8f8a9c",
            "lamp": "#ff1020"}
WARM = 150  # beats of full weight before the show opens by itself, if no step up was heard
CELL = 0.25  # one frame of the print, in edges
# (turn, lean, how high) of the body in each pose, and the corner its head is at
POSES = [(0.3, 0.75, 0.1, 2), (2.0, -0.8, 0.0, 6), (1.1, 1.35, 0.2, 3), (2.7, 0.5, -0.4, 0),
         (0.0, -1.2, -0.3, 2), (1.6, 0.6, 0.6, 6), (0.8, -0.5, 0.35, 3), (2.4, 1.1, -0.1, 0)]


class Weight:
    """Follows the low end: ``heavy`` while it's there and ``storm`` in the drop section."""
    def __init__(self):
        self.full = 1e-3
        self.clear()

    def clear(self):
        self.peaks, self.now, self.clock, self.level = [], 0.0, 0.0, 0.0
        self.since, self.lands, self.heavy, self.steady = 500.0, False, 0.0, 0.0
        self.times, self.storm = 0, 0.0

    def hear(self, wave, dt, span, hit=False):
        self.lands = False
        if wave is None or len(wave) < 64 or dt <= 0:
            return self
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
        low = float(np.sqrt(np.square(spec[7:35]).sum()))
        self.level += (low - self.level) * (1 - np.exp(-dt / 0.03))
        self.full = max(self.level, self.full * np.exp(-dt / 900))
        self.now, self.clock, self.since = max(self.now, self.level), self.clock + dt / span, min(500.0, self.since + dt / span)
        if hit:
            self.lands, self.since, self.peaks, self.heavy = True, 0.0, [], 1.0
        if self.clock >= 1:
            self.peaks, self.now, self.clock = (self.peaks + [self.now])[-12:], 0.0, self.clock % 1
        recent = sorted(self.peaks[-4:]) or [0.0]
        on = recent[len(recent) // 2] > max(0.82 * self.full, 0.08) or self.since < 6
        self.steady = self.steady + dt / span if on else 0.0
        if self.since - dt / span < 8 <= self.since and on:
            self.times += 1  # it stayed, so it was a real one and not a single boom
        self.heavy += (on - self.heavy) * (1 - np.exp(-dt / span))
        play = on and (self.since < 499 or self.steady > WARM)  # or mixed in halfway through
        self.storm = 1.0 if self.lands else self.storm + (play - self.storm) * (1 - np.exp(-dt / (1.5 * span)))
        return self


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


def _path(cube, corners):
    """Every light along a walk from corner to corner, with how far along it is in edges."""
    legs = [cube.route(a, b) for a, b in zip(corners, corners[1:])]
    far = np.full(cube.n, -1.0, np.float32)
    for i, (idx, along) in reversed(list(enumerate(legs))):
        far[idx] = along + i  # a corner belongs to the first leg that reaches it
    idx = np.flatnonzero(far >= 0)
    return idx, far[idx]


def setup(cube):
    at = Place(cube)
    booth = np.zeros(cube.n, bool)
    booth[cube.route(7, 5)[0]] = True
    poses = []
    for turn, lean, high, head in POSES:
        body = inside(slab(turned(cube.xyz, turn, lean, 0, (0, high, 0)), 0.17), 0.015)
        face = inside(ball(cube.xyz - cube.corner_xyz[head], 0.52), 0.015)
        poses.append((np.maximum(body, face) * ~booth).astype(np.float32))
    ring = np.where(np.abs(at.x) > np.abs(at.z), np.where(at.x > 0, 1 + at.z, 5 - at.z), np.where(at.z > 0, 3 - at.x, 7 + at.x)) / 2
    idx, down = cube.route(7, 5)
    four = [_path(cube, p) for p in ((7, 5), (6, 4), (2, 0), (3, 1))]
    # The white frame: the front post, the two floor beams that meet at it and the beam over the top
    frame, back = np.zeros((2, cube.n), bool)
    for a, b in ((7, 5), (5, 1), (5, 4), (7, 6), (7, 3)):
        frame[cube.route(a, b)[0]] = True
    for a, b in ((3, 1), (6, 4), (2, 0), (3, 2), (6, 2)):
        back[cube.route(a, b)[0]] = True
    return {"hero": Hero("stab", 350, 2000), "score": Score(fade=False), "low": Weight(), "gap": Impact(1.6, 0.5, 4.0), "at": at,
            "poses": np.array(poses), "ring": ring % 4, "ankle": np.flatnonzero(at.up < 0.24),
            "post": idx, "frame": np.minimum(3, ((1 - down) * 4).astype(int)), "in": np.abs((1 - down) * 4 % 1 - 0.5) < 0.40,
            "bar": (1 - down) * 4 % 1,
            "one": _path(cube, (7, 5, 1, 0, 2)), "two": _path(cube, (2, 0, 4, 5, 7)), "four": four,
            "flash": frame, "back": back, "clock": 0.0, "out": 0.0, "shot": 0, "wait": 9.0, "glow": 0.0, "bulb": np.zeros(4), "wink": 0, "ink": 0.0,
            "groove": 0.0, "late": False}


def _strip(f, rgb, path, out, wink, power, turn):
    """The print: groups of four frames with a gap, each with a black figure in it."""
    c = f.colour
    idx, s = path
    u = (out - s) / CELL
    cell = np.floor(u).astype(int)
    w = u - cell
    which = cell % 5
    lit = (u > 0) & (which < 4) & (w > 0.10) & (w < 0.90)
    figure = np.abs(w - np.array([0.36, 0.64, 0.44, 0.58, 0.5])[which]) < 0.10  # where the pose blocks the light
    tone = np.stack((c["flash"], c["gum"], c["blush"], c["gum"]))[(which + turn) % 4]
    level = np.where(which == wink % 4, 0.15, 1.0) * lit * np.where(figure, 0.0, 1.0)
    rgb[idx] = np.maximum(rgb[idx], tone * (level * power)[:, None])


def render(f, rgb):
    st, c, h, low = f.state, f.colour, f.state["hero"], f.state["low"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    gap = st["gap"]
    if f.discontinuity:
        low.clear(), gap.clear()
    gap.hear(f.audio.wave, dt, s.span)
    low.hear(f.audio.wave, dt, s.span, gap.hit)
    beats = dt / s.span * (-1 if f.reverse else 1)
    alive = min(1.0, 3 * f.energy)
    storm = low.storm
    if low.lands:
        st["out"], st["wink"], st["late"] = 1.5, 0, low.times >= 1
        st["bulb"][:], st["glow"], st["wait"] = 0.0, 0.0, 0.0
    late = st["late"]
    st["clock"] += beats
    st["wait"] += abs(beats)
    st["glow"] *= np.exp(-abs(beats) / 1.1)
    st["bulb"] *= np.exp(-abs(beats) / 0.55)

    # The flash: each stab sets off the next strip up the post, and the pose changes with it
    if h.note and st["wait"] > 0.7 or ear.beat and st["wait"] > 1.9 and alive > 0.3 and gap.heavy > 0.5:
        st["shot"], st["wait"], st["glow"] = st["shot"] + 1, 0.0, 1.0
        st["bulb"][st["shot"] % 4] = 1.0
    quiet = (1 - gap.heavy) * (1 - storm)

    # The curtain sways one way then the other, and its pleats bunch up as it closes
    k = st["ankle"]
    st["groove"] += beats / 8
    sway = np.sin(2 * np.pi * st["groove"])
    sway = np.sign(sway) * np.abs(sway) ** 0.6
    q = (st["ring"][k] - 0.55 * sway) % 4
    wide = 1.9 + 0.75 * np.cos(2 * np.pi * st["groove"])
    pleat = (q / wide * 13) % 1
    cloth = (q < wide) * np.where(pleat < 0.55, 1.0, 0.12) * (0.55 + 0.45 * pleat)
    hem = st["at"].up[k] < 0.15 + 0.07 * np.sin(5 * q + 2 * np.pi * st["groove"])
    rgb[k] += c["curtain"] * (cloth * hem * 0.62 * (1 - storm) * alive * (1 - 0.5 * st["glow"]))[:, None]

    # With the weight gone everything else goes off, and one post of dim dashes waits in the bath
    still = max(quiet if low.since > 6 else 0.0, gap.hush)
    st["ink"] = min(1.0, st["ink"] + abs(beats) / 24) if quiet > 0.5 and alive > 0.2 else 0.0
    if still > 0.01:
        rgb *= 1 - still
        idx, down = st["four"][0]
        tall = (1 - down) * 4 % 1
        dash = (np.abs(tall - 0.5) < 0.40) & (np.abs(tall - 0.42) > 0.12)
        # one breath and then nothing, or the four frames coming up slowly when it stays quiet
        left = max(float(np.clip((2.4 - gap.still) / 0.5, 0, 1)), float(np.clip(st["ink"] * 2 - 0.5, 0, 1)))
        rgb[idx] += c["gum"] * (dash * 0.20 * still * left * alive)[:, None]

    # The print slides out, fast at first and then steadily, two frames to the beat
    if storm > 0.02:
        st["out"] += abs(beats) * (0.30 + 1.5 * np.exp(-st["out"] / 1.6))
        st["wink"] += bool(ear.snap and st["wait"] > 0.1 or ear.beat and ear.beats % 2 == 0)
        act = int(min(low.since, 480) // 32) % 4
        plans = (("four",), ("one", "two"), ("two",), ("four",)) if late else (("four",), ("one", "two"), ("one",), ("four",))
        strength = storm * alive * (1 - 0.35 * st["glow"])
        for n, name in enumerate(plans[act]):
            if name == "four":
                for j, path in enumerate(st["four"]):
                    _strip(f, rgb, path, st["out"] + 0.31 * j, st["wink"] + j, strength, j)
            else:
                _strip(f, rgb, st[name], st["out"], st["wink"] + n, strength, 2 * n)

    # The pose, frozen until the next flash catches another
    pose = st["poses"][st["shot"] % len(POSES)]
    glow = st["glow"]
    kept = (0.95 * glow**1.4 + 0.10) * alive * (1 - 0.15 * storm) * (1 - still)
    body = c["gum"] + (c["blush"] - c["gum"]) * min(1.0, 1.1 * glow**4)
    if storm > 0.3:
        rgb *= (1 - 0.9 * pose * glow)[:, None]
    rgb += body * (pose * kept)[:, None]

    # The four flashes themselves, always on the one post and always the brightest
    idx, bulb = st["post"], st["bulb"][st["frame"]] * st["in"]
    rgb[idx] *= (1 - np.clip(1.2 * bulb, 0, 1))[:, None]
    rgb[idx] += c["flash"] * (1.35 * bulb**1.3 * alive * (1 - still))[:, None]
    tube_ = (st["in"] & (np.abs(st["bar"] - 0.5) > 0.34)) * (1 - storm) * (1 - still)
    rgb[idx] += c["plum"] * (0.8 * tube_ * alive)[:, None]

    # The drop: the whole booth goes off, white, and the prints are there when your eyes come back
    if low.since < 6 and storm > 0.3:
        burst = min(1.0, 1.25 * float(np.exp(-low.since / 1.1)))
        rgb *= (1 - burst * st["flash"])[:, None]
        rgb += c["flash"] * (st["flash"] * burst)[:, None]
        if late and low.since > 2:
            again = float(np.exp(-(low.since - 2) / 0.9))
            rgb *= (1 - again * st["back"])[:, None]
            rgb += c["flash"] * (st["back"] * again)[:, None]
