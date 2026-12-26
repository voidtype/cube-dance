"""A chat-up line in a photo booth. Four flat flashes go off up one post, and each one freezes a new
pose in bubblegum on the rest of the frame, hard-edged against black, while a pleated grey curtain
swishes across the ankles. When the low end leaves, the four frames develop slowly out of the dark.
At the drop the print slides out at the top of the post, runs down it and along the floor as a strip
of four winking frames, and keeps coming. The second drop prints from every post at once.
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
    """Hears the low end step up: ``lands`` is True on the hit that's heavier than the last three bars."""
    def __init__(self):
        self.full = 1e-3
        self.clear()

    def clear(self):
        self.peaks, self.now, self.clock, self.level = [], 0.0, 0.0, 0.0
        self.since, self.lands, self.heavy, self.steady = 500.0, False, 0.0, 0.0
        self.times, self.storm = 0, 0.0

    def hear(self, wave, dt, span):
        self.lands = False
        if wave is None or len(wave) < 64 or dt <= 0:
            return self
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
        low = float(np.sqrt(np.square(spec[7:35]).sum()))
        self.level += (low - self.level) * (1 - np.exp(-dt / 0.03))
        self.full = max(self.level, self.full * np.exp(-dt / 900))
        self.now, self.clock, self.since = max(self.now, self.level), self.clock + dt / span, min(500.0, self.since + dt / span)
        more = len(self.peaks) >= 8 and self.level > max(1.2 * sorted(self.peaks)[-2], 0.6 * self.full, 0.2)
        gone = len(self.peaks) >= 4 and max(self.peaks[-3:]) < 0.72 * self.full and self.level > max(0.86 * self.full, 0.2)
        if self.since > 24 and (more or gone):
            self.lands, self.since, self.peaks = True, 0.0, []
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
    return {"hero": Hero("stab", 350, 2000), "score": Score(fade=False), "low": Weight(), "at": at,
            "poses": np.array(poses), "ring": ring % 4, "ankle": np.flatnonzero(at.up < 0.24),
            "post": idx, "frame": np.minimum(3, ((1 - down) * 4).astype(int)), "in": np.abs((1 - down) * 4 % 1 - 0.5) < 0.40,
            "bar": (1 - down) * 4 % 1,
            "one": _path(cube, (7, 5, 1, 0, 2)), "two": _path(cube, (2, 0, 4, 5, 7)), "four": four,
            "clock": 0.0, "out": 0.0, "shot": 0, "wait": 9.0, "glow": 0.0, "bulb": np.zeros(4), "wink": 0, "ink": 0.0,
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
    low.clear() if f.discontinuity else low.hear(f.audio.wave, dt, s.span)
    beats = dt / s.span * (-1 if f.reverse else 1)
    alive = min(1.0, 3 * f.energy)
    storm = low.storm
    if low.lands:
        st["out"], st["wink"], st["late"] = 0.3, 0, low.times >= 1
    late = st["late"]
    st["clock"] += beats
    st["wait"] += abs(beats)
    st["glow"] *= np.exp(-abs(beats) / 1.1)
    st["bulb"] *= np.exp(-abs(beats) / 0.55)

    # The flash: each stab sets off the next strip up the post, and the pose changes with it
    if h.note and st["wait"] > 0.7 or ear.beat and st["wait"] > 1.9 and alive > 0.3 and low.heavy > 0.5:
        st["shot"], st["wait"], st["glow"] = st["shot"] + 1, 0.0, 1.0
        st["bulb"][st["shot"] % 4] = 1.0
    quiet = (1 - low.heavy) * (1 - storm)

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
    rgb[k] += c["curtain"] * (cloth * hem * (0.42 - 0.24 * storm) * alive * (1 - 0.5 * st["glow"]))[:, None]

    # Developing: with the weight gone, four frames come up slowly in the bath, in grains
    st["ink"] = min(1.0, st["ink"] + abs(beats) / 40) if quiet > 0.5 and alive > 0.2 else st["ink"] * np.exp(-abs(beats) / 2)
    if st["ink"] > 0.01:
        for n, path in enumerate(st["four"]):
            idx, down = path
            tall = (1 - down) * 4
            frame = np.minimum(3, tall.astype(int))
            done = np.clip(st["ink"] * 5.5 - frame - 0.3 * n, 0, 1)
            print_ = (np.abs(tall % 1 - 0.5) < 0.40) & (np.abs(tall % 1 - 0.38 - 0.08 * ((frame + n) % 4)) > 0.12)
            shown = print_ * (st["at"].grain[idx] < done**1.5) * (0.05 + 0.19 * done)
            rgb[idx] += (c["plum"] + (c["gum"] - c["plum"]) * done[:, None]) * (shown * quiet * alive)[:, None]
        lamp = f.cube.corner[3]
        rgb[lamp] += c["lamp"] * (0.75 * quiet * alive * (st["clock"] % 2 < 1))

    # The print slides out, fast at first and then steadily, two frames to the beat
    if storm > 0.02:
        st["out"] += abs(beats) * (0.30 + 1.5 * np.exp(-st["out"] / 1.6))
        st["wink"] += bool(ear.snap and st["wait"] > 0.1 or ear.beat and ear.beats % 2 == 0)
        act = int(min(low.since, 480) // 32) % 4
        plans = (("four",), ("two",), ("one", "two"), ("four",)) if late else (("one", "two"), ("two",), ("one",), ("four",))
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
    kept = (0.95 * glow**1.4 + 0.10) * alive * (1 - 0.15 * storm) * (1 - 0.9 * quiet * (1 - h.shine))
    body = c["gum"] + (c["blush"] - c["gum"]) * min(1.0, 1.1 * glow**4)
    if storm > 0.3:
        rgb *= (1 - 0.9 * pose * glow)[:, None]
    rgb += body * (pose * kept)[:, None]

    # The four flashes themselves, always on the one post and always the brightest
    idx, bulb = st["post"], st["bulb"][st["frame"]] * st["in"]
    rgb[idx] *= (1 - np.clip(1.2 * bulb, 0, 1))[:, None]
    rgb[idx] += c["flash"] * (1.35 * bulb**1.3 * alive)[:, None]
    tube_ = (st["in"] & (np.abs(st["bar"] - 0.5) > 0.34)) * (1 - storm) * low.heavy
    rgb[idx] += c["plum"] * (0.8 * tube_ * alive)[:, None]
