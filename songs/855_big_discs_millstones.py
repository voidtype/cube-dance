"""Giant stone discs, rolled by temple guards. A thick grey wheel with a gold rim trundles across the
front of the cube on its edge, too big to see: only the slices the frame cuts show. Every kick gives it a shove and
its spokes turn as it rolls. Later a second wheel comes the other way along the back, then a pair on the sides. In a
breakdown one coin-like disc leans and slowly wobbles to rest, and in a gap all of it goes nearly dark.

The weight lands as a different feat of strength each time. First two huge gold discs roll against each other
across opposite faces, filling posts, roof and floor, and a white spark flies where they grind on each kick. Next
the same giants come back as red-hot iron and white marble on all four faces. Then three stones drop flat, one after
another, and turn against each other like millstones, with red heat where their teeth pass.
"""

from math import exp

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, turned

API = 1
SONG = {"title": "7517831_Big_Discs_Original_Mix", "artist": "", "bpm": 123.0, "seconds": 470}
SWATCHES = {"stone": "#c4beb4", "gold": "#ffa51e", "heat": "#e01c00", "iron": "#ff1c08", "white": "#fff4e4"}
KNOBS = {"push": Knob(1.0, 0.2, 2.0), "thick": Knob(1.0, 0.5, 1.6), "gold": Knob(1.0, 0.2, 1.5)}
PADS = {"stack": Pad("hold", "stone"), "shove": Pad("fire", "gold")}
R = 1.27  # the rolling wheels, as tall as the cube


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # front, back, left and right: how far along that side, and whether a light is on it
    sides = [(x, z > 0.93), (-x, z < -0.93), (z, x < -0.93), (-z, x > 0.93)]
    return {"hero": Hero("bass", 60, 320), "score": Score(fade=False), "ear": Land(1.25, hold=1.3, least=0.08), "giant": 0.0, "feat": 0, "at": Place(cube), "xyz": cube.xyz.astype(np.float32),
            "x": x, "y": y, "z": z, "sides": sides, "grain": cube.rng.random(cube.n).astype(np.float32),
            "roll": 0.0, "speed": 0.0, "grind": 0.0, "big": 0.0, "times": 0, "land": 99.0, "lean": 0.0, "seam": 0.0,
            "gap": 1.13, "tip": 0.0, "stand": 0.0, "flash": 0.0}


def _wheel(u, y, on, centre, thick):
    """One wheel on its edge: its stone, its rim and the spokes, as light on one side of the cube."""
    du, dy = u - centre, y + 0.03
    far = np.hypot(du, dy)
    rim = on * np.clip((0.15 * thick - np.abs(far - R)) * 22 + 0.5, 0, 1)
    stone = on * np.clip((R - far) * 22, 0, 1)
    turn = (np.arctan2(dy, du) + centre / R) / TAU * 5 % 1  # five spokes, turning as it rolls
    return rim, stone * (turn < 0.42)


def _giants(v, c, w, hot, thump, level):
    """Two discs bigger than the cube, rolling opposite ways across opposite faces."""
    rgb = np.zeros((len(v["x"]), 3), np.float32)
    near = 1.15 * np.cos(np.pi * v["giant"] / 8)  # there and back in four bars
    y = v["y"] + 0.15
    for i, (u, on) in enumerate(v["sides"][: 4 if hot else 2]):
        centre = near if i % 2 == 0 else -near
        if i > 1:
            centre = -1.15 * np.sin(np.pi * v["giant"] / 8) * (1 if i % 2 else -1)
        u = -u if i % 2 else u  # the same way round for both faces, so they really pass
        du = u - centre
        far = np.hypot(du, y)
        turn = (np.arctan2(y, du) + centre / 1.55) / TAU * 4 % 1
        disc = on * np.clip((1.68 - far) * 22, 0, 1)
        rim = disc * (far > 1.36)
        spokes = disc * (far <= 1.36) * (turn < 0.55)
        hub = c["gold"] if not hot else c["iron"] if i % 2 == 0 else c["white"]
        rgb += ((rim * 1.0 + spokes * (0.62 + 0.25 * level)) * (0.85 + 0.15 * thump))[:, None] * hub
        # the grind: at the ground under each disc, and up the posts beside it
        spot = np.minimum(np.hypot(du, v["y"] + 1.25), np.abs(far - 1.68) * 2.5 + 0.25 * (v["grain"] < 0.5))
        spark = on * np.clip(1.5 - spot / (0.16 + 0.16 * thump), 0, 1) * thump
        rgb += (spark * 1.2)[:, None] * c["white"]
    return rgb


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
    w = v["ear"].follow(f, s)
    lands = w.drop
    if lands:
        v["times"], v["feat"], v["giant"] = v["times"] + 1, w.turn % 3, 0.0
    want = max(float(w.heavy), float(f.pad["stack"].held))
    v["big"] += (want - v["big"]) * (1 - exp(-beats / (0.05 if want > v["big"] else 1.5)))
    big, calm = v["big"], float(np.clip((s.calm - 2) / 6, 0, 1))
    if lands or f.pad["stack"].pressed:
        v["land"], v["big"], v["tip"], v["gap"] = 0.0, 1.0, 0.0, 1.13
        big, v["stand"] = 1.0, float(v["times"] % 2 == 0)
    v["land"] += beats
    # heavy things: a kick shoves, and they never quite stop
    shove = 1.0 if ear.kick or f.pad["shove"].pressed else 0.0
    v["speed"] = v["speed"] * exp(-beats / 0.55) + 0.55 * shove * k["push"]
    v["roll"] += beats * (0.14 * k["push"] + 0.62 * v["speed"])
    v["seam"] = max(v["seam"] * exp(-beats / 0.45), 0.5 * h.level)
    if h.note:
        v["seam"] = 1.0
    if big > 0.3 and v["feat"] < 2 and not f.pad["stack"].held:
        # rolled by the kick, but never stopped
        v["giant"] += beats * (0.55 + 0.45 * min(1.0, v["speed"]) * k["push"])
        shown = _giants(v, c, w, v["feat"] == 1, ear.thump, h.level)
        if w.since < 1:  # they land with a jolt of white all round their rims
            shown += (shown.max(axis=1) * 0.7 * (1 - w.since))[:, None] * c["white"]
        rgb += shown * (min(1.0, 1.2 * big) * w.cut)
        f.light("stack", c["stone"], 1.0)
        f.light("shove", c["gold"], 0.3 + 0.7 * v["seam"])
        return
    stone = c["stone"] * (0.62 + 0.38 * v["grain"][:, None])
    thick = k["thick"]

    # --- wheels rolling by
    if big < 0.98:
        low = (1 - big) * (1 - calm)
        acts = s.opened // 32
        shown = ((0, 1),) if acts < 2 else ((0, 1), (1, 1)) if acts % 3 == 1 else ((2, 1), (3, 1)) if acts % 3 == 2 else ((0, 1), (3, 0))
        for i, (side, _) in enumerate(shown):
            u, on = v["sides"][side]
            centre = (v["roll"] + 1.4 * i + 2.0) % 5.6 - 2.8
            rim, spokes = _wheel(u, v["y"], on, centre, thick)
            rgb += (spokes * low * 0.60)[:, None] * stone
            rgb += (rim * low * (0.30 + 0.15 * ear.thump))[:, None] * stone
            ground = rim * (v["y"] < -0.9)  # the weight on the ground
            rgb += (ground * low * 0.55 * ear.thump)[:, None] * c["heat"]
            # each bass note runs gold round the rim
            rgb += (rim * low * s.hero_light * k["gold"] * (0.05 + 0.40 * v["seam"]))[:, None] * c["gold"]
        # a breakdown: one disc spins down like a dropped coin, its rim cutting each post in turn
        if calm > 0.02:
            v["lean"] += beats * 0.55
            tilt = 0.62 * (0.75 + 0.25 * np.sin(v["lean"] / 7))
            up = v["y"] + 0.25 - np.tan(tilt) * (v["x"] * np.cos(v["lean"]) + v["z"] * np.sin(v["lean"])) * 0.75
            slice_ = np.clip((0.13 * thick - np.abs(up)) * 25 + 0.5, 0, 1)
            face = np.clip((0.045 - np.abs(up + 0.20)) * 40 + 0.5, 0, 1)
            rgb += (slice_ * (1 - big) * calm * (0.30 + 0.45 * v["seam"]) * s.hero_light)[:, None] * c["gold"]
            rgb += (face * (1 - big) * calm * 0.35)[:, None] * stone

    # --- the millstones
    if big > 0.02:
        v["grind"] += beats * (0.10 * k["push"] + 0.34 * v["speed"])
        act = s.scene % 4 if v["land"] > 8 else 0
        v["tip"] += ((0.42 if act in (1, 3) else 0.0) - v["tip"]) * (1 - exp(-beats / 3))
        squeeze = 0.62 + 0.50 * np.cos(TAU * v["land"] / 16) if act in (2, 3) else 1.13
        v["gap"] += (squeeze - v["gap"]) * (1 - exp(-beats / 1.2))
        wobble = v["land"] * TAU / 32
        p = turned(v["xyz"], wobble, v["tip"], v["stand"] * np.pi / 2)
        angle = np.arctan2(p[:, 2], p[:, 0])
        teeth = []
        for i, level in enumerate((-1, 0, 1)):
            fall = np.clip(v["land"] - i, 0, 1)
            if v["land"] < i - 0.7:
                teeth.append(None)
                continue
            high = level * v["gap"] + (1 - np.clip(v["land"] - i + 0.7, 0, 0.7) / 0.7) ** 2 * 2.2
            way = -1 if i % 2 else 1
            tooth = (angle * way - v["grind"] * (1.0, 1.3, 0.8)[i] + i * 1.1) / TAU * 3 % 1
            cut = np.clip((0.58 - tooth) * 30, 0, 1) * np.clip(tooth * 30, 0, 1)
            slab = np.clip((0.21 * thick - np.abs(p[:, 1] - high)) * 25 + 0.5, 0, 1)
            slam = np.exp(-max(0.0, v["land"] - i) / 0.6) if fall > 0 else 0.0
            edge = np.clip(1 - np.abs(tooth - 0.55) / 0.06, 0, 1)  # the leading side of each tooth
            body = slab * cut
            teeth.append((slab, cut))
            rgb += (body * big * (0.68 + 0.20 * ear.thump + 0.5 * slam))[:, None] * stone
            rgb += (slab * edge * big * s.hero_light * k["gold"] * (0.30 + 0.9 * v["seam"]))[:, None] * c["gold"]
            if slam > 0.05:
                rgb += (slab * (1 - cut) * slam * big * 0.6)[:, None] * c["gold"]
        # heat between the stones where their teeth pass over each other
        for i in (0, 1):
            if teeth[i] is None or teeth[i + 1] is None:
                continue
            middle = (i - 0.5) * v["gap"]
            rub = teeth[i][1] * teeth[i + 1][1] * np.clip((0.10 - np.abs(p[:, 1] - middle)) * 30 + 0.5, 0, 1)
            rgb += (rub * big * (0.25 + 0.75 * ear.thump))[:, None] * c["heat"]
    rgb *= w.cut
    f.light("stack", c["stone"], 0.3 + 0.7 * big)
    f.light("shove", c["gold"], 0.3 + 0.7 * v["seam"])
