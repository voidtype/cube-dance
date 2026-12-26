"""A radio signal skipping round the planet between the ground and the sky's faint violet ceiling.
Before the drop a turquoise line hops up a post, along the ceiling, down the next and along the floor, with
its echo half a world behind and upside down, reaching a hop further every phrase and splashing where it bounces. In a breakdown
the ceiling comes loose and rocks. At the drop the ceiling sinks to waist height and the line folds up tight:
a dozen steep bounces crammed under it and tearing round, with white-hot points where it strikes and
the front posts and rails filled with its light. The second drop turns the world over, so the signal is trapped in
the top half above a violet floor. When the song comes back to life quietly after that, the line and its echo run at
each other along the front, up from the floor and down from the sky, and burst white where they collide."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01. Insideinfo & Rhymestar - Airwaves", "artist": "", "bpm": 172, "seconds": 201}
SWATCHES = {"signal": "#00f0c8", "sky": "#7a28ff", "spark": "#e8fff4"}
KNOBS = {"signal": Knob(1.0, 0, 1.4), "sky": Knob(1.0, 0, 1.5)}
PADS = {"ping": Pad("fire", "spark")}
TALL = 2.6
ROUND = (0, 4, 5, 1)  # the four posts in order, as floor corners (the top ones are + 2)


class Landing:
    """Hears weight land: a jump in the bass (``big``) or only in the loudness, or the bass back after a rest.

    The song's own sudden steps are often not a breakdown and a drop, so this listens for the step itself.
    """

    def __init__(self, jump=1.8, share=0.6, stir=1.8, rest=999, back=0.5, gap=16, floor=0.1):
        self.want = (jump, share, stir, rest, back, gap, floor)
        self.clear()

    def clear(self):
        self.now, self.usual, self.top = np.zeros(2), np.zeros(2), np.full(2, 1e-3)
        self.heard = self.quiet = self.was = self.beats = 0.0
        self.since, self.count, self.hit, self.big = 999.0, 0, False, False

    def hear(self, f, beats):
        jump, share, stir, rest, back, gap, floor = self.want
        if f.discontinuity:
            self.clear()
        dt, wave, self.hit = f.dt, f.audio.wave, False
        if dt <= 0:
            return self
        new = np.array([f.audio.bass, f.energy]) * 0.4
        if wave is not None and len(wave) >= 64:
            mono = np.asarray(wave).mean(axis=1)
            total = np.cumsum(mono)
            new = np.sqrt([np.square((total[16:] - total[:-16]) / 16).mean(), np.square(mono).mean()])
        self.heard += dt
        self.beats += beats
        self.since = min(999.0, self.since + beats)
        self.now = np.maximum(np.minimum(new, self.now + (new - self.now) * (1 - np.exp(-dt / 0.03))), self.now * np.exp(-dt / 0.5))
        if self.heard < 2:
            self.usual = self.now.copy()
        low, loud = self.now
        big = low > floor and (low > share * self.top[0] and low > jump * self.usual[0] or self.quiet > rest and low > back * self.top[0])
        again = 1 < self.since < gap and low > 1.7 * self.was and big       # that was only the pick-up
        if self.heard > 2 and (self.since > gap and (big or loud > max(0.03, stir * self.usual[1])) or again):
            self.hit, self.big, self.since, self.was = True, bool(big), 0.0, low
            self.count += 1
        self.quiet = 0.0 if low > back * self.top[0] else self.quiet + beats
        if self.since < 4:
            self.was = max(self.was, low)
        self.usual = self.usual + (self.now - self.usual) * (1 - np.exp(-dt / 2.5))
        self.top = np.maximum(self.top * np.exp(-dt / 300), self.usual)
        return self


class Weight:
    """Hears the sub bass land. The intro and the breakdown have none, so that is the drop."""

    def __init__(self, enough):
        self.enough = enough
        self.clear()

    def clear(self):
        self.now = self.slow = self.storm = 0.0
        self.quiet, self.since, self.drops, self.count, self.drop = 99.0, 999.0, 0, 0, False

    def hear(self, f, s):
        if f.discontinuity:
            self.clear()
        beats, wave, self.drop = f.dt / s.span, f.audio.wave, False
        low = f.audio.bass * 0.35
        if wave is not None and len(wave) >= 64:
            total = np.cumsum(np.asarray(wave).mean(axis=1))
            low = float(np.sqrt(np.square((total[16:] - total[:-16]) / 16).mean()))
        self.now += (low - self.now) * (1 - np.exp(-f.dt / 0.12))
        self.slow += (low - self.slow) * (1 - np.exp(-f.dt / 0.35))
        self.since = min(999.0, self.since + beats)
        if self.now > self.enough and self.quiet > 12:
            self.drop, self.quiet, self.since, self.count = True, 0.0, 0.0, 0
            self.drops += 1
        self.quiet = self.quiet + beats if self.slow < 0.7 * self.enough else 0.0 if self.quiet < 12 else self.quiet
        self.count += s.ear.beat
        up = self.drops > 0 and self.quiet < 5
        self.storm = 1.0 if self.drop else self.storm + (up - self.storm) * (1 - np.exp(-beats / 1.5))
        return self


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # Metres round the square, going the same way as ROUND
    turn = np.select([(z <= 0) & (np.abs(z) >= np.abs(x)), (x > 0) & (np.abs(x) >= np.abs(z)), z > 0],
                     [x + 1.3, 1.3 + TALL + z, 2 * TALL + 1.3 - x], 3 * TALL + 1.3 - z)
    legs = []
    for i in range(4):  # up a post, along the ceiling, down the next, along the floor, twice round to close
        a, b = ROUND[i], ROUND[(i + 1) % 4]
        legs += [(a, a + 2), (a + 2, b + 2)] if i % 2 == 0 else [(a + 2, a), (a, b)]
    for i in range(4):  # and the echo, on the ground wherever the first is in the sky
        a, b = ROUND[i], ROUND[(i + 1) % 4]
        legs += [(a, a + 2), (a + 2, b + 2)] if i % 2 else [(a + 2, a), (a, b)]
    path = [cube.route(*leg) for leg in legs]
    marks = [np.asarray(cube.corner_xyz[b]) for _, b in legs]
    gaps = [np.linalg.norm(cube.xyz - m, axis=1).astype(np.float32) for m in marks]
    return {"hero": Hero("voice", 300, 1500), "score": Score(), "weight": Weight(0.36), "land": Landing(9, 9, 1.8, gap=24), "clash": 99.0,
            "face": (z > 1.0).astype(np.float32), "at": Place(cube), "round": turn, "high": y + 1.3,
            "path": path, "gaps": gaps, "head": 0.0, "ceiling": TALL, "phase": 0.0, "dip": 0.0, "way": 1.0,
            "rings": [], "step": 0, "count": 12.0, "rock": 0.0, "flash": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, w = s.ear, f.dt / s.span, st["weight"].hear(f, s)
    if f.discontinuity:
        st["rings"].clear()
        st["ceiling"], st["dip"], st["clash"] = TALL, 0.0, 99.0
    alive = min(1.0, 3 * f.energy + 0.12)
    high, folded = st["high"], w.storm > 0.45
    over = w.drops % 2 == 0 and w.drops > 0  # every second drop is upside down
    scene = w.count // 32 % 4
    st["dip"] = 1.0 if ear.kick else st["dip"] * np.exp(-beats / 0.45)
    st["flash"] = 1.0 if ear.snap or f.pad["ping"].pressed else st["flash"] * np.exp(-beats / 0.5)
    st["rock"] += beats / 16
    st["clash"] = min(99.0, st["clash"] + beats)
    if st["land"].hear(f, beats).hit and not folded and w.drops:
        st["clash"] = 0.0
    slam = float(np.clip((24 - w.since) / 8, 0, 1)) * folded  # six bars with the front wide open

    # The ceiling: up in the sky, or slammed to the waist, and to the knee in the third scene
    goal = ((1.30, 1.62, 0.85, 1.30)[scene] if folded else TALL - 0.03)
    st["ceiling"] += (goal - st["ceiling"]) * (1 - np.exp(-beats / (0.22 if folded else 2.5)))
    calm = float(np.clip(s.calm / 8, 0, 1)) * (not folded)
    roof = st["ceiling"] - 0.10 * st["dip"] * folded
    rise = (TALL - high) if over and folded else high
    tilt = 0.55 * calm * (np.sin(6.283 * st["rock"]) * g.x + np.cos(6.283 * st["rock"]) * g.z - 1.0)
    sheet = np.clip(1.6 - np.abs(rise - roof - tilt) / (0.045 if not folded else 0.10), 0, 1)
    rgb += c["sky"] * (sheet * k["sky"] * alive * (0.20 + 0.18 * calm + (0.55 + 0.45 * st["dip"]) * folded))[:, None]

    if not folded:
        # One line, hopping. It never stops for breath but it lurches on each beat.
        lurch = 0.35 + 1.3 * np.exp(-3.0 * f.audio.beat) if s.drive > 0.4 else 0.55
        before = int(st["head"])
        st["head"] += beats * (0.5 if s.drive > 0.4 else 0.38) * lurch
        reach = min(1.7, 1.1 + 0.2 * (s.opened // 16)) if s.drive > 0.4 else 1.3
        if int(st["head"]) != before:
            st["rings"] = st["rings"][-2:] + [[0.0, before % 8], [0.0, 8 + (before + 4) % 8]]
        rgb *= s.light
        for i, (where, along) in enumerate(st["path"]):
            gone = (st["head"] + (4 if i > 7 else 0) - i % 8) % 8.0
            if gone > reach + 1.4:
                continue
            behind = (gone - along) % 8.0
            line = np.clip((reach - behind) * 3, 0, 1) * (0.34 + 0.66 * np.exp(-behind / 0.7))
            tip = np.clip(1.5 - behind / 0.07, 0, 1)
            slim = 0.55 + 0.45 * ~f.cube.corners[where]
            glow = alive * s.hero_light * k["signal"] * (0.62 + 0.30 * max(h.level, ear.thump)) * (0.35 if st["clash"] < 32 else 1.0)
            rgb[where] += c["signal"] * (line * slim * glow)[:, None] + c["spark"] * (tip * glow)[:, None]
        # The line and its echo, head on: one up the left post and along the top, the other down the right and back
        clash = st["clash"]
        if clash < 32:
            trip = clash / 4 % 1.0  # they meet once a bar, first of all on the hit itself
            near = abs(2 * trip - 1)  # 1 as they collide, 0 when furthest apart
            gap = 1.35 * (1 - near)
            wide = np.abs(g.x)
            ends = st["face"] * np.where(np.abs(high - 1.3) > 1.0, wide > gap, near < 0.45)
            tips = st["face"] * (np.abs(high - 1.3) > 1.0) * np.clip(1.5 - np.abs(wide - gap) / 0.10, 0, 1)
            boom = np.exp(-(clash % 4) / 0.8) * np.clip(1.6 - np.hypot(g.x, 0.25 * (high - 1.3)) / 0.55, 0, 1) * st["face"]
            fade = min(1.0, (32 - clash) / 8) * max(alive, 0.6)
            rgb += c["signal"] * (ends * 0.80 * fade)[:, None] + c["spark"] * ((tips + boom) * fade)[:, None]
            rgb += c["sky"] * (st["face"] * (wide > 0.8) * 0.8 * np.exp(-(clash % 4) / 1.2) * fade)[:, None]
    else:
        # Folded up: a steep triangle wave between the floor and the ceiling, tearing round
        if ear.snap and scene == 1:
            st["way"] = -st["way"]
        elif scene != 1:
            st["way"] = -1.0 if over else 1.0
        st["count"] += ((12, 8, 20, 12)[scene] - st["count"]) * (1 - np.exp(-beats / 0.3))
        count = int(round(st["count"]))
        rush = 0.55 + 1.1 * np.exp(-3.0 * f.audio.beat)
        st["phase"] += beats * st["way"] * 0.62 * rush * (-1 if f.reverse else 1)
        # The ceiling drags its light down after it, and what's under it glows with the bass
        wake = np.clip(1 - (rise - roof) / (0.05 + 2.2 * np.exp(-w.since / 1.6)), 0, 1) * (rise > roof)
        rgb += c["sky"] * (wake * np.exp(-w.since / 3) * 0.9 * alive)[:, None]
        rgb += c["signal"] * ((rise < roof) * (0.04 + 0.07 * st["dip"]) * alive)[:, None]
        rgb += c["signal"] * (st["face"] * slam * (0.30 + 0.12 * st["dip"]))[:, None]
        for twin in (1, -1)[: 2 if scene == 3 else 1]:  # the last scene sends one back the other way
            wave = (twin * st["round"] / (4 * TALL) * count - st["phase"]) % 1.0
            line = roof * (1 - np.abs(2 * wave - 1))
            run = 2 * TALL / count  # metres along for one leg up
            slope = run / np.hypot(run, roof)
            thin = 0.17 + 0.03 * h.level + 0.10 * np.exp(-w.since / 5)
            on = np.clip(1.5 - np.abs(rise - line) * slope / thin, 0, 1) * (rise < roof + 0.04)
            hit = on * np.clip(1 - np.minimum(np.abs(rise - roof), rise) / 0.34, 0, 1)
            power = (0.95 + 0.25 * ear.thump + 0.25 * h.level) * k["signal"] * alive * s.hero_light
            rgb += c["signal"] * (on * power * (1.0 if twin > 0 else 0.6))[:, None]
            rgb += c["spark"] * (np.minimum(1.6 * hit, 1) * (0.45 + 0.55 * max(st["flash"], st["dip"], slam)) * power)[:, None]

    # Where it struck: a violet splash widens over the ceiling or the ground
    for ring in st["rings"]:
        ring[0] += beats
        size = 1.1 * ring[0]
        rim = np.clip(1.5 - np.abs(st["gaps"][ring[1]] - size) / 0.07, 0, 1)
        rgb += c["sky"] * (rim * np.exp(-ring[0] / 0.9) * 0.9 * alive * s.light)[:, None]
    st["rings"] = [r for r in st["rings"] if r[0] < 2.5]
    f.light("ping", c["spark"], 0.2 + 0.8 * st["flash"])
