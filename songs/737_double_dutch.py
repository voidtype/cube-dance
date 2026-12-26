"""Double dutch in the street. Two long ropes, lemon and brick, are held at both ends of the cube and turn
opposite ways. Where a rope passes a long rail its bow runs along it, the hands go round the end squares,
and it slaps the ground on the beat. A small white jumper waits outside at one end, rocking for the gap.
The holders' arms pump up and down the two front posts, lemon on one and brick on the other, whatever else goes on.
In a breakdown the ropes hang slack and only sway, and when the bottom drops out they go dark and it holds its breath.

On the drop both ropes crack in at full brightness, going opposite ways at double speed: one is over the roof while the
other is under the floor, they swap on every beat, and two white feet stamp the ground with the kick. The jumper is
up on the top rails while a rope is under it, and the tune moves it from side to side. Every eight bars the game
turns: the rope holders walk round a quarter, or the ropes chase each other the same way. From the second drop
a friend jumps in as well, always in the air when the first one lands. The ropes shine as hard as the bass is
heavy: they thin and dim when it thins out, and are fattest on the drop.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "4612373_Dice_N__Flow_Disprove_Remix", "artist": "", "bpm": 100.0, "seconds": 297}
SWATCHES = {"lemon": "#ffe312", "brick": "#e0280e", "white": "#ffffff", "chalk": "#4f9dff"}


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


def _game(long, wide, y):
    """The cube as seen by ropes that stretch along ``long``."""
    side = np.clip((np.abs(long) - 0.74) * 40, 0, 1)  # the two end squares
    return {"long": long, "wide": wide, "turn": (np.arctan2(y, wide) / (2 * np.pi)).astype(np.float32),
            "bow": (1 - long * long).astype(np.float32), "end": side.astype(np.float32),
            "rail": (1 - side).astype(np.float32)}


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    return {
        "hero": Hero("lead", 250, 1600), "score": Score(fade=False), "ear": Land(1.35, rest=28, floor=0.8, least=0.15), "games": (_game(x, z, y), _game(z, x, y)), "y": y,
        "up": g.up.astype(np.float32), "r": 0.0, "calm": 0.0, "rock": 0.0, "lean": 0.0, "dive": 0.0,
        "slap": [9.0, 9.0], "clap": 0.0, "at": 0.0, "land": 0.0, "corner": g.arm < 0.3, "quarter": g.quarter, "n": 0, "wide": 1,
        "arms": [np.flatnonzero(g.post & (g.quarter == q)) for q in (1, 0)], "speed": 0.25, "weight": 1.0, "bass": 0.0, "most": 0.35,
    }


def _wrap(v):
    return np.abs((v + 0.5) % 1.0 - 0.5)


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    p = s["score"].follow(f, h)
    w = s["ear"].follow(f, p)
    ear, beats = p.ear, f.dt / p.span
    if f.discontinuity:
        s.update(dive=0.0, slap=[9.0, 9.0])
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    storm = w.storm
    if w.drop:  # come in on the beat with one rope on the roof and one on the floor
        s["r"], s["calm"], s["wide"] = 0.0, 0.0, (s["wide"] + 1) % 2
    s["calm"] += ((p.drive < 0.45) - s["calm"]) * (1 - np.exp(-beats / 3))
    calm = s["calm"] * (1 - storm)
    scene = (w.count // 32 + s["wide"]) % 4 if storm > 0.3 else 0
    g = s["games"][1 if scene in (1, 3) else 0]
    same = scene == 2  # both the same way, half a turn apart

    # --- the ropes: a slap on the beat -------------------------------------------------
    fast = 0.5 if storm > 0.3 else 0.25
    s["speed"] = fast
    before = s["r"]
    s["r"] += beats * fast
    if ear.beat:
        near = np.round(s["r"] / fast) * fast
        s["r"] += 0.35 * (near - s["r"])
    r = s["r"]
    if storm > 0.3:  # it whips across the sides and hangs on the roof and the floor
        half = np.floor(r * 2)
        part = np.clip((r * 2 - half - 0.55) / 0.45, 0, 1)
        r = (half + part * part * (3 - 2 * part)) / 2
    for k in (0, 1):
        s["slap"][k] += beats
        if np.floor(r + 0.5 * k) > np.floor(before + 0.5 * k):
            s["slap"][k] = 0.0
    wave = f.audio.wave
    if wave is not None and len(wave) >= 64:  # how much bass there is over a beat or two, next to the heaviest so far
        total = np.cumsum(np.asarray(wave, np.float32).mean(axis=1))
        s["bass"] += (float(np.square((total[16:] - total[:-16]) / 16).mean()) - s["bass"]) * (1 - np.exp(-beats / 1.5))
        s["most"] = max(s["bass"] ** 0.5, s["most"] * np.exp(-beats / 1500), 0.35)
        least = 0.34 + 0.24 * calm  # hanging slack, they still have to be seen
        goal = 1.0 if w.since < 8 else least + (1.05 - least) * min(1.0, s["bass"] ** 0.5 / s["most"]) ** 1.6
        s["weight"] += (goal - s["weight"]) * (1 - np.exp(-beats / (0.1 if goal > s["weight"] else 0.6)))
    fat = 25 * storm if w.since < 8 else 25 * storm * (0.3 + 0.5 * s["weight"])
    sway = 0.17 * np.sin(2 * np.pi * r)
    whip = 0.10 - 0.04 * storm
    for k, name in enumerate(("lemon", "brick")):
        way = 1 if k == 0 or same else -1
        turn = way * (r + 0.5 * k) - 0.25
        hang = -0.25 + sway * (1 if k else -1)
        spot = g["turn"] - turn + way * whip * g["bow"]
        slack = g["turn"] - hang
        gap = _wrap(spot)
        rope = np.clip(2.4 - gap * (40 - fat), 0, 1) * (g["rail"] + 0.9 * g["end"])
        tail = np.clip(1 - ((-way * spot) % 1.0) * 9, 0, 1) * (0.14 + 0.12 * storm)  # a short blur behind it
        light = np.maximum(rope, tail)
        if calm > 0.02:
            light = light * (1 - calm) + calm * 0.75 * np.clip(2.0 - _wrap(slack) * 26, 0, 1)
        only = 1.0 if k == 0 or p.opened >= 32 or w.drops or calm > 0.5 else 0.0  # one rope to start with
        # The slap runs out from the middle of the ground
        t = s["slap"][k]
        dust = 0.0
        if t < 0.7 and calm < 0.5:
            ring = np.clip(1.6 - np.abs(np.abs(g["long"]) - 1.7 * t) * 12, 0, 1)
            dust = ring * (s["up"] < 0.15) * g["rail"] * (1 - t / 0.7)
        rgb += c[name] * ((light * (0.85 + 0.20 * storm) * s["weight"] + 0.8 * dust) * only * alive)[:, None]

    if storm > 0.3:  # two white feet stamp the ground on the kick
        feet = np.clip(1.7 - np.abs(np.abs(g["long"]) - 0.34) / 0.13, 0, 1) * (s["up"] < 0.15) * g["rail"]
        rgb *= (1 - 0.8 * feet * p.ear.thump)[:, None]
        rgb += c["white"] * (feet * p.ear.thump * storm * alive)[:, None]

    # The holders: an arm on each front post that goes round with its rope
    for k, name in enumerate(("lemon", "brick")):
        arm = s["arms"][k]
        reach = 0.50 * np.cos(2 * np.pi * (r + 0.5 * k)) * (1 - 0.6 * calm) - 0.10
        grip = np.clip(3.0 - np.abs(s["y"][arm] - reach) / 0.13, 0, 1)
        rgb[arm] = np.maximum(rgb[arm], c[name] * (grip * (0.60 + 0.25 * p.ear.thump) * alive)[:, None])

    # Friends clap along: one top corner at a time
    if ear.snap:
        s["clap"], s["n"] = 1.0, s["n"] + 1
    s["clap"] *= np.exp(-beats / 0.25)
    who = s["corner"] & (s["up"] > 0.86) & (s["quarter"] == (s["n"] * 2 + s["n"] // 2) % 4)
    rgb += c["chalk"] * (who * s["clap"] * 0.7 * (1 - calm) * alive)[:, None]
    held = [rgb[arm].copy() for arm in s["arms"]] if w.cut < 0.45 else None
    rgb *= w.cut * (1 - (0.25 - 0.20 * storm) * h.shine)

    if held:  # when the bottom drops out only the arms can still be made out
        for arm, was in zip(s["arms"], held):
            rgb[arm] = np.maximum(rgb[arm], 0.45 * was)

    # --- the jumper ----------------------------------------------------------------------
    s["dive"] = min(1.0, s["dive"] + beats) if storm > 0.3 else max(0.0, s["dive"] - beats / 4)
    if w.drop:
        s["dive"] = 0.0
    if h.note:
        s["lean"] = 1.0
        s["at"] = 0.9 * (h.pitch - 0.45) if storm > 0.3 else s["at"]
    s["lean"] *= np.exp(-beats / 0.5)
    s["rock"] += beats
    x, show = g["long"], max(w.cut, 0.35) * alive
    dive = s["dive"] ** 0.7
    size = 0.085 + 0.03 * s["lean"]
    if dive < 1:  # outside, rocking on its toes on the ground, then running in
        wait = -0.90 + 0.13 * np.sin(np.pi * s["rock"]) + 0.12 * s["lean"]
        here = wait + (s["at"] - wait) * dive
        me = np.clip(1.6 - np.abs(x - here) / size, 0, 1) * (s["up"] < 0.15) * (g["wide"] > 0.7)
        trail = np.clip((x + 0.9) * 20, 0, 1) * np.clip((here - x) * 20, 0, 1) * (s["up"] < 0.15) * (g["wide"] > 0.7) * dive
        rgb += c["white"] * (np.maximum(me * (0.65 + 0.6 * s["lean"]), trail) * show)[:, None]
    else:
        place = s["land"] = s["land"] + (np.clip(s["at"], -0.42, 0.42) - s["land"]) * (1 - np.exp(-beats / 0.15))
        phase = r / fast % 1.0  # 0 is the slap, when it has to be in the air
        for k in range(2 if w.turn >= 1 else 1):
            up_ = (np.cos(2 * np.pi * phase) > -0.1) ^ (k == 1)
            spot = place if k == 0 else -place
            if up_:
                body = np.clip(1.6 - np.abs(x - spot) / (size * 1.7), 0, 1) * (s["up"] > 0.86)
            else:
                feet = np.abs(np.abs(x - spot) - 0.17)
                body = np.clip(1.6 - feet / (size * 0.8), 0, 1) * (s["up"] < 0.15)
            tone = c["white"] if k == 0 else c["chalk"] * 0.6 + c["white"] * 0.4
            rgb += tone * (body * g["rail"] * (1.0 + 0.4 * s["lean"]) * show)[:, None]
