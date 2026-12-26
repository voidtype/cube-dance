"""A cave-flying game with one life. One small lime ship flaps along the floor at the front of the cube, hops up a front post, turns and comes back, on
dim blue-grey cave walls that its lamp lights up as it passes, under a jagged slate ceiling that grinds lower bar by bar. When the weight lands it opens the
throttle: a white burst of thrust climbs all four corners and meets across the roof, and full-height lime flames stand
in the posts, kicking with the drum, while the ship tears round the floor. The other landing is the cave's:
the roof comes down a jolt a beat, a thick lit slab with white-hot teeth, and squeezes the lime flames to the floor.
At full throttle the cave walls tear past in big slate slabs, flaring on the drums. Before that every bass note is the
engine coughing: lime flames spit up the posts and light the rock round them, and without bass it's nearly dark."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "4917938_Get_Down_Low_Original_Mix", "artist": "", "bpm": 173, "seconds": 260}
SWATCHES = {"lime": "#a6ff00", "slate": "#6c96d0", "deep": "#24407a", "spark": "#fff6e0"}
KNOBS = {"dot": Knob(1.0, 0, 1.4), "rock": Knob(1.0, 0, 1.6)}
PADS = {"flap": Pad("fire", "lime")}
SIDE = 2.6
TEETH = 20  # jags in the ceiling, once round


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


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    turn = np.select([(z <= 0) & (np.abs(z) >= np.abs(x)), (x > 0) & (np.abs(x) >= np.abs(z)), z > 0],
                     [x + 1.3, 1.3 + SIDE + z, 2 * SIDE + 1.3 - x], 3 * SIDE + 1.3 - z) / SIDE % 4
    high, off = y + 1.3, np.minimum(np.abs(x), np.abs(z))
    post = off > 0.88
    # how far the thrust has to go to reach each light: up the post, then in along the roof
    path = np.where(post, high, np.where(high > 2.1, 2.6 + 1.3 - off, 99.0))
    return {"hero": Hero("bass"), "score": Score(fade=False), "land": Land(1.25, box=48, hold=1.2, keep=0.3, least=0.22, rest=64), "at": Place(cube),
            "round": turn.astype(np.float32), "high": high, "xyz": np.stack((x, y, z), 1), "post": post,
            "path": path.astype(np.float32), "teeth": cube.rng.random(TEETH).astype(np.float32),
            "facet": cube.rng.random((6, 24)).astype(np.float32), "scroll": 0.0, "roof": 2.4, "along": 0.0,
            "trail": [], "run": 0.0, "shake": 0.0, "burst": 99.0, "ground": 0.0, "flame": 0.0, "spent": 0.0, "calm": 0.0, "caved": False,
            "cough": 0.0, "rush": 0.0, "speck": cube.rng.random(cube.n).astype(np.float32)}


def _flight(along, climb):
    """Where the ship is after this many metres: along the front floor, up a front post, down and back again."""
    leg, on = divmod(along, SIDE + 2 * climb)
    way = 1.0 if int(leg) % 2 else -1.0
    if on < SIDE:
        return np.array([way * (on - 1.3), -1.22, 1.3], np.float32)
    return np.array([way * 1.3, -1.22 + climb - abs(on - SIDE - climb), 1.3], np.float32)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, u, high, post = st["hero"], st["round"], st["high"], st["post"]
    s = st["score"].follow(f, h)
    if abs(s.span * 173 / 60 - 1) > 0.12:  # the ear alone often hears this one at two thirds or half speed
        s.span = 60 / 173
    ear, beats = s.ear, f.dt / s.span
    w = st["land"].follow(f, s)
    if f.discontinuity:
        st["trail"].clear()
        st["ground"], st["burst"] = 0.0, 99.0
    alive = min(1.0, 3 * f.energy + 0.1)
    # Picked up in the middle of the loud part: full throttle all the same
    racing = w.storm > 0.3 or w.drops == 0 and w.clock > 64 and w.wide > 0.30
    if w.drop:  # once it has flown flat out and rested, the next landing is the cave's
        st["caved"] = st["spent"] > 28 and st["calm"] > 13  # in seconds
        st["spent"] *= not st["caved"]
    st["spent"] += f.dt * racing
    st["calm"] = 0.0 if racing or f.discontinuity else st["calm"] + f.dt
    closing = racing and st["caved"] and w.since < 64
    st["shake"] = 1.0 if ear.kick else st["shake"] * np.exp(-beats / 0.4)
    st["flame"] = 1.0 if ear.kick or w.drop else st["flame"] * np.exp(-beats / 1.1)
    st["burst"] += beats
    if w.drop or racing and ear.beat and w.count % 16 == 0 and st["burst"] > 8:
        st["burst"] = 0.0
    way = -1.0 if f.reverse else 1.0

    full = min(1.0, max(0.0, (ear.rumble - 0.25) / 0.2)) * alive
    st["cough"] += (full - st["cough"]) * (1 - np.exp(-beats / (0.1 if full > st["cough"] else 0.9)))
    # --- the cave: a jagged ceiling, and the wall above it in long broken strokes ------------------
    st["ground"] = 0.0 if racing else st["ground"] + beats * min(1.0, 4 * f.energy)
    st["scroll"] += way * beats * (0.10 if racing else 0.05)
    if closing:  # a jolt on every beat, then it lifts a little and slams again
        step = w.since % 16
        goal = max(0.70, 2.05 - 0.30 * np.floor(step))
    else:
        goal = 2.45 if racing else 2.40 - 1.1 * min(1.0, st["ground"] / 125)
    st["roof"] += (goal - st["roof"]) * (1 - np.exp(-beats / (0.10 if closing else 0.8)))
    place = u * np.float32(TEETH / 4) + np.float32(st["scroll"] * TEETH / 4 % TEETH)
    first = place.astype(np.int32)
    part = place - first
    jag = st["teeth"][first % TEETH] * (1 - part) + st["teeth"][(first + 1) % TEETH] * part
    into = high - (st["roof"] + (jag - 0.5) * (0.35 if closing else 0.6) - 0.05 * st["shake"])  # metres into the rock
    rock = st["facet"][(high * 2.2).astype(int) % 6, ((u + st["scroll"]) * 6).astype(int) % 24]
    stroke = (rock > 0.45) * (0.5 + 0.5 * rock)
    if closing:
        slab = (into > 0) * (into < 0.95)
        body = slab * (0.45 + 0.45 * rock) * (0.75 + 0.35 * st["shake"]) + (into >= 0.95) * stroke * 0.30
        rgb += c["slate"] * (body * alive * k["rock"])[:, None]
        rgb += c["spark"] * (np.clip(1.5 - np.abs(into) / 0.07, 0, 1) * (0.6 + 0.4 * st["shake"]) * alive * k["rock"])[:, None]
    else:
        wall = (into > 0) * stroke * (0.30 if racing else 0.34) * (1 - 0.6 * (post & racing))
        lip = np.clip(1.5 - np.abs(into) / 0.06, 0, 1) * (0.0 if racing else 0.45 + 0.25 * st["shake"])
        dark = 1.0 if racing else 0.72 + 0.28 * st["cough"]
        rgb += c["deep"] * (wall * alive * dark * k["rock"])[:, None] + c["slate"] * ((0.5 * wall + lip) * alive * dark * k["rock"])[:, None]
        if racing:  # the walls tearing past the other way, in slabs half a metre high
            st["rush"] += way * beats * (0.22 + 0.25 * st["shake"])
            slabs = st["facet"][(high * 2.2 + 3).astype(int) % 6, ((u + st["rush"]) * 6).astype(int) % 24]
            on = np.flatnonzero(slabs > 0.68)
            rgb[on] += c["slate"] * ((0.30 + 0.30 * ear.rumble + 0.25 * max(st["shake"], ear.crack)) * alive * k["rock"])

    bright = k["dot"] * max(alive, 0.35)
    if racing:
        # --- thrust: lime flames as tall as the cube, kicked by the drum -------------------------
        tall = 2.7 * (0.55 + 0.45 * st["flame"]) if st["burst"] > 3 else 2.7
        if closing:
            tall = 9.0  # as high as the rock lets them
        front = 0.4 + 6.0 * st["burst"]
        pair = (np.floor(u + 0.5).astype(int) + int(ear.beats)) % 2 == 0  # two corners a beat once the burst is over
        flame = post * (high < tall) * (pair | (st["burst"] < 6)) * (high < front) * (0.45 + 0.45 * st["flame"] + 0.10 * h.level)
        if closing:
            flame = flame * (into < 0)
        rgb += c["lime"] * (flame * bright)[:, None]
        if st["burst"] < 6:  # and the white burst up all four corners, meeting in the middle of the roof
            gap = front - st["path"]
            head = (gap > 0) * np.clip(1.3 - gap / 1.3, 0, 1) + (gap > 0) * (st["path"] > 2.6) * np.exp(-st["burst"] / 1.4)
            if closing:
                head = head * (st["burst"] < 1.5)
            rgb += c["spark"] * (np.minimum(head, 1) * bright)[:, None]
        # --- and the ship flat out round the floor
        st["run"] = (st["run"] + way * beats * (0.35 + 0.45 * np.exp(-3.0 * f.audio.beat))) % 4
        st["along"] = st["run"] * (SIDE + 2 * max(0.25, st["roof"] - 0.42))
        st["trail"].clear()
        behind = (way * (st["run"] - u)) % 4
        lane = (high < 0.40) * ~post
        rgb += c["lime"] * (lane * np.clip(1 - behind / 1.3, 0, 1) * bright)[:, None]
        rgb += c["spark"] * (lane * np.clip(1.5 - behind / 0.10, 0, 1) * bright)[:, None]
    else:
        # --- one small ship, a wingbeat a beat --------------------------------------------------
        if st["cough"] > 0.03:  # the engine coughs: ragged flames up the posts, and the floor lit under them
            reach = st["cough"] * (0.35 + 0.95 * ear.rumble + 0.45 * st["shake"]) * (0.75 + 0.35 * st["speck"])
            spit = post * (high < reach) * (into < 0) + 0.7 * (~post) * (high < 0.4) * (st["speck"] < 0.30)
            rgb += c["lime"] * (spit * st["cough"] * (0.42 + 0.40 * st["shake"]) * k["dot"])[:, None]
        climb = max(0.3, min(1.5, st["roof"] - 0.5))
        flap = 0.55 + 1.2 * np.exp(-3.5 * f.audio.beat) + (6 if f.pad["flap"].pressed else 0)
        st["along"] += way * beats * flap * 1.2
        spot = _flight(st["along"], climb)
        st["trail"] = st["trail"][-8:] + [spot]
        st["run"] = 2 + (1.3 - float(spot[0])) / SIDE  # where it is on the way round, for when the throttle opens
        lamp = np.clip(1 - np.square(st["xyz"] - spot).sum(axis=1) / 1.9, 0, 1) * (into < 0.6)
        rgb += c["slate"] * (lamp * (0.30 + 0.45 * rock) * (0.55 + 0.45 * st["shake"]) * bright)[:, None]
        for age, there in enumerate(st["trail"][::-1][::4]):
            glow = np.clip(1.6 - np.sqrt(np.square(st["xyz"] - there).sum(axis=1)) / (0.24 - 0.05 * age), 0, 1)
            rgb *= (1 - 0.8 * glow * (age == 0))[:, None]
            rgb += c["lime"] * (glow * bright * 0.5 ** age * 1.3)[:, None]
    # Every four bars it holds its breath for a beat, and that's where the next landing comes
    held = w.drops > 0 and w.since > 12 and w.since % 16 > 15.05 and (not racing or w.since % 64 > 63)
    cut = w.cut if w.drops else max(w.cut, 0.45)  # the gaps before the first landing: dim, but the ship still flies
    rgb *= min(cut, 0.08 if held else 1.0)
    f.light("flap", c["lime"], 0.3 + 0.7 * st["shake"])
