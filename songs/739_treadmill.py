"""A treadmill in an empty gym at three in the morning. Grey rungs roll backwards along the floor while one
tired ice-blue runner keeps going and gets nowhere. Every eight bars it's another machine, at another side of
the room. A fluorescent tube stutters on the ceiling with the
snare and a red counter on one post ticks up the beats. As the pressure builds the belt speeds up and the
runner slips towards the back edge.

The last beat before the drop the belt stops dead and the lights go. Then it starts again flat out, and not only
on the floor: one belt of cyan and white slats runs along the floor, up the front post and over the top beam for
four bars, and the runner is flung off it, still running, up the back wall, over the ceiling and round again. Every note leaves another self frozen on the frame behind it, violet and fading.
Every eight bars the gym changes: the belt starts again on the ceiling, then wraps right round the room with
the runner going against it, then the runner splits in two that keep passing through each other.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "9305256_Existential_Crisis_Original_Mix", "artist": "", "bpm": 128.0, "seconds": 301}
HOLD = 16  # beats the big belt of the drop runs
SWATCHES = {"steel": "#8b98a8", "ice": "#38d6ff", "tube": "#c8ffd8", "led": "#ff1e1e", "self": "#7a2cff", "white": "#f2fbff"}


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


class Story(Score):
    """Score, for a song whose deck may not know its parts: it also feels the bass come back.

    ``hit`` the drop, ``acts`` how many, ``age`` beats since, ``fury`` 0-1 the drop section,
    ``chapter`` every eight bars, ``strain`` 0-1 as a breakdown goes on.
    """

    def _clear(self):
        super()._clear()
        self.hit, self.acts, self.age, self.fury, self.chapter, self.strain = False, 0, 999.0, 0.0, 0, 0.0
        self.rest = self.begun = 0.0
        self.low = Impact(1.35, 0.3, 8.0, 12.0)

    def follow(self, f, hero=None):
        super().follow(f, hero)
        beats, wave = f.dt / self.span, f.audio.wave
        if f.track and f.track.phrase:
            self.hit, self.acts, self.age, self.fury, self.chapter = self.drop, self.drops, self.since, self.storm, self.scene
            self.strain = float(np.clip(1 - self.togo / 40, 0, 1)) if self.togo < 90 else 0.0
            return self
        self.age = min(999.0, self.age + beats)
        low = self.low.hear(wave, f.dt, self.span)
        self.hit = low.hit
        if self.hit:
            self.age, self.begun, self.fury = 0.0, self.ear.beats, 1.0
            self.acts += 1
        going = low.gone < 1 and low.bass > 0.4 and self.ear.beats > 200  # mixed in halfway through
        goal = float(self.age < 16 or (self.acts > 0 or going) and low.heavy > 0.5)
        self.fury += (goal - self.fury) * (1 - np.exp(-beats / (1 if goal else 5)))
        self.chapter = (self.ear.beats - self.begun) // 32
        self.rest = self.rest + beats if self.drive < 0.45 and self.age > 16 else 0.0
        self.strain = min(1.0, max(0.0, self.rest - 8) / 56)
        return self


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    up = g.up.astype(np.float32)
    # The way round the room in the running direction: floor to the front, up, ceiling, down. 0 to 4.
    # 0 is the back of the belt, 1 the front, 2 above that, 3 the back of the ceiling.
    faces = [np.where(np.abs(y) >= np.abs(z), np.where(y < 0, 0.5 + z / 2, 2.5 - z / 2),
                      np.where(z > 0, 1.5 + y / 2, 3.5 - y / 2)) % 4 for z in (z, x)]
    lap = faces[0]
    # The big belt of the drop: in along the front floor beam, up the front post, back over the top beam. 0 to 3.
    big = np.full(cube.n, -1.0, np.float32)
    for i, (a, b) in enumerate(((1, 5), (5, 7), (7, 6))):
        idx, along = cube.route(a, b)
        big[idx] = np.where(big[idx] < 0, along + i, big[idx])
    side_floor, along = cube.route(5, 4)
    big[side_floor] = np.where(big[side_floor] < 0, 1 - along, big[side_floor])
    sides = np.abs(x) > 0.74
    return {
        "hero": Hero("lead", 250, 1500), "score": Story(), "x": x, "up": up, "z": z, "lap": lap.astype(np.float32), "big": big, "faces": [v.astype(np.float32) for v in faces],
        "lanes": [np.abs(z) > 0.74, sides], "verse": 0, "race": 0.0, "near": g.post & (g.quarter == 0), "face": (z > 0.74),
        "sides": sides, "right": sides & (x > 0), "left": sides & (x < 0),
        "floor": up < 0.15, "roof": up > 0.86, "post": g.post & (g.quarter == 1), "tubes": [(up > 0.86) & ~sides & (z > 0), (up > 0.86) & ~sides & (z < 0)],
        "belt": 0.0, "speed": 0.6, "slip": 0.0, "at": 0.5, "step": 0.0, "stutter": 9.0, "n": 0, "calm": 0.0,
        "go": 0.0, "selves": [], "count": 0, "puff": 0.0, "twin": 0.5, "grain": g.grain,
    }


def _gap(a, b):
    return (a - b + 2) % 4 - 2


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    p = s["score"].follow(f, h)
    ear, beats = p.ear, f.dt / p.span
    if f.discontinuity:
        s["selves"].clear()
        s.update(slip=0.0, go=0.0, count=0)
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    storm, up, lap = p.fury, s["up"], s["lap"]
    s["calm"] += ((p.drive < 0.45) - s["calm"]) * (1 - np.exp(-beats / 3))
    calm = s["calm"] * (1 - storm)
    running = storm > 0.3
    scene = p.chapter % 4 if running else 0
    if running and p.acts >= 2:
        scene = (3, 2, 1, 0)[scene]
    press = max(ear.lift * 0.9, p.strain) * (not running)

    # --- the last beat before the drop: the kick has gone, so the belt stops dead and the lights go
    stop = float(np.clip((p.calm - 0.3) / 0.5, 0, 1)) if p.calm < 9 and not running and p.age > 20 else 0.0
    stop = max(stop, p.low.dark if p.age > 20 else 0.0)
    if p.calm > 24 and p.calm % 32 > 30.3 and not running:  # a long breakdown comes round every eight bars
        stop = 1.0

    # --- the belt ----------------------------------------------------------------------------
    # In the verse it's another machine every eight bars: side floor, front floor, up the front post, the ceiling
    if not running and stop < 0.1 and calm < 0.5:
        s["verse"] = (ear.beats // 32) % 4
    verse = 0 if running else s["verse"]
    if verse == 1:
        lap = s["faces"][1]
    want = 0.0 if running and scene in (0, 3) else 0.5 if running else (0.10 if calm > 0.6 else 0.25) + 0.5 * press
    s["speed"] += (want - s["speed"]) * (1 - np.exp(-beats / (0.12 if p.age < 2 else 1.5)))
    if stop > 0.5:
        s["speed"] = 0.0
    s["belt"] += beats * s["speed"]
    rungs = np.abs((lap * 3 + s["belt"] * 3) % 1.0 - 0.5) * 2
    rung = np.clip((rungs - 0.66) * 9, 0, 1)
    if running and scene == 1:
        where = s["roof"] & s["sides"]
    elif running and scene == 2:
        where = s["sides"]
    elif verse == 2:
        where = s["near"]
    elif verse == 3:
        where = s["roof"] & s["sides"]
    else:
        where = s["floor"] & s["lanes"][1 - verse]
    still = 0.25 + 0.9 * np.exp(-p.age / 1.5) if running and scene in (0, 3) else 0.95
    few = 0.6 + 0.4 * min(1, p.opened / 32)
    rgb += c["steel"] * (rung * where * still * few * (0.75 + 0.25 * ear.thump) * alive * (1 - 0.45 * calm) * (0.35 if p.age < HOLD else 1.0))[:, None]
    # A rung that reaches the end drops over the edge there: the cross rail blinks
    edge = max(0.0, 1 - ((s["belt"] * 3 - 0.5) % 1.0) * 2.6)
    if not running and verse == 0:
        ends = s["floor"] & ~s["sides"] & (s["z"] < 0)
        rgb += c["steel"] * (ends * edge * 0.9 * (1 - 0.7 * calm) * alive)[:, None]

    # --- the ceiling tube and the counter --------------------------------------------------------
    s["stutter"] += beats
    if ear.snap and s["stutter"] > 0.8:
        s["stutter"], s["n"] = 0.0, s["n"] + 1
    t = s["stutter"]
    lit = 1.0 if t < 0.10 else 0.25 if t < 0.22 else 0.8 * np.exp(-(t - 0.22) / 0.35)
    if p.opened >= 16 or p.acts:
        tube = s["tubes"][s["n"] % 2]
        rgb += c["tube"] * (tube * lit * 0.75 * (1 - calm) * (1 - 0.4 * storm) * alive)[:, None]
    if ear.beat:
        s["count"] += 1
    if not running:
        ticks = (up * 18).astype(int)
        full = 2 + s["count"] % 16 if calm < 0.6 else 2 + int(14 * press)
        led = s["post"] & (ticks >= 1) & (ticks <= full)
        rgb += c["led"] * (led * (0.62 + 0.38 * (ticks == full)) * alive)[:, None]

    # --- the runner ------------------------------------------------------------------------------
    s["step"] += beats * (1.0 if calm > 0.6 else 2.0) * (1 + press)
    if h.note:
        s["puff"] = 1.0
    s["puff"] *= np.exp(-beats / 0.45)
    if p.hit:
        s["go"] = 0.0
        s["race"] = 0.0
    rgb *= p.light * (1 - 0.4 * h.shine) * (1 - 0.9 * stop)
    # The drop: the belt again, flat out, along the floor, up the front post and over the top
    s["race"] += beats * 1.1
    if p.age < HOLD + 4:
        full = float(np.clip((HOLD + 4 - p.age) / 4, 0, 1)) * alive * (0.85 + 0.30 * np.exp(-p.age / 1.5))
        on = s["big"] >= 0
        slat = (s["big"] * 4 - s["race"] * (1 if p.acts % 2 else -1)) % 1.0
        rgb *= (1 - 0.9 * min(1.0, full) * on)[:, None]
        rgb += c["white"] * (on * (slat < 0.34) * full)[:, None]
        rgb += c["ice"] * (on * (slat >= 0.34) * (slat < 0.78) * 0.9 * full)[:, None]
        if p.acts >= 2:
            rgb += c["self"] * (on * (slat >= 0.78) * full)[:, None]
    show = p.hero_light * alive
    lane = (s["right"], s["face"], s["near"], s["right"])[verse]
    show *= 1 - 0.75 * stop
    if not running:
        s["go"] = 0.0
        tired = 0.06 * np.sin(np.pi * s["step"] / 8)
        home = (0, 0, 1, 2)[verse] + 0.55 + tired - 0.47 * press + 0.10 * s["puff"] * (1 - press)
        s["at"] += _gap(home, s["at"]) * (1 - np.exp(-beats / 0.8))
    else:
        s["go"] += beats
        s["at"] = (s["at"] - beats * (1.1 + 2.2 * np.exp(-s["go"] / 1.2)) * (1 if p.age < 32 or scene != 2 else -1)) % 4
        s["twin"] = (s["twin"] + beats * 0.9) % 4
        if h.note and (not s["selves"] or s["selves"][-1][0] > 0.4):
            s["selves"] = s["selves"][-6:] + [[0.0, s["at"], len(s["selves"]) % 2]]
    if running or s["selves"]:
        for one in s["selves"]:
            one[0] += beats
            ghost = np.clip(1.6 - np.abs(_gap(lap, one[1])) * 9, 0, 1) * s["left" if one[2] else "right"]
            rgb += c["self"] * (ghost * np.exp(-one[0] / 1.8) * 0.95 * show)[:, None]
        s["selves"] = [one for one in s["selves"] if one[0] < 6]
    foot = np.floor(s["step"]) % 2
    alone = scene not in (0, 2)  # otherwise its reflection keeps up with it on the far side
    who = [(s["at"], 1, lane if alone or not running else s["sides"], 1.0)]
    if running and alone:
        who.append((s["twin"], -1, s["sides"], 0.8))
    if running and scene == 2 and p.age >= 32:
        who[0] = (s["at"], -1, s["sides"], 1.0)
    for at, way, side, much in who:
        d = _gap(lap, at)
        head = np.clip(1.7 - np.abs(d) * (14 - 5 * storm), 0, 1)
        legs = np.clip(1.5 - np.abs(np.abs(d) - 0.17 - 0.05 * foot) * 26, 0, 1) * (0.9 if foot else 0.45)
        shape = np.maximum(head, legs)
        light = shape * (0.7 + 0.5 * s["puff"])
        rgb += (c["ice"] * (light * side * much * show)[:, None])
        if running:  # the speed behind it
            tail = d * way
            blur = np.exp(-np.maximum(tail, 0) / 0.55) * (tail > 0) * side
            rgb += c["ice"] * (blur * 0.95 * much * storm * show)[:, None]
    hot = np.clip(1.4 - np.abs(_gap(lap, s["at"])) * 20, 0, 1) * lane * s["puff"]
    rgb += c["tube"] * (hot * 0.6 * show)[:, None]
