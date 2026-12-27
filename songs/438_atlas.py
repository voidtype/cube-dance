"""Atlas with the sky on his back. A huge dim blue globe, banded and slowly turning, sits on two bronze shoulders,
two posts across from each other. Every bar it grinds a notch lower: the arms get shorter, hotter and shake.
When the weight leaves the music the sky sinks out of sight, and there is one orange post in the dark, still holding.
The drop is the heave. He throws it up: solid ice-white posts and roof beams with the blue filled in behind them, not
in bands but whole. One heave is the front post, the next takes the left side with it, the big ones are all of him,
and the last and biggest throws the floor up too. The globe goes clean out through the roof, with stars
streaming down behind it. Then he keeps it in the air: catch, sink, throw. Later he rolls it from shoulder to
shoulder, and later still it's only the skeleton of the sky, two thin hoops tumbling through the frame. The bass
throws comets off the top edges the whole time. From the second drop on the sky has gone violet.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Atlas", "artist": "Camo & Krooked", "bpm": 175, "seconds": 317}
SWATCHES = {"sky": "#0a2cff", "dusk": "#7a10ff", "air": "#8fdcff", "bronze": "#b8420c", "hot": "#ff8a3c", "star": "#eaf4ff"}
KNOBS = {"globe": Knob(1.0, 0.3, 1.5), "comets": Knob(1.0, 0, 1.5)}
PADS = {"heave": Pad("fire", "hot"), "comet": Pad("fire", "air")}
AXES = (4, 2, 1)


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


# How far each heave reaches: which posts go white (by quarter: 0 front, 1 left, 2 back, 3 right)
REACH = {"front": (0,), "left": (0, 1), "right": (0, 3), "all": (0, 1, 2, 3)}


def setup(cube):
    p = Place(cube)
    return {"hero": Hero("bass", 70, 260), "score": Score(), "weight": Impact(1.5, 0.35, 3.0, 16.0, 0.8, 0.6, 0.6), "drops": 0, "great": 0, "began": 0.0,
            "sunk": 0.0, "reach": "front", "power": 0.0, "floor": p.up < 0.14, "roof": p.up > 0.86, "hold": p.post & (p.quarter == 0), "at": p, "xyz": cube.xyz.astype(np.float32),
            "shoulders": p.post & (p.quarter % 2 == 0), "clock": 0.0, "thrown": 99.0, "jolt": 0.0, "comets": [], "n": 0, "wait": 0.0, "spin": 0.0, "low": 0.0, "shake": 0.0}


def globe(rgb, st, g, middle, r, tone, rim, light):
    """The sky as a ball: hard bands wound round it, and a pale line where the frame cuts its skin."""
    p = st["xyz"] - np.asarray(middle, np.float32)
    deep = r - np.sqrt(np.square(p).sum(axis=1))
    on = np.clip(deep / 0.02, 0, 1)
    band = (p[:, 1] * 2.6 + g.around * 3 + st["spin"]) % 1.0 < 0.32 + 0.45 * np.exp(-st["thrown"] / 1.5)
    rgb += tone * (on * (0.04 + 0.90 * band) * light)[:, None]
    rgb += rim * (on * (deep < 0.045) * light * 1.1)[:, None]


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h, w = st["hero"], st["weight"]
    s = st["score"].follow(f, h)
    ear, xyz, y = s.ear, st["xyz"], st["xyz"][:, 1]
    if f.discontinuity:
        w.clear()
        st["comets"], st["thrown"], st["drops"], st["great"], st["power"] = [], 99.0, 0, 0, 0.0
    long = w.gone
    # The beat clock may take this song at 175, 117 or 88. Always listen at 117.
    w.hear(f.audio.wave, f.dt, s.span * (1.5 if s.span < 0.42 else 0.75 if s.span > 0.62 else 1.0))
    if w.clock < 5:
        st["began"] = max(st["began"], w.loud) if w.clock > 1 else w.loud
    # A hit in a thin intro isn't a heave yet
    drop = w.hit and (w.clock > 60 or st["began"] > 0.22) or s.drop and f.track is not None and w.age > 16
    if drop or f.pad["heave"].pressed:
        st["drops"] += 1
        great = w.fast > 0.74 * w.full
        st["great"] += great
        st["reach"] = "all" if great and st["great"] != 2 else "right" if great else ("left", "front")[st["drops"] % 2]
        st["power"] = 1.0
    back = long < 28 <= w.gone and st["drops"] > 0  # a long quiet: he lifts it once, alone
    if back:
        st["reach"], st["power"] = "front", 0.7
    db = 0.0 if f.freeze else f.dt / s.span
    if drop or back or f.pad["heave"].pressed:
        st["thrown"], st["clock"], st["comets"] = 0.0, 0.0, []
    st["clock"] += db
    if ear.beat:
        st["clock"] += 0.4 * (round(st["clock"]) - st["clock"])
    clock = max(0.0, st["clock"])
    st["thrown"] += db
    st["wait"] -= db
    st["spin"] += db * (0.05 + 0.10 * w.heavy)
    st["jolt"] = 1.0 if ear.kick else st["jolt"] * np.exp(-db / 0.4)
    st["shake"] += (ear.rumble - st["shake"]) * (1 - np.exp(-f.dt / 0.06))
    alive = min(1.0, 3 * f.energy)
    playing = st["drops"] > 0 and w.heavy > 0.4 or st["thrown"] < 14
    low = max(w.dark, min(1.0, max(0.0, w.gone - 0.5) / 2.5) if w.gone < 28 and st["drops"] > 0 else 0.0)
    low = 0.0 if st["thrown"] < 6 else low
    st["sunk"] += (low - st["sunk"]) * (1 - np.exp(-db / (0.6 if low > st["sunk"] else 0.1)))
    under = st["sunk"]
    scene = -1 if not playing else 0 if clock < 32 else (1, 2, 0, 1)[(int(clock // 32) - 1 + max(0, st["drops"] - 1)) % 4]
    sky = c["sky"] if st["drops"] < 2 else c["dusk"] * 0.8 + c["sky"] * 0.2
    size = 1.90

    # --- where the globe is, and how high the arms reach -------------------------------
    middle, hot, arms = np.zeros(3), 0.0, None
    if scene == -1:
        bar = int(clock // 4) % 16
        slip = np.clip((clock % 4) * 3, 0, 1)  # it gives way at the start of the bar, then holds
        step = (bar - 1 + slip) / 15 if bar else 1 - slip  # after sixteen bars he hitches it back up
        st["low"] = float(np.clip(step, 0, 1))
        middle[1] = 1.30 - 1.25 * st["low"]
        hot = st["low"]
        shiver = 0.035 * hot * (0.3 + st["shake"]) * np.sin(clock * 38 + g.quarter * 2.1)
        arms = middle[1] - 0.50 + shiver
        light = 0.45 + 0.30 * hot + 0.20 * h.level
    elif scene == 0:  # catch, sink, throw: sixteen beats
        t = clock % 16
        lead = st["thrown"] < 15
        if t < 3.2:
            middle[1] = 0.1 + 0.9 * t + 0.55 * t * t
            arms = np.minimum(1.5, -0.5 + 5.0 * t) * np.ones(len(y)) if t < 6 else None
            arms = arms - 2.8 * max(0.0, t - 1.2)
        elif t < 9:
            middle[1], arms = 9.0, np.full(len(y), -1.12)
        elif t < 11:
            middle[1] = 0.55 + 0.9 * (11 - t) ** 2
            arms = np.full(len(y), 0.0 - 0.6 * (11 - t))
        else:  # it lands and he's pushed down, a notch on each beat
            sunk = min(4, int(t - 11) + np.clip((t % 1) * 4, 0, 1))
            middle[1] = 0.55 - 0.13 * sunk
            arms = np.full(len(y), middle[1] - 0.50) + 0.04 * np.sin(clock * 38 + g.quarter * 2.1)
        hot = 1.0
        light = 0.75 + 0.35 * h.level if not lead or t > 4 else 1.1
    elif scene == 1:  # shoulder to shoulder, two bars a trip
        way = np.cos(clock * np.pi / 4)
        middle[:] = 1.15 * way, 0.15 + 0.75 * (1 - way * way), 0.0
        size = 1.62
        arms = -0.95 + 0.95 * np.clip(way * np.sign(g.x), 0, 1) + 0.10 * st["jolt"]
        hot, light = 0.6, 0.75 + 0.35 * h.level
    if scene != 2:
        arm = st["shoulders"] & (y < arms) & (y > -1.2)
        grain = 0.55 + 0.45 * ((y * 7) % 1.0 < 0.72)
        warm = c["bronze"] + (c["hot"] - c["bronze"]) * (0.6 * hot * (0.4 + 0.6 * st["jolt"]))
        rgb += warm * (arm * grain * alive * (0.40 + 0.35 * hot + 0.30 * st["jolt"]))[:, None]
        rgb += c["hot"] * (st["shoulders"] * (np.abs(y - arms + 0.03) < 0.035) * alive * (0.4 + 0.6 * hot))[:, None]
        globe(rgb, st, g, middle, size, sky, c["air"], alive * light * f.knob["globe"])
    else:  # the bare hoops of the sky, each a thin flat cut through the middle
        for k, (pace, lean, tone) in enumerate(((0.125, 0.9, c["air"]), (-0.0833, 1.25, c["hot"]))):
            p = turned(xyz, yaw=clock * pace * np.pi, pitch=lean + 0.35 * np.sin(clock * np.pi / 16 + k))
            gap = np.abs(p[:, 1])
            rgb += tone * ((gap < 0.075 + 0.06 * h.level) * alive * (0.85 + 0.3 * st["jolt"]))[:, None]
            rgb += sky * (((gap > 0.17) & (gap < 0.27)) * alive * (0.10 + 0.6 * h.level))[:, None]
        rgb[f.cube.corners] += c["bronze"] * (0.6 * st["jolt"] * alive)

    if under > 0.01:  # the sky is gone under him, and one shoulder still holds
        rgb *= 1 - 0.98 * under
        arm = st["hold"] & (y < 0.95 - 0.5 * min(1.0, w.gone / 24)) & (y > -1.2)
        rgb += (c["bronze"] * 0.6 + c["hot"] * 0.4) * (arm * under * alive * (0.55 + 0.25 * st["shake"]))[:, None]

    # --- stars: a few in the quiet, a shower behind the globe when it's thrown
    if scene == -1:
        shine = (g.grain > 0.988) & (y > middle[1] - 0.3)
        rgb += c["star"] * (shine * alive * 0.8 * (1 - under) * np.square(np.sin(clock * 0.35 + 60 * g.grain)))[:, None]
    since = clock % 16 if scene == 0 else 99.0
    if since < 9:
        fall = (y * 0.55 + since * 0.42 + g.lane * 3.0) % 1.0
        shower = (fall < 0.075) * np.clip((since - 0.5) * 2, 0, 1) * np.clip((9 - since) / 4, 0, 1)
        trail = (fall >= 0.075) * np.exp(-(fall - 0.075) / 0.09) * 0.55 * np.clip((since - 0.5) * 2, 0, 1) * np.clip((9 - since) / 4, 0, 1)
        some = g.lane < 0.45
        rgb += c["star"] * (shower * some * alive)[:, None] + sky * (trail * some * alive)[:, None]
    # The heave: white posts and roof, and the blue thrown up whole behind them, from the floor
    lift = st["power"] * float(np.clip((18 - st["thrown"]) / 7, 0, 1)) if st["thrown"] < 18 else 0.0
    if w.gone < 28:
        lift *= float(np.clip((7 - w.gone) / 4, 0, 1))  # nothing under it any more
    t = st["thrown"]
    if scene == 0 and t > 16 and w.heavy > 0.5 and clock % 16 < 7:  # he throws it again every four bars
        t = clock % 16
        lift = 0.75 * min(1.0, (7 - t) / 4)
    if lift > 0.01:
        front_ = -0.4 + 7.0 * t  # how high the throw has got
        up = np.isin(g.quarter, REACH[st["reach"]]) & (g.post | g.corner)
        last = st["great"] >= 3 and st["reach"] == "all"
        burst_ = t < 1.5  # everything for a beat, then only the posts and the two top beams in front
        roof = st["roof"] & (up | (st["reach"] == "all" and burst_) | (g.x + g.z > 0))
        white = (up | roof) & (y < front_)
        rest = (st["roof"] | st["floor"] if last else st["roof"]) & ~white & (y < front_)
        blue = g.post & ~white & (y < front_) | rest & burst_
        glow = lift * alive * (0.78 + 0.30 * np.exp(-t / 1.5) + 0.10 * st["jolt"])
        rgb *= (1 - 0.95 * lift * (white | blue | rest))[:, None]
        rgb += (c["star"] * 0.55 + c["air"] * 0.45) * (white * glow)[:, None]
        rgb += sky * (blue * glow * (0.75 if t < 8 else 0.75 - 0.05 * (t - 8)))[:, None]
    # and at the top of it the roof is knocked open, square by square, from the middle of its edges out to the corners
    if st["thrown"] < 3:
        t = st["thrown"]
        burst = (y > 1.12) * (np.abs((1 - g.arm) - (t - 0.35) * 0.8) < 0.12)
        rgb += c["star"] * (burst * np.exp(-t / 1.5) * alive * 1.2)[:, None]
    rgb *= s.light

    # --- comets: every bass note throws one off a top corner and down
    if (h.note and playing and under < 0.3 and st["wait"] <= 0) or f.pad["comet"].pressed:
        st["wait"] = 0.4
        st["n"] += 1
        a = (2, 7, 3, 6)[st["n"] % 4]
        turn = AXES[(st["n"] % 3 > 0) * 2]
        st["comets"] = st["comets"][-3:] + [[0.0, ((a, a ^ turn), (a ^ turn, a ^ turn ^ 2))]]
    for one in st["comets"]:
        one[0] += db
        if one[0] < 2.6:
            for leg, (a, b) in enumerate(one[1]):
                idx, along = f.cube.route(a, b)
                behind = one[0] * 1.15 - leg - along
                on = behind >= 0
                tail = on * np.exp(-behind / 0.22) * 0.9
                head = on & (behind < 0.075 * f.size)
                rgb[idx] += (c["air"] * tail[:, None] + c["star"] * (head * 1.2)[:, None]) * alive * s.hero_light * f.knob["comets"]
    f.light("heave", c["hot"], 0.3 + 0.7 * st["jolt"])
    f.light("comet", c["air"], 0.2 + 0.8 * h.level)
