"""Atlas with the sky on his back. A huge dim blue globe, banded and slowly turning, sits on two bronze shoulders,
two posts across from each other. Every bar it grinds a notch lower: the arms get shorter, hotter and shake.
The drop is the heave. The arms shoot up white-hot and the globe goes clean out through the roof, with stars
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


class Weight:
    """Hears the sub come back after a stretch without it: that's the drop, with or without a deck."""

    def __init__(self):
        self.drops = 0
        self.clear()

    def clear(self):
        self.fast = self.long = self.mids = self.full = 0.0
        self.heard, self.light, self.since, self.drop, self.heavy, self.count = 0.0, 0.0, 999.0, False, 0.0, 0

    def follow(self, wave, dt, span, also=False):
        if wave is not None and len(wave) >= 64 and dt > 0:
            mono = np.asarray(wave).mean(axis=1)
            spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
            low, mid = (float(np.sqrt(np.square(part).sum())) for part in (spec[8:31], spec[31:400]))
            self.fast += (low - self.fast) * (1 - np.exp(-dt / 0.30))
            self.long += (self.fast - self.long) * (1 - np.exp(-dt / 4.0))
            self.mids += (mid - self.mids) * (1 - np.exp(-dt / 1.5))
            self.full = max(self.fast, self.full * np.exp(-dt / 240))
        beats = dt / span
        self.heard, self.since = self.heard + beats, min(999.0, self.since + beats)
        thin = self.fast < 0.42 * self.full or self.fast < 0.75 * self.mids
        self.light = self.light + beats if thin else max(0.0, self.light - 3 * beats)
        back = self.fast > 1.7 * self.long and self.fast > 0.55 * self.full and self.fast > 1.0 * self.mids
        self.drop = self.since > 24 and (also or self.heard > 12 and self.light > 6 and back)
        if self.drop:
            self.since, self.light = 0.0, 0.0
            self.drops += 1
        goal = float(not thin) if self.since > 8 else 1.0
        self.heavy += (goal - self.heavy) * (1 - np.exp(-beats / (0.5 if goal > self.heavy else 4.0)))
        return self

def setup(cube):
    p = Place(cube)
    return {"hero": Hero("bass", 70, 260), "score": Score(), "weight": Weight(), "at": p, "xyz": cube.xyz.astype(np.float32),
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
        st["comets"], st["thrown"] = [], 99.0
    w.follow(f.audio.wave, f.dt, s.span, s.drop and f.track is not None)
    db = 0.0 if f.freeze else f.dt / s.span
    if w.drop or f.pad["heave"].pressed:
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
    playing = w.drops > 0 and w.heavy > 0.4 or st["thrown"] < 14
    scene = -1 if not playing else 0 if clock < 32 else (1, 2, 0, 1)[(int(clock // 32) - 1 + max(0, w.drops - 1)) % 4]
    sky = c["sky"] if w.drops < 2 else c["dusk"] * 0.8 + c["sky"] * 0.2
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

    # --- stars: a few in the quiet, a shower behind the globe when it's thrown
    if scene == -1:
        shine = (g.grain > 0.988) & (y > middle[1] - 0.3)
        rgb += c["star"] * (shine * alive * 0.8 * np.square(np.sin(clock * 0.35 + 60 * g.grain)))[:, None]
    since = clock % 16 if scene == 0 else 99.0
    if since < 9:
        fall = (y * 0.55 + since * 0.42 + g.lane * 3.0) % 1.0
        shower = (fall < 0.075) * np.clip((since - 0.5) * 2, 0, 1) * np.clip((9 - since) / 4, 0, 1)
        trail = (fall >= 0.075) * np.exp(-(fall - 0.075) / 0.09) * 0.55 * np.clip((since - 0.5) * 2, 0, 1) * np.clip((9 - since) / 4, 0, 1)
        some = g.lane < 0.45
        rgb += c["star"] * (shower * some * alive)[:, None] + sky * (trail * some * alive)[:, None]
    # the heave itself: the roof is knocked open, square by square, from the middle of its edges out to the corners
    if st["thrown"] < 3:
        t = st["thrown"]
        burst = (y > 1.12) * (np.abs((1 - g.arm) - (t - 0.35) * 0.8) < 0.12)
        rgb += c["star"] * (burst * np.exp(-t / 1.5) * alive * 1.2)[:, None]
    rgb *= s.light

    # --- comets: every bass note throws one off a top corner and down
    if (h.note and playing and st["wait"] <= 0) or f.pad["comet"].pressed:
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
