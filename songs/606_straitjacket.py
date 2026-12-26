"""A straitjacket escape. Five broad cream straps are buckled tight round the frame, each with a silver pin
that glints on the snare, and something hot and copper strains underneath, swelling with the bass and
bending the straps over its back. Every few bars a buckle pings and a strap falls slack. At the drop all
of them fly loose and whip round the posts while the copper body shimmies up and out through the roof.
When the weight goes, the straps are done up again one at a time, in the dark.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "5650493_Get_Loose_Original_Mix", "artist": "", "bpm": 110.0, "seconds": 267}
SWATCHES = {"cream": "#ffe2b8", "canvas": "#7a6040", "pin": "#dcebff", "copper": "#ff4a12", "ember": "#8c1400",
            "hot": "#ffa050"}
WARM = 48  # beats of full weight before the show opens by itself, if no step up was heard
# way it leans round the frame, how steeply, height in metres, post its buckle is on
STRAPS = ((0.4, 0.06, -0.62, 0), (2.2, 0.75, 0.05, 3), (3.9, 0.10, 0.55, 1), (5.3, 0.75, -0.05, 0), (1.2, 0.05, 0.98, 2))
SIDES = ((1, 1), (-1, 1), (-1, -1), (1, -1))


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


def setup(cube):
    at = Place(cube)
    x, y, z = np.asarray(cube.xyz, np.float32).T
    planes = np.array([(y + np.tan(lean) * (x * np.cos(way) + z * np.sin(way))) * np.cos(lean) for way, lean, _, _ in STRAPS])
    posts = [np.flatnonzero((x * a > 0.95) & (z * b > 0.95)) for a, b in SIDES]
    return {"hero": Hero("bass"), "score": Score(fade=False), "low": Weight(), "at": at, "planes": planes.astype(np.float32),
            "posts": posts, "xyz": np.asarray(cube.xyz, np.float32), "tight": np.ones(5), "snap": np.zeros(5), "was": np.ones(5, bool),
            "calm": 0.0, "opened": 0.0, "clock": 0.0, "wrig": np.array([0.8, 2.6]), "push": 0.0, "pins": [], "glint": 0.0,
            "spin": 0.0, "crack": 0.0, "rise": 9.0, "late": False}


def _grip(st, bulge):
    """The straps as they lie now, pushed outwards over whatever is under them."""
    all_ = np.zeros(len(bulge), np.float32)
    each = []
    for i, (_, lean, high, _) in enumerate(STRAPS):
        t = st["tight"][i]
        if t < 0.03:
            each.append(None)
            continue
        d = np.abs(st["planes"][i] - (high - 1.1 * (1 - t) ** 2) * np.cos(lean) - 0.20 * bulge) - 0.115
        band = np.clip(0.5 - d / 0.03, 0, 1)
        stitched = band * np.where(np.abs(d + 0.115) < 0.03, 0.35, 1.0)  # a seam down the middle
        each.append(band)
        all_ = np.maximum(all_, stitched * (0.25 + 0.75 * t) * (0.62 + 0.6 * st["snap"][i]))
    return all_, each


def render(f, rgb):
    st, c, h, low, at = f.state, f.colour, f.state["hero"], f.state["low"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    if f.discontinuity:
        low.clear()
        st["pins"], st["opened"], st["calm"] = [], 0.0, 0.0
    else:
        low.hear(f.audio.wave, dt, s.span)
    beats = dt / s.span
    alive, storm = min(1.0, 3 * f.energy), low.storm
    xyz, up = st["xyz"], at.up
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.35 * (np.round(st["clock"]) - st["clock"])
    clock = st["clock"]
    for name, hit, fall in (("push", ear.kick, 0.5), ("glint", ear.snap, 0.4), ("crack", ear.snap, 0.5)):
        st[name] = 1.0 if hit else st[name] * np.exp(-beats / fall)
    st["snap"] *= np.exp(-beats / 0.6)

    # Which straps hold. Tight at first, one buckle goes every six bars, all of them at the drop
    if low.lands:
        st["late"], st["rise"], st["opened"], st["calm"] = low.times >= 1, 0.0, 0.0, 0.0
        st["pins"] = [[STRAPS[i][3], (STRAPS[i][2] + 1.3) / 2.6, 0.7 + 0.25 * i] for i in range(5) if st["tight"][i] > 0.5]
    if storm > 0.4:
        holds = np.zeros(5, bool)
        st["calm"] = 0.0
    elif low.times or st["calm"] > 0:
        st["calm"] += beats
        holds = np.arange(5) < st["calm"] / 5
    else:
        st["opened"] += beats * (alive > 0.3)
        holds = np.arange(5) >= min(3, st["opened"] // 24)
    for i in np.flatnonzero(holds != st["was"]):
        if holds[i]:
            st["snap"][i] = 1.0
        elif storm <= 0.4:
            st["pins"].append([STRAPS[i][3], (STRAPS[i][2] + 1.3) / 2.6, 0.8])
    st["was"] = holds
    st["tight"] += (holds - st["tight"]) * (1 - np.exp(-beats / np.where(holds, 0.12, 0.35 if storm > 0.4 else 1.2)))

    # Whatever is inside: two shoulders that shove at the frame, swelling with the bass
    st["wrig"] += beats * np.array([0.33, -0.27]) * (0.35 + 1.6 * st["push"])
    size = 0.42 + 0.40 * h.level + 0.10 * st["push"]
    under, bulge = np.zeros(len(up), np.float32), np.zeros(len(up), np.float32)
    act = int(min(low.since, 480) // 32 + 2 * st["late"]) % 4 if storm > 0.05 else -1
    awake = max(1 - storm, float(act == 1))
    if awake > 0.02:
        for i, turn in enumerate(st["wrig"]):
            free = 1.5 if act == 1 else 1.0
            deep = 1.38
            where = np.array([deep * np.cos(turn * free), 0.85 * np.sin(1.7 * turn + 2 * i), deep * np.sin(turn * free)], np.float32)
            off = np.sqrt(np.square(xyz - where).sum(axis=1))
            under = np.maximum(under, np.clip((size * (1 + 0.25 * (act == 1)) - off) / 0.03, 0, 1) * (0.45 + 0.55 * np.clip(off / size, 0, 1) ** 2))
            bulge += np.exp(-np.square(off / 0.6))
    resting = (1 - low.heavy) * (1 - storm) * (low.times > 0)
    heat = (c["copper"] + (c["hot"] - c["copper"]) * 0.7 * h.shine) * (1 - 0.6 * resting)

    straps, each = _grip(st, bulge * size)
    cover = np.clip(straps * 3, 0, 1)
    rgb += heat * (under * (1 - cover) * awake * alive * (0.50 + 0.6 * h.level))[:, None]
    rgb += c["cream"] * (straps * alive * (0.50 + 0.25 * st["push"]) * (1 - 0.35 * resting))[:, None]
    for i, band in enumerate(each):  # the pins, one buckle to a strap
        if band is not None and st["tight"][i] > 0.5:
            idx = st["posts"][STRAPS[i][3]]
            rgb[idx] += c["pin"] * (band[idx] * (0.15 + 0.95 * st["glint"]) * alive)[:, None]

    # Pins that have pinged off shoot up the post and away
    st["pins"] = [[q, high + beats * fast, fast * np.exp(-beats / 5)] for q, high, fast in st["pins"] if high < 1.1]
    for q, high, fast in st["pins"]:
        idx = st["posts"][q]
        rgb[idx] += c["pin"] * ((np.abs(up[idx] - high) < 0.035) * 1.3 * alive)[:, None]

    if storm < 0.02:
        return
    # Loose straps whip round the posts, fast at first
    st["rise"] += beats
    since = st["rise"]
    st["spin"] += beats * (0.10 + 0.32 * np.exp(-since / 5) + 0.10 * st["crack"])
    many = (3, 2, 1, 4)[act]
    lash = np.zeros(len(up), np.float32)
    for i in range(many):
        way = 1 if i % 2 == 0 else -1
        wave = 0.05 * np.sin(2 * np.pi * (up * 1.5 - clock / 2 + 0.3 * i))
        u = (way * at.around + (0.55 + 0.12 * i) * up - st["spin"] * (1 + 0.15 * i) + i / many + wave) % 1.0
        wide = 0.075 + 0.03 * st["crack"]
        band = (u < wide) * np.where(np.abs(u / wide - 0.5) < 0.12, 0.35, 1.0)
        tail = np.clip(1 - (u - wide) / 0.12, 0, 1) ** 2 * (u >= wide) * 0.10
        lash = np.maximum(lash, band + tail)
    # The body: a thick band of copper that swings its hips, and climbs out through the roof
    hip = np.sin(np.pi * clock)
    face = 0.8 + (np.pi / 2) * (clock // 8 % 2)
    across = xyz[:, 0] * np.cos(face) + xyz[:, 2] * np.sin(face)
    body = np.zeros(len(up), np.float32)
    if act in (0, 3):
        trip = 4.0 if act == 3 else 8.0
        part = since % trip / trip
        climbs = act == 0 or int(since // trip) % 2 == 0
        middle = -1.75 + 3.7 * (part if climbs else 1 - part)
        thick = 0.34
    elif act == 2:
        middle, thick = 0.35 * np.sin(np.pi * clock / 8), 0.30 + 0.22 * h.level
    else:
        middle, thick = 0.0, 0.0
    if thick:
        off = np.abs(xyz[:, 1] - middle - 0.30 * hip * across) / (thick * (1 + 0.25 * h.level))
        body = (off < 1) * np.where(np.abs(off - 0.45) < 0.09, 0.15, 1.0)
    rgb += c["cream"] * (lash * (1 - np.clip(body, 0, 1)) * storm * alive * (0.62 + 0.4 * st["crack"]))[:, None]
    rgb += heat * (body * storm * alive * (0.75 + 0.35 * h.level))[:, None]
