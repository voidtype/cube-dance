"""Goldwork on a midnight dinner jacket. One fat gold cord is laid in a looping monogram round the front, its
white-hot needle always moving, and when it has gone all the way round it turns back on itself. Kicks press a swell
into the blue cloth on one side and then the other, and claps pin the cord down with red stitches. When the weight
comes back the jacket is pulled open: a black gap down the middle, two gold lapels folded back from it that flap
in turn on the beat, and a lining of solid gold behind."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Justice - † - 09 - DVNO", "artist": "", "bpm": 119.99, "seconds": 236}
SWATCHES = {"gold": "#ffa414", "hot": "#fff0b8", "cloth": "#0a1c8c", "stitch": "#ff0a1e"}
LOOPS = 12


class Clock:
    """Beats gone by, nudged onto each beat that's heard, and the moment the weight comes back."""

    def __init__(self):
        self.t, self.low, self.up, self.since, self.mark = 0.0, 0.0, 0.0, 999.0, 0.0

    def step(self, f, s):
        beats = f.dt / s.span if f.energy > 0.04 else 0.0
        self.t += beats
        if s.ear.beat:
            self.t += 0.6 * (round(self.t) - self.t)
        self.since += beats
        weight = s.ear.drive  # what's heard now, before the score has made up its mind
        self.up = self.up + beats if weight > 0.75 else 0.0
        if weight < 0.7:
            self.low += beats
        back = s.drop or self.low > 6 and self.up > 0.7 and s.ear.beat
        if back and self.since > 16:
            self.since, self.low, self.mark = 0.0, 0.0, round(self.t)
            return True
        if weight > 0.9:
            self.low = max(0.0, self.low - beats)
        return False


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    face = np.abs(z) > 0.93
    # The cord: a square path with a loop thrown in every so often
    u = np.linspace(0, 1, 900, endpoint=False)
    side, a = (u * 4).astype(int), (u * 4 % 1) * 2 - 1
    px = np.choose(side, [-np.ones_like(a), a, np.ones_like(a), -a]) * 1.18
    py = np.choose(side, [a, np.ones_like(a), -a, -np.ones_like(a)]) * 1.18
    turn = 2 * np.pi * LOOPS * u
    px, py = px + 0.17 * np.cos(turn), py + 0.17 * np.sin(turn)
    d2 = np.subtract.outer(x, px.astype(np.float32)) ** 2 + np.subtract.outer(y, py.astype(np.float32)) ** 2
    near = d2.argmin(axis=1)
    gap = np.sqrt(d2[np.arange(cube.n), near])
    way = u[near].astype(np.float32)
    # Along the sides it's simply wound round the truss
    wind = (np.arctan2(np.abs(y) - 1.18, np.abs(x) - 1.18) / (2 * np.pi) - z / 0.75) % 1
    gap = np.where(face, gap, np.abs(wind - 0.5) * 0.42)
    way = np.where(face, way, (z / 2.7 + 0.5) % 1).astype(np.float32)
    # Straight distance round the square, for the stitches
    flat = np.where(np.abs(x) > np.abs(y), np.where(x < 0, (y / 1.35 + 1) / 8, 0.5 + (1 - y / 1.35) / 8),
                    np.where(y > 0, 0.25 + (x / 1.35 + 1) / 8, 0.75 + (1 - x / 1.35) / 8))
    pin = flat * 8 - 0.5
    pin_gap = np.abs(pin - np.round(pin)) / 8 * 10.8
    return {"hero": Hero("stab"), "score": Score(), "at": Place(cube), "clock": Clock(), "gap": gap, "way": way,
            "x": x, "y": y, "z": z, "side": np.abs(x), "face": face, "right": x > 0, "tall": (y + 1.35) / 2.7,
            "pin": np.where(face & (pin_gap < 0.085), np.round(pin).astype(int) % 2, -1),
            "pins": np.zeros(2), "claps": 0, "glint": 9.0, "swell": np.zeros(2), "flap": np.zeros(2), "open": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    k, ear, beats = st["clock"], s.ear, dt / s.span
    k.step(f, s)
    alive = min(1.0, 3 * f.energy)
    ear_drive = 1.0 if k.since < 4 else ear.drive
    full = float(np.clip((ear_drive - 0.3) / 0.5, 0, 1))
    if f.discontinuity:
        st["pins"][:] = st["swell"][:] = st["flap"][:] = 0
        k.since, k.mark, k.low = 999.0, k.t, 0.0

    # What the drums do: a side each for the kicks, half the stitches each for the claps
    st["swell"] *= np.exp(-beats / 0.8)
    st["flap"] *= np.exp(-beats / 0.9)
    st["pins"] *= np.exp(-beats / 0.7)
    if ear.beat:
        st["swell"][int(round(k.t)) % 2] = 1.0
        st["flap"][int(round(k.t)) % 2] = 1.0
    if ear.snap and st["pins"].max() < 0.55:
        st["claps"] += 1
        st["pins"][st["claps"] % 2] = 1.0
    st["glint"] += beats
    if h.note and st["glint"] > 0.4:
        st["glint"] = 0.0

    # The jacket is open for the first eight bars after a lift, and every other eight bars after that
    turn = int((k.t - k.mark) // 32)
    worn = (turn % 2 == 0) if k.since < 900 else (turn % 2 == 1)
    want = 1.0 if worn and full > 0.4 else 0.0
    st["open"] += (want - st["open"]) * (1 - np.exp(-beats / (0.25 if want else 0.6)))
    o = st["open"]

    # Midnight cloth
    swell = st["swell"][st["right"].astype(int)] * full
    patch = st["tall"] > 0.95 - 0.75 * swell  # the swell slides down from the shoulder
    cloth = (0.10 + 0.60 * swell * patch * st["face"]) * (0.5 + 0.5 * full)
    if o > 0.01:
        cloth = cloth * (1 - 0.8 * o)
    rgb += c["cloth"] * (cloth * alive)[:, None]

    # The cord: laid for eight beats, picked up from its start for eight, while the next one goes back the other way
    if o < 0.99:
        lap = 8.0 if full > 0.4 else 16.0
        p = (k.t - k.mark) / lap
        way, both, needle = st["way"], np.zeros(len(rgb), np.float32), np.zeros(len(rgb), np.float32)
        thick = 0.075 + 0.035 * full + 0.03 * st["swell"].max() * full
        for j in (0, 1):  # this cord, and the one before it which is being taken up
            q = p - np.floor(p) + j
            line = way if (int(np.floor(p)) - j) % 2 == 0 else 1 - way
            on = (line < q) & (line > q - 0.62)
            both = np.maximum(both, on * (1.0 - 0.35 * j))
            if j == 0:
                needle = np.clip(1 - (q - line) / 0.07, 0, 1) * on
        cord = np.clip((thick - st["gap"]) / 0.025, 0, 1)
        ply = 0.72 + 0.28 * np.sin(2 * np.pi * (way * 72 - k.t))
        sheen = np.clip(1 - np.abs((way - st["glint"] * 0.5 + 0.5) % 1 - 0.5) / 0.08, 0, 1) * (st["glint"] < 2)
        body = cord * both * ply * (0.55 + 0.30 * full) * (1 - o) * alive
        rgb *= (1 - 0.8 * cord * both)[:, None]
        rgb += c["gold"] * body[:, None]
        rgb += c["hot"] * ((cord * both * sheen * 0.7 * h.level + needle * (0.35 + 0.65 * cord) * st["face"]) * (1 - o) * alive)[:, None]

    # The jacket open: black down the middle, lapels folded back, and the lining behind
    if o > 0.01:
        flap = st["flap"][st["right"].astype(int)]
        gap = o * (0.12 + 0.42 * st["tall"])
        past = st["side"] - gap
        wide = 0.70 + 0.25 * st["tall"] + 0.62 * flap
        lapel = (past > 0) & (past < wide) & (st["z"] > 0.93)
        fold = np.clip(1 - past / wide, 0, 1)
        slide = np.clip(1 - np.abs(st["tall"] - 1.15 + st["glint"] * 0.9) / 0.16, 0, 1)
        rgb += c["gold"] * (lapel * (0.60 + 0.40 * fold) * o * alive)[:, None]
        rgb += c["hot"] * (lapel * (0.55 * slide + 0.5 * (past < 0.13)) * o * alive)[:, None]
        stripe = (st["side"] * 3 + st["tall"] * 4 + st["z"] * 1.5 - k.t * 0.5) % 1 < 0.36
        lining = (st["z"] < 0.93) & (st["side"] > gap)
        rgb += c["gold"] * (lining * stripe * 0.55 * o * alive)[:, None]

    # Stitches, on top of the gold
    pin = st["pin"]
    red = np.where(pin >= 0, st["pins"][np.maximum(pin, 0)], 0) * (0.4 + 0.6 * full) * alive
    rgb *= (1 - 0.9 * red)[:, None]
    rgb += c["stitch"] * (red * 1.1)[:, None]
    # Quieter stretches are darker, so the way back is a real step up
    rgb *= max(s.light, 0.0) * (0.55 + 0.45 * full)
