"""Century plants pick their moment. For ages there are only low rosettes of blue-grey blades in the four floor corners;
the beat rocks their leaves one plant at a time, each note flexes a blade, and dew runs down into their hearts. One
sends up a short bud and stops. When the weight lands its stalk shoots up the whole post at once and the one flowering
of its life bursts out of the top, yellow candles right round the roof. Violet bats come to drink, seeds rain down the
other posts and the leaves turn to straw. Every landing it's another corner that flowers, and from the second on
the seeds come down with the bloom."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "8314040_Right_Here_Right_Now_Original_Mix", "artist": "", "bpm": 124.71, "seconds": 235}
SWATCHES = {"blade": "#3C7CA8", "thorn": "#D8ECE0", "stalk": "#5FA020", "tip": "#E4FF60", "candle": "#FFB800",
            "hot": "#FFF2A8", "straw": "#A8641C", "bat": "#6A22FF"}

PLANTS = (5, 1, 4, 0)      # floor corners, in the order they flower. The one above each is two more.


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
    at = Place(cube)
    corner = np.asarray(cube.corner_xyz)
    column = {k: np.flatnonzero(np.hypot(*(cube.xyz[:, (0, 2)] - corner[k][[0, 2]]).T) < 0.42) for k in range(8)}
    column = {k: v[(at.post | at.corner)[v]] for k, v in column.items()}
    blades = {}
    for k in PLANTS:
        idx = np.flatnonzero((at.gaps[:, k] < 0.62) & (at.up < 0.6))
        # every strip is one blade, with its own length. Those up the post are the short upright ones.
        size = (0.20 + 0.36 * at.lane[idx]) * np.where(at.up[idx] > 0.16, 0.72, 1.0)
        blades[k] = idx, at.gaps[idx, k], size, (at.lane[idx] * 5).astype(int)
    top = np.flatnonzero(at.up > 0.87)
    reach = {k: (np.abs(cube.xyz[top, 0] - corner[k + 2][0]) + np.abs(cube.xyz[top, 2] - corner[k + 2][2])) / 2.6
             for k in PLANTS}
    return {"hero": Hero("lead", 300, 1500), "score": Score(fade=False), "turn": Land(1.3, box=32, hold=3, least=0.05), "at": at, "column": column,
            "blades": blades, "top": top, "reach": reach, "flex": np.zeros(5), "next": 0, "dew": [], "grow": 0.0,
            "height": 0.0, "bulbs": [], "rock": np.zeros(4), "loud": 0.0, "usual": 0.0, "age": 0.0, "glow": 0.0, "sap": [], "bat": 0.0}


def rosette(rgb, st, c, k, size, straw, light, rock=0.0):
    """Blades from a floor corner: dark at the heart, a pale thorn at each point."""
    idx, d, long, which = st["blades"][k]
    long = long * size * (1 + 0.22 * st["flex"][which] + 0.35 * rock * np.where(which % 2, 1, -0.6))
    on = d < long
    at = d[on] / long[on]
    hue = c["blade"] + (c["straw"] - c["blade"]) * straw
    w = (0.28 + 0.55 * at + 0.35 * rock + 0.5 * st["flex"][which[on]]) * light
    out = hue * w[:, None]
    out[long[on] - d[on] < 0.022] = c["thorn"] * (light * (0.9 - 0.5 * straw))
    rgb[idx[on]] = out
    for v in st["dew"]:                  # a drop of dew from the points to the heart
        near = np.abs(d[on] - (1 - v) * long[on]) < 0.02
        rgb[idx[on][near]] += c["thorn"] * (0.55 * light * (1 - straw))


def stalk(rgb, st, c, k, height, straw, light, tip):
    """A thick stem with scales, up one post."""
    g, idx = st["at"], st["column"][k]
    up = g.up[idx]
    on = up < height
    scale = (up[on] * 13 + 0.5 * (g.lane[idx[on]] > 0.5)) % 1.0
    w = np.where(scale < 0.78, 0.22 + 0.45 * scale, 0.02)
    for v in st["sap"]:
        w = w + 0.75 * (np.abs(up[on] - v) < 0.035)
    hue = c["stalk"] + (c["straw"] * 0.6 - c["stalk"]) * straw
    rgb[idx[on]] = hue * (w * light)[:, None]
    head = np.clip((0.055 - np.abs(up - height)) / 0.015, 0, 1) * tip
    rgb[idx] += c["tip"] * (head * light)[:, None]


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    tn = st["turn"].follow(f, s)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["grow"], st["bulbs"], st["dew"], st["sap"] = 0.0, [], [], []
    flowering = tn.storm > 0.3 and tn.drops > 0
    turn = tn.turn if flowering else tn.turn + 1
    who = PLANTS[turn % 4]
    others = [k for k in PLANTS if k != who]
    if tn.drop:
        st["grow"], st["bulbs"], st["glow"], st["age"] = 0.0, [], 1.0, 0.0

    # --- slow things ------------------------------------------------------------------------------
    if h.note:
        st["next"] = (st["next"] + 2) % 5
        st["flex"][st["next"]] = 1.0
    st["flex"] *= np.exp(-beats / 0.9)
    st["glow"] = max(st["glow"] * np.exp(-beats / 1.6), 0.8 if h.note else 0.0)
    st["rock"] *= np.exp(-beats / 0.45)
    if ear.beat:
        st["rock"][int(ear.beats) % 4] = 1.0               # the beat goes round the four plants
        st["dew"].append(0.0)
        st["sap"].append(0.0)
    st["dew"] = [v + beats * 0.8 for v in st["dew"] if v < 1][-2:]
    st["sap"] = [v + beats * 0.5 for v in st["sap"] if v < 1][-3:]
    if flowering:
        st["age"] = min(1.0, st["age"] + beats / 110)
        st["height"] = 1.0
    elif f.energy > 0.03:
        st["grow"] += beats
        st["age"] = max(0.0, st["age"] - beats / 40) if tn.drops < 1 else min(1.0, st["age"] + beats / 40)
        rise = 0.30 * min(1.0, st["grow"] / 104) ** 1.5       # a bud, and it waits
        # and when the track swells towards a landing the stalk climbs with it
        wave = f.audio.wave
        loud = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.2 * f.audio.level
        st["loud"] += (loud - st["loud"]) * (1 - np.exp(-beats / 1.5))
        st["usual"] += (st["loud"] - st["usual"]) * (1 - np.exp(-beats / (2 if tn.clock < 12 else 24)))
        swell = np.clip((st["loud"] / (st["usual"] + 1e-4) - 1.12) / 0.45, 0, 1) * (tn.clock > 16)
        rise = max(rise, 0.93 * float(swell))
        st["height"] += (rise - st["height"]) * (1 - np.exp(-beats / 1.0))
    scene = int(tn.since // 32) % 3 if flowering else -1
    light = tn.cut * (0.85 + 0.25 * ear.thump)

    if flowering:
        # --- the one flowering ----------------------------------------------------------------------
        for n, k in enumerate(others):
            rosette(rgb, st, c, k, 0.62, 0.0, light * 0.6, st["rock"][n])
        rosette(rgb, st, c, who, 1.0, st["age"], light)
        shot = min(1.02, 0.25 + 1.6 * tn.since)                 # up the whole post in half a beat
        stalk(rgb, st, c, who, shot, 0.7 * st["age"], light * (1.6 + 0.5 * st["glow"]), 1.2 if shot < 1 else 0.0)
        top, d = st["top"], st["reach"][who]
        thrown = 2.05 * min(1.0, max(0.0, tn.since - 0.35) / 1.1) ** 0.7
        per = 4.5 if tn.turn % 2 == 0 else 2.2                  # slim candles, or a few huge ones
        cell = (d * per + 0.2).astype(int)
        place = (d * per + 0.2) % 1.0
        open_ = np.clip((thrown - cell / per) * 4, 0, 1)       # each candle opens as the branch gets there
        lit = np.abs(place - 0.5) < 0.31 * open_
        core = np.abs(place - 0.5) < 0.10 * open_
        step = (cell - int(ear.beats)) % 4 == 0                # a flicker that walks outward, one candle a beat
        w = (0.42 + 0.60 * step * (0.4 + 0.6 * ear.thump) + 0.35 * st["glow"]) * lit
        out = c["candle"] * w[:, None]
        out[core] = c["hot"] * (0.65 + 0.4 * st["glow"])
        branch = (d < thrown) & ~lit
        out[branch] = c["stalk"] * 0.12
        if scene == 1:                                         # bats: a violet body with darkness round it
            st["bat"] += beats * 0.16
            for n in range(3):
                spot = (st["bat"] * (1, -1, 1)[n] + n * 0.37 + 0.05 * np.sin(st["bat"] * 19 + n)) % 1.0
                off = np.abs((g.around[top] - spot + 0.5) % 1.0 - 0.5)
                wing = 0.022 + 0.020 * abs(np.sin(tn.since * np.pi / 2 + n))
                out[off < wing + 0.035] = 0
                out[off < wing] = c["bat"] * 1.15
        rgb[top] = out
        if scene == 2 or tn.since > 64 and scene == 0 or tn.turn % 2:         # a rain of new plants
            if ear.beat:
                st["bulbs"].append([0.0, len(st["bulbs"]) + int(ear.beats)])
        for bulb in st["bulbs"]:
            bulb[0] += beats * 0.40
            idx = st["column"][others[bulb[1] % len(others)]]
            y = 1 - bulb[0] ** 2 * 0.9
            strand = (g.lane[idx] * 3).astype(int) == bulb[1] % 3
            for lag, much in ((0.0, 1.2), (0.17, 0.6)):
                rgb[idx] += c["tip"] * (((np.abs(g.up[idx] - y - lag) < 0.065) & (strand | (lag == 0))) * much * light)[:, None]
        st["bulbs"] = [b for b in st["bulbs"] if b[0] < 1.05][-6:]
        return

    # --- waiting. The hero is all there is ------------------------------------------------------------
    hush = tn.cut * (0.45 + 0.35 * h.shine + 0.15 * ear.thump)
    if tn.drops and st["grow"] < 40:                           # dry candles going out one by one
        top, d = st["top"], st["reach"][PLANTS[tn.turn % 4]]
        dry = ((d * 4.5 + 0.2) % 1.0 > 0.3) & ((d * 4.5 + 0.2).astype(int) * 4 % 9 > st["grow"] / 40 * 9)
        rgb[top[dry]] += c["straw"] * 0.5 * tn.cut
        stalk(rgb, st, c, PLANTS[tn.turn % 4], 1.0 - 0.9 * st["grow"] / 40, 1.0, 0.5 * tn.cut, 0.0)
    for n, k in enumerate(PLANTS):
        rosette(rgb, st, c, k, 0.78 if k == who else 0.62, 0.0, hush, st["rock"][n])
    if st["height"] > 0.06:
        stalk(rgb, st, c, who, st["height"], 0.0, 0.8 * hush, 0.6 + 0.4 * ear.thump)
