"""A century plant picks its moment. For ages there is only a low rosette of blue-grey blades in one floor corner; each
note flexes a blade and dew runs down into its heart. Then a thick stalk goes up the post, faster every bar, and stops
just under the ceiling. The drop is the one flowering of its life: yellow candles thrown out along the top rails.
Violet bats come to drink, bulbils rain down the other posts and root as small new rosettes, and the leaves turn to
straw. In the breakdown those three children send up stalks of their own, and the second drop is theirs."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "8314040_Right_Here_Right_Now_Original_Mix", "artist": "", "bpm": 124.71, "seconds": 235}
SWATCHES = {"blade": "#3C7CA8", "thorn": "#D8ECE0", "stalk": "#5FA020", "tip": "#E4FF60", "candle": "#FFB800",
            "hot": "#FFF2A8", "straw": "#A8641C", "bat": "#6A22FF"}

MOTHER, CHILDREN = (5,), (0, 1, 4)      # floor corners. The one above each is two more.


class Turn:
    """Hears the track step up to full weight. This song has no map on the deck, so the ear has to do it."""

    def __init__(self, step=1.4):
        self.step = step
        self.clear()

    def clear(self):
        self.fast = self.slow = self.wide = self.full = 1e-3
        self.since, self.drops, self.heard = 999.0, 0, 0.0
        self.drop = self.heavy = False
        self.storm = 0.0

    def follow(self, f, s):
        beats = f.dt / s.span
        if f.discontinuity:
            self.clear()
        wave = f.audio.wave
        loud = f.audio.bass * 0.3 if wave is None or len(wave) < 16 else \
            float(np.sqrt(np.mean(np.square(np.asarray(wave).mean(axis=1)))))
        self.fast += (loud - self.fast) * (1 - np.exp(-beats / 0.8))
        self.wide += (loud - self.wide) * (1 - np.exp(-beats / 3))
        self.slow += (loud - self.slow) * (1 - np.exp(-beats / np.clip(self.heard, 1, 13)))
        self.full = max(self.wide, self.full * np.exp(-beats / 4000))
        self.heard = self.heard + beats if loud > 0.004 else 0.0
        self.since = min(999.0, self.since + beats)
        up = self.heard > 24 and self.fast > self.step * self.slow and self.fast > 0.86 * self.full and s.ear.rumble > 0.45
        self.drop = bool(self.since > 40 and f.audio.beat < 0.5 and up)
        if self.drop:
            self.since, self.heavy = 0.0, True
            self.drops += 1
        elif self.since > 12:
            self.heavy = self.drops > 0 and self.wide > (0.60 if self.heavy else 0.78) * self.full
        self.storm += (self.heavy - self.storm) * (1 - np.exp(-beats / (0.3 if self.heavy else 3)))
        return self


def setup(cube):
    at = Place(cube)
    corner = np.asarray(cube.corner_xyz)
    column = {k: np.flatnonzero(np.hypot(*(cube.xyz[:, (0, 2)] - corner[k][[0, 2]]).T) < 0.42) for k in range(8)}
    column = {k: v[(at.post | at.corner)[v]] for k, v in column.items()}
    blades = {}
    for k in MOTHER + CHILDREN:
        idx = np.flatnonzero((at.gaps[:, k] < 0.62) & (at.up < 0.6))
        # every strip is one blade, with its own length. Those up the post are the short upright ones.
        size = (0.20 + 0.36 * at.lane[idx]) * np.where(at.up[idx] > 0.16, 0.72, 1.0)
        blades[k] = idx, at.gaps[idx, k], size, (at.lane[idx] * 5).astype(int)
    top = np.flatnonzero(at.up > 0.87)
    reach = {name: np.min([np.abs(cube.xyz[top, 0] - corner[k + 2][0]) + np.abs(cube.xyz[top, 2] - corner[k + 2][2])
                           for k in who], axis=0) / 2.6 for name, who in (("mother", MOTHER), ("children", CHILDREN))}
    return {"hero": Hero("lead", 300, 1500), "score": Score(), "turn": Turn(1.25), "at": at, "column": column,
            "blades": blades, "top": top, "reach": reach, "flex": np.zeros(5), "next": 0, "dew": [], "grow": 0.0,
            "height": 0.0, "bulbs": [], "pups": 0.0, "age": 0.0, "glow": 0.0, "sap": [], "bat": 0.0}


def rosette(rgb, st, c, k, size, straw, light):
    """Blades from a floor corner: dark at the heart, a pale thorn at each point."""
    idx, d, long, which = st["blades"][k]
    long = long * size * (1 + 0.22 * st["flex"][which])
    on = d < long
    at = d[on] / long[on]
    hue = c["blade"] + (c["straw"] - c["blade"]) * straw
    w = (0.20 + 0.55 * at + 0.5 * st["flex"][which[on]]) * light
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
    turn = tn.drops if flowering else tn.drops + 1
    who, others = (MOTHER, CHILDREN) if turn % 2 else (CHILDREN, MOTHER)
    name = "mother" if turn % 2 else "children"
    if tn.drop:
        st["grow"], st["bulbs"], st["glow"], st["pups"], st["age"] = 0.0, [], 1.0, 0.0, 0.0

    # --- slow things ------------------------------------------------------------------------------
    if h.note:
        st["next"] = (st["next"] + 2) % 5
        st["flex"][st["next"]] = 1.0
    st["flex"] *= np.exp(-beats / 0.9)
    st["glow"] = max(st["glow"] * np.exp(-beats / 0.8), 0.8 if h.note else 0.0)
    if ear.beat:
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
        rise = 0.93 * min(1.0, st["grow"] / 104) ** 2.2       # nothing, nothing, then all at once
        st["height"] = rise + 0.012 * np.sin(st["grow"] * np.pi) * (rise > 0.9)
    scene = int(tn.since // 32) % 3 if flowering else -1
    light = s.light * (0.85 + 0.25 * ear.thump)

    if flowering:
        # --- the one flowering ----------------------------------------------------------------------
        for k in others:                                       # last time's plants, or the seedlings
            small = st["pups"] if tn.drops % 2 else 0.45
            if small > 0.05:
                rosette(rgb, st, c, k, small, 0.0 if tn.drops % 2 else 1.0, light * 0.8)
        for k in who:
            rosette(rgb, st, c, k, 1.0, st["age"], light)
            stalk(rgb, st, c, k, 1.02, 0.7 * st["age"], light, 0.0)
        top, d = st["top"], st["reach"][name]
        far = 2.05 if name == "mother" else 1.05
        thrown = far * min(1.0, tn.since / 3) ** 0.6
        per = 4.5 if name == "mother" else 6.0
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
        rgb[top] = out * s.light
        if scene == 2 or tn.since > 64 and scene == 0:         # bulbils: a rain of new plants
            if ear.beat:
                st["bulbs"].append([0.0, len(st["bulbs"]) + int(ear.beats)])
            st["pups"] = min(0.62, st["pups"] + beats / 50)
        for bulb in st["bulbs"]:
            bulb[0] += beats * 0.30
            idx = st["column"][others[bulb[1] % len(others)]]
            y = 1 - bulb[0] ** 2 * 0.9
            strand = (g.lane[idx] * 3).astype(int) == bulb[1] % 3
            for lag, much in ((0.0, 1.0), (0.10, 0.45)):
                rgb[idx] += c["tip"] * (((np.abs(g.up[idx] - y - lag) < 0.035) & (strand | (lag == 0))) * much * light)[:, None]
        st["bulbs"] = [b for b in st["bulbs"] if b[0] < 1.05][-6:]
        return

    # --- waiting. The hero is all there is ------------------------------------------------------------
    hush = s.hero_light * (0.45 + 0.65 * h.shine + 0.2 * ear.thump)
    if tn.drops:                                               # the old plant, standing dead
        fade = 0.55 * np.exp(-st["grow"] / 60)
        for k in others:
            rosette(rgb, st, c, k, 0.9, 1.0, 0.10 + 0.4 * fade)
            stalk(rgb, st, c, k, 1.0 - 0.8 * min(1.0, st["grow"] / 90) ** 2, 1.0, 0.12 + 0.6 * fade, 0.0)
        if st["grow"] < 40:                                    # dry candles going out one by one
            top, d = st["top"], st["reach"]["children" if name == "mother" else "mother"]
            dry = ((d * 4.5 + 0.2) % 1.0 > 0.3) & ((d * 4.5 + 0.2).astype(int) * 4 % 9 > st["grow"] / 40 * 9)
            rgb[top[dry]] += c["straw"] * 0.5
    size = min(1.0, 0.6 + st["grow"] / 60) if tn.drops else 1.0
    for k in who:
        rosette(rgb, st, c, k, size, 0.0, hush)
        if st["height"] > 0.06:
            stalk(rgb, st, c, k, st["height"], 0.0, 0.5 + 0.5 * hush, 0.8 + 0.4 * ear.thump)
