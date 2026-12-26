"""Black turns out to be a crowd. A blot of black ink sits at the foot of each post, nothing but a pale rim. Water climbs
through it as it does through damp paper, and the ink pulls apart into four flat bands, rust, olive, plum and teal, each
stopping at its own height. Every note belongs to one of the four by its pitch, and that band alone soaks bright and wide.
The drop turns the water round: the bands slide back down woven through one another, splash out along the floor and
pack themselves into black, two posts at a time. Later they spread as rings from the corners, run sideways round the cube at four speeds, and race the posts;
the next drop does it all upside down."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mat Zo & Olan - Illusion of Depth - 09 Colours", "artist": "", "bpm": 125.0, "seconds": 346}
SWATCHES = {"rust": "#E04408", "olive": "#8E9A00", "plum": "#A8148E", "teal": "#00AC98", "water": "#CFE6FF",
            "ink": "#160A30"}

INKS = ("rust", "olive", "plum", "teal")
STOP = np.array([0.30, 0.50, 0.70, 0.90])   # how far each ink travels before it gives up
LAPS = np.array([1.0, -2.0, 3.0, -1.0]) / 32  # sideways, laps a beat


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
    tall = np.flatnonzero(at.post | at.corner)              # the four posts, corner pieces and all
    which = at.quarter[tall]
    pair = (at.x[tall] * at.z[tall] > 0).astype(int)        # diagonal pairs take turns
    flat = np.flatnonzero((at.up < 0.13) | (at.up > 0.87))
    x, z = (np.clip(cube.xyz[:, 0] / 1.3, -1, 1) + 1) / 2, (np.clip(cube.xyz[:, 2] / 1.3, -1, 1) + 1) / 2
    lap = np.choose(np.stack((z, 1 - x, 1 - z, x)).argmin(axis=0), (x, 1 + z, 3 - x, 4 - z)) / 4
    rag = (at.lane - 0.5) * 0.05                             # paper never wicks quite evenly
    return {"hero": Hero("lead", 300, 1500), "score": Score(), "turn": Turn(1.35), "at": at, "tall": tall,
            "which": which, "pair": pair, "flat": flat, "roof": at.up[flat] > 0.5, "lap": (lap % 1.0).astype(np.float32), "rag": rag.astype(np.float32), "strand": (at.lane * 7).astype(int),
            "wet": 0.0, "soak": np.zeros(4)}


def smooth(q):
    q = np.clip(q, 0, 1)
    return q * q * (3 - 2 * q)


def bands(rgb, idx, u, places, half, inks, gain, strand, sense=1.0, loop=False):
    """Four flat bands on the lights idx: a hard front, and a tail that thins out behind it. Where two cross
    they don't mix, they weave: every other strip keeps the one underneath."""
    taken = np.zeros(len(idx), bool)
    for i in range(4):
        if gain[i] < 0.01:
            continue
        d = u - places[i]
        if loop:
            d = (d + 0.5) % 1.0 - 0.5
        on = np.flatnonzero(np.abs(d) < half[i])
        on = on[~taken[on] | ((strand[idx[on]] + i) % 2 == 0)]
        taken[on] = True
        rgb[idx[on]] = inks[i] * ((0.62 + 0.38 * sense * d[on] / half[i]) * gain[i])[:, None]


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    tn = st["turn"].follow(f, s)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["wet"] = 0.0
    inks = [c[n] for n in INKS]
    if h.note:
        st["soak"][min(3, int(h.pitch * 4))] = 1.0
    st["soak"] *= np.exp(-beats / 0.9)
    soak = st["soak"]
    storming = tn.storm > 0.3 and tn.drops > 0
    if storming:
        st["wet"] = 0.0
    elif f.energy > 0.03:
        st["wet"] = min(1.0, st["wet"] + beats / 112)
    tall, rag = st["tall"], st["rag"]
    upside = tn.drops > 1 and tn.drops % 2 == 0 and storming
    up = g.up[tall] + rag[tall]
    up = 1 - up if upside else up

    if not storming:
        # --- water climbs, quick at first and then slower and slower, as it does in paper ------------------
        front = 0.95 * np.sqrt(st["wet"] * (1 - 0.12 * st["which"]))
        dry = up > front
        for i in range(4):                                   # each post is a little behind the last one
            half = (0.025 + 0.045 * front) * (1 + 0.55 * soak[i])
            d = up - STOP[i] / 0.95 * front
            on = np.flatnonzero((np.abs(d) < half) & (up > 0.13))
            rgb[tall[on]] = inks[i] * ((0.75 + 0.25 * d[on] / half[on])
                                       * (0.30 + 0.75 * soak[i] + 0.12 * ear.thump) * s.hero_light)[:, None]
        rgb[tall] += c["water"] * ((np.abs(up - front) < 0.012) * (0.55 + 0.3 * ear.air) * s.light)[:, None]
        # damp paper: a breath of light under the water line
        rgb[tall] += c["water"] * (~dry * (up > 0.13) * 0.012)[:, None]
        packed = np.zeros(len(tall))
    else:
        scene = int(tn.since // 32) % 4
        heavy = float(np.clip((tn.wide - 0.15) / 0.08, 0, 1))   # the floor and ceiling only join in at full weight
        gain = (0.80 + 0.25 * ear.thump + 0.45 * soak) * (0.75 + 0.35 * heavy) * s.light
        fat = (0.08 + 0.03 * heavy) * (1 + 0.35 * soak)
        packed = np.zeros(len(tall))
        if scene == 0:
            # --- the water turned round. Down through one another, into black, and out again ----------------
            for pair in (0, 1):
                q = tn.since % 16
                if pair and tn.since > 9.5:                           # both together on the drop, then by turns
                    q = 9.5 + (tn.since - 9.5) * 6.5 / 14.5 if tn.since < 24 else (tn.since - 8) % 16
                lead = np.array([2.4, 1.6, 0.8, 0.0])                 # the furthest starts first and overtakes
                down = smooth((q - lead) / np.array([4.8, 4.4, 4.2, 4.0]))
                again = smooth((q - 9.5) / np.array([3.0, 4.0, 5.0, 6.0]))
                places = STOP * np.where(q < 9.5, 1 - down, again)
                mine = np.flatnonzero(st["pair"] == pair)
                show = up[mine] > 0.12
                bands(rgb, tall[mine[show]], up[mine[show]], places, fat, inks, gain, st["strand"],
                      -1.0 if q < 9.5 else 1.0)
                if heavy > 0.05:                                     # as each lands, it splashes out along the floor
                    flat = st["flat"]
                    near = flat[(st["roof"] == upside) & ((g.x[flat] * g.z[flat] > 0) == pair)]
                    age = (q - lead - np.array([4.0, 3.7, 3.5, 3.3])) / 3.5
                    wet = np.where((age > 0) & (age < 1), 1 - age ** 2, 0.0) * gain * heavy
                    bands(rgb, near, g.arm[near] + rag[near], 0.95 * np.sqrt(np.clip(age, 0, 1)), np.full(4, 0.17),
                          inks, wet, st["strand"])
                packed[mine] = float(np.mean(places < 0.13))
                if q < 6.5:                                          # the last of the water, running out
                    line = 1 - smooth(q / 6.0)
                    rgb[tall[mine]] += c["water"] * ((np.abs(up[mine] - line) < 0.02) * 0.9 * s.light)[:, None]
        elif scene == 1:
            # --- rings: a drop of water in each corner of the paper, floor and ceiling by turns -------------
            flat = st["flat"]
            u = g.arm[flat] + 2 * rag[flat]
            for roof in (False, True):
                q = (tn.since + 8 * roof) % 16
                out = smooth(q / np.array([9.0, 8.0, 7.0, 6.0])) * (1 - smooth((q - 11) / np.array([2.0, 3.0, 4.0, 5.0])))
                mine = np.flatnonzero(st["roof"] == roof)
                bands(rgb, flat[mine], u[mine], STOP * out * 1.05, fat * 1.25, inks, gain * min(1.0, 8 * out[3]),
                      st["strand"])
        elif scene == 2:
            # --- the paper on its side: four inks run round the cube, each lights a post as it goes by -------
            everything = np.arange(f.cube.n)
            places = np.array([0.0, 0.25, 0.5, 0.75]) + LAPS * tn.since
            bands(rgb, everything, st["lap"] + 0.4 * rag, places, 0.05 * (1 + 0.3 * soak), inks, gain, st["strand"],
                  loop=True)
        else:
            # --- the race: all four climb without stopping, every post out of step ------------------------
            runs = np.array([1.0, 1.5, 2.0, 2.5]) / 8
            for post in range(4):
                mine = np.flatnonzero(st["which"] == post)
                places = (np.array([0.1, 0.4, 0.7, 1.0]) + 0.3 * post + runs * tn.since) % 1.2 - 0.1
                bands(rgb, tall[mine], up[mine], places, fat * 0.8, inks, gain, st["strand"])

    # --- the blots: black, so all you see is the rim, which swells when the inks come home -------------------
    size = 0.085 + 0.02 * ear.thump + 0.05 * packed
    rgb[tall[up < size]] = c["ink"] * (0.25 + 0.3 * ear.rumble)
    rim = np.abs(up - size) < 0.013
    rgb[tall[rim]] = c["water"] * (0.35 + 0.35 * ear.thump + 0.5 * packed[rim])[:, None] * s.hero_light
