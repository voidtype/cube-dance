"""Black turns out to be a crowd. A blot of black ink sits at the foot of each post, nothing but a pale rim. Water
climbs through it as it does through damp paper, and the ink pulls apart into four flat bands, rust, olive, plum and
teal, each stopping at its own height. Every note belongs to one of the four by its pitch, and that band alone soaks
bright and wide. Before the drop the bass runs dry and the ink is sucked down to nothing. On the hit it bursts out
of the tops of the posts along the beams, spatters the floor and drains back, then slides down woven through itself
and packs into black, two posts at a time. Later they spread as rings from the corners, run sideways round the cube
at four speeds, and race the posts; every later drop is one single ink tipped over the top edge and poured down the
posts to the floor, and then all of it upside down."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mat Zo & Olan - Illusion of Depth - 09 Colours", "artist": "", "bpm": 125.0, "seconds": 346}
SWATCHES = {"rust": "#FF5410", "olive": "#D6DC00", "plum": "#A8148E", "teal": "#00AC98", "water": "#CFE6FF",
            "ink": "#160A30"}

INKS = ("rust", "olive", "plum", "teal")
STOP = np.array([0.30, 0.50, 0.70, 0.90])   # how far each ink travels before it gives up
LIFT = np.array([0.62, 0.58, 0.44, 0.44])   # the low bands need more light to stay clean
LAPS = np.array([1.0, -2.0, 3.0, -1.0]) / 32  # sideways, laps a beat


class Turn:
    """Hears the bass run dry and flood back. This song has no map on the deck, so the ear has to do it."""

    def __init__(self):
        self.count, self.fed, self.sub = 0, 0.0, 1e-4       # these outlive a jump: it's still the same song
        self.clear()

    def clear(self):
        self.fast = self.slow = self.wide = self.full = 1e-3
        self.since, self.drops, self.heard = 999.0, 0, 0.0
        self.low = self.dry = self.thirst = self.pull = self.storm = 0.0
        self.drop = self.heavy = False

    def follow(self, f, s):
        beats = f.dt / s.span
        if f.discontinuity:
            self.clear()
        wave = f.audio.wave
        loud = low = f.audio.bass * 0.3
        if wave is not None and len(wave) >= 96:
            mono = np.asarray(wave, np.float64).mean(axis=1)
            total = np.cumsum(mono)
            loud = float(np.sqrt(np.mean(np.square(mono))))
            low = float(np.sqrt(np.mean(np.square((total[24:] - total[:-24]) / 24))))
        self.fast += (loud - self.fast) * (1 - np.exp(-beats / 0.5))
        self.wide += (loud - self.wide) * (1 - np.exp(-beats / 3))
        self.slow += (loud - self.slow) * (1 - np.exp(-beats / 13))
        self.full = max(self.wide, self.full * np.exp(-beats / 4000))
        self.low += (low - self.low) * (1 - np.exp(-beats / 0.4))
        self.sub = max(self.sub * np.exp(-beats / 2000), self.sub + max(0.0, self.low - self.sub) * (1 - np.exp(-beats / 4)))
        self.heard = self.heard + beats if loud > 0.004 else 0.0
        self.since = min(999.0, self.since + beats)
        gone = self.low < 0.35 * self.sub
        self.fed = min(99.0, self.fed + beats * (self.low > 0.6 * self.sub))
        self.dry = min(8.0, self.dry + beats) if gone else max(0.0, self.dry - beats / 2)
        self.thirst = self.thirst + beats if gone and loud > 0.004 else max(0.0, min(self.thirst, 8.0) - 2 * beats)
        first = self.low > 2 * self.sub and self.heard > 40     # the first bass of all is only the song starting
        self.drop = bool(self.heard > 24 and self.dry > 1 and self.since > 24 and not first
                         and self.low > 0.75 * self.sub and self.fast > 1.22 * self.slow)
        if self.drop:
            self.since, self.heavy, self.dry, self.thirst = 0.0, True, 0.0, 0.0
            self.drops += 1
            self.count += 1
        elif self.since > 12:
            self.heavy = self.drops > 0 and self.wide > (0.60 if self.heavy else 0.78) * self.full
        self.storm += (self.heavy - self.storm) * (1 - np.exp(-beats / (0.3 if self.heavy else 3)))
        if self.drop:
            self.storm = 1.0
        # the bass has gone: the ink is sucked back down, and creeps out again if nothing comes of it
        want = np.clip((self.thirst - 1) / 5, 0, 1) * np.clip((40 - self.thirst) / 16, 0, 1) * (self.fed > 24)
        self.pull += (want - self.pull) * (1 - np.exp(-beats / 0.3))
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
    return {"hero": Hero("lead", 300, 1500), "score": Score(), "turn": Turn(), "at": at, "tall": tall,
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


def hit(f, rgb, tn, soak, light):
    """The first two bars. Once, all four inks burst out of the tops of the posts along the beams and splash over the
    floor, then drain back into the feet. After that it's a single ink, tipped over the top edge and poured down."""
    st, g, q = f.state, f.state["at"], tn.since
    tall, flat, roof, rag = st["tall"], st["flat"], st["roof"], st["rag"]
    inks = [f.colour[n] for n in INKS]
    arm, up = np.clip(g.arm[flat], 0, 1.05) + rag[flat], g.up[tall] + rag[tall]
    level = (1.15 - 0.25 * smooth(q / 3) + 0.25 * f.state["score"].ear.thump) * light
    strand = st["strand"]
    if tn.count < 2:
        out = 0.55 + 0.50 * (1 - np.exp(-q / 0.18))              # already half way along on the first frame
        back = smooth((q - 1.5) / 5.5)
        edge = out * (1 - back)
        ink = (np.clip(arm / max(edge, 0.05), 0, 0.999) * 4).astype(int)
        for i in range(4):                                       # flat bands along the beams, rust at the front
            here = (ink == 3 - i) & (arm < edge)
            top = np.flatnonzero(here & roof)
            rgb[flat[top]] = inks[i] * level * (1 + 0.4 * soak[i])
            low = np.flatnonzero(here & ~roof & ((strand[flat] + (arm * 9).astype(int)) % 3 > 0))
            rgb[flat[low]] = inks[i] * level                     # the floor is spattered, not painted
        rgb[flat] += f.colour["water"] * ((np.abs(arm - edge) < 0.035) * (0.9 * level * (1 - back)))[:, None]
        surface = 1.02 - 0.9 * smooth((q - 2.0) / 6.0)           # the posts empty behind it, from the top
        k = np.clip((up / max(surface, 0.1)) * 4, 0, 3.99).astype(int)
        for i in range(4):
            on = np.flatnonzero((k == i) & (up < surface) & (up > 0.12) & (up < 0.88) & (up / max(surface, 0.1) * 4 % 1 > 0.12))
            rgb[tall[on]] = inks[i] * level * (0.55 + 0.45 * soak[i])
    else:
        one = inks[(2, 3, 0, 1)[tn.count % 4]]
        full = 0.6 + 0.45 * (1 - np.exp(-q / 0.15))
        gone = smooth((q - 3.0) / 3.0)
        on = np.flatnonzero(roof & (arm < full) & (arm > 1.1 * gone - 0.02))
        rgb[flat[on]] = one * level
        fall = 0.86 - 0.86 * np.clip(q / 3.2, 0, 1) ** 1.5       # down the posts, faster as it goes
        lag = 0.16 * ((strand[tall] % 3) - 1) * np.clip(q, 0, 1) * (q < 3.2)
        empty = 1.02 - 0.95 * smooth((q - 3.4) / 4.4)
        on = np.flatnonzero((up > fall + lag) & (up < empty))
        rgb[tall[on]] = one * level * 0.9
        rgb[tall] += f.colour["water"] * ((np.abs(up - fall - lag) < 0.03) * (q < 3.3) * level)[:, None]
        if q > 3.0:                                              # and out over the floor
            wide = 1.05 * (1 - np.exp(-(q - 3.0) / 0.35)) * (1 - smooth((q - 5.5) / 2.5))
            on = np.flatnonzero(~roof & (arm < wide))
            rgb[flat[on]] = one * level
            rgb[flat] += f.colour["water"] * ((~roof & (np.abs(arm - wide) < 0.035)) * level)[:, None]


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
    upside = tn.count > 1 and storming
    up = g.up[tall] + rag[tall]
    up = 1 - up if upside else up

    if not storming:
        # --- water climbs, quick at first and then slower and slower, as it does in paper ------------------
        left = 1 - smooth(tn.pull)
        front = 0.95 * np.sqrt(st["wet"] * (1 - 0.12 * st["which"])) * left
        dry = up > front
        for i in range(4):                                   # each post is a little behind the last one
            half = (0.025 + 0.045 * front) * (1 + 0.55 * soak[i])
            d = up - STOP[i] / 0.95 * front
            on = np.flatnonzero((np.abs(d) < half) & (up > 0.13))
            rgb[tall[on]] = inks[i] * ((0.75 + 0.25 * d[on] / half[on])
                                       * (LIFT[i] + 0.55 * soak[i] + 0.12 * ear.thump) * s.hero_light)[:, None]
        rgb[tall] += c["water"] * ((np.abs(up - front) < 0.012) * (0.55 + 0.3 * ear.air) * s.light)[:, None]
        # damp paper: a breath of light under the water line
        rgb[tall] += c["water"] * (~dry * (up > 0.13) * 0.012)[:, None]
        packed = np.full(len(tall), 1 - left)
    else:
        scene = int(tn.since // 32) % 4
        heavy = 1.0 if tn.since < 12 else float(np.clip((tn.wide - 0.15) / 0.08, 0, 1))   # the floor and ceiling only join in at full weight
        gain = (0.80 + 0.25 * ear.thump + 0.45 * soak) * (0.75 + 0.35 * heavy) * s.light
        fat = (0.08 + 0.03 * heavy) * (1 + 0.35 * soak)
        packed = np.zeros(len(tall))
        if tn.since < 8:
            hit(f, rgb, tn, soak, max(s.light, float(tn.since < 1)))
        elif scene == 0:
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
