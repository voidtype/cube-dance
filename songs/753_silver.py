"""A figure skater alone on black ice at night. One fine silver line is scored round the floor of the cube, winding
from rail to rail as the blade changes edge, sometimes leaning up a post and falling back. Every note of the tune is a
push. The line never quite fades, so the ice remembers. Under it, on the top of the frame, a dim teal reflection
follows late. As the song goes on the turns tighten, until the skater is spinning on one spot.

The drop is one slow jump: the line is gone for a beat, then the landing makes a perfect ring of frost, a whole hard
square of floor with crystals climbing from it. After that the ring is a tilted hoop, turning like a dropped coin
round the skater. The second time there are two skaters, mirrored, and two hoops that cross.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, slab, turned

API = 1
SONG = {"title": "Silver", "artist": "Bonobo", "bpm": 111.01, "seconds": 393}
SWATCHES = {"silver": "#d3dbe6", "steel": "#6f8296", "deep": "#00707a", "frost": "#a9f3ee", "spark": "#fff4e0"}
KNOBS = {"glide": Knob(1.0, 0.3, 2.0), "memory": Knob(1.0, 0.2, 2.0)}
PADS = {"jump": Pad("fire", "frost"), "spin": Pad("hold", "silver")}


class Skater:
    """A blade on the frame's edges that leaves one line, wound round the truss from rail to rail."""

    def __init__(self, cube, start, on):
        self.cube, self.rng, self.a, self.b = cube, cube.rng, start, on
        self.t, self.v, self.turn, self.gone = 0.0, 0.3, 0.0, 0.0
        self.ways = {}
        for a in range(8):
            for bit in (4, 2, 1):
                idx, along = cube.route(a, a ^ bit)
                axis = (4, 2, 1).index(bit)
                side = [j for j in range(3) if j != axis]
                p = cube.xyz[idx][:, side]
                self.ways[a, a ^ bit] = idx, along, np.arctan2(*(p - np.sign(p) * 1.17).T)
        self.at = np.array(cube.corner_xyz[start], float)

    def score(self, ice, t0, t1):
        idx, along, angle = self.ways[self.a, self.b]
        i, j = np.searchsorted(along, (t0 - 0.012, t1 + 0.004))
        here = idx[i:j][np.cos(angle[i:j] - 1.5 * np.pi * along[i:j] - self.turn) > 0.5]
        ice[here] = 1.0

    def back(self):
        self.a, self.b, self.t = self.b, self.a, 1 - self.t
        self.turn += 2.4
        self.gone = 0.0

    def glide(self, far, ice, lean):
        self.gone += far
        go = min(self.t + far, 2.0)
        self.score(ice, self.t, min(go, 1.0))
        if go >= 1:
            was, self.a = self.a, self.b
            turns = [self.a ^ bit for bit in (4, 2, 1) if self.a ^ bit != was]
            up = [b for b in turns if (b ^ self.a) == 2]
            flat = [b for b in turns if (b ^ self.a) != 2]
            high = self.a & 2
            if up and self.rng.random() < (0.85 if high else lean):
                self.b = up[0]
            else:
                self.b = flat[int(self.rng.integers(len(flat)))]
            go -= 1
            self.score(ice, 0.0, go)
        self.t = go
        ca, cb = self.cube.corner_xyz[self.a], self.cube.corner_xyz[self.b]
        self.at = ca + (cb - ca) * self.t


def setup(cube):
    at = Place(cube)
    flip = np.zeros(cube.n, int)  # the light that is this one's reflection, floor to ceiling
    where = np.round(cube.xyz * [1, -1, 1] * 12).astype(int) @ np.array([1, 100, 10000])
    names, order = np.unique(np.round(cube.xyz * 12).astype(int) @ np.array([1, 100, 10000]), return_index=True)
    found = np.clip(np.searchsorted(names, where), 0, len(names) - 1)
    flip[:] = np.where(names[found] == where, order[found], -1)
    return {"hero": Hero("lead", 380, 1400), "score": Score(), "at": at, "skaters": [Skater(cube, 1, 5), Skater(cube, 4, 0)],
            "fresh": np.zeros(cube.n, np.float32), "line": np.zeros(cube.n, np.float32), "ghost": np.zeros(cube.n, np.float32),
            "flip": np.maximum(flip, 0), "has": flip >= 0, "floor": at.up < 0.16, "edge": (at.up < 0.16) & ~at.post,
            "tall": 0.10 + 0.62 * at.lane**1.6, "landed": 99.0, "roll": 0.0, "tilt": 0.0, "push": 0.0, "hit": 0.0, "spray": 0.0}


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    beats = 0.0 if f.freeze else f.dt / s.span
    fresh, line, ghost = st["fresh"], st["line"], st["ghost"]
    if f.discontinuity:
        fresh[:] = line[:] = ghost[:] = 0
        st["landed"] = 99.0
    party = s.drops > 0 and s.storm > 0.5
    pair = party and s.drops > 1
    tight = 0.0 if party else min(1.0, s.opened / 260) if not s.drops else min(1.0, s.since / 330)
    tight = max(tight, np.clip(1.15 - s.togo / 32, 0, 1), float(f.pad["spin"].held))

    # --- the skaters: pushed on by every note
    st["push"] = max(st["push"] * np.exp(-beats / 0.8), float(h.note))
    st["hit"] = max(st["hit"] * np.exp(-beats / 0.5), float(s.ear.snap))
    st["spray"] = max(st["spray"] * np.exp(-beats / 0.35), float(h.note or s.ear.snap and s.drive > 0.5))
    fresh *= np.exp(-beats / 2.4)
    line *= np.exp(-beats / ((9 if party else 15) * f.knob["memory"]))
    if s.togo > 0.9:  # in the air there's no line
        for k, one in enumerate(st["skaters"][: 1 + pair]):
            speed = (0.24 + 0.55 * st["push"] + 0.22 * s.drive + 0.35 * party) * f.knob["glide"] * (1 - 0.35 * tight)
            one.v += (speed - one.v) * (1 - np.exp(-beats / 0.4))
            if h.note and tight > 0.15 and one.gone > 1.7 * (1 - tight) + 0.22:
                one.back()
            one.glide(max(0.0, one.v * beats), fresh, 0.18 + 0.4 * (f.energy > 0.5) + 0.2 * party)
        np.maximum(line, fresh, out=line)
    else:
        line *= np.exp(-beats / 0.25)

    # The old line: thin, steady, breathing with the tune
    old = line * (1 - 0.5 * fresh)
    rgb += c["steel"] * (old * ((0.42 if party else 0.52) + 0.35 * h.level))[:, None]
    # and its reflection in the top of the frame, late and dim
    ghost += (fresh[st["flip"]] * st["has"] - ghost) * (1 - np.exp(-beats / 1.8))
    rgb += c["deep"] * (ghost * 1.2 * (1 - 0.6 * party))[:, None]

    # --- after the drop: the ring as a hoop, tipping round like a coin
    st["roll"] += beats * TAU / (16 if s.scene % 2 else 32)
    if party or s.drops and s.storm > 0.05:
        lean = 0.42 + 0.30 * np.sin(s.since * TAU / 64)
        wide = 0.075 + 0.055 * s.ear.thump + 0.06 * st["hit"]
        known = min(1.0, max(0.0, (s.since - 3) / 3)) * s.storm
        for k in range(1 + pair):
            d = slab(turned(f.cube.xyz, st["roll"] * (1 - 2 * k), lean * (1 + 0.5 * k)), wide)
            hoop = np.clip(0.5 - d * 30, 0, 1)
            tone = c["frost"] if k == 0 else c["silver"]
            rgb += tone * (hoop * known * (0.80 + 0.5 * st["hit"] + 0.25 * s.ear.rumble))[:, None]

    # --- the landing: every light of the floor square at once, and crystals climbing out of it
    if s.drop or f.pad["jump"].pressed:
        st["landed"] = 0.0
        line[:] = 0
        for one, (a, b) in zip(st["skaters"], ((1, 5), (4, 0))):
            one.a, one.b, one.t = a, b, 0.0
    st["landed"] += beats
    age = st["landed"]
    if age < 14:
        left = np.exp(-max(0.0, age - 2) / 3.2)
        climb = st["tall"] * (1 - np.exp(-age / 1.3))
        crystal = np.clip((climb - g.up) * 30, 0, 1) * ~st["floor"] * (0.35 + 0.65 * (g.grain > 0.45))
        tip = np.clip(1 - np.abs(g.up - climb) * 22, 0, 1) * ~st["floor"]
        rgb += c["frost"] * ((st["edge"] * (0.75 + 0.5 * np.exp(-age / 0.7)) + 0.5 * crystal + 0.8 * tip) * left)[:, None]

    rgb *= (1 - 0.3 * h.shine) * s.light

    # --- the blade, and the ice it throws up
    up = np.clip(1 - s.togo, 0, 1) if s.togo < 1 else 0.0
    rgb *= (1 - 0.8 * np.minimum(1, fresh))[:, None]
    rgb += c["silver"] * (fresh * (1.0 + 0.6 * h.level) * s.hero_light)[:, None]
    for one in st["skaters"][: 1 + pair]:
        spot = (one.at + np.array([0, 2.2 * up, 0])).astype(np.float32)
        away = f.cube.xyz - spot
        gap = np.sqrt(np.einsum("ij,ij->i", away, away))
        blade = np.clip((0.32 * f.size - gap) * 14, 0, 1)
        spray = (gap < 0.25 + 0.5 * (1 - st["spray"])) * (g.grain > 0.86) * st["spray"]
        rgb += c["spark"] * ((blade * (0.9 + 0.5 * st["push"]) + 0.9 * spray) * max(s.hero_light, 0.8 * (up > 0)))[:, None]
    f.light("jump", c["frost"], 0.3 + 0.7 * tight)
