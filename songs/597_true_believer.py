"""A tent revival after dark. Bare canvas ribs glow parchment from below and breathe with the chords, and
one candle-gold dot sits on a back post. It never moves and never goes out: every note only sends a thin
ring of its light out over the cloth. When the weight lands the canvas goes white for a moment and is
torn off sideways in ragged deep teal sheets, but the dot is still there in its own pocket of still air,
and small flames in the far corners start to answer it. After the calm the wind is back and so is she,
and this time the flames that answer stay lit, one more every eight bars."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU, turned

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "True Believer", "artist": "Technimatic", "bpm": 174, "seconds": 275}
SWATCHES = {"parchment": "#ffb878", "candle": "#ff9a14", "teal": "#005058", "pale": "#a8fff0", "wick": "#fff0c8"}
KNOBS = {"wind": Knob(1.0, 0.2, 2.0), "candle": Knob(1.0, 0.5, 1.6)}
PADS = {"tear": Pad("fire", "teal")}
DOT = np.array([1.17, 0.22, -1.17], np.float32)


class Weight:
    """The sub comes and goes all at once in this song. ``land`` is True on the hit that brings it back."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.full, self.quick, self.slow = 0.40, 0.0, 0.0
        self.heavy = self.land = False
        self.light_for, self.near = 9.0, 9.0

    def hear(self, f, ear, beats):
        a, dt = f.audio, f.dt
        low = 0.3 * a.bass
        if a.wave is not None and len(a.wave) >= 32:
            total = np.cumsum(np.mean(a.wave, axis=1, dtype=np.float64))
            n = len(total) // 16
            low = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
        self.quick += (low - self.quick) * (1 - np.exp(-dt / 0.03))
        self.slow += (low - self.slow) * (1 - np.exp(-dt / 0.35))
        self.full = max(0.40, self.slow, self.full * np.exp(-dt / 300))
        self.land = False
        self.near = 0.0 if ear.beat or ear.kick else self.near + beats
        if not self.heavy:
            self.light_for += beats
            if self.quick > 0.75 * self.full and self.near < 0.4 and self.light_for > 7 or self.slow > 0.72 * self.full:
                self.land = self.light_for > 7
                self.heavy, self.light_for = True, 0.0
                self.slow = max(self.slow, 0.7 * self.full)
        elif self.slow < 0.35 * self.full:
            self.heavy, self.light_for = False, 0.0
        return self


def setup(cube):
    at = Place(cube)
    rank = np.zeros(cube.n, int)
    for post in range(4):
        mine = at.post & (at.quarter == post)
        for r, run in enumerate(np.unique(at.run[mine])):
            rank[mine & (at.run == run)] = r
    rib = at.post & (rank % 3 == 1)
    top = ~at.post & (at.y > 0.6)
    # Where the lines from the peak of the tent cross the top of the frame
    seam = top & (np.abs((at.around * 16) % 1.0 - 0.5) < 0.09)
    gap = np.sqrt(np.square(cube.xyz - DOT).sum(axis=1)).astype(np.float32)
    # The far corners, nearest first, where the others light theirs
    others = np.array([[1.17, -1.24, 1.17], [-1.17, 1.2, -1.17], [-1.17, -1.24, 1.17], [1.17, 1.2, 1.17],
                       [-1.17, -1.24, -1.17], [-1.17, 1.2, 1.17]], np.float32)
    flames = np.sqrt(np.square(cube.xyz[:, None] - others[None]).sum(axis=2)).astype(np.float32)
    downwind = (0.82 * at.x - 0.57 * at.z).astype(np.float32)
    band = np.clip((at.up * 5 + 0.55 * at.x + 0.35 * at.z) + 1, 0, 6.99).astype(int)
    torn = (0.10 * cube.rng.random(len(cube.runs))[at.run]).astype(np.float32)
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "weight": Weight(), "at": at, "rib": rib, "seam": seam,
            "gap": gap, "flames": flames, "q": downwind, "band": band, "torn": torn,
            "lag": cube.rng.random(7).astype(np.float32), "pace": (0.7 + 0.6 * cube.rng.random(7)).astype(np.float32),
            "rings": [], "lit": np.zeros(6, np.float32), "next": 0, "blow": 0.0, "breath": 0.0, "gale": 0.0,
            "since": 99.0, "lands": 0, "flicker": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["weight"].clear()
        st["rings"].clear()
        st["lit"][:] = 0
        st.update(gale=0.0, since=99.0, lands=0)
    w = st["weight"].hear(f, ear, beats)
    alive = min(1.0, 14 * f.energy)
    st["since"] += beats
    if w.land or f.pad["tear"].pressed:
        st.update(since=0.0, gale=1.0)
        st["lands"] += 1
        st["lit"][:] = 0
    st["gale"] += (float(w.heavy) - st["gale"]) * (1 - np.exp(-beats / (0.3 if w.heavy else 2.5)))
    gale, since, up, q = st["gale"], st["since"], g.up, st["q"]
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["blow"] += way * beats * f.knob["wind"] * (0.10 + 0.09 * gale * (1 + 1.6 * ear.thump) + 0.25 * ear.lift)
    blow = st["blow"]

    # --- the tent ------------------------------------------------------------------
    swell = max(h.level, 0.8 * ear.voice)
    st["breath"] += (swell - st["breath"]) * (1 - np.exp(-beats / 1.5))
    calm = 1 - gale
    if calm > 0.02:
        reach = 0.22 + 0.55 * st["breath"] + 0.07 * np.sin(TAU * (0.6 * blow + 0.25 * g.quarter))
        glow = np.clip((reach - up) * 14, 0, 1) * (1 - 0.72 * np.clip(up / np.maximum(reach, 0.05), 0, 1))
        rgb += c["parchment"] * (st["rib"] * glow * calm * alive * 0.95)[:, None]
        # cloth between the ribs: a billow going round under the roof
        billow = np.clip(np.sin(TAU * (g.around * 2 - blow)) * 3 - 1.2 + 1.2 * ear.lift, 0, 1)
        rgb += c["parchment"] * (st["seam"] * billow * calm * alive * (0.25 + 0.6 * st["breath"]))[:, None]
        # a storm getting up behind it: cold light at the hems
        cold = np.clip(np.sin(TAU * (q * 0.8 - 3 * blow)) * 4 - 2.6, 0, 1) * (g.y < -0.8) * ~g.post
        rgb += c["teal"] * (cold * calm * ear.lift * 0.9)[:, None]

    # --- the wind takes it ---------------------------------------------------------
    if gale > 0.02:
        act = int(since // 32) % 3 if since < 900 else 0
        act = (act + st["lands"] - 1) % 3
        if act == 0:  # ragged sheets, each at its own height and speed
            b = st["band"]
            u = (q * 0.42 - blow * 1.5 * st["pace"][b] + st["lag"][b]) % 1.0
            wide = 0.36 + st["torn"]
            sheet = (u < wide) & (b % 3 != 2)
            hem = np.clip(1 - np.abs(u - wide + 0.03) / 0.03, 0, 1) * (b % 3 != 2)
            body = 0.55 + 0.45 * np.sin(TAU * (u * 3 + 0.6 * up)) ** 2
        elif act == 1:  # what's left hangs from the roof and flaps
            wave = np.sin(TAU * (q * 0.55 - blow * 2.0)) + 0.5 * np.sin(TAU * (q * 1.3 - blow * 3.1 + 0.3))
            long = 0.14 + 0.24 * (wave + 1.3) * (0.7 + 0.4 * ear.thump) + st["torn"]
            sheet = up > 1 - long
            hem = np.clip(1 - np.abs(up - 1 + long) / 0.035, 0, 1)
            body = 0.45 + 0.55 * np.sin(TAU * (q * 1.5 - blow * 2.0)) ** 2
        else:  # whole panels tumble away downwind
            far = np.full(f.cube.n, 9.0, np.float32)
            turned_all = turned(f.cube.xyz, blow * 3, blow * 4, 0.5)
            for k in range(3):
                go = (blow * 0.75 + k / 3) % 1.0
                centre = np.array([0.82, 0, -0.57]) * (4.4 * go - 2.2) + np.array([0.57, 0, 0.82]) * (0.9 * (k - 1))
                centre[1] = 0.8 * np.sin(TAU * (go + k * 0.37))
                middle = turned(centre[None], blow * 3, blow * 4, 0.5)
                flat = np.abs(turned_all - middle) - np.array([1.15, 0.20, 0.85], np.float32)
                far = np.minimum(far, np.maximum(np.maximum(flat[:, 0], flat[:, 1]), flat[:, 2]))
            sheet = far < 0
            hem = np.clip(1 - np.abs(far) / 0.05, 0, 1)
            body = 0.8
        tear = np.ones(f.cube.n, np.float32)
        if since < 4:  # first it's all canvas, lit from inside, and then the rip crosses it
            front = -1.5 + since * 0.95 + 0.25 * np.sin(9 * up) * min(1, since)
            tear = np.clip((front - q) * 12, 0, 1)
            cloth = (1 - tear) * (g.post | st["seam"] | (g.lane < 0.3))
            lip = np.clip(1 - np.abs(front - q) / 0.10, 0, 1)
            rgb += c["parchment"] * (cloth * (0.85 - 0.15 * since))[:, None]
            rgb += c["pale"] * lip[:, None]
        rgb += c["teal"] * (sheet * body * tear * gale * (0.8 + 0.5 * ear.thump))[:, None]
        rgb += c["pale"] * (hem * tear * gale * (0.45 + 0.45 * ear.crack))[:, None]
    rgb *= s.light

    # --- the ones who answer -------------------------------------------------------
    stay = min(6, int(since // 32) + 1) if st["lands"] >= 2 and w.heavy and since < 900 else 0
    if ear.snap and gale > 0.5 and since > 3:
        st["lit"][st["next"]] = 1.0
        st["next"] = (st["next"] + 1) % 6
    st["lit"] *= np.exp(-beats / 1.6)
    burn = np.maximum(st["lit"], 0.55 * (np.arange(6) < stay))
    st["flicker"] += beats
    if burn.max() > 0.03:
        size = 0.13 + 0.13 * burn
        near = np.clip(2.0 - 2.0 * st["flames"] / size, 0, 1) * np.minimum(1, 1.4 * burn)
        near = near.max(axis=1)[:, None]
        rgb *= 1 - near
        rgb += c["candle"] * near

    # --- the believer --------------------------------------------------------------
    gap = st["gap"]
    if h.note and (not st["rings"] or st["rings"][-1][0] > 0.9):
        st["rings"] = st["rings"][-3:] + [[0.0]]
    halo = np.zeros(f.cube.n, np.float32)
    for ring in st["rings"]:
        ring[0] += beats
        r = 0.2 + 0.62 * ring[0]
        halo += np.clip(1.4 - np.abs(gap - r) / 0.035, 0, 1) * np.exp(-ring[0] / 2.4)
    rgb += c["candle"] * (halo * alive * s.hero_light * (0.9 - 0.45 * gale))[:, None]
    st["rings"] = [r for r in st["rings"] if r[0] < 6]
    tongue = 1 + 0.35 * h.level + 0.05 * np.sin(5.1 * st["flicker"])
    size = 0.31 * f.knob["candle"] * tongue
    still = np.clip((gap - 0.44) / 0.05, 0, 1)
    rgb *= still[:, None]  # no wind near it
    dot = np.clip((size - gap) / 0.02, 0, 1)
    core = np.clip((0.62 * size - gap) / 0.03, 0, 1)
    rgb += c["candle"] * (dot * (1 - core))[:, None] + c["wick"] * core[:, None]
    f.light("tear", c["candle"], 0.4 + 0.6 * h.level)
