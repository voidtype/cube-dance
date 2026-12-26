"""The moon hauls the sea about. A pearl disc crosses the roof, lit only where the frame cuts it, and a blue
bulge of water below leans after it, always late, with one bright line of foam for its surface. Lea Lea's voice is
the moonlight: it swells the disc's halo, and each syllable drops a glint down to the water, where a ripple runs out
along the foam. When the bottom falls out of the track the tide goes right out, and only the moon is left on the roof.
Then the moon swings to the other side and one tall cyan-white wave stands up the full height of the uprights,
runs both ways round the cube, breaks where its two ends meet, and leaves the water standing high. Every eight bars
it swings again. Later the moon is eclipsed, a thin bright ring. While the sea is calm the whole night brightens
and darkens with the weight under her: each low swell of the bass lights the water and the moon from below.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score, inside

API = 1
SONG = {"title": "Tides", "artist": "Nu:Tone, Lea Lea", "bpm": 170, "seconds": 343}
SWATCHES = {"pearl": "#fff1dc", "halo": "#8f86c8", "deep": "#1a50ff", "foam": "#6fe6e0"}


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
    return {"hero": Hero("voice", 260, 1300), "score": Score(fade=False), "land": Land(1.35, hold=1.2), "at": Place(cube),
            "moon": 0.6, "goal": 0.6, "pace": 0.0, "lean": np.zeros(2), "rush": np.zeros(2),
            "level": -0.75, "wave": 9.0, "way": np.array([1.0, 0.0]), "swung": 0, "ago": 99.0,
            "glints": [], "ripples": [], "clock": 0.0, "eclipse": 0.0,
            "from": 0.0, "power": 1.0, "swell": 0.6}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    if abs(s.span * 172 / 60 - 1) > 0.12:  # the ear alone often hears this one at two thirds or half speed
        s.span = 60 / 172
    beats = f.dt / s.span
    if f.discontinuity:
        st["glints"], st["ripples"], st["wave"] = [], [], 9.0
    st["clock"] += beats
    st["ago"] += beats

    tide = st["land"].follow(f, s)
    came, storm = tide.drop, tide.storm
    gone = tide.hush * float(np.clip((tide.top - 0.06) / 0.10, 0, 1))  # a faint hum going away is no ebb

    # The bass in decibels, from a faint hum (0) to full weight (1)
    weight = float(np.clip(1 + np.log10(max(tide.now, 1e-5) / 0.35) / 1.7, 0, 1))
    st["swell"] += (weight - st["swell"]) * (1 - np.exp(-beats / (0.15 if weight > st["swell"] else 2.0)))
    risen = 1.0 if tide.drops else float(np.clip((st["clock"] - 24) / 48, 0, 1))  # it's a dark night until the moon is up
    glow = 1 - (1 - storm) * max(-0.25, 0.80 - 0.32 * risen - 1.20 * st["swell"])  # only while the sea is calm

    # --- the moon -------------------------------------------------------------------
    st["goal"] += beats * TAU / (64 if storm > 0.4 else 128)
    swing = came or storm > 0.5 and s.ear.beat and st["ago"] > 31 and tide.since > 31
    if swing:
        old = st["moon"]
        st["goal"] = st["moon"] + np.pi  # to the other side
        st["ago"] = 0.0
        st["way"] = -np.array([np.cos(old), np.sin(old)])
        st["wave"], st["power"] = 0.0, 1.0 if came else 0.6
        st["from"] = old / TAU % 1.0  # the wave starts under where the moon was
    st["moon"] += (st["goal"] - st["moon"]) * (1 - np.exp(-beats / 0.45))
    st["wave"] += beats
    mx, mz = np.cos(st["moon"]), np.sin(st["moon"])
    edge = 1 / max(abs(mx), abs(mz))  # it keeps to the roof's four edges
    mx, mz = mx * edge, mz * edge
    st["eclipse"] += ((tide.turn % 3 == 2 and storm > 0.4) - st["eclipse"]) * (1 - np.exp(-beats / 6))

    # --- the water: a heavy sheet on a spring, pulled by the moon but late ---------------
    step = min(beats, 0.2)
    pull = np.array([mx, mz]) * (0.20 + 0.18 * storm)
    st["rush"] += step * (0.55 * (pull - st["lean"]) - 0.35 * st["rush"])
    st["lean"] += step * st["rush"]
    st["lean"] = np.clip(st["lean"], -0.6, 0.6)
    # High after a wave, and right out when the bottom goes: then the floor is dry
    want = -0.70 + 0.62 * storm + 0.12 * st["eclipse"] - 0.75 * gone
    st["level"] += (want - st["level"]) * (1 - np.exp(-beats / (0.5 if gone > 0.5 else 1.2 if storm > 0.5 else 6)))
    toward = g.x * st["lean"][0] + g.z * st["lean"][1]
    top = st["level"] + toward + np.maximum(toward, 0) ** 2 * 0.8
    top = top + 0.035 * np.sin(4 * (g.x + g.z) + st["clock"] * TAU / 8) + 0.05 * s.ear.rumble * storm * np.sin(5 * (g.x - g.z) - st["clock"] * TAU / 4)
    foam = np.full(g.n, 0.65, np.float32)
    # The wave: a wall of water up the full height of the posts, running both ways round until the ends meet
    crest_ = np.zeros(g.n, np.float32)
    if st["wave"] < 15:
        away = np.abs((g.around - st["from"] + 0.5) % 1 - 0.5) * 2  # 0 where it starts, 1 on the far side
        age = st["wave"] - 2.6 * away
        tall = np.clip(0.55 + age / 0.25, 0, 1) * (age > -0.12) * np.exp(-np.maximum(age - 5, 0) / 2.0) * st["power"]
        top = np.maximum(top, -1.05 + 2.25 * tall)
        crest_ = tall
        foam = foam + tall
    # Ripples run round the surface from where the glints went in
    for ripple in st["ripples"]:
        age, where = ripple
        ripple[0] += beats
        away = np.abs((g.around - where + 0.5) % 1 - 0.5)
        ring = inside(np.abs(away - age * 0.10) - 0.025, 0.01) * max(0.0, 1 - age / 4)
        top = top + 0.10 * ring
        foam = foam + ring
    st["ripples"] = [r for r in st["ripples"] if r[0] < 4]
    under = top - g.y
    wet = under > 0
    current = 0.6 + 0.4 * np.sin(9 * g.y + 3 * toward - st["clock"] * TAU / 8)
    rgb += (wet * (0.42 + 0.20 * storm + (0.35 + 0.4 * storm) * np.exp(-under / 0.35)) * current * (1 - 0.9 * gone) * (0.8 + 0.2 * s.ear.thump))[:, None] * c["deep"]
    # the wave itself is cyan, whitest at its lip
    rgb += (wet * crest_ * (0.35 + 0.65 * np.exp(-under / 0.7)))[:, None] * c["foam"]
    rgb += (wet * crest_ * np.exp(-under / 0.30) * 0.7)[:, None] * c["pearl"]
    crest = inside(np.abs(under - 0.06 - 0.05 * storm) - 0.065 - 0.05 * storm, 0.02)
    rgb += (crest * np.minimum(foam, 1) * (0.55 + 0.45 * storm) * (1 - gone))[:, None] * c["foam"]

    # --- the hero: the voice is moonlight -----------------------------------------------
    rgb *= 1 - 0.25 * h.shine
    away = np.sqrt((g.x - mx) ** 2 + (g.z - mz) ** 2 + (1.6 * (g.y - 0.92)) ** 2)
    size = 0.36 + 0.12 * h.level + 0.14 * storm
    disc = inside(away - size, 0.03)
    dark = inside(away - size + 0.17, 0.03) * st["eclipse"]
    halo = np.clip(1 - (away - size) / (0.15 + 0.75 * h.level), 0, 1) ** 2 * (away > size)
    rgb *= 1 - disc[:, None]
    rgb += (disc * (1 - dark) * (0.35 + 0.65 * max(h.level, st["eclipse"])))[:, None] * c["pearl"]
    rgb += (halo * 0.6 * h.level)[:, None] * c["halo"]
    if h.note and len(st["glints"]) < 5 and gone < 0.3:
        turn = np.arctan2(mz, mx) + (h.pitch - 0.5) * 1.4
        corner = int(np.floor(turn / (np.pi / 2))) % 4
        st["glints"].append([0.0, corner, 0.4 + 0.6 * h.level])
    rgb *= glow
    for glint in st["glints"]:
        age, corner, power = glint
        glint[0] += beats
        sea = float(top[(g.quarter == corner) & g.post].mean())
        y = 1.0 - 2.0 * age / 1.6
        d = g.y - y
        post = (g.quarter == corner) & (np.minimum(np.abs(g.x), np.abs(g.z)) > 0.8) & (g.y > sea)
        shape = np.maximum(inside(np.abs(d) - 0.06, 0.02), np.clip(1 - d / 0.55, 0, 1) ** 2 * (d > 0) * 0.55)
        rgb += (post * shape * power)[:, None] * c["pearl"]
        if y < sea:
            glint[0] = 99.0
            st["ripples"] = st["ripples"][-3:] + [[0.0, (corner + 0.5) / 4]]
    st["glints"] = [x for x in st["glints"] if x[0] < 9]
