"""The horseshoe map. A slab of copper light is stretched, bent into a U and pressed back into the cube, and
every round the copper gets thinner, until it's a few long lines of leaf. As the riser tops out they go dark. On the
first bass note one huge white-hot horseshoe snaps open across the front, solid, with black all round it.

The bass is the hero: it draws the metal through the bend, and white heat runs round the shoe from each kick
and off both tips. Snares light the fat green nails, three a side. Later a thin shoe
answers on the back, and the bass pulls the big one apart in the middle. The shoe rolls to a new side every bar.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Horse Shoes", "artist": "MUST DIE!", "bpm": 128.0, "seconds": 279}
SWATCHES = {"copper": "#ff5a14", "dark": "#8c1c02", "gold": "#ffb347", "hot": "#fff0d8", "patina": "#00e08a"}
ROUND = 8.0            # beats to stretch, bend and press once


class Heft:
    """How much of the sound is deep bass. That tells a drop from a verse at once, however loud either is."""

    def __init__(self):
        self.big = 0.0
        self.hits = 0
        self.clear()

    def clear(self):
        self.low = self.all = self.slow_low = self.slow_all = 0.0
        self.since, self.on, self.hit = 99.0, False, False

    def follow(self, f, s):
        beats, w = f.dt / s.span, f.audio.wave
        if f.discontinuity:
            self.clear()
        self.since += beats
        low = every = 0.0
        if w is not None and len(w) > 64:
            mono = np.asarray(w).mean(axis=1)
            total = np.cumsum(mono, dtype=np.float64)
            n = len(mono) * 30 // 192                     # about 7 ms, which leaves only the bottom end
            low = float(np.square((total[n:] - total[:-n]) / n).mean())
            every = float(np.square(mono).mean())
        quick, slow = 1 - np.exp(-beats / .3), 1 - np.exp(-beats / 3.0)
        self.low += (low - self.low) * quick
        self.all += (every - self.all) * quick
        self.slow_low += (low - self.slow_low) * slow
        self.slow_all += (every - self.slow_all) * slow
        was = self.on
        if self.all > 1e-5 and self.low > .16 * self.all:
            self.on = True
        elif self.slow_low < .09 * self.slow_all or self.slow_all < 1e-5:
            self.on = False
        self.hit = self.on and not was and self.since > 8
        if self.hit:
            self.since = 0.0
            self.hits += 1
        self.big += (self.on - self.big) * (1 - np.exp(-beats / (.10 if self.on else 1.5)))
        return self


def setup(cube):
    g = Place(cube)
    xyz = np.stack((g.x, g.y, g.z), 1).astype(np.float32)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": g, "heft": Heft(), "xyz": xyz,
            "back": g.z < 0, "clock": 0.0, "draw": 0.0, "press": 0.0, "roll": 0.0, "to": 0, "vel": 0.0, "spring": 1.0,
            "waves": [], "nail": 0.0, "bar": 0, "sway": 0.0, "began": 0.0, "strain": 0.0,
            "front": g.z > 0.68, "near": np.where(g.z > 0.68, 1.0, 0.45).astype(np.float32)}


def paint(rgb, light, tone):
    on = np.flatnonzero(light > 0.004)
    rgb[on] += light[on, None] * tone


def smooth(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, w = s.ear, st["heft"].follow(f, s)
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st.update(clock=0.0, waves=[], bar=0)
    st["press"] = 1.0 if ear.kick else st["press"] * np.exp(-beats / .55)
    st["nail"] = 1.0 if ear.snap else st["nail"] * np.exp(-beats / .7)
    st["draw"] += way * beats * (.10 + .55 * h.level * alive)
    st["sway"] += way * beats / 32
    big = w.big

    # --- folding: one round is stretch, bend, press, and then there are twice as many layers
    if big < .98:
        st["clock"] += beats * (alive > .2) * (big < .5)
        rounds, part = int(st["clock"] // ROUND) % 5, st["clock"] % ROUND / ROUND
        layers = min(1.5, 2.0 ** rounds) * .5
        long = smooth(part / .4) * (1 - smooth((part - .75) / .25))
        bend = smooth((part - .3) / .3) * (1 - smooth((part - .78) / .22))
        closing = smooth((part - .78) / .22) if rounds < 4 else 0.0
        calm = max(.12, 1 - .4 * rounds)                  # the thinner the leaf, the straighter it lies
        p = turned(st["xyz"], yaw=.35 * calm * np.sin(6.283 * st["sway"]), roll=.5 * calm * np.sin(6.283 * st["sway"] * 1.5))
        flat = p[:, 1] * (1 - .45 * long)
        u = np.where(p[:, 1] > .1, np.abs(p[:, 0]), np.hypot(p[:, 0], p[:, 1] - .1))
        field = flat * (1 - bend) + (1.8 * (u - 1.0) + .35 * p[:, 1]) * bend
        many = layers * (1 + closing * (rounds < 1))
        wave = np.abs((field * many + .25 + st["draw"] * .5) % 1.0 - .5) * 2      # 0 in the middle of a layer
        duty = .25 - .035 * rounds + .09 * st["press"] * s.drive
        sheet = np.clip((duty - wave) * 9 / max(1.0, many * .6), 0, 1)
        skin = np.clip(1 - np.abs(wave - duty + .05) / .08, 0, 1)
        # The riser climbs into the middle of the sound with no bass under it. When it's at its tightest, black
        st["strain"] += (ear.voice - st["strain"]) * (1 - np.exp(-beats / 2))
        shut = 1 - min(1.0, max(0.0, (st["strain"] - .50) / .08))
        fire = alive * (1 - big) * (.55 + .25 * h.level + .25 * st["press"] * s.drive) * shut * st["near"]
        paint(rgb, sheet * fire, c["copper"])
        paint(rgb, skin * fire * (.35 + .5 * st["press"]), c["gold"])
        seam = np.clip(1 - np.abs(wave - 1) / .10, 0, 1) * st["nail"] * s.drive * alive * (1 - big) * shut
        paint(rgb, seam * .6, c["patina"])                # the snare shows in the black between layers

    # --- the drop: the shoe springs open
    if w.hit:
        st.update(spring=.45, vel=0.0, roll=0.0, to=0, bar=0, clock=0.0, began=float(ear.beats))
        st["waves"] = [0.0]
    if big > .02:
        st["vel"] += (30 * (1 - st["spring"]) - 3.2 * st["vel"]) * beats
        st["spring"] += st["vel"] * beats
        if ear.beat:
            st["bar"] += 1
            st["waves"] = st["waves"][-3:] + [0.0]
            if st["bar"] % 4 == 0:                        # over it goes, and the metal rings
                st["to"] += -1 if f.reverse else 1
                st["vel"] -= 1.6
        st["roll"] += (st["to"] * np.pi / 2 - st["roll"]) * (1 - np.exp(-beats / .35))
        scene = (st["bar"] // 32 + w.hits) % 3
        a = st["roll"]
        x, y = st["xyz"][:, 0], st["xyz"][:, 1]
        px, py = np.cos(a) * x + np.sin(a) * y, -np.sin(a) * x + np.cos(a) * y
        arc = np.abs(np.arctan2(px, -py))                 # 0 at the toe of the shoe, about 2.3 at its tips
        tips = 2.30 * np.clip(st["spring"], .1, 1.18)
        shoe = np.clip((tips - arc) * 12, 0, 1) * st["front"]
        if scene == 2 and w.since > 8:                    # split in two halves that the bass pulls apart
            shoe *= np.clip((arc - .10 - .55 * h.level) * 12, 0, 1)
        elif scene == 1 and w.since > 8:                  # a thin one answers on the back, mouth the other way
            other = np.abs(np.arctan2(px, py))
            thin = (other < tips) & st["back"] & ((other * 1.6 - st["draw"] * 1.5) % 1.0 < .40)
            paint(rgb, thin * (alive * big * .45), c["copper"])
        strike = max(0.0, 1 - w.since / 3)                # white-hot when it opens, then it cools to copper
        paint(rgb, shoe * (alive * big * (.62 + .38 * h.level) * (1 - .8 * strike)), c["copper"])
        paint(rgb, shoe * (alive * big * strike), c["hot"])
        edge = np.clip(1 - np.abs(tips - .14 - arc) / .14, 0, 1) * shoe
        paint(rgb, edge * (alive * big * (.5 + .5 * st["press"])), c["gold"])
        heat = np.zeros(len(x), np.float32)
        st["waves"] = [v + beats for v in st["waves"] if v < 1.6]
        for v in st["waves"]:
            heat = np.maximum(heat, np.clip(1.4 - np.abs(arc - 2.3 * v) / .20, 0, 1) * min(1.0, 2.2 - v))
        paint(rgb, heat * shoe * alive * big, c["hot"])
        if st["nail"] > .08:
            hole = (np.abs((arc - .30) % .62 - .31) < .13) & (arc > .30) & (arc < 2.16) & (shoe > .5)
            rgb[hole] *= 1 - st["nail"] * big
            paint(rgb, hole * (min(1.0, 1.5 * st["nail"]) * alive * big), c["patina"])
    rgb *= max(s.light, 1.0 if w.since < 4 else 0.0)
