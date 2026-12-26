"""The horseshoe map. A slab of copper light is stretched, bent into a U and pressed back into the cube, and
every round doubles the layers, copper and black, until it's paper-thin leaf. At the drop it springs
open into huge glowing horseshoes, one on the front and one on the back with its mouth the other way.

The bass is the hero: it draws the metal through the bend, and white heat runs round the shoe from each kick
and off both tips. Snares light the nails, three a side. The shoe rolls to a new side every bar.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Horse Shoes", "artist": "MUST DIE!", "bpm": 128.0, "seconds": 279}
SWATCHES = {"copper": "#ff5a14", "dark": "#8c1c02", "gold": "#ffb347", "hot": "#fff0d8", "patina": "#00b594"}
ROUND = 8.0            # beats to stretch, bend and press once
NAILS = np.array([.62, 1.12, 1.62], np.float32)


class Heft:
    """Hears the song step up to a new weight, and for how long it stays there."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.fast = self.mid = self.slow = self.age = self.big = self.top = 0.0
        self.since, self.hits, self.on = 99.0, 0, False

    def follow(self, f, s):
        beats, w = f.dt / s.span, f.audio.wave
        if f.discontinuity:
            self.clear()
        loud = float(np.sqrt(np.square(np.asarray(w).mean(axis=1)).mean())) if w is not None and len(w) > 32 else f.audio.bass * .3
        self.age += beats
        self.since += beats
        for name, n in (("fast", 1.2), ("mid", 4.0), ("slow", 14.0)):
            now = getattr(self, name)
            setattr(self, name, now + (loud - now) * (1 - np.exp(-beats / min(n, .3 + self.age))))
        step = self.age > 20 and self.since > 28 and self.fast > 1.25 * self.slow and s.drive > .5 and s.ear.beat
        self.hit = bool(s.drop or step)
        if self.hit:
            self.since, self.on, self.top = 0.0, True, self.fast
            self.hits += 1
        self.top = max(self.mid, self.top * np.exp(-beats / 600))
        if self.on and self.since > 12 and self.mid < .74 * self.top:
            self.on = False
        self.big += (self.on - self.big) * (1 - np.exp(-beats / (.12 if self.on else 1.5)))
        return self


def setup(cube):
    g = Place(cube)
    xyz = np.stack((g.x, g.y, g.z), 1).astype(np.float32)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": g, "heft": Heft(), "xyz": xyz,
            "back": g.z < 0, "clock": 0.0, "draw": 0.0, "press": 0.0, "roll": 0.0, "to": 0, "vel": 0.0, "spring": 1.0,
            "waves": [], "nail": 0.0, "bar": 0, "sway": 0.0, "began": 0.0}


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
        st["clock"] += beats * (alive > .2) * (1 if w.big < .5 else 0)
        rounds, part = int(st["clock"] // ROUND) % 5, st["clock"] % ROUND / ROUND
        layers = min(8.0, 2.0 ** rounds) * .5
        long = smooth(part / .4) * (1 - smooth((part - .75) / .25))
        bend = smooth((part - .3) / .3) * (1 - smooth((part - .78) / .22))
        closing = smooth((part - .78) / .22) if rounds < 4 else 0.0
        p = turned(st["xyz"], yaw=.35 * np.sin(6.283 * st["sway"]), roll=.5 * np.sin(6.283 * st["sway"] * 1.5))
        flat = p[:, 1] * (1 - .45 * long)
        u = np.where(p[:, 1] > .1, np.abs(p[:, 0]), np.hypot(p[:, 0], p[:, 1] - .1))
        field = flat * (1 - bend) + (1.8 * (u - 1.0) + .35 * p[:, 1]) * bend
        many = layers * (1 + closing)
        wave = np.abs((field * many + .25 + st["draw"] * .5) % 1.0 - .5) * 2      # 0 in the middle of a layer
        duty = .44 + .08 * st["press"] * s.drive
        sheet = np.clip((duty - wave) * 9 / max(1.0, many * .6), 0, 1)
        skin = np.clip(1 - np.abs(wave - duty + .07) / .10, 0, 1)
        fire = alive * (1 - big) * (.42 + .25 * h.level + .25 * st["press"] * s.drive)
        paint(rgb, sheet * fire, c["copper"])
        paint(rgb, skin * fire * (.35 + .5 * st["press"]), c["gold"])
        seam = np.clip(1 - np.abs(wave - 1) / .10, 0, 1) * st["nail"] * s.drive * alive * (1 - big)
        paint(rgb, seam * .6, c["patina"])                # the snare shows in the black between layers

    # --- the drop: the shoe springs open
    if w.hit:
        st.update(spring=.15, vel=0.0, bar=0, clock=0.0, began=float(ear.beats))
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
        flip = np.where(st["back"], -1.0, 1.0)
        arc = np.abs(np.arctan2(px, -py * flip))          # 0 at the toe of the shoe, about 2.3 at its tips
        tips = 2.30 * np.clip(st["spring"], .1, 1.18)
        shoe = np.clip((tips - arc) * 12, 0, 1)
        if scene == 0:      # solid bars drawn round the bend
            grain = np.clip((.31 - np.abs((arc * 1.6 - st["draw"] * 1.5) % 1.0 - .5)) * 12, 0, 1)
        elif scene == 1:    # leaf: the layers it was folded from
            grain = np.clip((.30 - np.abs((arc * 3.2 - st["draw"] * 2) % 1.0 - .5)) * 8, 0, 1)
        else:               # split in two halves that the bass pulls apart
            split = .25 + .5 * h.level
            grain = np.clip((arc - split) * 12, 0, 1) * np.clip((.36 - np.abs((arc * .8 + st["draw"]) % 1.0 - .5)) * 12, 0, 1)
        body = shoe * alive * big
        paint(rgb, body * grain * (.70 + .30 * h.level), c["copper"])
        paint(rgb, body * (1 - grain) * .28, c["dark"])
        edge = np.clip(1 - np.abs(tips - .14 - arc) / .14, 0, 1)
        paint(rgb, edge * alive * big * (.5 + .5 * st["press"]), c["gold"])
        heat = np.zeros(len(x), np.float32)
        st["waves"] = [v + beats for v in st["waves"] if v < 1.6]
        for v in st["waves"]:
            heat = np.maximum(heat, np.clip(1.4 - np.abs(arc - 2.3 * v) / .20, 0, 1) * min(1.0, 2.2 - v))
        paint(rgb, heat * shoe * alive * big, c["hot"])
        hole = np.clip(1.5 - np.abs(arc[:, None] - NAILS).min(axis=1) / .07, 0, 1) * shoe
        rgb *= (1 - .85 * hole * big)[:, None]
        paint(rgb, hole * st["nail"] * alive * big, c["patina"])
    rgb *= max(s.light, 1.0 if w.since < 4 else 0.0)
