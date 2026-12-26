"""One peg on a washing line. A pale blue sheet hangs from the top edge facing the crowd, folds running down
it in the wind, and a small warm orange peg holds it. The voice lives in the peg: each note makes it glow and
sends a warm shiver along the line and down the posts. At the drop a gust tears the sheet up off the front
and right over the roof, and it swings back, still held. From then on kick and snare throw it about: over the
roof and slapping back, two sheets clapping together from the sides, creases fanning round the peg, and the
sheet wrung into a rope. The peg never lets go.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Holding On", "artist": "Technimatic/Matt Wilson", "bpm": 175.0, "seconds": 296}
SWATCHES = {"sheet": "#86c4ff", "shade": "#1238c8", "hem": "#f2f8ff", "peg": "#ff7a14"}
PEG = 0.32


class Weight:
    """Notices when the full weight of the tune arrives, even with no deck to say so."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.fast = self.slow = self.mid = self.top = self.heavy = self.age = 0.0
        self.since, self.jumps, self.landed, self.land = 99.0, 0, False, False

    def follow(self, f, s):
        if f.discontinuity:
            self.reset()
        dt, wave, loud = f.dt, f.audio.wave, f.audio.bass * 0.3
        if wave is not None and len(wave) >= 32:
            total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
            n = len(total) // 16
            loud = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
        self.age += dt
        self.since += dt / s.span
        for name, slow in (("fast", 0.2), ("slow", min(5.0, 0.3 + self.age)), ("mid", 1.5)):
            now = getattr(self, name)
            setattr(self, name, now + (loud - now) * (1 - np.exp(-dt / slow)))
        self.top = max(self.mid, self.top * np.exp(-dt / 300), 1e-3)
        hit = (self.fast > 1.5 * self.slow and self.fast > (0.75 if self.jumps else 1.25) * self.top and self.since > 24 and self.age > 6
               and (s.ear.kick or s.ear.beat) and not (f.track and f.track.phrase))  # the deck knows better
        self.land = bool(hit or s.drop and self.since > 16)
        if self.land:
            self.jumps += hit
            self.landed, self.since = True, 0.0
            if hit:
                self.slow = self.fast
        self.landed = self.landed or s.opened > 280  # mixed in late: play on at full
        goal = s.drive * (1.0 if self.jumps or self.landed else 0.4)
        goal = max(goal, 0.8) if self.since < 8 else goal
        self.heavy = goal if self.land else self.heavy + (goal - self.heavy) * (1 - np.exp(-dt / 0.6))
        return self


def put(rgb, colour, amount):
    on = np.flatnonzero(amount)
    rgb[on] += np.multiply.outer(amount[on].astype(np.float32), colour)


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    front, back = z > 0.8, z < -0.8
    roof = (y > 0.8) & ~front & ~back
    # One long strip: up the front (-2 to 0), over the roof (0 to 2), down the back (2 to 4)
    strip = np.where(front, y - 1, np.where(roof, 1 - z, np.where(back, 3 - y, 9.0)))
    away = np.hypot(x - PEG, y - 1)
    return {"hero": Hero("voice", 330, 1000), "score": Score(), "weight": Weight(), "at": g, "strip": strip, "front": front,
            "away": away, "fan": np.arctan2(x - PEG, 1.05 - y) / np.pi, "deep": np.where(front, 1.0, np.where(back, 0.45, 0.65)),
            "line": g.edge == 10, "wire": np.abs(x - PEG) + (1 - y), "end": -1.3, "speed": 0.0, "wind": 0.0, "gust": 0.0,
            "slap": 0.0, "shivers": [], "sides": np.array([0.6, 0.6]), "glow": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    w = st["weight"].follow(f, s)
    ear, step, big = s.ear, f.dt / s.span, float(np.clip(w.heavy, 0, 1))
    x, y, strip, deep = g.x, g.y, st["strip"], st["deep"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["shivers"], st["end"] = [], -1.3
    full = big > 0.45
    scene = int(w.since // 32) % 4 if w.landed and w.since < 900 else 0
    if w.jumps > 1:
        scene = (0, 2, 3, 1)[scene]
    if ear.kick or ear.beat and ear.thump < 0.2:
        st["gust"] = 1.0
    if ear.snap:
        st["slap"] = 1.0
    st["gust"] *= np.exp(-step / 0.4)
    st["slap"] *= np.exp(-step / 0.45)
    st["wind"] += step * (0.10 + (0.15 + 0.8 * st["gust"]) * big + 0.12 * ear.rumble)
    wind = st["wind"]

    def cloth(cover, folds, power):
        """Pale folds with blue shade between them, hard-sided."""
        lit = np.abs(folds % 1 - 0.5) < 0.24
        put(rgb, c["sheet"], cover * lit * power)
        put(rgb, c["shade"], cover * ~lit * (0.55 * power))

    power = (0.30 + 0.38 * big + 0.35 * st["gust"] * big + 0.5 * np.exp(-w.since / 1.5)) * alive * deep
    folds = strip * 1.3 + wind + 0.22 * np.sin(2.6 * x + 2 * np.pi * wind)
    if not full or scene == 0:
        if w.since < 4:  # the gust: up off the front, over, and back
            t = w.since
            if w.land:
                st["end"] = -2.05
            goal = -2.05 if t < 0.8 else -2 + 5.5 * (t - 0.8) / 1.2 if t < 2 else 3.5 - 5.5 * (t - 2) / 1.0 if t < 3 else -2.05
            st["end"] += (goal - st["end"]) * (1 - np.exp(-step / 0.08))
        else:
            if full:  # thrown over on two beats, slapped back on the other two
                goal = 2.6 if ear.beats % 4 == 3 else -2.05
                st["end"] += (goal - st["end"]) * (1 - np.exp(-step / 0.22))
            else:
                goal = -0.85 - 0.45 * np.sin(2 * np.pi * wind) - 0.2 * ear.rumble
                st["end"] += (goal - st["end"]) * (1 - np.exp(-step / 1.0))
        end = st["end"]
        cover = (strip <= 0) & (strip >= end) if end < 0 else (strip >= 0) & (strip <= end)
        cloth(cover, folds, power)
        put(rgb, c["hem"], (np.abs(strip - end) < 0.08 + 0.05 * big) * ((0.6 + 0.6 * big) * alive * deep))
        if full:  # what the wind does to the bare posts meanwhile
            streak = st["front"] & ~cover & (np.abs((1.1 * y - 1.7 * wind + 0.31 * np.sign(x)) % 1 - 0.5) < 0.2)
            put(rgb, c["sheet"], streak * (0.6 + 0.6 * st["slap"]))
    elif scene == 1:  # two sheets blown in from the sides, one on the kick and one on the snare
        for k, (hit, way) in enumerate(((st["gust"], 1), (st["slap"], -1))):
            st["sides"][k] += (0.35 + 1.0 * hit - st["sides"][k]) * (1 - np.exp(-step / 0.12))
            inward = 1 + way * x
            cover = inward < st["sides"][k]
            cloth(cover & (g.z > -0.8), inward * 1.8 - wind + 0.5 * y, power * (0.75 + 0.6 * hit))
            put(rgb, c["hem"], (np.abs(inward - st["sides"][k]) < 0.09) * (0.5 + 0.7 * hit) * deep)
    elif scene == 2:  # creases fanning round the peg, the hem breathing in and out
        size = 1.35 + 1.1 * st["gust"]
        cover = (st["away"] < size) & (g.z > -0.8)
        cloth(cover, 3.0 * st["fan"] + 1.2 * wind + 0.25 * st["away"], power)
        put(rgb, c["hem"], (np.abs(st["away"] - size) < 0.10) * (0.5 + 0.7 * st["slap"]) * deep)
    else:  # wrung into a rope: one slanted band after another, all the way round the front
        twist = 0.55 * (x + y) + 0.35 * g.z - 1.4 * wind
        cloth(np.abs(twist % 1 - 0.5) < 0.24 + 0.10 * st["slap"], twist * 2, power * 1.1)
        put(rgb, c["hem"], (np.abs(twist % 1 - 0.5) < 0.05) * st["slap"] * deep)

    # --- the washing line, and the peg that holds it all
    put(rgb, c["hem"], st["line"] * 0.10 * alive)
    rgb *= s.light
    if h.note:
        st["shivers"] = st["shivers"][-3:] + [[0.0, 0.5 + 0.5 * h.level]]
    warm = np.zeros(g.n, np.float32)
    for one in st["shivers"]:
        one[0] += step
        warm += (np.abs(st["wire"] - 2.2 * one[0]) < 0.11) * st["front"] * (one[1] * np.exp(-one[0] / 1.0))
    st["shivers"] = [v for v in st["shivers"] if v[0] < 2]
    st["glow"] += (h.level * h.shine - st["glow"]) * (1 - np.exp(-step / 0.3))
    grip = 0.11 + 0.09 * st["glow"] + 0.10 * np.exp(-w.since / 1.5)
    peg = (np.abs(x - PEG) < grip) & (y > 0.7) & st["front"]
    show = np.minimum(warm * 0.9 + peg, 1)
    rgb *= (1 - 0.92 * show)[:, None]
    put(rgb, c["peg"], show * (0.75 + 0.45 * st["glow"]) * max(alive, 0.25) * s.hero_light)
    put(rgb, c["hem"], peg * (0.45 * st["glow"] * s.hero_light))
