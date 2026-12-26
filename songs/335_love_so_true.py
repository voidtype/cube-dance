"""Two seahorses, one coral and one jade, hang on the front posts and bob out of step, tails trailing along
the floor. Every eight bars the tails reach further towards each other. At the drop they hook together in a
corner of the front and the pair spins round that knot as one two-coloured spiral: hard coral and jade bands
wind out along every edge, shoved on by each kick, with a pale crest on the snare. The knot then moves to
another corner, or they let go and swim nose to tail round the square, or rear up in turn on kick and snare.
The voice sends pearls up the posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Love So True - VIP Version", "artist": "Break", "bpm": 174.0, "seconds": 295}
SWATCHES = {"coral": "#ff3220", "jade": "#00d47a", "pearl": "#ffeede", "deep": "#06405c"}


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
               and (s.ear.kick or s.ear.beat) and (s.drops or not (f.track and f.track.phrase)))
        self.land = bool(hit or s.drop and self.since > 16)
        if self.land:
            self.jumps += hit
            self.landed, self.since = True, 0.0
            if hit:
                self.slow = self.fast
        self.landed = self.landed or s.opened > 280  # mixed in late: play on at full
        goal = s.drive * (1.0 if self.jumps else 0.75 if self.landed else 0.4)
        goal = max(goal, 0.8) if self.since < 8 else goal
        self.heavy = goal if self.land else self.heavy + (goal - self.heavy) * (1 - np.exp(-dt / 0.6))
        return self


def put(rgb, colour, amount):
    on = np.flatnonzero(amount)
    rgb[on] += np.multiply.outer(amount[on].astype(np.float32), colour)


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    lap = np.select([y <= -np.abs(x), x >= np.abs(y), y >= np.abs(x)],
                    [(x + 1) / 2, 1 + (y + 1) / 2, 2 + (1 - x) / 2], 3 + (1 - y) / 2)
    side = np.abs(z) < 0.8
    knots = []
    for sx, sy in ((-1, -1), (1, 1), (1, -1), (-1, 1)):  # the four front corners
        u, v = np.abs(x - sx), np.abs(y - sy)
        r = np.sqrt(u * u + v * v + 0.8 * np.square(z - 1))
        knots.append((r, 0.42 * r + 0.8 * np.arctan2(v, u + 1e-4) / np.pi))
    return {"hero": Hero("voice", 400, 1400), "score": Score(), "weight": Weight(), "at": g, "lap": lap, "knots": knots,
            "post": np.isin(g.edge, (0, 2, 4, 6)), "floor": np.isin(g.edge, (1, 8)), "roof": np.isin(g.edge, (5, 10)),
            "deep": np.where(side, 0.6, np.where(z > 0, 1.0, 0.35)), "wide": np.where(side, 0.7, np.where(z > 0, 1.0, 0.4)),
            "plates": np.abs((y * 7) % 1 - 0.5) < 0.34, "time": 0.0, "spin": 0.0, "shove": 0.0, "crest": 0.0,
            "reach": 0.25, "rear": np.zeros(2), "pearls": [], "way": 1.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    w = st["weight"].follow(f, s)
    ear, step, big = s.ear, f.dt / s.span, float(np.clip(w.heavy, 0, 1))
    x, y, deep = g.x, g.y, st["deep"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["pearls"], st["reach"] = [], 0.25
    st["time"] += step
    now = st["time"]
    if ear.kick or ear.beat and ear.thump < 0.2:
        st["shove"], st["rear"][0] = 1.0, 1.0
    if ear.snap:
        st["crest"], st["rear"][1] = 1.0, 1.0
    st["shove"] *= np.exp(-step / 0.3)
    st["crest"] *= np.exp(-step / 0.45)
    st["rear"] *= np.exp(-step / 0.7)
    st["spin"] += step * (0.16 + 0.55 * st["shove"]) * (0.4 + 0.6 * big)
    # tails creep together through a phrase, and let go again once they've been hooked
    st["reach"] += step * (0.010 if big < 0.3 else 0.0)
    if w.land:
        st["reach"] = 0.25
        st["crest"] = 1.0
    st["reach"] = min(0.92, st["reach"])
    scene = int(w.since // 32) % 4 if w.landed and w.since < 900 else 1
    if big < 0.45:
        scene = -1
    colours = (c["coral"], c["jade"])

    if scene in (0, 2):  # hooked, spinning round the knot
        r, phase = st["knots"][(scene // 2 + 2 * (w.jumps > 1) + int(w.since // 128)) % 4]
        q = (phase - st["spin"] * (1 if scene == 0 else -1)) % 1.0
        fat = (0.23 + 0.12 * ear.rumble) * st["wide"]
        for k, colour in enumerate(colours):
            into = (q - 0.5 * k) % 1.0
            band = into < fat
            put(rgb, colour, band * ((0.55 + 0.45 * st["shove"]) * big * deep))
            put(rgb, c["pearl"], (into > fat - 0.06) * band * (st["crest"] * 0.9 * big * deep))
        tied = r < 0.34 + 0.16 * st["shove"]  # the hook itself
        put(rgb, c["pearl"], tied * (0.5 + 0.6 * st["shove"]) * big)
        for sweep in (3.2 * w.since,) if w.since < 1.5 else ():  # the snap of the two tails
            put(rgb, c["pearl"], (np.abs(r - sweep) < 0.28) * 1.2)
    elif scene == 1:  # nose to tail round the square, each kick a stroke
        for k, colour in enumerate(colours):
            behind = (2 * st["spin"] + 2 * k - st["lap"]) % 4
            body = behind < 1.25
            scale = np.abs((behind * 5) % 1 - 0.5) < 0.37 - 0.12 * behind
            put(rgb, colour, body * scale * ((0.7 + 0.4 * st["shove"]) * big * deep))
            put(rgb, c["pearl"], (behind < 0.16) * (0.8 + 0.4 * st["crest"]) * big * deep)
            flick = (np.abs(behind - 1.25 - 0.55 * (1 - st["crest"])) < 0.10) * st["crest"]
            put(rgb, colour, flick * 1.1 * big * deep)
    else:  # on the posts: bobbing in the quiet, rearing up under the drums
        up = scene == 3
        for k, colour in enumerate(colours):
            mine = (x < 0) if k == 0 else (x > 0)
            rear = st["rear"][k] if up else 0.0
            head = (-0.05 + 1.0 * rear) if up else 0.42 + 0.34 * np.sin(2 * np.pi * now / 8 + 2.2 * k)
            head += 0.10 * st["shove"] * (1 - big)
            down = head - y
            on = st["post"] & mine
            glow = (0.45 + 0.35 * h.shine + 0.5 * rear) * alive * deep
            put(rgb, colour, on * (down > 0) * (st["plates"] | (down > 1.2)) * glow)
            put(rgb, c["pearl"], on * (np.abs(down + 0.07) < 0.12) * (0.55 + 0.5 * rear) * alive * deep)
            # the tail: along the floor, curling at its tip
            tail = (0.35 + 0.65 * st["crest" if k else "shove"]) if up else st["reach"] + 0.05 * np.sin(np.pi * now / 4 + k)
            inward = 1 - np.abs(x)
            put(rgb, colour, st["floor"] * mine * (inward < tail) * glow * 1.1)
            put(rgb, c["pearl"], st["floor"] * mine * (np.abs(inward - tail) < 0.05) * alive * 0.6 * deep)
            if up:  # each throws its colour across the top as it rears
                put(rgb, colour, st["roof"] * mine * (inward < rear * 1.05) * 0.9 * deep)

    # the voice: pearls rising up the posts, right over everything
    rgb *= s.light
    if h.note and len(st["pearls"]) < 3 and (not st["pearls"] or st["pearls"][-1][0] > 0.2):
        st["pearls"].append([0.0, 0.6 + 0.4 * h.level])
    show = np.zeros(g.n, np.float32)
    for one in st["pearls"]:
        one[0] += step / 2.4
        show += st["post"] * (np.abs(y + 1 - 2.2 * one[0]) < 0.10) * one[1]
    st["pearls"] = [v for v in st["pearls"] if v[0] < 1]
    seen = np.minimum(show, 1) * s.hero_light
    rgb *= (1 - 0.8 * seen)[:, None]
    put(rgb, c["pearl"], seen * deep * (1.1 - 0.3 * big))
