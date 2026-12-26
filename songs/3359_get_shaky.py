"""The cafe table with one short leg. The top square is a thin mint table on four mint legs, and one never quite
reaches the floor. Every kick rocks it to another corner, the lifted legs leave the ground, and a clutter of
cream and raspberry cups slides round the top to whichever side is low. Then somebody pushes a folded
beer mat under the bad leg and all is well for eight bars. At the top of the riser it all goes black for a beat. The drop kicks the mat away and saws the legs to
different lengths: the table gallops on the spot and the cups fly up the posts, white-hot, and never touch it again.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Get Shaky - Radio Edit", "artist": "Ian Carey Project", "bpm": 128.0, "seconds": 204}
SWATCHES = {"mint": "#3dffb0", "cream": "#ffe9c4", "berry": "#ff1660", "mat": "#ffa21a", "floor": "#6a1038", "hot": "#fff8ec"}
# Posts: front left, front right, back right, back left
FEET = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]], np.float32)
LOW = (0, 1, 0, 2, 1, 0, 1, 3)            # which corner it rocks onto next, mostly the front ones
CUPS = 7


class Heft:
    """How much of the sound is deep bass. That tells a drop from a verse at once, however loud either is."""

    def __init__(self):
        self.big = 0.0
        self.hits = 0
        self.clear()

    def clear(self):
        self.low = self.all = self.slow_low = self.slow_all = 0.0
        self.since, self.on, self.hit = 99.0, False, False

    def land(self):
        """Something else heard it first."""
        self.on, self.hit, self.since, self.big = True, True, 0.0, 1.0
        self.hits += 1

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
        if self.all > 1e-5 and self.low > .16 * self.all or s.drop:
            self.on = True
        elif self.since > 16 and self.slow_low < .09 * self.slow_all or self.slow_all < 1e-5:
            self.on = False
        self.hit = self.on and not was and self.since > 16
        if self.hit:
            self.since = 0.0
            self.hits += 1
        self.big += (self.on - self.big) * (1 - np.exp(-beats / (.10 if self.on else 1.5)))
        return self


def setup(cube):
    g = Place(cube)
    post = (np.abs(g.x) > .72) & (np.abs(g.z) > .72)
    leg = np.square(np.stack((g.x, g.z), 1)[:, None] - FEET[None]).sum(2).argmin(1)
    lap = np.arctan2(g.x, g.z)                       # 0 in the middle of the front
    gaps = np.stack([np.abs(g.x - a) + np.abs(g.z - b) for a, b in FEET], 1).astype(np.float32)
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": g, "heft": Heft(), "post": post, "leg": leg,
            "lap": lap.astype(np.float32), "gaps": gaps, "top": g.y > .72, "low": g.y < -.72,
            "tilt": np.zeros(2), "speed": np.zeros(2), "want": np.zeros(2), "rock": 0, "count": 0,
            "cup": np.linspace(-.9, .9, CUPS), "slide": np.zeros(CUPS), "own": np.linspace(-.62, .62, CUPS),
            "roof": np.flatnonzero(g.y > .72), "waves": [], "stab": 0.0, "mat": 0.0, "kicked": 9.0, "hop": 0, "crack": 0.0,
            "fizz": 0.0, "taut": 0.0, "dark": 0.0, "front": g.z > .72, "posts": np.flatnonzero(post)}


def paint(rgb, light, tone):
    on = np.flatnonzero(light > 0.004)
    rgb[on] += light[on, None] * tone


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, w = s.ear, st["heft"].follow(f, s)
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    # A riser is all fizz and no weight. When it's been taut a beat and a half, black. When the weight is back, go
    weight = ear._loud / ear._full if ear._full > 1e-3 else 0.0
    st["fizz"] += (ear.air - st["fizz"]) * (1 - np.exp(-beats / 2))
    if weight > .62 and st["taut"] > .8:
        if w.since > 16:
            w.land()
        st["taut"] = st["dark"] = 0.0
    st["taut"] = st["taut"] + beats if st["fizz"] > .66 and weight < .62 else max(0.0, st["taut"] - 2 * beats)
    st["dark"] += ((st["taut"] > 1.6) - st["dark"]) * (1 - np.exp(-beats / .12))
    big, y = w.big, g.y
    if f.discontinuity:
        st.update(count=0, waves=[], mat=0.0, fizz=0.0, taut=0.0, dark=0.0)
    if w.hit:
        st["kicked"], st["count"] = 0.0, 0
    st["kicked"] += beats
    st["stab"] += (h.level - st["stab"]) * (1 - np.exp(-beats / (.08 if h.level > st["stab"] else .5)))
    st["crack"] = 1.0 if ear.snap else st["crack"] * np.exp(-beats / .5)

    # Eight good bars in every thirty-two
    fixed = big < .5 and st["count"] % 128 >= 84 and st["count"] % 128 < 116
    st["mat"] += (fixed - st["mat"]) * (1 - np.exp(-beats / .5))
    if ear.beat:
        st["count"] += 1
        st["hop"] += 1
        if fixed:
            st["want"] = np.zeros(2)
        else:
            st["rock"] += 1
            corner = LOW[st["rock"] % len(LOW)]
            st["want"] = -FEET[corner] * (.24 + .10 * s.drive)      # that corner goes down
            st["waves"] = st["waves"][-3:] + [[0.0, corner]]
    # A stiff table on a loose leg: it overshoots, then settles
    pull = min(beats, .12)
    st["speed"] += (55 * (st["want"] - st["tilt"]) - 9 * st["speed"]) * pull
    st["tilt"] += st["speed"] * pull
    high = FEET @ st["tilt"]                          # how high each corner of the table is
    lift = np.clip(high - high.min(), 0, 1.3)

    # The gallop: each leg its own length, each landing a quarter of a beat after the last
    phase = (float(f.audio.beat) + np.array([0, .5, .25, .75])) % 1.0
    sawn = np.array([.55, 1.15, .85, .35]) if w.hits % 2 else np.array([1.1, .45, .4, .95])
    if st["hop"] // 32 % 2:
        sawn = sawn[[1, 0, 3, 2]]
    foot = lift * (1 - big) + big * (.10 + sawn * np.sin(np.pi * phase) ** .8)
    foot[1] += .16 * (1 - big) * (1 - st["mat"])       # the short one
    tip = -1.03 + foot[st["leg"]]

    # Legs, with a bright shoe on the end of each
    leg = np.clip((y - tip) * 18, 0, 1) * st["post"] * ~st["top"]
    shoe = leg * np.clip((tip + .30 - y) * 18, 0, 1)
    leg = leg * np.where(st["front"], 1.0, .55 * big)    # until it gallops there are only the two in front
    shoe = shoe * np.where(st["front"], 1.0, .7 * big)
    paint(rgb, leg * alive * (.45 + .15 * st["stab"] + .20 * big), c["mint"])
    paint(rgb, shoe * alive * (.55 + .45 * max(big, s.drive * ear.thump)), c["mint"])
    # The table: one thin line, brighter where it's low
    slope = g.x * st["tilt"][0] + g.z * st["tilt"][1]
    line = st["top"] * (y > .93) * st["front"]
    paint(rgb, line * alive * np.clip(.26 - .9 * slope + .3 * st["stab"], .06, 1) * (1 - .7 * big), c["mint"])
    # Each landing shakes the floor, away from that corner
    st["waves"] = [[v + beats, k] for v, k in st["waves"] if v < 1.8]
    for v, k in st["waves"]:
        shock = np.clip(1.5 - np.abs(st["gaps"][:, k] - 1.9 * v) / (.22 + .14 * big), 0, 1) * st["low"]
        paint(rgb, shock * alive * s.drive * np.exp(-v / 1.1), c["berry"])
    paint(rgb, st["low"] * alive * .18 * (1 - big), c["floor"])

    # The beer mat under the short leg, until it's kicked away along the floor
    if st["mat"] > .02:
        mat = np.clip((.62 - st["gaps"][:, 1]) * 14, 0, 1) * (y < -.62)
        rgb *= (1 - mat * st["mat"])[:, None]
        paint(rgb, mat * st["mat"] * alive, c["mat"])
    elif st["kicked"] < 3:
        mat = np.clip((.4 - np.abs(st["lap"] - (.78 - 2.2 * st["kicked"]))) * 10, 0, 1) * st["low"]
        paint(rgb, mat * alive, c["mat"])
    rgb *= max(s.light, 1.0 if w.since < 4 else 0.0)

    # Cups sliding round the table to the low side
    if st["dark"] > .01:
        rgb *= 1 - st["dark"]
    glow = alive * s.hero_light * (1 - st["dark"])
    if big < .98:
        down = np.arctan2(-st["tilt"][0], -st["tilt"][1])
        steep = min(1.0, 3 * float(np.hypot(*st["tilt"])))
        goal = (down + st["own"] * .9) if steep > .15 else st["own"] * 1.25
        off = (goal - st["cup"] + np.pi) % (2 * np.pi) - np.pi
        st["slide"] += (5.0 * off * max(steep, .5) - 2.2 * st["slide"]) * pull
        st["cup"] = (st["cup"] + st["slide"] * pull + np.pi) % (2 * np.pi) - np.pi
        apart = np.abs((st["lap"][st["roof"], None] - st["cup"] + np.pi) % (2 * np.pi) - np.pi)
        near = apart.argmin(1)
        bump = 1 + .3 * st["stab"] + .25 * ear.thump * st["mat"]
        cup = np.clip((.115 * bump * f.size - apart.min(1)) * 40, 0, 1) * glow * (1 - big)
        rgb[st["roof"]] += cup[:, None] * np.where((near % 2 == 0)[:, None], c["cream"], c["berry"])
    if big > .02:       # in the air: two to a post, tossed up and changing hands every other beat
        t = (st["hop"] % 2 + float(f.audio.beat) % 1.0) / 2
        at = st["posts"]                               # only the posts, to be quick
        tall, side, part = y[at], st["leg"][at], rgb[at]
        for j in range(2):
            p = (t + .5 * j) % 1.0
            turn = st["hop"] // 2 + (j if t >= .5 else 0)
            size = (.20 + .07 * st["stab"]) * f.size
            fly = -.75 + 1.75 * 4 * p * (1 - p)
            fly = np.where((side + turn) % 2 == 0, fly, .95 - 1.75 * 4 * p * (1 - p))
            cup = np.clip((size - np.abs(tall - fly)) * 18, 0, 1) * glow * big
            part *= (1 - cup)[:, None]
            part += cup[:, None] * (c["hot"] if j or w.since < 16 else c["berry"])
        rgb[at] = part
        spin = np.abs((st["lap"] * 4 / np.pi + .5 * (st["hop"] // 2) + .5 * t) % 1.0 - .5)
        roof = np.clip((.10 + .10 * st["stab"] + .08 * st["crack"] - spin) * 14, 0, 1) * st["top"] * glow * big
        paint(rgb, roof, c["berry"] if st["hop"] // 16 % 2 else c["cream"])
