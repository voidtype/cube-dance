"""The cafe table with one short leg. The top square is a thin mint table on four mint legs, and one never quite
reaches the floor. Every kick rocks it to another corner, the lifted legs leave the ground, and a clutter of
cream and raspberry cups slides round the top to whichever side is low. Then somebody pushes a folded
beer mat under the bad leg and all is well for eight bars. The drop kicks the mat away and saws the legs to
different lengths: the table gallops on the spot and the cups never touch it again.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Get Shaky - Radio Edit", "artist": "Ian Carey Project", "bpm": 128.0, "seconds": 204}
SWATCHES = {"mint": "#3dffb0", "cream": "#ffe9c4", "berry": "#ff1660", "mat": "#ffa21a", "floor": "#6a1038"}
# Posts: front left, front right, back right, back left
FEET = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]], np.float32)
LOW = (0, 1, 0, 2, 1, 0, 1, 3)            # which corner it rocks onto next, mostly the front ones
CUPS = 7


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
        step = self.age > 24 and self.since > 28 and self.fast > 1.25 * self.slow and s.drive > .5 and s.ear.beat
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
    post = (np.abs(g.x) > .72) & (np.abs(g.z) > .72)
    leg = np.square(np.stack((g.x, g.z), 1)[:, None] - FEET[None]).sum(2).argmin(1)
    lap = np.arctan2(g.x, g.z)                       # 0 in the middle of the front
    gaps = np.stack([np.abs(g.x - a) + np.abs(g.z - b) for a, b in FEET], 1).astype(np.float32)
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": g, "heft": Heft(), "post": post, "leg": leg,
            "lap": lap.astype(np.float32), "gaps": gaps, "top": g.y > .72, "low": g.y < -.72,
            "tilt": np.zeros(2), "speed": np.zeros(2), "want": np.zeros(2), "rock": 0, "count": 0,
            "cup": np.linspace(-.9, .9, CUPS), "slide": np.zeros(CUPS), "own": np.linspace(-.62, .62, CUPS),
            "waves": [], "gallop": 0.0, "stab": 0.0, "mat": 0.0, "kicked": 9.0, "hop": 0, "crack": 0.0}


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
    big, y = w.big, g.y
    if f.discontinuity:
        st.update(count=0, waves=[], mat=0.0)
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
    bars = .62 + .38 * (np.sin(y * 15) > 0)
    paint(rgb, leg * bars * alive * (.26 + .10 * st["stab"] + .30 * big), c["mint"])
    paint(rgb, shoe * alive * (.55 + .45 * max(big, s.drive * ear.thump)), c["mint"])
    # The table: one thin line, brighter where it's low
    slope = g.x * st["tilt"][0] + g.z * st["tilt"][1]
    line = st["top"] * (y > .93)
    paint(rgb, line * alive * np.clip(.34 - .9 * slope + .3 * st["stab"], .08, 1) * (1 - .3 * big), c["mint"])
    # Each landing shakes the floor, away from that corner
    st["waves"] = [[v + beats, k] for v, k in st["waves"] if v < 1.8]
    for v, k in st["waves"]:
        shock = np.clip(1.5 - np.abs(st["gaps"][:, k] - 1.9 * v) / (.22 + .14 * big), 0, 1) * st["low"]
        paint(rgb, shock * alive * s.drive * np.exp(-v / 1.1), c["berry"])
    paint(rgb, st["low"] * alive * (.30 + .25 * big), c["floor"])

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
    glow = alive * s.hero_light
    if big < .98:
        down = np.arctan2(-st["tilt"][0], -st["tilt"][1])
        steep = min(1.0, 3 * float(np.hypot(*st["tilt"])))
        goal = (down + st["own"] * .9) if steep > .15 else st["own"] * 1.25
        off = (goal - st["cup"] + np.pi) % (2 * np.pi) - np.pi
        st["slide"] += (5.0 * off * max(steep, .5) - 2.2 * st["slide"]) * pull
        st["cup"] = (st["cup"] + st["slide"] * pull + np.pi) % (2 * np.pi) - np.pi
        apart = np.abs((st["lap"][:, None] - st["cup"] + np.pi) % (2 * np.pi) - np.pi)
        near = apart.argmin(1)
        bump = 1 + .3 * st["stab"] + .25 * ear.thump * st["mat"]
        cup = np.clip((.115 * bump * f.size - apart.min(1)) * 40, 0, 1) * st["top"] * glow * (1 - big)
        paint(rgb, cup * (near % 2 == 0), c["cream"])
        paint(rgb, cup * (near % 2 == 1), c["berry"])
    if big > .02:       # in the air: two to a post, tossed up and changing hands each beat
        t = float(f.audio.beat) % 1.0
        for j in range(2):
            p = (t + .5 * j) % 1.0
            turn = st["hop"] + (j if t >= .5 else 0)
            size = (.17 + .07 * st["stab"]) * f.size
            fly = -.75 + 1.75 * 4 * p * (1 - p)
            fly = np.where((st["leg"] + turn) % 2 == 0, fly, .95 - 1.75 * 4 * p * (1 - p))
            cup = np.clip((size - np.abs(y - fly)) * 18, 0, 1) * st["post"] * glow * big
            rgb *= (1 - cup)[:, None]
            paint(rgb, cup, c["cream"] if j else c["berry"])
        spin = np.abs((st["lap"] * 4 / np.pi + .5 * st["hop"] + .5 * t) % 1.0 - .5)
        roof = np.clip((.17 + .16 * st["stab"] + .08 * st["crack"] - spin) * 14, 0, 1) * st["top"] * glow * big
        paint(rgb, roof, c["berry"] if st["hop"] // 16 % 2 else c["cream"])
