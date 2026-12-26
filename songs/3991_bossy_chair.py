"""The back of a very expensive chair. Oyster-pink buttoned leather runs along the floor at the front, and
all you see of her is one hand: five ruby nails on the top rail, drumming little finger first and tapping
with her voice. Four grey pinstriped suits stand up straight on the posts, nod on the kick and shrink
whenever a nail comes down.

The drop is the slow swivel. The chair comes round through every edge, a blaze of white gold on one side
and pink leather on the other, a surge on each beat. Then the scenes change every eight bars: both hands
drumming, a pair of long legs that cross and cross back, and the flick, which sends the suits down
through the floor one after another until they dare to stand up again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bossy (Alan Braxe & Fred Falke Remix)", "artist": "Kelis Feat. Too Short", "bpm": 125.82, "seconds": 233}
SWATCHES = {"oyster": "#ff6f8e", "ruby": "#f0003c", "gold": "#ffd68a", "suit": "#8b97ad"}
NAILS = np.array([0.60, 0.33, 0.05, -0.23, -0.55])  # little finger first, the thumb a little apart
FALL = (1, 3, 2, 0)


class Weight:
    """How much low end there is, against the loudest lately. ``land`` is True when it comes back."""

    def __init__(self):
        self.low, self.full, self.gone, self.since, self.now, self.lately, self.land = 0.0, 1e-3, 0.0, 99.0, 0.0, 0.0, False
        self.loud = 0.0

    def hear(self, f):
        dt, wave, r = f.dt, f.audio.wave, 0.3 * f.audio.bass
        if f.discontinuity:
            self.gone, self.since, self.lately = 0.0, 99.0, 0.0
        if wave is not None and len(wave) >= 64:
            mono = np.asarray(wave).mean(axis=1, dtype=np.float64)
            c, n = np.cumsum(mono), len(mono) // 4
            total = float(np.sqrt(np.square(mono).mean()))
            self.loud = max(self.loud * np.exp(-dt / 120), self.loud + (total - self.loud) * (1 - np.exp(-dt)))
            r = float(np.sqrt(np.square((c[n:] - c[:-n]) / n).mean()))
        self.low = max(r, self.low * np.exp(-dt / 0.35))
        self.full = max(self.full * np.exp(-dt / 120), self.full + (self.low - self.full) * (1 - np.exp(-dt)), 0.3 * self.loud, 1e-3)
        self.now = min(1.0, self.low / self.full)
        self.lately += (self.now - self.lately) * (1 - np.exp(-dt / (1.0 if self.now > self.lately else 5.0)))
        self.since, self.land = self.since + dt, False
        if self.now < 0.5:
            self.gone += dt
        elif self.now > 0.72:
            self.land = self.gone > 0.7 and self.since > 5 and f.energy > 0.1
            self.since = 0.0 if self.land else self.since
            self.gone = 0.0
        return self


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    corner_post = at.post | at.corner & (np.abs(x) > 0.7) & (np.abs(z) > 0.7)
    which = np.where(z > 0, np.where(x < 0, 0, 1), np.where(x < 0, 2, 3))
    along = np.where((np.abs(z) > 0.72) & ~at.post, x, z)
    tuft = np.abs((along * 2.5) % 1.0 - 0.5)  # 0.5 on a button, 0 in the middle of a cushion
    leather = (at.up < 0.2) & (z > -0.7) & ~at.post
    return {"hero": Hero("voice", 300, 1400), "score": Score(fade=False), "low": Weight(), "at": at,
            "man": corner_post, "which": which, "stripe": np.where(at.post, (at.run % 2) == 0, True),
            "leather": leather * np.where(z > 0.7, 1.0, 0.55), "cushion": tuft < 0.36, "button": tuft > 0.45,
            "top": np.flatnonzero((at.up > 0.86) & (z > 0.7)), "sill": np.flatnonzero((at.up < 0.2) & (z > 0.7)),
            "turned": (np.arctan2(x, z) / (2 * np.pi)).astype(np.float32),  # 0 at the front
            "hip": np.arctan2(x, at.y + 1.0).astype(np.float32),  # the angle seen from the seat
            "far": np.where(z > 0.7, 1.0, np.where(z < -0.7, 0.45, 0.75)).astype(np.float32),
            "tall": np.ones(4), "duck": 0.0, "nail": np.zeros(5), "finger": 0, "roll": 9.0, "kick": 0.0,
            "clock": 0.0, "began": -1.0, "shows": 0, "yaw": 0.0, "blaze": 0.0, "legs": np.array([0.5, -0.5]),
            "cross": 1, "spin": 0.0, "stride": 0.0, "waited": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    at, h, up = st["at"], st["hero"], st["at"].up
    s, w = st["score"].follow(f, h), st["low"].hear(f)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(began=-1.0, shows=0, waited=0.0, blaze=0.0)
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    busy = 1.0 if w.gone < 4 * s.span and f.energy > 0.1 else 0.0
    st["waited"] = st["waited"] + beats if busy else 0.0
    if w.land or s.drop or st["began"] < 0 and st["waited"] > 128:
        st["began"], st["blaze"], st["yaw"] = st["clock"], 1.0, 0.0
        st["shows"] += 1
    into = st["clock"] - st["began"]
    # before the first drop there's only the hand and the men. Each drop starts with the swivel
    scene = (0, 1, 2, 3)[int(into // 32) % 4] if st["began"] >= 0 else -1
    if ear.kick:
        st["kick"] = 1.0
        st["cross"] = -st["cross"] if ear.beats % 2 == 0 else st["cross"]
    st["kick"] *= np.exp(-beats / 0.6)
    st["blaze"] *= np.exp(-beats / 12)
    kick = st["kick"]
    # when the bass stops for a moment only the nails go on
    room = 1 - 0.9 * float(np.clip(1.7 * (w.lately - w.now) - 0.2, 0, 1)) * (st["blaze"] < 0.8)
    st["spin"] = ease(st["spin"], float(scene == 0), 0.3 if scene == 0 else 1.5)
    st["stride"] = ease(st["stride"], float(scene == 2), 0.4)
    spin, stride = st["spin"], st["stride"]

    # --- the hand: a tap for each syllable, and a roll into every bar, or every beat when both hands go
    st["nail"] *= np.exp(-beats / 0.5)
    if h.note:
        st["finger"] = (st["finger"] + 1) % 5
        st["nail"][st["finger"]] = 1.0
        st["duck"] = 1.0
    every = 2 if scene == 1 else 4
    was, st["roll"] = st["roll"], (st["clock"] % every) * 5
    for j in range(5):
        if was <= j + 0.5 < st["roll"] or st["roll"] < was and j == 0:
            st["nail"][j] = max(st["nail"][j], 0.9 * alive)
    st["duck"] *= np.exp(-beats / 0.8)

    # --- the men
    for i in range(4):
        stand = (0.90 if busy else 0.55) - 0.38 * st["duck"] * (i % 2 == st["finger"] % 2) - 0.10 * kick
        if scene == 3:  # one flick each beat, down they go. Two bars later they creep back up
            beat = into % 16
            stand = 0.0 if beat > FALL.index(i) * 2 and beat < 10 + i else stand
        if scene < 0:
            stand *= 0.75
        st["tall"][i] = ease(st["tall"][i], max(0.0, stand), 0.22)
    tall = st["tall"][st["which"]]
    man = st["man"] * (up < tall)
    head = man * (up > tall - 0.10)
    cloth = man * st["stripe"] * (0.26 + 0.22 * kick) + head * (0.45 + 0.45 * kick)
    cloth = cloth * st["far"] * (1 - 0.75 * spin) * (1 - 0.35 * stride)

    # --- the leather, pressed down by the bass
    give = 0.28 + 0.25 * ear.rumble * busy + 0.35 * kick * busy
    pink = st["leather"] * st["cushion"] * give * (1 - 0.6 * spin)
    gold = st["leather"] * st["button"] * (0.35 + 0.6 * kick)
    ruby = 0.0

    # --- the swivel
    if spin > 0.01:
        st["yaw"] += beats / 8 * (0.6 + 1.3 * kick)
        way = -1 if st["shows"] % 2 == 0 else 1
        around = (st["turned"] - way * st["yaw"] + 0.5) % 1.0 - 0.5
        lean = around + 0.05 * (up - 0.5) * way
        her = np.abs(lean) < 0.15 + 0.05 * st["blaze"]
        edge = np.abs(np.abs(lean) - 0.15 - 0.05 * st["blaze"]) < 0.018
        back = np.abs(np.abs(lean) - 0.5) < 0.17
        quilt = np.abs((up * 4 + 0.5 * np.floor(st["turned"] * 24)) % 1.0 - 0.5) > 0.14
        gold = gold + spin * (her * (0.62 + 0.45 * kick) + edge * 0.5)
        pink = pink + spin * back * quilt * (0.65 + 0.45 * kick)

    # --- the legs, long and crossing on every other beat
    if stride > 0.01:
        st["legs"] = ease(st["legs"], np.array([0.85, -0.85]) * st["cross"], 0.5)
        for a in st["legs"]:
            leg = np.clip((0.27 - np.abs(st["hip"] - a)) * 16, 0, 1) * (up > 0.14) * st["far"] * stride
            gold = gold + leg * (0.7 + 0.4 * kick)
            shoe = np.clip((0.09 - np.abs(st["hip"] - a - 0.33 * np.sign(a))) * 30, 0, 1) * (up > 0.14)
            ruby = ruby + shoe * st["far"] * stride

    dim = alive * room
    layers = np.stack((pink * dim, gold * dim, cloth * dim, np.broadcast_to(ruby * dim, up.shape)), 1).astype(np.float32)
    rgb += layers @ np.stack((c["oyster"], c["gold"], c["suit"], c["ruby"]))

    # --- the nails, over everything
    both = [(st["top"], 1)] + ([(st["sill"], -1)] if scene == 1 else [])
    for rail, side in both:
        rx = at.x[rail] * side
        near = rx[:, None] - NAILS[None]
        wide = 0.085 + 0.065 * st["nail"]
        on = np.clip((wide - np.abs(near)) * 40, 0, 1)
        rgb[rail] *= (1 - 0.9 * np.clip((0.16 - np.abs(near)) * 30, 0, 1).max(axis=1))[:, None]
        paint = (on * (0.28 + 1.1 * st["nail"])).sum(axis=1)
        shine = (np.clip((0.035 - np.abs(near + 0.02)) * 60, 0, 1) * st["nail"]).sum(axis=1)
        rgb[rail] += (c["ruby"] * paint[:, None] + c["gold"] * shine[:, None]) * alive
