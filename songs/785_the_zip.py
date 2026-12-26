"""A zip. Every post and rail of the cube is two rows of brass teeth, and everything comes in pairs like the letters of
the title. The voice pulls two white sliders up the front posts, a tooth for each syllable, while the beat zips the
rails from the corners to the middle, a quarter on each beat, and lets go on the bar. When the bass lands the posts rip
open from the top and neon coral lining spills out along the frame in folds. The beat zips them shut and rips them
again: all at once, then left against right, then the slider races round the top rail, then corner after corner.
"""
from collections import deque
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Tthhee Ppaarrttyy", "artist": "Jus\u2020ice", "bpm": 119.98, "seconds": 243}
SWATCHES = {"brass": "#ffae1f", "coral": "#ff2a3c", "steel": "#eaf4ff", "plum": "#2a0030"}
KNOBS = {"lining": Knob(1.0, 0, 1.4), "tug": Knob(1.0, 0, 1.5)}
PADS = {"rip": Pad("fire", "coral")}
TEETH = 16


class Heavy(Score):
    """Score, plus a drop on the very hit where the bass lands at twice what it has been for three seconds."""

    def __init__(self, wait=5.0):
        super().__init__(fade=False)
        self.wait = wait
        self.clean()

    def clean(self):
        self.past = deque()
        self.fast = self.slow = self.full = self.share = self.heard = self.thin = self.fat = 0.0
        self.went, self.count, self.hush = 999.0, 0, False

    def follow(self, f, hero=None):
        super().follow(f, hero)
        if f.discontinuity:
            self.clean()
        dt, wave = f.dt, f.audio.wave
        self.drop = False
        if dt <= 0:
            return self
        low, part = 0.3 * f.audio.bass, float(f.audio.bass)
        if wave is not None and len(wave) > 40:
            mono = np.asarray(wave, float).mean(axis=1)
            total = np.cumsum(mono)
            low = float(np.sqrt(np.mean(np.square((total[20:] - total[:-20]) / 20))))
            part = low / (float(np.sqrt(np.mean(np.square(mono)))) + 1e-3)  # how much of the sound is bass
        self.heard += dt
        self.went = min(999.0, self.went + dt / self.span)
        self.fast += (low - self.fast) * (1 - np.exp(-dt / 0.3))
        self.slow += (low - self.slow) * (1 - np.exp(-dt / 2.0))
        self.full = max(self.slow, self.full * np.exp(-dt / 90))
        self.share += (part - self.share) * (1 - np.exp(-dt / 2.5))
        self.thin = self.thin + dt / self.span if self.share < 0.23 else 0.0
        self.fat = self.fat + dt / self.span if self.share > 0.28 else 0.0
        self.hush = self.heard > 4 and self.fast < 0.45 * self.full
        self.past.append((self.heard, low))
        while self.past[0][0] < self.heard - 3:
            self.past.popleft()
        before = max((v for at, v in self.past if at < self.heard - 0.15), default=9.0)
        if (self.heard > self.wait and self.went * self.span > 9 and part > 0.55 and f.energy > 0.1
                and low > 2.0 * before + 0.01):
            self.drop, self.went, self.count, self.hush, self.thin = True, 0.0, self.count + 1, False, 0.0
        return self


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    wide = np.maximum(np.abs(x), np.abs(z))
    # Every truss has two strips on each side of it. One is the left row of teeth, the other the right.
    side = np.where(np.abs(cube.normals[:, 0]) > 0.5, np.abs(z), np.abs(x))
    row = side > 1.15
    top = cube.rails & (y > 0) | cube.corners & (y > 0)
    post = np.where(x > 0, np.where(z > 0, 0, 1), np.where(z > 0, 3, 2))  # going round
    near = np.where(np.abs(z) > np.abs(x), 1.2 - np.abs(x), 1.2 - np.abs(z)).clip(0)  # metres from the post, sideways
    q = np.where(z >= wide, 0, np.where(x >= wide, 1, np.where(-z >= wide, 2, 3)))
    t = np.choose(q, (x, -z, -x, z)) / 1.35
    ring = ((q + (t + 1) / 2) / 4).astype(np.float32)
    return {"hero": Hero("voice", 300, 1300), "score": Heavy(), "y": cube.xyz01[:, 1].astype(np.float32),
            "row": row, "post": post, "stand": cube.posts | cube.corners, "top": top, "near": near.astype(np.float32),
            "ring": ring, "high": np.abs(y) > 1.15, "rail": cube.rails, "front": cube.rails & (z > 1.0) & (np.abs(x) < 1.1), "zip": 0.0, "upright": cube.posts,
            "shut": np.zeros(4), "seen": np.zeros(4), "at": 0, "laps": 0, "slip": 0.0, "count": 0, "tug": 0.0, "clock": 0.0,
            "open": np.zeros(4), "flap": 0.0, "since": 99.0, "swing": 0.0, "since_drop": 999.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, shut, spill = s.ear, st["shut"], st["open"]
    if f.discontinuity:
        shut[:] = spill[:] = st["seen"][:] = 0
        st.update(at=0, laps=0, slip=0.0, since_drop=999.0)
    step = 0.0 if f.freeze else f.dt / s.span
    st["tug"] = 1.0 if h.note else st["tug"] * np.exp(-step / 0.35)
    st["clock"] += step
    st["since_drop"] += step
    st["swing"] += step
    if s.drop or f.pad["rip"].pressed:
        st["since_drop"] = 0.0
    elif s.fat > 3 and st["since_drop"] > 900:  # started in the middle of the party
        st["since_drop"] = 0.0
    elif s.thin > 12 and 24 < st["since_drop"] < 900:  # the bass has gone, so back to the voice and a pair of zips
        st.update(since_drop=999.0, slip=2.0, laps=2)
    now = st["since_drop"]
    party = now < 900
    y, row, post, near = st["y"], st["row"], st["post"], st["near"]
    race = 0.0

    # --- where each slider wants to be, 0 at the floor and 1 at the top -----------------
    if not party:  # the voice does it, one tooth for each syllable
        if st["slip"] > 0:
            st["slip"] -= step
            shut *= np.exp(-step / 0.35)
            if st["slip"] <= 0:
                shut[:] = 0
                st["laps"] += 1
        elif h.note:  # the front pair together, or after a while one and then the other
            st["at"] += 1
            who = [0, 3] if st["laps"] % 2 == 0 else [(0, 3)[st["at"] % 2]]
            shut[who] = np.minimum(1.0, shut[who] + len(who) ** -1 * 2 / TEETH)
            if min(shut[0], shut[3]) > 0.999:
                st["slip"] = 2.0
        shut[1], shut[2] = shut[0], shut[3]
        working = np.ones(4)
        spill *= np.exp(-step / 1.0)
    else:  # ripped open in a beat, held open for three, zipped shut a tooth at a time
        scene = int(now // 32) % 4
        late = np.array([(0, 0, 0, 0), (0, 0, 4, 4), (0, 0, 0, 0), (0, 2, 4, 6)][scene], float)
        turn = (now % 32 - late) % 8
        first = now % 32 < late  # it hasn't had its turn in this scene yet
        ripped = np.clip(turn / 0.7, 0, 1) ** 2
        teeth = np.floor(np.clip((turn - 4) * 5, 0, TEETH)) / TEETH
        shut[:] = np.where(first, 1.0, np.where(turn < 4, 1 - ripped, teeth))
        spill[:] = np.where(first, 0.0, np.where(turn < 4, ripped, 1 - teeth))
        working = np.ones(4)
        race = 1.0 if scene == 2 else 0.0
    st["seen"] += (shut - st["seen"]) * (1 - np.exp(-step / 0.10))
    seen = st["seen"]
    alive = min(1.0, 4 * f.energy)

    # --- the posts: two rows of teeth and a slider ----------------------------------------
    at = seen[post]
    on = working[post] * st["stand"]
    bite = (y * TEETH) % 1.0
    locked = y < at
    # Shut, the rows take turns. Open, they stare at each other with a gap between.
    tooth = np.where(locked, (bite < 0.5) == row, (bite > 0.30) & (bite < 0.55)).astype(np.float32)
    fresh = np.exp(-np.abs(at - y) * 5) * st["tug"]
    glow = np.where(locked, 0.62 + 0.25 * ear.thump * party + 0.8 * fresh * f.knob["tug"], 0.15 if not party else 0.0)
    rgb += c["brass"] * (tooth * glow * on)[:, None]
    moving = seen < 0.985
    slider = (np.abs(y - at - 0.02) < 0.028) * on * (0.35 + 0.65 * moving[post])
    pull = (y < at - 0.03) & (y > at - 0.12) & (row == (np.sin(np.pi * st["swing"]) > 0))
    rgb *= (1 - np.maximum(slider, pull * on * 0.6))[:, None]
    rgb += c["steel"] * (slider * (0.85 + 0.6 * st["tug"]) + pull * on * 0.5)[:, None]

    # --- the rails: the beat zips them from the corners to the middle, a quarter at a time ---
    if ear.beat:
        st["count"] = (st["count"] + 1) % 4
    goal = (st["count"] + 1) / 4
    st["zip"] += (goal - st["zip"]) * (1 - np.exp(-step / 0.08))
    reach = 1.25 * st["zip"]
    nip = (near * 7) % 1.0
    closed = near < reach
    rail = st["rail"]
    chew = np.where(closed, (nip < 0.5) == st["high"], (nip > 0.3) & (nip < 0.6))
    low = rail & ~st["top"] if party else st["front"]  # before the party only the front is dressed
    rgb += c["brass"] * (low * chew * np.where(closed, (0.45 if not party else 0.7) + 0.35 * ear.thump, 0.09))[:, None]
    rgb += c["steel"] * (low * (np.abs(near - reach) < 0.045) * (0.6 + 0.5 * ear.crack))[:, None]

    # --- the lining: a V of coral folds, open widest at the top ----------------------------
    if spill.max() > 0.01:
        gape = np.clip((y - at) * 2.6, 0, None) * np.minimum(1, spill * 1.6)[post]
        fold = (near * 3.2 + 2.2 * y - 0.5 * st["clock"]) % 1.0
        silk = (near < gape) & (y > at + 0.03)
        lip = silk & (near > gape - 0.10) & (near > 0.02)
        shade = np.where(fold < 0.5, 1.25 - 0.6 * fold, 0.16)
        kick = 0.6 + 0.4 * ear.thump
        rgb += c["coral"] * (silk * shade * kick * f.knob["lining"] * (st["top"] | st["upright"]) * working[post])[:, None]
        rgb += c["brass"] * (lip * 0.7 * working[post] * (bite < 0.5))[:, None]

    # --- the race round the top rail --------------------------------------------------------
    if race:
        gone = (now % 32) / 8  # a lap every two bars, and each lap undoes the last
        head = gone % 1.0
        done = st["ring"] < head if int(gone) % 2 == 0 else st["ring"] > head
        nip = (st["ring"] * 64) % 1.0
        teeth = done & ((nip < 0.5) == st["high"])
        rail = st["top"]
        rgb[rail] *= 0.12
        rgb += c["brass"] * (teeth * rail * (0.6 + 0.3 * ear.thump))[:, None]
        rgb += c["coral"] * (~done * rail * (nip < 0.6) * (0.55 + 0.4 * ear.thump) * f.knob["lining"])[:, None]
        gap = np.abs((st["ring"] - head + 0.5) % 1.0 - 0.5)
        rgb += c["steel"] * (rail * (gap < 0.02) * 1.3)[:, None]

    # --- the rip itself: a white-hot tear running down the teeth ----------------------------
    if party:
        tear = np.clip(1 - turn / 1.2, 0, 1) * ~first
        rgb += c["steel"] * (st["stand"] * (np.abs(y - at) < 0.05) * tear[post] * 1.2)[:, None]
    rgb *= alive
    f.light("rip", c["coral"], 0.3 + 0.7 * ear.thump)
