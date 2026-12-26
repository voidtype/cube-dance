"""A stick-up in a silent film. Everything is black but a pair of white eyes behind a mask on the
top edge, glancing about. Valuables, hard gold dots, are thrown one by one along the frame into a
sack in a bottom corner. They go reluctantly: a hop, a stop to think, another hop, and the sack
swells with each. The drop splits the sack: the gold bursts out through the corner and pours back
up the posts at double speed while silver title cards cut in, and the eyes go wide. The second
time every side has a witness, and the loot rains down before it runs away up the frame again.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, skin

API = 1
SONG = {"title": "Give It Up", "artist": "Knife Party", "bpm": 174.0, "seconds": 250}
SWATCHES = {"gold": "#ffae00", "glint": "#fff2c0", "eyes": "#ffffff", "silver": "#c3cfe0", "sack": "#6b2a00"}
KNOBS = {"loot": Knob(1.0, 0.3, 1.6), "cards": Knob(1.0, 0, 1)}
PADS = {"split": Pad("fire", "gold"), "card": Pad("fire", "silver")}
SACK, MANY = 5, 9


class Weight:
    """Finds this song's drops by weight alone: suddenly much louder than the last bar, with the full bass."""

    def __init__(self, ratio=1.42, loud=0.95, hold=40, still=0.0, start=56, bass=0.85, first=0.95, rest=6, wait=0):
        self.ratio, self.loud, self.hold, self.still, self.start, self.gap, self.under = ratio, loud, hold, still, start, 0.0, 0.0
        self.bass, self.first, self.rest = bass, first, rest
        self.wait = wait
        self.top, self.full, self.fast, self.low, self.ref, self.slow = 0.05, 0.03, 0.0, 0.0, 0.0, 0.0
        self.since, self.heard, self.drops, self.on, self.drop, self.quiet, self.act = 999.0, 0.0, 0, False, False, 0.0, 0

    def hear(self, f, beats, drop=False):
        if f.discontinuity:
            self.on, self.since, self.quiet, self.ref = False, 999.0, 0.0, 9.0
        wave = f.audio.wave
        if wave is None or len(wave) < 64 or beats <= 0:
            self.drop = False
            return self
        w = np.asarray(wave).mean(axis=1)
        rms = float(np.sqrt(np.square(w).mean()))
        bass = float(np.sqrt(np.square(np.abs(np.fft.rfft(w * np.hanning(len(w))))[1:6]).sum())) / len(w) * 2
        near, far = 1 - np.exp(-beats / 0.25), 1 - np.exp(-beats / 4)
        self.fast += (rms - self.fast) * near
        self.low += (bass - self.low) * near
        self.ref += (rms - self.ref) * far if self.ref < 5 else rms - self.ref
        self.slow += (bass - self.slow) * far
        self.top = max(self.top * np.exp(-beats / 900), self.top + (rms - self.top) * (1 - np.exp(-beats / 6)))
        self.full = max(self.full * np.exp(-beats / 900), self.full + (bass - self.full) * (1 - np.exp(-beats / 6)))
        self.since, self.heard = min(999.0, self.since + beats), self.heard + (rms > 0.03) * beats
        # A held breath: how long it was nearly silent just now
        self.gap = min(2.0, self.gap + beats) if self.fast < 0.52 * self.top else max(0.0, self.gap - 0.7 * beats)
        self.drop = drop or (self.heard > self.start and self.since > self.hold and self.fast > self.ratio * self.ref
                             and self.low > self.bass * self.full and self.fast > (self.loud if self.drops else self.first) * self.top and self.gap >= self.still
                             and (self.quiet >= self.wait or self.fast > 1.22 * self.top))
        if self.drop:
            self.on, self.since, self.drops = True, 0.0, self.drops + 1
        self.under = self.under + beats if self.slow < 0.4 * self.full else 0.0
        if self.since > 24 and self.under > self.rest:
            self.on = False
        self.quiet = 0.0 if self.on or self.slow > 0.6 * self.full else self.quiet + beats * (self.under > 0 or self.quiet > 0)
        self.act = int(self.since // 32) if self.on else 0
        return self


def setup(cube):
    at = Place(cube)
    sides = []
    for h, d in ((at.x, at.z), (-at.x, -at.z), (-at.z, at.x), (at.z, -at.x)):
        brow = np.flatnonzero((d > 0.7) & (at.y > 0.8) & (np.abs(h) < 0.7))
        rim = np.flatnonzero((d > 0.93) & (np.maximum(np.abs(h), np.abs(at.y)) > 0.93))
        sides.append((brow, h[brow].astype(np.float32), rim))
    far = np.abs(cube.xyz - cube.corner_xyz[SACK]).sum(axis=1) / 2.6   # edges to walk from the sack
    post = (np.abs(at.x) > 0.7) & (np.abs(at.z) > 0.7)
    return {"hero": Hero("stab", 300, 2000), "score": Score(fade=False),
            "weight": Weight(ratio=1.25, still=1.0, hold=270, bass=0.68, loud=0.75, first=0.75), "at": at, "cube": cube,
            "sides": sides, "far": far.astype(np.float32), "post": post, "rng": cube.rng, "tube": np.hypot(at.x, at.y),
            "path": np.tile(np.array([2, 3, 7, 5]), (MANY, 1)), "go": np.full(MANY, 9.0), "next": 0, "wait": 9.0,
            "full": 0.0, "split": 99.0, "flow": 0.0, "look": 0.0, "eye": 0.0, "blink": 9.0, "card": 9.0, "cards": 0,
            "step": 0, "wide": 0.0}


def throw(st):
    """A valuable starts at a far corner and has to walk three edges to the sack."""
    i = st["next"] = (st["next"] + 1) % MANY
    order = st["rng"].permutation([4, 2, 1])
    way = [SACK ^ 7]
    for bit in order:
        way.append(way[-1] ^ int(bit))
    st["path"][i], st["go"][i], st["wait"] = way, 0.0, 0.0


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g, rng = st["hero"], st["at"], st["rng"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span * (2 if s.span > 0.5 else 1)  # heard at half speed, it still runs at full
    w = st["weight"].hear(f, dt * SONG["bpm"] / 60)
    if f.discontinuity:
        st.update(split=99.0, full=0.0, card=9.0)
        st["go"][:] = 9
    for name in ("split", "wait", "blink", "card"):
        st[name] += beats
    if w.drop or f.pad["split"].pressed:
        st["split"], st["blink"], st["flow"] = 0.0, 9.0, 0.0
        st["go"][:] = 9
    storm = w.on or st["split"] < 16
    second = storm and w.drops % 2 == 0 and w.drops > 0
    if ear.beat:
        st["step"] += 1
        if st["step"] % 4 == 0:
            st["look"] = float(rng.choice([-1.0, -0.4, 0.5, 1.0]))
        if st["step"] % 16 == 9:
            st["blink"] = 0.0

    # --- the loot, on its way in
    if not storm:
        st["split"] = max(st["split"], 16.0)
        if (h.note and st["wait"] > 1.8 or st["wait"] > 7) and f.energy > 0.08:
            throw(st)
        st["go"] += beats * (0.19 if s.drive < 0.5 else 0.26)
        hop = st["go"]
        turn = hop * 2 % 1  # two hops to an edge, and a rest after each
        along = (np.floor(hop * 2) + np.clip(turn / 0.38, 0, 1) ** 0.6) / 2
        done = (along >= 3) & (hop < 8)
        if done.any():
            st["full"] = min(1.0, st["full"] + 0.07 * done.sum())
            hop[done] = 9
        live = np.flatnonzero(hop < 3)
        gold = np.zeros(len(rgb), np.float32)
        for i in live:
            k = min(2, int(along[i]))
            px, p = st["cube"].route(int(st["path"][i][k]), int(st["path"][i][k + 1]))
            gold[px[np.abs(p - (along[i] - k)) < 0.065 + 0.02 * h.level]] = 1
        rgb += (gold * f.knob["loot"] * (0.7 + 0.3 * h.level))[:, None] * c["gold"]
        # The sack swells, and jumps when something lands in it
        size = 0.13 + 0.34 * st["full"] + 0.05 * float(done.any()) + 0.02 * ear.thump
        far = g.gaps[:, SACK]
        rgb += ((far < size) * (0.5 + 0.5 * (g.grain > 0.72)))[:, None] * c["sack"]
        rgb += ((far < size) & (far > size - 0.035))[:, None] * c["gold"] * 0.8

    # --- the sack splits
    else:
        st["full"] = 0.0
        t = st["split"]
        gush = 0.35 + 0.65 * h.level
        st["flow"] += beats * (1.6 + 1.2 * ear.thump)
        scene = w.act % 4
        reach = t * 1.15
        up = (g.y + 1) / 2
        if second and scene % 2 == 0:   # it rains down two posts and runs up the other two
            way = np.where(g.x * g.z > 0, up, -up)
            road = st["post"]
        elif scene == 1 or second:      # round the top and over the edge
            way, road = st["far"], (g.y > 0.72) | st["post"] & (g.x * g.z < 0)
        elif scene == 3:                # out of the corner along the floor
            way, road = st["far"], (g.y < -0.72) | st["post"] & (g.x * g.z > 0)
        else:
            way, road = up, st["post"]
        coin = (way * 3.0 - st["flow"] * 0.55 + g.lane * 1.0) % 1
        gold = road & (coin < 0.17 + 0.26 * gush) & (st["far"] < reach)
        rgb += (gold * (0.5 + 0.5 * gush) * f.knob["loot"])[:, None] * c["gold"]
        rgb += (road & (coin < 0.07) & (st["far"] < reach))[:, None] * c["glint"] * 0.7
        if t < 4:   # the burst itself: a hard front walking out from the torn corner
            front = np.abs(st["far"] - reach) < 0.13
            rgb += (front * (1 - t / 4))[:, None] * c["glint"]
            torn = g.gaps[:, SACK] < 0.34 * (1 - t / 4)
            rgb += torn[:, None] * c["gold"]
            iris = skin((st["tube"] - 0.75 - 0.4 * t) * 1.3, 0.07) * (g.z > 0.7)
            rgb += (iris * max(0.0, 1 - t / 1.8))[:, None] * c["silver"]

    # --- title cards cut in: the picture goes, one bright frame hangs there, the picture's back
    if (storm and ear.beat and ear.beats % 8 == 0 and st["split"] > 6) or f.pad["card"].pressed:
        st["card"], st["cards"] = 0.0, st["cards"] + 1
    if st["card"] < 0.95 and f.knob["cards"] > 0:
        rgb *= 1 - 0.94 * f.knob["cards"]
        for side in ((0, 1), (2, 3))[st["cards"] % 2]:
            rim = st["sides"][side][2]
            rgb[rim] += c["silver"] * 0.95 * f.knob["cards"]

    # --- the eyes, last
    st["eye"] += (st["look"] - st["eye"]) * (1 - np.exp(-beats / 0.13))
    st["wide"] += (float(storm) - st["wide"]) * (1 - np.exp(-beats / 0.3))
    lid = 0.0 if st["blink"] < 0.45 else 1.0
    size = (0.19 + 0.07 * st["wide"] + 0.03 * h.level) * lid
    pupil = 0.055 - 0.012 * st["wide"]
    for side in (range(4) if second else range(2)):
        brow, across, _ = st["sides"][side]
        off = np.abs(np.abs(across) - 0.34)
        rgb[brow[np.abs(across) < 0.68]] *= 0.05   # the mask
        shift = 0.10 * st["eye"] + (0.03 * np.sin(st["flow"] * 5) if storm else 0)
        dark = np.abs(across - np.sign(across) * 0.34 - shift) < pupil
        rgb[brow] += ((off < size) & ~dark)[:, None] * c["eyes"] * (0.75 + 0.25 * h.level)
