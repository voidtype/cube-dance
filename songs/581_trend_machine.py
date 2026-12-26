"""A factory that stamps out identical hits. A grey press slams down the posts on every kick, and
out rolls the same cyan cube, and the same, and the same, one step a beat round the bottom rail.
In the breakdown the belt stops and the blueprint of that one cube turns in the air while the
press is wound up a notch at a time. At the drop the buyer's red REJECT bar slams across the
frame at a slant, the press jams crooked and half shut, and misshapen lime cubes squirt out in
every direction with each growl. The second time the bars make a cross and it all runs on lime.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, inside, skin, turned

API = 1
SONG = {"title": "EDM Trend Machine", "artist": "Knife Party", "bpm": 124.0, "seconds": 305}
SWATCHES = {"steel": "#93a6bd", "product": "#00d8ff", "reject": "#ff0a14", "misfit": "#9dff00", "spark": "#ffffff"}
KNOBS = {"misfits": Knob(1.0, 0.4, 1.6), "press": Knob(1.0, 0.2, 1.4)}
PADS = {"reject": Pad("fire", "reject")}
MANY = 6
WAYS = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
                 if abs(x) + abs(y) + abs(z) >= 2], float)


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
    belt = np.full(cube.n, -9.0, np.float32)
    ring = [1, 5, 4, 0]
    for i, a in enumerate(ring):
        px, p = cube.route(a, ring[(i + 1) % 4])
        belt[px] = i + p
    road = np.flatnonzero(belt > -5)
    post = np.flatnonzero((np.abs(at.x) > 0.7) & (np.abs(at.z) > 0.7))
    # Which lights a lump can reach on each way out, so the rest are never worked out
    near = [np.flatnonzero(np.linalg.norm(cube.xyz - way * 1.2 * 1.15, axis=1) < 1.25) for way in WAYS]
    return {"near": near, "ways": np.zeros(MANY, int), "hero": Hero("bass", 50, 260), "score": Score(fade=False),
            "weight": Weight(wait=110, hold=160, bass=0.7, loud=0.84, first=0.84, rest=12), "at": at, "road": road, "belt": belt[road],
            "post": post, "rng": cube.rng, "xyz": cube.xyz, "step": 0, "moved": 0.0, "hit": 9.0, "stamp": 0.0,
            "reject": 99.0, "kind": 0, "turn": 0.0, "wind": 0.0, "next": 0, "age": np.full(MANY, 9.0),
            "size": np.ones((MANY, 3)), "spin": np.zeros((MANY, 3)), "wait": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    w = st["weight"].hear(f, dt * SONG["bpm"] / 60)
    ear, beats, rng = s.ear, dt / s.span, st["rng"]
    if f.discontinuity:
        st.update(reject=99.0, wind=0.0, hit=9.0)
        st["age"][:] = 9
    st["reject"] += beats
    st["hit"] += beats
    st["wait"] += beats
    st["turn"] += beats
    if w.drop or f.pad["reject"].pressed:
        st["reject"] = 0.0
        st["kind"] = (max(1, w.drops) - 1) % 2
        st["age"][:] = 9
    jam = 1.0 if w.on or st["reject"] < 8 else 0.0
    calm = float(np.clip((w.quiet - 4) / 4, 0, 1)) * (1 - jam) * (w.heard > 40)
    work = 1 - calm
    odd = w.act % 2 == 1

    # --- the press
    if ear.beat:
        st["step"] += 1
        st["hit"], st["stamp"] = 0.0, 1.0
    st["stamp"] *= np.exp(-beats / 0.28)
    st["moved"] += (st["step"] - st["moved"]) * (1 - np.exp(-beats / 0.10))
    up = 1 - np.exp(-st["hit"] / 0.22)
    fall = np.clip((f.audio.beat - 0.8) / 0.2, 0, 1) ** 2 * (1 - calm)
    plate = -0.62 + 1.42 * up * (1 - fall)
    post = st["post"]
    x, y, z = g.x[post], g.y[post], g.z[post]
    if calm > 0.5:  # wound up a notch at a time by whatever is ticking
        st["wind"] += beats if w.quiet > 24 else 0.0
        plate = -0.55 + 1.4 * min(1.0, np.floor(st["wind"] * 0.5) / 26)
    else:
        st["wind"] = 0.0
    if jam:  # crooked, half shut, straining
        lean = 0.34 if st["kind"] == 0 else -0.34
        plate = 0.05 + lean * x + 0.16 * z + 0.07 * st["stamp"] * np.where(x > 0, 1, -1)
    face = np.abs(y - plate) < 0.085
    rod = (y > plate) & (g.lane[post] > 0.62)
    steel = face * (0.55 + 0.45 * st["stamp"]) + rod * 0.17
    rgb[post] += (steel * f.knob["press"] * (0.35 + 0.65 * work) * (0.8 if jam else 1))[:, None] * c["steel"]
    sparks = face * (g.grain[post] > 0.5) * st["stamp"] * work * (1 - jam)
    rgb[post] += sparks[:, None] * c["spark"]

    # --- the belt: always the same cube
    road, belt = st["road"], st["belt"]
    if work > 0.05 and not (jam and st["reject"] < 8):
        each = 0.5
        place = (belt - st["moved"] * each / (0.5 if jam and odd else 1)) % each
        cube_ = (place > 0.10) & (place < 0.40)
        new = np.clip(1 - np.abs(belt - 0.25) * 3, 0, 1) * st["stamp"]
        paint = c["misfit"] if jam else c["product"]
        rgb[road] += (cube_ * (0.62 + 0.3 * st["stamp"]) * work * (0.7 if jam else 1))[:, None] * paint
        rgb[road] += (cube_ * new)[:, None] * c["spark"] * 0.7

    # --- the blueprint
    if calm > 0.02:
        grow = 0.78 + 0.3 * min(1.0, st["wind"] / 60)
        p = turned(st["xyz"], st["turn"] * 0.10, 0.5 + 0.3 * np.sin(st["turn"] * 0.05), st["turn"] * 0.06)
        d = box(p, 1.02 * grow, 1.02 * grow, 1.02 * grow)
        rgb += (skin(d, 0.055) * calm * (0.35 + 0.65 * ear.voice))[:, None] * c["product"]

    # --- misfits, one for every growl
    if jam and st["reject"] > 0.6 and (h.note or ear.kick) and st["wait"] > 0.42:
        st["wait"] = 0.0
        for _ in range(3 if st["reject"] < 1.7 else 2):
            i = st["next"] = (st["next"] + 1) % MANY
            st["age"][i] = 0.0
            st["ways"][i] = rng.integers(len(WAYS))
            st["size"][i] = rng.uniform(0.2, 0.55, 3) * f.knob["misfits"]
            st["spin"][i] = rng.uniform(-1.6, 1.6, 3)
    st["age"] += beats
    lump = np.zeros(len(rgb), np.float32)
    for i in np.flatnonzero(st["age"] < 2.4):
        a = st["age"][i]
        px = st["near"][st["ways"][i]]
        where = WAYS[st["ways"][i]] * (0.75 + 0.75 * (a / 2.4) ** 0.8) * 1.2
        p = turned(st["xyz"][px], *(st["spin"][i] * (0.6 + a)), at=where)
        wob = 1 + 0.35 * h.level * np.array([1, -0.6, 0.8])
        lump[px] = np.maximum(lump[px], inside(box(p, *(st["size"][i] * wob)), 0.02) * min(1.0, 3 * (2.4 - a)))
    rgb += (lump * (0.7 + 0.3 * h.level))[:, None] * c["misfit"]

    # --- REJECT
    r = st["reject"]
    if r < 9 or jam:
        slam = float(np.clip(r / 0.22, 0, 1)) ** 2
        force = 1.0 if r < 6 else 0.45 + 0.45 * ear.thump
        shake = 0.05 * np.exp(-r / 0.8) * np.sin(r * 30)
        bars = [1.0, -1.0] if st["kind"] else [1.0 if not odd else -1.0]
        for j, tilt in enumerate(bars):
            if j and r < 1:  # the second bar lands a beat later
                continue
            line = g.y - tilt * 0.62 * g.x - (1.6 * (1 - slam) + shake)
            bar = np.abs(line) < 0.2
            rgb *= np.where(np.abs(line) < 0.26, 0.0, 1.0)[:, None]
            rgb += (bar * force)[:, None] * c["reject"]
