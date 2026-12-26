"""A novelty factory stamping out identical hits. A grey press slams down the frame on every kick, and
the same cyan crate rolls out along the floor, and the same, and the same. When the beat stops, the
blueprint of that one crate turns in the air while the front posts fill with steel, wound up a notch at a time.
At the drop the buyer's red REJECT shutter slams across the top and the press jams crooked, chewing on
every kick, while misshapen lime crates squirt out of the gap below it. The second time the shutter comes
in from both sides and the lime ones burst out of the middle, up as well as down.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, inside, skin, turned

API = 1
SONG = {"title": "EDM Trend Machine", "artist": "Knife Party", "bpm": 124.0, "seconds": 305}
SWATCHES = {"steel": "#8fa4c0", "product": "#00d0ff", "reject": "#ff0810", "misfit": "#95ff00", "spark": "#ffffff"}
KNOBS = {"misfits": Knob(1.0, 0.5, 1.5)}
PADS = {"reject": Pad("fire", "reject")}
MANY = 6


class Weight:
    """Hears the full bass arrive after a lighter stretch. ``on`` while it lasts, ``low`` beats without it.

    A drop has a breath just before it, so it's believed at once. With no breath it may be one lonely boom:
    then it has to stay loud for a beat first."""

    def __init__(self, start=24, rest=12, loud=0.03):
        self.start, self.rest, self.loud = start, rest, loud
        self.fast = self.mean = self.crest = self.peak = self.heard = self.low = self.gone = self.top = self.most = 0.0
        self.on = self.drop = False
        self.drops, self.long, self.since = 0, 0, 999.0
        self.near = self.far = 0.0
        self.breath, self.maybe, self.held = 9.0, 0.0, 0.0

    def hear(self, f, beats):
        self.drop = False
        if f.discontinuity:
            self.on, self.low, self.heard, self.gone, self.since = False, 0.0, 0.0, 0.0, 999.0
            self.fast = self.mean = self.crest = self.near = self.far = self.maybe = 0.0
        wave = f.audio.wave
        if wave is None or len(wave) < 64 or beats <= 0:
            return self
        total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
        bass = float(np.sqrt(np.square((total[24:] - total[:-24]) / 24).mean()))
        loud = float(np.sqrt(np.square(np.asarray(wave)).mean()))
        self.near += (loud - self.near) * (1 - np.exp(-beats / 0.35))
        self.far += (self.near - self.far) * (1 - np.exp(-beats / 8))
        self.breath = 0.0 if self.near < 0.80 * self.far else self.breath + beats
        self.fast += (bass - self.fast) * (1 - np.exp(-beats / (0.08 if bass > self.fast else 0.5)))
        self.mean += (self.fast - self.mean) * (1 - np.exp(-beats / 3))
        self.heard += beats * (bass > 0.004)
        self.since = min(999.0, self.since + beats)
        full = self.mean > 0.62 * max(self.peak, 0.9 * self.top * self.on) and self.mean > 0.02
        self.gone = 0.0 if full else self.gone + beats
        self.low = self.low + beats if self.gone > 3 or not self.on else 0.0
        leap = self.fast > 1.25 * self.crest and self.fast > self.loud
        sure = False
        if self.maybe > 0:
            self.maybe += beats
            self.held += bass * beats / 0.4 * (self.maybe > 0.6)
            if self.maybe > 1.0:
                sure, self.maybe = self.held > 0.62 * max(self.peak, self.most) and self.heard > self.start, 0.0
        elif (not self.on and self.heard > self.start and self.low > self.rest and leap and self.mean < 0.5 * max(self.peak, self.fast)
              and self.fast > max(0.8 * self.peak, 0.62 * self.most)):
            sure = self.breath < 1.5
            if not sure:
                self.maybe, self.held = 1e-6, 0.0
        if sure:
            self.on = self.drop = True
            self.drops += 1
            self.low = self.gone = self.since = 0.0
            self.top = self.fast
        self.top = max(self.top, self.crest)
        self.most = max(self.most * np.exp(-beats / 2000), self.crest)
        if self.on and self.gone > (5 if self.since < 28 else 14) and self.since > 8:
            self.on = False
            self.long += self.since > 40
        self.crest = max(self.crest * np.exp(-beats / 24), self.crest + (self.fast - self.crest) * (1 - np.exp(-beats / 0.5)))
        self.peak = max(self.peak * np.exp(-beats / 2000), self.peak + (self.mean - self.peak) * (1 - np.exp(-beats / 4)))
        return self


def setup(cube):
    at = Place(cube)
    belt = np.full(cube.n, -9.0, np.float32)
    ring = [1, 5, 4, 0]
    for i, a in enumerate(ring):
        px, p = cube.route(a, ring[(i + 1) % 4])
        belt[px] = i + p
    floor = at.y < -0.72
    road = np.flatnonzero((belt > -5) & floor)
    upper = np.flatnonzero(~floor)
    xyz = np.asarray(cube.xyz, np.float32)
    # The lights a misfit can touch from each of the four places it can come out, in order along x
    reach = {}
    for rise in (-1, 1):
        for deep in (-1, 1):
            px = np.flatnonzero((xyz[:, 1] * rise > 0.1) & (xyz[:, 2] * deep > 0.5))
            px = px[np.argsort(xyz[px, 0])]
            reach[rise, deep] = px, xyz[px], xyz[px, 0]
    way = np.stack((at.x + at.y + 0.8 * at.z, at.y - np.abs(at.x) + 0.8 * at.z), 1)[upper].astype(np.float32) * 2.2
    return {"reach": reach, "out": [(-1, 1)] * MANY, "stripes": way, "ux": at.x[upper], "uy": at.y[upper],
            "tall": ((np.abs(at.x) > 0.72) & (at.z > 0.72)).astype(np.float32)[upper], "dim": np.where(at.z > 0, 1.0, 0.6).astype(np.float32)[upper], "hero": Hero("bass", 50, 260), "score": Score(fade=False), "weight": Weight(),
            "road": road, "belt": belt[road], "upper": upper, "xyz": xyz, "rng": cube.rng,
            "front": np.where(at.z > 0, 1.0, 0.6).astype(np.float32), "step": 0, "moved": 0.0, "hit": 9.0,
            "stamp": 0.0, "bite": 0.0, "slam": 99.0, "kind": 0, "turn": 0.0, "wind": 0.0, "next": 0, "wait": 9.0,
            "side": 1, "lean": 1.0, "leaned": 1.0, "from": np.zeros((MANY, 3)), "way": np.zeros((MANY, 3)),
            "age": np.full(MANY, 9.0), "size": np.ones((MANY, 3)), "spin": np.zeros((MANY, 3))}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, dt / s.span, st["rng"]
    w = st["weight"].hear(f, dt * SONG["bpm"] / 60)
    if f.discontinuity:
        st.update(slam=99.0, wind=0.0, hit=9.0)
        st["age"][:] = 9
    for name in ("slam", "hit", "turn", "wait"):
        st[name] += beats
    if w.drop or f.pad["reject"].pressed:
        st["slam"], st["kind"] = 0.0, w.long % 2
        st["age"][:] = 9
    jam = w.on or st["slam"] < 8
    work = float(np.clip((w.mean / max(w.peak, 1e-3) - 0.3) / 0.3, 0, 1)) if not jam else 1.0
    if ear.beat:
        st["step"] += 1
        st["stamp"], st["hit"] = 0.45 + 0.55 * max(work, ear.thump), 0.0
    if ear.kick:
        st["bite"] = 1.0
    st["stamp"] *= np.exp(-beats / 0.3)
    st["bite"] *= np.exp(-beats / 0.4)
    st["moved"] += (st["step"] - st["moved"]) * (1 - np.exp(-beats / 0.10))
    front = st["front"]

    # --- the floor: always the same crate, two to an edge, one step a beat
    road, belt = st["road"], st["belt"]
    place = (belt - st["moved"] * 0.25) % 0.5
    crate = (place > 0.07) & (place < 0.38)
    glow = crate * (0.42 + 0.5 * st["stamp"]) * (0.16 if jam else 1.0) * front[road]
    rgb[road] += glow[:, None] * c["product"]
    if not jam:
        fresh = crate * (np.abs(belt - 0.5) < 0.22) * st["stamp"] ** 2
        rgb[road] += (0.6 * fresh)[:, None] * c["spark"]

    upper = st["upper"]
    x, y, dim = st["ux"], st["uy"], st["dim"]
    if not jam:
        # --- the press: a thick plate that drops on every beat, hung from its housing along the top
        up = 1 - np.exp(-st["hit"] / 0.25)
        fall = np.clip((f.audio.beat - 0.8) / 0.2, 0, 1) ** 2
        plate = -0.52 + 1.25 * up * (1 - fall)
        st["wind"] = st["wind"] + beats if work < 0.5 else 0.0
        notch = -0.6 + 1.5 * (np.floor(st["wind"]) % 32) / 32
        plate = work * plate + (1 - work) * notch
        steel = (np.abs(y - plate) < 0.17) * (0.45 + 0.55 * st["stamp"])
        steel = np.maximum(steel, (y > 0.8) * (0.06 + 0.55 * st["stamp"]) * work)
        rgb[upper] += (steel * dim)[:, None] * c["steel"]
        if work < 0.95:  # the front posts fill up with steel, a notch a beat
            wound = (y < notch) * st["tall"] * (1 - work) * (0.30 + 0.28 * st["stamp"])
            rgb[upper] += wound[:, None] * c["steel"]
        teeth = (np.abs(y - plate + 0.2) < 0.045) * st["stamp"]
        rgb[upper] += (teeth * dim)[:, None] * c["spark"]
        # --- the blueprint of the one crate it knows
        if work < 0.95:
            size = 1.18 + 0.09 * np.sin(st["turn"] * 0.1)
            p = turned(st["xyz"], st["turn"] * 0.09, 0.45 + 0.35 * np.sin(st["turn"] * 0.05), st["turn"] * 0.055)
            line = skin(box(p, size, size, size), 0.19) * front ** 2
            rgb += (line * (1 - work) * (0.42 + 0.33 * ear.voice + 0.15 * st["stamp"]))[:, None] * c["product"]
        rgb *= 0.85
        return

    # --- REJECT: a hazard-striped shutter with a crooked jaw that bites on every kick
    r = st["slam"]
    shut = float(np.clip(r / 0.2, 0, 1)) ** 2
    if ear.snap and st["wait"] > 0.4:
        st["lean"] = -st["lean"]
    st["leaned"] += (st["lean"] - st["leaned"]) * (1 - np.exp(-beats / 0.12))
    bite = st["bite"] + 0.12 * np.exp(-r) * np.sin(r * 25)
    if st["kind"] == 0:
        depth = y - (1.5 - shut * (1.25 + 0.55 * bite) + 0.34 * st["leaned"] * x)
    else:
        depth = np.abs(x) - (1.4 - shut * (0.55 + 0.4 * bite) + 0.25 * st["leaned"] * y)
    stripe = (st["stripes"][:, st["kind"]] - 0.25 * st["turn"]) % 1.0 < (0.62 if r > 1 else 0.85)
    force = 1.0 if r < 2 else 0.55 + 0.45 * st["bite"]
    rgb[upper] += ((depth > 0) * stripe * force * dim)[:, None] * c["reject"]
    lip = (np.abs(depth) < 0.07) * (0.35 + 0.65 * st["bite"])
    rgb[upper] += (lip * dim)[:, None] * c["steel"]

    # --- misfits: no two alike, spat out of the gap by every growl
    if r > 0.2 and (h.note or ear.kick) and st["wait"] > 0.42:
        st["wait"] = 0.0
        for _ in range(2):
            i = st["next"] = (st["next"] + 1) % MANY
            st["side"] = side = -st["side"]
            rise = -1.0 if st["kind"] == 0 or rng.random() < 0.6 else 1.0
            deep = 1.0 if rng.random() < 0.8 else -1.0
            st["age"][i] = 0.0
            st["out"][i] = (int(rise), int(deep))
            st["from"][i] = (0.1 * side, 1.2 * rise, 1.2 * deep)
            st["way"][i] = (side * rng.uniform(0.9, 1.5), -rise * rng.uniform(0.0, 0.35), 0.0)
            st["size"][i] = rng.uniform(0.17, 0.42, 3) * f.knob["misfits"]
            st["spin"][i] = rng.uniform(-1.6, 1.6, 3)
    st["age"] += beats
    lump = np.zeros(len(rgb), np.float32)
    for i in np.flatnonzero(st["age"] < 2.2):
        a = st["age"][i]
        where = st["from"][i] + st["way"][i] * a ** 0.7
        px, near, line = st["reach"][st["out"][i]]
        cut = slice(*np.searchsorted(line, (where[0] - 0.75, where[0] + 0.75)))
        px = px[cut]
        p = turned(near[cut], *(st["spin"][i] * (0.6 + a)), at=where)
        wob = 1 + 0.4 * h.level * np.array([1, -0.6, 0.8])
        lump[px] = np.maximum(lump[px], inside(box(p, *(st["size"][i] * wob)), 0.02) * min(1.0, 3 * (2.2 - a)))
    px = np.flatnonzero(lump)
    lump = lump[px, None]
    rgb[px] = rgb[px] * (1 - lump) + lump * (0.7 + 0.3 * h.level) * c["misfit"]
