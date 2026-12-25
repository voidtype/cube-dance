"""A nightcrawler, both kinds: a fat ringed earthworm wearing a miner's lamp, out after dark.

It lives on the beams. Every beat it heaves itself along like an inchworm, bunching and stretching,
and a swallowed lump runs from its tail to its head. It leaves wet slime that dries behind it.
The chopped up voice works the lamp: each chop whips the beam onto another corner of the cube,
low notes to the ground and high ones to the roof, then its iris snaps shut. In a chorus the same chop
also cuts the worm in two, and the halves crawl back together.

Intro: one small worm, one narrow beam, darkness. Breakdown: it curls up in a corner and the voice
opens pairs of eyes in the dark round it. Just before a chorus only the lamp is left. When the first one
lands the lamp goes to full beam from one corner and closes a notch each beat, while the worm bolts round
the frame. After the breakdown it has turned into a glow-worm, acid green, with a pink one hunting it: two
wide beams swing round the cube and the frame burns white where they cross. The last drop is the mother.
She is bigger than the cube, so all you see is her rings heaving through it, and she comes back.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Push That Feeling On (MK Dub Revisted Edit)", "artist": "Nightcrawlers", "bpm": 123.04, "seconds": 241}
SWATCHES = {"flesh": "#ff2850", "saddle": "#ff9a5c", "lamp": "#ffe08a", "glow": "#58ff1c", "belly": "#00d6a0",
            "slime": "#2436ff", "eyes": "#ff6a00", "cross": "#ffffff", "plum": "#b02cff"}
KNOBS = {"lamp": Knob(1.0, 0, 1.4), "crawl": Knob(1.0, 0.3, 2.0), "slime": Knob(0.8, 0, 1.2)}
PADS = {"bolt": Pad("fire", "flesh"), "look": Pad("fire", "lamp"), "glow-worm": Pad("toggle", "glow")}


class Worm:
    """Crawls from corner to corner. ``head`` counts edges along the path it has taken."""

    def __init__(self, cube, start):
        self.cube, self.rng = cube, cube.rng
        self.path = [start, start ^ 4]
        while len(self.path) < 8:
            self.path.append(self.turn())
        self.head = 6.5
        self.target = np.array(cube.corner_xyz[start ^ 7], float)
        self.look = self.target.copy()
        self.flare = 0.0

    def turn(self):
        """The next corner: never straight back, and somewhere it hasn't just been if it can."""
        here, back = self.path[-1], self.path[-2]
        ways = [here ^ b for b in (4, 2, 1) if here ^ b != back]
        fresh = [w for w in ways if w not in self.path[-6:]] or ways
        return int(fresh[self.rng.integers(len(fresh))])

    def crawl(self, edges):
        self.head += edges
        while self.head >= len(self.path) - 1:
            self.path.append(self.turn())
        while len(self.path) > 9 and self.head > 7:
            self.path.pop(0)
            self.head -= 1

    @property
    def nose(self):
        i = min(int(self.head), len(self.path) - 2)
        a, b = self.cube.corner_xyz[self.path[i]], self.cube.corner_xyz[self.path[i + 1]]
        return a + (b - a) * (self.head - i)

    def body(self, length, lump, n, cut=0.5, gap=0.0):
        """How bright its rings are, and how far each light is behind the head (0-1, 9 off it)."""
        skin, back = np.zeros(n, np.float32), np.full(n, 9.0, np.float32)
        top = min(int(self.head), len(self.path) - 2)
        for i in range(max(0, int(self.head - length)), top + 1):
            who, along = self.cube.route(self.path[i], self.path[i + 1])
            gone = self.head - i - along
            on = (gone >= 0) & (gone <= length)
            who, gone = who[on], gone[on] / length
            rings = gone * 11 % 1.0 < 0.68  # squash and stretch with the body
            fat = np.clip(1 - np.abs(gone - lump) * 7, 0, 1)
            lit = np.where(rings, 0.62 + 0.38 * fat, 0.5 * fat)
            if gap > 0.02:  # chopped: a black hole with two raw ends
                off = np.abs(gone - cut)
                lit = np.where(off < gap, 0, np.where(off < gap + 0.05, 1, lit))
            skin[who] = np.maximum(skin[who], lit)
            back[who] = np.minimum(back[who], gone)
        return skin, back


def beam(xyz, nose, look, tight):
    """A hard-sided cone from a lamp towards a point. ``tight`` is the cosine of its half angle."""
    way = look - nose
    way = (way / (np.linalg.norm(way) + 1e-6)).astype(np.float32)
    v = xyz - nose.astype(np.float32)
    far = np.sqrt(np.einsum("ij,ij->i", v, v)) + 1e-6
    return np.clip((v @ way / far - tight) * 90, 0, 1).astype(np.float32)


def full_beam(cube, corner, age):
    """First drop: one lamp, wide open, and every beat it closes a notch and swings over."""
    step = int(age)
    look = -cube.corner_xyz[corner] if step == 0 else cube.corner_xyz[corner ^ (7, 6, 3, 5)[step]]
    return beam(cube.xyz, cube.corner_xyz[corner] * 0.93, look, (0.84, 0.87, 0.91, 0.95)[step])


def crossfire(cube, corner, age):
    """Second drop: two lamps side by side, each aimed past the other. They move on every beat."""
    one = corner ^ (0, 5, 3, 6)[int(age) % 4]
    two = one ^ (1, 4, 2, 1)[int(age) % 4]
    c = cube.corner_xyz
    return [beam(cube.xyz, c[i] * 0.93, -c[i], 0.84) for i in (one, two)]


def mother(along, beat, turns):
    """Last drop: rings of a worm too big to see. Returns what's lit, and each light's ring number."""
    heave = turns + 1 - (1 - min(1.0, beat * 1.6)) ** 3
    at = along / 0.95 - 0.5 * heave
    ring = np.floor(at).astype(int)
    return (at - ring < 0.36).astype(np.float32), ring % 3


def setup(cube):
    # Two eyes on each corner, on the pair of flat beams either side of it
    eyes = []
    for c in range(8):
        pair = [cube.route(c, c ^ b) for b in (4, 1)]
        eyes.append((np.concatenate([w for w, _ in pair]), np.concatenate([p for _, p in pair])))
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "at": Place(cube),
            "worms": [Worm(cube, 0), Worm(cube, 7), Worm(cube, 5)], "trail": np.zeros(cube.n, np.float32),
            "eyes": eyes, "open": np.zeros(8), "bolt": 9.0, "beat": 0.0, "size": 0.6, "curl": 0.0, "who": 0, "fresh": True,
            "act": 0, "from": 0, "gap": 0.0, "cut": 0.5, "scene": 0, "mum": 99.0, "turns": 0,
            "along": cube.xyz @ np.array([0.62, 0.55, 0.56], np.float32)}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, xyz, n = st["hero"], f.cube.xyz, f.cube.n
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st["trail"][:] = 0
        st["open"][:] = 0
        st["bolt"], st["fresh"], st["mum"] = 9.0, True, 99.0
    alive = min(1.0, 3 * f.energy)
    st["beat"] = 0.0 if s.ear.beat else min(4.0, st["beat"] + beats)
    st["turns"] += bool(s.ear.beat)
    st["mum"] += beats
    # An opening chorus with no breakdown before it still gets its bolt, on a beat
    first = st["fresh"] and s.drops == 0 and s.opened >= 16 and s.storm > 0.5 and s.ear.beat
    if s.drop or first or f.pad["bolt"].pressed:
        st["bolt"], st["fresh"] = 0.0, False
        # Which entrance: by the drops heard so far. The pad takes them in turn.
        st["act"] = min(3, max(1, s.drops)) if s.drop or first else st["act"] % 3 + 1
        gaps = np.linalg.norm(f.cube.corner_xyz - st["worms"][0].nose, axis=1)
        st["from"], st["size"], st["beat"] = int(gaps.argmin()), 2.2, 0.0
        if st["act"] == 3:
            st["mum"] = -beats
        st["open"][:] = 0
        st["trail"][:] = 0
    else:
        st["bolt"] += beats
    bolt = float(np.clip((8 - st["bolt"]) / 3, 0, 1))
    calm = s.drive < 0.5 and s.calm > 3 and not bolt
    st["curl"] += (calm - st["curl"]) * (1 - np.exp(-beats / 2))
    curl = st["curl"]
    green = s.drops >= 2 or f.pad["glow-worm"].active
    scene = s.scene % 4
    if s.scene != st["scene"]:
        # The mother passes under again, at the start of every other scene
        if s.drops >= 3 and s.storm > 0.5 and s.scene % 2 == 0 and st["bolt"] > 16:
            st["mum"] = 0.0
        st["scene"] = s.scene
    looming = st["mum"] < (8 if st["bolt"] < 9 else 6)
    # How many are out, and how long they are
    count = 1
    if s.storm > 0.5 and not bolt:
        count = (3 if s.drops >= 3 and scene % 2 else 2) if green else (1, 2, 1, 2)[scene]
    big = 0.6 if s.storm < 0.5 else ((1.2, 0.8, 1.7, 1.0)[scene] if count < 3 else 0.7)
    big = 2.2 if bolt else big
    st["size"] += (big - st["size"]) * (1 - np.exp(-beats / 0.8))

    # Heave: the head reaches out on the beat, and the tail catches up after it
    heave = np.exp(-st["beat"] / 0.28)
    reach = 1 + 0.35 * np.sin(np.pi * np.clip(st["beat"], 0, 1))
    pace = (0.20 + 0.16 * s.storm) * (0.25 + 2.9 * heave) * (1 - curl) * (0.15 + 0.85 * s.drive) + 1.15 * bolt
    length = max(0.3, st["size"] * reach * (1 - 0.45 * curl))
    lump = 1.1 - 1.2 * min(1.0, st["beat"])

    note = h.note or f.pad["look"].pressed
    if note:
        st["who"] = (st["who"] + 1) % count
        st["cut"], st["gap"] = 0.3 + 0.4 * h.pitch, 0.17 * (s.storm > 0.5 and not bolt)
    st["gap"] *= np.exp(-beats / 0.45)
    st["trail"] *= np.exp(-beats / (1.6 if bolt else 0.7))
    pool, worms = [], np.zeros(n, np.float32)
    coats = ((c["glow"], c["belly"]), (c["flesh"], c["saddle"]), (c["plum"], c["flesh"])) if green else (
        (c["flesh"], c["saddle"]), (c["plum"], c["flesh"]), (c["glow"], c["belly"]))
    for i, w in enumerate(st["worms"][:count]):
        w.crawl(pace * beats * k["crawl"] * (1 if i == 0 else 0.85))
        skin, back = w.body(length, lump, n, st["cut"], st["gap"] if i == st["who"] % count else 0)
        st["trail"] = np.maximum(st["trail"], (back < 1) * (1.0 if bolt else 0.55))
        coat, band = coats[i]
        worms = np.maximum(worms, skin)
        saddle = (back > 0.24) & (back < 0.42)
        lit = skin * (0.75 + 0.25 * s.drive) * (1 - 0.35 * h.shine * (1 - bolt)) * alive
        rgb += lit[:, None] * np.where(saddle[:, None], band, coat)
        # The voice whips the lamp to another corner, as high as the note is
        if note and i == st["who"]:
            level = 1 if h.pitch > 0.45 else -1
            cs = f.cube.corner_xyz
            gap = np.linalg.norm(cs - w.nose, axis=1)
            old = np.linalg.norm(cs - w.target, axis=1) < 0.1
            ok = np.flatnonzero((gap > 1.5) & ~old & (np.sign(cs[:, 1]) == level))
            if not len(ok):
                ok = np.flatnonzero((gap > 1.5) & ~old)
            w.target = np.array(cs[ok[f.cube.rng.integers(len(ok))]], float)
            w.flare = 1.0
        w.look += (w.target - w.look) * (1 - np.exp(-f.dt / 0.045))
        w.flare = max(0.0, w.flare * np.exp(-beats / 0.9))
        # The iris shuts as the chop dies away: narrower, not hazier
        power = max(w.flare, 0.8 * h.level * h.on)
        wide = (0.935 if s.storm > 0.5 else 0.95) + 0.05 * (1 - power)
        pool.append(beam(xyz, w.nose * 0.93, w.look, wide) * (0.45 + 0.65 * power if power > 0.3 else 0.0))

    # Slime, only where no body is lying on it now
    wet = st["trail"] * (st["trail"] > (0.45 if bolt else 0.36)) * (rgb.max(axis=1) < 0.05) * k["slime"] * alive
    rgb += (wet * (0.8 if bolt else 0.5))[:, None] * (c["belly"] if green else c["slime"])

    # Something is watching: a pair of eyes for each chop while it's curled up
    if h.note and curl > 0.4:
        st["open"][f.cube.rng.integers(8)] = 1.0
    st["open"] *= np.exp(-beats / 2.5)
    for (who, along), up in zip(st["eyes"], st["open"]):
        if up * curl > 0.04:
            lids = np.abs(along - 0.27) < 0.075 * min(1.0, 2.5 * up)
            rgb[who] += (lids * curl * min(1.0, 1.6 * up))[:, None] * c["eyes"]
    rgb *= s.light
    hush = s.togo < 1 and not bolt  # one beat with only the lamp left
    if hush:
        rgb[:] = 0

    # The entrances: hard on for most of each beat, then black
    age = st["bolt"]
    gate = alive * (age % 1.0 < 0.7)
    if age < 4 and st["act"] == 1:
        wide = full_beam(f.cube, st["from"], age) * gate
        rgb *= (1 - wide)[:, None]
        rgb += wide[:, None] * (c["cross"] if age < 0.7 else c["lamp"])
    elif age < 6 and st["act"] == 2:
        one, two = crossfire(f.cube, st["from"], age)
        both = np.minimum(one, two) * gate
        rgb *= (1 - np.maximum(one, two) * gate)[:, None]
        rgb += ((one * gate - both)[:, None] * c["glow"] + (two * gate - both)[:, None] * c["flesh"]
                + both[:, None] * c["cross"])
    if looming:
        lit, ring = mother(st["along"], st["beat"], st["turns"])
        coat = np.stack((c["flesh"], c["saddle"], c["plum"]))[ring]
        if st["mum"] < 0.7:
            coat = np.where((ring == 2)[:, None], c["flesh"], c["cross"])
        rgb *= 0.0 if st["mum"] < 2 else 0.25
        rgb = np.maximum(rgb, (lit * alive)[:, None] * coat, out=rgb)

    # The beams go on top. Where two cross, white.
    shine = k["lamp"] * s.hero_light * alive * (1 - 0.45 * curl) * (0 if hush or looming else 0.4 if bolt else 1)
    pool = [p * (1 - 0.85 * (worms > 0)) for p in pool]  # it can't light its own back
    for p in pool:
        rgb *= (1 - 0.8 * np.minimum(1, p * shine))[:, None]
    for p in pool:
        rgb += (p * shine)[:, None] * c["lamp"]
    if len(pool) > 1:
        both = np.minimum(pool[0], pool[1])
        rgb += (2 * both * shine)[:, None] * c["cross"]
    # and the lamp itself, always lit
    for w in st["worms"][:count]:
        bulb = np.square(xyz - w.nose.astype(np.float32)).sum(axis=1) < 0.13**2
        rgb[bulb] = c["cross"] * alive * max(s.hero_light, 0.8 * hush)
    np.clip(rgb, 0, 1, out=rgb)
