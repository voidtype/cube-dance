"""Metallic beetles live on a dusty frame. Each is a white-hot head, a black neck and a hard, glinting
shell that waddles along the edges; it eats the dust it walks over and leaves a clean black track.

The hero is the squelching bass: on every growl the wing cases split open and amber wings show between.
Kicks are footsteps (nobody moves far without one). A snare makes them all bolt the other way, then they
turn round and gather again. Intro: one big beetle alone in the dust, later joined by others. Breakdown:
they fall asleep where they stand, only blinking eyes, while new dust sifts down and one insomniac wanders.
First drop: the whole nest bursts out of one corner. Then the cube itself is a beetle, with the top square
as its wing cases and the posts as marching legs; then dung beetles push striped balls; then a column on parade.
Second drop: two rival nests, emerald and copper, burst from opposite corners and march through each other.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dusty Bugs", "artist": "Opiuo/Vorso", "bpm": 115, "seconds": 308}
SWATCHES = {"emerald": "#00ff6a", "violet": "#6a18ff", "copper": "#ff4a10", "wing": "#ffb020",
            "head": "#f2fff0", "dust": "#a8622a"}
KNOBS = {"dust": Knob(1.0, 0, 2), "pace": Knob(1.0, 0.3, 2)}
PADS = {"scare": Pad("fire", "head"), "wings": Pad("hold", "wing")}
RING = (0, 1, 3, 2, 6, 7, 5, 4)  # a way round all eight corners
MANY = 10


class Bug:
    def __init__(self, i, rng):
        self.i, self.a = i, int(rng.integers(8))
        self.b = self.a ^ int(rng.choice([1, 2, 4]))
        self.before = self.b ^ int(rng.choice([d for d in (1, 2, 4) if d != self.a ^ self.b])) ^ self.a ^ self.b
        self.along, self.size, self.blink = float(rng.random()), 0.0, float(rng.random())

    def turn(self, rng):
        way = self.a ^ self.b
        self.a, self.b, self.along = self.b, self.a, 1 - self.along
        self.before = self.a ^ int(rng.choice([d for d in (1, 2, 4) if d != way]))

    def go(self, far, goal, rng):
        self.along += far
        if self.along >= 1:
            self.along %= 1.0
            ways = [d for d in (1, 2, 4) if self.b ^ d != self.a]
            good = [d for d in ways if d & (self.b ^ goal)]
            pick = good if good and rng.random() < 0.75 else ways
            self.before, self.a = self.a, self.b
            self.b = self.a ^ int(rng.choice(pick))


def setup(cube):
    at = Place(cube)
    side = np.zeros(cube.n, np.float32)
    for i, part in enumerate(cube.runs):
        side[part] = 1 if i % 2 else -1
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": at, "side": side,
            "bugs": [Bug(i, cube.rng) for i in range(MANY)], "dust": np.ones(cube.n, np.float32),
            "grit": np.clip((at.grain - 0.80) * 5, 0, 1), "wings": 0.0, "fright": 0.0, "nest": 0,
            "step": 0.0, "parade": 0.0, "wait": 0.0, "fall": 0.0, "feet": 0.0, "roll": 0.0,
            "steps": [np.abs(cube.xyz - c).sum(axis=1) / 2.6 for c in cube.corner_xyz]}


def draw(f, s, rgb, legs, size, wings, bug, light, asleep=0.0):
    """One beetle, its head at the front of legs[0] = (from, to, how far along)."""
    c = f.colour
    for start, end, head in legs:
        if head <= 0:
            continue
        idx, along = f.cube.route(start, end)
        d = (head - along) / size + 0.07 * s["side"][idx] * np.sin(s["step"] * np.pi + bug)  # it waddles
        on = np.flatnonzero((d > -0.1) & (d < 1.1))
        if not len(on):
            continue
        idx, d = idx[on], d[on]
        face = (d > 0) & (d < 0.16)
        shell = (d > 0.27) & (d < 1.0)
        u = (d - 0.27) / 0.73  # 0 at the shoulders, 1 at the tail
        split = np.abs(u - 0.5) < 0.40 * wings
        # Beetle metal: the colour slides along the back as it turns and as the wings lift
        sheen = 0.5 + 0.5 * np.sin(3.2 * u + 1.9 * bug + 0.8 * (start ^ end) + 1.5 * wings)
        first, second = (c["copper"], c["violet"]) if bug % 2 and s["rivals"] else (c["emerald"], c["violet"])
        deep = 0.3 if first is c["copper"] else 1.0  # copper beetles stay copper
        metal = first + (second - first) * (deep * np.square(sheen))[:, None]
        glint = np.clip(1 - np.abs(u - (0.5 + 0.5 * np.sin(0.5 * s["step"] + bug))) / 0.09, 0, 1)
        metal = metal * 0.62 + c["head"] * (0.6 * glint)[:, None]
        colour = np.where(split[:, None], c["wing"] * (0.5 + 0.9 * wings), metal)
        eye = 1.0 if asleep < 0.5 else float(np.sin(s["fall"] * 2.2 + 2.4 * bug) > -0.2)
        body = (shell * (1 - 0.93 * asleep))[:, None] * colour + (face * eye)[:, None] * c["head"] * 1.2
        rgb[idx] = np.maximum(rgb[idx], (body * light).astype(np.float32))
        s["dust"][idx[(d > 0) & (d < 1)]] *= 0.6 if asleep < 0.5 else 1


def render(f, rgb):
    st, h, g, c, rng = f.state, f.state["hero"], f.state["at"], f.colour, f.cube.rng
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats, bugs = dt / s.span, st["bugs"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["dust"][:] = 1
        st["fright"] = st["wings"] = 0.0
    calm = s.drive < 0.5 and s.calm > 3 and s.since > 4
    raging = s.storm > 0.45
    second = s.drops >= 2
    st["rivals"] = second

    # The bass lifts the wing cases. They snap open on a note and close between
    lift = max(h.level * h.level * (0.35 + 0.65 * np.exp(-h.since / (0.6 * s.span))), f.pad["wings"].held)
    st["wings"] += (lift - st["wings"]) * (1 - np.exp(-dt / (0.02 if lift > st["wings"] else 0.10)))
    wings = float(st["wings"])

    # Which scene of the drop: nest, giant, dung balls, parade
    scene = (((0, 3, 1, 2, 0, 3) if second else (0, 1, 3, 2))[s.scene % (6 if second else 4)]) if raging else -1

    # Footsteps: a shove on each kick, then a trundle
    walk = f.knob["pace"] * alive * (0.18 + 0.85 * ear.thump * s.drive) * (0.35 if calm else 1)
    st["step"] = (st["step"] + 6 * walk * beats) % (4 * np.pi)
    st["fall"] = (st["fall"] + 0.5 * beats) % (200 * np.pi)
    st["wait"] -= beats
    scare = f.pad["scare"].pressed or ear.snap and st["wait"] < 0 and not calm
    if scare:
        st["wait"], st["fright"] = 1.5, 1.0
    if ear.beat and ear.beats % 16 == 0:
        st["nest"] = int(rng.integers(8))
    if s.drop:
        st["nest"], st["fright"] = int(rng.integers(8)), 1.0
        for b in bugs:  # everybody out of one corner, or two for the rivals
            b.a = st["nest"] ^ (7 if second and b.i % 2 else 0)
            b.b = b.a ^ (1, 2, 4)[(b.i // 2 if second else b.i) % 3]
            b.before, b.along = b.a ^ (2, 4, 1)[b.i % 3], 0.05 + 0.28 * (b.i // (6 if second else 3))
    st["fright"] *= np.exp(-beats / 0.45)
    fright = st["fright"]

    # Dust settles slowly, quickly in a breakdown
    st["dust"] += (1 - st["dust"]) * (1 - np.exp(-beats / (6 if calm else 14)))
    quiet = 0.10 if raging else 0.20
    rgb += c["dust"] * (st["dust"] * st["grit"] * quiet * alive * f.knob["dust"])[:, None]
    if calm:  # and is seen falling, in little clumps
        fall = (1.4 * g.up + 0.35 * st["fall"] * (0.6 + 0.8 * g.lane) + 7 * g.lane) % 1.0
        rgb += c["dust"] * ((fall < 0.09) * (g.lane < 0.5) * g.post * 0.9 * alive)[:, None]
    if s.since < 3.5:  # the burst blows the dust off: a hard front running down every edge
        far = st["steps"][st["nest"]]
        if second:
            far = np.minimum(far, st["steps"][st["nest"] ^ 7])
        gap = 1.05 * s.since - far
        rgb += c["wing"] * ((np.abs(gap) < 0.10) * 0.9 + (gap > 0) * (gap < 0.6) * st["grit"] * 0.7)[:, None]
        st["dust"][gap > 0] = 0
    rgb *= s.light

    light = max(alive, 0.12) * s.hero_light
    if ear.beat:
        st["feet"] += 1
    if scene == 1:  # the cube is the beetle. It turns a quarter every two bars
        turn = int(ear.beats // 8 % 4)
        x, z = ((g.x, g.z), (g.z, -g.x), (-g.x, -g.z), (-g.z, g.x))[turn]
        roof = g.y > 0.86
        gape = 0.06 + 0.86 * wings
        case = roof & (np.abs(x) > gape)
        sheen = 0.5 + 0.5 * np.sin(2.6 * z + 1.6 * np.abs(x) + 2.5 * wings + 0.4 * st["step"])
        rgb += (c["emerald"] + (c["violet"] - c["emerald"]) * sheen[:, None]) * (case * 0.75 * light)[:, None]
        rgb += c["wing"] * ((roof & ~case) * wings * 1.2 * light)[:, None]
        # Legs: one diagonal pair is down while the other is drawn up
        down = (x * z > 0) == (int(st["feet"]) % 2 == 0)
        reach = np.where(down, 0.95 * ear.thump, 0.22)
        rgb += c["copper"] * ((g.post | (g.corner & ~roof)) * (g.up < reach) * (g.up < 0.85) * (0.8 * light))[:, None]
        eyes = g.corner & (z > 0.75) & (g.y < 0.86) & (g.y > 0.5)
        rgb += c["head"] * (eyes * (0.35 + 0.8 * fright) * light)[:, None]
        return
    if scene == 2:  # on parade, nose to tail. Startled, the column backs up
        st["parade"] = (st["parade"] + beats * walk * 0.9 * (1 - 3.5 * fright)) % 8
        for b in bugs[:8]:
            way = -1 if second and b.i % 2 else 1
            place = (b.i + way * st["parade"]) % 8
            n, head = int(place), place % 1.0
            if way > 0:
                p, q, r = RING[n], RING[(n + 1) % 8], RING[n - 1]
            else:
                p, q, r, head = RING[(n + 1) % 8], RING[n], RING[(n + 2) % 8], 1 - head
            draw(f, st, rgb, ((p, q, head), (r, p, 1 + head)), 0.62, wings, b.i, light)
        return

    # Free bugs. How many, and how big
    if calm:
        count, size = 7, 0.42
    elif scene == 3:
        count, size = (4 if second else 3), 0.42
    elif raging:
        count, size = MANY, 0.52
    else:  # the intro starts with one big one
        count = 1 + min(4, s.opened // 16) if not s.drops else 4
        size = 0.85 if count == 1 else 0.62
    st["roll"] += beats * walk * 5
    for b in bugs:
        b.size += ((size if b.i < count else 0.0) - b.size) * (1 - np.exp(-beats / 0.5))
        if b.size < 0.06:
            continue
        sleeping = calm and b.i > 0
        if scare and scene != 3 and rng.random() < 0.8:
            b.turn(rng)
        goal = st["nest"] ^ (7 if second and b.i % 2 else 0)
        if not sleeping:
            b.go(min(0.3, beats * (walk * (0.8 + 0.08 * b.i) + 1.5 * fright)), goal, rng)
        if scene == 3:  # a striped ball rolled along in front
            p, q = f.cube.corner_xyz[b.a], f.cube.corner_xyz[b.b]
            r = 0.50 + 0.22 * wings
            off = f.cube.xyz - (p + (q - p) * min(1.0, b.along + 0.24))
            near = np.flatnonzero(np.square(off).sum(axis=1) < r * r)
            v = off[near] @ ((q - p) / 2.6)
            stripe = np.sin(v * 13 - st["roll"] - b.i) > -0.1
            rgb[near] = np.where(stripe[:, None], c["copper"] * 1.0, c["dust"] * 0.10) * light
        draw(f, st, rgb, ((b.a, b.b, b.along), (b.before, b.a, 1 + b.along)), b.size, wings, b.i, light,
             float(sleeping))
