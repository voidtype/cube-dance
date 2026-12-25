"""Wind-up tin toys let loose on the truss. Every drum hit is a footstep, so nothing glides.

1. The toys. Hard little blocks of enamel paint with a brass key flickering round on their back. They
   waddle, left side then right side. Red walks on kicks, blue on snares, yellow on the clicks between.
   Two that meet bump, spark and turn round, and a corner can turn one back. The intro is a single
   red toy alone on a dark frame, and the others are let out one by one.
2. Winding. In the breakdown the toys run down and stop where they are. A giant butterfly key turns
   through the cube, a notch a beat, and a steel mainspring on the posts is wound tighter and tighter.
3. The drop. The lid of the toybox swings down through the frame, the spring lets go and every toy
   bolts from one corner. Then the scenes change: the free-for-all, a nose to tail parade that all
   turns about together, and the clockwork, two toothed wheels ratcheting on facing sides.
4. The second drop. The cube itself was a toy all along: it stamps its feet left and right, its two
   eyes blink on the snare and a great key turns in its back, with the small ones running over it.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, inside, turned

API = 1
SONG = {"title": "Boka", "artist": "Surusinghe", "bpm": 146, "seconds": 264}
SWATCHES = {"red": "#ff1a0a", "blue": "#00a8ff", "yellow": "#ffc400", "brass": "#ff7a10",
            "steel": "#2438ff", "spark": "#fff2d8"}
KNOBS = {"stride": Knob(1.0, 0.4, 1.8), "toys": Knob(1.0, 0.2, 1.0)}
PADS = {"bump": Pad("fire", "spark"), "wind": Pad("hold", "brass")}
LOOP = (0, 1, 3, 2, 6, 7, 5, 4)  # the parade's way round, up and down the frame
KINDS = ("red", "blue", "yellow")
HALF = (0.115, 0.085, 0.06)  # half a toy's length, in edges
STEP = (0.17, 0.21, 0.12)


class Toy:
    def __init__(self, i, start, end):
        self.kind = i % 3
        self.start, self.end, self.back = start, end, None
        self.along, self.owed, self.foot, self.key, self.lit = 0.5, 0.0, 1, i * 0.3, 0.0

    def turn(self):
        self.start, self.end, self.along, self.back = self.end, self.start, 1 - self.along, None


def setup(cube):
    routes = {}
    for a in range(8):
        for d in (1, 2, 4):
            idx, far = cube.route(a, a ^ d)
            off = cube.xyz[idx] - cube.corner_xyz[a]
            off = off[:, [j for j in range(3) if (4, 2, 1)[j] != d]]
            side = np.where(off[:, 0] * np.sign(cube.corner_xyz[a][0] or 1) > off[:, 1], 1.0, -1.0)
            routes[a, a ^ d] = idx, far.astype(np.float32), side.astype(np.float32)
    at = Place(cube)
    toys = [Toy(i, a, b) for i, (a, b) in enumerate(
        ((0, 1), (6, 4), (3, 7), (5, 1), (2, 3), (7, 6), (4, 0), (1, 3), (6, 2), (0, 2), (5, 7), (4, 5)))]
    return {"hero": Hero("drums"), "click": Hero("stab", 500, 2000), "score": Score(), "at": at,
            "routes": routes, "toys": toys, "sparks": [], "wound": 1.0, "turned": 0.0, "goal": 0.0,
            "coil": 0.0, "slip": 0.0, "march": 0.0, "way": 1, "stamp": [0.0, 0.0], "left": 0, "parade": False,
            "wheel": [np.arctan2(at.y, side) / TAU for side in (at.z, at.x)], "blink": 0.0, "idle": 0.0, "let": 0}


def spark(st, at, size=1.0):
    st["sparks"] = st["sparks"][-5:] + [[0.0, np.asarray(at, np.float32), size]]


def place(cube, toy):
    a, b = cube.corner_xyz[toy.start], cube.corner_xyz[toy.end]
    return a + (b - a) * toy.along


def walk(f, st, toys, dt, beats, wild):
    """Move the toys that are out. Corners and other toys turn them round."""
    rng = f.cube.rng
    for toy in toys:
        go = toy.owed * (1 - np.exp(-beats / 0.09))
        toy.owed -= go
        toy.along += go
        if toy.along >= 1:
            was, at = toy.start, toy.end
            if rng.random() < 0.25 and wild < 0.5:  # clonk
                toy.along = 0.99
                toy.turn()
                spark(st, f.cube.corner_xyz[at], 0.8)
            else:
                ways = [at ^ d for d in (1, 2, 4) if at ^ d != was]
                toy.back, toy.start, toy.end = was, at, ways[int(rng.integers(2))]
                toy.along -= 1
    if wild > 0.5:
        return
    for i, a in enumerate(toys):
        for b in toys[i + 1:]:
            if {a.start, a.end} != {b.start, b.end}:
                continue
            same = a.start == b.start
            gap = (b.along if same else 1 - b.along) - a.along
            if abs(gap) > HALF[a.kind] + HALF[b.kind] + 0.02:
                continue
            closing = gap > 0 if not same else True
            if closing:
                spark(st, (place(f.cube, a) + place(f.cube, b)) / 2)
                if not same:
                    a.turn(), b.turn()
                elif gap > 0:
                    a.turn()
                else:
                    b.turn()


def paint(f, st, rgb, toy, light, size=1.0):
    """One toy: a slanting block of paint, a dark gap, and the key turning behind it."""
    c, half = f.colour, HALF[toy.kind] * size * f.size
    legs = [(toy.start, toy.end, toy.along)]
    if toy.back is not None and toy.along < 0.4:
        legs.append((toy.back, toy.start, 1 + toy.along))
    blade = abs(np.cos(toy.key))
    for a, b, along in legs:
        idx, far, side = st["routes"][a, b]
        d = far - along
        body = np.abs(d - side * toy.foot * 0.035) < half
        key = np.abs(d + half + 0.085) < 0.012 + 0.04 * blade
        glow = light * (0.5 + 0.7 * toy.lit)
        rgb[idx] = np.where(body[:, None], c[KINDS[toy.kind]] * glow, rgb[idx])
        rgb[idx] += c["brass"] * (key * light * (0.25 + 0.6 * blade))[:, None]


def render(f, rgb):
    st, c, cube = f.state, f.colour, f.cube
    at, hero, score, toys = st["at"], st["hero"], st["score"], st["toys"]
    s = score.follow(f, hero)
    st["click"].hear(f.audio, s.ear, f.dt, s.span)
    ear, beats = s.ear, (0.0 if f.freeze else f.dt / s.span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["sparks"].clear()
        st.update(wound=1.0, coil=0.0, slip=0.0, idle=0.0, let=0)
    st["idle"] = st["idle"] + beats if ear.drive < 0.45 else 0.0
    st["let"] += ear.beat
    resting = st["idle"] > 4 and s.since > 8 and (s.drops > 0 or st["let"] > 60) or f.pad["wind"].held
    second = s.drops >= 2 and s.storm > 0.3
    scene = s.scene % 4 if s.storm > 0.4 and s.drops else 0

    # The drop: everyone back in one corner, and off
    if s.drop:
        for i, toy in enumerate(toys):
            toy.start, toy.end, toy.back = 5, 5 ^ (1, 2, 4)[i % 3], None
            toy.along, toy.owed = 0.02, 1.2 + 0.32 * i
        st["wound"], st["slip"] = 1.0, 1.0
        spark(st, cube.corner_xyz[5], 2.0)
    wild = float(s.since < 5)

    # --- footsteps -----------------------------------------------------------------------------
    st["wound"] += ((0.0 if resting else 1.0) - st["wound"]) * (1 - np.exp(-beats / (5.0 if resting else 0.5)))
    heard = (ear.kick, ear.snap, st["click"].note)
    many = min(12, 1 + st["let"] // 12) if not s.drops else 12 if scene == 0 else 5
    if s.storm < 0.4 and s.drops:
        many = 5
    if second:
        many = 7
    many = max(1, int(many * f.knob["toys"] + 0.5))
    out = toys[:many]
    for toy in toys:
        toy.lit *= np.exp(-beats / 0.45)
        toy.key += beats * 0.9 * st["wound"] + toy.owed * 1.5
        if heard[toy.kind] and beats and st["wound"] > 0.04:
            toy.owed = min(4.0, toy.owed + STEP[toy.kind] * f.knob["stride"] * st["wound"])
            toy.foot, toy.lit = -toy.foot, 1.0
    if f.pad["bump"].pressed:
        for toy in out:
            spark(st, place(cube, toy))
            toy.turn()
    parade = scene == 1 and not second
    if parade:
        if not st["parade"]:
            st["march"] = 0.0
        if ear.beat:
            st["march"] += 0.25 * st["way"]
            if ear.beats % 8 == 0:  # about turn
                st["way"] = -st["way"]
                for i in (0, 3, 6):
                    spark(st, place(cube, toys[i]), 0.8)
        for i, toy in enumerate(toys[:9]):
            goal = (st["march"] + i * 0.40) % 8
            here = (toy.loop if st["parade"] else goal)
            gap = (goal - here + 4) % 8 - 4
            toy.loop = (here + gap * (1 - np.exp(-beats / 0.09))) % 8
            leg = int(toy.loop) % 8
            a, b, along = LOOP[leg], LOOP[(leg + 1) % 8], toy.loop - int(toy.loop)
            toy.start, toy.end, toy.along = (a, b, along) if st["way"] > 0 else (b, a, 1 - along)
            toy.back = LOOP[(leg - 1) % 8] if st["way"] > 0 else LOOP[(leg + 2) % 8]
            toy.owed = 0.0
            if ear.beat:
                toy.foot, toy.lit = 1 if (ear.beats + i) % 2 else -1, 1.0
        out = toys[:9]
    elif beats:
        walk(f, st, out, f.dt, beats, wild)
    st["parade"] = parade

    # --- winding up ------------------------------------------------------------------------------
    if ear.beat or ear.kick and resting:
        st["goal"] += TAU / 8
    st["turned"] += (st["goal"] - st["turned"]) * (1 - np.exp(-beats / 0.07))  # a ratchet, not a motor
    rest = float(1 - st["wound"]) * alive
    st["coil"] = min(1.0, st["coil"] + beats / 48) if resting else st["coil"] * np.exp(-beats / 0.8)
    st["slip"] *= np.exp(-beats / 1.3)
    if rest > 0.05 and resting:
        p = turned(cube.xyz, yaw=st["turned"] + 0.4)
        out_ = np.abs(p[:, 0])
        # Two rounded wings with a hole in each, and a stem
        wing = np.hypot(out_ - 1.25, p[:, 1])
        key = np.maximum(np.maximum(wing - 1.42, 0.6 - wing), np.abs(p[:, 2]) - 0.5)
        rgb += c["brass"] * (inside(key) * rest * 0.5)[:, None]
    if st["coil"] > 0.02 and (resting or st["slip"] > 0.05):
        # More turns, thinner and closer, as it's wound. When it goes, it whips round the other way.
        turns = 1.0 + 6.0 * st["coil"]
        wire = (at.up * turns + at.around - st["turned"] / TAU + 5 * st["slip"]) % 1.0
        full = max(rest, st["slip"])
        rgb += (c["steel"] + c["blue"] * st["slip"]) * ((wire < 0.22) * at.post * full * (0.35 + 0.65 * st["coil"]))[:, None]

    # --- clockwork ---------------------------------------------------------------------------------
    if scene in (2, 3) and not second:
        wheel, axle = (st["wheel"][0], at.x) if scene == 2 else (st["wheel"][1], at.z)
        for sign, tint in ((1, "brass"), (-1, "steel")):
            teeth = (wheel * 8 + sign * st["turned"] * 4 / TAU) % 1.0 < 0.42
            face = axle * sign > 0.86
            rgb += c[tint] * (teeth * face * s.storm * (0.5 + 0.5 * ear.thump))[:, None]

    # --- the cube is the toy -------------------------------------------------------------------------
    if second:
        big = s.storm * min(1.0, s.since / 1.5)
        if ear.beat:
            st["left"] ^= 1
        st["blink"] = 1.0 if ear.snap else st["blink"] * np.exp(-beats / 0.25)
        for i, sign in enumerate((-1, 1)):
            up = float(st["left"] == i)
            st["stamp"][i] += (up - st["stamp"][i]) * (1 - np.exp(-beats / 0.10))
            sole = -0.98 + 0.75 * st["stamp"][i]
            foot = (np.abs(at.y - sole - 0.1) < 0.13) * (at.x * sign > 0.45)
            rgb += c["red"] * (foot * big * (0.55 + 0.45 * (1 - st["stamp"][i])))[:, None]
            eye = np.hypot(at.x - sign * 0.95, at.y - 0.92)
            lid = 0.30 * (1 - 0.85 * st["blink"])
            rgb += c["spark"] * ((eye < 0.36) * (np.abs(at.y - 0.92) < lid) * (at.z > 0.8) * big * 0.8)[:, None]
        # The key in its back. Its blades run out to the frame of that side
        a = st["turned"] * (1 if scene % 2 == 0 else -1)
        blade = np.abs(at.x * np.sin(a) - at.y * np.cos(a)) < 0.30
        rgb += c["brass"] * (blade * (at.z < -0.86) * big * 0.9)[:, None]
        if scene in (2, 3):  # and later its spring shows through its sides
            wire = (at.up * 3 + at.around + st["turned"] / TAU * 2) % 1.0 < 0.13
            rgb += c["blue"] * (wire * at.post * (at.up > 0.35) * big * 0.7)[:, None]

    # --- the lid ----------------------------------------------------------------------------------------
    if s.since < 2.2:
        swing = min(1.0, s.since / 1.8) ** 1.3 * np.pi / 2
        lid = turned(cube.xyz, pitch=swing, at=(0, 1.3, -1.3))
        near = np.abs(lid[:, 1]) < 0.13
        rgb += c["yellow"] * (near * min(1.0, 3 * (2.2 - s.since)))[:, None]

    rgb *= s.light
    # --- the toys, over everything ------------------------------------------------------------------------
    for toy in reversed(out):
        lone = 1.0 if toy is toys[0] else s.light
        paint(f, st, rgb, toy, alive * (0.35 + 0.65 * st["wound"]) * lone * s.hero_light, 1.25 if many < 3 else 1.0)
    for one in st["sparks"]:
        one[0] += beats
        if one[0] < 0.7:  # a hard little star that shrinks
            r = 0.42 * one[2] * (1 - one[0] / 0.7)
            rgb += c["spark"] * ((np.square(cube.xyz - one[1]).sum(axis=1) < r * r) * alive * s.hero_light)[:, None]
    f.light("bump", c["spark"], 0.2 + 0.8 * hero.level)
    f.light("wind", c["brass"], 0.2 + 0.8 * st["coil"])
