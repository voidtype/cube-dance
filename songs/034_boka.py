"""Wind-up tin toys let loose on the truss. Every drum hit is a footstep, so nothing glides.

1. The toys. Hard little blocks of enamel paint with a brass key flickering round on their back. They
   waddle, left side then right side. Red walks on kicks, blue on snares, yellow on the clicks between.
   Two that meet bump, spark and turn round, and a corner can turn one back. The intro is a single
   red toy alone on a dark frame, and the others are let out one by one.
2. Winding. In the breakdown the toys run down and stop where they are. A giant butterfly key turns
   through the cube, a notch a beat, and a steel mainspring on the posts is wound tighter and tighter.
3. The drop. The lid of the toybox bangs shut in yellow, is thrown open through the frame, and two
   giants climb out: a red block that rocks half an edge on each kick, straddling the cube with a whole
   post for each leg, and a blue ball that hunts it on the snares. Where one is inside the other they turn yellow. Then a nose to tail parade that all
   turns about together, two toothed wheels ratcheting on facing sides, and the giants again, leaping.
4. The second drop. The cube itself was a toy all along: both feet slam down with its eyes wide open,
   then it stamps left and right, turning to face another side every bar, blinks on the snare and a great key turns in its back. Every eight
   bars it learns a trick: cymbals that clap on the snare, its spring showing, somersaults, and
   then two at a time.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, ball, box, inside, turned

API = 1
CROWD_TURN = 2  # its best side faces the crowd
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


class Giant:
    """A toy as big as half the cube. It goes from corner to corner in two rocking steps."""

    def __init__(self, corner):
        self.start = self.end = corner
        self.half, self.lean, self.tilt, self.lit = False, 1, 0.0, 0.0
        self.at = None

    def step(self, rng, toward=None, leap=False):
        self.lean, self.lit = -self.lean, 1.0
        if self.half:  # the second step finishes the edge
            self.start, self.half = self.end, False
            return
        ways = [d for d in (1, 2, 4) if toward is None or (self.start ^ toward) & d] or [1, 2, 4]
        self.end = self.start ^ ways[int(rng.integers(len(ways)))]
        if leap:  # straight across a side
            self.start, self.end = self.end, self.end ^ (1, 2, 4)[int(rng.integers(3))]
        self.half = True

    def move(self, corners, beats):
        goal = (corners[self.start] + corners[self.end]) / 2 if self.half else corners[self.start]
        goal = goal * 0.72  # it stands a little inside the frame, so it cuts three edges at once
        ease = 1 - np.exp(-beats / 0.09)
        self.at = goal.copy() if self.at is None else self.at + (goal - self.at) * ease
        self.tilt += (0.28 * self.lean - self.tilt) * ease
        self.lit *= np.exp(-beats / 0.5)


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
            "wheel": [np.arctan2(at.y, side) / TAU for side in (at.z, at.x)], "blink": 0.0, "idle": 0.0, "let": 0,
            "giants": [Giant(5), Giant(0)], "clap": 1.0, "tip": 0.0, "tipped": 0.0,
            "face": 0.0, "faced": 0.0}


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
        st.update(wound=1.0, coil=0.0, slip=0.0, idle=0.0, let=0, clap=1.0, tip=0.0, tipped=0.0)
    st["idle"] = st["idle"] + beats if ear.drive < 0.45 else 0.0
    st["let"] += ear.beat
    resting = st["idle"] > 4 and s.since > 8 and (s.drops > 0 or st["let"] > 60) or f.pad["wind"].held
    second = s.drops >= 2 and s.storm > 0.3
    loose = s.drops > 0 or f.track is None and st["let"] > 128  # with no deck, a long build is let go too
    scene = s.scene % 4 if s.storm > 0.4 and loose else 0
    giants = scene == 0 and s.storm > 0.4 and loose and not second and not resting
    trick = (s.scene + 3 * (s.drops - 2)) if second else 0
    trick = trick if trick < 8 else 4 + trick % 4

    # The drop: everyone back in one corner, and off
    if s.drop:
        for i, toy in enumerate(toys):
            toy.start, toy.end, toy.back = 5, 5 ^ (1, 2, 4)[i % 3], None
            toy.along, toy.owed = 0.02, 1.2 + 0.32 * i
        st["wound"], st["slip"] = 1.0, 1.0
        spark(st, cube.corner_xyz[5], 1.6)
        st["giants"] = [Giant(5), Giant(0)]
        st.update(stamp=[0.0, 0.0], tip=0.0, tipped=0.0, clap=1.0, face=0.0, faced=0.0)
    wild = float(s.since < 5)

    # --- footsteps -----------------------------------------------------------------------------
    st["wound"] += ((0.0 if resting else 1.0) - st["wound"]) * (1 - np.exp(-beats / (0.4 if f.pad["wind"].held else 5.0 if resting else 0.5)))
    heard = (ear.kick, ear.snap, st["click"].note)
    many = min(5, 1 + st["let"] // 20) if not s.drops else 12 if scene == 0 else 5
    if s.storm < 0.4 and s.drops:
        many = 5
    if second:
        many = 12 if trick == 7 else 3
    many = max(1, int(many * f.knob["toys"] + 0.5))
    out = toys[:many]
    if giants and not wild:
        out = toys[2::3]  # only the little yellow ones dare to run between them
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
        for one in st["giants"] if giants else ():
            spark(st, cube.corner_xyz[one.start], 1.5)
        if second:
            spark(st, cube.corner_xyz[5], 1.5)
            spark(st, cube.corner_xyz[2], 1.5)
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
    st["coil"] = min(1.0, st["coil"] + beats / 48) if resting else st["coil"] * np.exp(-beats / (0.8 if s.since > 1 else 9.0))
    if s.since > 1:  # the slam has the first beat to itself, then the spring goes
        st["slip"] *= np.exp(-beats / 1.3)
    if rest > 0.05 and resting:
        p = turned(cube.xyz, yaw=st["turned"] + 0.4)
        out_ = np.abs(p[:, 0])
        # Two rounded wings with a hole in each, and a stem
        wing = np.hypot(out_ - 1.25, p[:, 1])
        key = np.maximum(np.maximum(wing - 1.42, 0.6 - wing), np.abs(p[:, 2]) - 0.5)
        rgb += c["brass"] * (inside(key) * rest * 0.5)[:, None]
    if st["coil"] > 0.02 and s.since > 1 and (resting or st["slip"] > 0.05):
        # More turns, thinner and closer, as it's wound. When it goes, it whips round the other way.
        turns = 1.0 + 3.5 * st["coil"]
        wire = (at.up * turns + at.around - st["turned"] / TAU + 5 * st["slip"]) % 1.0
        full = max(rest, st["slip"])
        rgb += (c["steel"] + c["blue"] * st["slip"]) * ((wire < 0.26) * at.post * (at.up < 0.12 + st["coil"] + 2 * st["slip"]) * full * (0.35 + 0.65 * st["coil"]))[:, None]

    # --- clockwork ---------------------------------------------------------------------------------
    if scene in (2, 3) and not second and not resting:
        wheel, axle = (st["wheel"][0], at.x) if scene == 2 else (st["wheel"][1], at.z)
        for sign, tint in ((1, "brass"), (-1, "steel")):
            teeth = (wheel * 6 + sign * st["turned"] * 4 / TAU) % 1.0 < 0.5
            face = axle * sign > 0.86
            rgb += c[tint] * (teeth * face * s.storm * (0.5 + 0.5 * ear.thump))[:, None]

    # --- the giants ----------------------------------------------------------------------------------
    if giants:
        red, blue = st["giants"]
        leap = s.scene >= 4
        if beats and s.since > 0.9:
            if ear.kick:
                red.step(cube.rng, leap=leap)
            if ear.snap:
                blue.step(cube.rng, toward=red.end, leap=leap)
                if blue.start == red.start and not blue.half and not red.half:  # got it
                    spark(st, cube.corner_xyz[red.start], 1.3)
        for one in (red, blue):
            one.move(cube.corner_xyz, beats)
        one = inside(box(turned(cube.xyz, yaw=red.tilt, roll=red.tilt, at=red.at), 1.1, 1.1, 1.1))
        if s.since > 1:  # its two legs, planted on opposite posts so every side sees one
            foot = np.sign(cube.corner_xyz[red.start])
            for sign in (1, -1):
                one = np.maximum(one, (at.x * foot[0] * sign > 0.78) * (at.z * foot[2] * sign > 0.78))
        two = inside(ball(cube.xyz - blue.at, 1.22)) if s.since > 1 else 0.0 * one
        both = one * two
        big = s.storm
        rgb += c["red"] * ((one - both) * big * (0.6 + 0.4 * red.lit))[:, None]
        rgb += c["blue"] * ((two - both) * big * (0.6 + 0.4 * blue.lit))[:, None]
        rgb += c["yellow"] * (both * big)[:, None]

    # --- the cube is the toy -------------------------------------------------------------------------
    if second:
        big, slam = s.storm, s.since < 1
        cymbals, spring, tumble = trick in (1, 4, 5, 7), trick in (2, 6), trick in (3, 5, 7)
        if ear.beat and not slam:
            st["left"] ^= 1
            if tumble and ear.beats % 4 == 0:
                st["tip"] += np.pi / 2
        if not tumble:  # back on its feet, the short way
            st["tip"] = TAU * round(st["tipped"] / TAU)
        st["tipped"] += (st["tip"] - st["tipped"]) * (1 - np.exp(-beats / 0.22))
        if ear.beat and not slam and not tumble and ear.beats % 4 == 0:
            st["face"] += np.pi / 2  # it stamps round to look at the next side
        st["faced"] += (st["face"] - st["faced"]) * (1 - np.exp(-beats / 0.15))
        cf, sf = np.cos(st["faced"]), np.sin(st["faced"])
        ahead, across = cf * at.z + sf * at.x, cf * at.x - sf * at.z
        ct, sn = np.cos(st["tipped"]), np.sin(st["tipped"])
        x, y = ct * across + sn * at.y, ct * at.y - sn * across
        st["blink"] = 1.0 if ear.snap and not slam else st["blink"] * np.exp(-beats / 0.25)
        for i, sign in enumerate((-1, 1)):
            up = float(st["left"] == i and not slam)
            st["stamp"][i] += (up - st["stamp"][i]) * (1 - np.exp(-beats / 0.10))
            sole = -1.02 + 0.75 * st["stamp"][i]
            foot = (y > sole) * (y < sole + (1.05 if slam else 0.95 - 0.5 * st["stamp"][i])) * (x * sign > (0.0 if slam else 0.15))
            shoe = c["blue" if i and trick >= 4 and not slam else "red"]
            rgb += shoe * (foot * big * (0.6 + 0.4 * (1 - st["stamp"][i])))[:, None]
            eye = np.hypot(x - sign * 0.95, y - 0.92)
            lid = 0.62 if slam else 0.34 * (1 - 0.85 * st["blink"])
            eye = (eye < (0.62 if slam else 0.38)) * (np.abs(y - 0.92) < lid) * (ahead > 0.8)
            rgb += c["spark"] * (eye * big)[:, None]
        # The key in its back. Its blades run out to the frame of that side
        a = st["turned"] * (1 if s.scene % 2 == 0 else -1)
        blade = np.abs(across * np.sin(a) - at.y * np.cos(a)) < (0.55 if slam else 0.30)
        rgb += c["brass"] * (blade * (ahead < -0.86) * big * 0.9)[:, None]
        if spring:  # its spring shows through its sides
            wire = (at.up * 3 + at.around + st["turned"] / TAU * 2) % 1.0 < 0.2
            rgb += c["blue"] * (wire * at.post * (at.up > 0.35) * big * 0.9)[:, None]
        # Two cymbals, flat sheets that shut on the snare and flare where they meet
        st["clap"] = 0.0 if ear.snap else st["clap"] + (1 - st["clap"]) * (1 - np.exp(-beats / 0.45))
        if slam:  # and it claps them shut once, white hot
            rgb += c["spark"] * ((np.abs(x) < 0.32) * big)[:, None]
        if cymbals:
            apart = 0.66 * st["clap"]
            brim = np.abs(np.abs(x) - apart) < 0.09
            meet = np.abs(x) < 0.24 if st["clap"] < 0.3 else False
            rgb += c["yellow"] * (brim * big)[:, None] + c["spark"] * (meet * np.ones(at.n) * big)[:, None]

    # --- the lid ----------------------------------------------------------------------------------------
    if s.since < 3.6 and not second:
        open_ = min(1.0, max(0.0, s.since - 1) / 2.2)
        lid = turned(cube.xyz, pitch=open_ ** 1.3 * np.pi / 2, at=(0, 1.3, -1.3))
        thick = 0.48 if s.since < 1 else 0.17
        rgb[np.abs(lid[:, 1]) < thick] = c["yellow"] * min(1.0, 3 * (3.6 - s.since))

    rgb *= s.light
    # --- the toys, over everything ------------------------------------------------------------------------
    for toy in reversed(out[:4] if s.since < 1 else out):
        lone = 1.0 if toy is toys[0] else s.light
        paint(f, st, rgb, toy, alive * (0.35 + 0.65 * st["wound"]) * lone * s.hero_light, 1.25 if many < 3 else 1.0)
    for one in st["sparks"]:
        one[0] += beats
        if one[0] < 0.7:  # a hard little star that shrinks
            r = 0.42 * one[2] * (1 - one[0] / 0.7)
            rgb += c["spark"] * ((np.square(cube.xyz - one[1]).sum(axis=1) < r * r) * alive * s.hero_light)[:, None]
    f.light("bump", c["spark"], 0.2 + 0.8 * hero.level)
    f.light("wind", c["brass"], 0.2 + 0.8 * st["coil"])
