"""A joy buzzer the size of a room. Copper coil springs with tin-red buttons are wound down, click by click.

Tension: in the intro one post holds one spring. Each beat a ratchet squeezes it lower, and every four bars another
post joins. Bass notes spit a small spark over the bare gap between the button and the ceiling.
Hands off: on the drop one unbroken bolt snakes over the frame in the dark, and jumps to a new way on each beat. Then
the squashed springs fling open. Each growl of the bass throws an arc, kicks press the springs, snares light the buttons.
The handshake: springs reach along the rails from both sides, buttons face to face, and the arcs jump the gap.
Contact: a spring fired out of one corner in shells, and a red plate that each growl tips. Where they touch, acid.
Breakdown: the room is the buzzer now. One tilted red plate is pressed down through the dark, notch by notch.
Second drop: a clap, one palm of the cube and then the other. The cube itself is the coil, wrapped by one giant spring.
Later a red one winds the other way through it, and they short out wherever they cross.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Pranged Out", "artist": "Emperor", "bpm": 174, "seconds": 249}
SWATCHES = {"copper": "#ff5a10", "button": "#ff0826", "arc": "#a8ff10", "core": "#f2ffc0"}
KNOBS = {"Springiness": Knob(0.5), "Voltage": Knob(0.7)}
PADS = {"Buzz": Pad("fire", "arc")}
TAU = 2 * np.pi

# Corners are numbered by bits: 4 is x, 2 is y, 1 is z. Posts in ring order.
FEET = (0, 1, 5, 4)
UP = [(c, c | 2) for c in FEET]
DOWN = [(b, a) for a, b in UP]
SHAKE = [(c, c | 4) for c in range(4)]
SHAKE = SHAKE + [(b, a) for a, b in SHAKE]
CLAP = UP + DOWN
# The bolts of a drop: over the ceiling, down, along the floor, up. The second drop claps two palms, then the last bolt
BOLTS = ((2, 3, 1, 5, 7, 6), (7, 5, 4, 0, 2, 3), (6, 4, 5, 1, 3, 2))
# What each eight bars shows, first time and second time
FIRST = (0, 1, 2, 8, 3, 5, 9, 1, 8, 9)
AGAIN = (4, 5, 8, 6, 10, 9, 11, 7)


class Springs:
    """Lengths that bounce, one for each spring. Time is in beats."""

    def __init__(self, n):
        self.long, self.speed = np.full(n, 0.8), np.zeros(n)

    def move(self, beats, rest, damp, rate=1.0):
        w = TAU * rate
        for _ in range(2):
            self.speed += beats / 2 * (w * w * (rest - self.long) - 2 * damp * w * self.speed)
            self.long = self.long + self.speed * beats / 2
        low, high = self.long < 0.12, self.long > 1.0
        self.speed = np.where(low | high, -0.4 * self.speed, self.speed)
        self.long = np.clip(self.long, 0.12, 1.0)


def distances(cube):
    """Metres from each light to each corner."""
    return np.linalg.norm(cube.xyz[:, None] - cube.corner_xyz[None], axis=2).astype(np.float32)


def setup(cube):
    ways = {}
    for a in range(8):
        for bit in (4, 2, 1):
            idx, along = cube.route(a, a ^ bit)
            other = [j for j in range(3) if j != (4, 2, 1).index(bit)]
            off = cube.xyz[idx][:, other] - cube.corner_xyz[a][other]
            turn = np.arctan2(off[:, 1] - off[:, 1].mean(), off[:, 0] - off[:, 0].mean()) / TAU
            # The far reaches of a corner's lacing would smear the coils, so keep to the bar
            close = np.abs(off).max(axis=1) < 0.24
            ways[a, a ^ bit] = idx[close], along[close].astype(np.float32), turn[close].astype(np.float32)
    bars = {}  # every strip of an edge, for the bolts and the fat springs
    for a, b in ways:
        line = cube.corner_xyz[b] - cube.corner_xyz[a]
        along = (cube.xyz - cube.corner_xyz[a]) @ line / (line @ line)
        off = cube.xyz - cube.corner_xyz[a] - along[:, None] * line
        idx = np.flatnonzero((np.linalg.norm(off, axis=1) < 0.42) & (along > -0.05) & (along < 1.05))
        other = off[idx][:, np.abs(line) < 0.1]
        other = other - other.mean(axis=0)
        turn = np.arctan2(other[:, 1], other[:, 0]) / TAU
        bars[a, b] = idx, along[idx].clip(0, 1).astype(np.float32), turn.astype(np.float32)
    x, y, z = cube.xyz.astype(np.float32).T
    big = [(y / 1.3, np.arctan2(z, x) / TAU), (x / 1.3, np.arctan2(y, z) / TAU)]
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": Place(cube), "ways": ways, "bars": bars, "big": big,
            "small": Springs(8), "giant": Springs(1), "arcs": [], "rng": cube.rng, "noise": cube.rng.random((64, 32)),
            "wound": 0.0, "storm": False, "side": 0, "spin": 0.0, "plate": 0.0, "clock": 0.0, "from": 0, "round": 0,
            "xyz": cube.xyz.astype(np.float32), "far": distances(cube), "tip": 0.5, "busy": 0.0, "tilt": 0.5}


def spring(st, rgb, way, long, colours, light=1.0, reach=1.0, turns=5, plate=0.0, shake=0.0, fat=False):
    """Coils of an even thickness, so a squashed spring packs solid. Then its button."""
    idx, along, turn = st["bars" if fat else "ways"][way]
    long = max(0.1, long * reach + shake)
    pitch = long / turns
    coil = np.abs((along / pitch + turn + 0.5) % 1 - 0.5) * pitch * 2.6
    on = (along < long) * np.clip((0.125 - coil) / 0.012, 0, 1)
    rgb[idx] += (on * light * 0.95)[:, None] * colours["copper"]
    cap = np.abs(along - long) < 0.05
    rgb[idx[cap]] = colours["button"] * light * (0.65 + 0.35 * plate)


def fat_spring(st, rgb, way, long, colours, closed, plate=0.0):
    """A heavy spring on all the strips of an edge: wound solid at its foot, open turns above, a deep button on top."""
    idx, along, turn = st["bars"][way]
    foot = min(closed, 0.7 * long)
    pitch = max(long - foot, 0.05) / 2.5
    coil = np.abs(((along - foot) / pitch + 0.25 * turn + 0.5) % 1 - 0.5) < 0.27
    rgb[idx[(along < long) & (coil | (along < foot))]] = colours["copper"]
    rgb[idx[(along < long + 0.03) & (along > long - 0.17)]] = colours["button"] * (0.75 + 0.25 * plate)


def arc(st, path, life=1.0, lo=0.0, hi=1.0, fat=False, pad=False):
    st["arcs"].append({"path": path, "age": 0.0, "life": life, "seed": int(st["rng"].integers(64)), "lo": lo, "hi": hi,
                       "bars": "bars" if fat else "ways", "pad": pad})
    del st["arcs"][:-6]


def bolt(st, rgb, colours, since, second):
    """The first three beats of a drop: one thick unbroken line, somewhere else on every beat."""
    n = min(2, int(since))
    p = since - n
    if second and n < 2:
        # One whole side of the cube, then the one facing it. A hot bar runs up each palm as it lands
        palm = st["at"].x * (1 - 2 * n) > 0.86
        rgb[palm] = colours["arc"]
        rgb[palm & (np.abs(st["at"].up - p * 1.5) < 0.2)] = colours["core"]
        return
    path = BOLTS[n]
    for k in range(len(path) - 1):
        idx, along, _ = st["bars"][path[k], path[k + 1]]
        tip = 4.0 + p * 6 - k - along
        on = tip > 0
        if n == 2:  # the last one burns through
            on &= st["noise"][(k * 5 + 3) % 64, (along * 14).astype(int) % 32] > p * 1.05
        elif tip.max() > 1:  # it bites into the whole corner piece as it turns
            rgb[st["far"][:, path[k]] < 0.42] = colours["core"]
        rgb[idx[on]] = colours["arc"]
        rgb[idx[on & (tip < 2)]] = colours["core"]


def shells(st, corner, reach, half=0.15):
    """A spring fired out of one corner: wound solid at the corner, then two hard-sided turns flying ahead of it."""
    far = st["far"][:, corner]
    foot = 0.4 * reach
    pitch = 0.3 * reach
    band = min(half, 0.36 * pitch)
    turns = np.clip((band - np.abs(((far - foot) / pitch) % 1 - 0.6) * pitch) / 0.015, 0, 1)
    return np.where(far < foot, 1.0, (far < reach) * turns)


def wander(st, corner, steps, flat=True):
    """A way along the frame from a corner, never straight back."""
    path, last = [corner], 0
    for _ in range(steps):
        picks = [b for b in ((4, 1) if flat else (4, 2, 1)) if b != last]
        last = int(picks[st["rng"].integers(len(picks))])
        path.append(path[-1] ^ last)
    return path


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, rng, small, giant = s.ear, st["rng"], st["small"], st["giant"]
    beats = min(f.dt / s.span, 0.3)
    if f.discontinuity:
        st["arcs"].clear()
        st["wound"], st["storm"], st["round"], st["busy"] = 0.0, False, 0, 0.0
    was = st["storm"]
    if s.drop and (st["round"] == 0 or not was and st["wound"] > 24):
        st["round"] += 1  # a real one: the springs were wound for it. A dip in the bass isn't a new round
    # A fill or a thin bar in the middle of a chorus doesn't stop it: the beat has to be gone for a while
    st["busy"] += (ear.drive - st["busy"]) * (1 - np.exp(-beats / 8))
    song = f.track.phrase if f.track else None
    chorus = bool(song and song.kind == "chorus")
    going = st["round"] > 0 and st["busy"] > ((0.1 if chorus else 0.4) if was else 0.8)
    st["storm"] = storm = bool(s.drop or s.storm > (0.3 if was else 0.6) or going)
    if was and not storm:
        st["wound"] = 0.0
        st["arcs"].clear()
    st["wound"] += beats
    st["clock"] += beats
    st["plate"] = 1.0 if ear.snap else st["plate"] * np.exp(-beats / 0.35)
    damp = 0.38 - 0.3 * f.knob["Springiness"]
    volts = 0.5 + 0.7 * f.knob["Voltage"]
    note = h.note and f.energy > 0.05
    second = st["round"] > 0 and st["round"] % 2 == 0
    order = AGAIN if second else FIRST
    show = order[s.scene % len(order)] if storm else -1

    if not storm and st["round"]:
        # The big button goes down a notch every other beat, and leans over as it goes
        notch = min(28.0, np.floor(st["wound"] / 2))
        tense = notch / 28
        high = 1.15 - 1.9 * tense + 0.012 * tense * np.sin(TAU * 4 * st["clock"])
        p = turned(st["xyz"], 0.7 + 0.11 * notch, 0.0, 0.34, (0, high, 0))
        rgb += inside(slab(p, 0.10 + 0.05 * st["plate"]))[:, None] * c["button"]
        # What it presses on: thin copper turns, closer and closer under it
        gap = 0.62 - 0.4 * tense
        under = -p[:, 1]
        turn = np.floor(under / gap)
        coil = (turn >= 1) & (turn <= 1 + 2 * tense) & (under % gap < 0.075)
        rgb[coil] = c["copper"] * (0.35 + 0.35 * tense)
        if note:
            foot = FEET[int(rng.integers(4))]
            arc(st, [foot | 2, foot], 0.7, 0.0, 1.0)
        rgb *= s.light
    elif not storm:
        # Wound down one click a beat. A new post joins every four bars.
        w = st["wound"]
        posts = min(4, 1 + int(w // 16))
        for k in range(posts):
            i = (2, 0, 1, 3)[k]
            click = min(15.0, np.floor(w - 16 * k))
            rest = 0.96 - 0.70 * click / 15
            goal = np.full(8, small.long[i])
            goal[i] = rest
            small.long[i] += (rest - small.long[i]) * (1 - np.exp(-beats / 0.07))
            small.speed[i] = 0.0
            tense = click / 15
            shake = 0.012 * tense**2 * np.sin(TAU * 4 * st["clock"] + i)
            fresh = np.exp(-((w % 1) / 0.35))
            spring(st, rgb, UP[i], small.long[i], c, 0.45 + 0.35 * tense, plate=fresh, shake=shake)
        if note:
            i = (2, 0, 1, 3)[int(rng.integers(posts))]
            arc(st, list(UP[i]), 0.6, small.long[i] + 0.05, 1.0)
        rgb *= s.light
    else:
        if s.drop:
            # Hands off! All of them at once
            st["arcs"].clear()
            small.long[:], small.speed[:] = 0.14, 0.0
            giant.long[:], giant.speed[:] = 0.14, 0.0
        if ear.kick and s.since > 0.6:
            st["side"] ^= 1
            pressed = np.arange(8) % 2 == st["side"] if show in (0, 3) else np.ones(8, bool)
            small.speed[pressed] -= 6.0
            giant.speed -= 4.0
        small.move(beats, 0.86, damp)
        giant.move(beats, 0.88, damp, 0.75)
        plate = st["plate"]
        corner = FEET[int(s.since // 16) % 4] | (2 if int(s.since // 16) % 2 else 0)
        if show in (0, 1, 3):
            flip = int(s.since // 16) % 2
            for i, way in enumerate(UP):
                # 1: two stand and two hang, then they swap. 3: a single one, a new post each bar
                if show == 1 and i % 2 != flip:
                    way = DOWN[i]
                if show == 3 and i != int(s.since // 4 + 2) % 4:
                    continue
                if show == 3:
                    spring(st, rgb, way, small.long[i], c, plate=plate, fat=True)
                else:
                    fat_spring(st, rgb, way, small.long[i], c, 0.42 if show == 1 else 0.28, plate)
        elif show in (2, 5):
            for i, way in enumerate(SHAKE if show == 2 else CLAP):
                spring(st, rgb, way, small.long[i % 4], c, reach=0.42, turns=3, plate=plate, fat=True)
        elif show == 8:
            # Contact. The plate swings through the shells, and what they share turns to acid
            copper = shells(st, corner, 0.4 + 3.0 * giant.long[0])
            if note:
                st["tip"] = -np.sign(st["tip"]) * (0.35 + 0.5 * rng.random())
            st["tilt"] += (st["tip"] - st["tilt"]) * (1 - np.exp(-beats / 0.1))
            ride = 1.0 - 2 * np.abs((s.since / 16) % 1 * 2 - 1)
            red = inside(slab(turned(st["xyz"], 0.6, 0.0, st["tilt"], (0, 0.9 * ride, 0)), 0.2))
            if s.scene > 7:  # late in a long chorus there are two, scissoring
                other = slab(turned(st["xyz"], 0.6, 0.0, -st["tilt"], (0, -0.9 * ride, 0)), 0.2)
                red = np.maximum(red, inside(other))
            rgb += (copper * (1 - red))[:, None] * c["copper"] + (red * (1 - copper))[:, None] * c["button"]
            rgb += (red * copper)[:, None] * c["core"]
        elif show == 9:
            # Two springs from opposite corners take turns to push, and arc where they are inside each other
            push = 0.35 * (1 if st["side"] else -1)
            st["tilt"] += (push - st["tilt"]) * (1 - np.exp(-beats / 0.12))
            one = shells(st, corner, 2.5 * (0.35 + 0.65 * giant.long[0]) + st["tilt"], half=0.14)
            two = shells(st, corner ^ 7, 2.5 * (0.35 + 0.65 * giant.long[0]) - st["tilt"], half=0.14)
            both = np.minimum(one, two)
            rgb += (one - both)[:, None] * c["copper"] + (two - both)[:, None] * c["button"]
            rgb += both[:, None] * c["core"]
        else:
            # The whole cube is one coil. Standing, lying down, then standing with fewer, fatter turns
            tall, round_ = st["big"][1 if show in (6, 11) else 0]
            st["spin"] = (st["spin"] + beats * 0.25) % 1
            turns = 2.5 if show == 7 else 4
            long = 2 * giant.long[0]
            pitch = long / turns
            up = tall + 1
            coil = np.abs((up / pitch + round_ - st["spin"]) % 1 - 0.5) * pitch * 1.3
            on = (up < long) * np.clip(((0.17 if show == 7 else 0.12) - coil) / 0.015, 0, 1)
            if show > 9:
                on *= coil < 0.22 * pitch  # squashed or not, there's dark between the turns
                # A red one the other way round. They short out where they cross
                back = np.abs((up / pitch - round_ - st["spin"]) % 1 - 0.5) * pitch * 1.3
                red = (up < long) * np.clip((min(0.12, 0.22 * pitch) - back) / 0.015, 0, 1)
                both = np.minimum(on, red)
                rgb += (red - both)[:, None] * c["button"] + both[:, None] * c["core"]
                on = on - both
            rgb += (on * 0.95)[:, None] * c["copper"]
            rgb[np.abs(up - long) < 0.08] = c["button"] * (0.5 + 0.5 * plate)
        if s.since > 2.5 and (note or ear.snap):
            if show in (2, 5):
                ways = SHAKE if show == 2 else CLAP
                gap = 0.42 * small.long[:4]
                n = int(rng.integers(4))
                for i in (n, (n + 2) % 4):
                    arc(st, list(ways[i]), 1.1, gap[i] + 0.04, 1 - gap[i] - 0.04)
            else:
                st["from"] = (st["from"] + int(rng.integers(1, 4))) % 4
                foot = FEET[st["from"]]
                if show == 0:
                    # Two at once from opposite tips
                    arc(st, wander(st, foot | 2, 2), 1.3, fat=True)
                    arc(st, wander(st, foot ^ 5 | 2, 2), 1.3, fat=True)
                elif show == 1:
                    arc(st, wander(st, foot | 2 * int(rng.integers(2)), 3), 1.4, fat=True)
                elif show == 3:
                    arc(st, wander(st, FEET[int(s.since // 4 + 2) % 4] | 2, 4, flat=False), 1.3)
                else:
                    # Down the posts, against the lie of the big coil
                    first = [foot | 2, foot] if show not in (6, 11) else [foot & 3, foot & 3 | 4]
                    arc(st, first, 1.2)
        rgb *= s.light
        if s.since < 3:
            rgb *= 0.7
            bolt(st, rgb, c, s.since, second)
    if f.pad["Buzz"].pressed:
        for foot in FEET:
            arc(st, wander(st, foot | 2, 2, flat=False), 1.2, fat=True, pad=True)

    # The arcs, on top. The tip runs ahead, the tail breaks up into crackling pieces.
    alive = []
    acid = (rgb[:, 1] > 0.6) if st["storm"] and s.since < 3 else None
    for a in st["arcs"]:
        a["age"] += beats
        # A held growl keeps it burning a little longer
        if a["age"] > a["life"] * (1.0 + 0.5 * h.level):
            continue
        alive.append(a)
        old = min(1.0, a["age"] / a["life"])
        step = int(st["clock"] * 3) + a["seed"]
        size = 14
        tip = a["lo"] + a["age"] * 9
        for k in range(len(a["path"]) - 1):
            if tip < k:
                break
            idx, along, turn = st[a["bars"]][a["path"][k], a["path"][k + 1]]
            cell = (along * size).astype(int) + size * k
            r = st["noise"][(step + 7 * (cell // 32)) % 64, cell % 32]
            on = (along >= a["lo"]) & (along <= a["hi"]) & (along + k < tip) & (r > 0.12 + 0.75 * old**1.5)
            # Zigzag: each piece hugs one side of the bar, except the hot ones
            on &= (r > 0.6) | ((turn > 0) == (cell % 2 == 0))
            glow = (1 - 0.5 * old) * min(1.0, volts) * (0.75 + 0.25 * h.level) * (1.0 if a["pad"] else s.hero_light)
            hot = on & (tip - along - k < 0.22)
            rgb[idx[on]] = c["arc"] * glow
            rgb[idx[hot]] = c["core"] * glow
            if a["pad"] and acid is not None:  # over the acid of a drop the DJ's arcs bite through in red
                rgb[idx[on & acid[idx]]] = c["button"]
    st["arcs"] = alive
