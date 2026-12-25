"""A joy buzzer the size of a room. Copper coil springs with tin-red buttons are wound down, click by click.

Tension: in the intro and breakdown one post holds one spring. Each beat a ratchet squeezes it lower, and every four
bars another post joins. Bass notes spit a small spark over the bare gap between the button and the ceiling.
Hands off: on the drop the squashed springs fling open and acid arcs leap from their tips along the frame. Each growl
of the bass throws another arc. Kicks press the springs, snares light the buttons and discharge them.
The handshake: springs reach along the rails from both sides, buttons face to face, and the arcs jump the gap.
Second drop: the cube itself is the coil. One giant spring wraps all of it, squashes on the kicks, then tips over.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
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
    x, y, z = cube.xyz.T
    big = [(y / 1.3, np.arctan2(z, x) / TAU), (x / 1.3, np.arctan2(y, z) / TAU)]
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": Place(cube), "ways": ways, "big": big,
            "small": Springs(8), "giant": Springs(1), "arcs": [], "rng": cube.rng, "noise": cube.rng.random((64, 32)),
            "wound": 0.0, "storm": False, "side": 0, "spin": 0.0, "plate": 0.0, "clock": 0.0, "from": 0, "round": 0}


def spring(st, rgb, way, long, colours, light=1.0, reach=1.0, turns=5, plate=0.0, shake=0.0):
    """Coils of an even thickness, so a squashed spring packs solid. Then its button."""
    idx, along, turn = st["ways"][way]
    long = max(0.1, long * reach + shake)
    pitch = long / turns
    coil = np.abs((along / pitch + turn + 0.5) % 1 - 0.5) * pitch * 2.6
    on = (along < long) * np.clip((0.125 - coil) / 0.012, 0, 1)
    rgb[idx] += (on * light * 0.95)[:, None] * colours["copper"]
    cap = np.abs(along - long) < 0.05
    rgb[idx[cap]] = colours["button"] * light * (0.65 + 0.35 * plate)


def arc(st, path, life=1.0, lo=0.0, hi=1.0):
    st["arcs"].append({"path": path, "age": 0.0, "life": life, "seed": int(st["rng"].integers(64)), "lo": lo, "hi": hi})
    del st["arcs"][:-6]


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
        st["wound"], st["storm"], st["round"] = 0.0, False, 0
    was = st["storm"]
    if s.drop and (st["round"] == 0 or not was and st["wound"] > 24):
        st["round"] += 1  # a real one: the springs were wound for it. A dip in the bass isn't a new round
    st["storm"] = storm = s.drop or s.storm > (0.3 if was else 0.6)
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
    show = (s.scene % 4 + (4 if second else 0)) if storm else -1
    if show == 2 and s.scene % 8 > 3:
        show = 5  # the second time round, the handshake stands up

    if not storm:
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
            for foot in FEET:
                arc(st, wander(st, foot | 2, 3, flat=second), 2.2)
        if ear.kick and s.since > 0.6:
            st["side"] ^= 1
            pressed = np.arange(8) % 2 == st["side"] if show in (0, 3) else np.ones(8, bool)
            small.speed[pressed] -= 6.0
            giant.speed -= 4.0
        small.move(beats, 0.86, damp)
        giant.move(beats, 0.88, damp, 0.75)
        plate = st["plate"]
        if show in (0, 1, 3):
            ways = UP if show == 0 else DOWN if show == 1 else UP
            for i, way in enumerate(ways):
                # 1: only two, hanging from the ceiling. 3: a single one, a new post each bar
                if show == 1 and i % 2 != (s.scene // 4 + int(s.since // 16)) % 2:
                    continue
                if show == 3 and i != int(s.since // 4 + 2) % 4:
                    continue
                spring(st, rgb, way, small.long[i], c, plate=plate)
        elif show in (2, 5):
            for i, way in enumerate(SHAKE if show == 2 else CLAP):
                spring(st, rgb, way, small.long[i % 4], c, reach=0.42, turns=3, plate=plate)
        else:
            # The whole cube is one coil. Standing, lying down, then standing with fewer, fatter turns
            tall, round_ = st["big"][1 if show == 6 else 0]
            st["spin"] = (st["spin"] + beats * 0.25) % 1
            turns = 2.5 if show == 7 else 4
            long = 2 * giant.long[0]
            pitch = long / turns
            up = tall + 1
            coil = np.abs((up / pitch + round_ - st["spin"]) % 1 - 0.5) * pitch * 1.3
            on = (up < long) * np.clip(((0.17 if show == 7 else 0.12) - coil) / 0.015, 0, 1)
            rgb += (on * 0.95)[:, None] * c["copper"]
            rgb[np.abs(up - long) < 0.08] = c["button"] * (0.5 + 0.5 * plate)
        if note or ear.snap and s.since > 1:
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
                    arc(st, wander(st, foot | 2, 2), 1.3)
                    arc(st, wander(st, foot ^ 5 | 2, 2), 1.3)
                elif show == 1:
                    arc(st, wander(st, foot, 3), 1.4)
                elif show == 3:
                    arc(st, wander(st, FEET[int(s.since // 4 + 2) % 4] | 2, 4, flat=False), 1.3)
                else:
                    # Down the posts, against the lie of the big coil
                    first = [foot | 2, foot] if show != 6 else [foot & 3, foot & 3 | 4]
                    arc(st, first, 1.2)
        rgb *= s.light
    if f.pad["Buzz"].pressed:
        for foot in FEET:
            arc(st, wander(st, foot | 2, 2, flat=False), 1.2)

    # The arcs, on top. The tip runs ahead, the tail breaks up into crackling pieces.
    alive = []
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
            idx, along, turn = st["ways"][a["path"][k], a["path"][k + 1]]
            cell = (along * size).astype(int) + size * k
            r = st["noise"][(step + 7 * (cell // 32)) % 64, cell % 32]
            on = (along >= a["lo"]) & (along <= a["hi"]) & (along + k < tip) & (r > 0.12 + 0.75 * old**1.5)
            # Zigzag: each piece hugs one side of the bar, except the hot ones
            on &= (r > 0.6) | ((turn > 0) == (cell % 2 == 0))
            glow = (1 - 0.5 * old) * min(1.0, volts) * (0.75 + 0.25 * h.level) * s.hero_light
            hot = on & (tip - along - k < 0.22)
            rgb[idx[on]] = c["arc"] * glow
            rgb[idx[hot]] = c["core"] * glow
    st["arcs"] = alive
