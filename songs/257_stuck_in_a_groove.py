"""A stylus stuck in a groove. The cube is a record and only one quarter of it ever plays: a cream needle
crosses that quarter in two beats, clicks, and is thrown back to the start. The voice is the hero: it's cut
into the groove where the needle is, so what was sung comes round again, a bit more worn, on every pass.

Intro: one bare quarter in the dark. Verses: the locked quarter moves to another side of the cube every eight
bars, and gets a rival opposite that's half a turn out. Breakdown: the needle runs out at a crawl on an empty rim.
Drop: it finally skips. A vermilion scratch rips slantwise through the whole frame, and the record
breaks loose: a warped disc with a quarter bitten out, a hand scratching two wedges back and forth, and the platter's rim
of strobe dots. The second drop stands the record up on its edge, and the later ones start with the hand.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU, inside, skin, slab, turned

API = 1
SONG = {"title": "Stuck In A Groove", "artist": "Puretone", "bpm": 165.0, "seconds": 196}
SWATCHES = {"groove": "#1466ff", "label": "#ff3a12", "needle": "#fff0c4", "voice": "#ffb000"}
KNOBS = {"wear": Knob(0.8, 0.4, 0.97), "scratch": Knob(1.0, 0, 1.5)}
PADS = {"skip": Pad("fire", "label")}
BINS = 40  # how finely the voice is cut into the quarter


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T / 1.3
    # The record lying flat, and standing up facing two ways: angle in turns, radius, height
    lie = [(np.arctan2(b, a) / TAU % 1.0, np.hypot(a, b), h) for a, b, h in ((x, z, y), (x, y, z), (z, y, x))]
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": Place(cube), "lie": lie,
            "cut": np.zeros(BINS), "clock": 0.0, "last": 0.0, "click": 0.0, "skip": 99.0, "slant": 0, "spin": 0.0,
            "hop": 0.0, "crack": 0.0, "wild": 0.0}


def render(f, rgb):
    st, c, a, dt = f.state, f.colour, f.audio, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["cut"][:] = 0
        st["skip"] = 99.0
    alive = min(1.0, 4 * f.energy)
    calm = s.calm > 6
    # The needle's clock, pulled gently on to the beat
    st["clock"] += beats
    st["clock"] += ((a.beat - st["clock"] + 0.5) % 1 - 0.5) * (1 - np.exp(-dt / 0.12)) * bool(a.bpm)
    clock = st["clock"]
    st["skip"] += beats
    if s.drop or f.pad["skip"].pressed:
        st["skip"], st["slant"] = 0.0, st["slant"] + 1
        st["cut"][:] = 0
    st["crack"] = 1.0 if ear.snap else st["crack"] * np.exp(-beats / 0.5)
    # Loose in the drop, locked the rest of the time
    loose = s.since < 32 or s.storm > 0.75 and s.drops > 0
    st["wild"] += (loose - st["wild"]) * (1 - np.exp(-beats / 0.3))

    long = 4 if calm else 2
    pos = clock / long % 1.0
    if pos < st["last"] - 0.5:  # thrown back
        st["click"] = 1.0
        st["cut"] *= f.knob["wear"]
    st["last"] = pos
    st["click"] *= np.exp(-beats / 0.25)
    spot = min(BINS - 1, int(pos * BINS))
    if h.on and dt:
        st["cut"][spot] = max(st["cut"][spot], 0.35 + 0.65 * h.level)
        st["cut"][max(0, spot - 1)] = max(st["cut"][max(0, spot - 1)], 0.6 * st["cut"][spot])

    groove, hero, needle, label = (np.zeros(f.cube.n, np.float32) for _ in range(4))
    scene = int(s.scene)

    if st["wild"] < 0.95:  # ------------------------------------------ locked
        amount = 1 - st["wild"]
        turn, radius, height = st["lie"][0 if calm or not s.opened else scene % 3]
        pairs = 1 if calm or s.drops == 0 and scene < 2 else 2
        for k in range(pairs):
            u = ((turn - (scene * 3 % 4) / 4 - 0.5 * k) % 1.0) * 4  # 0-1 across the stuck quarter
            p = (pos + 0.5 * k) % 1.0
            here = u < 1
            played = here & (u < p)
            cut = st["cut"][np.minimum((u * BINS).astype(int), BINS - 1)] * here
            tall = np.abs(height) < 0.15 + 0.95 * cut
            fade = np.clip(1 - 1.1 * (p - u), 0.25, 1)  # the wake behind the needle
            groove += amount * played * fade * (0.9 if k == 0 else 0.6)
            groove += amount * here * 0.06
            hero += amount * played * tall * cut * (0.45 + 0.55 * fade)
            needle += amount * here * np.clip(2 - np.abs(u - p) / 0.035, 0, 1)
            if k == 0:  # the click as it hits the wall: both ends of the quarter
                label += amount * st["click"] * here * ((u < 0.07) | (u > 0.93))
        if calm:  # the run-out: a crawling point and its tail round the empty rim
            tail = (clock / 16 - turn) % 1.0
            label += amount * (height > 0.9) * np.clip(1 - tail / 0.16, 0, 1) ** 2 * 0.8

    if st["wild"] > 0.05:  # ------------------------------------------ loose
        amount = st["wild"]
        # It runs for three beats and is dragged back on the fourth
        q = clock % 4
        drag = q / 3 if q < 3 else 1 - 0.75 * (q - 3) ** 0.5
        whole = np.floor(clock / 4) * 0.25
        st["spin"] = spin = whole + drag
        act = (scene + (0, 0, 2, 1)[s.drops % 4]) % 3
        up = s.drops % 2 == 0
        if act == 0:  # a warped record with a quarter bitten out
            lean = 0.42 + 0.1 * np.sin(clock * TAU / 8)
            p = turned(f.cube.xyz, spin * TAU, lean, 0) if not up else turned(f.cube.xyz, 0, np.pi / 2 + lean * np.sin(spin * TAU), lean * np.cos(spin * TAU))
            turn = (np.arctan2(p[:, 2], p[:, 0]) / TAU - 1.5 * spin) % 1.0
            there = turn < 0.75
            flat = np.abs(p[:, 1])
            label += amount * inside(flat - 0.36) * there  # the thick middle, and a groove either side
            groove += amount * inside(np.abs(flat - 0.72) - 0.16 - 0.08 * ear.thump) * there
            needle += amount * ((turn < 0.02) | (np.abs(turn - 0.74) < 0.01)) * (flat < 0.95)  # the bitten sides
            hero += amount * h.shine * inside(flat - 0.36) * (np.abs(turn - 0.375) < 0.04 + 0.2 * h.level)
        elif act == 1:  # a hand on the record: two wedges rocked to and fro
            turn, radius, height = st["lie"][1 if up else 0]
            rock = 0.17 * np.sin(clock * np.pi) + 0.25 * np.floor(clock / 8)
            for side, colour in ((0.0, label), (0.5, groove)):
                sign = 1 if side == 0 else -1
                w = np.abs((turn - side - sign * rock) % 1.0 - 0.5)
                colour += amount * (w < 0.12) * (0.65 + 0.35 * ear.thump)
                needle += amount * (np.abs(w - 0.13) < 0.009)
                hero += amount * h.shine * (w < 0.02 + 0.075 * h.level) * (np.abs(height) < 0.2 + h.level)
        else:  # the platter's edge: strobe dots sliding against each other
            turn, radius, height = st["lie"][2 if up else 0]
            for k, colour in ((1, groove), (-1, label)):
                teeth = (turn * 12 - k * spin * 3) % 1.0
                colour += amount * (height * k > 0.88) * (teeth < 0.38)
            arm = np.abs((turn - spin * 0.75) % 1.0 - 0.5)  # and the arm swinging between
            needle += amount * (arm < 0.012)
            hero += amount * (arm < 0.03 + 0.09 * h.level) * (np.abs(height) < 0.86) * h.shine

    # The skip itself: a slanting cut drawn right across the cube, which then heals from one end
    if st["skip"] < 10:
        way = (0.6, -0.75, 0.9)[st["slant"] % 3]
        p = turned(f.cube.xyz, st["slant"] * 1.1 + 0.4, way, 0.35)
        reach = p[:, 0] / 3.6 + 0.5
        drawn = (reach < st["skip"] / 1.0) & (reach > (st["skip"] - 5) / 5)
        gash = inside(slab(p, 0.13 + 0.17 * np.exp(-st["skip"] / 2))) * drawn * f.knob["scratch"]
        keep = 1 - np.clip(1.2 - st["skip"] / 2, 0, 0.8)
        for part in (groove, label, needle, hero):
            part *= keep
        needle += gash * np.exp(-st["skip"] / 1.5)
        label += gash

    dim = 1 - 0.55 * h.shine
    rgb += (groove * dim * (0.75 + 0.25 * ear.thump))[:, None] * c["groove"]
    rgb += (label * dim)[:, None] * c["label"]
    rgb *= s.light * alive
    top = np.clip(hero, 0, 1)[:, None]
    rgb *= 1 - 0.9 * top
    rgb += top * c["voice"] * s.hero_light * alive
    point = np.clip(needle, 0, 1)[:, None] * s.hero_light * alive
    rgb *= 1 - point
    rgb += point * c["needle"]
