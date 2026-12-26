"""Four walkers on a zebra crossing. Cream stripes lie across the floor and two amber beacons take turns at
opposite corners of the roof. Four tall thin figures, in white, black, denim and grey, walk round the frame: each is
a narrow upright cut with two scissoring feet below it and a head on the roof. One strolls, one steps and waits, one
shuffles, one takes two paces forward and one back. The one in black is a hole in the stripes with a thin violet edge.
The voice lights one of them at a time, and he takes an extra pace.

The drop brings them together in the middle as one creature: four coloured bodies, eight legs reaching out to the
frame, rocking its hips two beats left and two right as it struts round. Each sung note kicks a pair of legs. Every eight bars it
changes step: a strut, a goose-step with the feet flung up the posts, then two halves passing through each other.
Later drops turn the other way and stamp the crossing alight under it.
"""
import numpy as np

from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Urbandawn feat. Tyson Kelly - Come Together [www.slider.kz]", "artist": "", "bpm": 173.0, "seconds": 238}
SWATCHES = {"stripe": "#ffe2b0", "white": "#fff8ea", "black": "#5a22d8", "denim": "#1f6dff", "grey": "#8f9aa8", "beacon": "#ff8a00"}
KNOBS = {"swagger": Knob(1.0, 0.2, 2.0), "crossing": Knob(0.7, 0.0, 1.0)}
SUITS = ("white", "black", "denim", "grey")
SIDE = 2.6  # metres along one side of the crossing
LAP = 4 * SIDE
CIRCLE = 2 * np.pi


def add(rgb, tone, much):
    """Add a colour, touching only the lights that get any."""
    lit = np.flatnonzero(much > 0.004)
    rgb[lit] += np.asarray(tone, np.float32) * much[lit, None].astype(np.float32)


def hard(d, soft=0.025):
    return np.clip(0.5 - d / (2 * soft), 0, 1)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    # How far round the square each light is, in metres, measured on the wall it is nearest to
    e = 1.3
    walls = np.stack((e - z, e - x, z + e, x + e))
    wall = walls.argmin(axis=0)
    along = np.choose(wall, (x + e, SIDE + e - z, 2 * SIDE + e - x, 3 * SIDE + z + e)) % LAP
    low = y < -0.95
    stripes = low & (np.floor((x + 1.3) / 0.325).astype(int) % 2 == 0) & ~at.post
    roof = np.flatnonzero(at.corner & (y > 0))
    return {"hero": Hero("voice", 250, 1100), "score": Score(), "at": at, "y": y, "low": low, "along": along.astype(np.float32),
            "stripes": stripes.astype(np.float32), "angle": np.arctan2(z, x).astype(np.float32), "roof": roof,
            "beacon": np.isin(at.near[roof], (2, 7)), "place": np.arange(4) * SIDE + 0.4,
            "who": 0, "glow": np.zeros(4), "kick": np.zeros(4), "turn": 0.3, "beat": 0.0, "hit": 0.0}


def gaits(t):
    """How far each of the four has gone after t beats, in paces. Each has his own walk."""
    whole, part = np.floor(t), t % 1
    pairs = np.floor(t / 2) + ease((t / 2 % 1) * 2.2)
    shuffle = (np.floor(2 * t) + ease((2 * t % 1) * 1.5)) * 0.5
    bar, k = np.floor(t / 6), t / 2 % 3
    back = bar + np.choose(int(k), (ease(k), 1 + ease(k - 1), 2 - ease(k - 2)))
    return np.array([(whole + part) * 0.5, pairs * 0.62, shuffle * 0.8, back])


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y, at, along = s.ear, st["y"], st["at"], st["along"]
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    storm = s.storm if s.drops else 0.0
    apart = 1 - np.clip(storm * 1.6 - 0.3, 0, 1)

    st["glow"] *= np.exp(-beats / 1.2)
    st["kick"] *= np.exp(-beats / 0.8)
    st["hit"] = 1.0 if ear.beat and ear.beats % 2 == 0 else st["hit"] * np.exp(-beats / 0.6)
    if h.note:
        st["who"] = (st["who"] + 1) % 4
        st["glow"][st["who"]] = st["kick"][st["who"]] = 1.0
    who = st["who"]
    st["glow"][who] = max(st["glow"][who], 0.85 * h.shine)

    # --- the crossing and its beacons ---
    was = st["beat"]
    st["beat"] = was + way * beats
    stamp = st["hit"] * (0.4 + 0.6 * (s.drops > 1)) * storm
    floor = st["stripes"] * alive * k["crossing"] * (0.42 * apart + 0.10 * storm + 0.75 * stamp)
    side = int(st["beat"] // 4) % 2
    pulse = ease(min(1.0, (st["beat"] / 4 % 1) * 5)) * ease(min(1.0, (1 - st["beat"] / 4 % 1) * 3))
    blink = np.where(st["beacon"] == bool(side), pulse, 0.0) * alive * (0.25 + 0.75 * apart)

    # --- four of them, walking ---
    if apart > 0.01:
        st["place"] += (gaits(st["beat"]) - gaits(was)) * 0.55 * (0.45 + 0.55 * s.drive)
        st["place"][who] += way * beats * 0.45 * st["kick"][who]
        bodies = []
        for i, suit in enumerate(SUITS):
            gap = along - float(st["place"][i] % LAP)
            gap -= LAP * np.rint(gap / LAP)
            stride = float(0.30 * np.sin(np.pi * st["place"][i] / 0.55))
            legs = np.minimum(np.abs(gap - stride), np.abs(gap + stride)) - 0.065
            feet = hard(legs) * st["low"]
            body = hard(np.abs(gap) - 0.17) * ~st["low"]
            shape = np.maximum(feet, body)
            if i == 1:
                floor = floor * (1 - hard(np.abs(gap) - 0.55))  # his shadow
            hot = st["glow"][i]
            bodies.append((suit, shape * apart * alive, hot))
        add(rgb, c["stripe"], floor)
        rgb[st["roof"]] += c["beacon"] * blink[:, None].astype(np.float32)
        rgb *= s.light * (1 - 0.35 * h.shine)
        for suit, shape, hot in bodies:
            add(rgb, c[suit], shape * (0.34 + 0.66 * hot) * (s.light + (s.hero_light - s.light) * hot))
            add(rgb, c["white"], shape * 0.30 * hot**2 * s.hero_light)
    else:
        add(rgb, c["stripe"], floor)
        rgb[st["roof"]] += c["beacon"] * blink[:, None].astype(np.float32)
        rgb *= s.light

    # --- come together: one creature with eight legs ---
    if apart < 0.99:
        act = (s.scene + s.drops - 1) % 3 if s.since < 900 else 0
        hand = 1 if s.drops % 2 else -1
        st["turn"] += way * hand * beats * k["swagger"] * (0.10 + 0.22 * st["hit"])
        sway = 0.24 * k["swagger"] * np.sin(np.pi * st["beat"] / 2)
        height = ((y + 1.3) / 2.6).astype(np.float32)
        hips = float(st["turn"]) + float(sway) * (0.3 + 1.2 * height)  # the head swings furthest
        land = ease(s.since / 1.5) if s.since < 3 else 1.0
        land = float(land) if land >= 1 else 0.5 + 0.5 * float(land)
        spread = 1 - 0.75 * np.clip((height - 0.45) / 0.35, 0, 1)  # two legs, one body
        toward = st["angle"] - hips
        near, best = np.full(len(y), 9.0, np.float32), np.zeros(len(y), int)
        for i in range(4):
            whole = i * np.pi / 2 + ((1 if i % 2 else -1) * 0.5 * st["turn"] if act == 2 else 0.0)
            for foot in (-1, 1):
                swing = 0.17 * np.sin(np.pi * st["beat"] / 2 + i * np.pi / 2)
                out = foot * (np.pi / 8 + swing + 0.12 * st["kick"][i])
                gap = toward - float(whole * land)
                gap -= spread * float(out * land)
                gap -= CIRCLE * np.rint(gap / CIRCLE)
                np.abs(gap, out=gap)
                if act == 1:  # flung up on its own beat
                    top = 0.30 + 0.75 * ease(1.4 * np.sin(np.pi * st["beat"] / 2 + i * np.pi / 2 + (foot > 0) * np.pi))
                    gap[height > float(top)] = 9.0
                closer = gap < near
                near[closer], best[closer] = gap[closer], i
        leg = hard(near - 0.11 - 0.04 * (height > 0.8), 0.02) * float(storm * alive * (1 - apart))
        tones = np.stack([c[n] for n in SUITS])
        hot = st["glow"][best]
        lit = np.flatnonzero(leg > 0.01)
        power = leg[lit] * (0.62 + 0.18 * ear.thump + 0.20 * hot[lit])
        blend = 0.38 * hot[lit, None] * s.hero_light
        rgb[lit] *= (1 - leg[lit, None]).astype(np.float32)
        rgb[lit] += ((tones[best[lit]] * (1 - blend) + c["white"] * blend) * power[:, None]).astype(np.float32)
        if s.since < 1.2:  # shoulder to shoulder
            add(rgb, c["white"], (at.corner & (y < 0)) * np.exp(-s.since / 0.4) * alive * 0.8)
