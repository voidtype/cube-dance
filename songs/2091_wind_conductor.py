"""Windwaker. A white baton cuts up, left, right. Each note changes the
wind and a red boat tacks across the footlights. The upstroke at the drop
pulls the wind into a waterspout, hauling the boat up to the lip. The next
spout divides against itself. The last throws the boat over the top and
catches it on alternating sides as the conductor brings the sea down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Windwaker - Original Mix", "artist": "Mord Fustang", "bpm": 128.0, "seconds": 328}
SWATCHES = {"wind": "#13ebde", "sea": "#0077ad", "sail": "#ff3415", "stick": "#e4fffa"}
KNOBS = {"gale": Knob(1, 0.35, 2.0), "sail": Knob(1, 0.6, 1.7)}
PADS = {"tack": Pad("fire", "sail"), "spout": Pad("hold", "wind")}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32) / 1.3
    depth = cube.rails & (abs(z) < abs(x))
    face = (z > 0) & ~depth
    # One unit along each side. The boat starts halfway along the bottom.
    coast = (
        np.where(
            abs(x) < abs(y), np.where(y < 0, 0.5 * x, 2 - 0.5 * x), np.where(x > 0, 1 + 0.5 * y, 3 - 0.5 * y)
        )
        % 4
    )
    front = np.flatnonzero(face)
    return dict(
        score=Score(),
        hero=Hero("lead", 380, 980),
        x=x,
        y=y,
        z=z,
        theta=np.arctan2(x, z) / (2 * np.pi),
        front=front,
        coast=coast[front],
        post=np.flatnonzero(cube.posts),
        water=np.flatnonzero(cube.rails & (y < 0)),
        sky=np.flatnonzero(cube.rails & (y > 0)),
        rail=np.where(depth, z, x),
        foam=cube.rng.random(cube.n).astype(np.float32),
        outside=(np.abs(x) + np.abs(y) + np.abs(z) - np.minimum(np.abs(x), np.minimum(np.abs(y), np.abs(z))))
        > 1.82,
        distance=np.where(face, 1.0, np.where(depth, 0.48, 0.14)).astype(np.float32),
        t=0.0,
        start=0,
        spin=0.0,
        stroke=9.0,
        call=-1,
        kick=9.0,
        snap=9.0,
        pitch=0.5,
        wind=1.0,
        lift=0.0,
        boat=0.0,
        helm=1.0,
        low=0.0,
        leap=0.0,
        side=1,
    )


def add(rgb, c, a):
    for channel in range(3):
        rgb[:, channel] += c[channel] * a


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(
            hero=Hero("lead", 380, 980),
            t=0.0,
            start=0,
            spin=0.0,
            stroke=9.0,
            call=-1,
            kick=9.0,
            snap=9.0,
            pitch=0.5,
            wind=1.0,
            lift=0.0,
            boat=0.0,
            helm=1.0,
            low=0.0,
            leap=0.0,
            side=1,
        )
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt / s.span
    v["t"] += b
    if s.drop:
        v.update(
            start=e.beats, call=0, stroke=0.0, lift=1.0, spin=0.0, leap=1.0, side=-1 if s.drops % 2 == 0 else 1
        )
    n = e.beats - v["start"]
    mirror = n // 8 % 2
    opposing = n // 16 % 2
    act = (s.scene + max(0, s.drops - 1)) % 3
    surge = max(0.0, min(1.0, (11 - s.since) / 3))
    go = max(s.drive, surge)
    twister = f.pad["spout"].held or (s.drops and (surge or (s.storm > 0.55 and s.drive > 0.33)))
    v["lift"] += (float(bool(twister)) - v["lift"]) * (1 - np.exp(-b / (0.34 if twister else 2.0)))
    lift = float(v["lift"])
    v["stroke"] += b
    v["kick"] = 0.0 if e.kick or s.drop else v["kick"] + b
    v["snap"] = 0.0 if e.snap else v["snap"] + b
    v["low"] += (e.rumble - v["low"]) * (1 - np.exp(-b / 0.17))
    low = float(v["low"])
    v["leap"] *= np.exp(-b / 0.42)
    if (h.note or (h.on and abs(h.pitch - v["pitch"]) > 0.16 and v["stroke"] > 0.26)) and s.since > 0.68:
        v.update(call=(v["call"] + 1) % 3, stroke=0.0, pitch=float(h.pitch), leap=1.0)
    if f.pad["tack"].pressed:
        v["helm"] *= -1
        v["leap"] = 1.0
    call = v["call"]
    goal = (0.0, -1.0, 1.0)[call] * v["helm"]
    v["wind"] += (goal - v["wind"]) * (1 - np.exp(-b / 0.23))
    breeze = float(v["wind"])
    speed = (0.08 + 0.14 * go + 0.18 * low + 0.13 * v["leap"]) * f.knob["gale"]
    if not f.freeze:
        v["spin"] += b * speed * (-1 if f.reverse else 1) * v["side"]
    t, spin = float(v["t"]), float(v["spin"])
    x, y, z = v["x"], v["y"], v["z"]
    lanes = v["outside"]
    # Curved gusts take a moment to swing into the baton heading. A gust
    # on the far side runs half a cycle late. Leave open air between them.
    if lift < 0.99:
        slope = 0.32 + 0.79 * abs(breeze)
        wave = x * breeze + y * slope + 0.38 * z + 0.32 * np.sin(3 * x - 1.3 * spin + z)
        phase = (wave * (1.03 + 0.34 * mirror) - spin + 0.23 * lanes) % 1
        gust = np.clip((0.179 + 0.036 * go - phase) * 7, 0, 1)
        add(rgb, c["wind"], gust * v["distance"] * (0.57 + 0.39 * go) * (1 - lift))
    if lift > 0.01:
        # A funnel of rising, tapered spirals. The two outer strands
        # unwind on the second drop. Later the funnel folds at the waist.
        height = y + 0.24 * x * np.sin(spin * 2) + 0.12 * z
        turn = v["theta"]
        if act == 1:
            turn = np.where(x > 0, -turn, turn)
        if act == 2:
            height = abs(height) - 0.45
        helix = (2 * turn + height * (0.76 + 0.27 * low) + 0.17 * lanes - spin) % 1
        width = 0.139 + 0.064 * y + 0.034 * low + 0.07 * surge
        edge = np.clip((width - helix) * 8, 0, 1)
        core = np.clip((0.062 - abs(helix - width)) * 16, 0, 1)
        add(rgb, c["sea"], core * v["distance"] * lift * (0.72 + 0.32 * go))
        add(rgb, c["wind"], edge * v["distance"] * lift * (0.83 + 0.26 * surge))

    # Bass tips the sea from one post to the other. The kick breaks
    # two waves against the hull and the snare throws their crests up.
    i = v["post"]
    tide = abs(y[i] + 0.66 - 0.92 * low - 0.28 * x[i] * breeze - 0.18 * np.sin(t * 1.3 + z[i]))
    rgb[i] += c["sea"] * ((tide < 0.14 + 0.16 * low) * v["distance"][i] * (0.54 + 0.53 * go))[:, None]
    i = v["water"]
    r = abs(v["rail"][i] - 0.17 * breeze)
    wake = abs(r - min(1.4, 1.5 * v["kick"]))
    rgb[i] += c["wind"] * ((wake < 0.24) * (0.37 + 0.73 * go))[:, None]
    i = v["sky"]
    slap = v["snap"]
    crest = abs(v["rail"][i] * (1 - 2 * mirror) + 0.84 - 2.45 * slap)
    foam = v["foam"][i]
    rgb[i] += c["stick"] * ((crest < 0.245) * (foam < 0.43 + 0.47 * e.air) * (0.36 + 0.45 * go))[:, None]
    if surge:
        # Sea spray falls off the high rail into the revolving lip.
        spray = (y > 0.72) & (v["foam"] < 0.2 + 0.14 * e.air) & (np.sin(x * 6 - spin * 5 + z) > -0.37)
        add(rgb, c["stick"], spray * surge * 0.77)
    rgb *= s.light * (0.22 + 0.78 * min(1.0, max(0.0, s.togo / 10))) * (1 - 0.24 * h.shine)

    # A little red hull with a triangular rake across the truss rods.
    # Signed shortest distance lets it climb through either corner.
    i, q = v["front"], v["coast"]
    v["boat"] += (0.35 * breeze + 0.09 * np.sin(t * 0.74) - v["boat"]) * (1 - np.exp(-b / 0.65))
    high = 2 + 0.59 * np.sin(1.9 * spin)
    if s.drops >= 3 or opposing:
        high = 2 + 1.66 * np.sin(1.24 * spin)
    # Blend the climb into the rolling lip so the boat cannot teleport
    # when a wide swing is already underway at the end of the upstroke.
    if v["side"] < 0:
        high -= 4
    if s.since < 4:
        climb = v["side"] * (0.2 + 1.8 * (1 - (1 - min(1.0, s.since / 3)) ** 2))
        high = climb + max(0.0, s.since - 3) * (high - climb)
    hull = ((1 - lift) * v["boat"] + lift * high) % 4
    gap = (q - float(hull) + 2) % 4 - 2
    bow = abs(gap - 0.038 * breeze * lanes[i])
    red = bow < (0.101 + 0.027 * low) * f.knob["sail"]
    # The baton always lands at the front, leaving a clean black margin.
    age = v["stroke"]
    flick = 1 - (1 - min(1.0, age / 0.53)) ** 2
    if call == 0:
        centre = (1 if (mirror ^ opposing) else 3) + (0.44 - 0.89 * flick) * (
            1 if not (mirror ^ opposing) else -1
        )
    else:
        centre = 2 + (0.43 - 0.86 * flick) * (1 if call == 2 else -1)
    white = abs(q - centre)
    length = 0.085 + 0.095 * v["pitch"] + 0.10 * v["leap"]
    struck = max(float(v["leap"]), 0.78 * h.level, 0.08)
    rgb[i[white < length + 0.066]] *= 1 - 0.83 * struck
    rgb[i[white < length]] += c["stick"] * 1.13 * struck * s.hero_light
    rgb[i[red]] = c["sail"] * (0.86 + 0.27 * go) * s.hero_light
    rgb *= min(1.0, 0.16 + f.energy * 3)
