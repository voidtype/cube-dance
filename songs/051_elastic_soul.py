"""Everything here is rubber, pinned to the corners of the frame and never quite at rest.

Bands: a dull red strip hangs over three edges from one corner to the far one. A snare plucks it, so
two hot kinks split from the pluck, run to the pins, bounce back upside down (their colour flips) and
cross until they tire. The intro is one band in the dark, then two, then three.
The stretch is the hero: the bass hauls three latex tongues out of one corner along its edges. They
hang on a real spring, so they overshoot, wobble, go pale when taut and slap home. The next pull of
the bass comes from the far corner.
Breakdown: a rubber balloon, slow, squashed tall and wide, seen only where its skin cuts the frame.
Drop: the whole cube has been hauled to one corner, and is let go. The slab of light cracks across
to the other corner, rebounds a shorter way, and again, until it sits still. In the second drop two
are let go from opposite corners, pass through each other, and leave a tug of war behind.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, ball, skin, slab, turned

API = 1
SONG = {"title": "Alix Perez - Entanglements - 03 - Elastic Soul", "artist": "", "bpm": 174, "seconds": 290}
SWATCHES = {"latex": "#d6ff1f", "gum": "#ff2f4a", "taut": "#fff3c4", "ink": "#3a1cff"}
KNOBS = {"stretch": Knob(1.0, 0.4, 1.5), "bounce": Knob(0.5, 0.1, 0.9)}
PADS = {"pluck": Pad("fire", "gum"), "let go": Pad("fire", "latex")}
PINS = (0, 6, 3, 5)  # one end of each long diagonal; the other is 7 - pin
WAYS = ((4, 2, 1), (2, 1, 4), (1, 4, 2))


def setup(cube):
    # Distance along the frame from each corner, in edges: 0 there, 3 in the far corner
    away = np.abs(cube.xyz[:, None] - cube.corner_xyz[None]).sum(axis=2).T / 2.6
    bands = []
    for i, pin in enumerate(PINS):
        for way in WAYS:
            along, at = np.full(cube.n, -1.0, np.float32), pin
            for leg, turn in enumerate(way):
                idx, part = cube.route(at, at ^ turn)
                along[idx] = leg + part
                at ^= turn
            idx = np.flatnonzero(along >= 0)
            bands.append((idx, along[idx]))
    return {"hero": Hero("bass", 40, 230), "score": Score(), "away": away.astype(np.float32), "bands": bands,
            "xyz": cube.xyz.astype(np.float32), "plucks": [], "count": 0, "long": 0.0, "speed": 0.0, "pin": 0,
            "sag": 0.0, "sag_speed": 0.0, "turn": 0.0, "breath": 0.0, "thrown": 99.0, "since": 9.0}


def spring(s, x, v, to, dt, stiff, loose):
    """A weight on a rubber band, time in beats. Small steps keep it from blowing up."""
    steps = max(1, int(np.ceil(dt / 0.02)))
    for _ in range(steps):
        s[v] += (stiff * (to - s[x]) - loose * s[v]) * dt / steps
        s[x] += s[v] * dt / steps


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    m = s["score"].follow(f, h)
    ear, beats = m.ear, min(1.0, f.dt / m.span)
    if f.discontinuity:
        s["plucks"].clear()
        s.update(long=0.0, speed=0.0, sag=0.0, sag_speed=0.0, thrown=99.0)
    alive = min(1.0, 3 * f.energy)
    loose = 5.5 - 5 * f.knob["bounce"]
    second = m.drops >= 2
    raging = m.storm > 0.4 and m.drops > 0
    scene = m.scene % 3 if raging else 0
    calm = float(np.clip((m.calm - 3) / 5, 0, 1))
    s["thrown"] += beats
    s["since"] += beats
    if m.drop or f.pad["let go"].pressed:
        s["thrown"] = 0.0
        s["plucks"].clear()
    thrown = s["thrown"]
    settle = float(np.clip((thrown - 5) / 3, 0, 1))  # the let-go has the frame to itself at first

    # --- bands, plucked by the snare
    act = min(3, 1 + m.opened // 32) if not m.drops else 3
    act = 1 if calm > 0.5 else act
    way = m.scene % 3
    hung = [3 * i + (way + i) % 3 for i in range(act)]
    if (ear.snap or f.pad["pluck"].pressed) and settle > 0.3 and alive > 0.1:
        s["count"] += 1
        which = hung[s["count"] % len(hung)]
        s["plucks"] = s["plucks"][-4:] + [[which, (0.8, 1.9, 1.3, 2.3)[s["count"] % 4], 0.0]]
    for which in () if raging else hung:  # a drop keeps only the ones being plucked
        idx, along = s["bands"][which]
        rest = 0.10 + 0.04 * np.sin(np.pi * along + 1.2 * f.t) * np.sin(np.pi * along / 3)
        rgb[idx] += c["gum"] * (rest * (1 - 0.6 * calm) * settle)[:, None]
    for one in s["plucks"]:
        one[2] += beats
        idx, along = s["bands"][one[0]]
        tired = np.exp(-one[2] / 1.5)
        for side in (-1, 1):
            # Unfold the band: a kink that reaches a pin comes back the other way up
            far = one[1] + side * 2.6 * one[2]
            place, flips = 3 - abs(far % 6 - 3), int(np.floor(far / 3)) % 2
            kink = np.clip((0.12 + 0.20 * tired - np.abs(along - place)) * 14, 0, 1)
            tone = c["ink"] * 1.3 if flips else c["gum"] * 1.2
            rgb[idx] += (tone + c["taut"] * 0.5 * np.exp(-one[2] / 0.25)) * (kink * tired * settle)[:, None]
    s["plucks"] = [one for one in s["plucks"] if one[2] < 5]

    # --- hoops: two loops of rubber round the frame, bent by the kick
    if ear.kick:
        s["sag_speed"] += 5.0 * (1 if s["count"] % 2 else -1)
    spring(s, "sag", "sag_speed", 0.0, beats, 30.0, 2.0)
    s["turn"] += beats * (0.05 + 0.03 * second)
    if raging and scene == 1 and settle > 0:
        for i in range(2):
            p = turned(s["xyz"], yaw=s["turn"] * (1 - 2 * i) + 1.5 * i, pitch=0.62 + 0.3 * i)
            p[:, 1] -= 0.55 * s["sag"] * np.sin(2 * np.arctan2(p[:, 2], p[:, 0])) + 0.25 - 0.5 * i
            hoop = np.clip(slab(p, 0.07) * -25 + 0.5, 0, 1)
            rgb += (c["ink"] if i else c["gum"]) * (hoop * 0.9 * settle * m.storm)[:, None]

    # --- the balloon: a breakdown, and the third scene of a drop
    show = max(calm * alive, float(raging and scene == 2) * m.storm * settle)
    s["breath"] += beats * (0.10 if calm > 0 else 0.25)
    if show > 0.01:
        squash = 0.20 * np.sin(np.pi * s["breath"]) + 0.16 * np.clip(s["sag"], -1, 1) * (1 - calm)
        p = turned(s["xyz"], yaw=0.6 * s["breath"], roll=0.5)
        p = p * np.array([1 + squash, 1 / (1 + squash) ** 2, 1 + squash], np.float32)
        d = ball(p, 1.52 + 0.10 * np.sin(0.7 * np.pi * s["breath"]))
        rgb += c["ink"] * (skin(d, 0.10) * show * (0.9 - 0.4 * calm))[:, None]
        rgb += c["gum"] * (skin(d + 0.08, 0.04) * show * (0.9 - 0.4 * calm))[:, None]

    rgb *= (1 - 0.45 * h.level * (1 - calm)) * m.light

    # --- the let-go: a slab that cracks from corner to corner, each rebound shorter
    home = 7 if second else 0
    if thrown < 8:
        left = np.exp(-thrown / 3.0)
        place = 3 * left * abs(np.cos(np.pi * thrown / 2))
        fast = abs(np.sin(np.pi * thrown / 2)) * left
        fade = float(np.clip((8 - thrown) / 3, 0, 1))
        for i in range(2 if second else 1):
            away = s["away"][home ^ (7 * i)]
            block = np.clip(((0.24 if second else 0.34) + 0.24 * fast - np.abs(away - place)) * 14, 0, 1)
            cord = (away < place) * (np.sin(away * 42 / (0.6 + place)) > 0.55) * 0.35  # stretched ribs behind it
            tone = c["latex"] if not i else c["gum"]
            rgb += (tone + (c["taut"] - tone) * 0.5 * fast) * (block * fade)[:, None]
            rgb += c["gum" if not i else "ink"] * (cord * fade)[:, None]

    # --- the hero: the bass hauls on a corner
    if h.note and s["since"] > 0.9:
        s["pin"], s["since"] = s["pin"] + 1, 0.0
        s["speed"] += 3.0
    to = 0.85 * h.level * f.knob["stretch"] * alive * (1 - 0.6 * calm)
    if m.calm > 8 and m.togo < 16:  # hauled right across the frame before it's let go
        to = 2.9 * (1 - m.togo / 16)
    spring(s, "long", "speed", to, beats, 60.0, 2 * loose)
    s["long"] = float(np.clip(s["long"], 0, 3.0))
    if thrown > 4:
        pin = PINS[(m.scene + m.drops) % 4] ^ (7 * (s["pin"] % 2))
        reach, taut = s["long"], float(np.clip(s["long"] - 0.4, 0, 1))
        for i in range(2 if second and raging else 1):  # the tug of war: both ends pull, never equally
            away = s["away"][pin ^ (7 * i)]
            size = reach if not i else max(0.0, 0.9 - reach)
            body = np.clip((size - away) * 16, 0, 1) * (0.45 + 0.35 * h.level)
            tip = np.clip((0.09 - np.abs(away - size)) * 18, 0, 1) * min(1.0, 4 * size)
            tone = (c["latex"] + (c["taut"] - c["latex"]) * 0.6 * taut) if not i else c["gum"]
            rgb += (tone * (body * min(1.0, 1.3 - 0.25 * reach))[:, None] + c["taut"] * tip[:, None]) * (
                m.hero_light * settle * alive)
    f.light("pluck", c["gum"], 0.2 + 0.8 * ear.crack)
