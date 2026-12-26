"""A strip with only one side. A single petrol and oil-violet ribbon runs round the frame, front to
back, with an odd number of half twists, so there's one place, the seam, where bright meets black and
every lap comes back inside out. The growling bass is the seam: an acid gold bar that lurches round the
front the other way with every note, wider the louder it growls. Kicks fatten the ribbon, and each snare
turns it inside out, so what was lit goes black. Before the drop the ribbon thins to a thread. The drop
opens it wide, then cuts its loops shorter and shorter until it's chasing its own seam.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Surfaceless", "artist": "Noisia", "bpm": 160.0, "seconds": 99}
SWATCHES = {"petrol": "#0092c4", "oil": "#5a18d8", "rim": "#30ffd8", "acid": "#c8ff28", "gold": "#ffb030"}


def setup(cube):
    x, y, _ = cube.xyz.T
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube),
            "lap": (np.arctan2(x, y) / TAU % 1).astype(np.float32),
            "turn": 0.0, "flip": 0.0, "flip_to": 0.0, "flipped": 9.0, "twists": 3.0, "seam": 0.5, "seam_to": 0.5}


def render(f, rgb):
    m, c = f.state, f.colour
    h, z, lap = m["hero"], m["at"].z, m["lap"]
    s = m["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        m["flip_to"], m["seam_to"] = m["flip"], m["seam"]
    build = float(np.clip(s.togo / 8, 0, 1))
    fresh = float(np.exp(-s.since / 12))

    # How many half twists: always odd, so there's always just one side
    if s.since < 32:
        want = 3 + 2 * int(s.since // 8)
    else:
        want = (3, 5, 3, 7)[s.scene % 4] if s.drive > 0.5 else 3
    m["twists"] += (want - m["twists"]) * (1 - np.exp(-3 * step))

    # The snare turns the ribbon inside out
    m["flipped"] += step
    if ear.snap and m["flipped"] > 1.4 and s.drive > 0.45:
        m["flip_to"] += np.pi
        m["flipped"] = 0.0
    m["flip"] += (m["flip_to"] - m["flip"]) * (1 - np.exp(-f.dt / 0.07))
    m["turn"] += step * (0.5 + 0.7 * s.drive + 0.8 * h.level + 1.2 * fresh)

    # The seam runs the other way and lurches on each bass note
    m["seam_to"] -= step / 16 + (1 / 20 if h.note else 0)
    m["seam"] += (m["seam_to"] - m["seam"]) * (1 - np.exp(-f.dt / 0.06))
    u = (lap - m["seam"]) % 1
    theta = np.pi * m["twists"] * u + m["turn"] + m["flip"]
    side = z * np.cos(theta)
    cut = 0.58 - 0.25 * ear.thump * s.drive - 0.25 * fresh + 0.4 * (1 - build)
    ribbon = np.clip((side - cut) / 0.06, 0, 1)
    sheen = 0.5 + 0.5 * np.sin(2 * theta + 2.5 * z)
    glow = (0.5 + 0.25 * s.drive + 0.25 * ear.thump + 0.3 * fresh) * (0.4 + 0.6 * build)
    rgb += (ribbon * (1 - sheen) * glow)[:, None] * c["petrol"]
    rgb += (ribbon * sheen * glow)[:, None] * c["oil"]
    rim = np.clip(1.4 - np.abs(side - cut) / 0.07, 0, 1) * (0.25 + 0.45 * ear.crack + 0.3 * fresh)
    rgb += rim[:, None] * c["rim"]
    rgb *= s.light

    # The hero: the seam itself, on the crowd's side
    gap = np.abs((u + 0.5) % 1 - 0.5)
    wide = 0.02 + 0.055 * h.level + 0.02 * fresh
    bar = np.clip((wide - gap) / 0.008, 0, 1) * np.clip((z + 0.2) / 0.1, 0, 1)
    rgb *= (1 - bar)[:, None]
    hue = c["gold"] + (c["acid"] - c["gold"]) * min(1.0, 1.3 * h.pitch)
    rgb += (bar * (0.4 + 0.6 * h.level) * s.hero_light)[:, None] * hue
