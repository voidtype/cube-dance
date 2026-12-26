"""The Copacabana promenade, laid round the cube. Fat black and white stone waves lie along the floor, side by side, and shift
half a wave sideways on every clap, so black becomes white. On each kick a pair of bare feet, two coral dots, takes a step
along the front kerb, and the sea laps at the bottom of the posts.

A lemon beach umbrella is planted in the top right corner of the front. It is the hero: rolled up when nobody sings, it opens
with each note of the voice and the synth as rings of lemon and white cloth. In the verses the pavement curls a little way up the
front posts. The drop pops the umbrella wide open and unrolls the stones up the walls and over the roof, where the curves
really roll. The next chorus is sunset: the stones turn pink, a second umbrella opens across from the first, and the
waves run the other way.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rio (feat. Digital Farm Animals)", "artist": "Netsky, Digital Farm Animals", "bpm": 173, "seconds": 229}
SWATCHES = {"stone": "#fff2dc", "lemon": "#ffd800", "coral": "#ff3c50", "sea": "#00b8a0", "pink": "#ff6ea8"}
KNOBS = {"roll": Knob(1.0, 0.2, 2.0)}
TAU = 2 * np.pi


def setup(cube):
    at = Place(cube)
    x, y, z = (np.where(np.abs(v) > 0.8, np.sign(v), v) for v in (at.x, at.y, at.z))
    up = np.where(at.post, at.up, (y + 1) / 2)
    # One long pavement: along the floor or roof bar, and the posts carry on from the bar beside them
    along = np.where(np.abs(at.z) > 0.8, x, z)
    lane = np.where(np.abs(at.z) > 0.8, z, x)
    return {"hero": Hero("voice", 300, 1500), "score": Score(), "at": at, "up": up.astype(np.float32),
            "along": along.astype(np.float32), "lane": lane.astype(np.float32), "x": x.astype(np.float32),
            "front": z > 0.85, "kerb": (z > 0.85) & (y < 0), "gaps": at.gaps.astype(np.float32),
            "roll": 0.0, "shift": 0.0, "step": 0, "open": 0.2, "wall": 0.1, "tide": 0.0, "pop": 0.0, "sun": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, up = s.ear, dt / s.span, st["up"]
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, s.storm
    second = s.drops >= 2

    def ease(name, to, rise, fall=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (rise if to > st[name] else fall or rise)))

    big = float(np.clip((storm - 0.40) * 8, 0, 1)) if s.drops else 0.0
    if s.drop:
        st["pop"] = 1.0
    st["pop"] *= np.exp(-beats / 1.2)
    ease("sun", float(second), 3.0)

    # --- the stones: wavy bands, half black and half white -----------------------------------
    if ear.snap and drive > 0.3:
        st["shift"] += 0.5  # black becomes white
    step = st["shift"] * (1 - np.exp(-beats / 0.14))
    st["shift"] -= step
    st["roll"] = (st["roll"] + way * f.knob["roll"] * (step + beats * (0.035 + 0.05 * drive + 0.06 * big) * (-1 if second else 1))) % 1.0
    build = float(np.clip((12 - s.togo) / 11, 0, 1)) if s.since > 4 else 0.0
    ease("wall", (0.10 + 0.30 * drive + 0.12 * ear.rumble * drive) * (1 - 0.8 * build) if big < 0.5 else 1.35, 0.9, 1.5)
    fat = 1.0 if s.scene % 2 == 0 or not big else 1.6
    curl = 0.23 * np.sin(TAU * (1.1 * up + 0.5 * st["lane"]) + TAU * st["roll"])
    wave = np.sin(TAU * (fat * st["along"] + 1.25 * up + curl + st["roll"]))
    stone = np.clip((wave - 0.32) * 9, 0, 1)
    edge = st["wall"] + 0.07 * np.sin(TAU * (st["along"] - st["roll"]))
    laid = np.clip((edge - up) * 20, 0, 1)
    lip = np.clip(1.4 - np.abs(edge - up) / 0.035, 0, 1) * drive * (1 - big)  # the edge of the roll of paving
    near = np.where(st["front"], np.float32(1), np.float32(0.18 + 0.20 * big))
    white = c["stone"] + (c["pink"] - c["stone"]) * st["sun"]
    glow = alive * (0.32 + 0.22 * drive + 0.12 * big + 0.34 * ear.thump * drive)
    rgb += white * (stone * laid * near * glow)[:, None]
    rgb += white * (lip * near * alive * 0.6)[:, None]

    # --- the sea, lapping up the posts between the stones ----------------------------------------
    st["tide"] = (st["tide"] + way * beats / 16) % 1.0
    reach = 0.10 + 0.10 * np.sin(TAU * st["tide"]) + 0.16 * ear.rumble + 0.10 * (1 - drive)
    wet = np.clip((reach + 0.05 * np.sin(TAU * (0.5 * st["along"] + 2 * st["tide"])) - up) * 18, 0, 1) * (1 - stone * laid)
    rgb += c["sea"] * (wet * near * alive * (0.30 + 0.35 * ear.rumble))[:, None]

    # --- bare feet on the kerb -------------------------------------------------------------------
    if (ear.kick or ear.beat and drive < 0.3) and f.energy > 0.08:
        st["step"] += 1
    stamp = 0.45 + 0.75 * ear.thump
    feet = np.zeros(f.cube.n, np.float32)
    for foot in (0, 1):
        # Each foot goes every other step, along the kerb and back
        k = 2 * np.floor((st["step"] + foot) / 2) - foot
        there = abs(((k * 0.22) % 3.2) - 1.6) - 0.8
        size = 0.22 if (st["step"] + foot) % 2 else 0.13
        feet = np.maximum(feet, np.clip((size - np.abs(st["x"] - there)) * 30, 0, 1))
    feet *= st["kerb"] & (up < 0.05)
    rgb *= (1 - 0.95 * feet)[:, None]
    rgb += c["coral"] * (feet * alive * stamp)[:, None]
    rgb *= s.light

    # --- the umbrella ----------------------------------------------------------------------------
    voice = h.level * (0.4 + 0.6 * h.shine) * alive
    ease("open", max((0.16 + 0.42 * voice) * (1 - 0.5 * build) + 0.22 * big, 1.0 * st["pop"]), 0.10, 0.55)
    wide = st["open"]
    for corner, size in ((7, wide), (3, wide * 0.85 * st["sun"])):
        if size < 0.03:
            continue
        away = st["gaps"][:, corner]
        cloth = np.clip((size - away) * 28, 0, 1)
        panel = (away / max(size, 0.05) * 5).astype(int) % 2  # five rings of cloth however far it's open
        rim = np.clip(1.4 - np.abs(size - away) / 0.03, 0, 1)
        shade = s.hero_light * (0.55 + 0.45 * voice + 0.3 * st["pop"])
        rgb *= (1 - 0.96 * cloth)[:, None]
        rgb += c["lemon"] * (cloth * (panel == 0) * shade)[:, None] + c["stone"] * ((cloth * (panel == 1) * 0.55 + rim * 0.8) * shade)[:, None]
