"""Voices, classics, soundtracks and slow songs. Three lanterns drift through the dark.

Each lights only the part of the frame it passes. The one that's singing swells with the voice, and
hands over to the next at the end of a line. Water moves along the floor, and fireflies answer high
sounds. Nothing here flashes on a beat.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, flavour

API = 1
SWATCHES = {"candle": "#ff8a1c", "rose": "#ff3f5e", "moon": "#8fb8ff", "water": "#0a3cff", "fly": "#d8ff5a"}
KNOBS = {"drift": Knob(1.0, 0, 3), "glow": Knob(1.0, 0.3, 1.5), "water": Knob(0.45, 0, 1), "flies": Knob(0.8, 0, 1.2)}
PADS = {"pass on": Pad("fire", "candle"), "bright": Pad("hold", "moon"), "flies": Pad("hold", "fly"), "dark": Pad("toggle", "water")}
SETS = (("candle", "rose", "moon"), ("moon", "candle", "rose"), ("rose", "moon", "candle"))


def setup(cube):
    at = Place(cube)
    return {"score": Score(fade=False), "hero": Hero("voice", 180, 1300), "at": at, "xyz": cube.xyz / 1.3, "path": 0.0,
            "turn": 0, "size": np.array([0.5, 0.5, 0.5]), "rested": 0.0, "flow": 0.0, "fly": np.zeros(cube.n, np.float32),
            "spots": np.array_split(cube.rng.permutation(cube.n)[: cube.n // 12], 60)}


def render(f, rgb):
    st, k, at, h = f.state, f.knob, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)

    # A pause between lines passes the song to the next lantern
    st["rested"] = 0.0 if h.on else st["rested"] + beats
    if h.note and st["rested"] == 0 and st.get("gap", 0) > 0.9 or f.pad["pass on"].pressed:
        st["turn"] += 1
    st["gap"] = st["rested"] if st["rested"] else 0.0 if h.note else st.get("gap", 0)

    st["path"] += beats * 0.045 * k["drift"] * (-1 if f.reverse else 1) * (not f.freeze)
    names = SETS[flavour(f, 3)]
    for i in range(3):
        a = 2 * np.pi * (st["path"] * (1, 0.8, 1.3)[i] + i / 3)
        # Paths that stay close to the frame: round the outside, rising and sinking
        spot = np.array([np.cos(a), 0.85 * np.sin(1.5 * a + 2 * i), np.sin(a)])
        spot[[0, 2]] /= max(abs(spot[0]), abs(spot[2]))
        singing = i == st["turn"] % 3
        goal = (0.72 + 0.75 * h.level if singing else 0.50 + 0.20 * ear.voice) + 0.5 * f.pad["bright"].held
        st["size"][i] += (goal - st["size"][i]) * (1 - np.exp(-f.dt / 0.12))
        gap = np.sqrt(np.square(st["xyz"] - spot).sum(axis=1)) / (st["size"][i] * f.size)
        light = np.clip(1.6 * (1 - gap), 0, 1) * k["glow"]
        rgb += light[:, None] * f.colour[names[i]] * ((1.0 if singing else 0.7) * alive)
        core = gap < 0.22
        rgb[core] += 0.35 * (1.0 if singing else 0.4) * alive

    # Water: long slow bars on the floor, a paler one now and then
    st["flow"] += beats * 0.06 * (not f.freeze)
    wave = np.sin(2 * np.pi * (at.x * 0.8 + at.z * 0.5 - st["flow"])) + np.sin(2 * np.pi * (at.z * 0.9 + 0.7 * st["flow"]))
    floor = at.y < -0.93
    rgb[floor & (wave > 0.4)] += f.colour["water"] * k["water"] * (0.5 + 0.8 * ear.rumble) * alive

    # Fireflies: a few lights each, never the same place twice in a row
    st["fly"] *= np.exp(-f.dt / 0.5)
    if (ear.snap or f.pad["flies"].held) and f.dt > 0:
        st["fly"][st["spots"][(ear.beats * 7 + int(f.t * 9)) % 60]] = 0.4 + 0.6 * ear.air
    rgb += st["fly"][:, None] * f.colour["fly"] * k["flies"]
    if f.pad["dark"].active:
        rgb *= 0.3
