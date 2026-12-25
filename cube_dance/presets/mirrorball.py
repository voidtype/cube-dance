"""House. The cube is a dance floor with a mirror ball turning above it.

Warm light ducks under every kick and swells back, the way a house mix pumps. Flecks slide
round the frame and glint with the hats. The breakdown leaves just the flecks, in violet.
"""

import numpy as np

from cube_dance.listen import Listener
from cube_dance.program import Knob, Pad

API = 1
SWATCHES = {"gold": "#ffb02e", "rose": "#ff2f7a", "violet": "#6a2cff", "glint": "#fff1cf"}
KNOBS = {
    "turn": Knob(0.10, 0.02, 0.4),  # turns a second
    "flecks": Knob(1.0, 0, 1.6),
    "warmth": Knob(0.62, 0, 1),
    "pump": Knob(0.8, 0, 1),
}
PADS = {"spin": Pad("hold", "glint"), "lights up": Pad("hold", "gold"), "sparkle": Pad("fire", "glint"),
        "lower": Pad("toggle", "violet")}


def setup(cube):
    p = cube.xyz / np.linalg.norm(cube.xyz, axis=1, keepdims=True)
    return {
        "ear": Listener(), "angle": 0.0, "swell": 1.0, "sparkle": 0.0,
        "row": (np.arcsin(p[:, 1]) / np.pi + 0.5) * 11,
        "around": np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi),
        "belt": np.sqrt(1 - p[:, 1] ** 2),
        "y": cube.xyz01[:, 1],
    }


def render(f, rgb):
    s, k, c = f.state, f.knob, f.colour
    ear = s["ear"].hear(f)
    up = max(ear.drive, f.pad["lights up"].held) * (1 - 0.8 * f.pad["lower"].active)

    turn = k["turn"] * (0.45 + 0.55 * ear.drive + 2.5 * ear.lift**2 + 4 * f.pad["spin"].held)
    if not f.freeze:
        s["angle"] += f.dt * turn * (-1 if f.reverse else 1)

    # Rows of mirrors. Each row has its own number of tiles and its own small offset.
    row = np.floor(s["row"])
    tiles = np.maximum(4, np.round(22 * np.cos((row + 0.5) / 11 * np.pi - np.pi / 2)))
    place = (s["around"] + s["angle"] + 0.37 * row) * tiles
    tile = np.floor(place)
    across = (place - tile - 0.5) * 2
    down = (s["row"] - row - 0.5) * 2
    seed = np.mod(np.sin(row * 12.9898 + np.mod(tile, tiles) * 78.233) * 43758.5453, 1)
    fleck = np.exp(-(np.square(across / 0.38) + np.square(down / 0.75)) / f.size) * (seed > 0.45)

    # The pump: gone on the kick, back by the offbeat
    s["swell"] += (1 - s["swell"]) * (1 - np.exp(-f.dt / 0.14))
    if ear.beat:
        s["swell"] = 1 - k["pump"]
    y = s["y"]
    wash = c["rose"] + (c["gold"] - c["rose"]) * np.clip(1.25 - 1.4 * y + 0.35 * ear.voice, 0, 1)[:, None]
    rise = np.clip((ear.lift * 1.25 - y) * 5, 0, 1) * ear.lift * 0.3  # fills the cube before a chorus
    rgb += wash * (k["warmth"] * up * s["swell"] * (0.35 + 0.45 * ear.voice + 0.2 * ear.rumble))
    rgb += rise[:, None] * wash
    rgb += c["violet"] * ((1 - up) * k["warmth"] * (0.05 + 0.30 * ear.voice) * (0.35 + 0.65 * y))[:, None]

    if f.pad["sparkle"].pressed:
        s["sparkle"] = 1.0
    s["sparkle"] *= np.exp(-f.dt / 0.35)
    glint = 0.30 + 0.35 * ear.voice + 0.9 * ear.air * (seed > 0.72) + s["sparkle"] + ear.burst
    warm = np.where((seed > 0.72)[:, None], c["glint"], c["gold"])
    cool = np.where((seed > 0.72)[:, None], c["glint"], c["violet"] * 1.3)
    level = k["flecks"] * (0.04 + 0.96 * min(1.0, 2.5 * f.energy))
    rgb += (fleck * glint * level)[:, None] * (cool + (warm - cool) * up)

    rgb[f.cube.corners] += c["gold"] * (ear.thump * up * 0.75)
    rgb += c["gold"] * (0.55 * ear.burst**2)
    f.light("spin", c["glint"], 0.25 + 0.75 * s["swell"])
