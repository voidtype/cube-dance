"""Pink and white, for Maja's wedding ceremony. One still picture: white columns, rose pink horizontals.

The corner boxes are white outlines with their X's off, so each column runs the full height. Nothing moves or listens to the music.
"""

import numpy as np

from cube_dance.program import Knob

API = 1
# Matched by eye on the real cube: "#ffb4c0" looked too white there.
SWATCHES = {"pale": "#ffa3b2", "deep": "#ff5770", "white": "#fff4ec"}
# pink: from pale rose to deep rose. glow: how bright. Set them once by eye, then leave them.
KNOBS = {"pink": Knob(0.5, 0, 1), "glow": Knob(1.0, 0.3, 1.0)}


def setup(cube):
    return np.array(cube.rails), np.array(cube.diagonals)  # the horizontal beams, and the X's in the corners


def render(f, rgb):
    beams, crosses = f.state
    pink = f.colour["pale"] + (f.colour["deep"] - f.colour["pale"]) * f.knob["pink"]
    rgb[:] = f.colour["white"] * f.knob["glow"]
    rgb[beams] = pink * f.knob["glow"]
    rgb[crosses] = 0
