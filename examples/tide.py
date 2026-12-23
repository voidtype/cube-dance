"""A rising tide on the posts, foam on bass hits and a gold wash on hold."""

import numpy as np
from cube_dance.program import Knob, Pad

API = 1
SWATCHES = {"water": "#8352ff", "foam": "#6affdb", "sun": "#ffae38"}
KNOBS = {"speed": Knob(0.6, 0, 3), "width": Knob(0.14, 0.02, 0.5)}
PADS = {"dawn": Pad("hold", "sun"), "reverse": Pad("toggle", "water")}


def setup(cube):
    return {"phase": 0.0, "height": cube.xyz01[:, 1]}


def render(f, rgb):
    direction = -1 if f.pad["reverse"].active else 1
    phase = (f.state["phase"] + direction * f.dt * f.knob["speed"]) % 1
    f.state["phase"] = phase
    distance = (f.state["height"] - phase + 0.5) % 1 - 0.5
    wave = np.exp(-((distance / f.knob["width"]) ** 2))
    posts = f.cube.posts
    rgb[posts] = wave[posts, None] * f.colour["water"] * f.audio.mid
    rgb[f.cube.corners] = f.colour["foam"] * f.audio.bass
    if f.pad["dawn"].held:
        rgb[f.cube.top] += f.colour["sun"] * 0.7
    f.light("reverse", f.colour["water"], 0.25 + 0.75 * phase)
