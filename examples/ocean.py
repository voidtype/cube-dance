"""Cross swell. A moving sea surface cuts through the cube in world space."""

import numpy as np
from cube_dance.program import Knob, Pad

API = 1
SWATCHES = {"deep": "#021369", "surf": "#00bbf9", "foam": "#adfff9"}
KNOBS = {
    "tide": Knob(0.50, 0.16, 0.84),
    "swell": Knob(0.22, 0.02, 0.45),
    "speed": Knob(1.0, 0.25, 2.5),
    "foam": Knob(0.028, 0.008, 0.08),
}
PADS = {"surge": Pad("hold", "surf"), "whitecap": Pad("hold", "foam")}


def setup(cube):
    x, y, z = cube.xyz01.T
    return dict(y=y, across=3.5*x + 1.8*z, chop=7*z - 4*x, phase=0., bass=0.)


def render(f, rgb):
    s, k, c = f.state, f.knob, f.colour
    if f.discontinuity:
        s["bass"] = f.audio.bass
    # Fast attack and a gentler return so low notes lift the whole surface.
    rate = 21 if f.audio.bass > s["bass"] else 4
    s["bass"] += (f.audio.bass - s["bass"]) * (1 - np.exp(-rate*f.dt))
    if not f.freeze:
        s["phase"] += (-1 if f.reverse else 1) * f.dt * k["speed"]
    t, bass = s["phase"], s["bass"]
    swell = np.sin(s["across"] - 1.9*t)
    ripple = np.sin(s["chop"] + 2.6*t)
    level = k["tide"] + 0.12*bass + 0.22*f.pad["surge"].held
    height = level + k["swell"]*((0.72 + 0.45*bass)*swell + 0.24*ripple)
    depth = height - s["y"]
    # A thin crest at the intersection, with shafts of turquoise beneath it.
    width = k["foam"]*(1 + 0.6*f.audio.treble)
    foam = np.exp(-np.square(depth / width))
    light = np.exp(-5*np.maximum(depth, 0)) * (0.48 + 0.16*ripple + 0.18*f.audio.mid)
    rgb[:] = c["deep"]*(0.44 + 0.26*bass) + c["surf"]*light[:, None]
    rgb[depth < 0] = 0
    rgb += c["foam"]*foam[:, None]*(0.76 + 0.22*f.audio.treble + 0.5*f.pad["whitecap"].held)
    rgb[depth < -3*width] = 0
    np.clip(rgb, 0, 1, out=rgb)
    f.light("surge", c["surf"], 0.2 + 0.8*bass)
