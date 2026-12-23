"""A light follows connected edges, carrying its tail through each corner."""

import numpy as np
from cube_dance.program import Knob, Pad

API = 1
SWATCHES = {"head": "#8affb0", "tail": "#00e956", "twin": "#ff56ac", "ice": "#79cbff"}
KNOBS = {
    "speed": Knob(1.3, 0.1, 6),
    "trail": Knob(0.7, 0.05, 2.5),
    "width": Knob(0.12, 0.04, 0.4),
    "drive": Knob(0.8),
}
PADS = {
    "turn": Pad("fire", "head"),
    "boost": Pad("hold", "tail"),
    "twin": Pad("toggle", "twin"),
    "freeze": Pad("hold", "ice"),
}


def setup(cube):
    return dict(a=0, b=1, phase=0.0, tail=np.zeros(cube.n, np.float32))


def render(f, rgb):
    s, c, k = f.state, f.cube, f.knob
    if f.pad["turn"].pressed or f.reverse != s.get("reverse", False):
        s["a"], s["b"] = s["b"], s["a"]
        s["phase"] = 1 - s["phase"]
    s["reverse"] = f.reverse
    if not f.pad["freeze"].held:
        speed = k["speed"] * (0.4 + k["drive"] * (f.energy + f.audio.bass))
        if f.pad["boost"].held:
            speed *= 3
        s["phase"] += speed * f.dt / (c.corner_xyz[7, 0] * 2)
        while s["phase"] >= 1:
            s["phase"] -= 1
            # Adjacent corners differ in one coordinate. Avoid doubling back.
            turns = [s["b"] ^ bit for bit in (1, 2, 4) if s["b"] ^ bit != s["a"]]
            s["a"], s["b"] = s["b"], turns[int(c.rng.integers(2))]
        s["tail"] *= np.exp(-f.dt / k["trail"])
    # A route only touches the LEDs on this edge and its two corner boxes.
    width = k["width"] * f.size / (2 * c.corner_xyz[7, 0])

    def spot(a, b):
        idx, progress = c.route(a, b)
        return idx, np.exp(-(((progress - s["phase"]) / width) ** 2))

    indices, hot = spot(s["a"], s["b"])
    s["tail"][indices] = np.maximum(s["tail"][indices], hot)
    rgb[:] = s["tail"][:, None] * f.colour["tail"]
    rgb[indices] += hot[:, None] * f.colour["head"]
    if f.pad["twin"].active:
        twin, intensity = spot(7 - s["a"], 7 - s["b"])
        rgb[twin] += intensity[:, None] * f.colour["twin"]
    if f.pad["freeze"].held:
        rgb[indices] += hot[:, None] * f.colour["ice"]
    f.light("turn", f.colour["head"], 0.2 + 0.8 * s["phase"])
