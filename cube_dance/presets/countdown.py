"""Audio-clock countdown. START drains the cube. BURST jumps to the bells."""

import math
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.patterns import hsv_to_rgb

API = 1
SWATCHES = {"cool": "#22baff", "hot": "#ff5c12", "bells": "#ffe7af", "idle": "#ff9346"}
PADS = {
    "START": Pad("fire", "cool"),
    "BURST": Pad("fire", "bells"),
    "flare": Pad("hold", "hot"),
    "cancel": Pad("fire", "idle"),
}
KNOBS = {
    "seconds": Knob(10, 1, 30),
    "burst": Knob(4.5, 1, 9),
    "tick": Knob(0.45),
    "idle": Knob(0.05, 0, 0.3),
}


def setup(cube):
    radius = np.linalg.norm(cube.xyz, axis=1)
    return dict(
        height=cube.xyz01[:, 1],
        radius=radius / radius.max(),
        stars=cube.rng.random(cube.n).astype(np.float32),
        end=None,
    )


def render(f, rgb):
    s, k, c = f.state, f.knob, f.colour
    if f.discontinuity and s["end"] is not None and f.t < s["start"]:
        s["end"] = None
    for key, event, _ in f.events:
        if event != "press":
            continue
        if key == "cancel":
            s["end"] = None
        elif key in ("START", "BURST"):
            s["start"] = f.t
            s["duration"] = round(k["seconds"]) if key == "START" else 0
            s["end"] = f.t + s["duration"]
    rgb[:] = c["idle"] * k["idle"]
    rgb[f.cube.corners] += c["idle"] * f.audio.bass * 0.18
    if f.pad["flare"].held:
        rgb += s["height"][:, None] * c["hot"]
    if s["end"] is None:
        return
    age = f.t - s["end"]
    if age < 0:
        remaining = math.ceil(-age)
        frac = remaining / s["duration"]
        heat = (s["duration"] - remaining) / max(1, s["duration"] - 1)
        glow = c["cool"] * (1 - heat) + c["hot"] * heat
        tick = math.exp(-((f.t - s["start"]) % 1) / 0.16)
        rgb += (s["height"] < frac)[:, None] * glow * (0.42 + 0.5 * heat)
        rgb += np.exp(-(((s["height"] - frac) / 0.05) ** 2))[:, None] * c["bells"]
        rgb += tick * k["tick"] * (0.6 + heat)
        f.light("START", glow, 0.5 + 0.5 * tick)
    elif age < k["burst"]:
        p = age / k["burst"]
        decay = math.exp(-age / 1.8)
        rgb += max(0.0, 1 - age / 0.22) * 2.0
        ring = np.clip(1 - abs(s["radius"] - p * 1.12) / 0.13, 0, 1)
        rgb += ring[:, None] * c["bells"] * 1.4 * (1 - p)
        hue = (0.09 + s["height"] * 0.5 + age * 0.3) % 1
        rgb += hsv_to_rgb(
            hue, 1.0, np.full(f.cube.n, decay * (0.5 + 0.5 * math.sin(age * 8)), np.float32)
        )
        stars = s["stars"]
        rgb[f.cube.corners] += hsv_to_rgb(stars[f.cube.corners], 1.0, decay * stars[f.cube.corners])
        rgb[f.cube.edges & (f.cube.rng.random(f.cube.n) > 0.86)] += c["bells"] * decay
        f.light("BURST", c["bells"], 1 - p)
    else:
        s["end"] = None
