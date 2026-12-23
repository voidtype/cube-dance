"""Kicks send a wave across the frame. Each pad launches from a different post."""

import numpy as np
from cube_dance.program import Knob, Pad

API = 1
SWATCHES = {"back L": "#586aff", "front L": "#00ffd5", "front R": "#fa7182", "back R": "#ffc252"}
PADS = {key: Pad("fire", key) for key in SWATCHES}
KNOBS = {
    "speed": Knob(1.5, 0.25, 5),
    "spread": Knob(0.45, 0.07, 1),
    "energy": Knob(0.7),
    "level": Knob(0.9),
}


def setup(cube):
    xyz = cube.xyz / cube.corner_xyz[7, 0]
    distances = [np.linalg.norm(xyz - np.sign(c), axis=1) for c in cube.corner_xyz]
    return {"d": distances, "waves": [], "next": 0.0}


def render(f, rgb):
    s, k = f.state, f.knob
    if f.discontinuity:
        s["waves"].clear()
        s["next"] = f.t
    for label, event, strength in f.events:
        if event == "press":
            post = list(PADS).index(label)
            s["waves"].append((f.t, post, strength))
            s["next"] = f.t + 1.5
    if f.t >= s["next"] or any(e.kind == "kick" for e in f.audio.events or ()):
        s["waves"].append((f.t, int(f.cube.rng.integers(4)), 0.65 + f.energy * 0.35))
        s["next"] = f.t + 2.6 / k["speed"]
    s["waves"] = s["waves"][-6:]
    for start, post, strength in s["waves"]:
        front = (f.t - start) * k["speed"] * (0.8 + k["energy"] * f.energy)
        if front > 4.5:
            continue
        corner = (0, 1, 5, 4)[post] + (2 if f.reverse else 0)
        wave = np.exp(-(((s["d"][corner] - front) / (k["spread"] * f.size)) ** 2))
        name = list(PADS)[post]
        rgb += wave[:, None] * f.colour[name] * (strength * k["level"])
        f.light(name, f.colour[name], max(0.23, 1 - front / 4))
