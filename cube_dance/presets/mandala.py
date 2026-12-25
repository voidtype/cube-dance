"""Psytrance. A kaleidoscope folded eight ways, rolling forward with the bassline.

Every kick pushes the pattern on a step, so it never drifts off the music. Builds wind it
tighter. Breakdowns let it open into one slow breathing ring.
"""

import numpy as np

from cube_dance.listen import Listener
from cube_dance.program import Knob, Pad

API = 1
SWATCHES = {"acid": "#7dff00", "ultra": "#7a00ff", "saffron": "#ff7a00", "lagoon": "#00ffc8"}
KNOBS = {
    "roll": Knob(1.0, 0.2, 2.5),
    "petals": Knob(5, 2, 11),
    "contrast": Knob(1.9, 1, 6),
    "glow": Knob(0.95, 0.2, 1.2),
}
PADS = {"bloom": Pad("fire", "lagoon"), "twist": Pad("hold", "ultra"), "melt": Pad("hold", "acid"),
        "invert": Pad("toggle", "saffron")}


def setup(cube):
    fold = np.sort(np.abs(cube.xyz / 1.35), axis=1)  # the same in all 48 mirror images
    p = cube.xyz / 1.35
    return {
        "ear": Listener(), "roll": 0.0, "push": 0.0, "tint": 0.0, "bloom": 0.0, "wind": 0.0, "breath": 0.0,
        "a": fold[:, 0], "b": fold[:, 1], "r": np.linalg.norm(p, axis=1),
        "spin": np.arctan2(p[:, 2], p[:, 0]), "y": p[:, 1],
        "corner": np.linalg.norm(fold - 1, axis=1),
    }


def render(f, rgb):
    s, k, c = f.state, f.knob, f.colour
    ear = s["ear"].hear(f)
    way = 0 if f.freeze else -1 if f.reverse else 1
    if ear.beat or f.pad["bloom"].pressed:
        s["push"] += 0.9 * (0.3 + 0.7 * ear.drive)
    step = s["push"] * (1 - np.exp(-f.dt / 0.07))
    s["push"] -= step
    s["roll"] += way * k["roll"] * (step + f.dt * (0.5 + 2.2 * ear.rumble + 5 * ear.lift**2))
    s["tint"] += way * f.dt * (0.05 + 0.10 * ear.drive + 0.5 * ear.lift**2)
    s["wind"] += (ear.lift - s["wind"]) * (1 - np.exp(-f.dt / 0.4))
    s["breath"] += f.dt
    roll, petals = s["roll"], k["petals"] / f.size * (1 + 1.1 * s["wind"])

    twist = (2.0 * f.pad["twist"].held + 0.6 * ear.voice) * np.sin(4 * s["spin"] + 2 * s["y"] + roll * 0.3)
    melt = f.pad["melt"].held * 1.5 * np.sin(6 * s["a"] + 1.3 * s["breath"])
    # Rings from the corners cross petals that open along the edges
    rings = np.sin(petals * 2.4 * s["corner"] - 2 * roll + twist)
    leaves = np.sin(petals * 3.1 * (s["a"] + 0.5 * s["b"]) + roll + melt)
    field = 0.5 + 0.25 * (rings + leaves) + 0.12 * np.sin(5 * rings * leaves + roll)
    if f.pad["invert"].active:
        field = 1 - field
    light = np.clip(field, 0, 1) ** k["contrast"]

    # Four colours in a loop, followed around by the pattern itself
    wheel = np.stack([c["ultra"], c["lagoon"], c["acid"], c["saffron"]])
    at = np.mod(s["tint"] * 4 + 1.6 * rings * 0.5 + 1.2 * s["corner"], 4)
    lower = at.astype(int) % 4
    mix = at - np.floor(at)
    mix = (mix * mix * (3 - 2 * mix))[:, None]
    colour = wheel[lower] * (1 - mix) + wheel[(lower + 1) % 4] * mix
    pulse = 0.40 + 0.35 * ear.rumble + 0.35 * ear.thump
    full = ear.drive + (1 - ear.drive) * s["wind"] * 0.8
    alive = min(1.0, 3 * f.energy)
    rgb += colour * (light * (k["glow"] * full * pulse * 2.1 * alive))[:, None]

    # The breakdown: one ring breathing in and out over a faint pattern
    ring = 1.05 + 0.35 * np.sin(s["breath"] * 0.8)
    breath = np.exp(-np.square((s["r"] - ring) / 0.16))
    rest = (1 - full) * (0.10 + 0.55 * ear.voice + 0.20 * alive)
    rgb += (breath[:, None] * c["saffron"] + (0.35 * light)[:, None] * c["ultra"]) * rest

    if ear.drop or f.pad["bloom"].pressed:
        s["bloom"] = 1.0
    s["bloom"] *= np.exp(-f.dt / 0.7)
    if s["bloom"] > 0.02:  # opens from every corner to the middle of each edge
        front = 1.5 * (1 - s["bloom"])
        rgb += np.exp(-np.square((s["corner"] - front) / 0.16))[:, None] * c["lagoon"] * s["bloom"]
    f.light("bloom", c["lagoon"], 0.2 + 0.8 * ear.thump)
