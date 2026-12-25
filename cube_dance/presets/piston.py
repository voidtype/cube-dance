"""Techno. One machine, one colour. Every kick switches a different part of the frame on.

The parts fire in a fixed order that changes every four bars. Between hits the cube is
nearly black. In a breakdown only a thin red line is left, scanning, and before the drop
the line splits and speeds up.
"""

import numpy as np

from cube_dance.listen import Listener
from cube_dance.program import Knob, Pad

API = 1
SWATCHES = {"steel": "#dfe9ff", "alarm": "#ff1408", "shade": "#2a3c66"}
KNOBS = {
    "hold": Knob(0.20, 0.05, 0.6),  # seconds each part stays lit
    "scan": Knob(0.75, 0, 1.2),
    "ticks": Knob(0.6, 0, 1),
    "power": Knob(0.95, 0.2, 1.2),
}
PADS = {"next": Pad("fire", "steel"), "all on": Pad("hold", "steel"), "alarm": Pad("hold", "alarm"),
        "cut": Pad("hold", "shade")}


def setup(cube):
    x, y, z = cube.xyz.T
    near = 1.0  # everything within reach of a face belongs to it
    faces = {"left": x < -near, "right": x > near, "back": z < -near, "front": z > near,
             "floor": y < -near, "roof": y > near}
    one, two = cube.posts & (x * z > 0), cube.posts & (x * z < 0)
    part = {**faces, "one": one, "two": two, "corners": cube.corners, "posts": cube.posts,
            "deep": cube.rails & (np.abs(x) > near), "wide": cube.rails & (np.abs(z) > near)}
    orders = (("floor", "posts", "roof", "posts"), ("left", "right", "left", "right"),
              ("one", "two", "one", "corners"), ("front", "deep", "back", "deep"),
              ("floor", "roof", "wide", "corners"), ("left", "front", "right", "back"))
    return {"ear": Listener(gap=0.25), "part": part, "orders": orders, "order": 0, "from": 0,
            "glow": np.zeros(cube.n, np.float32), "scan": 0.0, "y": y / 1.35, "x": x / 1.35,
            "tick": 0.0, "corner": 0, "phrase": None}


def render(f, rgb):
    s, k, c = f.state, f.knob, f.colour
    ear, cube = s["ear"].hear(f), f.cube
    if f.discontinuity:
        s["glow"][:] = 0
        s["from"] = ear.beats

    # A new pattern with each new phrase, or every sixteen beats without a deck
    phrase = f.track.phrase.time if f.track and f.track.phrase else None
    if phrase != s["phrase"] or ear.beats - s["from"] >= 16:
        s["order"] += 1
        s["from"], s["phrase"] = ear.beats, phrase

    if not f.freeze:
        s["glow"] *= np.exp(-f.dt / (k["hold"] * f.size))
    if ear.beat and ear.drive > 0.25 or f.pad["next"].pressed:
        order = s["orders"][s["order"] % len(s["orders"])]
        beat = (ear.beats - 1 - s["from"]) * (-1 if f.reverse else 1)
        mask = s["part"][order[beat % 4]]
        s["glow"][mask] = 0.45 + 0.55 * max(ear.drive, f.pad["next"].pressed)
    lit = s["glow"] + ear.burst**2
    if f.pad["all on"].held:
        lit = np.ones_like(lit)
    rgb += lit[:, None] * c["steel"] * k["power"]
    alive = min(1.0, 3 * f.energy)
    rgb += c["shade"] * (0.05 + 0.10 * ear.rumble * alive)

    # The scanner: a thin red sheet, more of them and quicker as the drop gets closer
    s["scan"] += f.dt * (0.10 + 0.05 * ear.drive + 0.9 * ear.lift**2) * (-1 if f.reverse else 1)
    sheets = 1 + int(3 * ear.lift)
    where = np.mod(0.5 + 0.5 * s["y"] + 0.12 * s["x"] - s["scan"], 1 / sheets) * sheets
    line = np.exp(-np.square((np.abs(where - 0.5)) / (0.035 * sheets)))
    quiet = 1 - 0.75 * ear.drive
    level = k["scan"] * quiet * alive * (0.45 + 0.75 * ear.voice + 0.5 * ear.lift)
    rgb += line[:, None] * c["alarm"] * level
    if f.pad["alarm"].held:
        rgb += c["alarm"] * (0.25 + 0.6 * ear.thump)

    # Hats: one corner at a time ticks over
    if ear.snap:
        s["corner"], s["tick"] = (s["corner"] + 3) % 8, 1.0
    s["tick"] *= np.exp(-f.dt / 0.06)
    rgb[cube.corner[s["corner"]]] += c["steel"] * (k["ticks"] * s["tick"] * (0.35 + 0.65 * ear.drive))
    if f.pad["cut"].held:
        rgb *= 0.03
    f.light("next", c["steel"], 0.15 + 0.85 * ear.thump)
