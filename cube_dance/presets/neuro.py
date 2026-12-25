"""Drum & bass. Kicks launch razors that race the frame, snares crack the corners white.

A dark red reese crawls along the floor of the cube. In a breakdown the cube goes cold and
the razors only climb, faster and faster, until the drop throws them all at once.
"""

import numpy as np

from cube_dance.listen import Listener
from cube_dance.program import Knob, Pad

API = 1
SWATCHES = {"blood": "#ff1420", "ember": "#ff5a00", "ice": "#d8f2ff", "cold": "#1c46ff"}
KNOBS = {
    "razors": Knob(2, 1, 4),
    "speed": Knob(3.6, 1.5, 7),  # edges a second
    "reese": Knob(0.8, 0, 1.5),
    "crack": Knob(0.9, 0, 1.2),
}
PADS = {"razor": Pad("fire", "ember"), "crack": Pad("fire", "ice"), "swarm": Pad("hold", "blood"),
        "freeze": Pad("hold", "cold")}
STEPS = (4, 2, 1)  # corners one edge apart differ by one of these


def setup(cube):
    x, y, z = cube.xyz01.T
    return {
        "ear": Listener(), "razors": [], "phase": 0.0, "cracked": (0, 7), "owed": 0.0,
        "y": y, "grain": 23 * x + 31 * z, "coarse": 7 * z - 9 * x + 5 * y,
        "routes": {(a, a ^ d): cube.route(a, a ^ d) for a in range(8) for d in STEPS},
        "reach": np.linalg.norm(cube.xyz - (0, -1.3, 0), axis=1),
    }


def launch(f, up=False, ice=False):
    s, rng = f.state, f.cube.rng
    at = int(rng.choice((0, 1, 4, 5)))
    path = [at]
    for i in range(3):
        step = 2 if up and i == 0 else int(rng.choice([d for d in STEPS if at ^ d != path[-1] and at ^ d not in path]))
        at ^= step
        path.append(at)
    s["razors"].append([0.0, path, ice])
    del s["razors"][:-18]


def render(f, rgb):
    s, k, c = f.state, f.knob, f.colour
    ear = s["ear"].hear(f)
    if f.discontinuity:
        s["razors"].clear()
    calm = 1 - ear.drive

    if f.pad["razor"].pressed or (ear.kick and ear.drive > 0.3):
        for _ in range(round(k["razors"])):
            launch(f)
    if ear.drop:
        for i in range(8):
            launch(f, ice=i % 2 == 0)
    # Climbing razors in the quiet parts, up to ten a second just before the drop
    s["owed"] += f.dt * (10 * f.pad["swarm"].held + (ear.voice > 0.05) * calm * (1.2 + 9 * ear.lift**2))
    while s["owed"] >= 1:
        s["owed"] -= 1
        launch(f, up=True, ice=ear.drive < 0.3)

    # The reese: two slow waves beating against each other, torn up by the bass
    s["phase"] += f.dt * (1.5 + 9 * ear.rumble) * (-1 if f.reverse else 1)
    growl = np.sin(s["grain"] + 3 * s["phase"]) * np.sin(s["coarse"] - 1.7 * s["phase"])
    height = 0.12 + 0.55 * ear.rumble
    floor = np.clip((height - s["y"]) * 5, 0, 1) * (0.35 + 0.65 * np.square(growl))
    body = c["blood"] + (c["cold"] - c["blood"]) * (calm * 0.85)
    rgb += floor[:, None] * body * (k["reese"] * (0.15 + 0.85 * ear.rumble))

    speed = k["speed"] * (0.55 + 0.45 * ear.drive + 0.9 * ear.lift) * (1 - f.freeze) * (1 - f.pad["freeze"].held)
    alive = []
    for razor in s["razors"]:
        razor[0] += f.dt * speed
        head, path, ice = razor
        tail = 0.55 * f.size
        for i, leg in enumerate(zip(path, path[1:])):
            if not i - 0.01 < head < i + 1 + tail:
                continue
            idx, along = s["routes"][leg]
            behind = head - i - along
            glow = np.where(behind >= 0, np.exp(-behind / (0.16 * f.size)), 0) * (behind < tail)
            tip = np.exp(-np.square(behind / 0.025))
            edge = c["ice"] if ice else c["ember"]
            rgb[idx] += (glow[:, None] * (c["cold"] if ice else c["blood"]) + tip[:, None] * edge) * 0.9
        if head < len(path) - 1 + tail:
            alive.append(razor)
    s["razors"] = alive

    if (ear.snap and ear.drive > 0.3) or f.pad["crack"].pressed:
        first = int(f.cube.rng.integers(8))
        s["cracked"] = (first, 7 - first)
        ear.crack = 1.0
    for i in s["cracked"]:
        rgb[f.cube.corner[i]] += c["ice"] * (k["crack"] * ear.crack * (0.25 + 0.75 * max(ear.drive, f.pad["crack"].active)))

    if ear.burst > 0.02:  # a shell thrown up from the ground
        front = 3.6 * (1 - ear.burst)
        rgb += np.exp(-np.square((s["reach"] - front) / 0.35))[:, None] * c["ice"] * ear.burst
    f.light("razor", c["ember"], 0.2 + 0.8 * ear.thump)
    f.light("crack", c["ice"], 0.2 + 0.8 * ear.crack)
