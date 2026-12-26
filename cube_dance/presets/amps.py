"""Rock, indie, blues and punk. The twelve edges are guitar strings, plucked by the chords.

A plucked edge shakes in hard blocks that shrink towards its middle as the note dies. Kicks light
the bottom corners like valves warming up, and snares crack the top ones. Verses pluck one string at
a time, then four go together as power chords, then feedback howls round the frame.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, flavour

API = 1
SWATCHES = {"valve": "#ff5a08", "amber": "#ffae20", "blood": "#ff0c20", "blue": "#2050ff", "white": "#fff0dc"}
KNOBS = {"ring": Knob(1.6, 0.4, 4.0), "drums": Knob(1.0, 0, 1.4), "valves": Knob(0.35, 0, 1)}
PADS = {"next": Pad("fire", "blue"), "chord": Pad("fire", "amber"), "howl": Pad("hold", "white"), "mute": Pad("hold", "blood")}
LOOKS = (("amber", "blood"), ("blue", "amber"), ("blood", "white"), ("valve", "blue"))


def setup(cube):
    at = Place(cube)
    axis = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    along = np.stack((at.x, at.y, at.z), 1)[np.arange(cube.n), axis]
    group = np.array([axis[at.edge == e][0] for e in range(12)])
    return {"score": Score(), "hero": Hero("stab", 180, 1800), "at": at, "along": along / 2 + 0.5, "group": group,
            "amp": np.zeros(12), "mode": np.full(12, 2.0), "next": 0, "scene": 0, "last": None, "howl": 0.0, "shake": 0.0, "rang": 9.0, "snare": 0.0}


def render(f, rgb):
    st, k, at, h = f.state, f.knob, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if s.scene != st["last"] or f.pad["next"].pressed:
        st["last"], st["scene"] = s.scene, st["scene"] + 1
    scene = (st["scene"] - 1) % 3
    one, two = (f.colour[n] for n in LOOKS[(flavour(f, 4) + st["scene"] // 3) % 4])
    alive = min(1.0, 3 * f.energy)
    amp = st["amp"]

    amp *= np.exp(-beats / (k["ring"] * (0.15 if f.pad["mute"].held else 1)))
    st["rang"] += beats
    if h.note and st["rang"] > (1.8 if scene == 1 else 0.9) or f.pad["chord"].pressed:  # let each one ring
        st["rang"] = 0.0
        st["next"] += 1
        i = st["next"] * 5 % 12
        hit = st["group"] == st["group"][i] if scene == 1 or f.pad["chord"].pressed else np.arange(12) == i
        amp[hit] = 1.0
        st["mode"][hit] = 1 + round(4 * h.pitch)
    if s.drop:
        amp[:] = 1.0
        st["mode"][:] = 1

    # In a quiet part the last string keeps humming with whatever is playing
    last = st["next"] * 5 % 12
    amp[last] = max(amp[last], 0.25 + 0.35 * h.level)

    # Each string: blocks between the still points, trembling, cut off hard where the note has died away
    st["shake"] += beats * 9 * (not f.freeze)
    loud = amp[at.edge]
    wave = np.abs(np.sin(np.pi * st["mode"][at.edge] * st["along"] + 0.10 * loud * np.sin(st["shake"] + at.edge)))
    on = wave > 1.02 - 0.75 * loud
    hot = np.clip(loud * 1.6 - 0.6, 0, 1)[:, None]
    rgb += (on * (loud > 0.06))[:, None] * (one + (f.colour["white"] - one) * hot) * np.sqrt(loud)[:, None] * alive

    if scene == 2 or f.pad["howl"].held:  # feedback: two runners that speed up with the noise
        st["howl"] += beats * (0.8 + 2.5 * h.level) * (-1 if f.reverse else 1) * (not f.freeze)
        for j, way in enumerate((1, -1)):
            gone = (at.edge + st["along"] - way * st["howl"] - 6 * j) % 12
            tail = gone if way < 0 else 12 - gone
            rgb[tail < 0.9] = (two if j else f.colour["white"]) * alive
            rgb[(tail >= 0.9) & (tail < 1.8)] += two * 0.3 * alive

    if ear.snap and st["snare"] < 0.35:
        st["snare"] = 1.0
    st["snare"] *= np.exp(-beats / 0.6)
    low, high = at.corner & (at.y < 0), at.corner & (at.y > 0)
    rgb[low] += f.colour["valve"] * (k["valves"] * (0.25 + 0.5 * ear.rumble) + k["drums"] * 0.9 * ear.thump) * alive
    rgb[high] += two * k["drums"] * st["snare"] * (0.25 + 0.75 * ear.drive)
    rgb *= s.light
