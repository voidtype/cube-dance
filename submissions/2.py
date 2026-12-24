import numpy as np
from cube_dance.program import Knob, Pad

API = 1
SWATCHES = {"pink": "#ff1493", "blue": "#1e6bff"}
KNOBS = {"trigger": Knob(0.5, 0.05, 1), "glow": Knob(0.12, 0, 0.5),
         "notes": Knob(0.04, 0.01, 0.4), "dot_count": Knob(45, 5, 100), "dot_size": Knob(0.05, 0.02, 0.15)}
PADS = {"strobe": Pad("hold", "pink"), "dots": Pad("hold", "blue")}

STROBE_HZ = 20.0
BURST_SECONDS = 1.0
state = {"start": -100.0, "armed": True}
notes = {"dots": None, "avg": 0.0, "t": 0.0, "last": -100.0}
rng = np.random.default_rng(7)


def blue_dots(f):
    """Dots pop when the mids jump (piano, keys, plucks), then fade."""
    xyz = f.cube.xyz01
    if notes["dots"] is None or len(notes["dots"]) != len(xyz) or f.t < notes["t"]:
        notes.update(dots=np.zeros(len(xyz)), avg=0.0, last=-100.0)
    dt = min(max(f.t - notes["t"], 0.0), 0.1)
    notes["t"] = f.t
    notes["dots"] *= np.exp(-dt / 0.7)

    mid = f.audio.mid
    jump = mid - notes["avg"] > f.knob["notes"]
    notes["avg"] += (mid - notes["avg"]) * (1.0 - np.exp(-dt / 0.25))
    if (jump or f.pad["dots"].held) and f.t - notes["last"] > 0.12:
        notes["last"] = f.t
        centres = xyz[rng.integers(0, len(xyz), int(f.knob["dot_count"]))]
        gap = np.linalg.norm(xyz[:, None] - centres[None], axis=2).min(axis=1)
        notes["dots"] = np.maximum(notes["dots"], np.clip(1.5 - gap / f.knob["dot_size"], 0, 1))
    return notes["dots"][:, None]


def render(f, rgb):
    pink = f.colour["pink"]
    level = f.knob["trigger"]
    high = f.audio.treble

    # Clock restarted: forget the old burst.
    if f.t < state["start"]:
        state["start"] = -100.0
        state["armed"] = True

    hit = high >= level or f.pad["strobe"].held
    if hit and state["armed"] and f.t - state["start"] >= BURST_SECONDS:
        state["start"] = f.t
        state["armed"] = False
    elif not hit and high < level * 0.8:
        state["armed"] = True

    dots = blue_dots(f)
    age = f.t - state["start"]
    if age < BURST_SECONDS:
        # Half of each cycle on, half off.
        rgb[:] = pink if (age * STROBE_HZ) % 1.0 < 0.5 else 0.0
    else:
        # Quiet drifting pink between bursts.
        wave = 0.5 + 0.5 * np.sin(6.0 * f.cube.xyz01[:, 1] - 1.5 * f.t)
        rgb[:] = pink * (f.knob["glow"] * wave)[:, None]
        rgb[:] = rgb * (1.0 - dots) + f.colour["blue"] * dots
