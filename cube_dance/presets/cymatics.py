"""Standing waves driven by the strongest band, or lock a register with a pad."""

import numpy as np
from cube_dance.program import Knob, Pad

API = 1
SWATCHES = {"auto": "#29c9ff", "low": "#c18aff", "mid": "#ff8c43", "high": "#7cffca"}
PADS = {key: Pad("choose", key) for key in SWATCHES}
KNOBS = {
    "nodes": Knob(3.0, 0.5, 8.0),
    "contrast": Knob(0.25, 0.0, 0.8),
    "resonance": Knob(1.0, 0.3, 3.0),
    "level": Knob(0.8, 0.0, 1.6),
}


def setup(cube):
    return (cube.xyz01 * 2 - 1) * np.pi


def render(f, rgb):
    band = next((k for k, p in f.pad.items() if p.active), "auto")
    buckets = f.audio.buckets_l
    peak = (
        np.argmax(buckets) / max(1, len(buckets) - 1)
        if buckets is not None and len(buckets)
        else f.audio.mid
    )
    pitch = {"auto": peak, "low": 0.12, "mid": 0.5, "high": 0.92}[band]
    field = np.cos(f.state * (1 + f.knob["nodes"] * pitch) / f.size).prod(axis=1)
    shape = np.clip(abs(field) - f.knob["contrast"], 0, 1) ** f.knob["resonance"]
    rgb[:] = shape[:, None] * f.colour[band] * (0.5 + 0.6 * f.energy) * f.knob["level"]
    f.light(band, f.colour[band], 0.5 + 0.5 * f.audio.level)
