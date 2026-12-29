import numpy as np
from cube_dance.program import Knob, Pad

API = 1
SWATCHES = {"ripple": "#ffc800", "hat": "#ff1010", "laser": "#20c8ff"}
KNOBS = {
    "speed": Knob(0.7, 0.2, 2.0),
    "beat": Knob(0.25, 0.05, 0.9),
    "lines": Knob(3, 1, 8),
    "fade": Knob(0.5, 0.1, 1.5),
}
PADS = {
    "burst": Pad("fire", "ripple"),
    "storm": Pad("hold", "hat"),
    "laser": Pad("hold", "laser"),
    "inward": Pad("toggle", "ripple"),
}

CORNERS = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float)


def setup(cube):
    p = np.asarray(cube.xyz01)
    d = np.sqrt(((p[:, None, :] - CORNERS[None]) ** 2).sum(2)).min(1)
    angle = np.arctan2(p[:, 2] - 0.5, p[:, 0] - 0.5)
    return {"d": d, "angle": angle, "spin": 0.0, "laser": 0.0, "storm_t": -9.0, "strips": list(cube.runs), "bass": 0.0, "treble": 0.0,
            "kick_t": -9.0, "hits": [], "hat_t": -9.0, "reds": []}


def render(f, rgb):
    s, t, dt = f.state, float(f.t), min(float(f.dt), 0.1)
    bass, treble = float(f.audio.bass), float(f.audio.treble)
    if f.discontinuity:
        s.update(bass=bass, treble=treble, kick_t=-9.0, hits=[], hat_t=-9.0, storm_t=-9.0, reds=[])

    # heavy beat: launch a ripple from every corner
    kick = any(e.kind == "kick" for e in (f.audio.events or ()))
    rise = bass > s["bass"] * 1.08 + 0.01
    if bass > f.knob["beat"] and (kick or rise) and t - s["kick_t"] > 0.25:
        s["hits"].append((t, 0.08))
        s["kick_t"] = t
    # burst pad: a fat ripple on demand
    if f.pad["burst"].pressed:
        s["hits"].append((t, 0.35))
    s["bass"] += (bass - s["bass"]) * min(1.0, dt * 4)
    s["hits"] = [h for h in s["hits"] if t - h[0] < 6.0][-8:]

    # hi hat: each small rise in treble starts a few random strips, one after another
    if treble > s["treble"] * 1.12 + 0.01 and t - s["hat_t"] > 0.09:
        count = int(round(f.knob["lines"]))
        picks = f.cube.rng.choice(len(s["strips"]), count, replace=False)
        s["reds"] += [(t + k * 0.04, int(i)) for k, i in enumerate(picks)]
        s["hat_t"] = t
    # storm pad: red strips pour in while held
    if f.pad["storm"].held and t - s["storm_t"] > 0.05:
        picks = f.cube.rng.choice(len(s["strips"]), 3, replace=False)
        s["reds"] += [(t + k * 0.015, int(i)) for k, i in enumerate(picks)]
        s["storm_t"] = t
    s["treble"] += (treble - s["treble"]) * min(1.0, dt * 16)

    # inward pad: ripples travel back into the corners
    d = s["d"].max() - s["d"] if f.pad["inward"].active else s["d"]
    level = np.zeros(len(d))  # black until a beat lands
    for born, tail in s["hits"]:
        r = (t - born) * f.knob["speed"]
        # crisp front edge with a short tail behind it
        gap = r - d
        wave = np.where(gap < 0, np.exp(-(gap / 0.05) ** 2), np.exp(-np.maximum(gap, 0) / tail))
        level = np.maximum(level, wave * np.clip(1.25 - r * 1.2, 0, 1))
    rgb[:] = (np.clip(level, 0, 1) ** 1.5)[:, None] * f.colour["ripple"]

    # red strips cover the yellow, then fade to black
    fade = f.knob["fade"]
    s["reds"] = [x for x in s["reds"] if t - x[0] < fade][-80:]
    red = np.asarray(f.colour["hat"])
    for born, k in s["reds"]:
        age = t - born
        if age >= 0:
            a = min(1.0, age / 0.03 + 0.3) * (1 - age / fade)
            i = s["strips"][k]
            rgb[i] = rgb[i] * (1 - a) + red * a

    # laser pad: two thin beams spin around the cube, easing in and out
    s["spin"] += dt * 2.5 * f.knob["speed"] / 0.7
    s["laser"] += (float(f.pad["laser"].held) - s["laser"]) * min(1.0, dt * 10)
    if s["laser"] > 0.01:
        off = np.mod(s["angle"] - s["spin"] + np.pi / 2, np.pi) - np.pi / 2
        beam = (np.exp(-(off / 0.09) ** 2) * s["laser"])[:, None]
        rgb[:] = rgb * (1 - beam) + np.asarray(f.colour["laser"]) * beam
