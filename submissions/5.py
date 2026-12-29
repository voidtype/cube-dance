import numpy as np
from cube_dance.program import Knob, Pad

API = 1

SWATCHES = {
    "rainbow": "#ff44cc",
    "white": "#ffffff",
}

KNOBS = {
    "speed": Knob(0.16, 0.03, 0.5),
    "glow": Knob(0.7, 0.1, 1.0),
    "beat": Knob(0.7, 0.0, 1.0),
    "lines": Knob(3, 1, 8),
}

PADS = {
    "burst": Pad("fire", "rainbow"),
    "storm": Pad("hold", "white"),
    "laser": Pad("hold", "rainbow"),
    "inward": Pad("toggle", "rainbow"),
}

CORNERS = np.array(
    [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)],
    dtype=float
)


def hsv_to_rgb(h):
    h = (np.asarray(h) % 1.0) * 6.0
    return np.column_stack((
        np.clip(np.abs(h - 3.0) - 1.0, 0, 1),
        np.clip(2.0 - np.abs(h - 2.0), 0, 1),
        np.clip(2.0 - np.abs(h - 4.0), 0, 1),
    ))


def setup(cube):
    xyz = np.asarray(cube.xyz01)

    d = np.sqrt(
        ((xyz[:, None, :] - CORNERS[None]) ** 2).sum(2)
    ).min(1)

    angle = np.arctan2(
        xyz[:, 2] - 0.5,
        xyz[:, 0] - 0.5
    )

    return {
        "d": d,
        "angle": angle,
        "hits": [],
        "strips": list(cube.runs),
        "reds": [],
        "bass": 0.0,
        "treble": 0.0,
        "kick_t": -9.0,
        "hat_t": -9.0,
        "storm_t": -9.0,
        "spin": 0.0,
        "laser": 0.0,
    }


def render(f, rgb):
    s = f.state
    t = float(f.t)
    dt = min(float(f.dt), 0.1)

    xyz = f.cube.xyz01
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]

    bass = float(np.clip(f.audio.bass, 0, 1))
    mid = float(np.clip(f.audio.mid, 0, 1))
    treble = float(np.clip(f.audio.treble, 0, 1))
    beat = float(f.audio.beat) % 1.0

    speed = f.knob["speed"]
    movement = bass * 0.65 + mid * 0.25 + treble * 0.10

    if f.discontinuity:
        s["bass"] = bass
        s["treble"] = treble
        s["hits"] = []
        s["reds"] = []

    # Smooth audio response.
    s["bass"] += (bass - s["bass"]) * min(1, dt * 4)
    s["treble"] += (treble - s["treble"]) * min(1, dt * 12)

    # Main rainbow movement across the entire cube.
    clock = t * speed

    beat_wave = 0.5 + 0.5 * np.cos(2 * np.pi * beat)
    bounce = movement * 0.7 + beat_wave * f.knob["beat"] * 0.3

    wave = (
        y * (1.0 + bounce * 1.2)
        + x * 0.35
        + z * 0.35
        + 0.12 * np.sin(x * 4.0 + clock)
        + 0.12 * np.sin(z * 4.0 - clock)
    )

    colours = hsv_to_rgb(wave - clock * 0.04)
    colours = 0.5 + (colours - 0.5) * 0.7

    rgb[:] = colours * f.knob["glow"] * 0.65

    # Bass waves travel through the cube.
    bass_wave = 0.5 + 0.5 * np.sin(
        (x * 5 + z * 5) - clock * 2 + movement * 3
    )

    rgb[:] += colours * (
        bass_wave[:, None] * s["bass"] * 0.28
    )

    # Mid-frequency bouncing ripples.
    mid_wave = 0.5 + 0.5 * np.sin(
        y * 12 - clock * 3 + mid * 4
    )

    rgb[:] += colours * (
        mid_wave[:, None] * mid * 0.16
    )

    # Treble shimmer.
    rgb[:] += s["treble"] * 0.035

    # Detect bass hits and create travelling corner ripples.
    kick = any(
        e.kind == "kick"
        for e in (f.audio.events or ())
    )

    rise = bass > s["bass"] * 1.08 + 0.01

    if (
        bass > 0.25
        and (kick or rise)
        and t - s["kick_t"] > 0.25
    ):
        s["hits"].append((t, 0.18))
        s["kick_t"] = t

    if f.pad["burst"].pressed:
        s["hits"].append((t, 0.4))

    s["hits"] = [
        h for h in s["hits"]
        if t - h[0] < 6
    ][-8:]

    # Corner ripples blend into the rainbow.
    d = s["d"].max() - s["d"] if f.pad["inward"].active else s["d"]

    ripple = np.zeros(len(d))

    for born, tail in s["hits"]:
        r = (t - born) * (0.7 + speed * 3)
        gap = r - d

        front = np.exp(-(gap / 0.09) ** 2)
        trail = np.exp(-np.maximum(gap, 0) / tail)

        strength = np.where(gap < 0, front, trail)
        strength *= np.clip(1.2 - r * 0.5, 0, 1)

        ripple = np.maximum(ripple, strength)

    ripple_colours = hsv_to_rgb(
        wave - clock * 0.04 + 0.12
    )

    rgb[:] += (
        ripple[:, None] * ripple_colours * 0.45
    )

    # Treble-triggered rainbow strips.
    if (
        treble > s["treble"] * 1.12 + 0.01
        and t - s["hat_t"] > 0.12
    ):
        count = min(
            int(round(f.knob["lines"])),
            len(s["strips"])
        )

        picks = f.cube.rng.choice(
            len(s["strips"]), count, replace=False
        )

        s["reds"] += [
            (t + k * 0.04, int(i), clock + k * 0.12)
            for k, i in enumerate(picks)
        ]

        s["hat_t"] = t

    # Held storm pad adds more moving strips.
    if f.pad["storm"].held and t - s["storm_t"] > 0.12:
        picks = f.cube.rng.choice(
            len(s["strips"]),
            min(3, len(s["strips"])),
            replace=False
        )

        s["reds"] += [
            (t + k * 0.04, int(i), clock + k * 0.15)
            for k, i in enumerate(picks)
        ]

        s["storm_t"] = t

    s["reds"] = [
        item for item in s["reds"]
        if t - item[0] < 1.0
    ][-80:]

    for born, k, hue in s["reds"]:
        age = t - born

        if age >= 0:
            alpha = max(0, 1 - age / 1.0)
            colour = hsv_to_rgb(np.array([hue]))[0]
            indices = s["strips"][k]

            rgb[indices] = (
                rgb[indices] * (1 - alpha * 0.7)
                + colour * alpha * 0.7
            )

    # Rotating rainbow laser.
    s["spin"] += dt * 1.2

    s["laser"] += (
        float(f.pad["laser"].held) - s["laser"]
    ) * min(1, dt * 3)

    if s["laser"] > 0.01:
        offset = (
            np.mod(
                s["angle"] - s["spin"] + np.pi / 2,
                np.pi
            ) - np.pi / 2
        )

        beam = np.exp(-(offset / 0.16) ** 2) * s["laser"]

        beam_colours = hsv_to_rgb(
            s["angle"] / (2 * np.pi) + clock * 0.1
        )

        rgb[:] = (
            rgb * (1 - beam[:, None] * 0.65)
            + beam_colours * beam[:, None] * 0.65
        )

    np.clip(rgb, 0.0, 1.0, out=rgb)