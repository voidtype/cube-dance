"""The shadow of an obelisk, wheeling over warm limestone. Sunlight falls through the cube as one
hard-sided patch, and a tapering, pointed stone shape is cut out of it in pure black.

In the intro there's only the low light on the floor and the blade ticking across it, a day to a
phrase: rose at dawn, short and pale at noon, long and amber at dusk. The sung notes strike gold hour
lines beside the blade. At the drop the sun jumps to the other side and the shadow swings right round
after it, overshoots and settles. Later scenes cast a second, blue shadow the other way, stand the sun
overhead, and rock the longest shadow like a pendulum. After the second drop the obelisk itself
is made of light and the square is dark.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Even If (Original Mix)", "artist": "Calibre", "bpm": 175.0, "seconds": 454}
SWATCHES = {"stone": "#ffb65c", "dawn": "#ff6a52", "dusk": "#ff8410", "gold": "#ffb000", "sun": "#fff3cf",
            "lapis": "#2447ff"}
KNOBS = {"light": Knob(1.0, 0.3, 1.4), "wheel": Knob(1.0, 0.0, 3.0)}
PADS = {"jump": Pad("fire", "sun"), "night": Pad("hold", "lapis")}
STEP = TAU / 64  # the blade goes round once in sixteen bars
HOURS = 5


def setup(cube):
    return {"hero": Hero("voice", 300, 900), "score": Score(), "at": Place(cube),
            "px": cube.xyz[:, 0].astype(np.float32), "pz": cube.xyz[:, 2].astype(np.float32),
            "y": ((cube.xyz[:, 1] / np.abs(cube.xyz[:, 1]).max() + 1) / 2).astype(np.float32),
            "xyz": cube.xyz.astype(np.float32),
            "sun": 0.6, "blade": 0.6, "speed": 0.0, "day": 0.1, "rock": 0.0, "flare": 0.0, "scene": 0,
            "tall": 0.12, "hours": np.zeros(HOURS), "side": np.zeros(HOURS), "turn": 0}


def cast(s, angle, half, top, high, wide=0.40):
    """The patch of sunlight thrown towards an angle, and the obelisk standing in it. Both 0 to 1."""
    c, d = np.cos(angle), np.sin(angle)
    ahead, aside = s["px"] * c + s["pz"] * d, np.abs(s["pz"] * c - s["px"] * d)
    y = s["y"]
    patch = np.clip((half - aside) / 0.03, 0, 1) * np.clip((ahead - 0.25) / 0.03, 0, 1)
    patch *= np.clip((top - y) / 0.015, 0, 1)
    up = y / max(high, 0.05)
    shape = wide * np.minimum(1 - 0.35 * up, 3.6 * (1 - up))  # sides that lean in, then a point
    stone = np.clip((shape - aside) / 0.03, 0, 1) * (ahead > 0.25)
    return patch, stone


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["hours"][:] = 0
        st["speed"], st["blade"] = 0.0, st["sun"]
    storm = float(s.storm)

    # The sun: a tick on every beat of the drop, a smooth crawl when there are none
    if s.drop or f.pad["jump"].pressed or (storm > 0.6 and s.scene != st["scene"] and s.since > 8):
        st["sun"] += np.pi
        st["flare"] = 1.0
    st["scene"] = s.scene
    if s.drive > 0.5:
        st["sun"] += STEP * ear.beat * f.knob["wheel"]
    else:
        st["sun"] += STEP * beats * f.knob["wheel"]
    st["flare"] *= np.exp(-beats / 3)
    st["day"] = (st["day"] + beats / 32) % 1.0
    st["rock"] = (st["rock"] + beats / 16) % 1.0
    # The shadow comes after it on a spring, in beats
    left = beats
    while left > 1e-6:
        q = min(left, 0.05)
        st["speed"] += ((st["sun"] - st["blade"]) * 1.3 - st["speed"] * 1.1) * q
        st["blade"] += st["speed"] * q
        left -= q

    noon = float(np.sin(np.pi * st["day"]))
    warm = c["dawn"] if st["day"] < 0.5 else c["dusk"]
    stone = warm + (c["stone"] - warm) * min(1.0, noon * 1.3)
    goal = 1.1 if storm > 0.6 else 0.12 + 0.30 * storm + 0.16 * (1 - noon)
    st["tall"] += (goal - st["tall"]) * (1 - np.exp(-beats / (0.3 if goal > st["tall"] else 4)))
    top, blade = st["tall"], st["blade"]
    power = (0.55 + 0.35 * storm + 0.10 * ear.thump * storm) * f.knob["light"] * (0.35 + 0.65 * min(1, f.energy * 3))

    night = f.pad["night"].active or (s.drops % 2 == 0 and s.drops > 0 and storm > 0.5)
    act = s.scene % 4 if storm > 0.6 else -1
    if act == 1:  # two suns, and two shadows that pass through each other
        a, x = cast(st, blade, 0.95, top, 1.25)
        b, w = cast(st, 0.8 - blade, 0.95, top, 1.25, 0.34 + 0.2 * night)
        if night:
            a, b = x, w
        else:
            a, b = a * (1 - x) * (1 - w), b * (1 - w) * (1 - x)
        rgb += (a * power)[:, None] * stone + (b * 0.9 * power)[:, None] * c["lapis"]
    elif act == 2:  # noon: a bright floor with a stub of shadow going round it twice as fast
        a, x = cast(st, 2 * blade, 9.0, 0.10, 0.6, 0.5)
        floor = np.clip((0.10 - st["y"]) / 0.015, 0, 1)
        rgb += ((x if night else floor * (1 - x)) * power)[:, None] * stone
        if night:
            rgb += (floor * (1 - x) * 0.25)[:, None] * c["lapis"]
    else:
        way, half, high, wide = blade, 1.40, 0.55 + 0.9 * (1 - noon) if storm > 0.6 else 1.0, 0.40 + 0.2 * night
        if act == 3:  # the lowest sun: the longest shadow rocks from side to side
            way = blade + 0.9 * np.sin(TAU * st["rock"])
            high, wide = 1.7, 0.62
        elif act < 0:
            half, high = 1.15, max(0.3, 1.6 * top)
        a, x = cast(st, way, half, top, high, wide)
        if night:
            rgb += (x * power)[:, None] * (0.7 * c["lapis"] + 0.35 * c["sun"])
            low, _ = cast(st, way, half, 0.05, high, wide)
            rgb += (low * (1 - x) * 0.45)[:, None] * c["dusk"]
        else:
            rgb += (a * (1 - x) * power)[:, None] * stone

    # The sun itself, sliding along the top rail across from its shadow
    dx, dz = -np.cos(st["sun"]), -np.sin(st["sun"])
    reach = 1.28 / max(abs(dx), abs(dz))
    gap = np.sqrt((st["px"] - dx * reach) ** 2 + (st["pz"] - dz * reach) ** 2 + (st["xyz"][:, 1] - 1.28) ** 2)
    size = 0.20 + 0.10 * storm + 0.45 * st["flare"]
    rgb += (np.clip((size - gap) / 0.06, 0, 1) * (0.6 + 0.4 * storm))[:, None] * c["sun"]
    rgb *= s.light

    # Each sung note strikes the next hour line, first one side of the blade and then the other
    st["hours"] *= np.exp(-beats / 1.6)
    if h.note:
        k = st["turn"] % HOURS
        st["hours"][k] = 1.0
        st["side"][k] = blade + (1 if st["turn"] % 2 else -1) * (0.55 + 0.9 * h.pitch)
        st["turn"] += 1
    for k in np.flatnonzero(st["hours"] > 0.04):
        a, b = np.cos(st["side"][k]), np.sin(st["side"][k])
        line = np.clip((0.13 - np.abs(st["pz"] * a - st["px"] * b)) / 0.03, 0, 1) * (st["px"] * a + st["pz"] * b > 0.2)
        glow = float(st["hours"][k]) * s.hero_light
        rgb *= 1 - (line * min(1.0, glow * 1.5))[:, None]
        rgb += (line * glow * 1.1)[:, None] * c["gold"]
    f.light("jump", c["sun"], 0.3 + 0.7 * st["flare"])
