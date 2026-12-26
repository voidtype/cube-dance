"""A revolving door with two flirts in it. Four tall leaves of glass turn on the centre line, so you see four hard
white cuts travel round the frame together. A mint dot and a coral dot are always one compartment apart, pressed to the
glass by the turning. Each piano stab shoves the door the other way, and on the snare one of them hops up or
down to be nearer the other. When the band drops out they hang in opposite compartments, looking.

The drop spins the door so fast that they end up in the same slice: one quarter of the whole frame, half mint and half
coral, wheels round with its sides leaning into the turn, and swaps halves on the stabs, with its dimmer reflection in the glass opposite. Later they lose each other
again, mint along the floor and coral along the ceiling, and then dance in opposite directions, white where they meet.
Every other drop begins with that dance."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Do You Don't You", "artist": "Haywyre", "bpm": 115.0, "seconds": 275}
SWATCHES = {"glass": "#b9ccff", "mint": "#12ffa0", "coral": "#ff3f38", "both": "#fff3e2", "brass": "#ff9d1e"}
QUARTER = np.pi / 2


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    x, y, z = xyz.T
    return {"hero": Hero("stab"), "score": Score(), "at": Place(cube), "xyz": xyz, "y": y,
            "angle": np.arctan2(z, x) / QUARTER, "far": np.hypot(x, z) * QUARTER,  # quarters of a turn, metres in one
            "sill": np.flatnonzero((y < -0.9) & np.asarray(cube.corners)),
            "door": 0.2, "spin": 0.0, "way": 1.0, "shove": 0.0, "apart": 1.0, "lean": 0.0, "press": 0.0, "wait": 0.0,
            "high": np.array([-1.0, -1.0]), "want": np.array([-1.0, 1.0]), "hops": 0, "swap": 1.0, "flip": 1.0,
            "waltz": 0.0, "glow": 0.0}


def ramp(v):
    return np.clip(v, 0, 1)


def to(now, goal, beats, slow):
    return now + (goal - now) * (1 - np.exp(-beats / slow))


def flirt(rgb, st, turn, high, size, colour):
    """A ball in the frame, at this many quarter turns round it."""
    a = turn * QUARTER
    cx, cz = np.cos(a), np.sin(a)
    k = 1.2 / max(abs(cx), abs(cz))
    d = st["xyz"] - np.array([cx * k, high * 1.15, cz * k], np.float32)
    rgb += ramp((size - np.sqrt(np.einsum("ij,ij->i", d, d))) * 25)[:, None] * colour


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = min(f.dt / s.span, 0.25)
    spinning = s.storm > 0.6 and s.drops > 0
    lap = s.scene + 2 * ((s.drops - 1) % 2)
    scene = lap % 3 if spinning else -1
    alone = not spinning and s.calm > 6

    # --- a stab shoves the door the other way
    st["wait"] += beats
    st["shove"] *= np.exp(-beats / 0.8)
    st["glow"] *= np.exp(-beats / 0.5)
    if h.note and st["wait"] > 0.45:
        st["wait"], st["shove"], st["glow"] = 0.0, 1.0, 1.0
        st["swap"] = -st["swap"]
        if scene != 0:
            st["way"] = -st["way"]
    if s.drop:
        st["glow"] = 1.0
    if ear.snap and scene != 0:
        i = st["hops"] % 2
        st["want"][i] = -st["want"][i]
        st["hops"] += 1
    if scene == 0:  # one long spin, the other way on each return
        speed = 0.92 if lap % 2 == 0 else -0.92
    elif scene == 1:
        speed = st["way"] * (0.10 + 0.95 * st["shove"])
    elif scene == 2:
        speed = 0.12
    else:
        speed = st["way"] * ((0.03 if alone else 0.05) + (0.35 if alone else 0.62) * st["shove"])
    st["spin"] = to(st["spin"], speed, beats, 0.7 if scene == 0 else 0.12)
    st["door"] = (st["door"] + st["spin"] * beats) % 4
    st["waltz"] = (st["waltz"] + 0.5 * beats) % 4
    st["flip"] = to(st["flip"], st["swap"], beats, 0.08)
    st["lean"] = to(st["lean"], 0.34 * st["spin"] if scene == 0 else 0.0, beats, 0.6)
    st["press"] = to(st["press"], float(np.clip(-0.55 * st["spin"], -0.24, 0.24)), beats, 0.2)
    st["apart"] = to(st["apart"], 0.0 if scene == 0 else 2.0 if alone else 1.0, beats, 0.5)
    st["high"] = to(st["high"], st["want"], beats, 0.10)

    # --- where every light is in the door: 0-4, a leaf at each whole number
    here = (st["angle"] - st["door"] - st["lean"] * st["y"]) % 4
    part = here % 1
    edge = np.minimum(part, 1 - part) * st["far"]

    loud = s.hero_light
    if scene != 2:
        thick = 0.055 + 0.03 * st["shove"]
        pane = ramp((thick - edge) * 45)
        bright = 0.55 + 0.4 * st["shove"] if not alone else 0.28 + 0.3 * st["shove"]
        rgb += (pane * bright)[:, None] * c["glass"]
    if not alone:
        rgb[st["sill"]] += 0.30 * ear.thump * c["brass"]  # the brass feet of the door
    rgb *= s.light

    if scene == 0:
        # in the same slice at last
        inner = ramp((edge - 0.13) * 30) * ((here < 1) + 0.38 * ((here >= 2) & (here < 3)))
        width = 0.5 + 0.5 * ramp(s.since * 1.5) if s.since < 2 else 1.0
        inner = inner * (np.abs(part - 0.5) < 0.5 * width)
        half = ramp((part - 0.5) * 14 * st["flip"] + 0.5)
        half = np.where(here < 1, half, 1 - half)
        gap = ramp((np.abs(part - 0.5) * st["far"] - 0.04) * 40)
        power = inner * gap * (0.72 + 0.28 * max(st["glow"], ear.thump)) * loud
        rgb += (power * (1 - half))[:, None] * c["mint"] + (power * half)[:, None] * c["coral"]
        return
    if scene == 2:
        # the waltz: two slices going opposite ways, white where they pass through each other
        w = 0.34 + 0.05 * st["glow"]
        a = np.abs((st["angle"] - st["waltz"] - 0.12 * st["y"] + 2) % 4 - 2)
        b = np.abs((st["angle"] + st["waltz"] - 0.12 * st["y"] + 2) % 4 - 2)
        a, b = ramp((w - a) * 40), ramp((w - b) * 40)
        both = a * b
        power = (0.70 + 0.30 * ear.thump) * loud
        rgb += ((a - both) * power)[:, None] * c["mint"] + ((b - both) * power)[:, None] * c["coral"] \
            + (both * loud)[:, None] * c["both"]
        return
    if scene == 1:
        # lost each other: mint has the floor, coral the ceiling, one compartment apart
        low = st["y"] < -0.55 + 0.5 * st["glow"]
        high = st["y"] > 0.55 - 0.5 * st["glow"]
        inner = ramp((edge - 0.12) * 30) * (0.72 + 0.28 * st["glow"]) * loud
        rgb += (inner * low * ((here < 1) | ((here >= 2) & (here < 3))))[:, None] * c["mint"]
        rgb += (inner * high * ((here >= 1) & (here < 2) | (here >= 3)))[:, None] * c["coral"]
        return
    size = 0.46 + 0.16 * st["glow"]
    power = (0.72 + 0.28 * st["glow"]) * loud
    mid = st["door"] + 0.5 + st["press"]
    flirt(rgb, st, mid, st["high"][0], size, c["mint"] * power)
    flirt(rgb, st, mid + st["apart"], st["high"][1], size, c["coral"] * power)
