"""A picture that won't hang straight. One slim line of old gold sits along the top front edge, a hair off level,
on a dim olive wall, and the whole view under it tips with it: a warm river whose waterline slants from post to post.
Every snare is a finger that nudges the frame, too far, then back, too far, each touch smaller, until a shove
starts it again. Kicks heave the water. The drop finds true: one bar dead straight with the whole river glowing,
then it slips. Later the lamps come on along the bank, the sky mirrors the water, and the back wall's picture
hangs the other way, so the two waterlines cross like scissors.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "16_lenzman_-_ever_so_slightly", "artist": "", "bpm": 174.0, "seconds": 333}
SWATCHES = {"gold": "#ffb52e", "olive": "#4a5212", "peach": "#ff8a4a", "rose": "#e0305a", "dusk": "#4a1470",
            "lamp": "#ffe0a0"}
ROW = 0.13  # metres between the lines of light on the water


def setup(cube):
    at = Place(cube)
    x, y, z = np.asarray(cube.xyz, np.float32).T
    side = np.where(np.abs(x) > np.abs(z), z, x)  # metres along whichever wall a light is on
    return {"hero": Hero("stab", 300, 1500), "score": Score(), "at": at, "x": x, "y": y, "z": z, "side": side,
            "face": np.flatnonzero(z > 0.9), "stripe": (np.floor(side / 0.33) % 2 == 0).astype(np.float32),
            "way": np.where(z > 0, side, -side), "river": None, "slope": np.clip(z * 4, -1, 1) * 1.25,
            "pace": (0.5 + cube.rng.random(64)).astype(np.float32),
            "start": (3 * cube.rng.random(64)).astype(np.float32),
            "tilt": 0.10, "swing": 0.0, "goal": 0.10, "touch": 0, "hand": 1.0, "flow": 0.0, "level": -0.9,
            "heave": 0.0, "tap": 0.0, "glints": [], "lamp": 0.0, "clock": 0.0}


def _river(c):
    """The water's colours from the shore down, in 64 steps."""
    t = np.linspace(0, 1, 64)
    stops = np.array([c["peach"], c["rose"], c["dusk"]])
    return np.stack([np.interp(t, (0, 0.45, 1), stops[:, k]) for k in range(3)], 1).astype(np.float32)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    x, y, z, side = st["x"], st["y"], st["z"], st["side"]
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, s.storm
    st["clock"] += beats
    if f.discontinuity:
        st["glints"], st["touch"], st["swing"] = [], 0, 0.0

    # --- the finger. Each touch goes past level the other way, by a little less
    first = s.since < 4  # the one bar it hangs true
    nudge = ear.snap and drive > 0.35 or h.note and drive <= 0.35 and st["tap"] < 0.1
    st["tap"] = 1.0 if nudge else st["tap"] * np.exp(-beats / 0.9)
    st["heave"] = 1.0 if ear.kick else st["heave"] * np.exp(-beats / 0.7)
    if nudge and not first:
        st["touch"] += 1
        st["hand"] = -st["hand"]
        n = st["touch"] % 12
        most = 0.14 + 0.30 * drive + 0.08 * min(2, s.drops) * storm
        st["goal"] = st["hand"] * max(0.045, most * 0.84 ** n)
    if first:
        st["goal"] = 0.0
        st["tilt"] *= np.exp(-beats / 0.15)
        st["swing"], st["touch"] = 0.0, 0
    # A heavy frame on one nail: it swings past and settles, in beats
    st["swing"] += beats * (7.0 * (st["goal"] - st["tilt"]) - 2.6 * st["swing"])
    st["swing"] = float(np.clip(st["swing"], -3, 3))
    st["tilt"] += beats * st["swing"]
    if st["river"] is None:
        st["river"] = _river(c)
    tilt = float(np.clip(st["tilt"], -0.6, 0.6))

    scene = (s.scene + max(0, s.drops - 1)) % 4 if storm > 0.4 else 0
    lean = tilt
    if scene == 3:
        lean = tilt * st["slope"]  # the back wall's picture hangs the other way
    v = y - x * lean  # height, as the picture sees it

    # --- the river, under a slanting waterline
    want = -0.98 + 0.80 * drive + 0.22 * storm + 0.12 * ear.rumble * drive
    if s.since < 4.5:
        want = 1.02
    st["level"] += (want - st["level"]) * (1 - np.exp(-beats / (0.12 if s.since < 4 else 1.2)))
    top = float(st["level"] + 0.20 * st["heave"] * drive * (s.since > 4))
    st["flow"] += beats * (0.10 + 0.42 * drive + 0.25 * st["heave"] * drive)
    row = np.floor(v / ROW).astype(int) % 64
    dash = side * 0.75 + (st["start"] - float(st["flow"]) * st["pace"]).astype(np.float32)[row]
    dash -= np.floor(dash)
    ripple = np.where(dash < 0.40, np.float32(1.0), np.float32(0.10))
    deep = np.clip((top - v) / 1.9, 0, 1)
    if scene == 2:  # the sky mirrors the water, with a dark gap between them that the kick closes
        gap = float(0.62 - 0.34 * st["heave"])
        deep = np.clip((np.abs(v) - gap) / 0.9, 0, 1)
        wet = np.clip((np.abs(v) - gap) / 0.03, 0, 1)
        shore = np.abs(np.abs(v) - gap - 0.05) < 0.05
    else:
        wet = np.clip((top - v) / 0.03, 0, 1)
        shore = np.abs(v - top + 0.05) < 0.055
    warm = st["river"][(deep * 63).astype(int)]
    glow = 0.34 + 0.22 * ear.rumble + 0.26 * st["heave"] * drive + 0.45 * (s.since < 4.5)
    if scene == 1:
        glow *= 0.55
    rgb += warm * (wet * ripple * float(glow * alive * (0.35 + 0.65 * max(drive, storm))))[:, None]
    rgb += c["lamp"] * (shore * np.float32(alive * (0.16 + 0.75 * drive * (0.55 + 0.45 * st["heave"]))))[:, None]

    # --- the wall it hangs on: olive, in broad stripes, and a finger's touch lights it for a moment
    wall = (1 - wet) * st["stripe"]
    rgb += c["olive"] * (wall * float(alive * (0.34 + 0.14 * st["tap"] * drive) * (1 - 0.4 * storm)))[:, None]

    # --- lamps along the bank, each with its long shaking reflection
    if scene == 1:
        st["lamp"] += beats / 8
        beam = np.zeros(len(y), bool)
        shake = 0.10 * np.sin(9 * y + float(5 * st["flow"])) * np.clip(top - y, 0, 1)
        for k in range(3):
            where = ((st["lamp"] + k / 3) % 1.0) * 3.4 - 1.7
            beam |= np.abs(st["way"] - float(where) - shake) < float(0.20 + 0.08 * st["heave"])
        cut = np.where(np.floor(y / 0.17 + float(3 * st["flow"])) % 3 == 0, 0.25, 1.0)
        rgb += c["lamp"] * (beam * cut * float(storm * alive * (0.55 + 0.35 * st["tap"])))[:, None].astype(np.float32)

    rgb *= s.light

    # --- the gold line, always on the front. Every chord sends a glint along it
    if h.note and len(st["glints"]) < 5:
        st["glints"].append([0.0, 1 if len(st["glints"]) % 2 == 0 else -1])
    # The frame is a slim rectangle and its top is the line that matters. Dead level, it fills the whole top edge.
    idx = st["face"]
    xf, yf = x[idx], y[idx]
    vf, uf = yf - xf * tilt, xf + yf * tilt
    upper = np.abs(vf - 1.24) < 0.12
    rest = ((np.abs(vf + 1.24) < 0.05) | (np.abs(np.abs(uf) - 1.24) < 0.05)) & ~upper
    line = upper * (0.66 + 0.38 * h.level + 0.35 * st["tap"]) + rest * (0.08 + 0.50 * drive * (0.4 + 0.6 * st["tap"]))
    light = c["gold"] * (line * alive * s.hero_light)[:, None]
    for one in st["glints"]:
        one[0] += beats / 1.6
        near = upper & (np.abs(xf * one[1] - (one[0] * 3.0 - 1.5)) < 0.16)
        light += c["lamp"] * (near * (0.8 * s.hero_light * alive))[:, None]
    st["glints"] = [g for g in st["glints"] if g[0] < 1]
    rgb[idx] = rgb[idx] * (1 - 0.9 * upper)[:, None] + light
