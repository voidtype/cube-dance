"""The pink lady on the grand staircase. She is one cream step of light coming down from a top corner, a step a
beat, and her rose gown widens behind her down every way at once, the hem always one beat late. The melody runs
through the cloth from her waist to the hem. When it goes quiet only an empty scalloped hem hangs in the dark.
At the drop she turns: the gown flares into a wide tilted bell, pleats sweeping round, cream at the hem, black
above because nobody is in it. Later drops give it a partner in wine red, hanging the other way up."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Pink Lady - Original Mix", "artist": "Feed Me", "bpm": 110, "seconds": 302}
SWATCHES = {"rose": "#FF2E74", "wine": "#8A0038", "blush": "#FF86A0", "cream": "#FFE6C4"}
STEPS = 5  # to an edge


def setup(cube):
    at = Place(cube)
    # How far down the stairs each light is from each of the four top corners, along the frame
    stairs = {}
    for corner in (7, 2, 6, 3):
        d = np.abs(cube.xyz01 - (cube.corner_xyz[corner] / 2.6 + 0.5)).sum(axis=1) * STEPS
        d = np.clip(d, 0, 3 * STEPS - 0.01)
        stairs[corner] = np.where(d % 1 > 0.24, d.astype(int), 3 * STEPS + 1)  # a dark riser between steps
    return {"hero": Hero("lead", 330, 1100), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
            "treads": stairs, "order": (7, 2, 6, 3), "walk": 0, "step": 0, "cloth": np.zeros(3 * STEPS + 1, np.float32),
            "lady": np.zeros(3 * STEPS + 1, np.float32), "runs": np.zeros(4) + 99, "turn": 0.0, "pleat": 0.0,
            "flare": 0.3, "tilt": 0.2, "kick": 0.0, "hush": 0.0, "sway": 0.0, "sung": 0.0}


def bell(f, st, power, flip):
    """An empty skirt: a tilted cone hung from the top, lit from its skin down to the hem."""
    c, xyz = f.colour, st["xyz"]
    if flip:
        xyz = xyz * np.array([1, -1, 1], np.float32)
    yaw = st["turn"] * (-1 if flip else 1) + (2.2 if flip else 0)
    p = turned(xyz, yaw, st["tilt"], 0, (0, 1.05, 0))
    r = np.hypot(p[:, 0], p[:, 2])
    angle = np.arctan2(p[:, 2], p[:, 0]) + yaw
    wave = np.sin(5 * angle + 2.2 * p[:, 1] - st["pleat"] * (-1 if flip else 1))
    under = -p[:, 1] - r / st["flare"] - 0.10 * wave      # metres below the skin
    deep = 1.30 + 0.16 * wave                             # how long the skirt is
    cloth = (under > 0) * (under < deep)
    fold = np.where(wave > -0.15, 1.0, 0.10)
    hem = cloth * (under > deep - 0.24)
    down = np.clip(under / deep, 0, 1)[:, None]
    hue = (c["wine"] * (1 - 0.5 * down) if flip else c["rose"] * (1 - down) + (c["rose"] * 0.55 + c["wine"] * 0.3) * down)
    trim = c["blush"] * 0.8 if flip else c["cream"]
    return (hue * (cloth * ~hem * fold)[:, None] + trim * hem[:, None]) * power


def render(f, rgb):
    st, at, c = f.state, f.state["at"], f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    if f.discontinuity:
        st["cloth"][:] = st["lady"][:] = 0
        st["runs"][:] = 99
    ball = float(np.clip(s.storm * 1.6 - 0.5, 0, 1))
    scene = s.scene % 4
    live = np.clip(f.energy * 6, 0, 1)

    # Coming downstairs, one step a beat
    last = 3 * STEPS
    if ear.beat:
        st["step"] += 1
        if st["step"] > last + 4:
            st["step"], st["walk"] = 0, st["walk"] + 1
    if s.drop:
        st["step"], st["walk"], st["flare"] = 0, st["walk"] + 1, 4.5  # flung up to the top, then it settles
        st["kick"] = 1.0
    here, n = st["step"], np.arange(last + 1)
    want = (n <= here) & (n > here - 6)
    st["cloth"] += (want - st["cloth"]) * (1 - np.exp(-beats / np.where(want, 0.08, 0.55)))  # the hem is late
    st["lady"] += ((n == here) - st["lady"]) * (1 - np.exp(-beats / np.where(n == here, 0.05, 0.12)))
    if h.note:
        st["runs"] = np.roll(st["runs"], 1)
        st["runs"][0] = 0.0
        st["sung"] = 1.0
    st["runs"] += beats * 9
    st["sung"] *= np.exp(-beats / 0.6)

    waltz = ball > 0.5 and scene == 2     # the staircase comes back inside the drop
    stair = (1 - ball) * (0.35 + 0.65 * np.clip(s.drive * 1.6, 0, 1)) + (0.9 if waltz else 0)
    hushed = 1.0 if s.calm > 3 else 0.0
    st["hush"] += (hushed - st["hush"]) * (1 - np.exp(-beats / 2))
    stair *= 1 - 0.85 * st["hush"]
    if stair > 0.01:
        k = st["treads"][st["order"][st["walk"] % 4]]
        behind = np.clip((here - n) / 6, 0, 1)
        run = np.clip(1.2 - np.abs(np.subtract.outer(here - st["runs"], n)), 0, 1) * (st["runs"] < 9)[:, None]
        hue = (c["rose"] * (1 - behind)[:, None] + c["wine"] * behind[:, None]) * 0.42
        hue = (hue + c["blush"] * run.max(axis=0)[:, None] * 0.75) * st["cloth"][:, None]
        folds = 0.60 + 0.40 * np.sin(5.0 * at.lane * 6.28 + 1.3 * here)
        lady = c["cream"] * (st["lady"] * (0.75 + 0.3 * st["sung"]))[:, None]
        table = np.vstack((hue, np.zeros((1, 3)))).astype(np.float32)  # the last row is the dark riser
        shine = np.vstack((lady, np.zeros((1, 3)))).astype(np.float32)
        rgb += (table[k] * folds[:, None].astype(np.float32) + shine[k]) * np.float32(stair)

    # The empty hem in the quiet: one scalloped line that sinks as she's gone
    if st["hush"] > 0.02:
        st["sway"] += beats
        level = 0.62 - 1.25 * (0.5 - 0.5 * np.cos(st["sway"] * np.pi / 16))
        line = level + 0.17 * np.abs(np.sin(4 * np.pi * at.around + st["sway"] * 0.25)) + 0.16 * at.x * np.sin(st["sway"] * 0.39)
        gap = at.y - line
        rgb += c["cream"] * ((np.abs(gap) < 0.045) * st["hush"] * (0.45 + 0.6 * st["sung"]))[:, None]
        rgb += c["rose"] * ((gap > 0.045) * (gap < 0.10 + 0.55 * h.level) * st["hush"] * (0.25 + 0.5 * st["sung"]))[:, None]

    # The bell
    if ball > 0.01:
        if ear.beat:
            st["kick"] = 1.0
        st["kick"] *= np.exp(-beats / 0.45)
        st["turn"] += beats * 2 * np.pi / (8 if scene != 1 else 5)
        st["pleat"] += beats * 2 * np.pi / 3.2
        wide = (1.45, 1.75, 1.15, 1.60)[scene] + 0.35 * st["kick"]
        st["flare"] += (wide - st["flare"]) * (1 - np.exp(-beats / (0.22 if s.since > 3 else 0.9)))
        st["tilt"] += ((0.26, 0.42, 0.16, 0.34)[scene] - st["tilt"]) * (1 - np.exp(-beats / 2))
        power = ball * (0.85 + 0.45 * st["kick"] + 0.25 * st["sung"]) * (0.45 if waltz else 1)
        rgb += bell(f, st, power, False)
        if s.drops >= 2 and scene in (0, 3):
            rgb += bell(f, st, power * 0.9, True)
    rgb *= s.light * live
