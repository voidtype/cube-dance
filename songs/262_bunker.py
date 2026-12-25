"""A nuclear bunker, seen from inside. Four ideas, and how each looks on the frame:

The crack: one thin sheet of cold daylight leans through a gap in the wall, and the frame lights
only where it's cut. A lead note forces the gap wider. Dust falls all the time but only shows in it.
The doors: three slabs of steel, one per axis, in hazard yellow with truly black bars. The bass is
the hero: every growl heaves the next door right across the cube, daylight along its leading lip.
The bolts: on a kick, short steel bars shoot out of four corners and draw back.
The breach: a drop splits the wall down the middle. Two striped leaves are blown apart, light first.

The intro has one door jamb and the crack. A breakdown is only daylight and dust. The first drop
throws the doors one by one; the next hangs them on hinges and swings them; the third is an airlock,
a striped box clamping shut and opening, with a red beacon turning inside it. Then round again.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin, turned

API = 1
SONG = {"title": "Bunker", "artist": "Culture Shock", "bpm": 174.0, "seconds": 281}
SWATCHES = {"hazard": "#ffb400", "day": "#cfe6ff", "alarm": "#ff1408", "steel": "#2c4a78"}
KNOBS = {"doors": Knob(1.0, 0.2, 1.4), "dust": Knob(1.0, 0, 2), "crack": Knob(1.0, 0.3, 2.5)}
PADS = {"breach": Pad("fire", "day"), "lockdown": Pad("hold", "alarm")}
HINGES = ((-1, -1), (1, 1), (1, -1))  # the posts the three doors hang on


def setup(cube):
    p = np.asarray(cube.xyz, np.float32) / np.abs(cube.xyz).max()
    # Dust falls in thin columns, so a rail shows it as single points and a post as a trickle
    col = (np.floor((p[:, 0] + 2) * 17) * 71 + np.floor((p[:, 2] + 2) * 17)).astype(int)
    chance = cube.rng.random(col.max() + 1).astype(np.float32)[col]
    far = np.abs(np.abs(p) - 1)  # to the nearest wall on each axis
    corner = np.asarray(cube.corner_xyz) / 1.3
    near = np.linalg.norm(p[:, None] - corner[None], axis=2)
    return {"hero": Hero("bass", 60, 260), "lead": Hero("lead", 360, 820), "score": Score(), "at": Place(cube),
            "p": p, "col": chance, "bars": p.sum(axis=1), "arm": near.min(axis=1).astype(np.float32),
            "odd": near.argmin(axis=1) % 2, "far": far,
            "gap": 0.0, "lean": 0.0, "fall": 0.0, "roll": 0.0, "beacon": 0.0, "side": 0,
            "pos": np.array([-1.0, -1.0, -1.0]), "goal": np.array([-1.0, -1.0, -1.0]),
            "glow": np.zeros(3), "door": 0, "swing": np.zeros(3), "turn": np.zeros(3),
            "clamp": 1.0, "shut": 1.0, "breach": 99.0}


def render(f, rgb):
    st, h, lead = f.state, f.state["hero"], f.state["lead"]
    s = st["score"].follow(f, h)
    lead.hear(f.audio, s.ear, f.dt, s.span)
    p, beats = st["p"], f.dt / s.span
    yellow, day, red, steel = (f.colour[k] for k in ("hazard", "day", "alarm", "steel"))
    if f.discontinuity:
        st["glow"][:], st["breach"] = 0, 99.0
    st["breach"] += beats
    if s.drop or f.pad["breach"].pressed:
        st["breach"] = 0.0
    raging = s.storm > 0.55 or f.pad["lockdown"].held
    st["roll"] += beats * 0.12
    st["fall"] += beats * (0.05 + 0.10 * s.storm)
    st["lean"] += beats / 64
    st["beacon"] += beats / 4

    # The bass heaves the next door
    if h.note:
        k = st["door"] = (st["door"] + 1) % 3
        st["goal"][k] *= -1
        st["turn"][k] += np.pi / 2
        st["glow"][k] = 1.0
        st["shut"] = 0.42 if st["shut"] > 0.7 else 1.0
    pull = 1 - np.exp(-beats / 0.22)
    st["pos"] += (st["goal"] - st["pos"]) * pull
    st["swing"] += (st["turn"] - st["swing"]) * pull * 0.8
    st["clamp"] += (st["shut"] - st["clamp"]) * pull
    keep = np.exp(-beats / 2.2)
    st["glow"] = np.maximum(st["glow"] * keep, 0)
    st["glow"][st["door"]] = max(st["glow"][st["door"]], 0.85 * h.level)

    # The crack of daylight, and the dust that only shows in it
    st["gap"] += ((0.045 + 0.17 * lead.level) * f.knob["crack"] - st["gap"]) * (1 - np.exp(-beats / 0.5))
    q = turned(p, 0.9 * np.sin(st["lean"] * 6.283), 0.0, 0.35 * np.sin(st["lean"] * 4.1))
    sheet = np.abs(q[:, 0] - 0.35 * np.sin(st["lean"] * 9.0))
    dim = 1 - 0.8 * s.storm
    crack = inside(sheet - st["gap"], 0.015) * (0.45 + 0.55 * lead.shine)
    mote = ((p[:, 1] * 0.5 + st["fall"] + st["col"] * 7) % 1.0 < 0.035) & (st["col"] < 0.75)
    seen = np.clip(1 - sheet / 0.75, 0.0, 1) ** 1.5
    rgb += (np.maximum(crack, mote * seen * 0.8 * f.knob["dust"]) * dim)[:, None] * day

    # Bolts
    if s.drive > 0.3:
        if s.ear.beat:
            st["side"] ^= 1
        reach = 0.62 * s.ear.thump
        bolt = (st["arm"] < reach) & (st["arm"] > reach - 0.2) & (st["odd"] == st["side"])
        rgb += (bolt * 0.8 * s.ear.thump)[:, None] * (steel * 1.6)

    rgb *= s.light
    bars = (st["bars"] * 1.35 + st["roll"]) % 1.0 < 0.55
    paint, lip = np.zeros(len(p), np.float32), np.zeros(len(p), np.float32)
    act = (max(s.drops, 1) - 1 + s.scene) % 3
    if st["breach"] < 6:
        # Two leaves of the wall blown apart, daylight on their torn edges
        b = st["breach"]
        width = 1.12 * (1 - np.exp(-b / 1.1))
        edge = np.abs(p[:, 0] + 0.22 * np.sign(p[:, 0]) * p[:, 1]) - width
        paint = ((edge > 0) & (edge < 0.5) & bars) * max(0.0, 1 - b / 6)
        lip = skin(edge, 0.07) * np.exp(-b / 2.5)
    elif not raging:
        # One jamb at a time: the doorway is there, the door isn't moving yet
        x, z = HINGES[st["door"]]
        jamb = (np.abs(p[:, 0] - x) < 0.2) & (np.abs(p[:, 2] - z) < 0.2)
        paint = (jamb & bars) * (0.12 + 0.88 * st["glow"][st["door"]]) * (0.25 + 0.75 * min(1, s.drive * 1.5))
    elif act == 0:
        for k in range(3):
            d = p[:, (1, 0, 2)[k]] - st["pos"][k]
            paint = np.maximum(paint, ((np.abs(d) < 0.17) & bars) * st["glow"][k])
            moving = min(1.0, 2 * abs(st["goal"][k] - st["pos"][k]))
            lip = np.maximum(lip, skin(d - 0.2 * np.sign(st["goal"][k]), 0.05) * moving)
    elif act == 1:
        for k, (x, z) in enumerate(HINGES):
            a = st["swing"][k] + k * np.pi / 2
            u, v = p[:, 0] - x, p[:, 2] - z
            along, off = u * np.cos(a) + v * np.sin(a), v * np.cos(a) - u * np.sin(a)
            leaf = (np.abs(off) < 0.15) & (np.abs(along) < 2.2)
            paint = np.maximum(paint, (leaf & bars) * st["glow"][k])
            moving = min(1.0, 1.5 * abs(st["turn"][k] - st["swing"][k]))
            lip = np.maximum(lip, skin(off - 0.19, 0.05) * (np.abs(along) < 2.2) * moving)
    else:
        size = st["clamp"]
        # The clamp closes on each axis in turn, so the frame always cuts its jaws
        k = st["door"]
        jaw = np.abs(np.abs(p[:, k]) - size)
        paint = ((jaw < 0.15) & bars) * max(0.15, st["glow"][k])
        lip = skin(np.abs(p[:, k]) - size + 0.2, 0.05) * min(1.0, 3 * abs(st["shut"] - size))
        a = st["beacon"] * 6.283
        ray = np.abs((np.arctan2(p[:, 2], p[:, 0]) - a + np.pi) % (2 * np.pi) - np.pi)
        rgb += ((ray < 0.2) * 0.9 * s.light)[:, None] * red
    level = f.knob["doors"] * s.hero_light
    solid = np.maximum(paint, lip)
    rgb *= (1 - 0.85 * np.clip(solid, 0, 1))[:, None]
    rgb += (paint * level)[:, None] * yellow + (lip * level)[:, None] * day
    if f.pad["lockdown"].held:
        rgb[:] = rgb.max(axis=1, keepdims=True) * red
