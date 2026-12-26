"""A man in a garden chair tied to weather balloons, high as hell. A little brown chair hangs on the
posts by four thin strings under a fat bunch of milky globes that sit wherever the frame cuts them.

Each lazy snare lifts him a hand's width while the striped lawn below shrinks to a stamp in one corner,
and every word makes the next balloon swell and shine. Up top it all turns devil red and a toothy grin
opens across the front. Then he shoots the balloons out one by one, pop, pop, each with a tracer and a
ring of white, and the chair jerks down a notch on every kick until the lawn comes back to meet him.
The next trip leaves from another corner under balloons of another colour.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "High As Hell", "artist": "Keith Murray", "bpm": 97.05, "seconds": 201}
SWATCHES = {"milk": "#e6ecff", "peach": "#ff9f7a", "sky": "#58c4ff", "chair": "#a84008", "lawn": "#1fc81a",
            "devil": "#ff0a08", "hot": "#ffd21f", "string": "#a89a80"}
KNOBS = {"balloons": Knob(1.0, 0.4, 1.5), "lawn": Knob(1.0, 0.0, 1.4)}
PADS = {"shoot": Pad("fire", "hot"), "devil": Pad("hold", "devil")}
GLOBES = 8
GRIN, SHOOT, TRIP = 48.0, 64.0, 104.0  # beats
ORDER = (3, 6, 1, 4, 7, 2, 5, 0)


def setup(cube):
    g = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    high = np.flatnonzero(g.y > -0.5)
    string = np.zeros(cube.n, bool)  # one strip on each post
    for q in range(4):
        runs = g.run[g.post & (g.quarter == q)]
        if len(runs):
            string |= g.post & (g.run == runs[0])
    return {"hero": Hero("voice", 280, 1300), "score": Score(fade=False), "at": g, "xyz": xyz,
            "high": high, "near": xyz[high], "sq": np.square(xyz[high]).sum(axis=1), "string": np.flatnonzero(string),
            "upright": (np.abs(g.x) > 0.8) & (np.abs(g.z) > 0.8), "floor": np.flatnonzero(g.y < -0.62),
            "clock": 0.0, "trip": 0, "aim": 0.0, "chair": 0.0, "fall": 0.0, "spin": 0.0, "sway": 0.0,
            "gate": 9.0, "alive": np.ones(GLOBES, bool), "size": np.zeros(GLOBES), "say": np.zeros(GLOBES),
            "turn": 0, "bang": [], "red": 0.0, "grin": 0.0, "flown": False}


def lift_off(st, clock=0.0):
    st["clock"], st["gate"] = clock, 0.0
    st["alive"][:] = True
    if clock == 0:
        st["aim"], st["fall"] = 0.0, 0.0


def globes_at(st):
    """The middle of each globe in metres, spread round the frame and rising with the chair."""
    a = st["spin"] + TAU * np.arange(GLOBES) / GLOBES
    x, z = np.cos(a), np.sin(a)
    out = 1.30 / np.maximum(np.abs(x), np.abs(z))
    bob = 0.07 * np.sin(3 * a + st["sway"])
    y = 0.62 + 0.85 * st["chair"] + bob + 0.12 * (np.arange(GLOBES) % 2)
    return np.stack((x * out, np.minimum(y, 1.36 + bob), z * out), 1).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        lift_off(st)
        st["bang"], st["flown"] = [], False
        st["say"][:] = 0
    if s.drop:
        lift_off(st, SHOOT if s.drops > 1 else 0.0)
        st["flown"] = True
    if f.pad["shoot"].pressed:
        lift_off(st, SHOOT)
        st["flown"] = True

    # Where he is on the trip
    heard = f.energy > 0.08
    if st["flown"] or s.opened > 16:
        st["clock"] += beats * heard
    if st["clock"] >= TRIP:
        st["trip"] += 1
        lift_off(st)
    clock = st["clock"]
    st["gate"] += beats
    if clock < GRIN:
        if ear.snap and st["gate"] > 1.5 and clock > 1:
            st["aim"], st["gate"] = min(0.80, st["aim"] + 0.034), 0.0
        st["aim"] = max(st["aim"], 0.70 * (clock - 8) / GRIN)  # never left behind if the snares are soft
    elif clock < SHOOT:
        st["aim"] += (0.80 - st["aim"]) * (1 - np.exp(-beats / 4))
    else:
        if clock - beats < SHOOT:
            st["gate"] = 9.0
        if ear.snap and st["gate"] > 2.6 and st["alive"].any():
            k = next(i for i in ORDER if st["alive"][i])
            st["bang"].append([0.0, globes_at(st)[k]])
            st["alive"][k], st["gate"] = False, 0.0
        if ear.kick:
            st["aim"] = max(0.0, st["aim"] - 0.024)
            st["fall"] -= 0.5  # a jerk on the strings
        st["aim"] = min(st["aim"], max(0.0, 0.85 - 0.85 * (clock - SHOOT) / 34))
    left = min(beats, 1.0)
    while left > 1e-6:
        q = min(left, 0.04)
        st["fall"] += ((st["aim"] - st["chair"]) * 40 - st["fall"] * 7) * q
        st["chair"] += st["fall"] * q
        left -= q
    chair = st["chair"] = float(np.clip(st["chair"], -0.03, 0.95))
    st["spin"] = (st["spin"] + beats * TAU / 128) % TAU
    st["sway"] = (st["sway"] + beats * TAU / 8) % (TAU * 40)
    devil = f.pad["devil"].active or GRIN <= clock < SHOOT
    st["red"] += (float(devil) - st["red"]) * (1 - np.exp(-beats / 0.8))
    st["grin"] += (float(devil) - st["grin"]) * (1 - np.exp(-beats / (2.0 if devil else 0.5)))
    red = st["red"]

    # The lawn: mown stripes round one corner, smaller and smaller from up there
    x, z, y01 = st["xyz"][:, 0], st["xyz"][:, 2], g.up
    fl = st["floor"]
    hx, hz = ((1.3, 1.3), (-1.3, 1.3), (1.3, -1.3))[st["trip"] % 3]
    reach = 0.35 + 3.6 * max(0.0, 1 - chair / 0.78) ** 1.3
    away = np.hypot(x[fl] - hx, z[fl] - hz)
    mown = np.sin((x[fl] + 0.6 * z[fl]) * 11.0) > -0.1
    grass = np.clip((reach - away) / 0.04, 0, 1) * mown * (0.62 - 0.15 * chair) * (1 - 0.8 * red)
    rgb[fl] += (grass * f.knob["lawn"])[:, None] * c["lawn"]

    # Strings, then the globes
    at = globes_at(st)
    grow = np.zeros(GLOBES)
    for i in range(GLOBES):
        want = 1.0 if st["alive"][i] and (st["flown"] or i == 1) else 0.0
        if want and clock < 8 and i % 2 == 0:
            want = min(1.0, clock / 6)
        grow[i] = want
    st["size"] += (grow - st["size"]) * (1 - np.exp(-beats / np.where(grow < st["size"], 0.05, 0.35)))
    st["say"] *= np.exp(-beats / 0.7)
    if h.note and st["alive"].any():
        for _ in range(GLOBES):
            st["turn"] = (st["turn"] + 3) % GLOBES
            if st["alive"][st["turn"]]:
                break
        st["say"][st["turn"]] = 1.0
    line = st["string"]
    on = (y01[line] > chair + 0.02) & (y01[line] < at[:, 1].mean() / 2.6 + 0.45)
    pull = 0.16 + 0.22 * ear.thump
    rgb[line] += (on * pull * float(st["size"].max()))[:, None] * (c["string"] + (c["devil"] - c["string"]) * red)

    r = (0.52 + 0.11 * st["say"] - 0.10 * (np.arange(GLOBES) % 2)) * st["size"] * f.knob["balloons"]
    gap = st["sq"][:, None] - 2 * st["near"] @ at.T + np.square(at).sum(axis=1)[None]
    gap = np.sqrt(np.maximum(gap, 0))
    skin = np.clip((r[None] - gap) / 0.03, 0, 1) * (r > 0.03)
    # Lit from above on one side, so they look round
    shade = 0.60 + 0.9 * np.clip((st["near"][:, 1:2] - at[None, :, 1]) + 0.4 * (st["near"][:, :1] - at[None, :, 0]), -0.25, 0.4)
    shine = shade * (0.62 + 0.75 * st["say"])[None]
    glow = (skin * shine).max(axis=1) * (1 - 0.45 * red)
    tint = c[("milk", "peach", "sky")[st["trip"] % 3]]
    rgb[st["high"]] += glow[:, None] * (tint + (c["devil"] - tint) * red)

    # The chair: a seat on the front posts, a seat and a back on the other two
    tip = 0.012 * np.sin(st["sway"]) * g.x
    d = y01 - max(chair, 0.0) - 0.05 - tip
    seat = st["upright"] & (d > -0.035) & (d < np.where(g.z > 0, 0.035, 0.17))
    rgb[seat] = (c["chair"] + (c["devil"] - c["chair"]) * red) * (0.85 + 0.15 * ear.thump)

    # Devil: a grin that opens from the middle and curls up the front posts, and two eyes
    if st["grin"] > 0.03:
        front = g.z > 0.8
        wide = st["grin"] * 1.75
        path = np.abs(g.x) + np.where(np.abs(g.x) > 0.8, g.y + 1, 0) * 1.0
        mouth = front & (path < wide) & ((g.y < -0.62) | (np.abs(g.x) > 0.8) & (g.y < 0))
        teeth = np.sin(path * 19) > -0.45
        eyes = front & (g.y > 0.62) & (np.abs(np.abs(g.x) - 0.42) < 0.13)
        rgb[mouth] = 0
        rgb[mouth & teeth] = c["devil"] * (0.75 + 0.25 * h.level)
        rgb[eyes] = c["hot"] * st["grin"]

    # Pop: a tracer up the nearest post and a ring of white flying off
    for one in st["bang"]:
        one[0] += beats
        age, mid = one
        if age < 0.45:
            post = (np.abs(x - np.sign(mid[0]) * 1.3) < 0.25) & (np.abs(z - np.sign(mid[2]) * 1.3) < 0.25)
            rgb[post & (y01 > chair + 0.1)] += c["hot"] * (1 - age / 0.45)
        shell = np.abs(np.sqrt(np.square(st["xyz"] - mid).sum(axis=1)) - 0.25 - 1.1 * age)
        rgb += (np.clip((0.13 - shell) / 0.04, 0, 1) * max(0.0, 1 - age / 1.3))[:, None]
    st["bang"] = [one for one in st["bang"] if one[0] < 1.3]
    np.clip(rgb, 0, 1, out=rgb)
    rgb *= s.light
    f.light("devil", c["devil"], 0.3 + 0.7 * red)
