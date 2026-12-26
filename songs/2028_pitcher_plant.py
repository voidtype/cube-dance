"""Inside a pitcher plant. The lid has eased shut, so all that's left of outside is a slit along one roof edge.
The walls are waxy maroon with dark veins and they swallow, slowly, downward. A black-green pool waits on the floor
with one bright line round its surface. One small white fly climbs: every word she sings is a scrabble upward, then he
slips, scratching the wall, and never gets as high as before. When he panics the pool tips and rises.
The drop is the slide. One long white scratch winds down all four walls, he hits, and the splash runs round
the cube both ways and climbs the far corner, while somebody's light comes through the lid from outside and
shows its false windows. After that the pool slops from wall to wall on the kick. It's deeper after each drop."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Panic Room (Club Mix)", "artist": "Au/Ra & CamelPhat", "bpm": 123, "seconds": 425}
SWATCHES = {"wall": "#8a0430", "pool": "#04461a", "acid": "#a6ff1e", "fly": "#f4fbff", "outside": "#ff6a7c",
            "window": "#ffdcc4"}
KNOBS = {"pool": Knob(0.0, -0.4, 0.6), "walls": Knob(1.0, 0.2, 1.8)}
PADS = {"slip": Pad("fire", "fly"), "splash": Pad("fire", "acid"), "torch": Pad("hold", "outside")}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    post = np.minimum(np.abs(x), np.abs(z)) > 0.68
    around = at.around.astype(np.float32)
    vein = np.abs(np.sin(5.5 * y + 2.2 * np.sin(3 * y + at.run * 1.3) + at.run * 2.1))
    pane = np.sin(9 * x + 1.1) * np.sin(9 * z + 0.4)                   # false windows in the lid
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "y": y, "x": x, "z": z, "around": around,
            "quarter": at.quarter, "post": post, "vein": np.where(vein > 0.42, 1.0, 0.12).astype(np.float32),
            "lid": y > 0.80, "slit": (y > 0.90) & (z > 0.90), "pane": (pane > 0.05).astype(np.float32),
            "run": at.run, "grain": at.grain,
            "wall": 0, "v": -0.5, "best": 0.7, "to": -0.5, "hold": 0.0, "slide": 0.0, "marks": np.zeros(cube.n, np.float32),
            "level": -0.9, "lean": np.zeros(2), "push": 0.0, "splashes": [], "fallen": 9.0, "gulp": 0.0, "torch": 0.0,
            "clock": 0.0, "kicks": 0, "from": 0.0}


def splash(s, wall):
    s["splashes"] = s["splashes"][-1:] + [[0.0, (wall + 0.5) / 4]]


def render(f, rgb):
    s, h, c = f.state, f.state["hero"], f.colour
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    y, around, post = s["y"], s["around"], s["post"]
    if f.discontinuity:
        s["marks"][:] = 0
        s["splashes"], s["fallen"], s["best"], s["v"], s["to"], s["slide"] = [], 9.0, 0.7, -0.5, -0.5, 0.0
    s["clock"] += beats
    storm = sc.storm if sc.drops else sc.storm * 0.3
    s["fallen"] += beats

    # --- the pool: higher with every drop, and rising when he panics
    panic = max(h.held * 0.6, np.clip(1 - sc.togo / 24, 0, 1), ear.lift)
    calm_level = -0.92 + 0.10 * min(sc.drops, 4) + 0.30 * panic * (1 - storm)
    want = calm_level + storm * (0.24 + 0.06 * min(sc.drops, 4)) + f.knob["pool"]
    s["level"] += (want - s["level"]) * (1 - np.exp(-beats / 3))
    if ear.beat:
        s["kicks"] += 1
        s["push"] = 1.0
    s["push"] *= np.exp(-beats / 0.5)
    way = (s["kicks"] // 2) * np.pi / 2 + np.pi / 4        # slops to the next wall every other kick
    tip = (0.05 + 0.10 * panic + 0.30 * storm * (0.5 + 0.5 * s["push"])) * (1.0 if sc.scene % 3 != 1 else 0.35)
    s["lean"] += (tip * np.array([np.cos(way), np.sin(way)]) - s["lean"]) * (1 - np.exp(-beats / 0.45))
    top = s["level"] + s["lean"][0] * s["x"] + s["lean"][1] * s["z"]
    if sc.scene % 3 == 1:                                  # a bar of small hard waves
        top = top + 0.13 * storm * np.sin(2 * np.pi * (3 * around - s["clock"] / 4))
    foam = 0.0
    for one in s["splashes"]:
        one[0] += beats
        gap = np.abs((around - one[1] + 0.5) % 1.0 - 0.5)
        out = np.clip(one[0] / 2, 0, 1) * 0.5              # two beats to meet itself on the far side
        crest = np.clip(1 - np.abs(gap - out) / 0.13, 0, 1) * np.exp(-one[0] / 3)
        top = top + 1.35 * crest * (0.55 + 0.45 * np.cos(np.pi * one[0]) ** 2)
        foam = foam + crest
    s["splashes"] = [one for one in s["splashes"] if one[0] < 5]
    deep = top - y
    under = deep > 0
    shine = np.clip(1.6 - np.abs(deep - 0.03) / 0.045, 0, 1)

    # --- the walls, swallowing
    s["gulp"] = (s["gulp"] + beats / 8) % 1.0
    band = np.clip(1 - np.abs((y + 1) / 2 - (1.15 - 1.3 * s["gulp"])) * 4, 0, 1)
    flesh = post * s["vein"] * (0.05 + 0.60 * band + 0.14 * ear.thump * sc.drive) * f.knob["walls"] * (1 - 0.35 * h.shine)
    rgb += c["wall"] * (flesh * ~under)[:, None]
    rgb += c["pool"] * (under * (0.35 + 0.5 * ear.rumble * storm) * (0.6 + 0.4 * s["grain"]) * np.clip(1.15 - 0.95 * deep, 0.12, 1))[:, None]
    rgb += c["acid"] * (np.clip(shine * (0.38 + 0.55 * storm + 0.2 * s["push"]) + foam * shine, 0, 1))[:, None]

    # --- the lid: a slit of day that narrows, then someone's torch from outside
    s["torch"] += ((storm if sc.since < 200 else 0.6 * storm) - s["torch"]) * (1 - np.exp(-beats / (0.15 if sc.since < 2 else 2)))
    torch = max(s["torch"], 1.0 * f.pad["torch"].held)
    gapw = 0.75 - 0.6 * np.clip(s["clock"] / 64, 0, 1)
    rgb += c["window"] * (s["slit"] * (np.abs(s["x"]) < gapw) * 0.35 * (1 - torch))[:, None]
    if torch > 0.05:
        a = s["clock"] * np.pi / 16
        spot = s["x"] * np.cos(a) + s["z"] * np.sin(a) - 0.75 * np.sin(s["clock"] * np.pi / 8)
        beam = np.clip((0.62 + 0.12 * s["push"] - np.abs(spot)) * 9, 0, 1) * s["lid"] * ~under
        if sc.scene % 3 == 2:                              # only the windows, one side then the other
            beam = s["lid"] * ~under * (np.sign(s["x"] if s["kicks"] // 4 % 2 else s["z"]) == (1 if s["kicks"] // 2 % 2 else -1))
        rgb += c["outside"] * (beam * (1 - s["pane"]) * 0.42 * torch)[:, None]
        rgb += c["window"] * (beam * s["pane"] * (0.65 + 0.35 * s["push"]) * torch)[:, None]
    rgb *= sc.light

    # --- the fly ----------------------------------------------------------------------------
    scrabble = h.note or (ear.snap and h.held < 0.1 and f.energy > 0.1)
    mark = None
    if sc.drop:
        s["slide"], s["fallen"], s["from"] = 1.0, 0.0, s["wall"]
        s["best"] = 0.7
    if s["fallen"] < 1.0:                                  # the slide: right round and down in one beat
        t = min(1.0, s["fallen"] + 0.05)
        low = 0.95 - (0.95 - s["level"]) * t
        path = 0.95 - (0.95 - s["level"]) * ((around - (s["from"] + 0.5) / 4) % 1.0 * 0.45 + 0.0)
        streak = post & (y > low) & (y > top)
        s["marks"] = np.maximum(s["marks"], streak * (np.abs(((y - path) * 4) % 1.0 - 0.5) > 0.12))
        s["v"] = low
        if s["fallen"] + beats >= 1.0:
            splash(s, s["wall"])
            s["to"] = s["v"] = s["level"]
    else:
        if f.pad["splash"].pressed:
            splash(s, s["wall"])
        if scrabble:
            s["to"] = min(s["best"], s["to"] + (0.22 if h.note else 0.10))
            s["hold"] = 0.0
        s["hold"] += beats
        if s["slide"] <= 0 and (s["to"] >= s["best"] - 0.01 and s["hold"] > 0.4 or f.pad["slip"].pressed):
            s["slide"], s["best"] = 1.0, max(0.05, s["best"] - 0.12)
        if s["slide"] > 0:
            was = s["v"]
            s["v"] -= beats * 1.1
            s["to"] = s["v"]
            mark = (was, s["v"])
            if s["v"] <= s["level"] + 0.12:
                s["slide"] = 0.0
                if storm > 0.4:
                    splash(s, s["wall"])
                s["wall"] = (s["wall"] + int(f.cube.rng.integers(1, 4))) % 4
                s["to"] = s["v"] = s["level"] + 0.2
                if s["best"] < 0.1:
                    s["best"] = 0.7
        else:
            s["v"] += (max(s["to"], s["level"] + 0.12) - s["v"]) * (1 - np.exp(-beats / 0.12))
    here = post & (s["quarter"] == s["wall"])
    s["marks"] *= np.exp(-beats / 1.6)
    if mark is not None:
        s["marks"] = np.maximum(s["marks"], here * (y < mark[0] + 0.03) * (y > mark[1]) * (s["run"] % 2 == 0))
    show = sc.hero_light
    marks = s["marks"] * ~under
    rgb += (c["fly"] * (marks ** 2)[:, None] + c["outside"] * (marks * (1 - marks) * 1.2)[:, None]) * show
    gap = np.abs(y - s["v"]) + 0.0
    around_him = here * np.clip((0.34 - gap) * 12, 0, 1) * s["vein"] * (0.3 + 0.5 * h.level)
    rgb += c["wall"] * (around_him * show)[:, None]
    buzz = 0.07 + 0.05 * h.level + 0.02 * np.sin(s["clock"] * 40)
    body = here * np.clip(1.5 - gap / buzz, 0, 1)
    rgb *= (1 - body)[:, None]
    rgb += c["fly"] * (body * show)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
    f.light("slip", c["fly"], 0.3 + 0.7 * h.level)
