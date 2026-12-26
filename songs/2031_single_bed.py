"""The shelter of a single bed: two people, one roof, and the rain kept off.

A low red line along one bottom edge is the bed, with two amber glows lying side by side on it.
They swell with the singing, breathe out of time at first and shuffle closer all song long. A
slanting thatch of palm green is drawn overhead and rustles on the offbeat; blue drizzle lands on
top, runs down and drips off the low side. In a chorus the thatch lifts and a slice of gold
morning leans in and lies right across them, breathing as one. The next chorus tips the roof open
like a lid and the light comes from both sides.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Is This Love", "artist": "Bob Marley & The Wailers", "bpm": 122.48, "seconds": 232}
SWATCHES = {"bed": "#c01808", "amber": "#ff8a1c", "skin": "#ffd9a0", "palm": "#12b02e", "tip": "#a6e01a",
            "rain": "#1f55ff", "gold": "#ffc21a"}
KNOBS = {"rain": Knob(1.0, 0, 1.5), "roof": Knob(1.0, 0.2, 1.3)}
PADS = {"morning": Pad("hold", "gold")}
TAU = 2 * np.pi


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    return {"hero": Hero("voice", 300, 1100), "score": Score(fade=False), "at": at, "x": x, "y": y, "z": z,
            "bed": ((y < -.95) & (z > .95)), "lane": at.lane.astype(np.float32), "post": at.post,
            "leaf": (.5 + .5 * np.sin(x * 21 + z * 17)).astype(np.float32), "fall": 0.0, "drawn": 0.0, "lift": 0.0,
            "lean": .0, "breath": np.array([0.0, .5]), "swell": np.zeros(2), "turn": 0, "close": 0.0, "rustle": 0.0,
            "ray": 0.0, "sun": 0.0, "drip": 0.0}


def render(f, rgb):
    s, c, k, dt = f.state, f.colour, f.knob, f.dt
    h = s["hero"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, dt / sc.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s.update(drawn=0.0, lift=0.0, sun=0.0, ray=0.0, close=0.0)

    def ease(name, to, slow):
        s[name] += (to - s[name]) * (1 - np.exp(-beats / slow))

    x, y, z = s["x"], s["y"], s["z"]
    song = f.track.phrase.kind if f.track and f.track.phrase else None
    big = f.pad["morning"].active or sc.drops > 0 and (song == "chorus" or sc.since < 32)
    if sc.drop:
        s["ray"] = 0.0
    act = sc.scene % 3
    ease("lift", float(big), 1.2 if big else 5)
    ease("sun", float(big), .15 if big else 4)
    s["ray"] += beats / 32
    s["drawn"] = min(1.0, s["drawn"] + beats / 40 * alive)
    s["fall"] += beats * .8
    s["drip"] += beats / 4
    s["close"] = min(1.0, s["close"] + beats / 300 * alive)
    s["rustle"] = 1.0 if ear.snap else s["rustle"] * np.exp(-beats / .3)

    # --- the thatch: one tilted sheet, high on one side. It tips open on the second morning.
    way = -1.0 if act == 1 and not big else 1.0
    ease("lean", way, 4)
    tip = .40 * s["lean"] + s["lift"] * (.30 if sc.drops > 1 else .06)
    roof = .36 + .45 * s["lift"] + tip * x + .16 * z
    over = y - roof                                               # metres above it
    grown = np.clip((s["drawn"] * 2.9 - 1.4 - x * s["lean"]) / .05, 0, 1)
    thick = .24 + .16 * s["leaf"] * (.5 + .5 * s["rustle"])       # a ragged underside
    thatch = np.clip((over + thick) / .03, 0, 1) * np.clip((.07 - over) / .03, 0, 1) * grown
    comb = np.clip((s["leaf"] - .35 + .4 * s["rustle"]) * 4, 0, 1)
    rgb += (thatch * (.30 + .40 * comb))[:, None] * c["palm"] * k["roof"] * alive
    rgb += (thatch * comb * s["rustle"])[:, None] * c["tip"] * .45 * k["roof"] * alive

    # --- drizzle, only ever above the roof, and one drip off the low side
    wet = (1 - .92 * s["sun"]) * k["rain"] * alive
    down = (y * .55 + s["fall"] * .5 + s["lane"] * 7) % 1
    along = (x * s["lean"] * .5 + z * .2 + s["lane"] * 5 + s["fall"] * .22) % 1
    drops = np.where(s["post"], np.clip((.24 - down) / .03, 0, 1), np.clip((.13 - along) / .02, 0, 1))
    rgb += (drops * (over > .07) * (.75 + .25 * ear.air))[:, None] * c["rain"] * wet
    eave = -np.sign(s["lean"])
    q = s["drip"] % 1
    where = -.15 - 2.0 * min(1, q * 1.6) ** 2
    drip = np.clip((.11 - np.abs(y - where)) / .03, 0, 1) * (x * eave > .95) * s["post"] * (over < 0) * (q < .62)
    rgb += drip[:, None] * c["rain"] * wet * s["drawn"]

    # --- morning: a slice of gold leaning in across the bed
    if s["sun"] > .02:
        swing = .55 * np.cos(np.pi * min(1.6, s["ray"]))
        both = (1,) if sc.drops < 2 else (1, -1)
        gold = np.zeros_like(x)
        for side in both:
            d = (x - .15 * side) - side * (.35 + swing * .5) * (y + 1.2) + side * .30 * (z - 1.2)
            gold = np.maximum(gold, np.clip((.27 + .12 * ear.thump - np.abs(d)) / .03, 0, 1))
        come = np.clip((4.2 * (1 - np.exp(-sc.since / .22)) - (1.3 - y) - .3) / .1, 0, 1) if sc.drops else 1.0
        rgb *= 1 - (gold * s["sun"] * .9)[:, None]
        rgb += (gold * come * s["sun"])[:, None] * c["gold"] * (.80 + .20 * ear.thump) * alive

    # --- the bed and the two on it
    line = s["bed"] * (y < -1.02)
    rgb += line[:, None] * c["bed"] * (.30 + .30 * ear.thump) * max(alive, .15)
    together = max(s["close"], s["sun"])
    s["breath"] += beats / np.array([8.0, 8.0 + 2.6 * (1 - together)])
    apart = (s["breath"][1] - s["breath"][0] + .5) % 1 - .5
    s["breath"][1] -= apart * together * (1 - np.exp(-beats / 6))
    s["swell"] *= np.exp(-beats / .8)
    if h.note:
        s["turn"] += 1
        s["swell"][:] = np.maximum(s["swell"], 1.0 if together > .75 else np.eye(2)[s["turn"] % 2])
    gap = .74 - .36 * together
    up = -1.2 + (.55 * np.sin(np.pi * np.clip((ear.beats % 32) / 32, 0, 1)) if act == 2 and not big else 0)
    for i, side in enumerate((-1, 1)):
        r = .24 + .10 * np.sin(TAU * s["breath"][i]) + .40 * s["swell"][i] + .12 * h.level + .16 * s["sun"]
        d = np.sqrt(np.square(x - side * gap) + np.square((y - up) * .8) + np.square(z - 1.2))
        body, heart = np.clip((r - d) / .05, 0, 1), np.clip((r * .5 - d) / .05, 0, 1)
        m = body * max(alive, .15) * sc.hero_light
        rgb *= 1 - .9 * m[:, None]
        rgb += m[:, None] * c["amber"] * (.62 + .38 * s["swell"][i])
        rgb += (heart * m)[:, None] * c["skin"] * (.25 + .75 * s["swell"][i])
    f.light("morning", c["gold"], .3 + .7 * s["sun"])
