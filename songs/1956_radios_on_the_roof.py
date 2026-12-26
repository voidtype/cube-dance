"""Radios on the rooftops. A flat sandy town stands along the bottom of the cube and steps one house round on
every beat, so the posts jump between tall and low roofs. Red aerial tips glow along the top. A black fighter
jet, a hard triangle with a cold outline, flies across the front: its shadow wipes out the town and switches off
each tip it passes, and every piano stab switches one back on. Before a chorus the shadow settles over everything.
At the drop the pilot turns his own radio on: the triangle fills with turquoise, tips from wing to wing with the
beat and pours light on the town, and all the red tips dance. From the second drop a wingman crosses the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rock the Casbah - Remastered", "artist": "The Clash", "bpm": 129.4, "seconds": 223}
SWATCHES = {"sand": "#ffa640", "clay": "#c2410c", "tip": "#ff0a14", "steel": "#8fb4ff", "radio": "#00e6c0",
            "bone": "#fff0cc"}
HOUSES = 20  # five to a side, with one standing on each corner


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    front, right, back = z >= np.abs(x), x >= np.abs(z), -z >= np.abs(x)
    per = np.where(front, (x + 1) / 2, np.where(right, 1 + (1 - z) / 2, np.where(back, 2 + (1 - x) / 2, 3 + (z + 1) / 2)))
    spot = per * 5 + 0.5
    house = np.floor(spot).astype(int) % HOUSES
    town = np.array([.50, .16, .34, -1, .24, .62, .20, .42, -1, .30, .56, .18, .38, .26, -1, .46, .22, .60, -1, .32])
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": g, "house": house,
            "off": np.abs(spot % 1.0 - 0.5), "spot": spot, "town": town,
            "near": np.where(z > 0.8, 1.0, np.where((z > -0.8) & (np.floor(spot) % 2 == 0), 0.8, 0.12)).astype(np.float32), "top": y > 0.86, "tall": np.abs(y) < 0.86,
            "step": 0, "hop": 0.0, "window": 0.0, "tips": np.ones(HOUSES), "flash": np.zeros(HOUSES),
            "fly": 0.0, "bank": 0.0, "bank_to": 0.35, "sway": 0.0, "way": 1, "next": 0, "tipx": _tip_x()}


def triangle(x, y, px, py, turn, way, size):
    """Distance to a jet seen from below: nose first, swept wings. Negative inside."""
    c, s = np.cos(turn), np.sin(turn)
    u, v = (x - px) * way, y - py
    a, b = (u * c + v * s) / size, np.abs(v * c - u * s) / size
    return np.maximum(-0.55 - a, 0.53 * a + 0.85 * b - 0.42) * size


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["tips"][:] = 1
        st["flash"][:] = 0
    live = min(1.0, 3 * f.energy)
    storm, up = float(np.clip((s.storm - 0.62) / 0.3, 0, 1)), g.up  # turquoise only in a chorus
    hold = min(1.0, 0.25 + 0.75 * s.togo / 5) if s.togo < 5 else 1.0  # the shadow settles before a chorus

    # The beat moves the town on, the snare lights the windows
    st["hop"] *= np.exp(-beats / 0.45)
    st["window"] *= np.exp(-beats / 0.40)
    st["flash"] *= np.exp(-beats / 0.6)
    if ear.beat:
        st["way"] = 1 if s.scene % 2 == 0 else -1
        st["step"] += st["way"]
        st["hop"] = 1.0
        st["bank_to"] = -st["bank_to"]
    if ear.snap:
        st["window"] = 1.0
    st["bank"] += (st["bank_to"] - st["bank"]) * (1 - np.exp(-beats / 0.16))
    which = (st["house"] + st["step"]) % HOUSES
    roof = st["town"][which] * (0.80 + 0.45 * storm + 0.12 * st["hop"]) * (0.4 + 0.6 * hold)
    wall = np.clip((roof - up) * 45, 0, 1) * st["near"]
    clay = which % 3 == 1
    glow = wall * (0.42 + 0.30 * st["hop"] + 0.22 * storm) * hold
    pane = wall * (which % 2 == 0) * (st["off"] < 0.27) * st["window"] * hold
    line = (np.abs(roof - up) < 0.022) * st["near"] * hold
    sand, brick = glow * ~clay, glow * clay
    bone = 0.75 * pane + 0.8 * line

    # The jets: one crossing the front every eight beats, a wingman from the second drop
    st["fly"] += beats / (8.0 - 2.0 * storm)
    trips = [(1, st["fly"], 0.30)]
    if s.drops >= 2 and storm > 0.3:
        trips.append((-1, st["fly"] + 0.5, -0.05))
    shade = np.ones(f.cube.n, np.float32)
    radio = np.zeros(f.cube.n, np.float32)
    steel = np.zeros(f.cube.n, np.float32)
    for way, fly, height in trips:
        px = way * (-1.6 + 3.2 * (fly % 1.0))
        py = height + 0.22 * np.sin(fly * 4.1)
        d = triangle(g.x, g.y, px, py, st["bank"] * (0.35 + 0.9 * storm), way, 1.05 + 0.35 * storm)
        body = np.clip(0.5 - d * 25, 0, 1)
        shade *= 1 - 0.97 * body
        steel += np.clip(1.5 - np.abs(d) / 0.055, 0, 1) * (1 - 0.7 * storm)
        spill = (g.y < py) * (np.abs(g.x - px) < 0.12 + 0.42 * (py - g.y))
        radio += storm * (body * (0.1 + 0.9 * (g.z > -0.5)) * (0.75 + 0.35 * st["hop"]) + spill * (g.z > 0.8) * (1 - body) * (0.30 + 0.35 * ear.rumble))
        # Its shadow switches off the tips it flies past on every side
        tx = st["tipx"]
        if storm < 0.5:
            st["tips"][np.abs(tx - px) < 0.16] = 0.0

    # The aerials: a stab brings one back, the chorus brings them all
    if h.note:
        dark = np.flatnonzero(st["tips"] < 0.5)
        front = dark[dark <= 5]
        pick = int(front[0]) if len(front) else int(dark[0]) if len(dark) else st["next"] % 6
        st["next"] += 1
        st["tips"][pick] = st["flash"][pick] = 1.0
    if s.drop or storm > 0.5:
        st["tips"][:] = 1
    st["sway"] += beats
    dance = storm * 0.30 * (1 if int(st["sway"] * 2) % 2 else -1)
    side = np.where(st["house"] % 2 == 0, dance, -dance)
    tips = st["tips"][st["house"]] * (0.55 + 0.25 * ear.rumble) + 0.8 * st["flash"][st["house"]]
    dot = np.abs(st["spot"] % 1.0 - 0.5 - side) < 0.17 + 0.08 * st["hop"] * storm
    red = st["top"] * dot * tips * st["near"]
    # On the posts the masts carry a tip that bobs with the stabs
    mast = 0.70 + 0.20 * h.level * np.where(st["house"] % 2 == 0, 1, -1) * storm
    post = st["tall"] * (st["house"] % 5 == 0) * st["tips"][st["house"]] * st["near"]
    red += post * (np.abs(up - mast) < 0.05) * 0.9
    red += post * (up > roof) * (up < mast) * 0.07

    town = shade * live * (1 - 0.55 * np.minimum(radio, 1))
    rgb += c["sand"] * (sand * town)[:, None]
    rgb += c["clay"] * (brick * town * 1.15)[:, None]
    rgb += c["bone"] * (bone * town)[:, None]
    rgb += c["radio"] * (np.minimum(radio, 1.1) * live)[:, None]
    rgb *= s.light
    rgb += c["steel"] * (np.minimum(steel, 1) * 0.8 * live * hold * s.light)[:, None]
    red *= live * s.hero_light
    over = np.clip(red * 1.4, 0, 1)
    rgb *= (1 - over)[:, None]
    rgb += c["tip"] * (red * 1.25)[:, None]


def _tip_x():
    """Where each house stands from left to right, as the crowd sees it."""
    p = np.arange(HOUSES) / 5.0
    return np.where(p <= 1, 2 * p - 1, np.where(p <= 2, 1.0, np.where(p <= 3, 5 - 2 * p, -1.0)))
