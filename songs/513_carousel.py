"""A carousel at closing time. A striped canopy of strawberry and gold turns on top, gilt poles go round, and
horses of cream light rise and sink on them, so a horse shows on a post as it passes and on the top or bottom
edge at the end of its stride. Bulbs run round the platform on the kick, claps shift the stripes, and every sung
or blown note lets the canopy down the front posts. In the long breakdown it creaks to a stop and the lamps go
out one by one, with one horse left at the front for the voice. Then a hand bell swings along the top edge, the
canopy flares and it all goes round again: the next time the other way, and tilting.
"""
from math import cos, exp, pi, sin

import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "One More Time", "artist": "Daft Punk", "bpm": 123.17, "seconds": 319}
SWATCHES = {"strawberry": "#ff1f4a", "gold": "#ffa51f", "cream": "#ffeccb", "lamp": "#ff8420", "plum": "#4a0a50"}
POLES = 8


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T / 1.35
    turn = (np.arctan2(x, z) / TAU % 1.0).astype(np.float32)  # 0 at the front, to the right
    along = np.where(np.abs(x) < 0.76, x, np.where(np.abs(z) < 0.76, z, y))
    bulb = np.clip((along + 1) * 5, 0, 9.999)
    place = Place(cube)
    lamp = place.edge * 10 + bulb.astype(int)
    order = cube.rng.random(120) * 0.8
    front = z > 0.75
    return {
        "hero": Hero("voice", 280, 1300), "score": Score(), "at": place, "x": x, "y": y, "z": z, "turn": turn,
        "front": front.astype(np.float32), "near": np.where(z > 0.75, 1.0, np.where(z > -0.75, 0.42, 0.14)).astype(np.float32),
        "post": ((np.abs(x) > 0.75) & (np.abs(z) > 0.75)).astype(np.float32),
        "seen": np.where(front, 1.0, 0.45 * (np.abs(z) < 0.75)).astype(np.float32),
        "bulb": (np.abs(bulb % 1 - 0.5) < 0.24).astype(np.float32), "lamp": lamp,
        "last": (order[lamp] + 0.25 * front * (order[lamp] > 0.4)).astype(np.float32),
        "spin": 0.0, "speed": 0.0, "ride": 0.0, "kick": 9.0, "clap": 9.0, "swap": 0, "bell": 99.0, "fall": 0.0, "out": 0.0,
        "chase": 0.0,
    }


def add(rgb, amount, colour):
    np.maximum(rgb, amount[:, None] * colour, out=rgb, casting="same_kind")


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    level, shine, storm = float(h.level), float(h.shine), float(s.storm)
    ear, drive, beats = s.ear, float(max(s.drive, 0.9 * s.ear.drive)), f.dt / s.span
    x, y, z, turn, near, front, post = (st[k] for k in ("x", "y", "z", "turn", "near", "front", "post"))
    if f.discontinuity:
        st.update(kick=9.0, clap=9.0, bell=99.0, out=0.0)
    alive = min(1.0, 3 * f.energy)
    act = s.scene % 3
    way = -1 if s.drops % 2 == 0 and s.drops else 1
    for k in ("kick", "clap", "bell"):
        st[k] += beats
    # It's heavy: it takes bars to creak to a stop, and starts with a push
    goal = drive * (1.0 + 0.5 * storm) + (1 - drive) * 0.12 * exp(-s.calm / 24)
    st["speed"] += (goal - st["speed"]) * (1 - exp(-beats / (1.5 if goal > st["speed"] else 7.0)))
    st["spin"] = (st["spin"] + way * beats * st["speed"] / 16) % 1.0
    st["ride"] += beats * (0.06 + 0.94 * min(1.0, st["speed"])) / 4
    if drive > 0.4 and ear.beat:
        st["kick"] = 0.0
        st["chase"] += 1
    if drive > 0.4 and ear.snap and st["clap"] > 0.9:
        st["clap"] = 0.0
        st["swap"] += 1
    if s.drop:
        st["bell"] = 0.0
        st["out"] = 0.0

    # --- the canopy: hard stripes round the top, with a scalloped hem. It tilts in the third act.
    tilt = 0.35 * (act == 2) * drive
    a = TAU * st["spin"] * 2
    roof = y - tilt * (x * cos(a) + z * sin(a))
    st["fall"] += ((0.95 * level * shine) - st["fall"]) * (1 - exp(-beats / 0.12))
    stripe = ((turn - st["spin"]) * 16 + st["swap"]) % 2 < 1
    hem = 0.72 - 0.20 * np.abs((turn - st["spin"]) * 16 % 1.0 - 0.5) - tilt
    under = np.clip((roof - hem) * 25, 0, 1)
    flare = exp(-s.since / 7) if s.since < 40 else 0.0
    turned_on = (0.30 * drive + 0.35 * exp(-st["clap"] * 2.2) * drive + 0.7 * flare) * near
    cloth = np.where(stripe[:, None], c["strawberry"], c["gold"] * 0.85)
    dark = np.where(stripe, 1.0, 0.85 * (st["clap"] < 0.35 or s.since < 4))
    np.maximum(rgb, cloth * (under * turned_on * dark)[:, None], out=rgb, casting="same_kind")

    # --- the platform: bulbs run round the floor, and the kick lights the front of it
    if drive > 0.02:
        k = exp(-st["kick"] * 2.8)
        run = (st["lamp"] + int(st["chase"] * 1)) % 3 == 0
        add(rgb, st["bulb"] * run * (y < -0.74) * near * drive * 0.9, c["lamp"])
        low = np.clip((-0.74 + 0.45 * k * (0.5 + 0.5 * storm) - y) * 20, 0, 1)
        add(rgb, low * k * drive * 0.8 * front, c["lamp"])
        if act == 1:  # barley-sugar posts
            sugar = (y * 2.5 + way * st["ride"] * 4 + 0.5 * (x > 0)) % 1.0 < 0.42
            add(rgb, post * sugar * near * drive * 0.65, c["strawberry"])

    # --- the horses: cream blocks on turning poles, up and down as they go round
    seat = (turn - st["spin"]) * POLES % POLES
    who = np.floor(seat)
    height = 0.92 * np.sin(TAU * (st["ride"] + who * 0.375))
    close = np.abs(seat - who - 0.5)
    body = np.clip((0.19 - close) * 12, 0, 1) * np.clip((0.32 - np.abs(y - height)) * 10, 0, 1)
    # the four posts are poles too, and always have a rider
    seatless = 0.72 * np.sin(TAU * (st["ride"] + 0.5 * (x > 0) + 0.25 * (z < 0)))
    rider = post * np.clip((0.21 - np.abs(y - seatless)) * 12, 0, 1)
    here = 0.25 + 0.75 * drive
    add(rgb, np.maximum(body, rider) * st["seen"] * here * alive * (0.70 + 0.30 * storm), c["cream"])
    pole = np.clip((0.055 - close) * 40, 0, 1) * (1 - post)
    add(rgb, pole * near * (0.25 + 0.4 * drive) * alive, c["gold"])

    # --- closing time: the lamps go out one at a time
    quiet = (1 - drive) * alive
    if quiet > 0.05:
        st["out"] += (min(0.95, 0.30 + s.calm / 90) - st["out"]) * (1 - exp(-beats / 1.0))
        left = np.clip((st["last"] - st["out"]) * 60, 0, 1)
        add(rgb, st["bulb"] * left * near * quiet * 0.42, c["lamp"])
        add(rgb, (y < -0.74) * front * quiet * 0.20 * (0.4 + 0.6 * ear.rumble), c["plum"])
    rgb *= (1 - 0.3 * shine) * s.light

    # --- the bell: swings along the top edge at the front, three strokes
    b = st["bell"]
    if b < 8:
        swing = 0.95 * cos(pi * b) * exp(-b / 9)
        bell = np.clip((0.22 - np.abs(x - swing)) * 14, 0, 1) * front * (np.abs(y) > 0.74)
        add(rgb, bell * exp(-b / 5), c["cream"])

    # --- the hero: each note lets the canopy down the front, striped to the hem
    if st["fall"] > 0.02:
        drop_to = 0.72 - 1.15 * st["fall"]
        cover = front * np.clip((y - drop_to) * 16, 0, 1)
        gone = 0.12 * st["ride"]  # the stripes run down as it unrolls
        slip = np.where(post > 0, (y * 2.6 + gone + 0.5 * (x > 0)) % 1.0 < 0.5, (x * 3 + 0.5) % 1.0 < 0.5)
        edge = front * np.clip(1.4 - np.abs(y - drop_to) * 12, 0, 1)
        strength = min(1.0, 0.35 + st["fall"]) * alive * s.hero_light
        rgb *= (1 - 0.9 * cover * strength)[:, None]
        rgb += c["strawberry"] * (cover * slip * strength)[:, None]
        add(rgb, edge * strength * 0.9, c["cream"])
