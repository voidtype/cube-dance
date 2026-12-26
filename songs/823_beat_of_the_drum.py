"""A giant barrel organ's drum lies across the cube, studded with brass pins, its axle running left to right.
Each kick rolls it on a notch, towards the crowd. You see its two geared rims as brass teeth climbing down the
front posts, and the four long edges are the comb: every pin that passes plucks its stretch of the edge, which
jumps out bright and is left quivering in copper.

A snare drags a fan of pins over the whole front comb. The bass makes the teeth longer. When the drums go the
barrel coasts, one pin at a time, and the notes ring on. The drop doubles the pins and drives the drum the
other way, with verdigris on the new ones. Every eight bars another tune is pinned.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Beat Of The Drum Feat. Harry Choo Choo Romero (Erick Morillo & Harry Romero Mix)",
        "artist": "T3KTONE", "bpm": 127.0, "seconds": 410}
SWATCHES = {"brass": "#ffc04a", "copper": "#ff4a12", "wine": "#7a0a1e", "green": "#18d6a0", "strike": "#fff1cf"}
KNOBS = {"ring": Knob(1.0, 0.3, 2.0)}
PADS = {"strum": Pad("fire", "strike")}
ROWS, TRACKS = 16, 10  # pins round the drum, and side by side along it


def setup(cube):
    at, rng = Place(cube), cube.rng
    # angle round the axle in rows: 0 is the middle of the front, growing upwards and over
    row = (np.arctan2(at.y, at.z) / (2 * np.pi) * ROWS).astype(np.float32)
    flat = np.abs(cube.xyz).argmin(axis=1)
    bar = flat == 0  # the four edges that run left to right
    # front top, back top, back bottom, front bottom
    comb = np.where(at.y > 0, np.where(at.z > 0, 0, 1), np.where(at.z > 0, 3, 2))
    track = np.clip((at.x + 1) / 2 * TRACKS, 0, TRACKS - 0.001)
    tunes = np.zeros((4, 2, ROWS, TRACKS), bool)
    for t in range(4):
        for r in range(ROWS):
            tunes[t, 0, r, rng.choice(TRACKS, 2 if r % 2 == 0 else 1, replace=False)] = True
        tunes[t, 1] = np.roll(tunes[t, 0][:, ::-1], 3, axis=0)
    return {"drums": Hero("drums"), "score": Score(), "row": row, "bar": np.flatnonzero(bar), "rim": np.flatnonzero(~bar),
            "comb": comb[bar], "track": track[bar].astype(int), "off": (track % 1.0)[bar].astype(np.float32),
            "front": (at.z > 0)[~bar], "tunes": tunes, "ring": np.zeros((4, TRACKS)), "age": np.full((4, TRACKS), 9.0),
            "new": np.zeros((4, TRACKS)), "turn": 0.0, "goal": 0.0, "notch": 0, "way": -1.0, "wait": 0.0, "fan": 9.0, "clock": 0.0}


def render(f, rgb):
    s, c = f.state, f.colour
    p = s["score"].follow(f, s["drums"])
    ear, dt = p.ear, f.dt
    beats = dt / p.span
    if f.discontinuity:
        s["ring"][:] = 0
        s["fan"] = 9.0
    alive = min(1.0, 3 * f.energy)
    drums = p.drive > 0.4
    many = drums and (p.drops > 0 or p.opened > 96)
    s["clock"] += beats
    s["wait"] += beats

    # --- the drum turns: two notches a beat with the drums, a slow coast without -------------
    if p.drop:
        s["way"] = 1.0 if p.drops % 2 else -1.0
        s["ring"][:], s["age"][:], s["new"][:] = 1.0, 0.0, p.drops % 2
    step = 0
    if drums and (ear.beat or ear.kick and s["wait"] > 0.6):
        step, s["wait"] = 1, 0.0
    elif drums and 0.5 <= s["wait"] < 0.5 + beats:
        step = 1
    elif not drums and s["wait"] > 1.0 and alive > 0.2:
        step, s["wait"] = 1, 0.0
    if step:
        s["goal"] += s["way"]
        s["notch"] += int(s["way"])
        tune = s["tunes"][int(p.scene) % 4]
        for e, place in enumerate((2, 6, 10, 14)):  # which row is under each of the four combs now
            if not drums and e != (0, 3)[s["notch"] % 2]:
                continue  # coasting: one front edge at a time, top and bottom in turn
            r = (place - s["notch"]) % ROWS
            for layer in range(2 if many else 1):
                hit = tune[layer, r]
                s["ring"][e, hit], s["age"][e, hit], s["new"][e, hit] = 1.0, 0.0, layer
    s["turn"] += (s["goal"] - s["turn"]) * (1 - np.exp(-beats / (0.09 if drums else 0.45)))
    s["age"] += beats
    s["ring"] *= np.exp(-beats / ((0.70 if drums else 1.5) * f.knob["ring"]))

    # --- the comb: struck white, then quivering copper ------------------------------------------
    bar, comb, track = s["bar"], s["comb"], s["track"]
    ring, age, new = s["ring"][comb, track], s["age"][comb, track], s["new"][comb, track][:, None]
    quiver = 0.5 + 0.5 * np.cos(26 * age) * np.exp(-age / 1.2)
    reach = 0.5 * (0.55 + 0.45 * quiver)  # the stretch breathes in and out as it rings
    lit = (np.abs(s["off"] - 0.5) < reach) & (ring > 0.13)  # it stops dead, it doesn't fade to a haze
    ring = ring ** 0.6 if drums else ring
    warm = c["copper"] * (1 - new) + c["green"] * new
    struck = np.exp(-age / 0.16)[:, None]
    rgb[bar] += (warm * (1 - struck) + c["strike"] * 1.2 * struck) * (lit * ring * (0.65 + 0.35 * quiver) * alive)[:, None]

    # --- the two rims: teeth rolling down the front posts --------------------------------------
    rim, front = s["rim"], s["front"]
    turn = s["row"][rim] - s["turn"]
    tooth = np.abs(turn - np.round(turn))
    size = 0.15 + 0.21 * ear.rumble if drums else 0.13
    which = np.round(turn).astype(int)
    keep = (which % 2 == 0) if not many else np.ones(len(rim), bool)
    glow = (tooth < size) * keep * alive * np.where(front, 1.0, 0.45)
    tone = np.where((which % 2 == 0)[:, None], c["brass"], c["green"] if p.drops % 2 else c["copper"])
    wheel = tone * (glow * (0.55 + 0.6 * ear.thump if drums else 0.4))[:, None]
    # one long pin, the drum's key, marks where the tune starts
    key = np.abs(turn - ROWS * np.round(turn / ROWS)) < 0.5
    wheel += c["strike"] * (key * 0.8 * alive)[:, None]
    # the barrel's wood: a low wine red between the teeth when the bass is down
    if drums:
        wood = (tooth > 0.41) * front
        wheel += c["wine"] * (wood * ear.rumble * 0.7 * alive)[:, None]
    if p.since < 2:  # the drop: both rims burst alight, then the teeth show through
        wheel += c["brass"] * (np.exp(-p.since / 0.5) * front)[:, None]
    rgb[rim] += wheel

    # --- the snare strums the front comb from the middle out ------------------------------------
    s["fan"] += beats
    if (ear.snap and drums and s["fan"] > 0.9) or f.pad["strum"].pressed:
        s["fan"] = 0.0
    if s["fan"] < 0.5:
        out = np.abs(track + s["off"] - TRACKS / 2) / (TRACKS / 2)
        sweep = np.abs(out - 2.3 * s["fan"]) < 0.14
        at_front = (comb == 0) | (comb == 3)
        rgb[bar] += c["strike"] * (sweep * at_front * (1 - s["fan"]) * alive)[:, None]
    f.light("strum", c["strike"], 0.3 + 0.7 * ear.crack)
    rgb *= p.light
