"""A dimmer switch being teased. The cube's faces are the dial of a rotary dimmer: a hot pointer
runs clockwise round a square of truss from a pin at the bottom. Each sung syllable turns it up a
notch in dull tungsten amber, and just short of full it is snatched back to the pin.

Intro and verses: one bare dial, then two that turn opposite ways, on a new pair of faces each scene.
Breakdown: a single edge. Two filaments reach for each other from its ends as the voice sings,
almost touch, and pull back. The gap never closes.
The drop closes it. The knob goes past its stop and a hard-sided wedge of red is thrown open through
the whole cube, choked by each kick and let out again, with a white-hot lip on its blade. The second
time there are two knobs on crossed shafts, red only where both are open. The third time one shaft is
split down the middle and its halves wind against each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "If You Want To - Remix", "artist": "Dimension", "bpm": 100, "seconds": 219}
SWATCHES = {"red": "#ff0010", "tungsten": "#ff6a10", "hot": "#ffd9a0", "coal": "#7a0c00"}
KNOBS = {"give": Knob(1.0, 0.4, 1.4), "tease": Knob(1.0, 0.3, 1.8)}
PADS = {"give in": Pad("hold", "red"), "snatch": Pad("fire", "tungsten")}


def setup(cube):
    p = cube.xyz / np.abs(cube.xyz).max(axis=0)
    dial = []  # for each shaft: how far round clockwise from the bottom, and which end of the shaft
    for shaft, across, up in ((2, 0, 1), (0, 2, 1), (1, 0, 2)):
        turn = np.arctan2(-p[:, across], -p[:, up]) / (2 * np.pi) % 1.0
        dial.append((turn.astype(np.float32), p[:, shaft].astype(np.float32)))
    edges = [cube.route(a, b) for a, b in ((3, 7), (5, 7), (1, 3), (7, 6), (1, 5), (4, 6))]
    return {"voice": Hero("voice", 300, 1200), "score": Score(), "at": Place(cube), "dial": dial, "edges": edges,
            "turn": 0.0, "aim": 0.0, "snap": 0.0, "open": 0.0, "wind": 0.0, "wind_to": 0.0, "choke": 0.0,
            "pin": 0.0, "lip": 0.0, "acts": 0, "giving": False}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["voice"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(turn=0.0, aim=0.0, snap=0.0, open=0.0, choke=0.0, acts=0, giving=False)
    alive = min(1.0, 4 * f.energy)
    give = max(float(np.clip((s.storm - 0.55) / 0.25, 0, 1)), float(f.pad["give in"].held))
    calm = float(np.clip((0.5 - s.drive) / 0.3, 0, 1)) * (1 - give)
    verse = (1 - give) * (1 - calm)

    # The tease: up a notch a syllable, never all the way, then snatched back
    st["snap"] = max(0.0, st["snap"] - beats)
    if h.note and st["snap"] <= 0:
        st["aim"] += 0.17 * f.knob["tease"]
        st["lip"] = 1.0
    st["lip"] *= np.exp(-beats / 0.5)
    if st["aim"] > 0.9 and st["turn"] > 0.82 or f.pad["snatch"].pressed:
        st["aim"], st["snap"] = 0.0, 0.75
    st["aim"] = min(st["aim"], 0.93) * np.exp(-beats / (9.0 if h.on else 3.5))
    st["turn"] += (st["aim"] - st["turn"]) * (1 - np.exp(-beats / (0.12 if st["aim"] > st["turn"] else 0.22)))
    turn = st["turn"]
    st["pin"] = 1.0 if ear.beat else st["pin"] * np.exp(-beats / 0.3)

    # --- one or two dials on the faces ------------------------------------------------------
    if verse > 0.01:
        scene = s.scene % 4
        shaft = (0, 1, 0, 2)[scene]
        for end in ((1,), (1, -1), (-1,), (1, -1))[scene]:
            u, along = st["dial"][shaft]
            u = u if end > 0 else 1 - u
            face = along * end > 0.80
            far = 0.07 + 0.86 * turn
            trail = face & (u > 0.07) & (u < far) & (u * 24 % 1.0 < 0.55)  # notches already passed
            tip = face * np.clip(2.5 - np.abs(u - far) / 0.018, 0, 1)
            pin = face & (np.abs(u - 0.5 - 0.5 * np.sign(u - 0.5)) < 0.055)
            rgb += trail[:, None] * c["tungsten"] * ((0.28 + 0.42 * turn) * verse * alive)
            rgb += pin[:, None] * c["coal"] * ((0.25 + 1.2 * st["pin"]) * verse * alive)
            rgb += tip[:, None] * c["hot"] * ((0.45 + 0.55 * max(h.level, st["lip"])) * verse * alive * s.hero_light)

    # --- the filament gap ---------------------------------------------------------------------
    if calm > 0.01:
        n = int(s.calm // 16)
        pull = float(np.clip(1 - s.togo / 16, 0, 1))
        for j in range(1 + (s.calm > 32)):  # one edge, later a second one answers
            where, along = st["edges"][(n + 3 * j) % 6]
            breath = 0.5 - 0.5 * np.cos(s.calm * np.pi / 4 + 2 * j)  # with no voice it still breathes
            reach = 0.12 + (0.33 + 0.04 * pull) * max(turn if j == 0 else 0.9 - turn, 0.45 * breath)
            end = np.minimum(along, 1 - along)
            wire = end < reach
            lip = np.clip(1.6 - np.abs(end - reach) / 0.022, 0, 1)
            low = calm * alive * s.hero_light
            rgb[where] += wire[:, None] * c["tungsten"] * ((0.20 + 0.45 * turn * turn) * low)
            rgb[where] += lip[:, None] * c["hot"] * ((0.35 + 0.65 * h.level) * low)

    # --- it gives -------------------------------------------------------------------------------
    if give > 0.6 and not st["giving"]:  # each chorus has its own machine, even one with no big drop
        st["giving"], st["acts"] = True, st["acts"] + 1
    elif give < 0.1:
        st["giving"] = False
    if s.drop:
        st["open"], st["choke"], st["wind_to"] = 0.0, 0.0, st["wind"]
    elif ear.beat:
        st["choke"] = 1.0
        st["wind_to"] += 0.125
    st["choke"] *= np.exp(-beats / 0.32)
    st["wind"] += (st["wind_to"] - st["wind"]) * (1 - np.exp(-beats / 0.16))
    st["open"] += (1.0 - st["open"]) * (1 - np.exp(-beats / 0.45)) if give > 0.05 else -st["open"]
    if give > 0.01:
        throw = 0.70 if s.since < 4 else 0.52
        width = st["open"] * throw * (1 - 0.62 * st["choke"])
        act, scene = (max(st["acts"], 1) - 1) % 3, s.scene
        first, wind = scene % 3, st["wind"]

        def blade(k, by, wide):
            v = (st["dial"][k][0] - by) % 1.0
            return v < wide, np.clip(2.0 - np.abs(v - wide) / 0.012, 0, 1)

        if act == 0:
            lit, lip = blade((0, 1)[scene % 2], wind, width)
        elif act == 1:
            a, la = blade(0, wind, min(0.84, 1.75 * width))
            b, lb = blade((1, 2)[scene % 2], -wind, min(0.84, 1.75 * width))
            lit, lip = a & b, np.maximum(la * b, lb * a)
        else:
            near = st["dial"][first][1] > 0
            a, la = blade(first, wind, 1.25 * width)
            b, lb = blade(first, -wind + 0.5, 1.25 * width)
            lit, lip = np.where(near, a, b), np.where(near, la, lb)
        power = give * alive * f.knob["give"]
        rgb += lit[:, None] * c["red"] * (power * (0.72 + 0.28 * h.level))
        rgb += lip[:, None] * c["hot"] * (power * (0.6 + 0.4 * h.level))
    rgb *= max(s.light, s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
