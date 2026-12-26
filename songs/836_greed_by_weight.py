"""Greed, by weight. The cube is a pair of scales seen from the crowd: gold bars thud down as solid
bricks on one side, a bar a beat, and that whole pan sinks while the poor side, grey and nearly
empty, is hauled up on its chain. When a pan is full the greed changes sides and the beam swings over.

The drop is one bar too many. The beam snaps in the middle, the break runs out to both ends and down
the posts, and the hoard goes through the floor. After that the gold is a load come loose: it slides
from side to side under one hard tilted line, a heave for every beat, with bars tumbling inside it and
grey sparks where the snare knocks the empty half. Every eight bars it breaks loose another way: all
one load, bars pouring through the floor, or front and back tipping against each other.

The buzzing chords are molten: a white-hot ingot rolling along the beam, and the lip of the load itself.
"""

import numpy as np

from cube_dance.program import colour
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Deadmau5 \u2013 Avaritia \u2013 (Dimension Remix)", "artist": "", "bpm": 87.1, "seconds": 293}
SWATCHES = {"gold": "#ffa800", "deep": "#c84a00", "molten": "#ffe28c", "grey": "#8a96ac", "iron": "#38445c"}
FULL = 6  # bars that fit on a pan
THICK = 0.135  # height of a bar, as a share of the cube


def setup(cube):
    at = Place(cube)
    axis = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    # A way to run for every light: outward along the beam, down the posts, forward on the side rails
    way = np.select([axis == 0, axis == 1], [np.abs(at.x) * 2.6, (1 - at.up) * 5.0], at.z * 2.6 + 9).astype(np.float32)
    side = np.where(at.x >= 0, 1.0, -1.0).astype(np.float32)
    metal = np.array([colour(SWATCHES[k]) for k in ("gold", "molten", "grey", "deep", "iron")])
    return {
        "metal": metal, "hero": Hero("stab", 330, 1500), "score": Score(), "at": at, "way": way, "side": side,
        "salt": (at.edge * 37 + (side > 0) * 17).astype(int),
        "worth": cube.rng.random(256).astype(np.float32),
        "upright": axis == 1, "beam": (axis == 0) & (at.y > 0.8), "floor": (axis == 0) & (at.y < -0.8),
        "front": np.where(at.z > 0, 1.0, 0.35).astype(np.float32),
        "face": np.where(at.z > 0, 1.0, -1.0).astype(np.float32),
        "bars": 0, "rich": 1.0, "tilt": 0.0, "speed": 0.0, "fall": 9.0, "thud": 0.0, "roll": 0.0, "spot": 0.0,
        "lean": 1.0, "knock": 0.0, "spill": 9.0,
    }


def render(f, rgb):
    m, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, up, side, front = g.x, g.y, g.up, m["side"], m["front"]
    if f.discontinuity:
        m.update(bars=0, tilt=0.0, speed=0.0, fall=9.0, thud=0.0, spill=9.0, knock=0.0)
    alive = min(1.0, 3 * f.energy)
    storm = float(np.clip(1.5 * max(s.storm, s.drive * (s.drops > 0)) - 0.25, 0, 1))
    scales = 1 - storm

    # --- what the beat does: another bar, and the load heaves over -----------------------
    m["fall"] += beats
    m["spill"] += beats
    if ear.beat:
        m["fall"], m["lean"] = 0.0, -m["lean"]
        m["bars"] += 1
        if m["bars"] > FULL:
            m["bars"], m["rich"], m["spill"] = 1, -m["rich"], 0.0
    was = m["thud"]
    m["thud"] = 1.0 if m["fall"] >= 0.25 > m["fall"] - beats else was * np.exp(-beats / 0.35)
    m["knock"] = 1.0 if ear.snap else m["knock"] * np.exp(-beats / 0.22)
    load = m["bars"] / FULL
    goal = m["rich"] * (0.15 + 0.85 * load) * scales + m["lean"] * 1.05 * storm
    # A heavy beam on a spring: it overshoots a little and settles
    for _ in range(2):
        d = min(beats, 0.2) / 2
        m["speed"] += ((goal - m["tilt"]) * 60 - m["speed"] * 9) * d
        m["tilt"] += m["speed"] * d
    tilt = float(np.clip(m["tilt"], -1.5, 1.5))
    m["roll"] += beats * (0.6 + 2.6 * storm + 1.6 * ear.rumble * storm)

    gold, molten, grey, deep, iron = np.zeros((5, len(x)), np.float32)

    # --- the scales ----------------------------------------------------------------------
    if scales > 0.01:
        k = scales * alive * front
        rich = side * m["rich"] > 0
        wall = np.abs(x) > 0.78
        pan = np.where(side > 0, 0.40 - 0.38 * tilt, 0.40 + 0.38 * tilt)  # how high each pan hangs
        above = up - pan
        n = m["bars"] - (m["fall"] < 0.25)
        level = above / THICK
        piled = wall & rich & (above > 0) & (level < n)
        bar = piled & (level % 1.0 < 0.84)
        newest = bar & (level > n - 1)
        gold += bar * k * (0.80 + 0.35 * m["thud"])
        molten += newest * k * 0.7 * m["thud"]
        if m["fall"] < 0.25:  # the next bar on its way down
            land = float((0.40 - 0.38 * abs(tilt)) + n * THICK)
            there = 1.0 - (1.0 - land) * (m["fall"] / 0.25) ** 2
            molten += (wall & rich & (np.abs(up - there) < 0.065)) * k
        # Both pans, and the chains they hang on
        hook = wall * (np.abs(above + 0.03) < 0.04) * k
        gold += hook * rich
        grey += hook * ~rich * 1.2
        links = wall & (above > (n * THICK) * rich) & (up * 22 % 1.0 < 0.45)
        iron += links * k * 0.8
        # The beam: gold out to the heavy end, grey the other way
        reach = np.abs(x)
        gold += m["beam"] * rich * (reach < 0.15 + 0.85 * load) * k * 0.9
        grey += m["beam"] * ~rich * (reach < 0.8) * (reach * 7 % 1.0 < 0.55) * k * 0.45
        # The vault floor shakes with each thud, and a full pan tips right across it
        deep += m["floor"] * rich * (reach * 5 % 1.0 < 0.8) * k * (0.35 + 0.9 * m["thud"] * s.drive)
        if m["spill"] < 2:
            head = m["rich"] * (-1.2 + 2.6 * m["spill"])
            slide = (m["floor"] | m["beam"]) & (np.abs(x - head) < 0.42) & (x * 5 % 1.0 < 0.78)
            gold += slide * k * 1.1
        grey += ~rich * g.corner * (y > 0) * m["knock"] * k * 0.7 * s.drive

    # --- the load comes loose ----------------------------------------------------------------
    lip = y - 1.15 * tilt * x
    if storm > 0.01:
        k = storm * alive * front
        scene = s.scene % 3 if s.drops < 2 else (s.scene + 2) % 3
        if scene == 2:  # front and back tip against each other
            lip = y - 1.15 * tilt * x * m["face"]
        number = np.floor(m["way"] - m["roll"])
        part = (m["way"] - m["roll"]) - number
        worth = m["worth"][(number.astype(int) * 7 + m["salt"]) % 256]
        solid = part < 0.84
        if scene == 1:  # through the floor: bars pour down every post, two walls taking turns
            heavy = np.where(side * m["lean"] > 0, 1.0, 0.45)
            held = solid * (worth > 0.52) * heavy
        else:
            under = lip < -0.05
            held = solid * under * (worth > 0.30)
        glow = held * (0.65 + 0.45 * worth) * (0.75 + 0.35 * ear.thump)
        hot = held * (worth > 0.90)
        gold += glow * k
        molten += hot * k * 0.5
        # The empty half rings grey when the snare knocks it
        bare = (lip > 0.1) & (part < 0.42) & (worth > 0.4)
        grey += bare * k * (0.10 + 0.95 * m["knock"])

    rgb += (np.stack((gold, molten, grey, deep, iron), 1) @ m["metal"]).astype(np.float32)

    # --- one bar too many ---------------------------------------------------------------------
    if s.since < 4:
        t = s.since
        run = np.where(m["beam"], np.abs(x), np.where(m["upright"], 1 + (1 - up) * 1.6, 9.0))
        gone = run - 2.6 * t * 1.5
        rgb *= np.where((run < 9) & (gone > 0) & (t < 0.7), 0.05, 1.0)[:, None]
        rgb += c["molten"] * ((np.abs(gone) < 0.22) * front * 1.2)[:, None]
        # then three courses of bars drop straight through, faster and faster
        for i in range(3):
            y0 = 1.15 - 2.2 * max(0.0, t - 0.55 - 0.5 * i) ** 2
            rgb += c["gold"] * ((np.abs(up - y0) < 0.07) * (t > 0.55 + 0.5 * i) * front)[:, None]

    rgb *= (1 - (0.12 + 0.2 * scales) * h.shine) * s.light

    # --- the chords, molten --------------------------------------------------------------------
    if h.note:
        m["spot"] = float(np.clip(1.5 * h.pitch - 0.6, -0.6, 0.6))
    hot = h.level * h.shine * alive * s.hero_light
    if hot > 0.02:
        place = m["spot"] + 0.35 * tilt
        ingot = (m["beam"]) & (np.abs(x - place) < 0.24 + 0.12 * h.level)
        edge = m["upright"] & (np.abs(lip) < 0.06 + 0.08 * h.level)
        rgb += c["molten"] * ((np.maximum(ingot, edge * storm) * front) * hot * 1.2)[:, None]
