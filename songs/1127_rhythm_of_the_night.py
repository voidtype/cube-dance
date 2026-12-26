"""A cardboard star wheel, turned by hand in bed. The front of the frame is the wheel: midnight-blue card in
slices, with an oval window cut out of the top, and only the stars that fall in the window burn silver. A
fingertip on the right-hand edge pushes the wheel on a notch every bar, and the voice brings up a rose moon in
the middle of the window. Before the chorus the window closes to a slit. Then it's thrown wide open and the
wheel is spun like a roulette, a year of nights whirling by, slowing until the moon stops dead centre.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball

API = 1
SONG = {"title": "The Rhythm of the Night", "artist": "Corona", "bpm": 127.88, "seconds": 264}
SWATCHES = {"card": "#1626e0", "silver": "#dfe8ff", "rose": "#ff3d78", "skin": "#ffb48a"}
TAU = 2 * np.pi
SKY, LANES = 64, 24  # star places round the wheel, and rings of them


def setup(cube):
    g = Place(cube)
    # the wheel leans back a little, so its slices also slide along the sides
    angle = np.arctan2(g.y + 0.3 * (g.z - 1), g.x) / TAU
    rng = cube.rng
    stars = (rng.random((LANES, SKY)) < 0.17).astype(np.float32) * rng.uniform(0.55, 1.0, (LANES, SKY)).astype(np.float32)
    stars[-1] = 0  # the last ring is empty: fewer stars away from the front
    rim = (np.maximum(np.abs(g.x), np.abs(g.y)) > 0.93) & (np.abs(g.z) > 0.68)
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "at": g, "angle": (angle % 1).astype(np.float32),
            "off": np.abs((angle - 0.25 + 0.5) % 1 - 0.5).astype(np.float32),  # turns away from the top
            "stars": stars, "wink": rng.random((LANES, SKY)).astype(np.float32) * TAU, "lane": np.where((g.z > 0.68) | (g.run % 2 == 0), g.run * 7 % (LANES - 1), LANES - 1),
            "sheet": (g.z > 0.68) | (g.run % 4 == 0), "rim": rim, "deep": np.where(g.z > 0.68, 1.0, 0.6).astype(np.float32),
            "moon_gap": ball(cube.xyz - np.array([0, 1.2, 1.2], np.float32), 0.0),
            "pond_gap": np.where((g.y < -0.7) & (g.z > 0.68), np.abs(g.x), 9.0), "rung": (g.x * 9 + 0.25) % 1 < 0.5,
            "edge": (g.x > 0.68) & (g.z > 0.68),
            "turn": 0.0, "goal": 0.0, "open": 0.15, "spin": None, "scene": -1, "push": 9.0, "beat": 0, "moon": 0.0,
            "settle": 0.0, "tick": 0.0, "speed": 0.0}


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        m.update(spin=None, scene=-1, settle=0.0)
    alive = min(1.0, 4 * f.energy)
    chorus = float(np.clip((s.storm - 0.4) / 0.4, 0, 1)) if s.drops else 0.0

    # --- turning the wheel ---------------------------------------------------------------------
    was = m["turn"]
    if s.drop or chorus > 0.6 and s.scene != m["scene"]:
        way = -1 if (s.drops + s.scene) % 2 else 1  # each throw goes the other way
        start = m["turn"] % 1
        m["spin"] = [0.0, start, (3 if way > 0 else -3) + (1 if way > 0 else 0) - start]
        m["scene"] = s.scene
    if chorus < 0.3:
        m["scene"] = -1
    if ear.beat:
        m["beat"] += 1
        m["tick"] = 1.0
        if m["beat"] % 4 == 0:
            m["push"] = 0.0
            m["goal"] = np.round(m["goal"] * 24 + 1) / 24
    m["push"] += beats
    m["tick"] *= np.exp(-beats / 0.4)
    if m["spin"]:
        m["spin"][0] += beats
        gone, start, far = m["spin"]
        u = min(1.0, gone / 27)
        m["turn"] = start + far * (1 - (1 - u) ** 2.2)
        if u >= 1:  # this night, with the moon dead centre
            m["spin"], m["goal"], m["settle"] = None, float(np.round(m["turn"])), 1.0
            m["turn"] = m["goal"]
    else:
        m["turn"] += (m["goal"] - m["turn"]) * (1 - np.exp(-beats / 0.22))
    if beats > 0:
        m["speed"] += (min(1.0, abs(m["turn"] - was) / beats / 0.15) - m["speed"]) * (1 - np.exp(-beats / 0.3))
    fast = m["speed"] if m["spin"] else 0.0
    m["settle"] *= np.exp(-beats / 3)

    # --- the window: an oval at the top, a slit before the chorus, everything in it ---------------
    wide = 0.13 + 0.05 * min(1.0, s.opened / 48) + 0.02 * h.level
    if s.togo < 8:
        wide *= 0.25 + 0.75 * s.togo / 8
    wide += (0.52 - wide) * chorus
    m["open"] += (wide - m["open"]) * (1 - np.exp(-beats / (0.35 if wide > m["open"] else 0.8)))
    within = m["off"] < m["open"]
    disc = (m["angle"] - m["turn"]) % 1

    # --- the card, cut in slices like the months ----------------------------------------------------
    month = disc * 12
    slices = m["sheet"] & (month.astype(int) % 2 == 0)
    hush = 0.35 + 0.65 * min(1.0, s.togo / 8) if s.togo < 8 else 1.0
    card = slices * np.where(within, 0.26 * chorus, 0.34 + 0.26 * ear.rumble) * m["deep"]
    rgb += c["card"] * (card * hush * alive * 1.3)[:, None]
    # date marks round the rim: alternate ones light on alternate beats
    mark = m["rim"] & (g.z < 0) & (disc * 48 % 1 < 0.3) & ((disc * 48).astype(int) % 2 == m["beat"] % 2)
    rgb += (c["card"] * 0.5 + c["silver"] * 0.4) * (mark * (0.25 + 0.75 * m["tick"]) * (0.35 + 0.65 * s.drive) * hush * alive)[:, None]

    # --- the stars, seen only through the window ---------------------------------------------------
    place = np.minimum((disc * SKY).astype(int), SKY - 1)
    star = m["stars"][m["lane"], place]
    twinkle = 0.72 + 0.28 * np.sin(1.7 * f.t + m["wink"][m["lane"], place])
    burn = (0.45 + 0.55 * h.level) * (1 - 0.35 * fast)
    rgb += c["silver"] * (star * twinkle * within * burn * m["deep"] * alive)[:, None]
    # thrown hard, the nights smear into four bright arms
    if fast > 0.05:
        arm = (disc * 4) % 1 if m["spin"][2] < 0 else 1 - (disc * 4) % 1
        sweep = np.clip(1 - arm / 0.42, 0, 1) ** 1.5 * within
        rgb += (c["silver"] * 0.55 + c["card"] * 0.5) * (sweep * fast * m["deep"] ** 2 * alive)[:, None]
    # the cut edge of the window
    if chorus < 0.9:
        rgb += c["silver"] * ((np.abs(m["off"] - m["open"]) < 0.008) * (1 - chorus) * 0.7 * alive)[:, None]

    # --- a fingertip on the edge of the wheel -------------------------------------------------------
    if chorus < 0.9:
        slide = min(1.0, m["push"] / 0.5)
        y = 0.12 - 0.40 * slide if m["push"] < 1.2 else -0.28 + 0.40 * min(1.0, (m["push"] - 1.2) / 1.5)
        tip = m["edge"] & (np.abs(g.y - y) < 0.09)
        rgb *= (1 - 0.9 * tip * (1 - chorus))[:, None]
        rgb += c["skin"] * (tip * (0.45 + 0.55 * (m["push"] < 0.8)) * (1 - chorus) * alive)[:, None]
    rgb *= s.light

    # --- the hero: the voice is a rose moon ----------------------------------------------------------
    sung = h.level if h.on else 0.4 * h.level
    m["moon"] += (sung - m["moon"]) * (1 - np.exp(-beats / 0.25))
    size = 0.30 + (0.24 + 0.22 * chorus) * m["moon"] + 0.10 * m["tick"] * chorus + 0.45 * m["settle"]
    moon = m["moon_gap"] < size
    halo = (np.abs(m["moon_gap"] - size - 0.14) < 0.035) * (0.5 * chorus + m["settle"])
    glow = alive * s.hero_light
    rgb *= (1 - moon)[:, None]
    rgb += c["rose"] * ((moon * (0.55 + 0.45 * m["moon"]) + 0.6 * halo) * glow)[:, None]
    rgb += c["silver"] * ((m["moon_gap"] < 0.45 * size) * 0.35 * m["moon"] * glow)[:, None]
    # and lies broken on the floor below
    pond = (m["pond_gap"] < 1.25 * size) & m["rung"]
    rgb += c["rose"] * (pond * (0.25 + 0.45 * m["moon"]) * glow)[:, None]
