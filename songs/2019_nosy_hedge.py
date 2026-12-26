"""The hedge between two gardens. A clipped emerald wall fills the cube to waist height and a pair of nosy
white eyes keeps popping over it at a new post, once for each thing said, so the hedge shoots up just there
to shut them out. In the breakdown the hedge sinks and eyes stare from the dark all along the roof.
The drop: a clack of steel shears, the hedge leaps to the ceiling, and one small square hole opens in a
corner with an eye already in it. Every eight bars the shears cut the hedge into another silly shape:
solid, chequered, a corkscrew, pom-poms. By the second drop it's in pink flower and there are two holes.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Claude VonStroke & Green Velvet - Mind Yo Bizness (Original Mix)", "artist": "", "bpm": 122.0,
        "seconds": 331}
SWATCHES = {"hedge": "#00803a", "deep": "#003c22", "trim": "#7dffa0", "eye": "#ffffff", "iris": "#ff9a1f",
            "steel": "#8fc4ff", "bloom": "#ff2f86"}
KNOBS = {"eyes": Knob(1.0, 0, 1.5), "hedge": Knob(1.0, 0.2, 1.6)}
PADS = {"snip": Pad("fire", "steel"), "peek": Pad("fire", "eye"), "bloom": Pad("hold", "bloom")}
HOLES = (7, 3, 6, 7, 2, 3, 7, 6)  # corners the hole opens in, the ones in front most often


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    square = [np.abs(cube.xyz - c).max(axis=1) for c in cube.corner_xyz]
    along = np.where(np.abs(x) < np.abs(z), x, z)  # along whichever roof rail this is
    side = np.where(np.abs(z) >= np.abs(x), np.where(z > 0, 0, 2), np.where(x > 0, 1, 3))
    leaf = (1.9 * (x + 1.1 * y + z) + 0.05 * np.sin(23 * (x - y + z)) + 7 * g.lane) % 1.0
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "at": g, "x": x, "y": y, "z": z, "square": square,
            "along": along, "side": side, "roof": y > 0.9, "clump": leaf < 0.44, "leaf": leaf.astype(np.float32),
            "wall": np.full(4, -0.55), "where": 0, "open": 0.0, "look": 0.0, "goal": 0.0, "moved": 9.0, "said": 0,
            "hole": 0, "snip": 9.0, "act": -1, "tick": 0, "flash": 0.0, "bump": 0.0, "stare": 0.0, "blink": 9.0}


def render(f, rgb):
    m, c, k = f.state, f.colour, f.knob
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, x, y, z = s.ear, m["x"], m["y"], m["z"]
    b = f.dt / s.span
    if f.discontinuity:
        m.update(open=0.0, snip=9.0, act=-1)
        m["wall"][:] = -0.55
    alive = min(1.0, 4 * f.energy)
    storm = s.storm if s.drops else 0.0
    wild = storm > 0.4
    calm = 1 - s.drive
    shape = (s.scene + s.drops - 1) % 4 if wild else 0

    # --- things that happen --------------------------------------------------------------
    if s.drop or f.pad["snip"].pressed or wild and m["act"] not in (-1, shape):
        m["snip"] = 0.0
    m["act"] = shape if wild else -1
    m["snip"] += b
    m["moved"] += b
    m["blink"] += b
    if ear.beat:
        m["tick"] += 1
        m["bump"] = 1.0
        if m["tick"] % 7 == 0:
            m["blink"] = 0.0
    m["bump"] *= np.exp(-b / 0.25)
    if h.note or f.pad["peek"].pressed:
        m["said"] += 1
        m["goal"] = (-1, 1, 0.3, -0.6, 1, 0)[m["said"] % 6]
        if m["moved"] > (3.5 if wild else 1.8):
            m["moved"] = 0.0
            m["where"] = (m["where"] + (1, 2, 1, 3)[m["said"] % 4]) % 4
            m["hole"] += 1
            m["open"] = 0.0
    m["look"] += (m["goal"] - m["look"]) * (1 - np.exp(-b / 0.10))
    wide = max(h.shine, 0.55 if m["moved"] < 1.5 else 0.0, 0.5 * wild)
    m["open"] += (wide - m["open"]) * (1 - np.exp(-b / (0.08 if wide > m["open"] else 0.35)))
    lid = m["open"] * (0.15 if m["blink"] < 0.22 else 1.0)

    # --- the hedge ---------------------------------------------------------------------------
    q = g.quarter
    base = -0.95 if calm > 0.6 else -0.45 + 0.18 * min(3, s.opened // 32)
    want = np.full(4, base)
    if not wild:
        want[m["where"]] += 0.75 * np.clip((m["moved"] - 1.0) / 1.0, 0, 1) * (calm < 0.6)
    else:
        want[:] = 1.6
    m["wall"] += (want - m["wall"]) * (1 - np.exp(-b / (0.12 if wild else 0.5)))
    top = m["wall"][q] + 0.05 * m["bump"] * s.drive
    green = y < top
    if wild and shape == 1:
        green = green & ((np.floor((y + 1.35) / 0.68) + np.floor((m["along"] + 1.35) / 0.9) + q + m["tick"] // 4) % 2 < 1)
    elif wild and shape == 2:
        green = green & ((2 * g.around + 1.5 * g.up - m["tick"] / 8) % 1.0 < 0.42)
    elif wild and shape == 3:
        ball = np.abs((g.up * 2 + 0.5 * (q % 2) + 0.25 * (m["tick"] // 2)) % 1.0 - 0.5)
        green = green & np.where(g.post, ball < 0.27, np.abs(m["along"]) < 0.62)
    dark = 1.0
    if wild:  # the hole, cut square out of everything
        holes = [HOLES[m["hole"] % 8]] + ([HOLES[(m["hole"] + 3) % 8]] if s.drops >= 2 else [])
        size = 0.74 * min(1.0, 5 * m["moved"])
        for i in holes:
            green = green & (m["square"][i] > size)
    level = alive * k["hedge"] * (0.75 + 0.35 * m["bump"] * s.drive - 0.25 * calm)
    rgb += c["hedge"] * (green * m["clump"] * level)[:, None]
    rgb += c["deep"] * (green * ~m["clump"] * 0.40 * level)[:, None]
    if not wild:
        rgb += c["trim"] * ((np.abs(y - top) < 0.045) * g.post * 0.6 * alive * (0.4 + 0.6 * s.drive))[:, None]
    bloom = max(1.0 * f.pad["bloom"].held, storm * (s.drops >= 2))
    if bloom > 0.05:  # flowers, open on the claps
        rgb += c["bloom"] * (green * (m["leaf"] > 0.80) * bloom * alive * (0.5 + 0.8 * ear.crack))[:, None]
    if wild:  # sharp fresh edges round the hole
        for i in holes:
            rgb += c["trim"] * ((np.abs(m["square"][i] - size - 0.03) < 0.035) * 0.9 * alive)[:, None]

    # --- the shears: two steel blades that shut on the beat ------------------------------------
    if m["snip"] < 1.3:
        shut = np.clip(m["snip"] / 0.45, 0, 1)
        a = 1.05 * (1 - shut**2)
        blade = np.minimum(np.abs(np.cos(a) * y - np.sin(a) * x), np.abs(np.cos(a) * y + np.sin(a) * x)) < 0.075
        fade = np.clip((1.3 - m["snip"]) / 0.6, 0, 1)
        rgb *= (1 - 0.7 * fade)
        rgb += c["steel"] * (blade * 1.2 * fade)[:, None]
    rgb *= s.light

    # --- the eyes ------------------------------------------------------------------------------
    see = k["eyes"] * s.hero_light * alive * 1.15
    if wild:
        for j, i in enumerate(holes):
            d = m["square"][i]
            corner = f.cube.corner_xyz[i]
            up = y - corner[1]
            ball = (d < 0.52) * (np.abs(up) < 0.42 * max(0.12, min(1.0, 0.35 + lid)) + 0.02)
            slide = (x - corner[0]) * np.sign(corner[2]) - (z - corner[2]) * np.sign(corner[0])
            pupil = np.abs(slide - 0.20 * m["look"]) < 0.10
            rgb *= (1 - (d < 0.62))[:, None]
            rgb += (c["eye"] * (ball * ~pupil)[:, None] + c["iris"] * (ball * pupil * 0.9)[:, None]) * see
    elif calm < 0.6:  # over the hedge, one post at a time
        here = g.post & (q == m["where"]) if m["moved"] < 9 else np.zeros_like(g.post)
        off = y - (m["wall"][m["where"]] + 0.30)
        tall = 0.20 * lid
        ball = here & (np.abs(off) < tall)
        pupil = np.abs(off - 0.09 * m["look"]) < 0.045
        rgb *= (1 - (here & (np.abs(off) < 0.24)))[:, None]
        rgb += c["eye"] * ((ball & ~pupil) * see)[:, None]
    m["stare"] += (min(1.0, s.calm / 10) * (calm > 0.6) - m["stare"]) * (1 - np.exp(-b / 0.8))
    if m["stare"] > 0.03 and not wild:  # pairs in the dark, more of them as it goes on
        many = min(4, 1 + int(s.calm // 16))
        for j in range(many):
            wall = (m["where"] + j) % 4 if j else m["where"]
            mid = 0.42 * ((m["said"] + j) % 3 - 1)
            open_ = max(0.25, lid) if j == 0 else (0.1 if (m["tick"] + 3 * j) % 9 == 0 else 0.75)
            u = np.abs(m["along"] - mid) - 0.27
            pupil = np.abs(u * np.sign(m["along"] - mid) - 0.09 * m["look"]) < 0.05
            ball = m["roof"] & (m["side"] == wall) & (np.abs(u) < 0.05 + 0.13 * open_)
            rgb += c["eye"] * ((ball & ~pupil) * see * m["stare"] * (0.35 + 0.65 * open_))[:, None]
    f.light("snip", c["steel"], 1.0 if m["snip"] < 1 else 0.3)
