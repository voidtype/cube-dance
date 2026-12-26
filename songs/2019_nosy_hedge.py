"""The hedge between two gardens. A clipped emerald wall fills the cube to waist height and a pair of nosy
white eyes keeps popping over it at a new post, once for each thing said, so the hedge shoots up just there
to shut them out. In the breakdown the hedge sinks and eyes stare from the dark all along the roof.
The drop: a clack of steel shears and the hedge shoots from the floor to the roof inside one beat, solid green now.
The eyes are enormous, white blocks a third of a post tall in a hole of their own, darting to another post on every
beat, and on each snare hot pink flowers burst open all over the leaves. Every eight bars the shears cut the hedge
into another silly shape: solid, chequered, a corkscrew, pom-poms. In the second drop there are two pairs of eyes and
the hedge parts like a curtain down one side of the garden, pink inside.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Claude VonStroke & Green Velvet - Mind Yo Bizness (Original Mix)", "artist": "", "bpm": 122.0,
        "seconds": 331}
SWATCHES = {"hedge": "#00803a", "deep": "#003c22", "trim": "#7dffa0", "eye": "#ffffff", "iris": "#ff9a1f",
            "steel": "#8fc4ff", "bloom": "#ff1478", "leaf": "#00c84a"}
KNOBS = {"eyes": Knob(1.0, 0, 1.5), "hedge": Knob(1.0, 0.2, 1.6)}
PADS = {"snip": Pad("fire", "steel"), "peek": Pad("fire", "eye"), "bloom": Pad("hold", "bloom")}
DART = (0, 2, 1, 3, 1, 0, 3, 2)  # the posts the eyes jump between, never the next one along for long


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    # Flowers: two on every rail and post, each just knows how far away every light is
    mids = [(p, q) for q in range(8) for p in range(q) if p ^ q in (1, 2, 4)]
    spots = np.array([cube.corner_xyz[p] + (cube.corner_xyz[q] - cube.corner_xyz[p]) * w for p, q in mids for w in (0.27, 0.73)])
    gap = np.linalg.norm(cube.xyz[:, None] - spots[None], axis=2)
    along = np.where(np.abs(x) < np.abs(z), x, z)  # along whichever roof rail this is
    side = np.where(np.abs(z) >= np.abs(x), np.where(z > 0, 0, 2), np.where(x > 0, 1, 3))
    leaf = (1.9 * (x + 1.1 * y + z) + 0.05 * np.sin(23 * (x - y + z)) + 7 * g.lane) % 1.0
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "at": g, "x": x, "y": y, "z": z, "bed": gap.argmin(axis=1), "gap": gap.min(axis=1).astype(np.float32), "bud": np.full(len(spots), 9.0),
            "crop": 0, "jump": 0, "shot": 9.0,
            "along": along, "side": side, "roof": y > 0.9, "clump": (leaf < 0.44) | g.post, "body": g.post | g.corner | (g.up < 0.14) & (np.abs(np.abs(along) - 0.62) < 0.40) | (g.up > 0.95) & (np.abs(along) > 0.5), "leaf": leaf.astype(np.float32),
            "wall": np.full(4, -0.55), "where": 0, "open": 0.0, "look": 0.0, "goal": 0.0, "moved": 9.0, "said": 0,
            "snip": 9.0, "act": -1, "wild": False, "tick": 0, "flash": 0.0, "bump": 0.0, "stare": 0.0, "blink": 9.0}


def shears(rgb, m, c):
    """Two steel blades that shut on the beat."""
    if m["snip"] < 1.3:
        x, y = m["x"], m["y"]
        a = 1.05 * (1 - np.clip(m["snip"] / 0.45, 0, 1) ** 2)
        blade = np.minimum(np.abs(np.cos(a) * y - np.sin(a) * x), np.abs(np.cos(a) * y + np.sin(a) * x)) < 0.075
        rgb += c["steel"] * (blade * 1.2 * np.clip((1.3 - m["snip"]) / 0.6, 0, 1))[:, None]


def jungle(f, rgb, m, s, shape, b, alive):
    """The drop: a solid hedge to the roof, pink flowers on the snares, and great white eyes jumping about in it."""
    c, k, g, ear, y = f.colour, f.knob, m["at"], s.ear, m["y"]
    m["shot"] += b
    if ear.beat and m["shot"] > 0.6:
        m["jump"] += 1
        m["blink"] = 0.0 if m["jump"] % 13 == 0 else m["blink"]
    q, tick = g.quarter, m["tick"]
    # From the floor to the roof in one beat, at full brightness from the first frame
    top = -0.95 + 2.6 * min(1.0, 0.30 + 0.85 * m["shot"]) if m["shot"] < 1 else 1.6
    green = y < top
    if m["shot"] > 4:
        if shape == 0:  # clipped into tall and short, and every bar they swap
            green = green & (y < np.where((q + tick // 4) % 2, 1.6, -0.35))
        elif shape == 1:
            green = green & ((np.floor((y + 1.35) / 0.68) + np.floor((m["along"] + 1.35) / 0.9) + q + tick // 2) % 2 < 1)
        elif shape == 2:
            green = green & ((2 * g.around + 1.5 * g.up - tick / 8) % 1.0 < 0.50)
        elif shape == 3:
            ball = np.abs((g.up * 2 + 0.5 * (q % 2) + 0.25 * (tick // 2)) % 1.0 - 0.5)
            green = green & np.where(g.post, ball < 0.30, np.abs(m["along"]) < 0.70)
    part = 0.0
    if s.drops >= 2:  # the curtain down one side: opens over a bar, stays a bar, shuts again
        p = s.since % 16
        part = 1.0 if s.since < 12 else float(np.clip(min(p, 14 - p) / 2, 0, 1))
        side = (0, 1)[int(s.since // 16) % 2]
        inside = (m["side"] == side) & (np.abs(m["along"]) < 1.05 * part) & ~g.post
        green = green & ~inside
    # solid blocks of box hedge, not dashes: whole posts, fat clumps on the floor, a clipped edge on the roof
    level = alive * k["hedge"] * (0.95 + 0.35 * m["bump"])
    rgb += c["leaf"] * ((green & m["body"]) * level)[:, None]
    if m["shot"] < 1.2:  # the growing edge
        rgb += c["trim"] * ((np.abs(y - top) < 0.10) * 1.1)[:, None]
    if part:  # flowers grow thick inside it
        rgb += c["bloom"] * (inside * (np.abs(np.abs(m["along"]) - 1.05 * part) < 0.30) * 1.1 * alive)[:, None]
    # Each snare opens five more
    if ear.snap or f.pad["bloom"].held and ear.beat or m["shot"] <= b:
        n = len(m["bud"])
        for j in range(5):
            m["bud"][(m["crop"] * 7 + j * 5) % n] = 0.0
        m["crop"] += 1
    m["bud"] += b
    age = m["bud"][m["bed"]]
    size = 0.36 * (1 - np.exp(-age / 0.18)) * (age < 2.2) * np.clip((2.4 - age) / 0.8, 0, 1)
    petal = m["gap"] < size
    rgb[petal] = c["bloom"] * 1.15 * alive
    rgb[m["gap"] < 0.24 * size] = c["trim"] * alive
    # The eyes, each in a clean hole, sliding a little as they stare
    see = k["eyes"] * s.hero_light * alive * 1.2
    here = [DART[m["jump"] % 8]] + ([(DART[m["jump"] % 8] + 2) % 4] if s.drops >= 2 else [])
    lid = 0.15 if m["blink"] < 0.25 else 1.0
    for n, j in enumerate(here):
        mid = (0.42, -0.18, 0.55, 0.10)[(m["jump"] + n) % 4]
        off = y - mid
        mine = (g.post | g.corner) & (q == j)
        rgb[mine & (np.abs(off) < 0.62)] = 0.0
        white = mine & (np.abs(off) < 0.45 * lid)
        pupil = np.abs(off - 0.20 * m["look"]) < 0.10
        rgb[white] = c["eye"] * see
        rgb[white & pupil] = c["iris"] * 0.55 * see
    rgb *= s.light if s.since > 2 else 1.0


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
        if s.drop or not m["wild"]:
            m["shot"], m["jump"] = 0.0, 0
    elif wild and not m["wild"]:
        m["shot"] = 0.0
    m["wild"] = wild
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
            m["open"] = 0.0
    m["look"] += (m["goal"] - m["look"]) * (1 - np.exp(-b / 0.10))
    wide = max(h.shine, 0.55 if m["moved"] < 1.5 else 0.0)
    m["open"] += (wide - m["open"]) * (1 - np.exp(-b / (0.08 if wide > m["open"] else 0.35)))
    lid = m["open"] * (0.15 if m["blink"] < 0.22 else 1.0)

    if wild:
        jungle(f, rgb, m, s, shape, b, max(0.7, alive))
        m["wall"][:], m["open"] = 0.6, 0.0  # when it's over it sinks back from there
        shears(rgb, m, c)
        f.light("snip", c["steel"], 1.0 if m["snip"] < 1 else 0.3)
        return

    # --- the hedge ---------------------------------------------------------------------------
    q = g.quarter
    base = -0.95 if calm > 0.6 else -0.45 + 0.18 * min(3, s.opened // 32)
    want = np.full(4, base)
    want[m["where"]] += 0.75 * np.clip((m["moved"] - 1.0) / 1.0, 0, 1) * (calm < 0.6)
    m["wall"] += (want - m["wall"]) * (1 - np.exp(-b / 0.5))
    top = m["wall"][q] + 0.05 * m["bump"] * s.drive
    green = y < top
    level = alive * k["hedge"] * (0.75 + 0.35 * m["bump"] * s.drive - 0.25 * calm)
    rgb += c["hedge"] * (green * m["clump"] * level)[:, None]
    rgb += c["deep"] * (green * ~m["clump"] * 0.40 * level)[:, None]
    rgb += c["trim"] * ((np.abs(y - top) < 0.045) * g.post * 0.6 * alive * (0.4 + 0.6 * s.drive))[:, None]
    if f.pad["bloom"].held:  # flowers, open on the claps
        rgb += c["bloom"] * (green * (m["leaf"] > 0.80) * alive * (0.5 + 0.8 * ear.crack))[:, None]
    shears(rgb, m, c)
    rgb *= s.light

    # --- the eyes ------------------------------------------------------------------------------
    see = k["eyes"] * s.hero_light * alive * 1.15
    if calm < 0.6:  # over the hedge, one post at a time
        here = g.post & (q == m["where"]) if m["moved"] < 9 else np.zeros_like(g.post)
        off = y - (m["wall"][m["where"]] + 0.42)
        tall = 0.32 * lid
        ball = here & (np.abs(off) < tall)
        pupil = np.abs(off - 0.13 * m["look"]) < 0.06
        rgb *= (1 - (here & (np.abs(off) < 0.36)))[:, None]
        rgb += c["eye"] * ((ball & ~pupil) * see)[:, None]
    m["stare"] += (min(1.0, s.calm / 10) * (calm > 0.6) - m["stare"]) * (1 - np.exp(-b / 0.8))
    if m["stare"] > 0.03:  # pairs in the dark, more of them as it goes on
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
