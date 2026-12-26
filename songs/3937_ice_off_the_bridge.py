"""A great bridge shrugging off last night's ice. The front posts are its towers, the top rail its cable
and the bottom rail its deck, all furred in lumpy pale blue. Every clap lets a steel collar go at the top:
it whizzes along the cable and down a tower, left then right, and the ice pops off behind it in chunks
that fall and bounce on the deck, leaving hot cherry red. The voice is a pink line opening along the deck.
Kicks shove the towers. The ice creeps back in the verses. The drop lets every collar go at once: it all
flies off, and the bare bridge wiggles from tower to tower.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Shake It Off", "artist": "Taylor Swift", "bpm": 160.0, "seconds": 219}
SWATCHES = {"ice": "#3c94ff", "cherry": "#ff1024", "coral": "#ff6a4a", "steel": "#fff4e6", "pink": "#ff4fa8"}
COLLARS, CHUNKS = 6, 24


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # Once round the bridge clockwise from the top left: cable 0-1, right tower 1-2, deck 2-3, left tower 3-4
    a, b = x / 2.7 + 0.5, y / 2.7 + 0.5
    lap = np.where(np.abs(y) >= np.abs(x), np.where(y > 0, a, 3 - a), np.where(x > 0, 2 - b, 3 + b)) % 4
    lump = sum(np.sin(p[0] * x + p[1] * y + p[2] * z + p[3]) for p in cube.rng.uniform(-9, 9, (7, 4))) / 3.5
    near = np.flatnonzero(z > 0.6)
    return {"hero": Hero("voice"), "score": Score(), "at": Place(cube), "x": x, "y": y,
            "lap": lap.astype(np.float32), "back": ((1 - lap) % 4).astype(np.float32),
            "cross": ((np.maximum(np.abs(x), np.abs(y)) - 1.16) / 0.19).astype(np.float32),
            "lump": (0.5 + 0.5 * lump).astype(np.float32), "ice": np.ones(cube.n, np.float32),
            "tower": (np.abs(x) > 0.96) & (np.abs(z) > 0.9), "deck": (y < -0.96) & (z > 0.9),
            "front": (0.55 + 0.45 * np.clip(z + 0.5, 0, 1)).astype(np.float32),
            "near": near, "nx": x[near], "ny": y[near],
            "collar": np.full(COLLARS, 9.0), "way": np.zeros(COLLARS, int), "next": 0, "beats": 0.0, "wag": 0.0,
            "cx": np.zeros(CHUNKS), "cy": np.full(CHUNKS, -9.0), "vx": np.zeros(CHUNKS), "vy": np.zeros(CHUNKS),
            "age": np.full(CHUNKS, 99.0), "chunk": 0, "rng": cube.rng}


def spot(way, p):
    """Where a collar is on the front, in metres."""
    x, y = (-1.16 + 2.32 * p, 1.16) if p < 1 else (1.16, 1.16 - 2.32 * (p - 1))
    return (-x if way else x), y


def throw(m, x, y, count):
    for _ in range(count):
        i, r = m["chunk"] % CHUNKS, m["rng"].random(3)
        m["chunk"] += 1
        m["cx"][i], m["cy"][i] = x + 0.3 * (r[0] - 0.5), y
        m["vx"][i], m["vy"][i], m["age"][i] = 0.9 * (r[1] - 0.5), 0.5 * r[2], 0.0


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    ice, lap = m["ice"], m["lap"]
    build = float(np.clip(s.togo / 8, 0, 1))
    fresh = float(np.exp(-s.since / 12))
    if f.discontinuity:
        m["collar"][:], m["age"][:] = 9.0, 99.0
    m["beats"] += step

    # Collars: one a clap, from alternate ends. All of them on the drop
    if s.drop:
        ice[:] = 0
        for i in range(COLLARS):
            m["collar"][i], m["way"][i] = -0.25 * (i // 2), i % 2
        for x in np.linspace(-1.2, 1.2, 12):
            throw(m, x, 1.2, 2)
    elif ear.snap:
        i = m["next"] % COLLARS
        m["collar"][i], m["way"][i] = 0.0, m["next"] % 2
        m["next"] += 1
    shine = np.zeros_like(ice)
    for i in np.flatnonzero(m["collar"] < 2.2):
        p0 = m["collar"][i]
        p1 = m["collar"][i] = p0 + step * 1.1
        path = m["back"] if m["way"][i] else lap
        ice[(path > p0 - 0.06) & (path < p1 + 0.02) & (path < 2.05)] = 0
        shine = np.maximum(shine, np.clip((0.09 - np.abs(path - p1)) / 0.02, 0, 1))
        if int(max(p0, 0) * 4) != int(max(p1, 0) * 4) and p1 < 2:
            throw(m, *spot(m["way"][i], max(p1, 0)), 2)
    ice += (1 - 0.9 * s.storm - ice) * (1 - np.exp(-step / 5))

    # Fat, dull ice, and the bare bridge wiggling where it's gone
    fur = np.clip((ice * (0.35 + m["lump"]) - 0.62) / 0.08, 0, 1)
    rgb += (fur * m["front"] * (0.32 + 0.4 * m["lump"]) * (0.3 + 0.7 * build))[:, None] * c["ice"]
    m["wag"] = max(m["wag"] * np.exp(-step / 0.8), 0.9 * ear.thump * s.drive, 0.8 * fresh)
    wave = m["wag"] * 0.65 * np.sin(TAU * (1.5 * lap - m["beats"] / 2))
    off = np.abs(m["cross"] - wave)
    bare = (1 - ice) * (1 - fur) * m["front"]
    strand = np.clip((0.32 + 0.3 * fresh + 0.24 * s.storm - off) / 0.12, 0, 1) * bare
    core = np.clip((0.3 - off) / 0.1, 0, 1) * bare
    rgb += (strand * (0.7 + 0.3 * ear.thump) * (0.4 + 0.6 * build))[:, None] * c["cherry"]
    rgb += (core * (0.35 * s.storm + 0.4 * fresh))[:, None] * c["coral"]
    shove = m["tower"] & (m["y"] < -1.35 + 2.5 * ear.thump * (0.3 + 0.7 * s.drive))
    rgb[shove] += 0.6 * ear.thump * c["cherry"]

    # Chunks fall and bounce on the deck
    m["age"] += step
    m["vy"] -= 7 * f.dt
    m["cx"] += m["vx"] * f.dt
    m["cy"] += m["vy"] * f.dt
    hit = (m["cy"] < -1.2) & (m["age"] < 6)
    m["cy"][hit], m["vy"][hit] = -1.2, np.abs(m["vy"][hit]) * 0.55
    live = np.flatnonzero(m["age"] < 6)
    if len(live):
        gap = np.hypot(m["nx"][:, None] - m["cx"][live].astype(np.float32), m["ny"][:, None] - m["cy"][live].astype(np.float32))
        bit = (np.clip((0.15 - gap) / 0.04, 0, 1) * np.clip(1 - m["age"][live] / 6, 0, 1).astype(np.float32)).max(axis=1)
        rgb[m["near"]] += bit[:, None] * (0.75 * c["ice"] + 0.25 * c["steel"])
    rgb *= s.light

    # The heroes: the voice along the deck, and the collars
    line = m["deck"] & (np.abs(m["x"]) < 0.15 + 1.25 * h.level * h.shine)
    rgb[line] = c["pink"] * (0.35 + 0.65 * h.level) * s.hero_light
    rgb *= (1 - shine)[:, None]
    rgb += (shine * s.hero_light)[:, None] * c["steel"]
