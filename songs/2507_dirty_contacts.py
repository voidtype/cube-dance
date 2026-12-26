"""A game cartridge with dirty contacts. A tidy grid of cyan squares loads tile by tile while one small white
hero hops round the front of the frame, a tile for every note of the siren. In the breakdown somebody pulls the cartridge
out: black, a breath, dust blown across. Every kick of the drop tears the level at another height and shunts everything
above it sideways, every snare repeats the same wrong slab of magenta wall, and the hero runs in all the pieces.
Each drop goes back in worse: first rows slip, then columns too, then the colours themselves are swapped."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Warp 1.9 (grid fkd)", "artist": "The Bloody Beetroots", "bpm": 130, "seconds": 202}
SWATCHES = {"cyan": "#00d8ff", "deep": "#0048c8", "wall": "#ff0a9c", "hero": "#ffffff", "dust": "#c09a70"}
TILE = 2.7 / 7  # seven tiles to an edge, one tile thick
ROUND = 28


def setup(cube):
    x, y, z = cube.xyz.T
    at, rng = Place(cube), cube.rng
    # Position round the four faces in tiles. The front is 0 to 7, left to right.
    u = np.select([z >= np.abs(x), x > np.abs(z), -z >= np.abs(x)],
                  [(x + 1.35) / TILE, 7 + (1.35 - z) / TILE, 14 + (1.35 - x) / TILE], 21 + (z + 1.35) / TILE)
    u = np.clip(u, 0, 27.999)
    v = np.clip((y + 1.35) / TILE, 0, 6.999)
    row, col, here = v.astype(int), u.astype(int), u.astype(int) % 7
    # Each face's rim as one loop of 24 tiles: floor, right post, ceiling, left post
    loop = np.select([row == 0, here == 6, row == 6], [here, 6 + row, 18 - here], 24 - row) % 24
    upright = at.post
    square = np.where(upright, np.abs(v % 1 - 0.5) < 0.40, np.abs(u % 1 - 0.5) < 0.40) | at.corner
    # The level: how early each tile appears, and what it's made of (0 cyan, 1 deep blue, 2 magenta wall)
    early = rng.random((7, ROUND))
    kind = (rng.random((7, ROUND)) < 0.35).astype(int)
    for c in range(3, ROUND, 7):
        kind[:, c:c + 2] = 2
        early[:, c:c + 2] = 0.25 + 0.4 * early[:, c:c + 2]
    return {"hero": Hero("lead", 330, 1300), "score": Score(), "at": at, "u": u, "v": v, "row": row, "col": col,
            "loop": loop, "square": square, "front": z > 0.9, "early": early, "kind": kind,
            "load": rng.permutation(24)[loop] / 24, "slip": np.zeros(7), "to": np.zeros(7), "sink": np.zeros(ROUND, int),
            "scroll": 0, "q": 0, "tail": 9.0, "slab": 0, "slab_for": 9.0, "cut": 3, "cut_for": 9.0, "wind": 0.0, "scene": -1}


def render(f, rgb):
    m, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, rng, beats = s.ear, f.cube.rng, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    worse = min(3, s.drops)
    if f.discontinuity:
        m["to"][:] = m["slip"][:] = 0
        m["sink"][:] = 0
    m["tail"] += beats
    m["slab_for"] += beats
    m["cut_for"] += beats
    m["wind"] += beats * 0.35
    playing = s.drive > 0.5
    if s.drop or s.scene != m["scene"]:  # a fresh part of the level, tidy for a moment
        m["scene"] = s.scene
        m["to"][:] = 0
        m["sink"][:] = 0
        m["scroll"] += 5
    if ear.beat and playing:
        m["scroll"] += 1
    if ear.kick and playing:
        m["cut"], m["cut_for"] = (m["cut"] + int(rng.integers(2, 5))) % 6 + 1, 0.0
        if s.storm > 0.3 or s.opened > 32:
            m["to"][m["cut"]:] += int(rng.choice([-2, -1, 1, 2]))
            if worse >= 2:  # columns slip down as well
                a = int(rng.integers(0, 6))
                m["sink"][[a, (a + 7) % ROUND, (a + 21) % ROUND]] += 1
    if ear.snap and playing and m["slab_for"] > 0.9:
        m["slab"], m["slab_for"] = (m["slab"] + int(rng.integers(2, 4))) % 5, 0.0
    m["slip"] += (m["to"] - m["slip"]) * (1 - np.exp(-f.dt / 0.035))

    # --- the level ---------------------------------------------------------------------
    row, col = m["row"], m["col"]
    look = (m["u"] + m["slip"][row] + m["scroll"]).astype(int) % ROUND
    down = (row + m["sink"][col]) % 7
    kind, early = m["kind"][down, look], m["early"][down, look]
    if worse >= 3 and s.scene % 2:
        kind = (kind + 2) % 3
    many = 0.17 + 0.10 * s.drive + 0.13 * s.storm
    on = early < many * np.where(m["front"], 1.0, 0.65)
    if not s.drops:
        on &= m["load"] < 0.25 + s.opened / 36  # loading
    if s.togo < 8 and s.since > 20:  # the picture drops out tile by tile before a drop
        on &= m["load"] < 0.10 + 0.075 * s.togo
    tone = np.stack((c["cyan"], c["deep"] * 1.1, c["wall"]))[kind]
    glow = (0.34 + 0.26 * s.storm + 0.34 * ear.thump * s.drive) * (0.25 + 0.75 * s.drive)
    rgb += tone * (on * m["square"] * glow * alive)[:, None]
    # The same slab of wall, over and over, wherever the snare puts it
    if m["slab_for"] < 1.0 and playing:
        slab = (col % 7 >= m["slab"]) & (col % 7 < m["slab"] + 2) & m["square"] & (m["front"] | (worse > 1))
        power = s.drive * alive * (0.35 + 0.65 * s.storm) * (1 - 0.6 * m["slab_for"])
        rgb[slab] = c["wall"] * power
    # The tear itself, a bright cut across the posts
    if m["cut_for"] < 0.6 and playing:
        cut = (np.abs(m["v"] - m["cut"]) < 0.13) & g.post
        rgb[cut] = c["hero"] * (0.8 * alive * (1 - m["cut_for"]))

    # --- cartridge out: dust blown across the front ----------------------------------------
    out = (1 - s.drive) * min(1.0, s.calm / 4) * alive
    if out > 0.02:
        rgb *= 1 - 0.75 * out
        gust = (g.x * 0.45 + 0.13 * np.sin(4 * g.y + m["wind"]) - m["wind"] + 0.45 * g.grain) % 1.0
        puff = np.clip(1 - gust / (0.16 + 0.22 * ear.voice), 0, 1) * (0.35 + 0.65 * (g.grain * 7 % 1))
        rgb += c["dust"] * (puff * out * np.where(m["front"], 0.75, 0.3))[:, None]
    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the hero, in every piece ------------------------------------------------------------
    if h.note or ear.beat and playing:
        m["q"] = (m["q"] + 1) % 24
        m["tail"] = 0.0
    copies = 3 if s.storm > 0.6 and s.drops else 2 if s.drops or s.opened > 32 else 1
    gap = (m["q"] - m["loop"] + (m["to"][row] if copies == 3 else 0)) % (24 // copies)
    body = np.where(gap == 0, 1.0, np.where(gap == 1, 0.4 * np.exp(-m["tail"] / 0.3), 0.0))
    body = body * np.where(m["front"], 1.0, 0.0) * alive * s.hero_light
    body = body * (0.65 + 0.35 * max(h.shine, ear.thump))
    rgb *= (1 - np.clip(body * 1.5, 0, 1))[:, None]
    rgb += c["hero"] * body[:, None]
