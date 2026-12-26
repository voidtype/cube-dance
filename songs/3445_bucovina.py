"""A painted egg from Bucovina. Lines of clear wax are drawn on the bare frame: crosses, ladders and fir combs,
a stroke for every note. Then the egg goes into the dye, straw yellow and then brick red, climbing the posts to a flat
waterline that jumps with every kick, and black drinks it all in the breakdown. The drop is the candle: one
flame races round the front, wax runs off in beads, and the whole pattern stands there in ivory, yellow and red, turning on
the lathe a notch a beat with its belts going opposite ways. Each later drop turns and colours it another way."""
from types import SimpleNamespace

import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "19. Drop Department & SuitStatic - Bucovina", "artist": "", "bpm": 125.0, "seconds": 272}
SWATCHES = {"wax": "#fff0cc", "straw": "#ffc21a", "brick": "#e02a0c", "black": "#2a0a2c", "flame": "#ff7a14"}


def setup(cube):
    whole = Place(cube)
    here = np.flatnonzero(whole.z > -0.7)            # the crowd's side and the two flanks; the back stays dark
    g = SimpleNamespace(**{k: getattr(whole, k)[here] for k in ("x", "y", "z", "corner", "post", "grain")})
    x, y, z = g.x, g.y, g.z
    flat = np.abs(y) >= np.abs(x)
    loop = np.where(flat, np.where(y < 0, x, 4 - x), np.where(x > 0, 2 + y, 6 - y)).astype(np.float32)
    level = (np.abs(y) > 0.7) & ~g.corner           # the rails
    girdle = np.where(np.abs(z) > np.abs(x), x * np.sign(z), -z * np.sign(x)).astype(np.float32)  # along a rail, going round
    return {"hero": Hero("lead", 380, 950), "score": Score(), "here": here, "at": g, "loop": loop, "front": z > 0.7,
            "level": level, "post": g.post, "girdle": girdle, "belt": np.where(y > 0, 1.0, -1.0).astype(np.float32),
            "rim": np.where(level, np.abs(y) > 0.86, np.abs(x) > 0.86), "face": z > 0.86,
            "drawn": 0.0, "water": -1.2, "dip": 0.0, "turn": 0.0, "goal": 0.0, "climb": 0.5, "stroke": 0.0, "mark": 0,
            "thud": 0.0, "clap": 0.0, "melt": 99.0, "beads": [], "wash": 0.0}


def motifs(u, rim, kind):
    """Bold folk marks on two lines: 0 a cross, 1 a ladder, 2 a fir comb, 3 a zigzag. u counts marks."""
    p = u % 1.0
    if kind == 0:
        arm = np.abs(p - 0.5)
        return np.where(rim, (arm < 0.10) | (arm > 0.40), (arm > 0.14) & (arm < 0.34))
    if kind == 1:
        return p < 0.34
    if kind == 2:
        return np.where(rim, True, (p * 2) % 1.0 < 0.36)
    return np.where(rim, p < 0.5, p >= 0.5)


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        m["beads"], m["melt"], m["drawn"] = [], 99.0, 0.0
    alive = min(1.0, 3 * f.energy)
    busy, storm = s.drive * alive, s.storm
    g, loop, front, rim = m["at"], m["loop"], m["front"], m["rim"]
    ways = max(0, s.drops - 1) % 3

    beat = ear.beat and s.drive > 0.4
    m["thud"] = 1.0 if beat else m["thud"] * np.exp(-b / 0.45)
    m["clap"] = 1.0 if ear.snap and s.drive > 0.4 and m["clap"] < 0.3 else m["clap"] * np.exp(-b / 0.45)
    if beat:
        m["goal"] += 1.0 if ways != 1 else -1.0
    m["turn"] += (m["goal"] - m["turn"]) * (1 - np.exp(-b / 0.13))
    if h.note:
        m["mark"] += 1
        m["stroke"] = 1.0
        m["climb"] = float(np.clip(0.5 + 2.2 * (h.pitch - 0.5), 0, 1))
        m["drawn"] = m["drawn"] + 0.18
    m["stroke"] *= np.exp(-b / (1.2 if h.on else 0.4))
    m["drawn"] += b * 0.16
    if s.drop:
        m["melt"] = 0.0
        m["beads"] = [(float(a), float(v)) for a, v in zip(f.cube.rng.random(14) * 8, f.cube.rng.random(14))]
    m["melt"] = min(99.0, m["melt"] + b)

    ink = {k: np.zeros(len(loop), np.float32) for k in ("wax", "straw", "brick", "flame")}
    out = np.zeros((len(loop), 3), np.float32)
    # --- the pattern: crosses round the top belt, a zigzag below, fir combs and ladders up the posts
    turn = m["turn"] * 0.5
    ring = m["girdle"] * 1.5
    comb = g.y * 2.5
    top, low = m["belt"] > 0, m["belt"] < 0
    kinds = ((0, 3, 2), (3, 0, 1), (1, 1, 0))[(ways + s.scene) % 3 if storm > 0.4 else (s.opened // 32) % 3]
    pat = np.where(m["level"], np.where(top, motifs(ring - turn, rim, kinds[0]), motifs(ring + turn, rim, kinds[1])),
                   motifs(comb - (turn if ways == 1 else 0.0), rim, kinds[2])) & ~g.corner
    star = g.corner
    size = np.where(front, 1.0, 0.60).astype(np.float32)

    # --- wax on the bare frame, drawn by a hot pen that goes round the front
    calm = 1 - storm
    head = m["drawn"] % 16
    line = np.where(head < 8, loop + 1 < head, loop + 1 > head - 8)  # drawn once round, then scraped off
    if calm > 0.02:
        wax = pat * line * front * (0.42 + 0.35 * m["thud"] * busy) * alive
        tip = (loop + 1 - head % 8 + 4) % 8 - 4
        ink["wax"] += wax * calm
        ink["flame"] += front * (np.abs(tip) < 0.13) * calm * alive

        # --- the dye. It climbs for eight bars, then the next one starts. The kick makes it jump
        bath = s.opened // 32
        up = (s.opened % 32) / 32
        to = -0.75 + 1.75 * up if s.drive > 0.4 else 1.15 if s.calm > 6 else m["water"]
        m["water"] += (to - m["water"]) * (1 - np.exp(-b / (1.0 if s.drive > 0.4 else 5.0)))
        tide = m["water"] + 0.16 * m["thud"] * busy + 0.05 * np.sin(2.5 * g.x + 1.5 * b + s.opened * 0.8) * busy
        wet = (g.y < tide) & ~(pat & front)
        dye = c["straw"] if bath % 2 == 0 else c["brick"]
        dye = dye * s.drive + c["black"] * (1 - s.drive)
        under = 0.55 * (bath % 2) * s.drive  # what the last bath left above the water
        glow = np.where(front, 0.30 + 0.45 * m["thud"], 0.10 + 0.22 * m["thud"]) * busy + 0.38 * (1 - s.drive) * alive * front
        out += dye * (wet * glow * calm)[:, None]
        ink["straw"] += ~wet * pat * under * front * calm * m["thud"]
        out += dye * ((np.abs(g.y - tide) < 0.045) * calm * alive * (0.25 + 0.75 * s.drive))[:, None]
        ink["wax"] += g.corner * front * m["clap"] * busy * calm * 0.8

    # --- the finished egg, behind the flame
    if storm > 0.02:
        lap = m["melt"] * 4.0  # round the front in two beats
        heat = 1 + 0.7 * np.exp(-m["melt"] / 5)  # fresh colours glow
        seen = np.clip((lap - (loop + 1)) * 6, 0, 1) if lap < 9 else 1.0
        if ways == 2 and lap < 9:  # two candles, one each way
            seen = np.maximum(seen, np.clip((lap - (7 - loop)) * 6, 0, 1))
        band = np.floor(np.where(m["level"], ring - turn * m["belt"], comb)).astype(int)
        reds = (band % 2 == 0) ^ (ways == 1)
        lit = pat * size * (storm * heat) * seen
        kick, clap = 0.50 + 0.75 * m["thud"], 0.62 + 0.60 * m["clap"]
        ink["brick"] += lit * (reds & ~m["face"]) * kick
        ink["brick"] += lit * (reds & m["face"]) * kick * 1.1
        ink["straw"] += lit * ~reds * clap
        # Bass soaks the ground of the lower belt and the feet of the posts in red
        ink["brick"] += ~pat * front * (g.y < -0.75 + 0.7 * ear.rumble) * storm * seen * 0.30 * ear.rumble
        # An ivory star in each corner on the clap
        ink["wax"] += star * front * storm * seen * (0.12 + 0.95 * m["clap"])
        if lap < 9:
            for way in ((0, 1) if ways == 2 else (0,)):
                d = np.abs((loop + 1 if way == 0 else 7 - loop) - lap)
                ink["flame"] += np.clip(1.6 - d / 0.45, 0, 1) * (g.z > -0.5) * 1.3
                ink["wax"] += np.clip(1.5 - d / 0.2, 0, 1) * front
        if m["melt"] < 12:  # wax running down
            for a, v in m["beads"]:
                fall = 1.0 - (m["melt"] - 1 - 3 * v) * 0.45
                if -1.05 < fall < 1.0:
                    side = np.sign(a - 4) or 1.0
                    ink["wax"] += m["post"] * front * (np.sign(g.x) == side) * (np.abs(g.y - fall) < 0.05)
    for name, much in ink.items():
        out += much[:, None] * c[name]
    out *= s.light

    # --- the tune: each note paints one fat ivory mark on both front posts, high for high notes, with its bar across the top
    if m["stroke"] > 0.03:
        where = -0.75 + 1.5 * m["climb"]
        tooth = m["post"] * front * (np.abs(g.y - where) < 0.17)
        cell = m["level"] & front & top & (np.floor((g.x + 1) * 2.5).astype(int) == (m["mark"] * 2) % 5)
        out += c["wax"] * ((tooth | cell) * (m["stroke"] * (0.55 + 0.6 * storm) * alive * s.hero_light))[:, None]
    rgb[m["here"]] += out
