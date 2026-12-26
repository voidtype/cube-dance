"""A shack too small for the party. The frame is nailed up out of crooked boards, bleached pink and turquoise, and
two whale-sized chrome headlamps sit on the bottom front corners, thumping with the kick. Guests arrive as bouncing
dots, more every few bars, squeeze along the front and climb the walls, and the hut grows a board taller as it fills.
On each beat the pink boards swap with the turquoise ones; on each backbeat the walls puff out and yellow light
squirts between the planks. The singers light whole boards, one for each word, hopping along the front.
When the band stops everybody freezes: one board, one voice, and rust creeping over the tin roof. When it comes back
the hut hops off its foundations and shimmies down the road.
"""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Love Shack", "artist": "The B-52's", "bpm": 133.6, "seconds": 321}
SWATCHES = {"pink": "#ff3f8e", "turq": "#12d6c4", "sun": "#ffc400", "chrome": "#dcecff", "rust": "#d63a08",
            "lime": "#9dff2e", "word": "#fff2c8"}
BOARDS = 6    # along each edge
GUESTS = 14
CELLS = 16    # places round the front for a word


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, y, z = (getattr(at, k).astype(np.float32) for k in "xyz")
    flat = np.stack((x, y, z), 1)
    axis = np.abs(flat).argmin(axis=1)
    along = flat[np.arange(cube.n), axis]
    # Every board leans a little: slide the cut by where the light sits across the edge
    across = flat[np.arange(cube.n), (axis + 1) % 3]
    across = across - np.sign(across)
    lean = rng.uniform(-0.9, 0.9, 12)[at.edge]
    cut = ((along + 1) / 2 * BOARDS + across * lean * 1.6 + rng.random(12)[at.edge] * 0.5).astype(np.float32)
    big = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-3)
    u, v = x / big, y / big
    lap = np.where(v <= -0.999, (u + 1) / 2, np.where(u >= 0.999, 1 + (v + 1) / 2,
                   np.where(v >= 0.999, 2 + (1 - u) / 2, 3 + (1 - v) / 2))).astype(np.float32)
    ahead = np.flatnonzero(z > 0.55)
    lamps = []
    for sx in (-1, 1):
        gap = np.sqrt(np.square(x - sx) + np.square(y + 1) + np.square(z - 1))
        idx = np.flatnonzero(gap < 1.1)
        lamps.append((idx, gap[idx]))
    return {
        "hero": Hero("voice", 420, 1500), "score": Score(), "cut": cut, "edge": at.edge, "y": y, "x": x, "z": z,
        "bin": (lap[ahead] * 256).astype(np.int32) % 1024, "way": np.arange(1024, dtype=np.float32) / 256, "ahead": ahead, "lamps": lamps, "axis": axis,
        "fore": np.clip(0.62 + 0.45 * z, 0.3, 1).astype(np.float32),
        "nail": rng.random((12, 64)).astype(np.float32), 
        "screw": (cut * 3).astype(np.int32) % 64, "slide": (np.array([1, 0, 0.6], np.float32))[axis],
        "tall": 0.0, "puff": 0.0, "hop": 0.0, "knock": 0.0, "side": 0, "lurch": 0.0, "road": 0.0, "steps": 0,
        "crowd": 2.0, "home": rng.random(GUESTS), "pace": rng.uniform(0.7, 1.3, GUESTS), "dance": 0.0,
        "guest": np.full(GUESTS, 0.5), "words": [], "cell": 5, "still": 0.0, "bars": 0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["words"].clear()
    alive = float(min(1.0, 3 * f.energy))
    storm, drive, shine = float(s.storm), float(s.drive), float(h.shine)
    y, ahead, lap = st["y"], st["ahead"], st["way"]

    def ease(name, to, length):
        st[name] = float(st[name] + (to - st[name]) * (1 - math.exp(-beats / length)))

    # --- the party --------------------------------------------------------------
    st["puff"] *= math.exp(-beats / 0.36)
    st["knock"] *= math.exp(-beats / 0.45)
    st["hop"] *= math.exp(-beats / 0.7)
    if ear.beat and drive > 0.3:
        st["side"] ^= 1
        st["steps"] += 1
        st["knock"] = 1.0
        if storm > 0.6:
            st["hop"] = max(st["hop"], 0.55)
    if ear.snap and drive > 0.3:
        st["puff"] = 1.0
    if s.drop:
        st["hop"], st["puff"] = 1.0, 1.0
    ease("still", float(drive < 0.35 and s.calm > 1), 0.8)
    go = 1 - st["still"]
    full = min(1.0, s.opened / 150) if not s.drops else 1.0
    ease("crowd", 4 + 10 * full, 4.0)
    # It grows as they pile in, and ducks for a moment before a chorus
    duck = float(np.clip(1 - s.togo / 4, 0, 1))
    ease("tall", (0.55 + 0.45 * full) * (1 - 0.55 * duck), 0.5 if duck or s.since < 4 else 3.0)
    ease("lurch", (1 if st["side"] else -1) * go * (0.05 + 0.09 * storm + 0.07 * drive), 0.12)
    st["road"] += beats * 0.5 * storm * (1 if s.drops % 2 else -1)  # down the road, and back again

    # --- the boards ----------------------------------------------------------------
    roof = -1.15 + 2.3 * st["tall"]
    lift = 0.32 * st["hop"] * math.sin(math.pi * min(1.0, st["hop"]))
    cut = st["cut"] + st["slide"] * ((st["lurch"] + 0.0) * BOARDS / 2 + st["road"]) - (st["axis"] == 1) * (lift * BOARDS / 2)
    number = np.floor(cut).astype(np.int32)
    part = cut - number
    gap = 0.09 + 0.13 * st["puff"]
    plank = np.clip((0.5 - gap - np.abs(part - 0.5)) * 30, 0, 1)
    built = np.clip((roof - y) * 12 + 0.5, 0, 1)
    pink = (number + st["edge"]) % 2 == 0
    mine = pink == bool(st["side"])  # these have the beat
    chip = st["nail"][st["edge"], number % 64]
    power = alive * (0.34 + 0.30 * drive + 0.36 * storm) * st["fore"]
    lit = np.where(mine & (chip > 0.30 - 0.18 * storm), 0.62 + 0.38 * st["knock"], 0.0) * go
    lit = lit + st["still"] * (chip > 0.72) * 0.35  # frozen: a few boards, dead still
    lit = (lit * (0.65 + 0.35 * chip) * plank * built * power).astype(np.float32)
    rgb += c["pink"] * (lit * pink)[:, None]
    rgb += c["turq"] * (lit * ~pink)[:, None]
    # Daylight between them on the backbeat
    if st["puff"] > 0.03:
        crack = np.clip((np.abs(part - 0.5) - 0.5 + gap) * 30, 0, 1)
        rgb += c["sun"] * (crack * built * st["puff"] * alive * (0.35 + 0.55 * storm) * st["fore"])[:, None]
    # The tin roof: a line at the top of the hut that rusts when it all goes quiet
    tin = np.clip(1.5 - np.abs(y - min(roof, 0.98)) / 0.055, 0, 1)
    rgb += c["rust"] * (tin * alive * (0.30 + 0.45 * st["puff"] * go + 0.45 * st["still"]))[:, None]
    if st["still"] > 0.05:
        drip = np.clip((y - 0.98 + 1.3 * min(1.0, float(s.calm) / 48) * st["nail"][st["edge"], st["screw"]]) * 9, 0, 1)
        rgb += c["rust"] * (drip * st["still"] * alive * 0.42 * st["fore"])[:, None]

    # --- the car ---------------------------------------------------------------------
    beam = 0.26 + 0.26 * st["knock"] * drive + 0.14 * storm * st["knock"]
    for idx, away in st["lamps"]:
        disc = np.clip((beam - away) * 22, 0, 1)
        rim = np.clip(1.5 - np.abs(away - beam - 0.10) / 0.035, 0, 1)
        rgb[idx] *= (1 - disc)[:, None]
        rgb[idx] += c["chrome"] * ((disc * (0.35 + 0.55 * st["knock"] * drive) + 0.35 * rim * drive) * alive * (0.35 + 0.65 * go))[:, None]

    rgb *= float(s.light) * (1 - 0.25 * shine)
    # --- the guests ---------------------------------------------------------------------
    # Drawn on a strip once round the front, then laid over the boards
    keep, show = np.ones((1024, 1), np.float32), np.zeros((1024, 3), np.float32)
    st["dance"] += beats * go * (0.4 + 0.6 * drive)
    count = int(st["crowd"])
    # Each keeps to its own bit of the front, and bobs on the beat, every other one the other way
    k = np.arange(GUESTS)
    bob = np.abs(math.sin(math.pi * st["dance"])) * np.where(k % 2, 1, -1) * (0.09 + 0.10 * storm)
    goal = (4 * st["home"] + 0.035 * st["pace"] * st["dance"] * np.where(k % 3, 1, -1) + bob) % 4
    st["guest"] = goal
    hues = (c["lime"], c["word"], c["lime"])
    crowd = alive * float(s.light) * (0.55 + 0.45 * drive)
    for tone in range(3):
        who = goal[:count][k[:count] % 3 == tone].astype(np.float32)
        if len(who):
            off = np.abs((lap[:, None] - who + 2) % 4 - 2).min(axis=1)
            dot = np.clip((0.048 + 0.018 * st["knock"] - off) * 60, 0, 1)
            hole = (1 - np.clip((0.085 - off) * 60, 0, 1) * 0.85)[:, None]
            keep *= hole
            show *= hole
            show += hues[tone] * (dot * crowd)[:, None]

    # --- the singers: a whole board for every word -----------------------------------------
    if h.note:
        st["cell"] = (st["cell"] + (3 if h.pitch > 0.5 else 13)) % CELLS
        st["words"] = st["words"][-3:] + [[0.0, st["cell"]]]
    hero = alive * float(s.hero_light)
    for one in st["words"]:
        newest = one is st["words"][-1]
        if not (newest and h.on):
            one[0] += beats
        fade = math.exp(-one[0] / 0.55)
        if fade > 0.05:
            mid = (one[1] + 0.5) * 4 / CELLS
            off = np.abs((lap - mid + 2) % 4 - 2)
            board = np.clip((0.115 - off) * 45, 0, 1)
            hole = (1 - 0.8 * board * fade)[:, None]
            keep *= hole
            show *= hole
            show += (c["word"] * (0.95 * fade) + c["pink"] * (0.3 * (1 - fade))) * (board * hero * fade * (0.8 + 0.35 * float(h.level)))[:, None]
    rgb[ahead] = rgb[ahead] * keep[st["bin"]] + show[st["bin"]]
