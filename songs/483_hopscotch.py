"""Hopscotch on the way to school. Four chalk squares to every edge of the cube, in white and sky blue. In the
quiet they are only outlines, drawn one after another, while light hops along the pavement: one foot, two feet.
A buttercup-yellow stone skids round the front to a new square with every word that's sung. When the beat runs, the
squares leave the pavement: the hopping climbs the front posts, crosses the top and comes down again, every
landing skips away down the sides, kicks slap the ground and snares throw both hands up. Hard squares, hard jumps.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Everyday (Netsky remix)", "artist": "Rusko", "bpm": 174.0, "seconds": 251}
SWATCHES = {"chalk": "#fff4e6", "sky": "#1f9dff", "stone": "#ffd000", "slate": "#123a7a"}
# The front squares go clockwise from the top left: top 0-3, right post 4-7, floor 8-11, left post 12-15
FLOOR = ((11,), (10,), (8, 9), (8,), (9,), (10, 11))
CLIMB = ((12,), (13, 6), (5,), (15, 4), (0,), (1, 2), (3,), (4, 15), (14,), (13, 6), (7,), (8, 11), (9,), (10,), (8, 11), (9, 10))
CROSS = ((12, 3), (13, 2), (14, 1), (15, 0), (0, 15), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 9), (7, 10), (8, 11), (9, 12), (10, 13), (11, 14))
STAIRS = ((12, 13, 6, 7), (14, 15, 4, 5), (0, 1, 2, 3), (1, 2), (0, 3, 4, 15), (5, 14), (6, 7, 12, 13), (8, 9, 10, 11))


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T / 1.3501
    flat, side = np.abs(y) > np.abs(x), np.abs(z) < 0.76
    ring = np.where(flat, np.where(y > 0, 2 + 2 * x, 10 - 2 * x), np.where(x > 0, 6 - 2 * y, 14 + 2 * y))
    ring = np.clip(ring, 0, 15.999)
    rail = np.where(y > 0, np.where(x < 0, 0, 1), np.where(x < 0, 3, 2))
    level = np.minimum(np.abs(x), np.abs(y)) > 0.74  # the four edges that run away from the crowd
    deep = np.clip((1 - z) * 2, 0, 3.999)
    away = side & level
    place = np.where(away, 32 + 4 * rail + deep.astype(int), ring.astype(int) + 16 * (z < 0))
    inner = np.where(away, deep, ring) % 1.0
    gap = np.minimum(inner, 1 - inner)
    return {
        "hero": Hero("voice", 260, 1300), "score": Score(), "at": Place(cube),
        "cell": place, "ring": ring.astype(np.float32), "front": ((z > 0) & ~away).astype(np.float32),
        "fill": (np.clip((gap - 0.09) * 40, 0, 1) * (0.72 + 0.28 * cube.rng.random(cube.n))).astype(np.float32),
        "line": np.clip((0.085 - gap) * 40, 0, 1).astype(np.float32),
        "light": np.zeros((48, 3), np.float32), "later": [], "drawn": np.zeros(48), "step": 0,
        "kick": 9.0, "snare": 9.0, "stone": 9.5, "to": 9.5, "from": 9.5, "slid": 9.0, "hop": 0, "leap": -1,
    }


def land(st, cells, colour, amount):
    for k in cells:
        st["light"][k] = np.maximum(st["light"][k], colour * amount)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, drive, beats = s.ear, float(max(s.drive, 0.9 * s.ear.drive)), f.dt / s.span
    if f.discontinuity:
        st["light"][:] = 0
        st["later"].clear()
        st.update(kick=9.0, snare=9.0, slid=9.0, leap=-1)
    alive = min(1.0, 3 * f.energy)
    busy = drive > 0.45
    act = (s.scene + 2 * (s.drops >= 1)) % 4
    st["kick"] += beats
    st["snare"] += beats
    st["slid"] += beats
    st["light"] *= np.exp(-beats / (0.75 if busy else 1.4))

    # --- landings that skip off down the sides and round the back
    for item in st["later"]:
        item[0] -= beats
        if item[0] <= 0:
            land(st, (item[1],), item[2], item[3])
    st["later"] = [i for i in st["later"] if i[0] > 0]

    # --- the hopping
    if ear.beat:
        st["hop"] += 1
        n = st["hop"]
        course = (CLIMB, CROSS, STAIRS, CLIMB)[act] if busy else FLOOR
        feet = course[n % len(course)]
        if busy and act == 3:  # two children, one a half course behind the other
            feet = feet + course[(n + 8) % len(course)]
        tone = c["chalk"] if len(feet) == 1 or n % 2 else c["sky"]
        land(st, feet, tone, 0.95 if busy else 0.75)
        if busy:
            for k in feet:
                way = (k + 2) // 4 % 4
                for j in range(4):
                    st["later"].append([0.2 + 0.25 * j, 32 + 4 * way + j, c["sky"], 0.62 - 0.10 * j])
                st["later"].append([1.0, 16 + k, c["chalk"], 0.5])
    if busy and ear.kick and st["kick"] > 0.8:
        st["kick"] = 0.0
        land(st, (8, 9, 10, 11), c["chalk"], 0.85)
        land(st, (7, 12), c["sky"], 0.8)
    if busy and ear.snap and st["snare"] > 0.9:
        st["snare"] = 0.0
        land(st, (15, 0, 3, 4), c["stone"], 0.8)
        land(st, (1, 2), c["chalk"], 0.75)

    # --- the drop: whole rows of squares jump up off the pavement, two beats a storey
    if s.since < 8:
        storey = int(s.since)
        if storey != st["leap"]:
            st["leap"] = storey
            r = storey % 4
            rows = (12 + r, 7 - r, 28 + r, 23 - r)
            if r == 3:
                rows = rows + (0, 1, 2, 3)
            elif r == 0:
                rows = rows + (8, 9, 10, 11, 40, 44)
            land(st, rows, c["stone"] if storey < 4 else c["chalk"], 1.0)
    else:
        st["leap"] = -1

    # --- chalk outlines: all there while the beat runs, drawn one by one in the quiet
    want = 48 if busy else 4 + min(12, s.calm / 2)
    order = (np.array([11, 10, 9, 8, 12, 7, 13, 6, 14, 5, 15, 4, 0, 3, 1, 2]) if not busy else np.arange(48))
    goal = np.zeros(48)
    goal[order[:int(want)]] = 1.0
    st["drawn"] += (goal - st["drawn"]) * (1 - np.exp(-beats / 0.8))
    cell = st["cell"]
    tint = np.outer(st["drawn"], c["sky"] * 0.45 + c["chalk"] * 0.25) * (1.0 if not busy else 0.7)
    # the bass colours in every fourth square on the front, and they swap on the beat
    if busy:
        odd = (np.arange(16) + st["hop"] // 2) % 4 == 0
        st["bass"] = np.zeros((48, 3), np.float32)
        st["bass"][:16] = np.outer(odd, c["slate"] * 0.6 + c["sky"] * 0.4) * (0.25 + 0.75 * ear.rumble) * drive
        squares = np.maximum(st["light"], st["bass"])
    else:
        squares = st["light"]
    rgb += squares[cell] * st["fill"][:, None]
    rgb += tint[cell] * st["line"][:, None]
    rgb *= alive * (1 - 0.3 * h.shine) * s.light

    # --- the stone: skids off with each word, slows and stops in a square
    if h.note or st["slid"] > 8 and busy and ear.beat:
        st["from"], st["slid"] = st["stone"], 0.0
        st["step"] += 1
        hops = (3, 5, 2, 6)[st["step"] % 4] * (1 if st["step"] % 8 < 4 else -1)
        st["to"] = np.floor(st["from"]) + 0.5 + hops
    if st["slid"] < 9:
        st["stone"] = st["to"] + (st["from"] - st["to"]) * np.exp(-st["slid"] * 3.5)
    off = (st["ring"] - st["stone"] + 8) % 16 - 8
    heading = np.sign(st["to"] - st["from"]) or 1.0
    long = 0.2 + abs(st["to"] - st["stone"]) * 0.9
    long = min(long, 2.5)
    trail = np.clip(1 + off * heading / long, 0, 1) * (off * heading < 0)
    stone = np.maximum(np.clip((0.44 - np.abs(off)) * 14, 0, 1) * (0.75 + 0.25 * h.level), 0.7 * trail) * st["front"]
    rgb *= (1 - 0.9 * stone * s.hero_light)[:, None]
    rgb += (stone * alive * s.hero_light)[:, None] * c["stone"]
