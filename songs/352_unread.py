"""Tsundoku: buying books and never reading them. Thick cloth-bound slabs in ochre, brick, navy and moss drop on to
the front of the cube one after another. Each lands with a thud a bit off square, and the higher the pile the more
it leans. The bass turns pages: every note flips a white leaf over the front in an arch, from the right post across
the top and down the left one.
The drop is one book too many. The whole pile slides off sideways, pages fan white after it, and the piling begins
again at double speed. Every other eight bars the books stand on a shelf instead, and one is pulled out on each beat.
From the second drop there are two piles, one on each front post, racing each other and leaning in until they meet.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tsundoku", "artist": "SiLi", "bpm": 172.0, "seconds": 270}
SWATCHES = {"ochre": "#f09000", "brick": "#d42408", "navy": "#1636d8", "moss": "#1c8a34", "page": "#fff4e0"}
CLOTH = (0, 2, 1, 3, 0, 1, 2, 0, 3, 1, 2)  # which cloth each book has, never the same twice running
HIGH = 6                                  # books in a full pile


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, y = at.x.astype(np.float32), at.y.astype(np.float32)
    up = (y + 1) / 2 * HIGH
    book = np.clip(up.astype(int), 0, HIGH - 1)
    front = np.flatnonzero(at.z > 0.7)
    shelf = np.clip(((x + 1) / 2 * 9).astype(int), 0, 8)
    return {"hero": Hero("bass", 50, 250), "score": Score(), "x": x, "up": up, "book": book, "front": front,
            "face": np.where(at.z > 0.7, 1.0, np.where(at.z < -0.7, 0.30, 0.16)).astype(np.float32),
            "right": (x > 0).astype(int), "shelf": shelf, "seam": ((x + 1) / 2 * 9 % 1).astype(np.float32),
            "rail": (np.abs(y) > 0.7), "top": y > 0,
            "leaf": (np.arctan2(y[front] + 1, x[front]) / np.pi).clip(0, 1).astype(np.float32),  # 0 right, 1 left
            "tilt": (0.16 * rng.choice([-1, 1], HIGH) * (0.5 + 0.5 * rng.random(HIGH))).astype(np.float32),
            "off": (0.13 * rng.choice([-1, 1], HIGH) * (0.4 + 0.6 * rng.random(HIGH))).astype(np.float32),
            "cloth": np.array(CLOTH), "count": np.zeros(2, int), "age": np.full(2, 9.0), "slip": np.full(2, -1.0),
            "tick": 0, "pages": [], "pulled": 4, "pull": 9.0, "mix": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, x, book = s.ear, dt / s.span, st["x"], st["book"]
    if f.discontinuity:
        st["pages"] = []
        st["count"][:], st["age"][:], st["slip"][:] = 0, 9.0, -1.0
    alive = float(min(1.0, 0.2 + 3 * f.energy))
    storm = float(np.clip((s.storm - 0.58) / 0.3, 0, 1))
    late = s.drops >= 2 and storm > 0.3
    count, age, slip = st["count"], st["age"], st["slip"]
    age += beats
    slip[slip >= 0] += beats

    # --- a new book lands, or the full pile goes over
    if s.drop:
        count[:], age[:], slip[:] = HIGH, 9.0, 0.0
        st["pages"] = [[-0.22 * i, 1.0] for i in range(7)]
        st["tick"] = 0
    for side in (0, 1):
        if slip[side] > (2.4 if storm > 0.3 else 3.5):          # it's all on the floor: start again
            slip[side], count[side] = -1.0, 3 if storm > 0.3 else 1
    if ear.beat:
        st["tick"] += 1
        every = 2 if storm > 0.3 else 4
        for side in (0, 1):
            if (st["tick"] + (every // 2) * side * late) % every == 0 and slip[side] < 0:
                if count[side] >= HIGH:
                    slip[side] = 0.0
                else:
                    count[side] += 1
                    age[side] = 0.0
        st["pulled"], st["pull"] = (st["pulled"] + 4) % 9, 0.0
    st["pull"] += beats

    # --- the pile: every light belongs to one book, if that one has landed
    on_shelf = float(storm > 0.3 and s.since > 4 and s.scene % 2 == 1)
    st["mix"] += (on_shelf - st["mix"]) * (1 - np.exp(-beats / 0.4))
    mix = float(st["mix"])
    look = np.array([c["ochre"], c["brick"], c["navy"], c["moss"]], np.float32)
    level = np.zeros(len(x), np.float32)
    paper = np.zeros(len(x), np.float32)
    here = st["right"]
    dim = 1 - 0.35 * h.shine * storm
    if mix < 0.98:
        lie = st["up"] - book + st["tilt"][book] * x             # 0 at the bottom board, 1 at the top one
        solid = np.clip((lie - 0.07) * 16, 0, 1) * np.clip((0.95 - lie) * 16, 0, 1)
        tall = np.arange(HIGH) / HIGH
        for side in ((0, 1) if late else (0,)):
            n, gone = int(count[side]), max(0.0, float(slip[side]))
            lean = 0.22 * (n / HIGH) ** 2 * (1 + 0.3 * ear.thump)
            way = (1 if side == 0 else -1) if late else 1        # two piles lean in on each other
            # the higher the book the further it slides, and the pile goes faster as it goes
            off = (st["off"] + way * (lean * tall + 0.55 * gone**2 * (0.04 + tall))).astype(np.float32)
            has = (np.arange(HIGH) < n - (age[side] < 0.5)).astype(np.float32)
            where = np.clip((0.95 - np.abs(x - off[book])) * 16, 0, 1) * solid * has[book]
            thud = float(np.exp(-max(0.0, age[side] - 0.5) / 0.5)) if age[side] >= 0.5 else 0.0
            shine = np.full(HIGH, 0.66 + 0.40 * storm)
            if n:
                shine[n - 1] += 0.55 * thud
            where *= shine[book].astype(np.float32)
            if n and age[side] < 0.5:                            # the next one on its way down
                drop = (HIGH + 1.0 - (HIGH + 1.0 - (n - 1)) * (float(age[side]) / 0.5) ** 2)
                where = np.maximum(where, np.clip((0.42 - np.abs(st["up"] - drop - 0.5)) * 10, 0, 1))
            edge = np.clip((lie - 0.76) * 12, 0, 1) * where * (0.75 * thud) * (book == n - 1)
            if late:
                where, edge = where * (here == side), edge * (here == side)
            level += where
            paper += edge
        level *= 1 - mix
        paper *= 1 - mix
        hue = st["cloth"][book + (here if late else 0)]
        rgb += look[hue] * (level * st["face"] * (alive * dim))[:, None]
    # --- the shelf: spines standing along the rails, one pulled out a beat
    if mix > 0.02:
        spine, seam = st["shelf"], st["seam"]
        out = float(np.clip(st["pull"] / 0.2, 0, 1) * np.clip((0.95 - st["pull"]) / 0.2, 0, 1))
        mine = spine == st["pulled"]
        lit = np.clip((seam - 0.08) * 12, 0, 1) * np.clip((0.92 - seam) * 12, 0, 1) * st["rail"]
        lit = lit * np.where(mine, np.where(st["top"], 0.55 + 0.75 * out, 0.55 * (1 - out)), 0.62)
        lit = lit.astype(np.float32) * (mix * alive * dim)
        rgb += look[st["cloth"][spine]] * (lit * st["face"])[:, None]
        # the pulled book also stands against the front posts, sliding down as it comes out
        tall = np.clip((0.5 + 1.4 * out - np.abs(st["up"] - 5.0 + 2.6 * st["pull"])) * 6, 0, 1) * ~st["rail"]
        rgb += look[CLOTH[st["pulled"]]] * (tall * st["face"] * (0.85 * out * mix * alive))[:, None]
    rgb += c["page"] * (paper * st["face"] * alive)[:, None]
    rgb *= s.light

    # --- the pages: one white leaf over the front for each note of the bass
    if h.note and (not st["pages"] or not 0 <= st["pages"][-1][0] < 0.7) or (s.drive < 0.45 and ear.snap and (not st["pages"] or st["pages"][-1][0] > 1.5)):
        st["pages"] = st["pages"][-6:] + [[0.0, 0.65 + 0.5 * float(h.level)]]
    if st["pages"]:
        leaf = np.zeros(len(st["front"]), np.float32)
        slow = 1.15 if storm > 0.3 else 2.0
        for page in st["pages"]:
            page[0] += beats
            q = page[0] / slow
            if 0 <= q < 1.25:
                to = q * q * (3 - 2 * q) if q < 1 else 1.0
                fade = min(1.0, (1.25 - q) * 4)
                line = np.clip((0.045 * f.size - np.abs(st["leaf"] - to)) * 70, 0, 1)
                curl = np.clip(1 - (to - st["leaf"]) / 0.16, 0, 1) * (st["leaf"] < to) * 0.30
                leaf = np.maximum(leaf, np.maximum(line, curl) * (fade * page[1]))
        st["pages"] = [p for p in st["pages"] if p[0] < 1.25 * slow]
        leaf = leaf * float((0.55 + 0.6 * storm) * alive * s.hero_light)
        rgb[st["front"]] *= (1 - 0.8 * np.clip(leaf, 0, 1))[:, None]
        rgb[st["front"]] += c["page"] * leaf[:, None]
