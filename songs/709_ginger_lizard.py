"""A ginger lizard on a hot tin roof. One long rust-orange body with dark bands and a yellow throat lies dead still
with its chin in a corner, dashes one edge, and freezes again. Each wobble is a press-up: the throat flares and the body
swells off the metal. The roof's corrugations tick red with the heat. In the breakdown it basks, an ember with one open
eye, while a thin blade of sun crosses the roof. At the drop it sheds its tail: that goes on thrashing in lime green
round a corner of the floor while the lizard, now a stump, is already darting about the red-hot ceiling. The tail
grows back when things calm down. At the next drop it throws two tails and bolts up and down the posts.
The drums wake the big one: a giant ginger lizard wound round the front of the cube, a lunge for each kick, longer and
fatter with the bass, while the roof burns over it and each snare flicks two yellow tongues along the floor and up the back.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Ginger Lizard", "artist": "Opiuo", "bpm": 118.0, "seconds": 327}
SWATCHES = {"ginger": "#ff5a0a", "rust": "#8a1c02", "throat": "#ffc21f", "lime": "#7dff0a", "tin": "#ff1a04", "eye": "#fff2b0"}

FLOOR, ROOF = (0, 1, 5, 4), (2, 3, 7, 6)


def setup(cube):
    x, y, z = cube.xyz.T
    top = y > 0.93
    wide = np.abs(z) < 0.95  # the rails that run across, so the ridges follow each edge
    along = np.where(np.abs(x) < 0.95, x, z)
    ridge = np.floor((along + 1.4) / 0.2).astype(int)
    metal = top & ((np.abs(x) < 0.95) | wide)
    # The outline of the side the crowd sees (x is positive there, as the show is turned), 0 to 4 edges from the
    # bottom left corner and round clockwise, for the big one
    round_ = np.full(cube.n, -1.0, np.float32)
    for k, (a, b) in enumerate(((5, 7), (7, 6), (6, 4), (4, 5))):
        i, p = cube.route(a, b)
        mine = (p > 0.055) & (p < 0.945) | (round_[i] < 0)
        round_[i[mine]] = k + p[mine]
    front = np.flatnonzero(round_ >= 0)
    # Where a tongue goes: from both front corners along the floor to the back, then up
    lick = np.flatnonzero((np.abs(z) > 0.95) & (x < 0.95) & ((y < -0.95) | (x < -0.95)))
    far = np.where(x[lick] > -0.95, 0.95 - x[lick], 1.9 + y[lick] + 1.3) / 2.6
    return {
        "front": front, "round": round_[front], "lick": lick, "far": far.astype(np.float32), "fork": np.abs(z[lick]) > 1.12,
        "big": 1.0, "aim": 1.0, "turned": 1, "lunge": 9.0, "flick": 9.0, "bass": 0.0, "chin": 0.0,
        "hero": Hero("bass"), "score": Score(), "rng": np.random.default_rng(709),
        "roof": np.flatnonzero(metal), "tile": (ridge + 14 * ((x > 0) + 2 * (z > 0) + 4 * wide))[metal],
        "odd": (ridge[metal] % 2).astype(np.float32), "ticks": np.zeros(128, np.float32), "slant": ((x + 0.5 * z) / 2.0)[metal],
        "way": [4, 5, 7], "h": 1.12, "goal": 1.12, "beats": 0, "push": 0.0, "ups": 0, "size": 1.25,
        "pivot": 1, "sway": 0.0, "whip": 0.0, "tail": 0.0, "sun": 0.0, "whipped": 0.0, "roofhot": 0.0, "bask": 0.0,
    }


def next_corner(s, here, came, where):
    """Any neighbour but the one it came from, on the roof, up or down a post, or anywhere."""
    ways = [here ^ b for b in (4, 2, 1) if here ^ b != came]
    if where == "roof":
        ways = [w for w in ways if w & 2] or ways
    elif where == "posts" and came ^ here != 2:
        ways = [here ^ 2]
    return int(ways[s["rng"].integers(len(ways))])


def paint(rgb, index, light, tint):
    rgb[index] = np.maximum(rgb[index], light[:, None] * tint)


def tail(f, rgb, pivot, sway, strength, lift):
    """A loose tail wiping round a corner of the floor, from one edge to the other."""
    c, k = f.colour, FLOOR.index(pivot)
    for side, other in ((-1, FLOOR[k - 1]), (1, FLOOR[(k + 1) % 4])):
        i, p = f.cube.route(pivot, other)
        d = side * p - sway  # edges from the middle of the tail
        body = np.abs(d) < 0.36
        rings = (((d + 0.36) * 11) % 1 < 0.68) * (1 - 0.55 * (d + 0.36) / 0.72)
        paint(rgb, i, (body * rings * strength).astype(np.float32), c["lime"])
    i, p = f.cube.route(pivot, pivot ^ 2)
    paint(rgb, i, ((p < lift) * strength * 0.8).astype(np.float32), c["lime"])


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = dt / s.span
    if f.discontinuity:
        st.update(way=[4, 5, 7], h=1.12, goal=1.12, size=1.25, tail=0.0, ups=0, lunge=9.0, flick=9.0)
    storming = s.storm > 0.5 and s.drops > 0
    basking = s.calm > 4 and s.since > 8

    # --- the lizard's mind: freeze, dash one edge, freeze ---
    if s.drop:
        way = [3, 7, 6] if s.drops % 2 else [1, 5, 7]  # already on the roof, or bolting up a post
        st.update(way=way, h=0.3 if s.drops % 2 else 0.9, goal=1.12, size=0.6, tail=1.0, whip=0.0, ups=0, pivot=5)
    if s.ear.beat:
        st["beats"] += 1
        wait = 2 if storming else 4 if s.opened > 32 else 8
        if st["beats"] % wait == 0 and not basking and f.energy > 0.05:
            way = st["way"]
            st["goal"] = np.floor(st["goal"]) + 1.12
            while len(way) < int(st["goal"]) + 2:
                where = "any" if not storming else "roof" if s.drops % 2 else "posts"
                way.append(next_corner(st, way[-1], way[-2], where))
            if len(way) > 6:
                del way[0]
                st["goal"] -= 1
                st["h"] -= 1
            st["ups"] = 0
        hot = st["rng"].integers(0, 128, 12 if storming else 5)
        st["ticks"][hot] = 1.0
        if st["beats"] % 8 == 0:
            st["pivot"] = FLOOR[(FLOOR.index(st["pivot"]) + 1) % 4]
    st["h"] = min(st["goal"], st["h"] + beats * (2.6 if storming else 1.8))
    if h.note:
        st["ups"] += 1
        st["push"] = 1.0 if st["ups"] <= 3 else 0.6
        st["whip"] += 1.0
    st["push"] *= np.exp(-beats / 0.3)
    st["ticks"] *= np.exp(-beats / 0.9)
    regrow = 0.6 if storming else 1.25
    st["size"] += (regrow - st["size"]) * (1 - np.exp(-beats / (10 if regrow > st["size"] else 0.2)))
    st["tail"] += ((1.0 if storming else 0.0) - st["tail"]) * (1 - np.exp(-beats / (0.2 if storming else 5)))
    st["bask"] += (basking - st["bask"]) * (1 - np.exp(-beats / 3))
    hot = max(float(storming), 0.6 * s.drive * (s.opened >= 16))
    st["roofhot"] += (hot - st["roofhot"]) * (1 - np.exp(-beats / (0.15 if storming else 4)))

    # --- the tin roof: ridges that tick with heat, and glow in a drop ---
    ridge = st["ticks"][st["tile"] % 128] * (0.35 + 0.25 * storming)
    if st["roofhot"] > 0.02:
        flip = st["beats"] % 2
        ridge = np.maximum(ridge, st["roofhot"] * np.abs(st["odd"] - flip) * (0.38 + 0.2 * s.ear.thump))
    rgb[st["roof"]] += (ridge * min(1.0, 4 * f.energy))[:, None] * c["tin"]
    if st["bask"] > 0.02:  # a blade of sun creeps over the roof
        st["sun"] = (st["sun"] + beats / 24) % 1.0
        blade = np.clip(1.6 - np.abs(st["slant"] - (st["sun"] * 2.6 - 1.3)) / 0.05, 0, 1)
        rgb[st["roof"]] += (blade * st["bask"] * 0.8)[:, None] * c["throat"]

    # --- the shed tail, thrashing by itself ---
    if st["tail"] > 0.02:
        st["sway"] += beats * np.pi * (1.0 if s.scene % 2 == 0 else 0.5)
        turn = 0.62 * np.sin(st["sway"] + 0.5 * np.pi * (st["whip"] % 2))
        st["whipped"] += (turn - st["whipped"]) * (1 - np.exp(-beats / 0.12))
        power = st["tail"] * (0.65 + 0.35 * h.level)
        tail(f, rgb, st["pivot"], st["whipped"], power, 0.08 + 0.34 * st["push"])
        tail(f, rgb, FLOOR[(FLOOR.index(st["pivot"]) + 2) % 4], -st["whipped"], power, 0.08 + 0.34 * st["push"])
        if s.drops > 1 and s.drops % 2 == 0:
            for more in (1, 3):
                tail(f, rgb, FLOOR[(FLOOR.index(st["pivot"]) + more) % 4], st["whipped"], power, 0.30)

    # --- the big one, awake as long as the drums are ---
    go = s.drive * min(1.0, 4 * f.energy)
    st["bass"] += (s.ear.rumble * s.drive - st["bass"]) * (1 - np.exp(-dt / (0.03 if s.ear.rumble > st["bass"] else 0.16)))
    st["lunge"] += beats
    st["flick"] += beats
    st["chin"] *= np.exp(-beats / 0.35)
    if (s.ear.kick or s.drop) and st["lunge"] > 0.6:
        st["lunge"], st["chin"] = 0.0, 1.0
        st["aim"] += 0.5 if not storming else 0.75
    if s.ear.snap and not s.ear.kick and st["flick"] > 1.4:
        st["flick"] = 0.0
    st["big"] += (st["aim"] - st["big"]) * (1 - np.exp(-beats / 0.12))
    if go > 0.08:
        long = 1.05 + 0.90 * st["bass"] + 0.3 * storming
        spot = st["round"] if s.scene % 2 == 0 else 4 - st["round"]  # it turns round every eight bars
        gap = (st["big"] - spot) % 4
        b = gap / long
        on = np.flatnonzero(b < 1)
        gap, b = gap[on], b[on]
        light = np.where((gap * 5) % 1 < 0.34, 0.03, 1.0) * (1 - 0.45 * b) * (0.70 + 0.30 * st["chin"])
        tint = c["ginger"] + (c["rust"] - c["ginger"]) * (0.8 * b[:, None])
        chin = gap < 0.16 + 0.22 * st["chin"]
        tint = np.where(chin[:, None], c["throat"], tint)
        light = np.where(chin, 1.0, light) * go
        paint(rgb, st["front"][on], light.astype(np.float32), tint)
        if st["flick"] < 1.7:  # two tongues, forked: out along the floor and up the back, then in again
            tip = 2.0 * np.sin(np.pi * min(1.0, st["flick"] / 1.6))
            much = (st["far"] < tip) * (st["far"] > tip - 0.7) * (st["fork"] | (st["far"] < tip - 0.35))
            paint(rgb, st["lick"], (much * go).astype(np.float32), c["throat"])
    rgb *= s.light

    # --- the lizard itself, always on top ---
    head, size, way = st["h"], st["size"], st["way"]
    push = st["push"]
    glow = s.hero_light * min(1.0, 0.25 + 3 * f.energy) * (1 - 0.72 * st["bask"])
    running = st["goal"] - head > 0.01
    for k in range(max(0, int(np.floor(head - size))), min(len(way) - 1, int(np.floor(head)) + 1)):
        i, p = f.cube.route(way[k], way[k + 1])
        b = (head - k - p) / size  # 0 at the nose, 1 at the tip of the tail
        on = (b >= 0) & (b <= 1)
        i, b = i[on], b[on].astype(np.float32)
        bands = np.where((b * size * 7) % 1 < 0.24, 0.12, 1.0)
        legs = (np.abs(b * size - 0.22) < 0.045) | (np.abs(b * size - 0.52) < 0.045)
        light = bands * (1 - 0.6 * b) * (0.62 + 0.38 * push)
        tint = c["ginger"] + (c["rust"] - c["ginger"]) * b[:, None]
        tint = np.where(legs[:, None], c["throat"] * (1.0 if running or push > 0.4 else 0.55), tint)
        rgb[i] = np.where(legs, 1.0, light)[:, None] * tint * glow
    k = min(int(head), len(way) - 2)
    a, b = f.cube.corner_xyz[way[k]], f.cube.corner_xyz[way[k + 1]]
    nose = a + (b - a) * (head - k)
    gap = np.sqrt(np.square(f.cube.xyz - nose).sum(axis=1))
    throat = np.clip((0.17 + 0.42 * push - gap) / 0.03, 0, 1) * (0.35 + 0.65 * push)
    near = np.flatnonzero(throat > 0)
    paint(rgb, near, throat[near] * s.hero_light * min(1.0, 0.25 + 3 * f.energy) * (1 - 0.4 * st["bask"]), c["throat"])
    eye = np.flatnonzero(gap < 0.13)
    paint(rgb, eye, np.full(len(eye), s.hero_light * min(1.0, 0.3 + 3 * f.energy), np.float32), c["eye"])
