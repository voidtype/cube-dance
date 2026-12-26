"""A telly left on between episodes. One small slab drifts slantwise round a black screen, seen as the
patches it throws on the frame around it: across the top and bottom, up and down both front posts.
Each wall it knocks lights up from the spot it hit, and the slab changes: purple, olive, bone. It
crosses in threes against fours, so it always just misses the corner.
At the drop it goes in: dead in the corner, and rings of colour run out from there along every edge,
corner after corner. Later eight bars cut to other channels: the near misses again, a test card whose
bars jump on the kick while the picture rolls, and two slabs crossing. The stabs burn after-images in.
The kick swells the slab, the bass fills the sill of the set and the snare is a slash of static.
When the beat stops for the last line, a slow green puff climbs out of the bottom of the screen.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Next Episode", "artist": "Dr. Dre/Snoop Dogg", "bpm": 190.74, "seconds": 161}
SWATCHES = {"purple": "#6a08ff", "olive": "#8fa000", "bone": "#ffe9c4", "puff": "#12d83c"}
SET = ("purple", "olive", "bone")
ACROSS, UP = 4.0, 6.0  # beats from wall to wall


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    fx, fy, fz = np.abs(x) > 0.76, np.abs(y) > 0.76, np.abs(z) > 0.76
    corner, post = fx & fy & fz, fx & fz & ~fy
    rail, side = fy & fz & ~fx, fx & fy & ~fz
    front = z > 0.7
    return {
        "hero": Hero("stab", 300, 1800), "score": Score(), "x": x, "y": y, "z": z,
        "corner": np.flatnonzero(corner & front), "post": np.flatnonzero(post), "rail": np.flatnonzero(rail),
        "side": np.flatnonzero(side), "front": front, "depth": np.where(front, 1.0, np.where(z > -0.7, 0.55, 0.4)).astype(np.float32),
        "walls": [[np.flatnonzero(fx & fz & (x < 0) & (z > -9)), np.flatnonzero(fx & fz & (x > 0))],
                  [np.flatnonzero(fy & fz & (y < 0)), np.flatnonzero(fy & fz & (y > 0))]],
        "sill": np.flatnonzero(front & (y < -0.7)), "from": g.gaps.astype(np.float32),
        "static": np.flatnonzero(front & (y > 0.2)), "cell": ((x + 1) * 9).astype(int) + 20 * ((y + 1) * 9).astype(int),
        "luck": cube.rng.random((16, 400)).astype(np.float32), "level": (fy & ~corner) | corner,
        "clock": 1.0, "hits": [0, 0], "at": np.zeros(3), "swap": 0, "knocks": [], "rings": [], "ghosts": [],
        "flick": 0, "bars": 0, "roll": 0.0, "roll_to": 0.0, "swell": 0.0, "puff": 0.0, "age": 0.0, "was": -9,
    }


def there_and_back(u):
    return 1 - 2 * abs(u % 2.0 - 1)


def throw(st, at, wide, out):
    """The patches a slab at this place throws on the frame, brighter on the walls it's near."""
    x, y, z = st["x"], st["y"], st["z"]
    px, py, pz = at
    for idx, along, a, one, b, two, c in ((st["post"], y, py, x, px, z, pz), (st["rail"], x, px, y, py, z, pz),
                                          (st["side"], z, pz, x, px, y, py)):
        near = np.clip(1.15 - 0.40 * np.hypot(one[idx] - b, two[idx] - c), 0, 1)
        out[idx] = np.maximum(out[idx], np.clip((wide - np.abs(along[idx] - a)) * 25, 0, 1) * near)
    idx = st["corner"]
    out[idx] = np.maximum(out[idx], (np.abs(x[idx] - px) < 0.34) & (np.abs(y[idx] - py) < 0.34))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, depth = st["x"], st["y"], st["depth"]
    if f.discontinuity:
        for name in ("knocks", "rings", "ghosts"):
            st[name].clear()
        st["puff"] = 0.0
    alive = 0.2 + 0.8 * min(1.0, 3 * f.energy)
    busy = max(s.drive, 0.5 * s.storm) * min(1.0, 3 * f.energy)
    act = s.scene % 4 if s.storm > 0.4 else 1
    slam, card, pair = act == 0, act == 2, act == 3
    other = s.drops % 2 == 0  # the second drop uses the other two corners

    # --- where the slab is -----------------------------------------------------------
    st["clock"] += beats * (0.25 + 0.75 * min(1.0, 3 * f.energy))
    if ear.beat:
        st["clock"] += 0.35 * (np.round(st["clock"]) - st["clock"])
    if s.drop:
        st["clock"] = ACROSS  # dead in the corner
        st["knocks"].clear(), st["ghosts"].clear()
    if s.drop or act != st["was"]:
        st["was"] = act
        st["hits"] = [-1, -1] if slam and s.drop else None
    u = st["clock"] / ACROSS
    v = u + other if slam else (st["clock"] + 3) / UP
    if st["hits"] is None:
        st["hits"] = [int(np.floor(u)), int(np.floor(v))]
    goal = np.array([0.88 * there_and_back(u), 0.88 * there_and_back(v), 0.75 + 0.2 * np.sin(0.19 * st["clock"])])
    st["at"] += (goal - st["at"]) * (1.0 if s.drop else 1 - np.exp(-beats / 0.10))
    at = st["at"]
    for axis, n in enumerate((int(np.floor(u)), int(np.floor(v)))):
        if n > st["hits"][axis]:
            st["hits"][axis] = n
            if slam and axis == 0:
                st["swap"] += 1
                right, up = n % 2, (n + other) % 2
                st["rings"] = st["rings"][-1:] + [[0.0, right * 4 + up * 2 + 1, st["swap"] % 3, s.since < 1]]
            elif not slam:
                st["swap"] += 1
                st["knocks"] = st["knocks"][-3:] + [[0.0, axis, n % 2, at[1 - axis], st["swap"] % 3]]
                if pair and axis == 0:
                    st["knocks"].append([0.0, 0, 1 - n % 2, at[1], (st["swap"] + 1) % 3])
    now, then = c[SET[st["swap"] % 3]], c[SET[(st["swap"] + 1) % 3]]

    # --- the walls it knocks ---------------------------------------------------------
    for one in st["knocks"]:
        one[0] += beats
        age, axis, high, spot, tint = one
        idx = st["walls"][axis][high]
        off = np.abs((y if axis == 0 else x)[idx] - spot)
        lit = np.clip((0.15 + 1.5 * age - off) * 14, 0, 1) * np.clip((off - 0.75 * (age - 1.2)) * 14, 0, 1)
        rgb[idx] += c[SET[tint]] * (lit * depth[idx] * np.clip(4.0 - age, 0, 1) * alive * 0.95)[:, None]
    st["knocks"] = [one for one in st["knocks"] if one[0] < 4]

    # --- dead in the corner -------------------------------------------------------------
    for one in st["rings"]:
        one[0] += beats
        age, where, tint, first = one
        far = st["from"][:, where]
        head = 0.10 + 0.42 * age
        head += 0.20 * first  # the one everybody waited for comes in fast, all three colours of it
        long = 0.26 + 0.20 * first
        body = np.clip((head - far) * 30, 0, 1) * np.clip((far - head + long) * 30, 0, 1)
        echo = np.clip((head - long - 0.12 - far) * 30, 0, 1) * np.clip((far - head + 2 * long + 0.06) * 30, 0, 1)
        fade = np.clip(5 - age, 0, 1) * (0.5 + 0.5 * depth) * max(busy, first)
        rgb += c[SET[tint]] * (body * fade)[:, None] + c[SET[(tint + 1) % 3]] * (echo * fade * 0.9)[:, None]
        if first:
            spot = np.clip((0.30 - far) * 30, 0, 1) * np.clip((5 - age) / 3, 0, 1)
            rgb += c["bone"] * (spot * (0.6 + 0.4 * ear.thump))[:, None]
    st["rings"] = [one for one in st["rings"] if one[0] < 5]

    # --- the test card --------------------------------------------------------------------
    if ear.kick:
        st["bars"] += 1
    if ear.snap:
        st["roll_to"] += 0.5
        st["flick"] += 1
    st["roll_to"] += 0.10 * beats
    st["roll"] += (st["roll_to"] - st["roll"]) * (1 - np.exp(-beats / 0.25))
    if card:
        bar = np.where(st["level"], (x + 1) * 3.5 + st["bars"], (y + 1) * 2.5 - 2 * st["roll"])
        n = np.floor(bar).astype(int) % 6
        power = depth * busy * (0.75 + 0.25 * ear.thump)
        for i, name in enumerate(SET):
            rgb += c[name] * ((n == 2 * i) * power)[:, None]

    # --- the bass fills the sill, the snare slashes the top with static ---------------------------
    idx = st["sill"]
    fill = np.clip((ear.rumble * 1.05 - np.abs(x[idx])) * 20, 0, 1) * busy * (0.35 if card else 0.7)
    rgb[idx] = np.maximum(rgb[idx], then * fill[:, None])
    if ear.crack > 0.05:
        idx = st["static"]
        dash = st["luck"][st["flick"] % 16][st["cell"][idx]] < 0.32
        rgb[idx] += (0.4 * c["bone"] + 0.6 * then) * (dash * ear.crack * busy)[:, None]

    # --- the puff ------------------------------------------------------------------------------
    going = s.drops >= 1 and s.calm > 2 and s.since > 24
    st["puff"] += (going - st["puff"]) * (1 - np.exp(-beats / (3.0 if going else 1.5)))
    st["age"] = st["age"] + beats if going else 0.0 if st["puff"] < 0.02 else st["age"]
    if st["puff"] > 0.01:
        rise, big = min(1.3, 0.055 * st["age"]), min(1.5, 0.45 + 0.05 * st["age"])
        curl = 0.13 * np.sin(5 * x + 0.5 * st["age"]) + 0.10 * np.sin(8 * y - 0.8 * st["age"] + 2 * st["z"])
        far = np.sqrt(np.square(x) + np.square(y + 1.1 - rise) + 0.35 * np.square(st["z"] - 1)) + curl
        smoke = np.clip((big - far) * 2.6, 0, 1) * (0.45 + 0.55 * np.square(np.sin(3.2 * far - 0.35 * st["age"])))
        rgb *= 1 - 0.7 * st["puff"]
        rgb += c["puff"] * (smoke * st["puff"] * alive * (0.6 + 0.4 * h.level))[:, None]
    rgb *= s.light

    # --- the slab, last, with what it burnt into the screen -------------------------------------
    st["swell"] = max(ear.thump * busy, st["swell"] * np.exp(-beats / 0.8))
    if h.note:
        st["ghosts"] = st["ghosts"][-2:] + [[0.0, at.copy(), st["swap"] % 3]]
    shown = s.hero_light * alive * (0.45 if card else 1.0) * (1 - 0.8 * st["puff"])
    for one in st["ghosts"]:
        one[0] += beats
        old = np.zeros(f.cube.n, np.float32)
        throw(st, one[1], 0.12, old)
        rgb += c[SET[one[2]]] * (old * 0.6 * np.clip(1 - one[0] / 4, 0, 1) * shown)[:, None]
    st["ghosts"] = [one for one in st["ghosts"] if one[0] < 4]
    slab = np.zeros(f.cube.n, np.float32)
    wide = 0.17 + 0.16 * st["swell"] + 0.06 * h.level
    throw(st, at, wide, slab)
    rgb *= (1 - 0.85 * slab * shown)[:, None]
    rgb += (now + (1 - now) * 0.22 * h.shine) * (slab * shown)[:, None]
    if pair:
        twin = np.zeros(f.cube.n, np.float32)
        throw(st, at * np.array([-1, -1, 1]), wide, twin)
        rgb += then * (twin * (1 - slab) * shown)[:, None]
