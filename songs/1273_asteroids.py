"""Only the shadows of asteroids. A steady line of pale mint starlight stands on the frame and black, lumpy
rocks nobody ever sees tumble in front of it, biting it out in uneven winks. All that shows of a rock is the hole it
makes and a violet graze along its rim. Every growl of the bass throws one more rock across the line.

Intro: one lit post and slow rocks. Then the line grows into an arch. Breakdown: back to the one post,
nearly swallowed by a single huge rock. The drop: two giants come in from both ends, meet on the line, and the light
is shredded by a swarm of black chips flying out of the collision, which each kick shoves on. Every eight bars the
star moves: a side square with chips streaming past in one direction, a total eclipse with only thin crescents left,
two whole planes at once. The second drop starts with the two planes and its chips turn about their middle."""
import numpy as np
from cube_dance.songkit import Hero, Score, turned

API = 1
SONG = {"title": "Asteroids (Original Mix)", "artist": "Noisia, Prolix", "bpm": 172.0, "seconds": 337}
SWATCHES = {"star": "#cfffe2", "graze": "#7a2bff", "hot": "#ff4fd0"}
CHIPS = 80
# Which edges the starlight stands on, as pairs of corners
POST = ((1, 3),)
ARCH = POST + ((3, 7), (5, 7))
FRONT = ARCH + ((1, 5),)
SIDE = ((5, 7), (6, 7), (4, 6), (4, 5))
BOTH = FRONT + SIDE[1:]
ALL = BOTH + ((0, 2), (0, 4), (2, 6), (0, 1), (2, 3))


def setup(cube):
    corner = np.asarray(cube.corner_xyz) * 0.885  # the middle of each truss

    def line(pairs):
        off = np.full(cube.n, 9.0)
        for a, b in pairs:
            way = (corner[b] - corner[a]) / np.linalg.norm(corner[b] - corner[a])
            gap = cube.xyz - corner[a]
            along = np.clip(gap @ way, 0, np.linalg.norm(corner[b] - corner[a]))
            off = np.minimum(off, np.linalg.norm(gap - along[:, None] * way, axis=1))
        idx = np.flatnonzero(off < 0.30)
        xyz = cube.xyz[idx].astype(np.float32)
        flat = np.where(xyz[:, 2] > 0.9, xyz[:, 0], -0.2 - xyz[:, 2]).astype(np.float32)
        seen = np.stack((flat, xyz[:, 1]), 1)
        return {"idx": idx, "xyz": xyz, "seen": seen, "square": np.square(seen).sum(1)}

    r = cube.rng
    return {
        "hero": Hero("bass", 50, 300), "score": Score(),
        "lines": {k: line(v) for k, v in dict(post=POST, arch=ARCH, front=FRONT, side=SIDE, both=BOTH, all=ALL).items()},
        "rocks": [], "since_rock": 9.0, "slow": 9.0, "growl": 0.0, "clock": 0.0, "shock": 9.0,
        "home": (r.random((CHIPS, 2)) * 3.6 - 1.8).astype(np.float32),
        "drift": (r.normal(0, 1, (CHIPS, 2)) * 0.10).astype(np.float32),
        "size": (0.05 + 0.15 * r.random(CHIPS) ** 2).astype(np.float32),
        "slide": np.zeros(2, np.float32), "gone": np.zeros((CHIPS, 2), np.float32), "spin": 0.0,
    }


def throw(st, rng, line, size, beats, lead):
    """A rock whose path is sure to cross the line. ``lead`` is how far through its flight it starts."""
    aim = line["xyz"][rng.integers(len(line["xyz"]))]
    way = rng.normal(0, 1, 3)
    way /= np.linalg.norm(way) + 1e-6
    st["rocks"] = st["rocks"][-6:] + [{
        "aim": aim, "way": way, "size": size, "beats": beats, "age": lead * beats,
        "turn": rng.random(3) * 6.28, "tumble": rng.normal(0, 1, 3) * 0.35, "lumps": rng.random(4) * 6.28}]


def rock_gap(xyz, at, size, turn, lumps):
    """Metres to the skin of a lumpy rock, negative inside it."""
    p = turned(xyz, *turn, at=at)
    far = np.sqrt(np.square(p).sum(1)) + 1e-4
    u = p / far[:, None]
    skin = (1 + 0.24 * np.sin(3.1 * u[:, 0] + 1.7 * u[:, 1] + lumps[0]) + 0.17 * np.sin(5.3 * u[:, 1] - 2.0 * u[:, 2] + lumps[1])
            + 0.11 * np.sin(8.1 * u[:, 2] + 3.0 * u[:, 0] + lumps[2]))
    return far - size * skin


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rocks"], st["shock"] = [], 9.0
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.5
    calm = s.drive < 0.5 and not storm
    st["clock"] += beats
    st["since_rock"] += beats
    st["slow"] += beats
    st["growl"] = max(st["growl"] * np.exp(-beats / 0.5), h.level * h.on)

    # Where the star stands now
    second = s.drops > 0 and s.drops % 2 == 0
    if storm:
        where = (("both", "all", "side", "front") if second else ("front", "side", "all", "both"))[s.scene % 4]
    elif calm or s.opened < 32:
        where = "post"
    else:
        where = "arch"
    eclipse = storm and where == "all"
    line = st["lines"][where]
    xyz = line["xyz"]

    # Rocks: slow ones that are always about, and one thrown by each growl
    if h.note and st["since_rock"] > 0.9 and not calm:
        st["since_rock"] = 0.0
        throw(st, rng, line, 0.24 + 0.30 * rng.random() + 0.12 * h.level, 3.0, 0.40)
    if st["slow"] > (10 if calm else 6):
        st["slow"] = 0.0
        throw(st, rng, line, 0.75 if calm else 0.42 + 0.2 * rng.random(), 14 if calm else 9, 0.12)
    gap = np.full(len(xyz), 9.0, np.float32)
    for rock in st["rocks"]:
        rock["age"] += beats
        rock["turn"] = rock["turn"] + rock["tumble"] * beats
        way = (rock["age"] / rock["beats"] - 0.5) * 2 * (1.3 + rock["size"])
        gap = np.minimum(gap, rock_gap(xyz, rock["aim"] + rock["way"] * way, rock["size"], rock["turn"], rock["lumps"]))
    st["rocks"] = [r for r in st["rocks"] if r["age"] < r["beats"]]

    # The two giants close in from both sides before a drop
    if s.togo < 16 and not storm:
        near = 0.95 + 1.9 * s.togo / 16
        for side in (-1, 1):
            at = np.array([side * near, 0.55 * side, 1.15])
            gap = np.minimum(gap, rock_gap(xyz, at, 0.95, (side * st["clock"] * 0.12, 0.4, 0.2), (1.0 + side, 2.0, 3.0)))
    if eclipse:  # one rock nearly as big as the cube, wandering, so only crescents get past it
        t = st["clock"]
        at = (0.55 * np.sin(t * 0.196), 0.45 * np.sin(t * 0.147 + 1), 0.55 * np.cos(t * 0.196))
        gap = np.minimum(gap, rock_gap(xyz, at, 1.68, (t * 0.07, t * 0.05, 0.3), (0.5, 2.2, 4.0)))

    # The chips
    if s.drop:
        st["shock"] = 0.0
        st["gone"][:] = -st["home"] + np.array([0.0, 0.9], np.float32)
    st["shock"] += beats
    st["gone"] *= np.exp(-beats / 0.9)  # they fly out from where the giants met, then drift
    if storm and not eclipse:
        push = beats * (0.05 + 0.32 * ear.thump)
        if where == "side":
            st["slide"] += np.array([1.6 * push, 0.0], np.float32)
        elif second:
            st["spin"] += 0.7 * push
        else:
            st["slide"] += np.array([0.5 * push, -0.8 * push], np.float32)
        chips = (st["home"] + st["slide"] + st["drift"] * (st["clock"] % 512) + 1.8) % 3.6 - 1.8 + st["gone"]
        if second:
            a, b = np.cos(st["spin"]), np.sin(st["spin"])
            chips = chips @ np.array([[a, b], [-b, a]], np.float32)
        chips = chips.astype(np.float32)
        size = st["size"] * (1 + 0.25 * ear.thump)
        apart = line["seen"] @ chips.T
        apart *= -2
        apart += np.square(chips).sum(1) - np.square(size)
        close = (apart.min(1) + line["square"]) / 0.24  # about metres, close to the skin of a chip
        gap = np.minimum(gap, close)

    light = np.clip(gap / 0.025, 0, 1)
    rim = light * np.clip(1.4 - gap / (0.11 if storm else 0.15), 0, 1)
    steady = 0.95 if storm else 0.34 if calm else 0.46
    if eclipse:
        light = light * np.clip(1.5 - gap / 0.45, 0, 1)
    out = c["star"] * (light * (1 - 0.92 * np.minimum(rim, 1)) * steady * alive)[:, None]
    out *= s.light
    glow = (0.35 + 0.95 * st["growl"]) * alive * s.hero_light
    tone = c["graze"] + (c["hot"] - c["graze"]) * min(1.0, 0.8 * st["growl"] * storm)
    out += tone * (np.minimum(rim, 1) * glow)[:, None]
    if st["shock"] < 2.5:  # a ring of pink grit runs out along the light from the collision
        ring = np.abs(np.linalg.norm(line["seen"] - np.array([0.0, 1.2], np.float32), axis=1) - 1.7 * st["shock"])
        out += c["hot"] * (np.clip(1.4 - ring / 0.16, 0, 1) * np.clip(2.5 - st["shock"], 0, 1) * light)[:, None]
    rgb[line["idx"]] += np.clip(out, 0, 1).astype(np.float32)
