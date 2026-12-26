"""Grave robbers wake the scarabs. The cube is a painted burial shaft: courses of gold glyphs in torchlight.
Out of the bottom corner nearest the crowd come the beetles, black bodies that are holes in the light with a
wet green rim. They climb in rolling sheets on every kick and eat the gold until one torch is left on the
front top rail. Then it's knocked down: a flare of raw orange with ragged edges. Each kick makes every beetle
bolt outward from the fire, each snare opens their wing cases, the bass feeds the flame. After five bars they
turn round and come back for it, smother it to an ember, and it breaks out somewhere else on the front.
Later the fire splits in two and they run between the flames.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Scarabs (VIP - FABRICLIVE Edit)", "artist": "Ed Rush", "bpm": 174.0, "seconds": 182}
SWATCHES = {"gold": "#ff9a14", "ochre": "#c24a06", "flame": "#ff3c00", "heart": "#ffd27a", "shell": "#06dc38",
            "wing": "#b8ffd0"}

COUNT = 22
NEST = 5  # right, bottom, front
# Where the fire lands, metres. All of it on the front.
SPOTS = np.array([[0.0, -1.28, 1.28], [-1.28, 0.1, 1.28], [0.6, 1.28, 1.28], [1.28, -0.5, 1.28], [-0.7, -1.28, 1.28]],
                 np.float32)
TORCH = np.array([-0.35, 1.28, 1.28], np.float32)
BIT = np.array([4, 2, 1])


def setup(cube):
    at, rng = Place(cube), cube.rng
    xyz = cube.xyz.astype(np.float32)
    axis = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    along = xyz[np.arange(cube.n), axis] + 1.32
    # Painted courses: blocks of uneven length along each edge, some gold, some ochre, some left bare
    cell = np.minimum((along / 0.165).astype(int), 15)
    kind = rng.random((12, 16))
    paint = kind[at.edge, cell]
    gap = (along / 0.165) % 1.0 > 0.14
    gold = ((paint < 0.32) & gap).astype(np.float32)
    ochre = ((paint > 0.80) & gap).astype(np.float32)
    way = np.where(axis == 1, xyz[:, 1], 0.55 * np.hypot(xyz[:, 0] - 1.3, xyz[:, 2] - 1.3) + xyz[:, 1])
    return {"hero": Hero("bass", 45, 240), "score": Score(), "at": at, "xyz": xyz, "sq": np.square(xyz).sum(1),
            "gold": gold, "ochre": ochre, "way": way.astype(np.float32), "corners": np.asarray(cube.corner_xyz, np.float32),
            "ragged": (rng.random((12, 40))[at.edge, np.minimum((along / 0.066).astype(int), 39)]).astype(np.float32),
            "front": np.where(at.z > 0.8, 1.0, 0.62).astype(np.float32), "rng": np.random.default_rng(7),
            "start": np.full(COUNT, NEST), "axis": np.arange(COUNT) % 3, "p": np.linspace(0, 0.95, COUNT),
            "pace": 0.75 + 0.5 * rng.random(COUNT), "eaten": -1.45, "burn": -1.0, "fires": 0, "travel": 0.0,
            "goal": 0.0, "open": 0.0, "flare": 0.0}


def places(st):
    here = st["corners"][st["start"]]
    return here + (st["corners"][st["start"] ^ BIT[st["axis"]]] - here) * st["p"][:, None].astype(np.float32)


def scurry(st, fires, go, flee, top):
    """Run every beetle ``go`` edges, away from the fire or towards it. While they climb, ``top`` is their limit."""
    start, axis, p, rng = st["start"], st["axis"], st["p"], st["rng"]
    here, there = st["corners"][start], st["corners"][start ^ BIT[axis]]

    def heat(at):
        return np.sqrt(np.square(at[:, None] - fires[None]).sum(2)).min(1)
    if fires is not None:
        wrong = heat(places(st)) - heat(there * 0.25 + places(st) * 0.75)
        turn = (wrong > 0.02) if flee else (wrong < -0.02)
        start[turn] ^= BIT[axis[turn]]
        p[turn] = 1 - p[turn]
    else:
        turn = (places(st)[:, 1] > top) & (axis == 1) & (there[:, 1] > here[:, 1])
        start[turn] ^= BIT[axis[turn]]
        p[turn] = 1 - p[turn]
    p += go * st["pace"]
    for i in np.flatnonzero(p >= 1):
        start[i] ^= BIT[axis[i]]
        p[i] = min(p[i] - 1, 0.9)
        ways = [a for a in range(3) if a != axis[i]]
        if fires is None:
            axis[i] = ways[rng.integers(2)]
        else:
            ends = st["corners"][[start[i] ^ BIT[a] for a in ways]]
            best = heat(ends)
            axis[i] = ways[int(best.argmax() if flee else best.argmin()) if rng.random() < 0.75 else rng.integers(2)]


def render(f, rgb):
    st, h = f.state, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, min(0.15, f.dt / s.span)
    if f.discontinuity:
        st["eaten"], st["burn"], st["fires"] = -1.45, -1.0, 0
        st["start"][:] = NEST
        st["p"][:] = np.linspace(0, 0.95, COUNT)
    loud = float(np.clip(f.energy * 3, 0, 1))
    if ear.kick:
        st["goal"] += 0.24
    if ear.snap:
        st["open"] = 1.0
    st["open"] *= np.exp(-step / 0.4)
    st["flare"] *= np.exp(-step / 1.2)

    # The gold goes in about 16 bars. Then the torch falls, on a bar, or sooner if the song drops.
    burning = st["burn"] >= 0
    if not burning:
        st["eaten"] = min(1.25, st["eaten"] + 2.7 / 64 * step * (0.6 + 0.4 * s.drive))
        if s.drop or (st["eaten"] > 1.2 and s.drive > 0.4 and ear.beat and ear.beats % 4 == 0):
            st["burn"], st["fires"], st["flare"], burning = 0.0, 0, 1.0, True
    else:
        st["burn"] += step * (0.3 + 0.7 * s.drive)
        if st["burn"] >= 32 and (ear.beat or st["burn"] > 33) or s.drop:
            st["burn"], st["flare"] = 0.0, 1.0
            st["fires"] += 1
    b, n = st["burn"], st["fires"]
    back = burning and b > 20

    smooth = 1 - np.exp(-step * 9)
    move = (st["goal"] - st["travel"]) * smooth
    st["travel"] += move
    fires = None
    if burning:
        fires = SPOTS[[n % 5]] if n < 3 else SPOTS[[n % 5, (n + 2) % 5]]
    scurry(st, fires, move * 0.9 + 0.03 * step * loud, not back, st["eaten"] + 0.8)  # scouts go ahead of the sheet

    # Beetles, and how far every light is from the nearest one
    at = places(st)
    away = np.sqrt(np.maximum((st["sq"][:, None] + np.square(at).sum(1)[None] - 2 * st["xyz"] @ at.T).min(1), 0))
    body = away < 0.17
    rim = np.clip(1.5 - np.abs(away - 0.21) / (0.035 + 0.035 * st["open"]), 0, 1)

    C = f.colour
    if not burning:
        edge = st["eaten"] + 0.12 * np.sin(st["xyz"][:, 0] * 5 + st["travel"] * 4) + 0.10 * (st["ragged"] - 0.5)
        whole = st["xyz"][:, 1] > edge
        torch = np.sqrt(np.square(st["xyz"] - TORCH).sum(1))
        lit = (0.55 + 0.30 * h.level) * whole * np.clip(1.25 - 0.22 * torch, 0.3, 1) * st["front"]
        rgb += (st["gold"] * lit)[:, None] * C["gold"] + (st["ochre"] * lit * 0.8)[:, None] * C["ochre"]
        # the last torch
        size = 0.30 + 0.14 * h.level + 0.10 * st["ragged"]
        rgb += np.clip((size - torch) * 8, 0, 1)[:, None] * C["flame"]
        rgb += np.clip((size * 0.5 - torch) * 10, 0, 1)[:, None] * C["heart"]
        # the sheets: rows of shells rolling up from the nest
        row = (st["way"] - st["travel"]) / 0.42
        shells = np.abs(row - np.round(row)) * 0.42 < 0.05 + 0.03 * st["open"]
        shells = shells & ~whole
        green = 0.62 * float(np.clip((1.2 - st["eaten"]) * 3, 0.2, 1))  # nearly dark by the last torch
    else:
        far = np.sqrt(np.square(st["xyz"][:, None] - fires[None]).sum(2)).min(1)
        rise = 1.0 if b < 20 else max(0.0, 1 - (b - 20) / 10)
        size = 0.22 + rise * (0.75 + 0.35 * h.level + 0.60 * ear.thump) + 0.9 * st["flare"]
        size = size * (0.45 + 0.55 * loud)
        lick = size * (0.72 + 0.45 * st["ragged"])
        fire = np.clip((lick - far) * 9, 0, 1) * st["front"]
        heart = np.clip((lick * 0.28 - far) * 8, 0, 1)
        rgb += fire[:, None] * C["flame"] * np.float32(0.95)
        rgb += heart[:, None] * C["heart"] * np.float32(0.8)
        glow = np.clip((size * 1.9 - far) * 3, 0, 1) * (1 - fire) * st["front"] * 0.55
        rgb += (st["gold"] * glow)[:, None] * C["gold"]
        # shells bolting away from the fire, or closing in on it
        row = (far + (st["travel"] if back else -st["travel"])) / 0.55
        shells = (np.abs(row - np.round(row)) * 0.55 < 0.065 + 0.04 * st["open"]) & (far > lick)
        green = 0.7
    shine = np.float32(st["open"] * 0.5)
    colour = C["shell"] * (1 - shine) + C["wing"] * shine
    rgb += (shells * st["front"] * np.float32(green * (0.35 + 0.65 * loud)))[:, None] * colour
    rgb[body] = 0
    np.maximum(rgb, (rim * (0.3 + 0.7 * loud))[:, None] * colour, out=rgb)
    rgb *= s.light if burning else max(s.light, 0.25 * s.hero_light)
