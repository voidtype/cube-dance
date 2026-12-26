"""A wooden marble run. One heavy marble of bottle-blue glass rolls along a tilted beam across the front, gathers
speed, plunges down a shaft, clacks on the floor, rolls back and is cranked up to go again, warming the wood it
touches. At the drop the gate lifts and a dozen pour down all four shafts, dropping from peg to peg and elbowing
each other out of time, while the brass pegs clack with the snare and the beams see-saw on the kick. Then they race
round a tipping wooden dish, and then the kick fires them back up the shafts like a pinball table.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shaftin'", "artist": "Skope", "bpm": 110.0, "seconds": 253}
SWATCHES = {"glass": "#0838ff", "rim": "#35b8ff", "glint": "#f0fbff", "wood": "#a8480c", "honey": "#ff9c38",
            "brass": "#ffd070"}
IN = 1.15  # metres from the middle to the centre of a beam
PEGS = np.array([1.15, 0.58, 0.0, -0.58, -1.15], np.float32)
COUNT = 12


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    along = np.where((ax <= ay) & (ax <= az), x, np.where((ay <= ax) & (ay <= az), y, z))
    grain = np.sin(9 * (x + y + z) - 2.4 * along + 2.2 * np.sin(2.3 * along))
    rng = cube.rng
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "xyz": np.asarray(cube.xyz, np.float32),
            "x": x, "y": y, "z": z, "wood": np.where(grain > -0.25, 1.0, 0.38).astype(np.float32),
            "post": (ax > 0.95) & (az > 0.95), "warm": np.zeros(cube.n, np.float32),
            # four marbles to each front shaft and two to each back one
            "sx": np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1], np.float32),
            "sz": np.array([1] * 8 + [-1] * 4, np.float32),
            "phase": np.array([0, 1, 2, 3, 4, 5, 6, 7, 1, 3, 5, 7], float) + 0.45 * rng.random(COUNT),
            "rate": 0.88 + 0.3 * rng.random(COUNT), "lone": 0.0, "shove": 0.0, "clack": 0.0, "gate": 0.0,
            "tip": 1.0, "see": 0.0, "race": 0.0, "fly": np.zeros(COUNT), "vel": np.zeros(COUNT), "spin": 0.0,
            "hits": 0, "peg": np.zeros(COUNT, int), "knock": np.zeros((4, 5))}


def _one(p):
    """Where the lone marble is, 0 to 8 beats: along, down, back, and up again."""
    if p < 3:
        u = (p / 3) ** 1.6
        return (-IN + 2 * IN * u, IN - 0.10 * (2 * u - 1), IN)
    if p < 4:
        return (IN, IN - 0.10 - (2 * IN - 0.10) * (p - 3) ** 2, IN)
    if p < 6.5:
        u = 1 - (1 - (p - 4) / 2.5) ** 1.5
        return (IN - 2 * IN * u, -IN, IN)
    u = (p - 6.5) / 1.5 * 3
    return (-IN, -IN + 2 * IN * (np.floor(u) + min(1.0, 2 * (u % 1))) / 3, IN)


def _pour(st):
    """Every marble's place: out along the top beam, down from peg to peg, and off along the floor."""
    p = st["phase"] % 8
    fall = np.clip(p - 2, 0, 4)
    step = np.minimum(fall.astype(int), 3)
    y = PEGS[step] + (PEGS[step + 1] - PEGS[step]) * (fall - step) ** 2
    out = np.where(p < 2, (p / 2) ** 2, np.where(p < 6, 1.0, (1 - np.clip((p - 6) / 2, 0, 1)) ** 1.4)) * IN
    front = st["sz"] > 0
    x = np.where(front, st["sx"] * out, st["sx"] * IN)
    z = np.where(front, IN, -out)
    return np.stack((x, y, z), 1).astype(np.float32), step + (p > 2) * 1 + (p > 6) * 1


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    x, y, z, xyz = st["x"], st["y"], st["z"], st["xyz"]
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm
    if f.discontinuity:
        st["warm"][:] = 0
        st["fly"][:] = st["vel"][:] = 0
    if ear.kick:
        st["tip"] = -st["tip"]
        st["shove"] = 1.0
    if ear.snap:
        st["hits"] += 1
    st["shove"] *= np.exp(-beats / 0.45)
    st["clack"] = 1.0 if ear.snap else st["clack"] * np.exp(-beats / 0.4)
    st["see"] += (st["tip"] - st["see"]) * (1 - np.exp(-beats / 0.18))
    st["knock"] *= np.exp(-beats / 0.4)
    st["spin"] += beats * (0.5 + st["shove"])
    pouring = s.drops > 0 and storm > 0.4 or s.drops == 0 and s.opened > 96 and drive > 0.5
    scene = (s.scene + 2 * max(0, s.drops - 1)) % 3 if pouring else -1
    push = 1 + 0.9 * st["shove"]

    # --- where the marbles are
    if scene == -1:
        before = st["lone"]
        st["lone"] = (st["lone"] + beats * (0.45 + 0.55 * drive)) % 8
        if ear.beat and drive > 0.4:  # the plunge lands with the beat
            st["lone"] += 0.3 * (np.round(st["lone"]) - st["lone"])
        if before < 4 <= st["lone"]:
            st["knock"][0, 4] = 1.0
        at = [_one(st["lone"] % 8)]
        if drive > 0.5 and s.opened > 32:  # a second one sets off half a lap behind
            at.append(_one((st["lone"] + 4) % 8))
        centres = np.array(at, np.float32)
        size = 0.36
    elif scene == 0:
        st["phase"] += beats * st["rate"] * 0.85 * push
        centres, peg = _pour(st)
        for i in np.flatnonzero(peg != st["peg"]):
            q = (0 if st["sx"][i] > 0 else 1) + (0 if st["sz"][i] > 0 else 2)
            if 0 < peg[i] < 6:
                st["knock"][q, min(4, peg[i] - 1)] = 1.0
        st["peg"] = peg
        size = 0.27
    elif scene == 1:  # round the rim of a tipping dish, in a pack that bunches and spreads
        st["race"] += beats * (0.13 + 0.10 * st["shove"])
        lap = st["race"] + np.arange(8) / 8 + 0.035 * np.sin(2 * np.pi * (st["race"] * 2 + np.arange(8) * 0.37))
        way = 2 * np.pi * lap
        cx, cz = np.cos(way), np.sin(way)
        wide = IN / np.maximum(np.abs(cx), np.abs(cz))
        cx, cz = cx * wide, cz * wide
        centres = np.stack((cx, _dish(st, cx, cz), cz), 1).astype(np.float32)
        size = 0.32
    else:  # each kick fires them up the shafts and gravity brings them down
        if ear.kick:
            odd = np.arange(COUNT) % 4 < 2
            go = odd if st["tip"] > 0 else ~odd
            st["vel"] = np.where(go | (st["fly"] < 0.3), 2.6 + 0.5 * st["rate"] + 0.12 * (np.arange(COUNT) // 2), st["vel"])
        st["vel"] -= beats * 2.3
        st["fly"] += beats * st["vel"]
        low = st["fly"] < 0
        st["vel"] = np.where(low, -0.4 * st["vel"], st["vel"])
        st["fly"] = np.clip(st["fly"], 0, 2.35)
        centres = np.stack((st["sx"] * IN, st["fly"] - IN, st["sz"] * IN), 1).astype(np.float32)
        size = 0.28
    size = size * (1 + 0.10 * h.level)

    # --- the wood. Beams see-saw on the kick, the shafts hum with the bass
    plank = np.where(z > 0, 1.0, -1.0) * st["see"] * np.where(np.abs(x) > np.abs(z), z, x) / 1.3
    lifted = np.clip(0.5 + 0.9 * plank * np.sign(y), 0, 1)
    rail = 0.14 + 0.44 * lifted * drive * (0.5 + 0.5 * st["shove"])
    shaft = 0.12 + 0.36 * ear.rumble * drive
    wood = st["wood"] * np.where(st["post"], shaft, rail)
    if scene == 1:
        dish = np.abs(y - _dish(st, x, z))
        wood = wood * 0.35 + st["wood"] * (dish < 0.17) * (0.55 + 0.35 * st["shove"])
    if scene == 2:  # the shafts light up behind the marbles, like a strength tester
        wood *= 0.8
        for q, (a, b) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1))):
            mine = (st["sx"] == a) & (st["sz"] == b)
            high = float(centres[mine, 1].max())
            wood += st["wood"] * (st["post"] & (x * a > 0) & (z * b > 0) & (y < high)) * 0.45
    rgb += c["wood"] * (wood * alive)[:, None]
    rgb += c["honey"] * (st["warm"] * st["wood"] * alive * 0.62)[:, None]

    # --- brass pegs across the shafts, and the gate that holds the crowd of marbles back
    if scene in (0, 2):
        for q, (a, b) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1))):
            here = st["post"] & (x * a > 0) & (z * b > 0)
            for k in range(1, 5):
                on = max(st["knock"][q, k], 0.8 * st["clack"] * ((k + q + st["hits"]) % 2 == 0), 0.12)
                rgb += c["brass"] * ((here & (np.abs(y - PEGS[k] + size) < 0.045)) * on * alive)[:, None]
    elif st["knock"][0, 4] > 0.02:
        near = np.sqrt((x - IN) ** 2 + (y + IN) ** 2 + (z - IN) ** 2)
        ring = np.abs(near - 1.3 * (1 - st["knock"][0, 4])) < 0.10
        rgb += c["brass"] * (ring * st["knock"][0, 4] * alive)[:, None]
    if scene == -1 and drive > 0.3:  # the crank and the clapper: the lift's teeth light with the snare
        teeth = st["post"] & (z > 0) & (np.floor(y / 0.22 + st["spin"]) % 2 == 0)
        rgb += c["brass"] * (teeth * st["clack"] * drive * alive * 0.55)[:, None]
    rgb *= s.light

    # --- the marbles: dark glass, a bright rim, and a glint that rolls round inside
    st["warm"] *= np.exp(-beats / (1.6 if scene >= 0 else 2.6))
    best = np.full(len(x), 9.0, np.float32)
    glint = np.zeros(len(x), bool)
    turn = 2 * np.pi * st["spin"]
    for i, centre in enumerate(centres):
        off = xyz - centre
        gap = np.sqrt(np.einsum("ij,ij->i", off, off))
        np.minimum(best, gap, out=best)
        spot = off[:, 0] * np.cos(turn + i) + off[:, 1] * np.sin(turn + i)
        glint |= (gap < size) & (spot > 0.45 * size)
    ball = best < size
    st["warm"] = np.maximum(st["warm"], (best < size * 1.1).astype(np.float32))
    rgb[best < size + 0.05] = 0  # a thin dark edge so each one stands clear of the wood
    depth = np.clip(best / size, 0, 1)
    body = c["glass"] * 0.85 + (c["rim"] - c["glass"] * 0.85) * (depth ** 3)[:, None]
    power = alive * s.hero_light * (0.75 + 0.30 * h.level)
    rgb += body * (ball * power)[:, None]
    rgb += c["glint"] * (glint * power * 0.75)[:, None]


def _dish(st, x, z):
    """The height of the dish's rim, tipping round and rocking with the kick."""
    turn = 2 * np.pi * st["spin"] / 16
    return 0.42 * (x * np.cos(turn) + z * np.sin(turn)) + 0.22 * st["see"] * x
