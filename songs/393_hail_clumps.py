"""Hail in clumps. Hard white stones frozen together in ugly bunches drop down the posts, bounce once on the
floor and jam into a heap that jumps at every kick, with a dented lime spark wherever something knocks. In the
breakdown the stones hang in the air, blue and slow, and drift into one lump. The drop smashes every bunch:
the stones ricochet from wall to wall along all twelve edges and spark in the corners they hit, bunch up and
burst again, then stampede round the frame. The growling bass is one huge ugly bunch that slams to a new place
on the front with each note."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Clusterfunk", "artist": "Noisia/Mefjus/Hybris", "bpm": 172, "seconds": 249}
SWATCHES = {"ice": "#f2f7ff", "slate": "#2f4fa8", "lime": "#a8ff00"}
KNOBS = {"stones": Knob(1.0, 0.5, 1.6), "speed": Knob(1.0, 0.3, 1.8)}
PADS = {"smash": Pad("fire", "lime"), "clump": Pad("hold", "ice")}

K = 4  # stones on an edge
# Edges: posts 0 front right, 2 front left, 4 back right, 6 back left; floor 1 7 8 9; roof 3 5 10 11
POSTS, FLOOR, ROOF, FRONT = [0, 2, 4, 6], [1, 7, 8, 9], [3, 5, 10, 11], [0, 1, 2, 10]
# Which way each edge runs in a stampede: round the front, the other way round the back, and along the sides
WAY = np.array([-1, -1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1.0])
SPOTS = np.array([[-1, 1], [0, -1], [1, 1], [-1, 0], [1, -1], [0, 1], [-1, -1], [1, 0]]) * 0.88
LUMPS = np.array([[0, 0, 0.27], [0.27, 0.10, 0.20], [-0.22, 0.17, 0.17], [-0.10, -0.27, 0.21], [0.20, -0.22, 0.14]])


def setup(cube):
    at = Place(cube)
    e = at.edge
    u = np.where(np.isin(e, POSTS), at.y, np.where(np.isin(e, (1, 5, 8, 10)), at.x, at.z)).astype(np.float32)
    rng = cube.rng
    # Each strip cuts a stone at a different width, so no stone is round
    dent = rng.uniform(0.62, 1.25, (len(cube.runs), K)).astype(np.float32)[at.run]
    size = rng.uniform(0.085, 0.165, (12, K))
    size[FRONT] *= 1.12
    size[[3, 4, 5, 6, 7, 8, 9, 11], -1] = 0.0  # one stone fewer away from the front
    return {"hero": Hero("bass"), "score": Score(), "at": at, "e": e, "u": u, "dent": dent, "size": size,
            "phase": rng.uniform(0, 2, (12, K)), "pace": rng.choice([0.45, 0.6, 0.8, 1.05], (12, K)),
            "bunch": rng.uniform(-0.55, 0.55, 12), "stick": np.array([0.0, 0.17, -0.15, 0.29]) + rng.uniform(-0.03, 0.03, (12, K)),
            "fall": np.full(12, 9.0), "sparks": np.zeros((12, 2)), "side": (u > 0).astype(int),
            "edge_near": np.clip((np.abs(u) - 0.66) * 12, 0, 1), "grit": (at.grain < 0.72).astype(np.float32),
            "front": (0.5 + 0.5 * np.clip(at.z + 0.5, 0, 1)).astype(np.float32), "face": at.z > 0.6,
            "jolt": 0.0, "crack": 0.0, "n": 0, "spot": 0, "gap": 9.0, "slam": 0.0, "tilt": 0.0, "clump": 0.0, "burst": 0.0}


def bounce(p):
    """A stone going to and fro between two walls."""
    return 0.9 * (1 - 2 * np.abs(p % 2.0 - 1))


def render(f, rgb):
    s, c, k = f.state, f.colour, f.knob
    q = s["score"].follow(f, s["hero"])
    ear, hero, beats = q.ear, s["hero"], f.dt / q.span
    if f.discontinuity:
        s["fall"][:], s["sparks"][:] = 9.0, 0.0
        s["jolt"] = s["crack"] = s["slam"] = s["burst"] = 0.0
    alive = min(1.0, 3 * f.energy)
    e, u, rng = s["e"], s["u"], f.cube.rng
    storming = q.since < 20 or q.storm > 0.6
    calm = 1 - q.drive
    floating = not storming and calm > 0.55 and q.calm > 3
    s["sparks"] *= np.exp(-beats / 0.30)
    s["jolt"] *= np.exp(-beats / 0.40)
    s["crack"] *= np.exp(-beats / 0.40)
    s["burst"] *= np.exp(-beats / 0.8)
    s["fall"] += beats
    if ear.beat:
        s["n"] += 1
        s["jolt"] = 1.0
    if ear.snap:
        s["crack"] = 1.0
    if q.drop or f.pad["smash"].pressed:
        s["burst"], s["n"] = 1.0, 0
        s["sparks"][:] = 1.0
        s["phase"] = np.where(rng.random((12, K)) < 0.5, 0.5, 1.5) + rng.uniform(-0.1, 0.1, (12, K))  # all from the middle
    n, scene = s["n"], (q.scene + (q.drops >= 2)) % 4

    size = s["size"] * k["stones"] * f.size
    glow = np.ones(12)
    if storming:
        # --- loose stones --------------------------------------------------------------------------
        was = np.floor(s["phase"])
        rush = beats * (0.55 + 0.7 * ear.rumble + 1.3 * s["jolt"] ** 2 + 1.5 * s["burst"]) * k["speed"]
        s["phase"] = s["phase"] + rush * s["pace"]
        hit = np.floor(s["phase"]) != was
        want = 0.0
        if scene == 1:  # freeze into bunches for two beats, smash for two
            want = float(n % 4 < 2)
        want = max(want, float(f.pad["clump"].held))
        s["clump"] += (want - s["clump"]) * (1 - np.exp(-beats / (0.16 if want else 0.10)))
        if scene == 2:  # it all blows down: posts pour, the floor jumps
            pos = bounce(s["phase"])
            pour = s["phase"][POSTS] * 0.8 % 1.0
            pos[POSTS] = 1.05 - 2.1 * pour ** 1.4
        elif scene == 3:  # the stampede
            pos = (s["phase"] * 0.62 % 1.0 * 2.2 - 1.1) * WAY[:, None]
        else:
            pos = bounce(s["phase"])
        pos = pos + (s["bunch"][:, None] + s["stick"] - pos) * s["clump"]
        rim = (pos > 0).astype(int)
        for side in (0, 1):  # which corners just got knocked
            s["sparks"][:, side] = np.maximum(s["sparks"][:, side], (hit & (rim == side) & (s["size"] > 0)).any(axis=1) * (1 - s["clump"]))
        size = size * (1 + 0.30 * s["jolt"])
        glow[ROOF] = 0.8 if scene != 2 else 0.5
    elif floating:
        # --- hanging in the air, drawing together ----------------------------------------------------
        s["phase"] = s["phase"] + beats * 0.035 * s["pace"]
        want = np.clip(q.calm / 40, 0, 0.75) + 0.4 * ear.lift
        s["clump"] += (min(1.0, want) - s["clump"]) * (1 - np.exp(-beats / 3))
        pos = bounce(s["phase"]) + 0.03 * np.sin(s["phase"] * 40)
        home = np.where(np.isin(np.arange(12), POSTS), 0.35, s["bunch"] * 0.5)[:, None]
        pos = pos + (home + s["stick"] - pos) * s["clump"]
        size = size * (0.85 + 0.35 * ear.voice + 0.4 * ear.rumble)
        glow[:] = 0.7
    else:
        # --- clumps falling on the beat ----------------------------------------------------------------
        s["clump"] = 0.0
        act = min(3, q.opened // 24) if not q.drops else 3
        if ear.beat:
            i = n % 2
            s["fall"][[2, 0][i]] = 0.0
            if act >= 1:
                s["fall"][[4, 6][i]] = -0.25
        a = s["fall"]
        landed = (a >= 0.8) & (a - beats < 0.8)
        s["sparks"][landed, 0] = 1.0
        b = np.clip((a - 0.8) / 0.75, 0, 1)
        drop = np.where(a < 0.8, 1.15 - 1.98 * (np.maximum(a, 0) / 0.8) ** 2, -0.80 + 1.5 * b * (1 - b))
        pos = drop[:, None] + s["stick"] * 1.1
        size = size * 1.25
        # The heap along the floor, thicker with each act, jumping at the knocks
        heap = np.array([-0.82, 0.80, -0.52, 0.47])
        hop = 0.10 * s["jolt"] * np.array([1, -1, 1, -1]) * (1 if n % 2 else -1)
        pos[FLOOR] = heap + hop
        size[FLOOR] *= (np.arange(K) < 1 + act) * (1.1 + 0.3 * s["jolt"])
        # More of it rattling under the roof
        pos[ROOF] = heap * 0.9 + 0.05 * np.sin(f.t / q.span * 25 + np.arange(4)) * ear.rumble
        size[ROOF] *= (np.arange(K) < act) * (0.45 + 0.75 * ear.rumble)
        glow[ROOF], glow[[4, 6]] = 0.55, 0.7

    # --- draw the stones -----------------------------------------------------------------------------
    away = np.abs(u[:, None] - pos[e].astype(np.float32)) / np.maximum(size[e].astype(np.float32) * s["dent"], 1e-4)
    stone = away.min(axis=1)
    core = (stone < 0.62).astype(np.float32)
    shell = ((stone >= 0.62) & (stone < 1.0)).astype(np.float32)
    lit = s["front"] * glow[e] * alive
    cold = 0.75 * calm if floating else 0.0
    rgb += c["ice"] * (core * lit * (1 - cold) * (0.62 + 0.30 * s["jolt"]))[:, None]
    rgb += c["slate"] * ((shell * 0.95 + core * cold) * lit)[:, None]

    # --- sparks in the corners, and the stones crack lime on the snare ------------------------------------
    spark = s["sparks"][e, s["side"]] * s["edge_near"] * s["grit"]
    rgb += c["lime"] * (spark * lit * 0.95)[:, None]
    if not floating:
        rgb += c["lime"] * (shell * s["crack"] * lit * 1.0)[:, None]

    # --- the big bunch: every growl throws it somewhere else on the front ------------------------------------
    s["gap"] += beats
    if hero.note and s["gap"] > 0.45 and not floating:
        s["spot"], s["gap"], s["slam"] = (s["spot"] + 1) % 8, 0.0, 1.0
        s["tilt"] += 2.1
    s["slam"] *= np.exp(-beats / 0.4)
    big = hero.shine * (0.45 + 0.55 * hero.level) * (0.25 if floating else 1.0) * (1.0 if storming else 0.8)
    if big > 0.03:
        mid = SPOTS[s["spot"]]
        ca, sa = np.cos(s["tilt"]), np.sin(s["tilt"])
        grow = (0.72 + 0.38 * hero.level + 0.25 * s["slam"]) * k["stones"]
        x, y = (s["at"].x - mid[0]) / grow, (s["at"].y - mid[1]) / grow
        d = np.full(len(x), 9.0)
        for lx, ly, r in LUMPS:
            d = np.minimum(d, np.hypot(x - lx * ca + ly * sa, y - lx * sa - ly * ca) - r * (0.8 + 0.35 * s["dent"][:, 0]))
        lump = s["face"] * (d < 0)
        moat = s["face"] * (d < 0.13)
        rgb *= (1 - 0.95 * moat * min(1.0, big * 1.5))[:, None]
        rgb *= q.light
        edge = lump & (d > -0.07)
        rgb += c["ice"] * ((lump & ~edge) * big * 1.1 * alive * q.hero_light)[:, None]
        rgb += c["lime"] * (edge * big * (0.55 + 0.6 * s["slam"]) * alive * q.hero_light)[:, None]
    else:
        rgb *= q.light
