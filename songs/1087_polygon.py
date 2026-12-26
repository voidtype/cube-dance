"""A ball bolted together from sticks. Magenta rods click in one by one, three make a triangle, and cold cyan
panels snap into the gaps until a twenty-sided solid fills the frame. The lights only show where its seams and
flat sides cut the truss, so when it tips over onto its next side, once a beat, whole hard-edged plates jump.

At the drop every joint lets go: the panels shrink apart in the air on the kick and slam shut on the snare. Then it
hardens into a star, with nested triangles racing out of every side. The next drop is another solid, with twelve
five-sided plates and the colours the other way round. The singer lights the plates that face the crowd, one
for each word. In a breakdown it's only thin rods, turning slowly.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Polygon", "artist": "ShockOne, Reija Lee", "bpm": 175, "seconds": 378}
SWATCHES = {"rod": "#ff149a", "panel": "#12c8ff", "bolt": "#fff2fb", "deep": "#3a10c8"}
G = (1 + 5**0.5) / 2
# Directions of the flat sides, one of each opposite pair
TWENTY = np.array([(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1), (0, 1 / G, G), (0, 1 / G, -G), (1 / G, G, 0),
                   (1 / G, -G, 0), (G, 0, 1 / G), (G, 0, -1 / G)]) / 3**0.5
TWELVE = np.array([(0, 1, G), (0, 1, -G), (1, G, 0), (1, -G, 0), (G, 0, 1), (G, 0, -1)]) / (1 + G * G) ** 0.5
SOLIDS = ((TWENTY, 0.7297, 1.0), (TWELVE, 1.1071, 2.0))  # sides, how far to tip to land on the next, seam scale
# The four sides of the front, where the crowd looks: top, right, bottom, left
FRONT = np.array([(0, 1, 1), (1, 0, 1), (0, -1, 1), (-1, 0, 1)]) / 2**0.5
AXES = np.array([(1.0, 0, 0), (0, 0, 1.0), (0, 1.0, 0), (-0.7071, 0.7071, 0)])


def turn(axis, angle):
    a, b, c = axis
    k = np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def setup(cube):
    return {
        "hero": Hero("voice", 300, 1300), "score": Score(), "at": Place(cube),
        "xyz": np.array(cube.xyz, np.float32), "row": np.arange(cube.n),
        "pose": turn((0.6, 0.8, 0.0), 0.5), "axis": 0, "tip": 1.0, "beat": 0,
        "mix": np.array(cube.rng.permutation(20)), "built": 0.0, "phase": 0.0,
        "kick": 9.0, "snare": 9.0, "kicks": 0, "snares": 0, "arrived": 999.0, "word": 0,
        "hit": np.zeros(20), "sung": np.zeros(20),
    }


def render(f, rgb):
    q, c, h = f.state, f.colour, f.state["hero"]
    s = q["score"].follow(f, h)
    ear, beats, drive = s.ear, f.dt / s.span, s.drive
    if f.discontinuity:
        q.update(kick=9.0, snare=9.0, arrived=999.0)
        q["hit"][:] = q["sung"][:] = 0
    for name in ("kick", "snare", "arrived"):
        q[name] += beats
    alive = min(1.0, 3 * f.energy)
    if s.drop:
        q["arrived"], q["built"] = 0.0, 1.0
    storm = float(np.clip(s.storm * 1.6, 0, 1)) * drive if s.drops else 0.0
    scene = int(q["arrived"] // 32) % 3
    sides, step, wide = SOLIDS[(s.drops - 1) % 2 if s.drops else 0]
    n = len(sides)
    hold = float(np.clip(s.togo / 8, 0, 1)) if s.togo < 8 else 1.0

    kick = snare = False
    if drive > 0.3:
        if ear.kick and q["kick"] > 0.8 or ear.beat and q["kick"] > 2.4:
            kick, q["kick"], q["kicks"] = True, 0.0, q["kicks"] + 1
        elif (ear.snap and q["snare"] > 1.4 or ear.beat and q["snare"] > 2.4) and q["kick"] > 0.4:
            snare, q["snare"], q["snares"] = True, 0.0, q["snares"] + 1
    thump, crack = np.exp(-q["kick"] / 0.5), np.exp(-q["snare"] / 0.5)

    # --- how it lies: it tips onto the next side on each beat, or just drifts when there is none
    if ear.beat and drive > 0.4:
        q["pose"] = turn(AXES[q["axis"]], step * min(q["tip"], 1.0)) @ q["pose"]
        q["beat"] += 1
        q["axis"], q["tip"] = q["beat"] // 4 % 4, 0.0
    if drive > 0.4:
        q["tip"] = min(1.0, q["tip"] + beats * 3.0)
        lean = q["tip"] ** 2 * (3 - 2 * q["tip"])
        pose = turn(AXES[q["axis"]], step * lean) @ q["pose"]
    else:
        if q["tip"]:
            q["pose"], q["tip"] = turn(AXES[q["axis"]], step * q["tip"] ** 2 * (3 - 2 * q["tip"])) @ q["pose"], 0.0
        q["pose"] = turn((0.28, 0.96, 0.0), beats * 0.06) @ q["pose"]
        pose = q["pose"]
    ways = (sides @ pose.T).astype(np.float32)

    # --- which side each light is on, and how far it is from the seam with the next one
    lean = q["xyz"] @ ways.T
    size = np.abs(lean)
    a = size.argmax(axis=1)
    first = size[q["row"], a]
    side = a * 2 + (lean[q["row"], a] < 0)
    size[q["row"], a] = 0
    b = size.argmax(axis=1)
    seam = (first - size[q["row"], b]) / wide  # 0 on a rod, about 0.5 in the middle of a side
    other = b * 2 + (lean[q["row"], b] < 0)
    facing = np.concatenate((ways, -ways)).reshape(2, n, 3).transpose(1, 0, 2).reshape(2 * n, 3)

    def at_front(i):
        return int((facing @ FRONT[i % 4]).argmax())

    q["hit"] *= np.exp(-beats / 0.4)
    q["sung"] *= np.exp(-beats / (0.7 if drive > 0.5 else 1.6))
    if kick:  # top and bottom of the front, then the two sides
        for i in (0, 2):
            q["hit"][at_front(q["kicks"] + i)] = 1.0
    if h.note:
        q["word"] += 1
        q["sung"][at_front(q["word"])] = 1.0
        if drive < 0.5:
            q["sung"][at_front(q["word"] + 2)] = 0.6

    # --- building it: the rods first, then the panels
    if drive > 0.5 and not s.drops:
        q["built"] = min(1.0, q["built"] + beats / 200)
    if not s.drops and drive <= 0.5:
        q["built"] = max(q["built"], 0.25)
    built = max(q["built"], 0.12)
    order = ((side + 1) * (other + 1) * 7 % 31) / 31.0  # the same from either side of a rod
    placed = np.clip((built * 1.8 - order) * 40, 0, 1)
    click = placed * np.clip(1 - (built * 1.8 - order) / 0.07, 0, 1)
    swap = s.drops % 2 == 0 and s.drops > 0
    rod, panel = (c["panel"], c["rod"]) if swap else (c["rod"], c["panel"])
    thick = 0.032 + 0.013 * drive + 0.030 * crack * drive
    on_rod = np.clip((thick - seam) * 60, 0, 1) * placed
    rgb += rod * (on_rod * (0.45 + 0.75 * crack * drive) * alive * (0.4 + 0.6 * hold))[:, None]
    rgb += c["bolt"] * (on_rod * (0.8 * click + 0.7 * crack * storm) * alive)[:, None]

    # --- the panels
    order = q["mix"][q["mix"] < 2 * n]
    snapped = order < (built - 0.3) / 0.7 * 2 * n
    chosen = (order + q["beat"]) % 4 == 0
    loose = 0.07 + (0.05 + 0.20 * storm) * thump * drive + 0.25 * (1 - hold) + 0.10 * (q["arrived"] < 4)  # the joints let go
    whole = np.clip((seam - loose) * 50, 0, 1)
    plates = (snapped & chosen) * (0.50 + 0.45 * storm) * drive * hold
    if storm > 0.4 and scene >= 1:  # the star: triangles inside triangles, flying outwards
        q["phase"] += beats * (0.75 if scene == 1 else 1.0)
        rings = ((seam * 5.5 + q["phase"]) % 1) < 0.33
        star = rings * (seam > 0.07) * (0.28 + 0.75 * chosen[side])
        rgb += panel * (star * storm * hold * alive)[:, None]
        plates = plates * (0.0 if scene == 1 else 0.35)
    first_hit = np.exp(-q["arrived"] / 1.1) if q["arrived"] < 8 else 0.0
    rgb += panel * (whole * (np.maximum(plates, 0.9 * first_hit)[side]) * alive)[:, None]
    rgb += panel * (whole * q["hit"][side] * drive * hold * 0.9)[:, None]
    if drive < 0.6:  # floating: the inside of a few sides glows
        rgb += c["deep"] * (whole * ((order % 3 == 0)[side]) * (0.6 - drive) * alive * 0.8)[:, None]

    sung = q["sung"][side] * np.clip((seam - 0.05) * 50, 0, 1) * min(1.0, 0.4 + h.level)
    rgb *= (1 - 0.85 * np.clip(sung, 0, 1))[:, None] * s.light
    rgb += (c["bolt"] * 0.75 + rod * 0.25) * (sung * s.hero_light)[:, None]
