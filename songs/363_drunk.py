"""A spirit level that has had a few. Every rail of the cube is a glass tube with one lime bubble in it
and a pair of white marks round the middle. In the intro a single bubble slides for the marks, overshoots
and drifts back, then more tubes join in and none of them agree which way is down. The growling bass
squashes and swells the bubbles.

The drop tips the whole room: every bubble goes to one end with a lurch and bursts against the corner,
and the marks stagger off after them, flaring when they catch one. Every eight bars it gets worse: tubes
that argue, then the posts tipping over too, then the surface of the drink itself slopping round the frame.
The breakdown is that surface alone, with one bubble. The second drop sees double, in amber.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "Drunk", "artist": "Emperor", "bpm": 175.0, "seconds": 164}
SWATCHES = {"lime": "#8cff1a", "rim": "#eaffa0", "mark": "#ffffff", "amber": "#ff8a00", "glass": "#0b3a12"}
# Eight level tubes, far apart in the order they wake, then the four posts
TUBES = [(3, 7), (4, 5), (2, 3), (0, 4), (6, 7), (1, 5), (2, 6), (0, 1), (0, 2), (5, 7), (1, 3), (4, 6)]
TIPS = [(1, 1), (-1, -1), (1, -1), (-1, 1), (1, 1), (-1, 1), (1, -1), (-1, -1)]


def setup(cube):
    rng = cube.rng
    return {
        "hero": Hero("bass", 45, 260), "score": Score(),
        "tube": [cube.route(a, b) for a, b in TUBES], "xyz": cube.xyz / 1.3,
        "p": 0.5 + 0.3 * rng.uniform(-1, 1, 12), "v": np.zeros(12), "mark": np.full(12, 0.5), "mv": np.zeros(12),
        "on": np.zeros(12), "burst": np.zeros((12, 2)), "found": np.zeros(12), "end": np.ones(12),
        "pace": rng.uniform(0.55, 1.0, 12), "phase": rng.uniform(0, 1, 12), "age": 0.0, "tip": 0,
        "slop": np.zeros(2), "sv": np.zeros(2), "liquid": 0.0, "double": 0.0,
    }


def lurch(st, rng, scene, first=False):
    """Pick the end each bubble is thrown to."""
    st["tip"] += 1
    gx, gz = TIPS[st["tip"] % len(TIPS)]
    end = np.array([gx if b - a == 4 else gz if b - a == 1 else (gx if st["tip"] % 2 else gz) for a, b in TUBES], float)
    if scene == 1:  # nobody agrees
        end = rng.choice([-1.0, 1.0], 12)
    st["end"] = end
    st["v"] += end * (2.6 if first else 1.2)
    st["sv"] += np.array([gx, gz]) * 0.9


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, rng = s.ear, f.cube.rng
    beats = min(f.dt / s.span, 0.25)
    if f.discontinuity:
        st["burst"][:] = 0
        st["v"][:] = 0
    late = s.drops >= 2 or bool(f.track and f.track.duration and s.drops and f.track.elapsed > 0.55 * f.track.duration)
    alive = min(1.0, 0.25 + 3 * f.energy)
    st["age"] += beats
    storm = s.storm > 0.6
    calm = s.drive < 0.4 and s.calm > 4
    scene = s.scene % 4 if storm else -1

    # --- which way is down ---
    if s.drop:
        lurch(st, rng, 0, True)
    elif ear.beat and storm and ear.beats % (2 if scene == 2 else 4) == 0:
        lurch(st, rng, scene)
    p, v = st["p"], st["v"]
    if storm:
        goal, pull, drag = 0.5 + 0.44 * st["end"], 7.0, 1.0
    else:
        goal = 0.5 + 0.24 * np.sin(TAU * (st["age"] * st["pace"] / 16 + st["phase"]))
        pull, drag = 1.5 if not calm else 0.5, 0.22
        if ear.beat and s.drive > 0.4 and ear.beats % 4 == 0:  # someone bumps the table
            v += rng.choice([-1.0, 1.0], 12) * 0.20
    for _ in range(2):
        v += (pull * (goal - p) - drag * v) * beats / 2
        p += v * beats / 2
        for side, wall in ((0, 0.07), (1, 0.93)):
            hit = p < wall if side == 0 else p > wall
            if hit.any():
                hard = np.clip(np.abs(v) * 0.9 - 0.25, 0, 1)
                st["burst"][hit, side] = np.maximum(st["burst"][hit, side], hard[hit])
                v[hit] *= -0.42
                p[hit] = wall
    # The marks belong in the middle, until they have to go looking
    want = np.clip(p, 0.17, 0.83) if storm else np.full(12, 0.5)
    st["mv"] += (3.2 * (want - st["mark"]) - 1.5 * st["mv"]) * beats
    st["mark"] += st["mv"] * beats
    st["found"] *= np.exp(-beats / 0.6)
    st["found"][np.abs(st["mark"] - p) < 0.045] = 1.0
    st["burst"] *= np.exp(-beats / 0.45)

    # --- how many tubes are out ---
    if storm:
        count = np.array([1.0] * 8 + [0.0] * 4)
        if scene == 2:
            count[:] = [0.0] * 4 + [1.0] * 8
        elif scene == 3:
            count[4:8] = 0
    elif calm:
        count = np.zeros(12)
        count[0] = 1
    else:
        n = 8 if s.drops else (1, 2, 4, 8)[min(3, s.opened // 16)]
        count = (np.arange(12) < n).astype(float)
    st["on"] += (count - st["on"]) * (1 - np.exp(-beats / (0.15 if s.since < 1 else 0.6)))
    st["double"] += ((1.0 if late and storm else 0.0) - st["double"]) * (1 - np.exp(-beats / 0.8))

    # --- the drink itself, seen only where its surface meets the frame ---
    st["sv"] += (-1.6 * st["slop"] - 0.35 * st["sv"]) * beats
    st["slop"] += st["sv"] * beats
    drink = 1.0 if scene == 3 else 0.55 if calm else 0.0
    st["liquid"] += (drink - st["liquid"]) * (1 - np.exp(-beats / 1.2))
    if st["liquid"] > 0.02:
        x, y, z = st["xyz"].T
        sway = 0.28 * np.sin(TAU * st["age"] / 13), 0.28 * np.cos(TAU * st["age"] / 17)
        top = -0.15 + np.clip(st["slop"][0] + sway[0], -0.8, 0.8) * x + np.clip(st["slop"][1] + sway[1], -0.8, 0.8) * z
        gap = top - y
        rgb += c["rim" if not late else "amber"] * (np.clip(2 - np.abs(gap) / 0.035, 0, 1) * st["liquid"] * 0.9)[:, None]
        rgb += c["lime"] * ((gap > 0) * np.clip(1 - gap / 0.45, 0, 1) ** 2 * st["liquid"] * 0.30)[:, None]

    # --- glass, marks, and the bubbles on top ---
    rgb *= s.light
    wide = 0.165 + 0.03 * ear.thump
    fat = 0.075 + 0.05 * h.level * (0.6 + 0.4 * np.sin(TAU * st["age"] * 2))
    glow = (0.50 + 0.65 * h.level) * alive * s.hero_light
    for i, (idx, u) in enumerate(st["tube"]):
        on = st["on"][i]
        if on < 0.03:
            continue
        tick = np.clip(2.2 - np.abs(np.abs(u - st["mark"][i]) - wide) / 0.011, 0, 1)
        white = tick * (on * alive * s.light * (0.50 + 0.6 * st["found"][i]))
        green = ((u > 0.12) & (u < 0.88)) * (0.45 * on * s.light)
        half = fat + min(0.13, abs(v[i]) * 0.07)
        d = np.abs(u - p[i]) - half
        lime = 0.75 * on * glow * np.clip(0.5 - d / 0.012, 0, 1)
        rim = 0.8 * on * glow * np.clip(1.6 - np.abs(d + 0.012) / 0.014, 0, 1)
        for side in (0, 1):  # it bursts against the end and fizzes back down the glass
            pop = st["burst"][i, side]
            if pop > 0.04:
                far = u if side == 0 else 1 - u
                rim = rim + np.clip((0.13 + 0.10 * (1 - pop) - far) / 0.01, 0, 1) * pop * on * s.hero_light * 0.9
        paint = np.outer(green, c["glass"]) + np.outer(white, c["mark"]) + np.outer(lime, c["lime"]) + np.outer(rim, c["rim"])
        if st["double"] > 0.03:
            at = np.clip(p[i] + 0.30 * np.sin(TAU * (st["age"] / 8 + st["phase"][i])), 0.08, 0.92)
            d = np.abs(u - at) - half
            paint += np.outer(on * glow * st["double"] * np.clip(0.5 - d / 0.012, 0, 1), c["amber"])
        rgb[idx] += paint
