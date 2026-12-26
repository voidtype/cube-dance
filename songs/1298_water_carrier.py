"""The water carrier. A wooden yoke lies across the top of the frame and a bucket of cold blue
light hangs on a rope at either side. Each heavy step tips the yoke, one bucket sinks as the other
climbs, the water inside leans the wrong way and a snare slops a few drops down the front posts.

The drop is a missed step: one bucket tips out. Its water falls down the front post and floods
across the floor, the emptied bucket is flung to the top, the full one hangs on the ground, and he
staggers on. The kick slams the full bucket down and throws foam over the floor, the snare clangs
the empty one, and the bass spouts up the front posts. At the second drop both buckets go over.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Waterboy (Original Mix)", "artist": "Dub Phizix", "bpm": 174, "seconds": 324}
SWATCHES = {"wood": "#d06a18", "steel": "#9fc4d8", "water": "#0a5cff", "deep": "#0626a8", "foam": "#d8fbff"}


def setup(cube):
    at = Place(cube)
    toward = np.clip((at.z + 1) / 2, 0, 1)
    return {
        "hero": Hero("bass"), "score": Score(), 
        "x": at.x.astype(np.float32), "y": at.y.astype(np.float32), "z": at.z.astype(np.float32),
        "lane": at.lane.astype(np.float32),
        "sides": [(at.x * v > 0.45) & (np.abs(at.z) > 0.45) for v in (-1, 1)],
        "deep": (0.10 + 0.90 * toward ** 1.5).astype(np.float32),  # the crowd's side is the bright one
        "pole": (np.abs(at.x) > 0.72) & (np.abs(at.z) > 0.72),
        "beam": (at.y > 0.9) & (np.abs(at.z) > 0.72),
        "rng": cube.rng,
        "tilt": 0.0, "push": 0.0, "foot": 1, "heavy": 1, "steps": 0, "flow": 0.0, "wet": 0.0,
        "drips": [], "waves": [], "spout": np.zeros(2), "side": 0, "clang": 0.0, "slop": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z, deep = s.ear, st["x"], st["y"], st["z"], st["deep"]
    # one brightness per light for each colour, mixed once at the end
    lay = {k: np.zeros(len(x), np.float32) for k in ("wood", "steel", "water", "deep", "foam")}
    step = min(f.dt / s.span, 0.5)  # beats
    if f.discontinuity:
        st.update(tilt=0.0, push=0.0, wet=0.0, drips=[], waves=[], spout=np.zeros(2), clang=0.0)
    alive = min(1.0, 3 * f.energy)
    both = s.drops >= 2 and s.drops % 2 == 0  # the second time, both buckets go
    if s.drop:
        st["heavy"], st["push"], st["waves"] = -st["heavy"], 0.0, []
    busy = max(s.storm, 0.7 * s.drive) if s.drops else 0.0
    st["wet"] += (busy - st["wet"]) * (1 - np.exp(-step / (0.4 if busy > st["wet"] else 5.0)))
    wet = st["wet"]
    act = s.scene % 4 if s.storm > 0.4 else 0

    # --- his walk: a step every two beats, and the yoke swings after it ---
    if ear.beat:
        st["steps"] += 1
        if st["steps"] % 2 == 0:
            st["foot"] = -st["foot"]
    if both and wet > 0.4:
        goal = 1.05 * st["foot"]
    else:
        heavy = st["heavy"] * (-1 if act in (1, 3) else 1)
        goal = 0.5 * st["foot"] * (1 - wet) + wet * (0.72 * heavy + 0.38 * st["foot"])
    st["push"] += (1.5 * (goal - st["tilt"]) - 1.0 * st["push"]) * step
    st["tilt"] = float(np.clip(st["tilt"] + st["push"] * step, -1.2, 1.2))
    tilt = st["tilt"]  # above 0 the right side hangs low
    st["flow"] += step * (0.35 + 0.5 * wet)
    st["clang"] = 1.0 if ear.snap else st["clang"] * np.exp(-step / 0.8)

    # --- the yoke: a wooden bar that glows on the side with the weight ---
    load = np.clip(0.5 + 0.5 * tilt * x, 0.12, 1)
    knot = 0.6 + 0.4 * (np.sin(9 * x + 2 * np.sin(4 * x)) > -0.3)
    lay["wood"] += st["beam"] * load * knot * deep * alive * (0.85 + 0.4 * st["clang"] * wet)

    # --- the buckets, one at each side, hung on the posts ---
    for i, side in enumerate((-1, 1)):
        mid = 0.05 - 0.58 * tilt * side
        here = st["sides"][i]
        up = y - mid
        empty = wet * (1.0 if both or side * tilt < 0 else 0.0)
        body = here & (np.abs(up) < 0.36)
        # the water stays behind: it leans against the swing, front and back
        top = 0.16 - 0.5 * empty + 0.16 * st["push"] * z + 0.04 * np.sin(5 * z + 6 * st["flow"])
        full = body & (up < top)
        lay["water"] += full * deep * alive * (0.75 + 0.35 * h.level)
        lay["foam"] += (body & (np.abs(up - top) < 0.05)) * deep * alive * (1 - empty)
        rim = here & ((np.abs(up - 0.36) < 0.05) | (np.abs(up + 0.36) < 0.05))
        lay["steel"] += rim * deep * alive * (0.6 + 0.6 * st["clang"] * max(empty, 0.3))
        lay["steel"] += body * empty * deep * alive * (0.18 + 0.8 * st["clang"])
        rope = st["pole"] & here & (up > 0.36) & (y < 0.92)
        lay["wood"] += rope * deep * 0.32 * alive

    # --- slops: a few drops down the posts, each leaving a ring on the floor ---
    if ear.snap and len(st["drips"]) < 9:
        side = 1 if tilt > 0 else -1
        for _ in range(2):
            st["drips"].append([side, float(st["rng"].choice([1, 1, -1])), 0.05 - 0.58 * tilt * side - 0.3,
                                float(st["rng"].uniform(-0.5, 0.1))])
            side = -side if wet > 0.4 else side
    for d in st["drips"]:
        d[3] -= 1.6 * step
        d[2] += d[3] * step
        spot = st["pole"] & (x * d[0] > 0) & (z * d[1] > 0) & (y > d[2]) & (y < d[2] + 0.10 - 0.18 * d[3])
        lay["foam"] += spot * alive * 0.9
        if d[2] < -1:
            st["waves"].append([0.0, d[0], 0.35])
    st["drips"] = [d for d in st["drips"] if d[2] >= -1]

    # --- the flood ---
    if ear.kick and wet > 0.35:  # the full bucket hits the ground
        st["waves"].append([0.0, 1.0 if tilt > 0 else -1.0, 1.0])
    st["waves"] = [w for w in st["waves"] if w[0] < 2.6][-5:]
    if h.note and wet > 0.35:
        st["side"] ^= 1
        st["spout"][st["side"]] = 1.0
    st["spout"] *= np.exp(-step / 1.1)
    if wet > 0.02:
        lean = 0.30 * st["push"] + (0.55 if act >= 2 else 0.12) * np.sin(np.pi * st["flow"])
        if both:
            lean *= 1.4
        level = -0.74 + 0.22 * h.level + 0.10 * (act == 3)
        surf = level + lean * x + 0.07 * np.sin(7 * x + 3 * z - 5 * st["flow"])
        shown = np.ones(len(x), bool)
        if s.since < 4:  # it runs over the floor from under the tipped bucket
            tipped = 1.0 if st["heavy"] < 0 else -1.0
            far = 1 - np.abs(x) if both else 1 - x * tipped
            shown = far < 2.4 * max(0.0, s.since - 0.4)
        under = (y < surf) & shown
        swirl = (np.sin(8 * x + 5 * y + 5 * z - 9 * st["flow"]) > -0.25)
        pool = under * deep * float(wet * alive * (0.6 + 0.4 * h.level))
        lay["water"] += pool * swirl
        lay["deep"] += pool * ~swirl * 0.35
        lay["foam"] += (np.abs(y - surf) < 0.05) * shown * deep * wet * alive * 0.8
        # the bass spouts up the two front posts
        for i, side in enumerate((-1, 1)):
            power = st["spout"][i]
            if power > 0.05:
                jet = (x * side > 0.72) & (z > 0.72) & (y < -1 + 2.0 * power)
                lay["water"] += jet * wet * alive
                lay["foam"] += (jet & (y > -1.22 + 2.0 * power)) * float(wet * alive)
    for w in st["waves"]:
        w[0] += step
        gone = np.abs(x - w[1]) + 0.9 * (y + 1)
        ring = (np.abs(gone - 1.5 * w[0]) < 0.10 + 0.10 * w[2]) & (y < 0.4)
        lay["foam"] += ring * deep * alive * w[2] * np.exp(-w[0] / 1.4)

    # --- the missed step: the whole bucketful comes down the front post ---
    if s.since < 5:
        tipped = 1 if st["heavy"] < 0 else -1
        falls = (np.abs(x) > 0.6) if both else (x * tipped > 0.6)
        head, tail = 1 - 3.2 * s.since, 1 - 1.1 * max(0.0, s.since - 2.4)
        sheet = falls & (np.abs(z) > 0.45) & (y > head) & (y < tail)
        run = (np.sin(16 * y + 22 * s.since + 9 * st["lane"]) > 0.35)
        for one in lay.values():
            one *= 1 - 0.85 * sheet
        lay["water"] += sheet * deep * 0.75
        lay["foam"] += sheet * run * deep * 0.8

    rgb += np.stack(list(lay.values()), 1) @ np.stack([c[k] for k in lay]) * np.float32(s.light)
    np.clip(rgb, 0, 1, out=rgb)
