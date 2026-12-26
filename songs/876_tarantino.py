"""Buried alive, and not staying there. The top of the cube is a coffin lid, a thin mustard line in the
dark, and five knuckles knock on it from below, a new spot every beat, shaking the lid. In a breakdown a
match burns in one bottom corner and the nails work loose and fall down the posts. At the drop the lid
splits down its length, the halves slide off, and a blood-red wedge of a fist punches out with the bass.
Later it punches out of the sides, swings the lid like two saloon doors, and late in a long drop there are two fists.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin, slab, turned

API = 1
SONG = {"title": "Tarantino", "artist": "Dirtyphonics", "bpm": 128.13, "seconds": 361}
SWATCHES = {"mustard": "#ffb400", "blood": "#e00008", "match": "#ff6a1a", "bone": "#ffe9b0"}
KNOBS = {"fist": Knob(1.0, 0.4, 1.4), "lid": Knob(1.0, 0, 1.5)}
PADS = {"punch": Pad("fire", "blood"), "knock": Pad("fire", "mustard")}
KNUCKLES = np.array([-0.52, -0.26, 0.0, 0.26, 0.52])
# where a fist comes out: (which way it goes, which way it widens), axis and sign
UP, ACROSS, LEFT, RIGHT, FRONT, BACK = (1, 1, 0), (1, 1, 2), (0, -1, 2), (0, 1, 2), (2, 1, 0), (2, -1, 0)


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    lid = np.clip((y - 1.17) / 0.03, 0, 1)
    rails = [(lid * (z > 1.1), x), (lid * (x > 1.1), z), (lid * (z < -1.1), x), (lid * (x < -1.1), z)]
    posts = [np.hypot(x - sx, z - sz) < 0.3 for sx, sz in ((-1.3, 1.3), (1.3, 1.3), (1.3, -1.3), (-1.3, -1.3))]
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": Place(cube), "p": p, "lid": lid,
            "rails": rails, "posts": posts, "flame": np.linalg.norm(p - np.array([1.3, -1.3, 1.3]), axis=1),
            "knock": 9.0, "rail": 0, "spot": 0.0, "count": 0, "punch": 0.0, "speed": 0.0, "wait": 0.0,
            "way": UP, "nails": np.full(4, 9.0), "nail": 0, "swing": 0.0, "flick": 1.0, "burn": 0.0}


def fist(p, way, reach, wide):
    """Metres to a wedge that comes in through one face and out of the other, up to ``reach``."""
    d, sign, a = way
    u = p[:, d] * sign
    return np.maximum(np.abs(p[:, a]) - wide * (0.10 + 0.36 * (u + 1.35)), u - reach), u


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, p = st["hero"], st["p"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(punch=0.0, speed=0.0, knock=9.0, nails=np.full(4, 9.0))
    alive = min(1.0, 3 * f.energy)
    storm = s.storm if s.drops else 0.0
    shut = 1 - np.clip(storm * 1.6 - 0.3, 0, 1)
    y = p[:, 1]
    show = np.zeros_like(y)

    # --- the match, the only light in there during a breakdown
    st["burn"] += ((1 - s.drive) * alive * (s.calm > 3) - st["burn"]) * (1 - np.exp(-step / (1.5 if s.since > 3 else 0.1)))
    if st["burn"] > 0.02:
        st["flick"] += (0.65 + 0.7 * f.cube.rng.random() - st["flick"]) * (1 - np.exp(-step / 0.25))
        size = (0.55 + 0.75 * h.level) * st["flick"] + 0.8 * ear.lift
        near = np.clip(1 - st["flame"] / (size + 0.2), 0, 1)
        rgb += c["match"] * (near**1.4 * st["burn"])[:, None]
        rgb += c["bone"] * (np.clip(1 - st["flame"] / 0.34, 0, 1) * st["burn"])[:, None]
        # the other end of the box is only just there
        rgb += c["blood"] * (0.10 * (y < -1.17) * st["burn"])[:, None]
    # nails work loose and drop down the posts
    st["nails"] += step
    if (ear.snap or ear.kick and s.calm > 8) and shut > 0.5 and st["nails"].min() > 0.45:
        st["nails"][st["nail"] % 4] = 0.0
        st["nail"] += 1
    for post, gone in zip(st["posts"], st["nails"]):
        if gone < 2.2:
            head = 1.2 - 1.3 * gone**2
            show += post * (np.abs(y - head - 0.16) < 0.17) * shut * 0.8
    rgb += c["bone"] * (show * alive)[:, None]

    # --- the lid
    st["knock"] += step
    knocked = f.pad["knock"].pressed or shut > 0.5 and st["knock"] > 0.4 and (
        ear.beat or ear.kick or s.calm > 2 and h.note)
    if knocked:
        st["knock"], st["count"] = 0.0, st["count"] + 1
        if st["count"] % 4 == 1 or s.drive > 0.5:  # it tries somewhere else
            st["rail"] = (st["rail"] + (1 if st["count"] % 3 else 2)) % 4
            st["spot"] = float(f.cube.rng.uniform(-0.45, 0.45))
    age = st["knock"]
    jolt = np.exp(-age / 0.35)
    # the split: two halves going apart, each one the edge of a lid
    if s.since < 3:
        gap = 1.45 * min(1.0, s.since / 1.6) ** 0.7
        half = inside(np.abs(np.abs(p[:, 0]) - gap) - 0.16) * (y > 1.0 - 0.5 * s.since)
        rgb += c["mustard"] * (half * (1 - s.since / 3) * 1.3)[:, None]

    # --- the fist
    st["wait"] -= step
    scene = (s.scene + 3 * (s.drops > 2)) % 4 if storm > 0.2 else 0
    hit = s.drop or f.pad["punch"].pressed or storm > 0.3 and st["wait"] < 0 and (h.note or ear.beat)
    if hit:
        st["speed"], st["wait"] = 1.0, 0.85
        n = ear.beats // 2
        st["way"] = (UP if s.drop or scene == 2 or n % 4 < 2 else ACROSS) if scene != 1 else (LEFT, FRONT, RIGHT, BACK)[n % 4]
    st["speed"] *= np.exp(-step / 0.55)
    st["punch"] += (st["speed"] - st["punch"]) * (1 - np.exp(-step / (0.07 if st["speed"] > st["punch"] else 0.3)))
    out = max(storm, float(f.pad["punch"].pressed), 1.0 if st["speed"] > 0.6 and shut > 0.9 and f.pad["punch"].active else 0)
    if out > 0.02:
        punch = st["punch"]
        reach = -0.9 + 2.5 * min(1.0, 0.35 * h.level + 1.15 * punch)
        wide = k["fist"] * (0.72 + 0.60 * punch + 0.25 * h.level) * f.size
        ways = [st["way"]]
        if scene == 3:  # both fists, one from above
            ways.append((1, -1, 2 - st["way"][2]))
        for way in ways:
            d, u = fist(p, way, reach, wide)
            body = inside(d, 0.03)
            rgb += c["blood"] * (body * out * (0.7 + 0.6 * punch))[:, None]
            # knuckles: the front of it is bone, in five
            front = body * (u > reach - 0.42) * (np.abs(((p[:, way[2]] / 0.25) + 0.5) % 1.0 - 0.5) < 0.3)
            rgb += (c["bone"] * 0.9 - c["blood"] * 0.2).clip(0) * (front * out * punch * (reach > 0.9))[:, None]
            rgb += c["mustard"] * (skin(d, 0.05) * out * (0.35 + 0.5 * punch))[:, None]
        if scene == 2:  # what's left of the lid swings on its hinges
            st["swing"] += step / 4
            a = 1.25 * np.sin(np.pi * st["swing"])
            for side in (-1, 1):
                door = turned(p, roll=side * a, at=(side * 1.3, 0.0, 0.0))
                leaf = inside(slab(door, 0.07)) * (side * p[:, 0] > 0.05)
                rgb += c["mustard"] * (leaf * out)[:, None]
    rgb *= s.light

    # --- the knuckles last: they are the last thing you hear before it opens
    if shut > 0.02:
        lift = 0.09 + 0.20 * jolt
        rgb += c["mustard"] * (st["lid"] * lift * shut * alive * k["lid"] * s.light)[:, None]
        rail, along = st["rails"][st["rail"]]
        off = along - st["spot"]
        dots = np.abs(off[:, None] - KNUCKLES).min(axis=1) < 0.075
        glow = shut * alive * max(s.hero_light, 0.25 * (s.calm > 4))
        rgb += (c["mustard"] + 0.25 * c["bone"] * jolt).clip(0, 1) * (rail * dots * glow * (0.12 + 1.1 * np.exp(-age / 0.6)))[:, None]
        run = np.abs(np.abs(off) - 0.6 - 2.2 * age) < 0.10  # the thud runs away along the wood
        rgb += c["mustard"] * (rail * run * glow * np.exp(-age / 0.5) * 0.7)[:, None]
    f.light("punch", c["blood"], 0.3 + 0.7 * st["punch"])
    f.light("knock", c["mustard"], 0.3 + 0.7 * jolt)
