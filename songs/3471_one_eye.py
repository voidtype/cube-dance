"""Three grey sisters with one eye between them. Three posts are tall hooded figures in ash, slate
and moth brown, each with a black slit where a face should be. One wet pearl of light is handed from
slit to slit along the top of the frame, and whoever holds it opens a pale beam and looks about.
The front right post stands empty. The beam keeps finding it, and nobody is there.

At the drop a green hand comes out of that empty post along the top rail and takes the eye. The post
fills with poison, rings of green stare out across the front, and the blind sisters grope: every
kick throws arms along the rails, every snare makes the eye blink. Later the thief dodges to the
other front post and back, and a second beam opens. When the music thins they get their eye back.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Deep prog 3", "artist": "", "bpm": 124, "seconds": 216}
SWATCHES = {"ash": "#6e88b4", "slate": "#3f5fa0", "moth": "#9a5a2c", "pearl": "#fff4e2", "poison": "#4dff1a", "bile": "#0f6b22"}
# front left, back left, back right, and the thief at front right
POSTS = np.array([[-1, 1], [-1, -1], [1, -1], [1, 1]], np.float32)
SLIT = 0.60  # how high the eyes are
# who has the eye and for how long, in beats. 3 is only passed over, on the way across the front.
ROUND = [(0, 6.0), (1, 4.0), (2, 4.0)]


def setup(cube):
    at = Place(cube)
    xyz = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    x, y, z = xyz.T
    low = (1 - y) / 2
    robe = []
    for a, b in POSTS:
        out = np.abs(x - a) + np.abs(z - b)  # along the rails from this post
        robe.append(out.astype(np.float32))
    return {
        "hero": Hero("bass"), "score": Score(), "xyz": xyz, "y": y.copy(), "low": low.astype(np.float32),
        "deep": (0.48 + 0.52 * np.clip((z + 1) / 2, 0, 1)).astype(np.float32),
        "out": robe, "top": y > 0.72, "floor": y < -0.72, "slit": np.abs(y - SLIT) < 0.13,
        "right": x > 0, "front": z > 0.72,
        "fold": np.stack([(np.sin(17 * o) > -0.45) for o in robe]),
        "walk": 0.0, "eye": np.array([-1, SLIT, 1], np.float32), "stolen": 0.0, "grab": 9.0, "home": 3, "look": 0.0,
        "aim": np.array([0.6, -0.6, 1.0]), "goal": np.array([0.6, -0.6, 1.0]), "blink": 0.0, "arms": [], "turn": 0,
        "iris": 0.0, "sway": np.zeros(3), "beat": 0.0,
    }


def _holder(walk):
    """Where the pearl is after this many beats of handing round, and who has it (None in between)."""
    legs = [(0, 1, 2.0), (1, 2, 2.0), (2, 3, 2.0), (3, 0, 2.0)]
    t = walk % 22.0
    for who, stay in ROUND:
        if t < stay:
            return POSTS[who], SLIT, who
        t -= stay
        for a, b, long in (legs[who:who + 1] if who < 2 else legs[2:]):
            if t < long:
                u = t / long
                rise = 1.0 if (a == 3 and u < 0.5) or (b == 3 and u > 0.5) else min(1.0, 5 * min(u, 1 - u))
                return POSTS[a] + (POSTS[b] - POSTS[a]) * u, SLIT + (0.95 - SLIT) * rise, None
            t -= long
    return POSTS[0], SLIT, 0


def _beam(xyz, eye, aim, spread):
    way = np.asarray(aim, np.float32) - eye
    way = way / (np.sqrt(np.square(way).sum()) + 1e-6)
    off = xyz - eye
    far = off @ way
    wide = np.sqrt(np.maximum(np.square(off).sum(axis=1) - far * far, 0))
    return (far > 0.12) & (wide < 0.05 + spread * far)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, xyz, y, deep = s.ear, st["xyz"], st["y"], st["deep"]
    step = min(f.dt / s.span, 0.5)  # beats
    if f.discontinuity:
        st.update(walk=0.0, stolen=0.0, grab=9.0, home=3, arms=[], blink=0.0, sway=np.zeros(3))
    alive = min(1.0, 3 * f.energy)
    drive = s.drive
    lay = {k: np.zeros(len(y), np.float32) for k in SWATCHES}

    # --- who has the eye ---
    if s.drop:
        st["grab"], st["stolen"], st["home"] = 0.0, 1.0, 3
    st["grab"] += step
    if st["stolen"] and s.calm > 10 and st["grab"] > 16:
        st["stolen"], st["walk"] = 0.0, 18.0  # they find it, and it goes home across the front
    stolen = bool(st["stolen"])
    act = s.scene % 4 if stolen else 0
    if stolen:
        st["home"] = 0 if act == 2 and s.since > 32 else 3
        there = np.array([POSTS[st["home"]][0], SLIT, POSTS[st["home"]][1]], np.float32)
        # snatched along the top rail, then settled in its new post
        st["eye"] += (there - st["eye"]) * (1 - np.exp(-step / 0.35))
        who = None
    else:
        st["walk"] += step * (1.0 if alive > 0.2 else 0.3)
        (px, pz), py, who = _holder(st["walk"])
        st["eye"] += (np.array([px, py, pz], np.float32) - st["eye"]) * (1 - np.exp(-step / 0.12))
    eye = st["eye"]
    st["blink"] = 1.0 if ear.snap else st["blink"] * np.exp(-step / 0.35)
    if ear.beat:
        st["turn"] += 1

    # --- the three figures: hood, slit, folds, and a hem spread over the floor ---
    pulse = ear.thump * drive
    for i, name in enumerate(("ash", "slate", "moth")):
        kick = 1.0 if ear.beat and drive > 0.5 and (stolen or st["turn"] % 3 == i) else 0.0
        st["sway"][i] = max(st["sway"][i] * np.exp(-step / 0.6), kick)
        out = st["out"][i]
        # a hood at the top, narrow shoulders, and a skirt that swells with the bass
        wide = 0.40 + (0.50 + 0.30 * h.level * drive + 0.22 * st["sway"][i]) * st["low"]
        lean = 0.10 * np.sin(np.pi * 0.25 * st["turn"] + 2.1 * i + 2.0 * y) * (1 + stolen)
        body = (out < wide + lean) & st["fold"][i]
        holds = 1.0 if who == i else 0.0
        glow = 0.50 - 0.16 * stolen + 0.35 * st["sway"][i] + 0.25 * holds + 0.12 * h.level * drive
        lay[name] += body * ~(st["slit"] & (out < 0.5)) * deep * float(glow * alive * (0.22 + 0.78 * drive))

    # --- groping: arms thrown along the rails, blind ---
    if stolen and ear.beat:
        for i in ((st["turn"]) % 3, (st["turn"] + 1) % 3):
            st["arms"].append([0.0, i, (st["turn"] + i) % 2, 0.9 + 0.8 * float(f.cube.rng.random())])
    for arm in st["arms"]:
        arm[0] += step
    st["arms"] = [a for a in st["arms"] if a[0] < 1.8][-6:]
    for age, i, up, reach in st["arms"]:
        long = reach * min(1.0, 3.5 * age) * min(1.0, 1.6 * (1.8 - age))
        rail = st["top"] if up else st["floor"]
        out = st["out"][i]
        limb = rail & (out < long)
        lay[("ash", "slate", "moth")[i]] += limb * deep * 0.65
        lay["pearl"] += (limb & (out > long - 0.16)) * deep * 0.8  # the fingers

    # --- the look: a hard sided beam that hunts over the front ---
    st["look"] += step
    if stolen:
        if ear.beat:  # it stares, then flicks to another place on every beat
            k = st["turn"] % 4
            side = -1.0 if st["home"] == 3 else 1.0
            st["goal"] = np.array([(side, side * 0.2, side, -side * 0.3)[k], (-0.8, -1.0, 0.8, 1.0)[k], 1.0])
        quick = 0.18
    else:
        t = st["look"]
        side = 1.0 if who != 2 else -1.0
        st["goal"] = np.array([side * (0.55 + 0.45 * np.sin(0.41 * t)), np.sin(0.63 * t), 1.0])
        quick = 0.8
    st["aim"] += (st["goal"] - st["aim"]) * (1 - np.exp(-step / quick))
    lid = 1 - 0.85 * st["blink"] * drive
    shade = "poison" if stolen else "pearl"
    if stolen or who is not None:
        ray = _beam(xyz, eye, st["aim"], (0.30 if stolen else 0.26) * (0.5 + 0.5 * lid))
        for one in lay.values():
            one *= 1 - 0.8 * ray
        lay[shade] += ray * float(alive * (0.95 if stolen else 0.35 + 0.40 * drive))
        if stolen and act in (1, 3):  # a second look the other way
            ray = _beam(xyz, eye, st["aim"] * np.array([1, -1, -1.0]), 0.22)
            lay["poison"] += ray * float(0.6 * alive)

    # --- the thief: a hand from nowhere, a post full of poison and a stare in rings ---
    gap = np.sqrt(np.square(xyz - eye).sum(axis=1))
    if stolen:
        grab, thief = st["grab"], st["out"][st["home"]]
        if grab < 3:
            hand = st["top"] & (st["out"][3] < 2.2 * min(1.0, 4 * grab) * min(1.0, 1.2 * (3 - grab)))
            lay["poison"] += hand * st["front"] * 1.0
        rise = 2.6 * grab - 1.0  # it fills from the floor up
        post = (thief < 0.5) & (y < rise)
        lay["bile"] += post * float(0.55 + 0.45 * pulse)
        st["iris"] += step * (0.35 + 0.35 * h.level)
        reach = min(2.9, 1.2 * grab) * (0.62 + 0.38 * max(h.level, pulse))
        rings = ((1.7 * gap - st["iris"]) % 1.0 < 0.42) & (gap < reach)
        lay["poison"] += rings * deep * float((0.42 + 0.38 * pulse + 0.25 * np.exp(-grab / 12)) * lid * alive * (0.4 + 0.6 * drive))
        lay["bile"] += (gap < reach) * ~rings * deep * float(0.25 * alive * drive)

    # --- the eye itself, always the brightest thing there ---
    size = 0.30 if stolen else 0.24 + 0.05 * h.level
    pearl = np.clip((size - gap) * 9, 0, 1)
    for one in lay.values():
        one *= 1 - pearl
    lay["pearl"] += pearl * float(min(1.0, 4 * f.energy) * lid)
    if stolen:
        lay["poison"] += ((gap > size) & (gap < size + 0.12)) * float(alive)

    rgb += np.stack(list(lay.values()), 1) @ np.stack([c[k] for k in lay]) * np.float32(s.light)
    np.clip(rgb, 0, 1, out=rgb)
