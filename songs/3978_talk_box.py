"""A guitarist with a plastic hose in his mouth. A fat amp throbs up the front left post, and a see-through tube
runs from it along the front floor and up the right post to a wide mouth on the front top edge. Every note is a
slug of grape syrup squeezed through the tube, slow at the bends, and the mouth says it in lime: a round O, a flat
E, an open A, a rude W. When the weight lands the tube is pulled out: two eels lash about the frame, a jerk on
every beat, while the snare sprays lime vowels at all four walls. Later the amp, the tube and the eels all fight."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "02 Talk Box (Original Mix)", "artist": "", "bpm": 97.92, "seconds": 411}
SWATCHES = {"grape": "#7a12ff", "syrup": "#d02bff", "lime": "#a8ff00", "foam": "#f0ffd0", "glass": "#2c1a66"}


def pipe(cube, corners):
    """How many edges along this path each light is. -9 is off it."""
    s = np.full(cube.n, -9.0, np.float32)
    for i, (a, b) in enumerate(zip(corners, corners[1:])):
        idx, along = cube.route(a, b)
        new = s[idx] < -5
        s[idx[new]] = i + along[new]
    return s


def setup(cube):
    g = Place(cube)
    front, back = g.z > 0.72, g.z < -0.72
    rail = np.asarray(cube.rails) & ~g.corner
    along_z = rail & (np.abs(g.x) > 0.8) & (np.abs(g.y) > 0.8)
    amp = (g.x < -0.72) & front | (g.x > 0.72) & back
    tube = np.maximum(pipe(cube, [1, 5, 7]), pipe(cube, [4, 0, 2]))
    return {"hero": Hero("stab", 250, 1700), "score": Score(fade=False), "at": g, "amp": amp,
            "tube": tube, "mouth": (g.y > 0.72) & (front | back) & ~along_z,
            "wall": np.where(along_z, g.z, g.x), "lips": rail & ~g.post,
            "near": np.where(front, 1.0, np.where(back, 0.5, 0.7)).astype(np.float32),
            "slugs": [], "vowel": 0, "said": 0.0, "loud": 0.0, "slow": 0.0, "ref": 0.30, "heavy": False, "heat": 0.0,
            "clock": 0.0, "jerk": 0.0, "spray": 0.0, "eels": None, "began": 0, "age": 0.0}


def say(kind, u, open_):
    """The shape of a vowel along a row of lights, u from -1 to 1."""
    v = np.abs(u) / (0.4 + 0.6 * open_)
    if kind == 0:
        return (v > 0.28) & (v < 0.72)  # O
    if kind == 1:
        return v < 1.0  # E
    if kind == 2:
        return v < 0.34  # A
    return np.abs((u / (0.4 + 0.6 * open_) * 1.75 + 0.25) % 1.0 - 0.5) < 0.24  # W


def render(f, rgb):
    st, c, cube = f.state, f.colour, f.cube
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    rng = cube.rng
    if f.discontinuity or st["eels"] is None:
        st["slugs"].clear()
        st["eels"] = [[[7, 3]], [[4, 5]]]
        st.update(slow=0.0, age=0.0, heavy=False, heat=0.0)
    # How heavy it is, against the heaviest so far
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) if wave is not None and len(wave) else f.energy * 0.3
    st["age"] += f.dt
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-f.dt / 0.7))
    st["ref"] = max(st["ref"] * np.exp(-f.dt / 900), st["loud"])
    weight = st["loud"] / st["ref"]
    was, st["heavy"] = st["heavy"], weight > (0.55 if st["heavy"] else 0.70) and ear.rumble + st["heat"] > 0.3
    if st["heavy"] and not was:
        st["began"] = ear.beats
        st["jerk"] = st["spray"] = 1.0
    st["heat"] += (st["heavy"] - st["heat"]) * (1 - np.exp(-f.dt / (0.08 if st["heavy"] else 0.8)))
    heat, level = st["heat"], float(np.clip(1.3 * weight - 0.08, 0.16, 1)) * min(1.0, 4 * f.energy)
    scene = (ear.beats - st["began"]) // 16 % 4 if st["heavy"] else -1
    st["clock"] += beats
    clock, near = st["clock"], st["near"]
    st["spray"] = 1.0 if ear.snap and heat > 0.5 else st["spray"] * np.exp(-beats / 0.45)
    st["jerk"] += beats
    grape, syrup, lime, foam = (np.zeros(cube.n, np.float32) for _ in range(4))

    # --- the amp: a stack of speaker cones up the left post
    push = max(ear.rumble, 0.9 * ear.thump)
    top = -0.62 + (0.5 + 1.3 * heat) * push
    cone = (g.y * 3 + 3) % 1.0
    cones = st["amp"] * (g.y < top)
    grape += cones * (cone < 0.72) * (0.55 + 0.45 * push)
    syrup += st["amp"] * np.clip(1.5 - np.abs(g.y - top) / 0.07, 0, 1) * 0.9

    # --- the tube, and the slugs in it
    pulled = 1.0 if scene in (0, 2) else 0.0
    tube = st["tube"]
    on = tube > -1
    if h.note and len(st["slugs"]) < 5 and (not st["slugs"] or st["slugs"][-1][0] > 0.55):
        st["slugs"].append([0.0, 0.13 + 0.09 * h.level])
    if h.note:
        st["vowel"] = (st["vowel"] + 1 + int(3 * h.pitch) % 2) % 4
        st["said"] = 1.0
    st["said"] *= np.exp(-beats / 0.7)
    if not pulled:
        rgb += np.multiply.outer((on * near * 0.6 * level).astype(np.float32), c["glass"])
        if heat > 0.3:  # it swallows in time with the bass
            gulp = (tube * 1.5 - clock) % 1.0 < 0.18 + 0.32 * ear.rumble
            grape += on * gulp * heat * 0.75
    for slug in st["slugs"]:
        bend = 1 - 0.65 * np.exp(-((slug[0] - 1.0) / 0.13) ** 2)
        slug[0] += beats * bend * (0.9 + 0.8 * heat)
        if not pulled:
            gap = tube - slug[0]
            fat = slug[1] * (1.35 - 0.35 * bend)
            body = on * (np.abs(gap) < fat)
            syrup += body * 0.95
            foam += on * (np.abs(gap - 0.4 * fat) < 0.3 * fat) * 0.55
            grape += on * np.clip(1 + gap / 0.55, 0, 1) * (gap < 0) * 0.35  # what sticks to the hose
    st["slugs"] = [q for q in st["slugs"] if q[0] < 2.25]

    # --- the eels: the hose pulled out, an edge at a jerk
    if ear.beat:
        st["jerk"] = 0.0
        for i, eel in enumerate(st["eels"]):
            a, b = eel[-1]
            ways = [b ^ d for d in (4, 2, 1) if b ^ d != a]
            ahead = [w for w in ways if w & 1]  # they'd rather be at the front
            eel.append([b, int(rng.choice(ahead if ahead and rng.random() < 0.8 else ways))])
            st["eels"][i] = eel[-5:]
    if heat > 0.05 and scene != 1:
        go = 1 - (1 - min(1.0, st["jerk"] * 1.4)) ** 3
        for i, eel in enumerate(st["eels"]):
            for back, (a, b) in enumerate(reversed(eel)):
                idx, along = cube.route(a, b)
                behind = go + back - along
                long = 2.6 if scene in (0, 2) else 1.7
                skin = (behind > 0) & (behind < long)
                ring = (behind * 3.5 + 1.5 * clock) % 1.0 < 0.66
                thin = np.clip((long - behind) / 1.2, 0, 1)
                np.maximum.at(syrup if i else grape, idx, (skin * ring * thin * heat).astype(np.float32))
                head = np.clip(1.5 - np.abs(behind - 0.12) / 0.10, 0, 1) * (back < 2) * heat
                np.maximum.at(lime, idx, head.astype(np.float32))

    # --- vowels sprayed at every wall
    if st["spray"] > 0.05 and heat > 0.3:
        shape = say((st["vowel"] + 2) % 4, st["wall"], 1.25 - 0.8 * st["spray"])
        lime += st["lips"] * shape * st["spray"] * heat * 0.8

    # --- the mouth, last and on top
    talk = max(h.level, st["said"])
    word = st["mouth"] * say(st["vowel"], g.x, min(1.0, talk))
    keep = 1 - 0.85 * st["mouth"] * min(1.0, 1.5 * talk)
    grape, syrup, lime = grape * keep, syrup * keep, np.maximum(lime * keep, word * (0.25 + 0.75 * talk))
    foam = foam * keep + word * st["said"] * 0.45
    for v, name in ((grape, "grape"), (syrup, "syrup"), (lime, "lime"), (foam, "foam")):
        rgb += np.multiply.outer((v * near * level).astype(np.float32), c[name])
