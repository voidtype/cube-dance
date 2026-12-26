"""A shipbreaking beach. Blue-white cutting torches run round the front of the hull, leaving a cut that cools
from white to orange to dull red, and on every kick the plate they freed falls the height of the cube as a red
slab and lands. Before the drop the hull comes apart plate by plate. The drop lets the keel go: a white-hot
square falls straight out of the bottom, and the bare ribs (the posts) ring like struck steel on every snare.
After the second drop the plates come down crooked, one way then the other, and the ribs ring higher.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Deconstruct", "artist": "Culture Shock", "bpm": 174.0, "seconds": 281}
SWATCHES = {"arc": "#d8f0ff", "steel": "#2f62d8", "rust": "#c81e08", "hot": "#ff7a18", "sea": "#0e2a55"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # How far round the front face each light is, 0-4, clockwise from the top left
    per = np.where((y >= np.abs(x)), (x + 1) / 2,
                   np.where(x >= np.abs(y), 1 + (1 - y) / 2,
                            np.where(-y >= np.abs(x), 2 + (1 - x) / 2, 3 + (1 + y) / 2)))
    front = z > 0.72
    spot = np.where(np.abs(x) < 0.72, x, np.where(np.abs(y) < 0.72, y, z))
    plate = at.edge * 4 + np.clip(((spot + 1) * 2).astype(int), 0, 3)
    fronts = np.array([front[plate == i].mean() if (plate == i).any() else 0 for i in range(48)])
    order = np.argsort(-fronts + 0.6 * cube.rng.random(48))
    idx = np.flatnonzero(front)
    return {"hero": Hero("stab", 300, 1500), "score": Score(), "at": at, "per": per[idx].astype(np.float32) % 4,
            "idx": idx, "grain": at.grain[idx], "rise": (at.up * 1.5 + at.grain * 0.5)[idx].astype(np.float32),
            "pace": (0.7 + 0.6 * at.lane[idx]).astype(np.float32),
            "depth": np.where(z > 0.5, 1.0, np.where(z < -0.72, 0.4, 0.6)).astype(np.float32),
            "rib": np.abs(x) > 0.72, "frame": (np.abs(x) > 0.72) & (np.abs(z) > 0.72),
            "plate": plate, "order": order, "heat": np.zeros(len(idx), np.float32), "gone": np.full(48, 99.0, np.float32),
            "on": np.ones(48, np.float32), "cut": 0, "torch": 0.0, "slabs": [], "ring": 0.0, "phase": 0.0, "side": 1.0,
            "flare": 0.0, "land": 0.0, "wind": 0.0, "count": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    at, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    alive = float(min(1.0, 3 * f.energy))
    loud = float(h.level)
    busy = float(np.clip(s.drive * 1.2, 0, 1))
    again = s.drops >= 2
    if f.discontinuity:
        st["slabs"].clear()
        st["heat"][:] = 0
        st["on"][:] = 1
        st["cut"] = 0
        st["ring"] = st["land"] = st["flare"] = 0.0

    # --- the hull comes apart, a plate at a time, whenever there's no chorus ---
    st["gone"] += beats
    if s.storm < 0.3:
        if ear.beat and ear.beats % 2 == 0 and alive > 0.3:
            i = st["order"][st["cut"] % 48]
            if st["cut"] % 48 == 0:
                st["on"][:] = 1
            st["on"][i], st["gone"][i] = 0.0, 0.0
            st["cut"] += 1
    else:
        st["on"] *= np.exp(-beats / 1.5)
        st["cut"] = 0
    hull = (st["on"] * (0.24 if s.drops == 0 else 0.18) * (1 - busy * 0.5))[st["plate"]] * alive * (1 - s.storm)
    rgb += (hull * st["depth"])[:, None] * c["steel"]
    fresh = np.exp(-st["gone"] / 1.6)[st["plate"]] * alive * (1 - s.storm)
    rgb += (fresh * 0.9)[:, None] * c["rust"]

    # --- freed plates fall: one for every kick, a slow one now and then without them ---
    hit = ear.kick and busy > 0.3
    slow = busy <= 0.3 and ear.beat and ear.beats % 8 == 0 and alive > 0.3
    if s.drop:
        st["slabs"] = [[0.0, 1.0, 0.0, 0.0, 2.0]]
    elif hit or slow:
        st["count"] += 1
        way = 1 if st["count"] % 2 else -1
        mode = s.scene % 4 if s.storm > 0.4 else 0
        tilt = way * 0.45 if again and mode != 2 else 0.0
        half = way if mode in (1, 3) and not again else 0   # half a deck at a time, left then right
        st["slabs"] = st["slabs"][-3:] + [[0.0, 0.75 if hit else 5.0, tilt, half, 1.0]]
    y, x = at.y, at.x
    for one in st["slabs"]:
        one[0] += beats
        age, fall, tilt, half, hot = one
        k = age / fall
        level = float(1.0 - 2.0 * k * k)
        if level > -1.35 - abs(tilt):
            d = np.abs(y + tilt * x - level)
            body = np.clip((0.21 + 0.13 * s.storm - d) * 14, 0, 1) * st["depth"]
            if half:
                body = body * (x * half > -0.05)
            edge = np.clip((0.06 - np.abs(y + tilt * x - level + 0.17)) * 20, 0, 1) * st["depth"]
            rgb += (body * float(alive * hot * (0.8 + 0.6 * s.storm)))[:, None] * (c["rust"] + c["hot"] * float(0.35 * s.storm))
            rgb += (edge * alive * (0.8 if hot < 2 else 2.0))[:, None] * (c["hot"] if hot < 2 else c["arc"])
        elif hot < 2 and k < 9:
            st["land"] = 1.0
            one[0] = 99.0 * fall
    st["slabs"] = [o for o in st["slabs"] if o[0] < 9 * o[1]]
    st["land"] *= np.exp(-beats / 0.45)
    keel = 0.0 if s.storm > 0.4 and s.since < 32 else 1.0       # let go by the drop, back eight bars later
    if keel and st["land"] > 0.03:
        rgb += ((y < -0.72) * st["depth"] * st["land"] * (0.35 + 0.65 * s.storm) * alive)[:, None] * c["hot"]

    # --- the ribs ring: a standing wave in the posts, struck by the snare, kept going by the bass ---
    if ear.snap or s.drop:
        st["ring"] = 1.0
    st["ring"] *= np.exp(-beats / (0.9 + 0.6 * s.storm))
    st["phase"] += beats * 0.5
    if busy > 0.05:
        mode = (2, 3, 4, 3)[s.scene % 4] + (2 if again else 0)
        wide = float(0.04 + 0.24 * st["ring"] + 0.08 * ear.rumble)
        slide = float(0.18 * np.sin(2 * np.pi * st["phase"]) / mode)
        wave = np.abs(np.sin(np.pi * mode * (at.up + slide)))
        belly = np.clip((wave - 1 + wide) * 7, 0, 1)
        power = busy * (0.35 + 0.65 * s.storm) * (0.28 + 0.15 * s.storm + 0.85 * st["ring"]) * alive
        tone = c["steel"] + (c["arc"] - c["steel"]) * (0.75 * st["ring"] ** 2)
        rgb += (belly * st["frame"] * st["depth"] * power)[:, None] * tone

    rgb *= s.light * (1 - 0.25 * loud * (1 - s.storm))

    # --- the torches: the hero. They leap on every note and leave a cut that cools ---
    st["flare"] = 1.0 if h.note else st["flare"] * np.exp(-beats / 0.3)
    if h.note and s.storm > 0.4 and h.since == 0 and ear.beats % 4 == 0:
        st["side"] = -st["side"]
    pace = 0.07 + 0.10 * busy + 0.15 * s.storm
    st["torch"] = (st["torch"] + st["side"] * beats * pace * (0.5 + 0.8 * loud + 1.6 * st["flare"])) % 4
    many = 1 if s.storm < 0.4 and busy < 0.5 else 2
    lap = 4 / many
    idx, per, grain = st["idx"], st["per"], st["grain"]
    gap = np.abs((per - st["torch"] + lap / 2) % lap - lap / 2)
    head = np.clip((0.075 + 0.05 * st["flare"] - gap) * 22, 0, 1)
    st["heat"] *= np.exp(-beats / (2.2 - 1.6 * busy))
    np.maximum(st["heat"], head * min(1.0, 0.35 + loud), out=st["heat"])
    shown = float(alive * s.hero_light)
    heat = st["heat"] * shown
    # Sparks pour down from each torch
    st["wind"] = (st["wind"] + beats * 1.4) % 1000.0
    fall = (st["rise"] + st["wind"] * st["pace"]) % 1.0
    spark = (fall < 0.10) * (grain > 0.45) * float((loud * 0.8 + 0.2) * (0.5 + 0.5 * busy) * 0.8 * shown)
    rgb[idx] += (heat[:, None] * c["rust"] + (heat * heat * heat + spark)[:, None] * c["hot"]
                 + (head * float(shown * (0.6 + 0.9 * loud)))[:, None] * c["arc"])
