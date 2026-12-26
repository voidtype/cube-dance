"""A stag beetle steps out of the leaf litter. The beetle itself is black: you see it as the darkness that
swallows the scattered ochre leaves, with one hard violet rim where its shell cuts the frame. It comes from
the back of the cube to the front one shoulder at a time, a stride a beat. The bass is its jaws: two toothed
mandibles that start at the bottom middle of the front face and reach up both sides, and every bass note bites.
The drop shuts them with a green spark where the tips meet, then heaves the caught frame up off the floor.
Later the wing cases split open, and in the second drop a rival comes from the other side and they lock jaws."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Come Forward", "artist": "IMANU", "bpm": 172, "seconds": 234}
SWATCHES = {"rim": "#7a14ff", "sheen": "#1c0a9c", "leaf": "#b4510a", "moss": "#4a4f08", "spark": "#9dffb8",
            "rival": "#00b87a", "wing": "#ff7a1a"}


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    # leaves: hard little patches, each one lying along a strip
    leaf = np.zeros(cube.n, int)
    for i, run in enumerate(cube.runs):
        n = run.stop - run.start
        leaf[run] = i * 64 + np.arange(n) // 7
    ids, leaf = np.unique(leaf, return_inverse=True)
    luck = cube.rng.random(len(ids))
    return {"hero": Hero("bass", 60, 330), "score": Score(), "at": at, "x": x, "y": y, "z": z,
            "leaf": leaf, "luck": luck, "stir": np.zeros(len(ids), np.float32), "rng": cube.rng,
            # 0 at the hinge (bottom middle), 1 where the tips meet (top middle), for each pair of jaws
            "front": (z > 1.12), "jaw": np.arctan2(np.abs(x), -y) / np.pi,
            "left": (x < -1.12), "right": (x > 1.12), "jaw2": np.arctan2(np.abs(z), -y) / np.pi,
            "lid": (y > 1.0), "stepL": -1.5, "stepR": -1.5, "goL": -1.5, "goR": -1.5, "foot": 0,
            "gape": 0.55, "bite": 9.0, "sheen": 0.0, "lift": 9.0, "push": 0.0, "flap": 0.0, "wing": 0.0}


def jaws(rgb, where, along, reach, body, tip, power):
    """Two toothed mandibles as far as ``reach``, with hot tips."""
    a = along[where]
    tooth = np.where(a > 0.27, (a * 22) % 1.0 < 0.62, 1.0)
    on = np.clip((reach - a) * 60, 0, 1) * tooth
    end = np.clip(1.4 - np.abs(a - reach + 0.03) / 0.028, 0, 1)
    rgb[where] += body * (on * 0.75 * power)[:, None] + tip * (end * 1.2 * power)[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, span = s.ear, f.dt, s.span
    beats = dt / span
    x, y, z = st["x"], st["y"], st["z"]
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.6
    if f.discontinuity:
        st.update(goL=-1.5, goR=-1.5, stepL=-1.5, stepR=-1.5, lift=9.0, bite=9.0)
        st["stir"][:] = 0
    ease = lambda b: 1 - np.exp(-beats / b)

    # --- the walk: left shoulder, right shoulder, one stride a beat
    if s.drop:
        st["lift"], st["bite"] = 0.0, 0.0
    st["lift"] += beats
    st["bite"] += beats
    if ear.beat and ear.beats % 2 == 0 and not storm:
        st["foot"] ^= 1
        side = "goR" if st["foot"] else "goL"
        other = st["goL"] if st["foot"] else st["goR"]
        st[side] = other + (0.24 if s.drive > 0.4 else 0.14)
        if min(st["goL"], st["goR"]) > 1.25:  # all the way out: back into the leaves
            st["goL"] = st["goR"] = -1.5
    if s.togo < 32:  # the deck knows: be at the front when it counts
        near = 1.0 - s.togo / 14
        st["goL"], st["goR"] = max(st["goL"], near), max(st["goR"], near - 0.12)
    for a, b in (("stepL", "goL"), ("stepR", "goR")):
        st[a] += (st[b] - st[a]) * ease(0.35 if st[b] > st[a] else 1.5)
    st["sheen"] = (st["sheen"] + beats / 8) % 1.0

    if not storm:
        rear = 0.35 * (1 - s.drive)  # in a breakdown it rears up: the top leads
        nose = st["stepL"] * (0.5 - x / 2.6) + st["stepR"] * (0.5 + x / 2.6) + rear * y / 1.3
        nose += 0.16 - 0.2 * np.square(y / 1.3)
        d = z - nose  # above 0 is still leaves, below is beetle
        # leaves, stirred by hats and feet
        if ear.snap or ear.beat:
            st["stir"][st["rng"].integers(0, len(st["stir"]), 26)] = 1.0
        st["stir"] *= np.exp(-beats / 1.1)
        luck = st["luck"]
        level = np.where(luck < 0.17, 0.22, 0.0) + st["stir"] * (luck < 0.6) * 0.75
        ground = (level[st["leaf"]] * np.clip(d * 25, 0, 1) * (1.0 - 0.35 * (y > 0))).astype(np.float32)
        kind = (luck[st["leaf"]] * 97 % 1.0 < 0.3)[:, None]
        rgb += np.where(kind, c["moss"], c["leaf"]) * (ground * alive)[:, None]
        # the rim, and the plates of the shell behind it
        rim = np.clip(1.5 - np.abs(d + 0.09) / 0.07, 0, 1)
        plate = ((-d - 0.3) % 0.52 < 0.07) * (d < -0.25)
        glint = np.clip(1 - np.abs((x + y) / 5.2 + 0.5 - 1.4 * st["sheen"] + 0.2) / 0.09, 0, 1) * (d < -0.2)
        push = 0.75 + 0.45 * ear.thump * s.drive
        rgb += c["rim"] * (rim * push * alive)[:, None]
        rgb += c["rim"] * (plate * 0.4 * alive)[:, None]
        rgb += c["sheen"] * (glint * 0.9 * alive)[:, None]

    rgb *= s.light

    # --- the jaws
    if h.note and st["bite"] > 0.45:
        st["bite"] = 0.0
    hit = np.exp(-st["bite"] / 0.5)
    wide = 0.72 if storm else 0.40 + 0.22 * np.clip(st["stepR"], 0, 1)
    goal = 1.0 if st["bite"] < 0.3 and storm else wide + (0.12 * hit if not storm else 0.0)
    st["gape"] += (goal - st["gape"]) * ease(0.09 if goal > st["gape"] else 0.45)
    reach, power = st["gape"], alive * s.hero_light
    shut = np.clip((reach - 0.93) * 16, 0, 1)
    if not storm:
        near = np.clip((max(st["stepL"], st["stepR"]) - 0.2) * 1.6, 0, 1)
        if near > 0:
            jaws(rgb, st["front"], st["jaw"], reach, c["rim"], c["spark"] * 0.8, near * power)
        return

    scene = s.scene % 4 if s.drops < 2 else (2, 1, 0, 3)[s.scene % 4]
    lift = st["lift"]
    if lift < 4:  # the drop: caught, then heaved up. Black under it.
        high = -1.35 + 2.6 * np.clip((lift - 0.5) / 2.5, 0, 1) ** 1.6
        tilt = 0.28 * np.sin(np.pi * np.clip((lift - 0.5) / 2.5, 0, 1))
        d = y - high - tilt * x / 1.3
        ring = np.clip(1.5 - np.abs(d) / 0.075, 0, 1)
        rgb += c["rim"] * (ring * 1.3 * alive)[:, None]
        rgb += c["sheen"] * (np.clip(-d * 20, 0, 1) * ((-d % 0.3) < 0.06) * 0.9 * alive)[:, None]
    if scene in (0, 3) or lift < 4 and scene != 2:
        jaws(rgb, st["front"], st["jaw"], reach, c["rim"], c["spark"], power)
        # the bite throws a green bar back over the roof, along the long edges
        go = 1.3 - 2.9 * np.clip(st["bite"] / 1.2, 0, 1)
        bar = np.clip(1.5 - np.abs(z - go) / 0.08, 0, 1) * (z < 1.12)
        rgb += c["spark"] * (bar * hit * 0.9 * power)[:, None]
        if scene == 3:  # its shadow on the back wall does it half a beat late
            back = z < -1.12
            late = 0.72 + 0.28 * np.clip(1 - abs(st["bite"] - 0.6) / 0.4, 0, 1)
            jaws(rgb, back, st["jaw"], late, c["sheen"], c["rim"], power)
    if scene == 1:  # the wing cases split down the middle and swing out; the wings blur underneath
        want = 0.25 + 0.75 * h.level
        st["wing"] += (want - st["wing"]) * ease(0.3)
        st["flap"] += beats * 2.0
        w = st["wing"]
        fold = np.abs(x) * np.cos(0.9 * w) - (y - 1.3) * np.sin(0.9 * w)
        case = np.clip(1.5 - np.abs(fold - 0.15 - 1.9 * w) / 0.1, 0, 1)
        under = np.clip((0.15 + 1.9 * w - fold) * 20, 0, 1)
        vein = (((np.abs(x) + y * 0.6 + z * 0.35) * 1.6 - st["flap"]) % 1.0 < 0.22)
        rgb += c["rim"] * (case * 1.2 * power)[:, None]
        rgb += c["wing"] * (under * vein * 0.85 * (y > -1.05) * power)[:, None]
    if scene == 2:  # two beetles, jaw to jaw, shoving
        shove = 0.55 * np.sin(np.pi * ear.beats / 8) + (0.25 if ear.beats % 2 else -0.25) * hit
        st["push"] += (shove - st["push"]) * ease(0.3)
        p = st["push"]
        d = x - p - 0.18 * np.cos(2.4 * y)
        jaws(rgb, st["left"], st["jaw2"], reach, c["rim"], c["spark"], power)
        jaws(rgb, st["right"], st["jaw2"], 1.68 - reach, c["rival"], c["spark"], power)
        mid = ~(st["left"] | st["right"])
        rgb += c["rim"] * (np.clip(1.5 - np.abs(d + 0.13) / 0.08, 0, 1) * mid * 1.2 * power)[:, None]
        rgb += c["rival"] * (np.clip(1.5 - np.abs(d - 0.13) / 0.08, 0, 1) * mid * 1.2 * power)[:, None]
        rib = ((np.abs(d) - 0.3) % 0.4 < 0.08) & (np.abs(d) > 0.3) & mid
        rgb += np.where((d < 0)[:, None], c["rim"], c["rival"]) * (rib * 0.4 * power)[:, None]
    if shut > 0 and scene in (0, 3):  # tips meet
        gap = np.hypot(np.hypot(x, y - 1.3), z - 1.3)
        rgb += c["spark"] * (np.clip((0.42 * shut - gap) * 12, 0, 1) * 1.4 * power)[:, None]
