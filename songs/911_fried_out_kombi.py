"""A fried-out Kombi on a dirt road. Two round cream headlamps sit in the bottom front corners and jolt
on every kick over a rushing ochre floor, throwing dust up the posts, under a bottle-green sky. The flute
is a wagtail on the front sky rail: it hops to each note and flicks its tail. The snare is thunder, forking
down the front posts. At the drop, and every eight bars after, the whole world rolls over: the ground goes
round to the ceiling, and the van follows it up a post and drives on upside down. After the second drop
another van comes the other way along the sky."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Down Under", "artist": "Men At Work", "bpm": 106.84, "seconds": 226}
SWATCHES = {"ochre": "#e07410", "earth": "#a82a04", "bottle": "#007a3c", "cream": "#ffe6a8",
            "wing": "#d8fff0", "bolt": "#b8f4ff", "tail": "#ff1808"}


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    a, b = np.abs(x) - 1.175, np.abs(z) - 1.175
    front, back = np.flatnonzero(z > 0.9), np.flatnonzero(z < -0.9)
    lane = (np.arctan2(b, a) / (2 * np.pi) * 8).round().astype(int) % 8  # which strip of a post
    column = (np.abs(x) > 0.95) & (z > 0.95)
    posts = [np.flatnonzero(column & (x < 0)), np.flatnonzero(column & (x > 0))]
    return {"posts": posts, "hero": Hero("lead", 600, 1500), "score": Score(fade=False), "at": at, "x": x, "y": y, "z": z,
            "lane": lane, "slab": ((y + 1.36) / 0.23).astype(int),
            "front": z > 0.9, "fi": front, "bi": back, "near": np.clip((z + 1.35) / 2.7, 0, 1).astype(np.float32), "rng": cube.rng,
            "turns": 0, "roll": 0.0, "scene": 0, "road": 0.0, "sway": 0.0, "jolt": np.zeros(2), "side": 0,
            "dust": 0.0, "bolts": np.zeros(2), "fork": np.zeros((2, 14), int), "bird": 0.0, "want": 0.0,
            "flick": 0.0, "way": 1, "old": [], "awake": 0.0}


def on_road(angle, out=1.17):
    """A point on the front square at this angle. -90 degrees is the middle of the ground."""
    c, s = np.cos(angle), np.sin(angle)
    m = out / max(abs(c), abs(s))
    return float(c * m), float(s * m)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["old"].clear()
        st.update(turns=0, roll=0.0, scene=0, dust=0.0)
    alive = min(1.0, 3 * f.energy)
    going = s.drops > 0
    # Before a drop everything sinks back to a pair of lamps in the dark
    hold = float(np.clip(s.togo / 6, 0.12, 1))
    st["awake"] += ((1.0 if going else 0.35) * hold - st["awake"]) * (1 - np.exp(-f.dt / (0.04 if s.since < 1 else 0.4)))
    awake = float(st["awake"] * alive)
    fi, bi = st["fi"], st["bi"]

    # --- the world turns over
    if s.drop or going and s.scene != st["scene"]:
        st["turns"] += 1
        st["bolts"][:] = 1.0
        st["fork"] = st["rng"].integers(0, 8, (2, 14))
    st["scene"] = s.scene
    goal = np.pi * st["turns"]
    st["roll"] += float(np.clip((goal - st["roll"]) * 2.2, 0, 2.0)) * min(beats, 0.3)
    if st["roll"] > 2 * np.pi and st["turns"] >= 2:
        st["roll"] -= 2 * np.pi
        st["turns"] -= 2
    roll = st["roll"]
    co, si = float(np.cos(roll)), float(np.sin(roll))
    wx, wy = co * x - si * y, si * x + co * y  # the road's own left-right and up-down

    # --- the ground rushes at the crowd
    st["road"] += beats * (0.9 + 0.5 * s.drive)
    ground = np.clip((-0.93 - wy) / 0.05, 0, 1)
    ruts = np.sin(2 * np.pi * (1.35 * (np.abs(wx) - z) + 0.12 * st["at"].grain - st["road"]))
    ruts = np.clip(1.8 * ruts - 0.1, 0.03, 1)
    dirt = ground * ruts * (0.25 + 0.75 * st["near"]) * awake * (0.55 + 0.45 * ear.thump)
    rgb += dirt[:, None] * c["ochre"]

    # --- the kick jolts the van and kicks up dust
    if ear.beat or ear.kick and s.drive > 0.5 and st["jolt"].max() < 0.35:
        st["side"] ^= 1
        st["jolt"][st["side"]] = 1.0
        st["jolt"][1 - st["side"]] = max(st["jolt"][1 - st["side"]], 0.45)
        st["dust"] = 1.0
    st["jolt"] *= np.exp(-beats / 0.33)
    st["dust"] = float(st["dust"] * np.exp(-beats / 0.45))
    top = -1.0 + 1.75 * st["dust"] * (0.55 + 0.45 * st["near"])
    if st["dust"] > 0.05:
        up = np.flatnonzero((wy > -0.95) & (wy < top) & (st["at"].grain < 0.15 + 0.5 * st["dust"]))
        rgb[up] += ((0.75 * st["dust"] ** 0.6 * awake) * np.clip(1.15 - (wy[up] + 1) / 2.2, 0.2, 1))[:, None] * c["earth"]

    # --- bottle-green sky, with gaps of cloud drifting over
    cloud = np.sin(2.1 * wx + 1.3 * z + 0.35 * st["road"]) + 0.6 * np.sin(3.7 * wx - 0.27 * st["road"])
    sky = np.clip((wy - 0.93) / 0.05, 0, 1) * np.clip(0.5 + 0.9 * cloud, 0.05, 1)
    sky = sky * (0.12 + 0.88 * st["near"]) * awake * (0.42 + 0.5 * ear.crack) * (1 - 0.55 * h.shine * st["front"])
    rgb += sky[:, None] * c["bottle"]

    # --- thunder: forks down the front posts
    if ear.snap and going and s.drive > 0.4 and st["bolts"].max() < 0.2:
        k = ear.beats // 2 % 2
        st["bolts"][k] = 1.0
        if s.storm > 0.8:
            st["bolts"][1 - k] = 0.6
        st["fork"] = st["rng"].integers(0, 8, (2, 14))
    st["bolts"] *= np.exp(-beats / 0.32)
    for k in range(2):
        if st["bolts"][k] > 0.04:
            on = st["posts"][k]
            pick = st["fork"][k][np.clip(st["slab"][on], 0, 13)]
            gap = np.abs((st["lane"][on] - pick + 4) % 8 - 4)
            forks = np.array([1.0, 0.35, 0, 0, 0], np.float32)[gap]
            rgb[on] += (forks * float(st["bolts"][k] * hold))[:, None] * c["bolt"]

    # --- the van: two round lamps a road's width apart, and red tail lights behind
    st["sway"] += beats * 2 * np.pi / 16
    sway = 0.30 * np.sin(st["sway"]) * (1 if going else 0.4)
    vans = [(0.0, c["cream"], 1.0)] + ([(np.pi, c["ochre"], 0.8)] if s.drops > 1 else [])
    fx, fy, bx, by = x[fi], y[fi], x[bi], y[bi]
    face = rgb[fi]
    for turn, tint, power in vans:
        for k, side in enumerate((-1, 1)):
            j = float(st["jolt"][k])
            px, py = on_road(-np.pi / 2 + side * np.pi / 4 + sway - roll + turn)
            up = 0.24 * j if turn == 0 else -0.24 * j  # away from the ground it drives on
            px, py = px + si * up, py + co * up
            r = np.hypot(fx - px, fy - py)
            size = 0.36 + 0.10 * j
            lamp = np.clip((size - r) / 0.05, 0, 1) * (0.72 + 0.28 * j)
            rim = np.clip(1 - np.abs(r - size - 0.13) / 0.05, 0, 1) * (0.35 + 0.5 * j)
            glass = np.minimum(lamp + rim, 1) * (power * alive * (0.55 + 0.45 * hold))
            face *= (1 - glass)[:, None]
            face += glass[:, None] * tint
            red = np.clip((0.24 - np.hypot(bx - px, by - py)) / 0.05, 0, 1) * ((0.3 + 0.7 * j) * alive * power)
            rgb[bi] += red[:, None] * c["tail"]
    rgb[fi] = face

    # --- the flute: a wagtail hopping along the front sky rail
    if h.note:
        st["old"] = ([st["want"]] + st["old"])[:3]
        spot = float(np.clip(2.6 * h.pitch - 1.3, -0.85, 0.85))
        if abs(spot - st["want"]) < 0.22:  # always hops, even on a repeated note
            spot += -0.45 if spot > 0 else 0.45
        st["way"] = 1 if spot > st["want"] else -1
        st["want"], st["flick"] = spot, 1.0
    st["flick"] = float(st["flick"] * np.exp(-beats / 0.4))
    st["bird"] = float(st["bird"] + (st["want"] - st["bird"]) * (1 - np.exp(-f.dt / 0.03)))
    rail = st["front"] & (wy > 0.9)
    lift = 0.35 + 0.65 * h.shine
    for i, was in enumerate(st["old"]):
        mark = rail & (np.abs(wx - was) < 0.10)
        rgb += (mark * (0.5 - 0.14 * i) * h.shine * alive)[:, None] * c["bottle"]
    body = np.abs(wx - st["bird"]) < 0.17
    behind = (st["bird"] - wx) * st["way"]
    tail = (behind > 0.12) & (behind < 0.2 + 0.75 * st["flick"]) & (wy > 0.98 + 0.25 * (1 - st["flick"]))
    bird = rail * np.maximum(body * 1.0, tail * (0.4 + 0.6 * st["flick"])) * lift * alive
    rgb *= (1 - np.clip(bird, 0, 1))[:, None]
    rgb += bird[:, None] * c["wing"]
