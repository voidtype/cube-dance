"""A wind-up alarm clock going off. Two brass bells sit on the top front corners and a tiny white
striker blurs along the rail between them, one clang for each note of the growling synth, each clang
running out of the bell in rings. The kicks make the whole clock walk along its red shelf, foot by foot, and
glow-in-the-dark green hands tick round the frame. Before a drop a big dark hand comes down and smacks
it quiet from the top. Then it leaps off the shelf, turning right over in the air with its bells, and
lands. Later it rolls along the shelf, its hands race, and at last the feet ring like bells too."""
import math

import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Alarm Clock (Original Mix)", "artist": "Feed Me", "bpm": 128, "seconds": 374}
SWATCHES = {"brass": "#ff9a1a", "clang": "#fff2c0", "radium": "#4dff5a", "red": "#ff1a2a", "steel": "#8fb4ff"}
TAU = 2 * math.pi


def setup(cube):
    use = np.flatnonzero(cube.xyz[:, 2] > -0.6)
    x, y, z = cube.xyz[use].astype(np.float32).T
    front = z > 0.85
    return {"use": use, "draw": np.zeros((len(use), 3), np.float32), "hero": Hero("stab", 250, 1800), "score": Score(),
            "x": x, "y": y, "z": z, "front": front, "depth": np.where(front, 1.0, 0.5).astype(np.float32),
            "shelf": front & (y < -0.85), "tilt": 0.0, "lean": 0.0, "foot": 1, "stomp": 0.0, "snap": 0.0,
            "side": 1, "at": 0.0, "ring": [], "clang": [0.0, 0.0], "tick": 0, "hand": 0.0, "air": 9.0, "size": 0.0,
            "scene": 0, "roll": 0.0, "blur": 0.0, "wave": 9.0}


def add(rgb, amount, colour):
    rgb += amount[:, None] * colour


def wrap(a):
    """Angle to the nearest whole turn, -pi to pi."""
    return a - TAU * np.round(a / TAU)


def render(f, out):
    st, c = f.state, f.colour
    rgb = st["draw"]
    rgb.fill(0)
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, db = s.ear, float(f.dt / s.span)
    x, y, z, front, depth = st["x"], st["y"], st["z"], st["front"], st["depth"]
    if f.discontinuity:
        st["ring"].clear()
        st.update(air=9.0, wave=9.0, stomp=0.0, snap=0.0, roll=0.0, clang=[0.0, 0.0])
    alive = float(min(1.0, 4 * f.energy))
    busy = float(max(s.storm, s.drive))
    storm = s.storm > 0.5
    scene = s.scene % 4 if storm else 0
    second = s.drops > 0 and s.drops % 2 == 0

    # --- what's heard
    if ear.beat:
        st["tick"] += 1
    if ear.kick:
        st["foot"], st["stomp"] = -st["foot"], 1.0
    if ear.snap:
        st["snap"] = 1.0
    st["stomp"] *= math.exp(-db / 0.7)
    st["snap"] *= math.exp(-db / 0.6)

    # --- the leap: over in the air once, then smaller hops as the scenes change
    if s.drop:
        st["air"], st["size"] = 0.0, 1.0
        st["clang"] = [1.0, 1.0]
        st["ring"] = [[0.0, -1], [0.0, 1]]
    elif storm and s.scene != st["scene"] and s.since > 8:
        st["air"], st["size"] = 0.0, 0.5
    st["scene"] = s.scene
    flying = st["air"] < 4
    st["air"] = min(9.0, st["air"] + db)
    t = min(1.0, st["air"] / 4)
    if flying and st["air"] >= 4:
        st["wave"] = 0.0
    st["wave"] = min(9.0, st["wave"] + db)
    hop = st["size"] * 1.1 * 4 * t * (1 - t)
    over = TAU * (t * t * (3 - 2 * t)) * (1 if st["size"] > 0.7 else 0) * (-1 if second else 1)

    # --- the walk: leaning on one foot, then the other
    goal = 0.20 * st["foot"] * busy * (1 if t >= 1 else 0)
    st["lean"] += (goal - st["lean"]) * (1 - math.exp(-db / 0.12))
    if storm and scene == 1 and ear.beat and st["tick"] % 2 == 0:
        st["roll"] += math.pi / 2
    elif scene != 1:
        st["roll"] = TAU * round(st["roll"] / TAU)
    st["tilt"] += (st["roll"] - st["tilt"]) * (1 - math.exp(-db / 0.35))
    # in the air everything rattles at full brightness; before the first drop the clock is half asleep
    wild = (1 - t) ** 0.5 * st["size"] if flying else 0.0
    awake = 1.0 if s.drops else 0.62
    turn = st["lean"] + over + st["tilt"]
    ca, sa = math.cos(turn), math.sin(turn)
    ox, oy = 0.5 * st["lean"], hop
    u, v = (x - ox) * ca - (y - oy) * sa, (x - ox) * sa + (y - oy) * ca  # the clock's own left-right and up-down
    angle = np.arctan2(u, v)  # clockwise from twelve

    # --- the dial: twelve ticks that glow in the dark, wide on the snare, and the hands
    face = depth * alive
    hour = np.abs(wrap(angle * 12)) / 12
    dial = hour < 0.035 + 0.075 * max(st["snap"] * busy, wild)
    add(rgb, dial * front * alive * min(1.0, 0.42 + 0.5 * st["snap"] + 0.6 * wild), c["radium"])
    pace = 1 if scene != 2 else 3
    st["hand"] += (TAU * st["tick"] * pace / 12 - st["hand"]) * (1 - math.exp(-db / 0.10))
    behind = (st["hand"] - angle) % TAU  # how long ago the hand went by
    sweep = np.where(behind < 0.95, 1 - behind / 0.95, 0) ** 1.5
    add(rgb, (0.75 * sweep + (np.abs(wrap(angle - st["hand"])) < 0.12)) * face * 0.9, c["radium"])
    if scene == 2:  # the hands race, one against the other
        other = np.abs(wrap(angle + 0.75 * st["hand"])) < 0.30
        add(rgb, other * face, c["red"])
    else:
        slow = np.abs(wrap(angle - st["hand"] / 12)) < 0.16
        add(rgb, slow * face * 0.6, c["radium"])

    # --- the shelf: a red bar that takes the weight of each foot
    down = st["shelf"] & (x * st["foot"] > -0.1) if t >= 1 else st["shelf"] & (np.abs(x) < 0.3 + st["wave"])
    if s.drops or busy > 0.5:
        rgb[st["shelf"]] *= 0.25
        add(rgb, down * alive * (0.22 + 0.78 * st["stomp"]) * (1.0 if t >= 1 else 0.35 + 0.65 * wild), c["red"])
    if st["wave"] < 2.5:  # it lands, and the shelf throws the shock up the posts
        shock = np.abs(y + 1.3 - 1.25 * st["wave"]) < 0.20
        add(rgb, shock * face * (1 - st["wave"] / 2.5), c["red"])

    rgb *= float(s.light) * awake

    # --- the bells, and the striker between them
    shown = alive * float(s.hero_light)
    if h.note:
        st["side"] = -st["side"]
        k = 0 if st["side"] < 0 else 1
        st["clang"][k] = 1.0
        st["ring"] = st["ring"][-3:] + [[0.0, st["side"]]]
        st["blur"] = 1.0
    st["blur"] *= math.exp(-db / 1.0)
    st["at"] += (st["side"] - st["at"]) * (1 - math.exp(-db / 0.06))
    four = storm and scene == 3
    for k, side in enumerate((-1, 1)):
        st["clang"][k] *= math.exp(-db / 0.45)
        hit = st["clang"][k]
        d = np.sqrt(np.square(u - side * 1.18) + np.square(v - 1.18) + np.square(z - 1.18))
        if four:
            d = np.minimum(d, np.sqrt(np.square(u + side * 1.18) + np.square(v + 1.18) + np.square(z - 1.18)))
        dome = d < 0.62 + 0.10 * hit + 0.25 * wild
        rgb[dome] *= 0.1
        add(rgb, dome * min(1.0, 0.34 + 0.45 * hit + 0.5 * wild) * shown * awake, c["brass"])
        add(rgb, dome * hit * 0.7 * shown * awake, c["clang"])
        for r in st["ring"]:
            if r[1] == side:
                edge = np.abs(d - 0.72 - 1.0 * r[0]) < 0.075
                add(rgb, edge * max(0.0, 1 - r[0] / 1.6) * depth * shown, c["brass"])
    for r in st["ring"]:
        r[0] += db
    st["ring"] = [r for r in st["ring"] if r[0] < 1.6]
    rail = front & (v > 0.85) & (np.abs(u) < 0.62)
    dot = np.abs(u - 0.5 * st["at"]) < 0.13
    rgb[rail] *= 1 - 0.8 * st["blur"] * float(s.hero_light)
    add(rgb, rail * (0.30 * st["blur"] + dot * (0.35 + 0.65 * st["blur"])) * shown, c["clang"])

    # --- the hand that smacks it quiet comes down from above
    light = float(s.hero_light)
    if light < 0.98 and s.since > 4:
        palm = y > -1.45 + 2.9 * light
        rgb[palm] = 0
        add(rgb, (np.abs(y + 1.45 - 2.9 * light) < 0.07) * front * alive * min(1.0, 3 * light), c["steel"])
    out[st["use"]] = np.clip(rgb, 0, 1)
