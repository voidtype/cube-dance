"""Weight on, weight off. Two posts are a dancer's legs. All the light in the cube stands in one of them, bone white,
and on the beat it's gone and stands in the other, with nothing between and no fade. The stab of the track is the
knee: a hard bright block that drops down the loaded leg, and for minutes only its depth changes. In a breakdown the
dancer sinks, one slow step a bar. At the drop both legs are off for a whole beat of airborne dark, then the landing:
hard sulphur across the floor from the foot that came down. The second drop is danced on the hands, upside down."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "On Off (Original Mix)", "artist": "Cirez D", "bpm": 127.98, "seconds": 547}
SWATCHES = {"bone": "#fff0d6", "sulphur": "#e6f000"}
ROUND = (5, 4, 0, 1)  # the four feet, going round the floor


def setup(cube):
    n, xyz = cube.n, np.ascontiguousarray(cube.xyz, np.float32)
    leg = np.full(n, -1)  # which foot each upright belongs to
    foot = np.full((2, n), -1)  # corners of the floor and of the ceiling
    reach = np.full((2, 4, n), 9.0, np.float32)  # metres along the floor from each foot
    slabs = [np.zeros(n, bool), np.zeros(n, bool)]
    for i, k in enumerate(ROUND):
        near = (np.abs(xyz[:, 0] - cube.corner_xyz[k, 0]) < 0.4) & (np.abs(xyz[:, 2] - cube.corner_xyz[k, 2]) < 0.4)
        leg[near & (np.abs(xyz[:, 1]) < 0.95)] = i
        foot[0, cube.corner[k]] = i
        foot[1, cube.corner[k + 2]] = i  # the same corner, up above
    for side, sign in enumerate((-1, 1)):
        slabs[side] = xyz[:, 1] * sign > 0.95
        for i, k in enumerate(ROUND):
            walk = np.abs(xyz[:, 0] - cube.corner_xyz[k, 0]) + np.abs(xyz[:, 2] - cube.corner_xyz[k, 2])
            reach[side, i] = np.where(slabs[side], walk, 9.0)
    return {"hero": Hero("stab", 280, 1500), "score": Score(), "leg": leg, "foot": foot, "reach": reach,
            "tall": (xyz[:, 1] + 1.3) / 2.6, "on": 0, "steps": 0, "knee": 0.6, "want": 0.6, "sink": 1.0, "stamp": 9.0,
            "since": 9.0, "slow": 0.0, "notes": 0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, n = s.ear, dt / s.span, f.cube.n
    alive = min(1.0, 3 * f.energy)
    song = f.track
    late = bool(song and song.duration and song.elapsed > 0.55 * song.duration)
    raging = s.storm > 0.4 and s.drops > 0
    hands = raging and (s.drops % 2 == 0 or late and s.drops == 1)
    act = (("stamp", "split", "turn", "stamp") if not hands else ("stamp", "turn", "split", "turn"))[s.scene % 4] if raging else "legs"
    rest = s.calm > 3 and not raging
    if f.discontinuity:
        st["steps"], st["sink"], st["slow"] = 0, 1.0, 0.0

    # Which leg carries the weight. It changes on the beat, or once a bar in a breakdown.
    st["stamp"] += beats
    st["slow"] += beats
    if s.drop or ear.beat and (not rest or st["slow"] > 3.5):
        st["steps"] += 1
        st["stamp"] = st["slow"] = 0.0
        k = st["steps"]
        pair = (k // 32) % 2  # every eight bars the dancer turns to use the other two posts
        if act == "turn":
            st["on"] = k % 4 if not hands else -k % 4
        elif act == "split":
            st["on"] = k % 2
        else:
            st["on"] = (2 * (k % 2) + pair) % 4 if raging else (k % 2 + pair) % 4
    on = st["on"]

    # The knee: every stab bends it to a new depth, deeper as the acts go by
    st["since"] += beats
    depth = min(1.0, 0.25 + 0.25 * min(3, s.opened // 32)) if not raging else 1.0
    if h.note:
        st["notes"] += 1
        st["since"] = 0.0
        st["want"] = 0.60 - depth * (0.10 + 0.24 * ((st["notes"] * 2) % 5) / 4)
    st["knee"] += (st["want"] - st["knee"]) * (1 - np.exp(-beats / 0.05))
    st["sink"] += ((0.42 if rest else 1.0) - st["sink"]) * (1 - np.exp(-beats / (24.0 if rest else 1.0)))
    tall = 1 - st["tall"] if hands else st["tall"]  # on the hands, down is up
    floor = 1 if hands else 0
    knee = st["knee"] * (0.45 + 0.55 * st["sink"])
    hip = min(1.0, (knee + 0.40) * st["sink"] + 0.05)  # a bent leg is a shorter one

    white, acid, joint = (np.zeros(n, np.float32) for _ in range(3))
    hit = float(np.exp(-st["stamp"] / 0.35))
    bend = float(np.exp(-st["since"] / 0.6))
    air = s.togo < 1.0 and not raging  # both feet off the ground
    if act == "split":  # opposite posts together, the floor empty
        loaded = (st["leg"] >= 0) & (st["leg"] % 2 == on % 2)
    else:
        loaded = st["leg"] == on
    shin = loaded & (tall < knee)
    thigh = loaded & (tall >= knee) & (tall < hip)
    block = loaded & (np.abs(tall - knee) < 0.055 + 0.045 * bend)
    level = 0.58 if act == "legs" else 0.42
    white += shin * level + thigh * (level * 0.62)
    joint += block * (0.45 + 0.75 * bend)
    planted = st["foot"][floor]
    planted = (planted >= 0) & ((planted % 2 == on % 2) if act == "split" else (planted == on))
    if act == "legs":
        white += planted * (0.45 + 0.55 * hit * s.drive)

    # --- the landing: sulphur, with a hard front, out from the foot --------------------------
    way = st["reach"][floor, on]
    if act != "legs":
        acid += planted * 1.0
    if act == "stamp":
        if s.since < 4:  # right across the floor, then drawn back foot by foot
            acid += way < min(5.4, 2.6 + 9 * s.since)
        else:
            far = 2.75 * min(1.0, 0.35 + 5 * st["stamp"]) * (1.0 if st["stamp"] < 0.55 else 0.42)
            acid += way < far
    elif act == "turn":  # a pivot: the free leg sweeps the opposite side
        free = st["reach"][floor, (on + 2) % 4]
        acid += (way < 0.9) * 1.0
        acid += (free < 1.3) * (0.75 if st["stamp"] > 0.45 else 0.0)
    elif act == "split":  # a line slides out along the floor from both feet, as deep as the knee is low
        out = 0.35 + 1.0 * np.clip((0.62 - knee) / 0.35, 0, 1)
        both = np.minimum(st["reach"][floor, on % 2], st["reach"][floor, on % 2 + 2])
        acid += both < out
    np.minimum(acid, 1.0, out=acid)
    if s.drops and s.since < 1.5:  # the landing goes through the knees
        joint += loaded * 0.5 * np.exp(-s.since / 0.4)

    light = 0.0 if air else alive * s.light
    lead = 0.0 if air else alive * s.hero_light
    paints = np.array([c["bone"] * light, c["sulphur"] * light, c["bone"] * lead], np.float32)
    white *= joint < 0.3
    np.minimum(joint, 1.1, out=joint)
    rgb += np.stack((white, acid, joint), 1).astype(np.float32) @ paints
