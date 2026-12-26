"""Titans pushing boulders. Two huge iron spheres lean on opposite faces and are heaved up, one shoulder and then
the other, a notch a beat, sinking back a little each time; below each one orange arms strain up the posts from
the floor. The growl shows as fire in the cracks of the rock, which turn as the boulders roll. When it goes quiet
the rock is black and only the cracks and arms are left. At the drop both slip, crash to the floor and then roll
over and under each other through the middle, throwing white-hot sparks where they grind. Later they grind flat
like millstones, or one boulder comes through alone; after the second drop they have split and burn inside."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Muscle Rollers - Original Mix", "artist": "Feed Me, Kill The Noise", "bpm": 128, "seconds": 366}
SWATCHES = {"iron": "#7F8FA3", "strain": "#FF6A00", "ember": "#B81E00", "spark": "#FFF0C8"}
SIZE = 1.52


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("stab", 260, 1100), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
            "spot": np.array([[0, -1.5, 1.2], [0, -1.5, -1.2]], np.float32), "roll": np.zeros(2),
            "lift": np.array([-1.7, -1.7]), "push": np.zeros(2), "turn": 0.0, "hit": 0.0, "blow": 0.0,
            "arm": at.post & (at.lane > 0.45), "speck": cube.rng.random(cube.n).astype(np.float32)}


def boulder(st, i, plane, size, gap):
    """Metres to its surface, and how much of a crack each light sits in."""
    v = st["xyz"] - st["spot"][i]
    d = np.sqrt((v * v).sum(axis=1)) - size
    a, b = plane
    turn = np.arctan2(v[:, a], v[:, b]) + np.float32(st["roll"][i])
    crack = np.abs((turn * 7 / (2 * np.pi) + 0.22 * np.sin(5 * turn)) % 1 - 0.5)  # uneven gaps, so it reads as rock
    return d, crack < gap + 0.02 * i


def render(f, rgb):
    st, at, c = f.state, f.state["at"], f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    if f.discontinuity:
        st["lift"][:], st["push"][:], st["blow"], st["hit"] = -1.7, 0, 0.0, 0.0
    raging, scene = s.storm > 0.5, s.scene % 4
    quiet = float(np.clip(1 - s.drive * 2, 0, 1)) * (not raging)
    if h.note:
        st["blow"] = 1.0
    st["blow"] *= np.exp(-beats / 0.5)
    if ear.beat:
        st["hit"] = 1.0
    st["hit"] *= np.exp(-beats / 0.4)
    st["push"] *= np.exp(-beats / 0.7)

    size, plane, was = SIZE, (1, 2), st["spot"].copy()
    fight = raging and s.since > 1.0
    if not raging or s.since > 40 and s.storm < 0.55:
        # Heave: left on one beat, right on the next, and slip back a little in between
        if ear.beat and s.drive > 0.3:
            who = ear.beats % 2
            st["push"][who] = 1.0
            if st["lift"][who] > 1.15:
                st["lift"][who] = -1.9  # it gets away from them
        st["lift"] += beats * (0.62 * (st["push"] > 0.45) - 0.09) if not quiet else beats * (-1.5 - st["lift"]) / 12
        goal = np.array([[0, st["lift"][0], 1.2], [0, st["lift"][1], -1.2]])
        ease = 0.20
    elif not fight:  # both slip
        fall = 1.1 - 2.6 * min(1.0, s.since) ** 2
        goal, ease = np.array([[0, fall, 1.2], [0, fall, -1.2]]), 0.02
        st["turn"], st["lift"][:] = -0.9, -1.7
    else:
        lurch = 0.55 + 1.1 * st["hit"]  # they grind on each kick
        st["turn"] += beats * 2 * np.pi / 6 * lurch * (-1 if scene == 3 else 1)
        a, b = np.cos(st["turn"]), np.sin(st["turn"])
        ease, size = 0.12, 1.43
        if scene == 1:  # flat, like millstones
            goal, plane = np.array([[1.05 * a, 0.62, 1.05 * b], [-1.05 * a, -0.62, -1.05 * b]]), (0, 2)
        elif scene == 2:  # one alone, straight through
            way = ((s.since / 8) % 1) * 2 - 1
            goal = np.array([[2.9 * way, -0.45 + 0.25 * st["hit"], 0], [0, -9, 0]])
            plane, size = (1, 0), 1.75
        elif scene == 3:
            goal, plane = np.array([[1.0 * a, 1.0 * b, 0], [-1.0 * a, -1.0 * b, 0]]), (1, 0)
        else:
            goal = np.array([[0, 1.0 * b, 1.0 * a], [0, -1.0 * b, -1.0 * a]])
    far = np.abs(goal - st["spot"]).max() > 2.5
    st["spot"] += (goal - st["spot"]) * (1 if far else 1 - np.exp(-beats / ease)) if beats else 0
    if not far:  # a rock turns as far as it travels
        step = st["spot"] - was
        st["roll"] += np.abs(step).sum(axis=1) / size * np.array([1, -1]) * (1.4 if raging else 1)

    burn = raging and s.drops >= 2
    gaps = []
    for i in (0, 1):
        d, crack = boulder(st, i, plane, size, 0.14 if raging else 0.085)
        gaps.append(d)
        rock = d < 0
        rim = np.clip(1 + d / (0.30 if raging else 0.16), 0, 1) * rock
        solid = (0.15 + (0.20 + 0.22 * st["hit"]) * raging) * (rock & ~crack) + 0.85 * rim * ~crack
        rgb += c["iron"] * (solid * (1 - 0.85 * quiet) * (0.55 + 0.60 * s.storm + 0.25 * st["push"][i]))[:, None]
        fire = (crack & rock) * (0.16 + 0.55 * h.level + 0.8 * st["blow"])
        rgb += (c["ember"] + (c["strain"] - c["ember"]) * st["blow"]) * fire[:, None]
        if burn:  # split open: the heart shows deep inside
            rgb += c["ember"] * ((d < -0.42) * ~crack * (0.35 + 0.5 * h.level))[:, None]
        if not raging:  # arms, from the floor up to the rock
            side = at.z * (1 if i == 0 else -1) > 0
            under = st["arm"] & side & (d > 0.03) & (st["xyz"][:, 1] < st["spot"][i, 1] + 0.2)
            pull = 0.55 + 0.45 * np.sin(22 * at.up - 3.0 * f.t * (1 + quiet) + 9 * at.lane)
            rgb += c["strain"] * (under * pull * np.clip(0.12 + 0.95 * st["push"][i] + 0.4 * quiet * h.level, 0, 1))[:, None]

    if fight and scene != 2:  # where they touch
        touch = (np.abs(gaps[0] - gaps[1]) < 0.26) * (np.minimum(*gaps) < 0.35)
        st["speck"] = np.where(f.cube.rng.random(at.n) < 0.25, f.cube.rng.random(at.n), st["speck"]).astype(np.float32)
        glow = touch * (0.35 + 0.65 * (st["speck"] > 0.5)) * (0.6 + 0.8 * st["hit"])
        rgb *= (1 - 0.8 * touch)[:, None]
        rgb += (c["spark"] * 0.7 + c["strain"] * 0.3) * glow[:, None]
    elif raging and not fight or fight and s.since < 2.5:  # the crash runs out along the floor
        out = np.abs(np.abs(at.z) - (1 - max(0.0, s.since - 0.9) * 1.1))
        rgb += c["spark"] * ((at.y < -0.86) * (out < 0.14) * (s.since > 0.85))[:, None]
    rgb *= s.light * np.clip(f.energy * 6, 0, 1)
