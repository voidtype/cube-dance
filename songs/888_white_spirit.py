"""A poltergeist in bottled spirit. A blue-white flame, nearly clear, licks along one edge at a time and leaves
no scorch; the riff makes it leap. Short pale bars lie on the edges like furniture in a dark house, and get
shoved out of place, hold there, and snap back. In a breakdown only a pair of eyes looks round the top rails.
The drop throws a tall white sheeted figure at one face after another: it bursts open from the middle of the
top rail, two holes for eyes, and hangs down both posts to a torn hem with nothing below. In the second drop
it has arms that reach along the sides, and another stands behind it."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "White Spirit - Original Mix", "artist": "Feed Me", "bpm": 128, "seconds": 396}
SWATCHES = {"meths": "#0A2CFF", "clear": "#8FC4FF", "white": "#F4F8FF", "bone": "#7E93B8"}
FACES = ((2, 1), (0, 1), (2, -1), (0, -1))  # axis and side, in order round the cube


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    faces = []
    for axis, side in FACES:
        idx = np.flatnonzero(p[:, axis] * side > 0.86)
        near = np.flatnonzero((p[:, axis] * side <= 0.86) & (np.abs(p[:, 2 - axis]) > 0.86) & (at.y > 0.86))
        faces.append((idx, p[idx, 2 - axis], at.y[idx], at.grain[idx], near, 1 - p[near, axis] * side))
    along = np.take_along_axis(p, np.abs(p).argmin(axis=1)[:, None], 1)[:, 0]
    return {"hero": Hero("lead", 350, 1300), "score": Score(), "at": at, "along": along.astype(np.float32),
            "faces": faces, "off": np.zeros(12), "goal": np.zeros(12), "hold": np.zeros(12), "vel": np.zeros(12),
            "hot": np.zeros(12), "order": cube.rng.permutation(12), "turn": 0, "face": 0, "age": 9.0,
            "flames": [[0, 2, 0.0], [7, 3, 0.4]], "leap": 0.0, "look": 0, "eye": 0.0}


def shove(s, rng, count):
    for e in rng.choice(12, count, replace=False):
        s["goal"][e] = rng.choice((-1, 1)) * rng.uniform(0.42, 0.55)
        s["hold"][e], s["hot"][e] = rng.uniform(0.7, 1.6), 1.0


def figure(f, rgb, face, age, power, arms):
    """A sheet with two eyes, thrown open from the top middle. ``age`` in beats."""
    c = f.colour
    idx, u, y, grain, near, back = f.state["faces"][face]
    wide = 1.05 * (1 - np.exp(-age / 0.09))
    fall = 1.72 * (1 - np.exp(-max(0, age - 0.08) / 0.16))
    hem = 1 - fall + 0.13 * np.sin(9 * u + 3 * f.t) + 0.22 * (grain - 0.5) + 0.10 * np.sin(5.1 * f.t + 4 * np.sign(u))
    lit = (np.abs(u) < wide) * (y > hem)
    eyes = (np.abs(np.abs(u) - 0.32) < 0.17) * (y > 0.8)
    lit = lit * ~eyes
    low = np.clip((y - hem) / 0.9, 0, 1)[:, None]
    rgb[idx] += (c["clear"] * 0.55 * (1 - low) + c["white"] * low) * (lit * power)[:, None]
    if arms > 0:
        reach = arms * 1.25 * (1 - np.exp(-max(0, age - 0.25) / 0.2))
        rgb[near] += c["clear"] * ((back < reach) * power * 0.85)[:, None]


def render(f, rgb):
    st, at, c = f.state, f.state["at"], f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, rng = s.ear, f.cube.rng
    beats = f.dt / s.span
    if f.discontinuity:
        st["off"][:] = st["goal"][:] = st["hot"][:] = st["vel"][:] = 0
        st["age"] = 9.0
    storm, scene = s.storm, s.scene % 4
    raging = storm > 0.5
    still = s.drive < 0.45

    # The furniture: a bar on each edge, shoved and dragged back
    if s.drop:
        st["goal"][:], st["hold"][:], st["hot"][:] = 0.52, 1.2, 1.0
        st["goal"][::2] *= -1
    elif ear.beat and not still:
        n = ear.beats
        if raging and scene in (1, 3):
            shove(st, rng, 4 if scene == 3 else 2)
        elif n % 2 == 0:
            shove(st, rng, 1 + (s.opened > 64))
    elif h.note and still and rng.random() < 0.3:
        shove(st, rng, 1)
    st["hold"] -= beats
    st["goal"][st["hold"] < 0] = 0.0
    dt = min(f.dt, 0.04)
    for _ in range(2):  # an underdamped spring, so it rattles as it stops
        st["vel"] += (900 * (st["goal"] - st["off"]) - 26 * st["vel"]) * dt / 2
        st["off"] += st["vel"] * dt / 2
    st["hot"] *= np.exp(-beats / 0.7)
    shown = np.zeros(12)
    many = 12 if raging and scene == 3 else 7 if raging and scene == 1 else 4 if raging else 0 if still else min(9, 3 + s.opened // 32)
    shown[st["order"][:many]] = 1
    glow = shown * 0.32 + st["hot"] * (0.9 if not still else 0.5)
    bar = np.abs(st["along"] - st["off"][at.edge]) < 0.42
    rgb += c["bone"] * (bar * glow[at.edge])[:, None]

    # The figure
    st["age"] += beats
    each = 1 if scene == 2 else 2
    if s.drop:
        st["turn"], st["age"], st["face"] = 0, 0.0, 0
    elif raging and scene in (0, 2) and ear.beat and st["age"] > each - 0.4:
        st["turn"] += 1
        st["age"] = 0.0
        st["face"] = (st["face"] + (2 if scene == 2 and st["turn"] % 4 else 1)) % 4
    if raging and scene in (0, 2) or st["age"] < 2:
        a = st["age"]
        power = (0.55 + 0.60 * np.exp(-a / 0.8)) * np.clip((each + 0.6 - a) * 3, 0, 1) * storm
        arms = 1.0 if s.drops >= 2 else 0.0
        figure(f, rgb, st["face"], a, power, arms)
        if s.drops >= 2 and scene == 0:
            figure(f, rgb, (st["face"] + 2) % 4, a, power * 0.35, 0)

    # In the quiet, a pair of eyes on a top rail
    st["eye"] += ((1.0 if still and s.calm > 4 else 0.0) - st["eye"]) * (1 - np.exp(-beats / 2))
    if st["eye"] > 0.02:
        st["look"] += beats / 8
        k, part = int(st["look"]) % 4, st["look"] % 1
        idx, u, y, *_ = st["faces"][k]
        lid = np.clip(min(part, 1 - part) * 14, 0, 1) * (0 if 0.55 < part < 0.58 else 1)
        gaze = 0.38 * np.sin(np.round(part * 4) * 2.1)
        rgb[idx] += c["white"] * ((np.abs(np.abs(u - gaze) - 0.27) < 0.10) * (y > 0.84) * lid * st["eye"] * 0.8)[:, None]
    rgb *= s.light

    # The flame: runs an edge, picks another, leaps on each note
    if h.note:
        st["leap"] = 1.0
    st["leap"] *= np.exp(-beats / 0.55)
    leap, live = st["leap"], np.clip(f.energy * 6, 0, 1)
    pace = 0.16 + 0.22 * (not still) + (0.7 if raging and scene == 1 else 0) + 0.7 * leap
    twins = raging and scene in (1, 3)
    for j, fl in enumerate(st["flames"][:2 if twins else 1]):
        fl[2] += beats * pace
        if fl[2] > 1.25:
            ways = [fl[1] ^ d for d in (4, 2, 1) if fl[1] ^ d != fl[0]]
            fl[:] = [fl[1], int(ways[rng.integers(2)]), 0.0]
        long = 0.52 + 0.20 * h.level + 0.40 * leap
        idx, u = f.cube.route(fl[0], fl[1])
        gone = (fl[2] - u) / long
        flick = 0.62 + 0.38 * np.sin(31 * u - 17 * f.t + 6 * at.lane[idx]) * np.sin(13 * u + 11 * f.t)
        body = np.clip(1 - gone, 0, 1) * (gone > 0) * (gone < 0.25 + 0.95 * (0.5 + 0.5 * np.sin(8.3 * f.t + 40 * at.lane[idx])))
        tip = np.clip(1.4 - gone * 4, 0, 1)[:, None]
        hue = c["meths"] * (1 - tip) * 0.9 + (c["clear"] * (1 - leap) + c["white"] * leap) * tip
        dim = 0.45 if raging and scene in (0, 2) else 1.0
        rgb[idx] *= (1 - 0.8 * np.clip(body, 0, 1))[:, None]  # it shows through whatever it crosses
        rgb[idx] += hue * (body * flick * (0.95 + 0.8 * leap + 0.3 * h.level) * dim * live * s.hero_light)[:, None]
