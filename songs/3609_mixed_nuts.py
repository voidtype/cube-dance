"""The tin marked mixed nuts. A fat mustard can with a cream label and a red lid is handed from one side of the
crowd's face to the other: three shakes, hold it to an ear, pass it on. Something inside is pressing, so the lid
lifts, lime light leaks out of the gap, and the clap slaps it down again. The drop unscrews it: the lid goes
spinning off and striped cloth snakes on wire springs shoot up the posts, overshoot, squash up and boing. In the
second drop the last one out is ten times too long, and it keeps on coming, round the whole cube."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shake And Pop (Tommy Trash Remix)", "artist": "Green Velvet feat. Walter Phillips", "bpm": 130, "seconds": 295}
SWATCHES = {"mustard": "#e89a00", "label": "#ffe9b8", "lid": "#ff1410", "lime": "#7dff00", "purple": "#8a18ff",
            "dot": "#ffd0f0"}
# Corners 1 3 7 5 are the crowd's face: bottom left, top left, top right, bottom right
SHORT = ([1, 3, 7, 5], [5, 4, 6, 7], [5, 7, 3, 1], [1, 0, 2, 3])
LONG = [1, 3, 7, 5, 4, 6, 2, 0, 1, 5]


def lay(cube, corners):
    """How far along this path every light is, in edges. Far away if it isn't on it."""
    far = np.full(cube.n, 99.0, np.float32)
    for k, (a, b) in enumerate(zip(corners, corners[1:])):
        idx, along = cube.route(a, b)
        fresh = far[idx] > 98
        far[idx[fresh]] = k + along[fresh]
    return far


def setup(cube):
    at = Place(cube)
    cell = (np.floor(at.x * 6) * 7 + np.floor(at.y * 6) * 13).astype(int) % 64
    return {"hero": Hero("voice", 250, 1400), "score": Score(), "at": at,
            "front": np.clip((at.z - 0.1) / 0.5, 0, 1), "nut": cube.rng.random(64)[cell],
            "paths": [lay(cube, p) for p in SHORT], "long": lay(cube, LONG),
            "born": [99.0] * 4, "hit": 0.0, "clap": 0.0, "press": 0.0, "side": 1, "cx": 0.28, "spin": 0.0,
            "come": 0.0, "roll": 0.0, "odd": 0}


def snake(rgb, far, head, tail, coils, scroll, one, two, bright):
    """A striped body between tail and head. The coils spread out as it stretches."""
    on = (far < head) & (far > tail)
    idx = np.flatnonzero(on)
    if not len(idx):
        return
    d = far[idx]
    turn = (d - tail) / max(head - tail, 0.05) * coils - scroll
    part = turn % 1.0
    first = (np.floor(turn) % 2 == 0)[:, None]
    body = (part < 0.5) * bright
    rgb[idx] += np.where(first, one, two) * body[:, None]
    nose = np.clip(1.5 - (head - d) / 0.12, 0, 1)
    rgb[idx] += nose[:, None] * bright * 0.8


def render(f, rgb):
    m, c, g, a = f.state, f.colour, f.state["at"], f.audio
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m.update(born=[99.0] * 4, press=0.0, come=0.0)
    alive = min(1.0, 3 * f.energy)
    m["hit"] = 1.0 if ear.beat and s.drive > 0.3 else m["hit"] * np.exp(-beats / 0.35)
    clap = ear.snap and m["clap"] < 0.3
    m["clap"] = 1.0 if clap else m["clap"] * np.exp(-beats / 0.4)
    out = s.storm > 0.6 and s.drops > 0
    front = m["front"]
    hush = 0.30 + 0.70 * float(np.clip(s.togo / 8, 0, 1)) if s.togo < 8 else 1.0

    # --- the can -------------------------------------------------------------------
    n, part = ear.beats % 4, a.beat
    if ear.beat and n == 0:
        m["side"] = -m["side"]  # hand it on
    m["cx"] += (0.30 * m["side"] - m["cx"]) * (1 - np.exp(-beats / 0.25))
    shake = np.sin(4 * np.pi * part) * np.exp(-1.6 * part) * (n < 3) * s.drive
    m["press"] = 0.0 if clap else min(1.0, m["press"] + beats * (0.55 + 0.4 * h.level))
    if not out:
        x = g.x - m["cx"] - 0.24 * shake + 0.16 * shake * g.y
        y = g.y - 0.22 * abs(shake)
        wide = np.clip((0.86 - np.abs(x)) * 20, 0, 1) * front
        top = 0.62
        lift = 0.24 * m["press"] ** 2 + 0.05 * h.level
        tin = wide * (y < top) * (y > -1.3)
        label = np.abs(y + 0.15) < 0.24
        nuts = (m["nut"] + 0.5 * np.floor(2 * ear.beats + 2 * part) * 0.37 * s.drive) % 1.0 < 0.30
        body = 0.34 + 0.18 * s.drive + 0.42 * m["hit"]
        rgb += c["mustard"] * (tin * ~label * body * alive)[:, None]
        rgb += c["label"] * (tin * label * (0.30 + 0.45 * m["hit"]) * alive)[:, None]
        rgb += c["purple"] * (tin * nuts * label * 0.7 * abs(shake) * alive)[:, None]
        gap = wide * (y >= top) * (y < top + lift)
        rgb += c["lime"] * (gap * (0.6 + 0.6 * h.level) * alive)[:, None]
        lid = wide * (y >= top + lift) * (y < top + lift + 0.24)
        rgb += c["lid"] * (lid * (0.75 + 0.5 * m["clap"]) * alive)[:, None]
        # The slap rings along the roof and down the sides of the cube
        ring = (g.y > 0.8) * np.clip(1.5 - np.abs(1 - g.z - 3.2 * (1 - m["clap"])) / 0.3, 0, 1)
        rgb += c["lid"] * (ring * m["clap"] * s.drive * 0.9)[:, None]
        # and the kick bumps along the floor
        floor = (g.y < -0.8) * np.clip(1.5 - np.abs(1 - g.z - 2.6 * (1 - m["hit"])) / 0.3, 0, 1)
        rgb += c["mustard"] * (floor * m["hit"] * s.drive * 0.8)[:, None]
        rgb *= hush

    # --- it's open -----------------------------------------------------------------
    m["born"] = [t + beats for t in m["born"]]
    if s.drop:
        m["born"], m["come"] = [0.0, 0.0, 99.0, 99.0], 0.0
    if out:
        endless = s.drops >= 2 and s.scene % 2 == 0
        if ear.beat and s.since > 1:
            k = ear.beats % 4
            if s.scene % 4 == 3 and k == 0:
                m["born"] = [0.0] * 4
            elif s.scene % 4 != 3 and k in (0, 2):
                m["born"][k], m["born"][k + 1] = 0.0, 0.0
                m["odd"] += k == 0
        if endless:
            m["come"] += beats * 1.1
            m["roll"] += beats * 1.5
            stretch = 0.25 * m["hit"]
            # Coils bunch up on the kick, and the front of it is always the brightest
            far = m["long"] + stretch * np.sin(np.pi * m["long"])
            head = min(m["come"], 9.6)
            show = 0.45 + 0.35 * m["hit"]
            snake(rgb, far, head, -0.05, max(head * 2.0, 0.5), m["roll"], c["lime"] * 1.1, c["purple"], show)
            rgb *= (0.45 + 0.55 * front)[:, None]
        pairs = ((c["lime"], c["purple"]), (c["purple"], c["dot"]), (c["purple"], c["lime"]), (c["lime"], c["lid"]))
        for k, t in enumerate(m["born"]):
            if t > 5 or endless and k % 2 == 0:
                continue
            size = 2.45 if k % 2 == 0 else 1.4
            head = size * (1 - np.exp(-1.3 * t) * np.cos(4.2 * t)) + 0.10 * m["hit"]
            tail = -0.05 + size * float(np.clip((t - 2.6) / 1.4, 0, 1)) ** 2
            if head - tail < 0.05:
                continue
            one, two = pairs[(k + m["odd"]) % 4]
            snake(rgb, m["paths"][k], head, tail, 7, 0.0, one, two, 0.95 if k % 2 == 0 else 0.6)
        # The empty can thumps at the bottom, and its lid goes spinning across the crowd's face
        rgb += c["mustard"] * (front * (g.y < -0.80 + 0.35 * m["hit"]) * (0.18 + 0.75 * m["hit"]))[:, None]
        m["spin"] += beats * (0.35 + 0.5 * m["clap"])
        co, si = np.cos(np.pi * m["spin"]), np.sin(np.pi * m["spin"])
        line = np.abs(g.x * si + g.y * co - 0.25 * np.sin(1.1 * m["spin"]))
        disc = (line < 0.13 + 0.10 * m["clap"]) * front
        rgb *= (1 - 0.9 * disc)[:, None]
        rgb += c["lid"] * (disc * (0.8 + 0.5 * m["clap"]))[:, None]
    rgb *= s.light
