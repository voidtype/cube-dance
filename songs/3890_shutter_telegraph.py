"""Shutter telegraph. Each side of the frame is a black signal board with six flaps hung in front of a
lemon sky, and only the brick-red hinges show while they are shut. Every shouted syllable claps one more
flap open on the front board, spelling a letter, and the next hill copies it a beat later, then the next.
In a lull the wind tilts the flaps and thin slits of sky breathe. At the drop every hill shouts at once in
different letters, slamming on the half-time beat, with one stubborn flap that always answers late.
The second drop signals in negative: a brick sky, lemon hinges and the letters turned over.
"""
from collections import deque

import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "AYO (Foreign Concept Remix)", "artist": "Sam Binga, Redders", "bpm": 170, "seconds": 260}
SWATCHES = {"lemon": "#ffe53a", "pale": "#fff6a8", "brick": "#ff3a12", "hinge": "#7a1606"}

# Flaps:  0 1   top      One letter is the set of flaps standing open.
#         2 3   middle
#         4 5   bottom
LETTERS = np.array([[1, 0, 0, 1, 1, 0], [0, 1, 1, 0, 0, 1], [1, 1, 0, 0, 1, 0], [0, 0, 1, 1, 0, 1],
                    [1, 0, 1, 0, 0, 1], [0, 1, 0, 1, 1, 0], [1, 1, 0, 0, 0, 1], [0, 1, 1, 0, 1, 0]], np.float32)
SPELL = ((0, 3, 4), (5, 2, 1), (3, 0, 5), (2, 1, 4))  # the order a letter's flaps open in
STUBBORN = 5
# The hills behind are further off: only some of their flaps can be read from here
SEEN = np.array([[1, 1, 1, 1, 1, 1], [1, 0, 1, 1, 0, 1], [0, 1, 1, 0, 0, 1], [0, 1, 1, 1, 1, 0]], np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T / 1.3
    front, back = z > 0.73, z < -0.73
    board = np.where(front, 0, np.where(back, 2, np.where(x > 0, 1, 3)))
    u = np.where(front | back, x, z)
    row = np.clip(((1 - y) * 1.5).astype(int), 0, 2)
    flap = row * 2 + (u > 0)
    # How far a light is from its flap's hinge: up and down on a post, sideways on a rail
    tall = np.abs(u) > 0.73
    away = np.where(tall, np.abs(y - (1 - (row + 0.5) / 1.5)) * 1.5 * 2, np.abs(np.abs(u) - 0.5) * 2)
    away = np.clip(away, 0, 1.0).astype(np.float32)
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "cell": board * 6 + flap,
            "away": away, "hinge": np.clip((0.13 - away) / 0.03, 0, 1).astype(np.float32) * np.where(board == 0, 1, 0.35).astype(np.float32),
            "seam": np.clip((0.97 - away) / 0.02, 0, 1).astype(np.float32),
            "far": np.array([1.0, 0.75, 0.7, 0.75], np.float32)[board],
            "goal": np.zeros((4, 6), np.float32), "tilt": np.zeros((4, 6), np.float32),
            "bang": np.zeros((4, 6), np.float32), "word": np.zeros(6, np.float32), "past": deque(maxlen=900),
            "clock": 0.0, "letter": 0, "typed": 0, "began": -9.0, "spoke": -9.0, "beat": 0, "late": 0.0}


def battle(st, s, n):
    """What the four boards say on half-time step n of the storm."""
    g, act = st["goal"], (s.scene + s.drops - 1) % 4
    if act == 0:  # everybody shouts a different letter
        for b in range(3):
            g[b] = LETTERS[(n * 3 + b * 5 + s.scene) % 8]
    elif act == 1:  # columns: half the board swings against the other
        for b in range(3):
            g[b] = np.tile([(n + b) % 2, (n + b + 1) % 2], 3)
            g[b, 2 + (n // 2) % 2] = (n + b) % 2
    elif act == 2:  # one row falls down the board and piles up on the ground
        for b in range(3):
            g[b] = 0
            r = (n + b) % 4
            g[b, 2 * min(r, 2):2 * min(r, 2) + 2] = 1
            g[b, 4 - 4 * (r == 3)] = 1
    else:  # a flat checkerboard turning over
        for b in range(3):
            g[b] = [0, 1, 1, 0, 0, 1] if (n + b) % 2 else [1, 0, 0, 1, 1, 0]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        st["past"].clear()
        st["goal"][:] = st["word"][:] = st["bang"][:] = 0
        st.update(typed=0, began=-9.0, spoke=-9.0, clock=0.0)
    beats = f.dt / s.span
    st["clock"] += beats
    now, goal = st["clock"], st["goal"]
    storm = s.storm > 0.6
    before = goal.copy()

    # The front board spells the shout, a flap for each syllable
    if h.note and now - st["spoke"] > 0.4:
        if st["typed"] >= 3 or now - st["began"] > 4:
            st["letter"], st["typed"], st["began"] = st["letter"] + 1, 0, now
            st["word"][:] = 0
        st["word"][SPELL[st["letter"] % 4][st["typed"]]] = 1
        st["typed"] += 1
        st["spoke"] = now
    if now - st["spoke"] > 2.2:
        st["word"][:] = 0
        st["typed"] = 3
    st["past"].append((now, st["word"].copy()))

    if s.drop:
        goal[:3] = 1
        goal[3] = 0
        st["beat"] = 0
    elif storm:
        if s.ear.beat:
            st["beat"] += 1
            if st["beat"] % 2 == 0:
                battle(st, s, st["beat"] // 2)
                # The hill on the left is always a step behind the front
                goal[3] = before[0]
            stubborn = st["beat"] % 8
            goal[0, STUBBORN] = 1.0 if stubborn in (7, 0) else 0.0
    else:
        goal[0] = st["word"]
        hop = 0
        want = [now - 1, now - 2, now - 3]
        for t, word in reversed(st["past"]):  # the other hills read it one beat after another
            while hop < 3 and t <= want[hop]:
                goal[hop + 1] = word
                hop += 1
            if hop == 3:
                break

    goal *= SEEN
    st["bang"] = np.maximum(st["bang"] * np.exp(-beats / 0.5), np.abs(goal - before))
    # In a lull the wind gets under the flaps
    lull = (1 - s.storm) * min(1.0, 2.5 * f.energy)
    wind = np.sin(now * 0.39 + np.arange(24).reshape(4, 6) * 1.7) * 0.5 + 0.5
    ajar = lull * (0.2 + 0.42 * wind)
    to = np.maximum(goal * np.pi / 2, ajar)
    st["tilt"] += (to - st["tilt"]) * (1 - np.exp(-f.dt / np.where(to > st["tilt"], 0.028, 0.05)))

    cell, away = st["cell"], st["away"]
    tilt, bang = st["tilt"].ravel()[cell], st["bang"].ravel()[cell]
    gap = np.clip((away - np.cos(tilt)) / 0.035, 0, 1)  # the sky you see past the turning flap
    sky = gap * np.clip((away - 0.16) / 0.03, 0, 1) * st["seam"] * st["far"]
    wide = np.clip(tilt / 1.4, 0, 1)
    sky *= 0.34 + 0.5 * wide + 0.16 * bang
    if not storm:
        sky *= 0.55 + 0.25 * h.shine

    negative = storm and s.drops % 2 == 0 and s.drops > 0
    main, other = (c["brick"], c["lemon"]) if negative else (c["lemon"], c["brick"])
    tint = np.empty((24, 3), np.float32)
    tint[:] = main
    tint[18:] = other  # the board that answers back
    if storm:
        tint[STUBBORN] = other
    clap = np.clip(st["bang"].ravel() - 0.5, 0, 0.5)[:, None] * goal.ravel()[:, None]
    tint += (c["pale"] - tint) * clap * (0.4 if negative else 1.2)
    rgb += sky[:, None] * tint[cell]

    # Hinges: always there, hot when the flap slams
    hinge = st["hinge"] * st["far"] * min(1.0, 0.25 + 3 * f.energy)
    glow = 0.32 + 0.18 * s.ear.thump + 0.6 * bang
    rgb += (hinge * glow)[:, None] * (c["lemon"] if negative else c["brick"])
    rgb *= max(s.light, 0.0) if storm else 0.25 * s.hero_light + 0.75 * s.light
    np.clip(rgb, 0, 1, out=rgb)
