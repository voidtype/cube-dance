"""Winning over a stray cat. A warm apricot hand lies open in the bottom left corner of the front, its fingers
reaching a little way along the truss. Two mint-green eyes watch from the far top corner. They slip a step nearer
on each snare, over the top and down the post, stop, look away as if that wasn't it at all, and bolt when the bass
growls. For the last beat before each drop there is nothing
but the eyes. Then it pounces: the whole striped back goes right round the front. The first touch: a long smoky-violet back with tabby stripes arches up out of the hand and rolls
round the frame, bulging into its depth at every corner, stroked from head to tail and shivering with the purr.
Later the whole front is the cat's face, ears in the top corners and an eye as tall as a post on each side."""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Come Close", "artist": "BAKEY", "bpm": 136.0, "seconds": 219}
SWATCHES = {"hand": "#ff7a2a", "eye": "#3dffa6", "fur": "#6c2cff", "smoke": "#2a1470", "cream": "#ffdcb0"}
HAND, AWAY = 0.09, 0.60  # how near the hand it dares to sit, and where it watches from


def path(q):
    """A point on the front, q of the way round from the hand: up the left post, over the top, down the right."""
    q = q % 1.0 * 4
    side, a = int(q), (q - int(q)) * 2.3 - 1.15
    return ((-1.15, a), (a, 1.15), (1.15, -a), (-a, -1.15))[side]


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    out = np.maximum(np.abs(x), np.abs(y))
    a, b = x / out, y / out
    q = np.select([a <= -0.9999, b >= 0.9999, a >= 0.9999], [(b + 1) / 8, 0.25 + (a + 1) / 8, 0.5 + (1 - b) / 8],
                  0.75 + (1 - a) / 8).astype(np.float32)
    at = Place(cube)
    # fingers: each strip by the hand is one, with its own length
    reach = np.maximum.reduce([x + 1.0, y + 1.0, 1.0 - z])
    long = np.array([0.55, 0.85, 0.70, 0.95, 0.62, 0.80, 0.40])[at.run % 7].astype(np.float32)
    palm = np.flatnonzero((np.abs(np.stack((x + 1.15, y + 1.15, z - 1.15))) < 0.21).all(axis=0))
    near = np.flatnonzero((reach < 1.3) & ((x < -0.9).astype(int) + (y < -0.9) + (z > 0.9) >= 2))
    front = np.flatnonzero(z > 0.95)
    deep = np.flatnonzero((z <= 0.95) & (z > -0.95))
    ears = np.clip(1.5 - np.abs(np.abs(x[front]) - 1.15) / 0.2, 0, 1) * (y[front] > 0.62)
    ears = np.maximum(ears, (y[front] > 0.95) * (np.abs(x[front]) > 0.55))
    return {"hero": Hero("bass", 50, 260), "score": Score(), "x": x[front], "y": y[front], "q": q[front],
            "front": front, "deep": deep, "corner": (np.round(q[deep] * 4) % 4 / 4).astype(np.float32),
            "depth": 0.95 - z[deep], "near": near, "reach": reach[near], "long": long[near], "palm": palm,
            "ears": ears.astype(np.float32), "gone": 0.0, "eye": AWAY, "goal": AWAY, "still": 9.0, "blink": 5.0, "look": 9.0,
            "head": 0.1, "to": 0.1, "arch": 0.0, "bolt": 99.0, "flick": 0.0, "stroke": 0.0, "play": 0.0, "wide": 0.0,
            "met": 99.0, "times": 0}


def eyes(st, q, open_, size=1.0, turn=0.0):
    """Two upright eyes side by side, wherever they are on the frame. turn hides one of them."""
    ex, ey = path(q)
    post = abs(ex) > 1.14
    apart, wide = (0.155, 0.12) if post else (0.27, 0.19 * size)
    dy = (st["y"] - ey) / max(0.015, 0.20 * size * open_)
    left, right = (st["x"] - ex + apart) / wide, (st["x"] - ex - apart) / wide
    one = np.clip((1 - left * left - dy * dy) * 4, 0, 1)
    two = np.clip((1 - right * right - dy * dy) * 4, 0, 1)
    return np.maximum(one, two * (1 - turn))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st.update(eye=AWAY, goal=AWAY, play=0.0, head=0.1, to=0.1, bolt=99.0)

    def ease(name, to, over):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / over))

    st["blink"] += beats
    if st["blink"] > 7.3:
        st["blink"] = 0.0
    shut = np.clip(1 - abs(st["blink"] - 0.2) / 0.2, 0, 1)
    # Its choruses open on almost nothing, so take the deck's word for them. Without a deck, listen.
    song = f.track if f.track and f.track.phrase else None
    chorus = bool(song and song.phrase.kind == "chorus" and f.energy > 0.05)
    friends = chorus or s.storm > 0.5 or s.drops > 0 and s.drive > 0.6
    st["met"] += beats
    if friends and st["play"] < 0.3 or s.drop and st["met"] > 20:
        st["times"] += 1
        st.update(met=0.0, play=1.0, head=0.12, to=0.12, stroke=0.0, arch=1.3)
    ease("play", float(friends), 0.05 if friends else 1.0)
    play = st["play"]
    lit, lit_hero = (1.0, 1.0) if st["met"] < 16 else (s.light, s.hero_light)
    F = st["front"]
    light = np.zeros((len(F), 3), np.float32)

    # --- the stray: a step nearer on each snare, then it looks away ---
    st["still"] += beats
    st["bolt"] += beats
    st["look"] += beats
    if friends:
        st.update(goal=AWAY, eye=AWAY, bolt=99.0)
    else:
        if ear.snap and st["still"] > 0.9 and st["bolt"] > 3 and way:
            st["goal"] = max(HAND, st["goal"] - 0.045)
            st["still"] = 0.0
        growl = h.note and h.pitch > 0.35 and h.level > 0.75
        if st["bolt"] > 14 and st["goal"] < 0.42 and s.togo > 10 and (growl or st["goal"] <= HAND and st["still"] > 6):
            st["goal"], st["bolt"] = min(AWAY, st["goal"] + 0.30), 0.0
        if s.togo < 10:  # it has made up its mind
            st["goal"] = min(st["goal"], HAND + 0.05 * s.togo)
        if st["still"] > 1.2 and st["look"] > 6:
            st["look"] = 0.0
        ease("eye", st["goal"], 0.12)
    if play < 0.98:
        away = float(0.3 < st["look"] < 1.7)
        startled = st["bolt"] < 2
        q = st["eye"]
        # the shape behind the eyes, more guessed than seen, its tail flicking
        ease("flick", ear.air, 0.3)
        behind = st["q"] - q
        tail = min(0.46 + 0.04 * np.sin(f.t / s.span * 0.8), 0.98 - q)  # it stops short of the hand
        body = (behind > 0.035) & (behind < tail)
        stripe = np.sin(behind * 100) > -0.65
        fade = 1 - np.clip(behind / 0.5, 0, 1)
        breath = 0.72 + 0.16 * st["flick"] + 0.12 * ear.thump
        light += np.outer(body * stripe * (0.60 + 0.40 * fade), c["fur"]) * ((1 - play) * breath * lit)
        # its flanks run back into the cube at the corners it's lying round
        at = st["corner"] - q
        flank = (at > 0.0) & (at < tail) & (st["depth"] < 1.1) & (np.sin(st["depth"] * 10) > -0.65)
        rgb[st["deep"]] += np.outer(flank * 0.55, c["fur"]) * ((1 - play) * breath * lit * alive)
        look = eyes(st, q, (1 - shut) * (1.0 if startled else 0.8), 1.35 if startled else 1.0, away)
        light *= 1 - look[:, None]
        light += np.outer(look, c["eye"]) * ((1 - play) * lit_hero)

    # --- friends ---
    act = 0
    if play > 0.02:
        order = (0, 1, 2, 1) if st["times"] % 2 else (1, 0, 2, 0)
        act = order[int(st["met"] // 32) % 4]
        pounce = st["met"] < 12
        if pounce:
            act = 0
            st["to"] += way * beats * 0.05
        if ear.beat:
            st["to"] += way * 0.055
        st["to"] += way * beats * 0.012
        ease("head", st["to"], 0.22)
        st["stroke"] = (st["stroke"] + beats / 4) % 1.0
        ease("arch", 0.35 + 0.95 * h.level * (0.5 + h.pitch), 0.12)
        purr = 0.0035 * h.level * np.sin(f.t / s.span * 2 * np.pi * 6)
    if play > 0.02 and act != 1:
        cats = 1 if act == 0 else 2
        size = 0.96 if pounce else 0.50 if cats == 1 else 0.27
        D, deep = st["deep"], np.zeros(len(st["deep"]), np.float32)
        touch = np.zeros(len(D), np.float32)
        for k in range(cats):
            head = st["head"] + k / 2
            back = (head - st["q"]) % 1.0  # 0 at its nose, growing towards the tail
            on = back < size
            stripe = np.sin((back + purr) * 100) > -0.65
            thick = np.sin(np.pi * np.clip(back / size, 0, 1))
            light += np.outer(on * np.where(stripe, 1.15 if pounce else 0.6 + 0.4 * thick, 0.05), c["fur"]) * play * lit
            hand = 0.06 + st["stroke"] * (size - 0.06)
            palm = on * np.clip(1.6 - np.abs(back - hand) / 0.03, 0, 1)
            light *= 1 - 0.9 * palm[:, None]
            light += np.outer(palm, c["hand"]) * play * lit_hero
            # the arch: at a corner of the cube the back bulges down the bar behind it
            there = (head - st["corner"]) % 1.0
            bulge = np.where(there < size, np.sin(np.pi * np.clip(there / size, 0, 1)), 0) * st["arch"] * 1.7
            if pounce:
                bulge = np.where(there < size, 1.9, 0.0)
            fur = (st["depth"] < bulge) * np.where(np.sin((st["depth"] + purr * 8) * 10) > -0.65, 1.0, 0.08)
            deep = np.maximum(deep, fur)
            touch = np.maximum(touch, (st["depth"] < bulge) * (np.abs(there - hand) < 0.03))
            look = eyes(st, head - 0.03, (1 - shut) * 0.65)
            light *= 1 - look[:, None]
            light += np.outer(look, c["eye"]) * play * lit_hero
        rgb[D] += (np.outer(deep * (1 - touch) * 0.8, c["fur"]) + np.outer(touch, c["hand"])) * (play * alive * lit)
    elif play > 0.02:  # nose to nose
        ease("wide", h.level, 0.10)
        x, y = st["x"], st["y"]
        squint = (1 - shut) * (0.78 + 0.22 * ear.thump)
        side = (np.abs(x) - 1.15) / (0.10 + 0.13 * np.clip(1 - np.square(y / 0.8), 0, 1))
        iris = np.clip((1 - np.square((y - 0.02) / (0.80 * squint + 0.02)) - 0.2 * side * side) * 6, 0, 1) * (np.abs(x) > 0.95)
        pupil = np.abs(y - 0.02 - 0.10 * np.sin(f.t / s.span * np.pi / 4)) < 0.05 + 0.24 * st["wide"]
        light += np.outer(iris * (1 - pupil), c["eye"]) * play * lit_hero
        light += np.outer(iris * pupil, c["fur"]) * 0.35 * play * lit
        prick = 0.55 + 0.45 * ear.crack
        stripe = np.sin((np.abs(x) + purr * 8) * 26) > -0.4
        light += np.outer(st["ears"] * np.where(stripe, 1, 0.2) * prick, c["fur"]) * play * lit
        # a finger under the chin, left and right along the bottom
        at = 0.95 * np.sin(f.t / s.span * np.pi / 4)
        light += np.outer((y < -0.95) * np.clip(1.5 - np.abs(x - at) / 0.16, 0, 1), c["hand"]) * play * lit
        D = st["deep"]
        lean = st["depth"] < 0.25 + 0.9 * st["arch"] * (0.5 + 0.5 * h.level)
        top = (st["corner"] == 0.25) | (st["corner"] == 0.5)
        stripe = np.sin((st["depth"] + purr * 8) * 10) > -0.65
        rgb[D] += np.outer(lean * top * stripe * 0.6, c["fur"]) * (play * alive * lit)
    frozen = s.togo < 1.1 and s.since > 20  # the last beat before a drop: only the eyes, wide open
    if frozen:
        where = st["head"] - 0.03 if play > 0.5 else st["eye"]
        light = np.outer(eyes(st, where, 1.0, 1.4), c["eye"])
        rgb[:] = 0
    rgb[F] += light * alive

    # --- the hand: open, fingers beckoning ---
    warm = 0.0 if frozen else (1 - 0.75 * play) * lit * alive
    near = np.clip(1.2 - st["eye"] / 0.6, 0.35, 1.0)
    curl = 0.55 + 0.25 * near + 0.18 * np.sin(f.t / s.span * np.pi / 4 + st["long"] * 9)
    finger = np.clip((st["long"] * curl - st["reach"]) / 0.02 + 0.5, 0, 1) * (st["reach"] > 0)
    rgb[st["near"]] += np.outer(finger * (0.45 + 0.4 * near), c["hand"]) * warm
    rgb[st["palm"]] += c["hand"] * (0.4 + 0.35 * near) * warm + c["cream"] * (0.25 * near * warm)
