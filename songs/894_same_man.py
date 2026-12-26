"""A police line-up of one man, four times over.

The same man stands on every post: pale head, hot orange coat, dark red legs, with cold blue height
marks behind him. One man makes a move (a jump, a duck, a stretch, a nod) and the others copy it, each
a moment later, the front two first. The snare is the police camera, a white flash along the top of
the front. In a breakdown only one man is left under the light, and the lamp swings to the
next suspect. The drop shuffles them: all four slide to the next post on every beat, heads along the
top rail and feet along the bottom, so fast that he seems to stand everywhere. Later he splits into
twins who swap places across the front, and the last drop deals them both ways at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Same Man - Radio Edit", "artist": "Franky Rizardo", "bpm": 125.0, "seconds": 161}
SWATCHES = {"face": "#ffd9a0", "coat": "#ff6a08", "legs": "#a81402", "marks": "#1f6dff", "flash": "#e8f4ff",
            "lamp": "#ffb861"}
ORDER = (3, 0, 2, 1)  # front left, front right, back left, back right as places in the copying line


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz.T / 1.3).astype(np.float32)
    # Along the square seen from above, every side equally long
    big = np.maximum(np.abs(x), np.abs(z))
    side = np.where(z >= np.abs(x), x / big, np.where(x > np.abs(z), 2 - z / big,
                    np.where(-z >= np.abs(x), 4 - x / big, 6 + z / big))) / 8 % 1.0
    ruler = np.clip(1.5 - np.abs((y * 5 + 0.5) % 1.0 - 0.5) / 0.10, 0, 1)   # on the posts
    across = np.clip(1.5 - np.abs((x * 6 + 0.5) % 1.0 - 0.5) / 0.10, 0, 1)  # on the rails
    upright = (np.abs(x) > 0.72) & (np.abs(z) > 0.72)
    return {"hero": Hero("voice", 300, 1400), "score": Score(), "at": g, "x": x, "y": y, "z": z,
            "side": side.astype(np.float32), "up": ((y + 1) / 2).astype(np.float32),
            "front": np.clip((z - 0.72) * 20, 0, 1).astype(np.float32),
            "upright": upright.astype(np.float32),
            "marks": (np.where(upright, ruler, across * (z > 0.72))).astype(np.float32),
            "slot": 0, "turn": 1, "slide": 9.0, "act": 0, "since": 9.0, "stamp": 0.0, "face": np.zeros(4),
            "speaker": 0, "lamp": 0.0, "camera": 0.0, "party": 0.0, "count": 0}


def move(kind, t):
    """How far a man is off the ground and how tall he is, t beats into a move."""
    if t < 0 or t > 1.6:
        return 0.0, 1.0
    arc = np.sin(np.pi * t / 1.6)
    return ((0.24 * arc, 1.0), (0.0, 1 - 0.42 * arc), (0.0, 1 + 0.22 * arc), (0.07 * np.sin(4 * np.pi * t / 1.6) ** 2, 1.0))[kind]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, span = s.ear, s.span
    beats = dt / span
    if f.discontinuity:
        st.update(slide=9.0, since=9.0, party=0.0)
        st["face"][:] = 0
    alive = min(1.0, 3 * f.energy)
    power = s.since < 20 or s.drive > 0.45 and s.opened > 0
    party = s.storm if power else 0.0
    st["party"] += (party - st["party"]) * (1 - np.exp(-beats / (0.1 if party > st["party"] else 1.5)))
    party = st["party"]
    scene = (s.scene + s.drops - 1) % 3 if party > 0.45 and s.drops else 3
    if s.drop:
        st["slide"], st["count"] = 0.0, 0
    if ear.beat:
        st["count"] += 1
        st["stamp"] = 1.0
        if scene == 0 or scene == 2:
            st["slot"] = (st["slot"] + st["turn"]) % 4
            st["slide"] = 0.0
            if st["count"] % 8 == 0:
                st["turn"] = -st["turn"]
        elif scene == 1:
            st["slot"], st["slide"] = (st["slot"] + 2) % 4, 0.0
        if st["count"] % (2 if s.drive > 0.5 else 4) == 0:
            st["act"], st["since"] = (st["act"] + 1) % 4, 0.0
    st["slide"] += beats
    st["since"] += beats
    st["stamp"] *= np.exp(-beats / 0.45)
    st["camera"] = 1.0 if ear.snap and s.drive > 0.4 and st["camera"] < 0.25 else st["camera"] * np.exp(-beats / 0.4)
    st["lamp"] += beats / 8
    stamp = st["stamp"] * s.drive

    side, up, x, front, upright = st["side"], st["up"], st["x"], st["front"], st["upright"]
    head, coat, legs = (np.zeros(len(side), np.float32) for _ in range(3))
    if h.note:
        st["speaker"] = (st["speaker"] + 1) % 4
        st["face"][st["speaker"]] = 1.0
    st["face"] *= np.exp(-beats / 0.6)

    # How far through this beat's step they are: quick, then they stand
    go = np.clip(st["slide"] / 0.55, 0, 1)
    go = 1 - (1 - go) ** 3
    crowd = [(k, 0.125 + 0.25 * k, 1.0) for k in range(4)]  # front right first, then round the cube
    if scene == 0:
        crowd = [(k, 0.125 + 0.25 * (k + st["slot"] - st["turn"] * (1 - go)), 1.0) for k in range(4)]
    elif scene == 2:  # both ways at once, so they pass through each other
        crowd = [(k, 0.125 + 0.25 * (k + (st["slot"] - st["turn"] * (1 - go)) * (1 if k % 2 else -1)), 1.0) for k in range(4)]
    lone = 1.0 - float(np.clip((s.drive - 0.2) / 0.3, 0, 1)) if s.since > 4 else 0.0
    calm_pick = int(st["lamp"]) % 2
    for k, at, light in crowd:
        lift, tall = move(st["act"], st["since"] - 0.25 * ORDER[k])
        wide = 0.046
        if scene == 1:  # twins: the front two trade posts across the front, and the back two behind them
            at = (0.125 + 0.75 * (k % 2) if k < 2 else 0.375 + 0.25 * (k % 2))
            out = np.sin(np.pi * np.clip(st["slide"] / 0.8, 0, 1))
            wide, lift = 0.052 + 0.075 * out, 0.10 * out
            tall = 1.0
        if lone > 0:  # the lamp picks out one of the front two; the rest stand in the dark
            chosen = (k == 0 and calm_pick == 0) or (k == 3 and calm_pick == 1)
            light *= 1 - lone * (0.0 if chosen else 0.93)
        if light < 0.02:
            continue
        gap = np.abs((side - at + 0.5) % 1.0 - 0.5)
        here = np.clip((wide - gap) * 60, 0, 1) * light
        v = (up - lift) / (tall * 0.92)
        who = here * (0.72 + 0.28 * stamp)
        nod = 0.55 + 0.65 * st["face"][k] + 0.25 * h.level
        top = np.clip((v - 0.80) * 40, 0, 1) * np.clip((1.09 - v) * 40, 0, 1)
        body = np.clip((v - 0.40) * 40, 0, 1) * np.clip((0.74 - v) * 40, 0, 1)
        foot = np.clip((v + 0.06) * 40, 0, 1) * np.clip((0.35 - v) * 40, 0, 1)
        np.maximum(head, top * here * nod, out=head)
        np.maximum(coat, body * who, out=coat)
        np.maximum(legs, foot * who, out=legs)

    # He leaves a smear along the rails and the posts while he's being dealt
    if scene in (0, 2):
        rush = np.exp(-st["slide"] / 0.35)
        streak = (1 - upright) * (0.08 + 0.92 * front) * rush * np.clip(1.6 - np.abs((side * 4 - st["turn"] * st["slide"] * 1.4) % 1.0 - 0.5) * 9, 0, 1)
        head = np.maximum(head, streak * (up > 0.5) * 0.9 * party)
        legs = np.maximum(legs, streak * (up < 0.5) * party)
    elif scene == 1:
        inward = np.clip((np.sin(np.pi * np.clip(st["slide"] / 0.9, 0, 1)) - np.abs(x)) * 12, 0, 1) * (1 - upright)
        coat = np.maximum(coat, inward * front * (up > 0.5) * party)
        legs = np.maximum(legs, inward * front * (up < 0.5) * party)

    man = np.maximum(np.maximum(head, coat), legs)
    room = np.clip(1 - 3 * man, 0, 1)
    marks = st["marks"] * room * (0.10 + 0.62 * front) * (0.55 + 0.45 * ear.air) * (1 - 0.45 * party)
    # The bass is his shadow, spreading over the floor from the feet
    reach = np.abs(np.abs(x) - 1)
    floor = (up < 0.12) * np.clip((0.10 + 0.70 * ear.rumble - reach) * 9, 0, 1) * room * s.drive * (0.12 + 0.88 * front)
    # The camera: along the top of the front, out from the middle
    camera = front * (up > 0.86) * np.clip((1.35 - st["camera"] - np.abs(x) * 0.6) * 9, 0, 1) * st["camera"] * room
    # The lamp over a breakdown, swinging across the top of the front
    swing = 0.8 * np.sin(np.pi * st["lamp"] * 2)
    bulb = front * (up > 0.86) * np.clip(1.5 - np.abs(x - swing) / 0.18, 0, 1) * lone
    pool = front * (up < 0.12) * np.clip(1.5 - np.abs(x - swing) / 0.45, 0, 1) * lone * 0.5

    tones = np.stack((c["coat"], c["legs"], c["marks"], c["legs"] * 0.6, c["flash"], c["lamp"]))
    amounts = np.stack((coat * 1.05, legs * 1.05, marks, floor, camera * 0.9, bulb + pool), 1).astype(np.float32)
    rgb += (amounts @ tones) * alive
    rgb *= s.light
    rgb += c["face"] * (head * alive * s.hero_light)[:, None]
