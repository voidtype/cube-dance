"""Hey, ho: four enormous arms in varsity sleeves, one up each post, waving over the crowd. The feet stay planted at
the bottom. In the verses only one front arm is up at a time, one shouts and the other waits at half height. Before a
chorus they all sink to the floor, and on it all four are thrown up in one beat with a white hit. Then thick white
hands drag green sleeves the whole length of the top rail, passing each other, while gold stamps the whole floor edge.
Each chorus goes its own way after that: the sides answer each other, a wave runs round the ring, and in the last ones
the sleeves are gold with green stripes."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hip Hop Hooray", "artist": "Naughty By Nature", "bpm": 99.37, "seconds": 267}
SWATCHES = {"green": "#00b838", "gold": "#ffae00", "white": "#fff6e4"}
# arms: 0 front left, 1 front right, 2 back right, 3 back left
INWARD = np.array([1.0, -1.0, 1.0, -1.0])  # which way round the ring each one reaches over the crowd
LEFT = np.array([1.0, 0.0, 0.0, 1.0])
DIM = np.array([1.0, 1.0, 0.45, 0.45], np.float32)


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    # once round the walls, 8 long: front left post 0, front right 2, back right 4, back left 6
    wall = np.abs(z) >= np.abs(x)
    ring = np.where(wall & (z > 0), x + 1, np.where(wall, 5 - x, np.where(x > 0, 3 - z, 7 + z)))
    arm = np.stack([(ring - 2 * i + 4) % 8 - 4 for i in range(4)], 1).astype(np.float32)  # how far round from each post
    column = (np.abs(x) > 0.62) & (np.abs(z) > 0.62)
    post = column & (np.abs(y) <= 0.78)
    top, low = (y > 0.62) & ~post, (y < -0.62) & ~post
    return {"hero": Hero("voice", 250, 1500), "score": Score(), "post": np.flatnonzero(post),
            "top": np.flatnonzero(top), "low": np.flatnonzero(low), "arm": arm,
            "whose": np.abs(arm).argmin(axis=1), "foot": np.abs(arm).min(axis=1),
            "high": ((y + 1) / 2).astype(np.float32), "front": np.where(z > 0.6, 1.0, 0.3).astype(np.float32),
            "floor": np.where(z > 0.6, 1.0, np.where(z < -0.6, 0.08, 0.35)).astype(np.float32),
            "clock": 0.0, "kick": 0.0, "clap": 0.0, "shout": 0.0, "up": np.ones(4), "at": np.zeros(4),
            "stamp": 9.0, "hit": 0.0}


def swing(clock):
    """-1 to 1 and back, one way a step: a quick throw, then a hold."""
    step = np.floor(clock)
    go = np.minimum(1.0, (clock - step) * 1.4)
    go = go * go * (3 - 2 * go)
    return (2 * go - 1) * np.where(step % 2 == 0, 1, -1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, high = s.ear, st["high"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["up"][:], st["at"][:], st["stamp"], st["hit"] = 1.0, 0.0, 9.0, 0.0
    alive = min(1.0, 3 * f.energy)
    drive = float(s.drive)
    # a clock that steps on the beat it hears
    st["clock"] = (st["clock"] + beats) % 4096
    if ear.beat:
        st["clock"] += 0.5 * ((round(st["clock"]) - st["clock"]))
    if s.drop:
        st["clock"], st["hit"] = 0.0, 1.0
    clock = st["clock"]
    party = s.storm > 0.6
    st["kick"] = 1.0 if ear.kick else float(st["kick"] * np.exp(-beats / 0.35))
    st["clap"] = 1.0 if ear.snap else float(st["clap"] * np.exp(-beats / 0.35))
    st["shout"] = 1.0 if h.note else float(st["shout"] * np.exp(-beats / 0.4))
    st["stamp"] = 0.0 if ear.kick else st["stamp"] + beats
    st["hit"] *= float(np.exp(-beats / 0.5))
    kick, clap, shout = st["kick"] * drive, st["clap"] * drive, st["shout"]

    # Where each arm is: how high, and how far along the rail its hand has gone
    if party:
        look = 0 if s.since < 32 else (s.drops + s.scene) % 4
        if look == 0 or look == 3:  # hands over the whole rail, passing each other
            up = np.ones(4)
            at = INWARD * (1.0 + 0.92 * swing(clock / 2 + (0.0 if look == 0 else np.array([0, 0, 1, 1]))))
        elif look == 1:  # hey from the left, ho from the right
            left = float(np.clip(0.5 + swing(clock / 4) * 0.8, 0, 1))
            turn = LEFT * left + (1 - LEFT) * (1 - left)
            up = 0.42 + 0.6 * turn
            at = INWARD * (0.25 + 1.2 * turn)
        else:  # a wave round the ring, one post a beat
            lead = (clock - np.array([3.0, 0.0, 1.0, 2.0])) % 4
            turn = np.clip(1.25 - np.minimum(lead, 4 - lead) * 0.8, 0, 1)
            up = 0.38 + 0.64 * turn
            at = np.full(4, 0.9) * turn
    else:  # one arm up, the other one waiting
        one = int(clock // 4) % 2 if s.scene % 2 else int(clock // 8) % 2
        turn = np.array([one == 0, one == 1, one == 0, one == 1], float)
        up = turn + (1 - turn) * (0.40 + 0.08 * kick)
        at = INWARD * (0.35 + 0.35 * swing(clock)) * turn
    if s.togo < 10:  # they sink before a chorus
        up = np.minimum(up, np.clip((s.togo - 1) / 9, 0.12, 1))
    st["up"] += (up - st["up"]) * (1 - np.exp(-beats / np.where(up > st["up"], 0.12, 0.3)))
    st["at"] += (at - st["at"]) * (1 - np.exp(-beats / 0.12))
    up, at = st["up"].astype(np.float32), st["at"].astype(np.float32)
    shown = np.clip((up - 0.85) * 10, 0, 1)  # no hand on the rail until the arm is up there
    swap = party and s.drops > 2
    cloth, stripe = (c["gold"], c["green"]) if swap else (c["green"], c["gold"])
    level = 1.0 if party else 0.62

    # --- the sleeves, up the posts ---
    p = st["post"]
    y, mine, near = high[p], up[st["whose"][p]], st["front"][p]
    raised = np.clip((mine - y) * 25, 0, 1) * near * alive
    ribs = (y > 0.52) & (y < 0.60) | (y > 0.67) & (y < 0.75)
    beat_up = np.clip(1 - np.abs(y - 0.9 * st["stamp"]) / 0.22, 0, 1)  # the stamp runs up the arm
    sleeve = raised * (y < 0.46) * level * (0.62 + 0.45 * beat_up * drive)
    band = raised * ribs * level * (0.6 + 0.5 * clap)
    fist = np.clip(1.5 - np.abs(y - np.minimum(0.84, mine - 0.05)) / 0.05, 0, 1) * near * alive * level
    rgb[p] += cloth * sleeve[:, None] + stripe * band[:, None]

    # --- sleeves dragged along the rail, and the hands on the ends of them ---
    t = st["top"]
    gap = st["arm"][t]
    lo, hi = np.minimum(0, at), np.maximum(0, at)
    drag = ((gap > lo) & (gap < hi)) * (DIM * shown)
    size = (0.30 if party else 0.20) + 0.10 * shout
    hands = (np.clip((size - np.abs(gap - at)) * 14, 0, 1) * (DIM * shown)).max(axis=1)
    rgb[t] += cloth * (drag.max(axis=1) * level * (0.62 + 0.3 * clap) * alive)[:, None]

    # --- feet: planted, and in the chorus gold stamps the whole floor edge ---
    b = st["low"]
    foot, near = st["foot"][b], st["floor"][b]
    wide = 1.05 if party else 0.62
    stamp = (foot < 0.25 + (wide - 0.25) * min(1.0, st["stamp"] * 3)) * kick * level
    boot = (foot < 0.24) * (0.25 + 0.5 * kick) * level
    rgb[b] += stripe * (stamp * near * alive)[:, None] + c["white"] * (boot * near * alive)[:, None]
    rgb *= s.light

    # --- the hands shout, and the whole of every arm goes white as it's thrown up ---
    hello = (0.70 + 0.30 * max(shout, float(h.level))) * alive * s.hero_light
    lit = hands * hello * max(level, 0.8)
    rgb[t] = rgb[t] * (1 - 0.95 * np.minimum(lit, 1))[:, None] + c["white"] * lit[:, None]
    lit = np.maximum(fist * (0.55 + 0.45 * clap) * s.hero_light, raised * st["hit"])
    rgb[p] = rgb[p] * (1 - 0.95 * np.minimum(lit, 1))[:, None] + c["white"] * lit[:, None]
    if st["hit"] > 0.03:
        rgb[b] += c["white"] * (near * st["hit"] * alive)[:, None]
