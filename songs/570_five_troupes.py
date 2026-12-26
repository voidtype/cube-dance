"""Five troupes on a round stage, one for each part of the tune. Copper athletes climb and descend two posts, a stair
for every bass note. Bone-white skeletons rattle on the other two. Silver robots march round one ring, a step for each
word the machine sings, blue swimmers glide the other way round the other ring, and bandaged ones stamp in the corners
with the drums. They come on one by one. Each drop swings the stage right round under running bulbs, and every eight
bars it turns one notch: post dancers sink through the floor and come up on each other's edges, and the rings swap.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Around the World", "artist": "Daft Punk", "bpm": 121.29, "seconds": 429}
SWATCHES = {"copper": "#ff4d0a", "bone": "#ffe9b8", "silver": "#dcecff", "pool": "#0a5cff", "gauze": "#d9a26a",
            "bulb": "#ff1f7a"}
KNOBS = {"robots": Knob(1.0, 0.2, 1.4), "company": Knob(1.0, 0, 1.3)}
PADS = {"notch": Pad("fire", "bulb"), "robots": Pad("hold", "silver")}
RINGS = ((3, 7, 6, 2), (1, 5, 4, 0))


def setup(cube):
    ring = []
    for stops in RINGS:
        idx, where = [], []
        for k in range(4):
            a, b, before = stops[k], stops[(k + 1) % 4], stops[k - 1]
            i, u = cube.route(a, b)
            mid = ~cube.corners[i]
            idx.append(i[mid]), where.append(u[mid] + k)
            # A corner lies half on the edge before it and half on the one after
            i = cube.corner[a]
            out = (cube.corner_xyz[b] - cube.corner_xyz[a]) / 2.6
            back = (cube.corner_xyz[before] - cube.corner_xyz[a]) / 2.6
            away = cube.xyz[i] - cube.corner_xyz[a]
            idx.append(i), where.append(k + (away @ out - away @ back) / 2.6)
        ring.append((np.concatenate(idx), np.concatenate(where).astype(np.float32) % 4))
    posts = []
    for a, b in zip(RINGS[1], RINGS[0]):
        i, u = cube.route(a, b)
        mid = ~cube.corners[i]
        posts.append((i[mid], u[mid].astype(np.float32)))
    wrap = (cube.xyz @ np.array([0.35, 1.0, 0.35])) / 0.115 % 1  # bandages, wound at a slant
    feet = [[(cube.corner[c], wrap[cube.corner[c]]) for c in stops] for stops in RINGS]
    return {"hero": Hero("voice", 280, 1600), "bass": Hero("bass"), "score": Score(), "ring": ring, "posts": posts,
            "feet": feet, "stair": 0, "climb": 9.0, "rattle": 0, "shake": 0.0, "march": 0, "walk": 0.0, "glide": 0.0,
            "stamp": np.zeros(2), "foot": 0, "notch": 0, "swing": 0.0, "far": 1.0, "act": -1, "on": np.zeros(5)}


def stair(n):
    n %= 10
    return 0.17 + 0.132 * (n if n <= 5 else 10 - n)


def render(f, rgb):
    st, k, c, dt = f.state, f.knob, f.colour, f.dt
    h, low = st["hero"], st["bass"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    low.hear(f.audio, ear, dt, s.span)
    alive = min(1.0, 4 * f.energy)
    playing = s.drive > 0.5
    storm = s.storm if s.drops else 0.0

    # --- the stage turns ---
    act = (s.drops, s.scene if s.drops else 0)
    if s.drop or f.pad["notch"].pressed or (act != st["act"] and s.drops and s.since > 8):
        st["notch"] += 1
        st["swing"], st["far"] = 1.0, 4.0 if s.drop else 1.0
    st["act"] = act
    st["swing"] = max(0.0, st["swing"] - beats / (4 if st["far"] > 1 else 2))
    swing = st["swing"] ** 2 * (3 - 2 * st["swing"])
    turn, notch = -st["far"] * swing, st["notch"]
    robots_ring, stamp_ring = (notch // 2) % 2, (notch + 1) // 2 % 2

    # --- who is on: they enter one by one, and some rest while others dance ---
    if s.drops:
        cast = ((1, 1, 1, 1, 1), (1, 0, 1, 0, 1), (0, 1, 1, 1, 1), (1, 1, 1, 1, 0))[s.scene % 4]
        if s.since < 8:
            cast = (1, 1, 1, 1, 1)
        if not playing:
            cast = (0.12, 0.12, 1, 0.8, 0)
    else:
        n = s.opened // 16
        cast = (n >= 1, n >= 2, 1, n >= 3, 1)
    st["on"] += (np.array(cast, float) - st["on"]) * (1 - np.exp(-beats / 0.6))
    copper, bone, silver, blue, gauze = st["on"] * alive * k["company"]

    # --- what moves each of them ---
    st["climb"] += beats
    if low.note and playing:
        st["stair"] += 1
        st["climb"] = 0.0
    st["shake"] *= np.exp(-beats / 0.5)
    if (ear.snap or (ear.kick and s.scene % 2)) and st["shake"] < 0.6:
        st["rattle"] += 1
        st["shake"] = 1.0
    if h.note:
        st["march"] += 1
    st["walk"] += (st["march"] * 0.25 - st["walk"]) * (1 - np.exp(-beats / 0.09))
    st["glide"] += beats * 0.16
    st["stamp"] *= np.exp(-beats / 0.45)
    if ear.beat and playing:
        st["foot"] ^= 1
        st["stamp"][st["foot"]] = 1.0

    # --- the bandaged ones, in the corners ---
    for n, (idx, wrap) in enumerate(st["feet"][stamp_ring]):
        hit = st["stamp"][n % 2]
        if hit > 0.04 and gauze > 0.02:
            rgb[idx] += c["gauze"] * ((wrap < 0.25 + 0.5 * hit) * hit * gauze)[:, None]

    # --- athletes and skeletons, on the posts. A turn takes them down through the floor ---
    sink = 1.3 * swing
    for n, (idx, up) in enumerate(st["posts"]):
        up = up + sink
        if (n + notch) % 2 == 0:
            if copper < 0.02:
                continue
            other = 5 * (n // 2)  # as one goes up the other comes down
            for back, bright in ((0, 1.0), (1, max(0.0, 0.55 - 1.1 * st["climb"]))):
                if bright > 0.02:
                    on = np.abs(up - stair(st["stair"] + other - back)) < 0.062
                    rgb[idx[on]] += c["copper"] * (bright * copper * (0.70 + 0.30 * low.level))
        elif bone > 0.02:
            jump = 0.036 * (1 if (st["rattle"] + n // 2) % 2 else -1)
            rib = (up + jump * np.where(up > 0.5, 1, -1)) / 0.09
            spine = np.abs(rib % 1 - 0.5) < 0.17
            body = np.abs(up - 0.5) < 0.24 + 0.09 * st["shake"]
            rgb[idx] += c["bone"] * ((spine & body) * bone * (0.28 + 0.72 * st["shake"]))[:, None]

    # --- the swimmers, all opening and closing together ---
    idx, where = st["ring"][1 - robots_ring]
    if blue > 0.02:
        breath = 0.5 + 0.5 * np.sin(st["glide"] * 2 * np.pi * 1.5)
        gap = np.abs((where + np.float32(st["glide"] - turn + 0.4)) % 0.8 - 0.4)  # five, evenly spaced
        on = gap < 0.07 + 0.17 * breath + 0.08 * swing
        rgb[idx[on]] += c["pool"] * blue
        on = gap < 0.035
        rgb[idx[on]] += c["silver"] * (0.45 * blue)

    # --- bulbs round the rim of both rings while the stage swings after a drop ---
    if s.since < 16:
        bulbs = np.clip((16 - s.since) / 4, 0, 1) * storm
        for n, (idx, where) in enumerate(st["ring"]):
            cell = where * 6 + (turn * 6 if n else -turn * 6)
            on = np.abs(cell % 1 - 0.5) < 0.13
            lit = (np.floor(cell).astype(int) + ear.beats) % 2 == 0
            rgb[idx[on & lit]] = c["bulb"] * bulbs

    rgb *= (1 - 0.30 * h.shine) * s.light

    # --- the robots, in a column of four, and a second column across the stage once it's going ---
    idx, where = st["ring"][robots_ring]
    much = max(silver, f.pad["robots"].held) * k["robots"] * s.hero_light
    lap = 2 if storm > 0.5 else 4
    behind = (np.float32(st["walk"] - turn + 0.3) - where) % lap - 0.3  # how far back from the leader
    gap = behind - 0.36 * np.clip(np.round(behind / 0.36), 0, 3)
    on = np.abs(gap) < 0.135 + 0.06 * min(swing, 0.6)
    split = np.abs(gap - (0.045 if st["march"] % 2 else -0.045)) < 0.022  # legs, changing step
    rgb[idx[on]] = c["silver"] * (much * (0.30 + 0.80 * min(1.0, h.level * 1.2)))
    rgb[idx[on & split]] = 0
    f.light("robots", c["silver"], 0.2 + 0.8 * h.shine)
