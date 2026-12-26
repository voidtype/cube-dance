"""Firewalkers. A bed of fat ruby coals with orange hearts lies along the floor and banks up the feet of the front posts, and
one pale bare sole at a time crosses it: each step presses a dark print that glows back at the rim. Lindsay's voice slows the
walk to her own syllables, and the kick makes the coals breathe. At the drop the whole bed swings up from the floor to the top
rail in one beat, a solid blazing sheet, and copper flakes shower down both posts. While the chorus runs she sprints round the
front with the fire over her head, and every four bars the bed swings again: up, back down, or from both ends at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Embers - Original Mix", "artist": "Feed Me, Lindsay", "bpm": 128, "seconds": 407}
SWATCHES = {"ruby": "#e0102c", "heart": "#ff6a10", "blaze": "#ffc878", "sole": "#ffe2cf", "copper": "#ff7a26"}
KNOBS = {"coals": Knob(1.0, 0.2, 1.4), "flakes": Knob(1.0, 0, 1.6)}
PADS = {"stamp": Pad("fire", "sole"), "run": Pad("hold", "copper")}
SPOTS = 24          # footfalls once round the front, six to a side
H = 1.3


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.astype(np.float32).T
    front, back = z > 0.98, z < -0.98
    up = np.clip((y / H + 1) / 2, 0, 1)
    # Each lump of coal is a sixth of a rail long, with a gap after it. Lumps on neighbouring rails differ
    upright = (at.post | at.corner) & (np.abs(y) < 0.98)
    run = np.where(upright, y, np.where(np.abs(z) > 0.98, x, z)) + 1.35
    lump = np.floor(run / 0.45).astype(int)
    heart = np.abs(run / 0.45 % 1 - 0.5) * 2                       # 0 in the middle of a lump, 1 at its edge
    side = np.where(upright, 2 + (x > 0), 0) + np.where(front, 0, np.where(back, 4, 8 + (x > 0)))
    number = (side * 6 + lump) % 97
    phase = cube.rng.random(97).astype(np.float32)[number]
    # Round the front square from the bottom left: along the floor, up, back over the top, down
    ring = np.where(np.abs(x) > np.abs(y), np.where(x > 0, 1 + up, 3 + (1 - up)), np.where(y < 0, (x / H + 1) / 2, 2 + (1 - x / H) / 2))
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "x": x, "up": up.astype(np.float32), "front": front,
            "near": np.where(front, 1.0, np.where(back, 0.45, 0.35)).astype(np.float32), "shape": np.clip((0.80 - heart) * 9, 0, 1).astype(np.float32),
            "heart": np.clip(1 - heart * 1.7, 0, 1).astype(np.float32), "phase": phase, "low": up < 0.13, "bank": front & (up < 0.36),
            "high": up > 0.87, "ring": (ring % 4).astype(np.float32), "post": (front & (np.abs(x) > 0.95)).astype(np.float32),
            "lane": (np.floor(x * 9) * 0.381 % 1).astype(np.float32), "steps": [], "place": 0, "way": 1, "wait": 9.0,
            "breath": 0.0, "lick": 0.0, "swing": 99.0, "kind": 0, "shower": 99.0, "count": 0, "big": False}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["steps"].clear()
        st.update(swing=99.0, shower=99.0)
    drive = s.drive
    storm = s.drops > 0 and drive > 0.4 and (s.storm > 0.5 or s.since < 16)
    hush = 1.0 if s.togo > 12 else 0.35 + 0.65 * s.togo / 12           # the coals die down before a drop
    up, near, front = st["up"], st["near"], st["front"]

    # --- the bed swings: on the drop, then every four bars of the chorus, each time another way
    if ear.beat:
        st["count"] += 1
    if s.drop:
        st.update(swing=0.0, kind=0, count=0, big=True)
    elif storm and ear.beat and st["count"] % 16 == 0:
        st.update(swing=0.0, kind=(st["kind"] + 1) % (2 if s.drops == 1 else 3), big=False)
    st["swing"] += beats
    swing, kind = st["swing"], st["kind"]
    aloft = storm and kind != 1 and swing > 0.9                        # the fire hangs under the top rail for now

    # --- the coals: fat lumps, breathing, brighter with each kick
    st["breath"] += beats * (0.06 + 0.08 * drive)
    st["lick"] = 1.0 if ear.kick or ear.beat and drive > 0.5 else st["lick"] * np.exp(-beats / 0.45)
    lick = st["lick"] * drive
    bed = st["low"] | st["bank"]
    if aloft:
        bed = st["high"] & (near > 0.4) | st["low"] & front
    i = np.flatnonzero(bed)
    glow = 0.5 + 0.5 * np.sin(6.283 * (st["breath"] * (1 + st["phase"][i]) + st["phase"][i]))
    heat = st["shape"][i] * near[i] * ((0.42 + 0.30 * glow + 0.30 * lick) * hush * alive * k["coals"])
    rgb[i] += c["ruby"] * heat[:, None] + (c["heart"] - c["ruby"] * 0.4) * (st["heart"][i] * heat * (0.5 + 0.7 * glow + 0.5 * lick))[:, None]
    if storm:  # the kick throws flames up from the feet of the posts, or down from the top of them
        tall = 0.16 + 0.44 * st["lick"]
        flame = st["post"] * np.clip((tall - (1 - up if aloft else up)) * 14, 0, 1)
        rgb += c["heart"] * (flame * (0.35 + 0.55 * st["lick"]) * alive)[:, None]

    # --- the sheet itself: a solid edge, floor to top rail in one beat, with embers packed behind it
    if swing < 3:
        go = min(1.0, swing) ** 1.3
        edges = {0: (go,), 1: (1 - go,), 2: (go / 2, 1 - go / 2)}[kind]
        sheet = np.zeros_like(up)
        for e in edges:
            behind = (e - up) if kind == 0 or kind == 2 and e <= 0.5 else (up - e)
            thick = 0.30 if st["big"] else 0.20
            sheet = np.maximum(sheet, np.where(np.abs(up - e) < 0.13, 1.0, np.clip(1 - behind / thick, 0, 1) * (behind > 0) * 0.7))
        sheet *= near * (alive * (1.0 if swing < 1 else np.exp(-(swing - 1) / 0.8)))
        rgb *= (1 - np.minimum(sheet, 1))[:, None]
        rgb += c["blaze"] * sheet[:, None]
        if swing >= 0.9 and st["shower"] > 2:
            st["shower"] = 0.0
    st["shower"] += beats

    # --- copper flakes: fat ones, raining down both front posts for eight beats after the bed lands
    long = 8.0 if st["big"] else 4.0
    rain = float(np.clip((long + 1 - st["shower"]) / 2, 0, 1)) if storm or s.since < 16 else 0.0
    if rain > 0.02:
        fall = (up + st["shower"] * 0.55 + st["lane"]) % 0.45
        flake = st["post"] * (fall < 0.17) * (0.45 + 0.55 * (fall < 0.07))
        rgb += (c["copper"] * (flake * (1.1 * rain * alive * k["flakes"]))[:, None])
    elif ear.crack > 0.05 and drive > 0.4 and st["steps"]:              # in the verse, a puff off her heel on the snare
        gap = np.abs((st["ring"] - st["steps"][-1][1] + 2) % 4 - 2)
        puff = front * (np.abs(gap - 0.20 - 0.25 * (1 - ear.crack)) < 0.05)
        rgb += c["copper"] * (puff * (ear.crack * alive * k["flakes"]))[:, None]
    rgb *= (1 - 0.35 * h.shine * (not storm)) * s.light

    # --- her feet. Alone with the voice: along the floor and back. In the chorus: running, right round the front
    st["wait"] += beats
    run = storm or f.pad["run"].held
    if run:
        step = ear.beat and st["wait"] > 0.3 or st["wait"] >= 0.5
    elif drive > 0.5:
        step = ear.beat and st["wait"] > 0.6 or st["wait"] >= 1.3
    else:
        step = h.note and st["wait"] > 0.45 or st["wait"] >= 2
    if alive > 0.15 and step or f.pad["stamp"].pressed:
        st["wait"] = 0.0
        if run:
            st["place"] = (st["place"] + 1) % SPOTS
        else:
            if st["place"] > 5:
                st["place"], st["way"] = 5, -1
            st["place"] += st["way"]
            if not 0 < st["place"] < 5:
                st["way"], st["place"] = (1, 0) if st["place"] <= 0 else (-1, 5)
        st["steps"] = st["steps"][-(5 if run else 3):] + [[0.0, (st["place"] + 0.5) * 4 / SPOTS]]
    twin = run and s.drops >= 2                                        # later she has someone to run with
    for n, one in enumerate(st["steps"]):
        one[0] += beats
        age, new = one[0], n == len(st["steps"]) - 1
        if age > 4:
            continue
        for spot in (one[1], (one[1] + 2) % 4) if twin else (one[1],):
            gap = np.abs((st["ring"] - spot + 2) % 4 - 2)
            j = np.flatnonzero(front & (gap < 0.17))
            sole = np.clip((0.085 - gap[j]) * 60, 0, 1)
            rim = np.clip(1 - np.abs(gap[j] - 0.125) * 28, 0, 1) * (1 - age / 4)
            rgb[j] *= (1 - np.clip((0.115 - gap[j]) * 40, 0, 1) * (1 - age / 4))[:, None]
            rgb[j] += c["copper"] * (rim * 0.9 * alive * s.light)[:, None]
            press = 1.0 if new and not run else float(np.exp(-max(0.0, age - 0.3) / 0.35))
            if press > 0.05:
                rgb[j] += c["sole"] * (sole * (1.1 * press * s.hero_light * alive))[:, None]
    f.light("stamp", c["sole"], 0.3 + 0.7 * h.shine)
