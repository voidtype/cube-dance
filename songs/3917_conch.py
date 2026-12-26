"""A conch shell picked up off the sand and turned over lazily in the hand. Its whorls wind round the
front of the frame, thin at the tip and fat at the mouth, chalky cream with a wet coral edge, and each
kick rolls it on a little. Turquoise tide slides in and out along the sand with the harmonies, and the
snare throws foam up the front posts. At the chorus somebody blows it: fat pink rings push out of the
mouth one after another across the whole cube, and the front posts turn to green palms that bend outward
as each one goes by. The second time the shell is held up to the sunset and two rings cross."""
import math

import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Kokomo", "artist": "The Beach Boys", "bpm": 115.58, "seconds": 218}
SWATCHES = {"cream": "#ffd9a0", "coral": "#ff4a3a", "pink": "#ff2f8e", "tide": "#00d9c0", "foam": "#d8fff6",
            "palm": "#2fe04a", "sun": "#ff8a1e"}
WHORLS = 2


def setup(cube):
    use = np.flatnonzero(cube.xyz[:, 2] > -1.0)
    p = cube.xyz[use].astype(np.float32)
    x, y, z = p.T
    front = z > 0.85
    # how far round the shell each light is, wound a little by its distance from the middle and its depth
    angle = np.arctan2(y, x) / (2 * np.pi) + 0.16 * np.log(np.hypot(x, y)) + 0.13 * (1.15 - z)
    return {"use": use, "draw": np.zeros((len(use), 3), np.float32), "hero": Hero("voice", 250, 1400),
            "score": Score(fade=False), "p": p, "x": x, "y": y, "z": z, "front": front, "angle": angle.astype(np.float32),
            "depth": np.where(front, 1.0, 0.22).astype(np.float32),
            "palm": front & (np.abs(x) > 0.85) & (y > -0.95),
            "roll": 0.1, "push": 0.0, "kick": 0.0, "splash": 0.0, "side": 1, "flow": 0.0, "reach": 0.5,
            "rings": [], "beat": 0, "blow": 0.0}


def add(rgb, amount, colour):
    rgb += amount[:, None] * colour


def render(f, out):
    st, c = f.state, f.colour
    rgb = st["draw"]
    rgb.fill(0)
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, db = s.ear, float(f.dt / s.span)
    x, y, depth, front = st["x"], st["y"], st["depth"], st["front"]
    if f.discontinuity:
        st["rings"].clear()
        st.update(kick=0.0, splash=0.0, push=0.0, blow=0.0)
    alive = float(min(1.0, 4 * f.energy))
    chorus = s.storm > 0.6
    second = s.drops > 0 and s.drops % 2 == 0
    sing = float(h.level) * float(h.shine)

    # --- what's heard
    if ear.kick:
        st["kick"], st["push"] = 1.0, 1.0
    if ear.snap:
        st["splash"], st["side"] = 1.0, -st["side"]
    st["kick"] *= math.exp(-db / 0.7)
    st["push"] *= math.exp(-db / 0.5)
    st["splash"] *= math.exp(-db / 0.8)
    st["roll"] += db * (1 / 40 + st["push"] / 14)
    st["flow"] += db * 0.35
    st["reach"] += (0.35 + 1.9 * sing - st["reach"]) * (1 - math.exp(-db / 0.7))
    st["blow"] += ((1.0 if chorus else 0.0) - st["blow"]) * (1 - math.exp(-db / 1.0))
    if ear.beat:
        st["beat"] += 1
    mouth_at = 2 * math.pi * (0.93 - st["roll"])
    mouth = np.array([1.3 * math.cos(mouth_at), 1.3 * math.sin(mouth_at), 1.2], np.float32)

    # --- the note of the conch: a ring every other beat, only in the chorus
    if s.drop or chorus and ear.beat and (st["beat"] % 2 == 0 or s.since < 8):
        st["rings"].append([0.0, mouth.copy()])
        if second:
            st["rings"].append([0.0, mouth * np.array([-1, -1, 1], np.float32)])
    ring = np.zeros(len(x), np.float32)
    for r in list(st["rings"]):
        r[0] += db
        if r[0] > 4:
            st["rings"].remove(r)
            continue
        gap = np.sqrt(np.square(st["p"] - r[1]).sum(axis=1)) - (0.15 + 0.95 * r[0])
        ring = np.maximum(ring, np.clip(2.6 - np.abs(gap) / 0.12, 0, 1) * (1 - 0.18 * r[0]))

    # --- the shell. Its whorls widen towards the mouth, and a passing ring shakes them
    along = (st["angle"] + st["roll"] + 0.03 * ring) % 1.0
    whorl = np.log1p(5 * along) / math.log(6) * WHORLS
    part = whorl % 1.0
    body = part < 0.36
    lip = (part >= 0.36) & (part < 0.50)
    ridge = 0.75 + 0.25 * np.cos(whorl * 25)
    shell = alive * depth * (0.36 + 0.34 * st["kick"]) * (1 - 0.25 * st["blow"])
    skin = c["cream"] if not (second and chorus) else 0.35 * c["cream"] + 0.65 * c["sun"]
    add(rgb, body * ridge * shell, skin)
    add(rgb, lip * shell * 1.3, c["coral"])
    # the wet inside of the mouth opens with the voices
    inner = along > 0.92 - 0.10 * sing
    rgb[inner] *= 0.15
    add(rgb, inner * depth * alive * (0.45 + 0.55 * sing), c["coral"] * 0.6 + c["pink"] * 0.4)

    # --- palms: the front posts, one green line that leans out as a ring goes by
    if st["blow"] > 0.02:
        palm = st["palm"]
        lean = 0.02 + 0.30 * np.clip(ring * 1.2, 0, 1)
        trunk = np.clip(1.7 - np.abs(np.abs(x) - 1.0 - lean) / 0.06, 0, 1) * palm
        rgb[palm] *= 1 - 0.8 * st["blow"]
        leaf = 0.55 + 0.45 * np.cos(9 * y + 6.28 * st["flow"])
        add(rgb, trunk * leaf * st["blow"] * alive, c["palm"])

    # --- the tide along the sand, in and out with the harmonies, and foam up the posts on the snare
    away = np.where(st["side"] * x > 0, 0.0, 0.5)
    level = -1.42 + 0.42 * st["reach"] + 0.10 * np.sin(3.2 * x + 6.28 * st["flow"])
    wet = y < level
    rgb[wet] *= 0.12
    stripes = 0.55 + 0.45 * np.sin(5 * x - 12.56 * st["flow"] + 4 * st["z"])
    add(rgb, wet * stripes * depth * alive * (0.45 + 0.55 * sing), c["tide"])
    crest = front & (np.abs(y - level - 0.05) < 0.05)
    add(rgb, crest * depth * alive * 0.7, c["foam"])
    jump = level + 0.95 * st["splash"] * (1 - 0.8 * away)
    spray = front & (y > level) & (y < jump) & (np.abs(x) > 0.85) & (np.sin(26 * y + 20 * st["splash"]) > -0.1)
    add(rgb, spray * alive * st["splash"], c["foam"])

    # --- the rings go over everything
    rgb *= (1 - 0.9 * ring)[:, None]
    add(rgb, ring * np.where(front, 1.0, 0.7) * alive, c["pink"])
    rgb *= float(s.light)
    out[st["use"]] = np.clip(rgb, 0, 1)
