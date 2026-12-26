"""Nesting dolls. The front of the cube is one big lacquer-red doll with a painted belt of dots that turns as she's
twisted. A crack of gold shows at her waist, halfway up both front posts, and jumps with every note of the bass. Every
two bars a shell gives: its halves slide apart, up and down, and a smaller doll in a new colour is standing inside.
The drop opens the lot at once, red, turquoise, pink, down to a tiny solid gold one that won't open. She hops up and
down the posts on the bass while the shells rattle, then new dolls keep being born at the waist and pushed outward,
then the big red halves slam shut on her every bar and burst again. After the first drop the breakdown puts the dolls
back together one by one, and from the second drop the tops are on the wrong bottoms.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Who You Are", "artist": "Hadley/Waeys", "bpm": 172.0, "seconds": 226}
SWATCHES = {"lacquer": "#ee0c08", "turquoise": "#00b8a4", "pink": "#ff3c96", "gold": "#ffb81c", "cream": "#ffe9c4"}
SIZE = np.array([1.02, 0.76, 0.56, 0.38], np.float32)   # how far from the waist each closed doll reaches
OPEN = np.array([0.80, 0.60, 0.42, 0.20], np.float32)   # where its half starts once it's been pulled apart
FLOW = 4.2                                              # shells between the waist and the middle of a rail


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    post = np.abs(x) > 0.70
    # 0 at the waist, 0.5 in a corner, 1 in the middle of the top or bottom rail
    far = np.where(post, np.abs(y), 1 + (1 - np.abs(x))) / 2
    keep = np.flatnonzero(np.abs(z) > 0.7)              # only the front, and a faint copy behind
    far = far[keep].astype(np.float32)
    top = y[keep] > 0
    spin = np.where((x[keep] > 0) == top, 1.0, -1.0).astype(np.float32)   # which way a twist moves the paint
    return {"hero": Hero("bass", 45, 240), "score": Score(), "keep": keep, "far": far, "top": top, "spin": spin,
            "face": np.where(z[keep] > 0, 1.0, 0.11).astype(np.float32),
            "waist": (np.where(post, y, 9.0)[keep] / 2).astype(np.float32),
            "ajar": np.zeros(4, np.float32), "gone": 0, "beat": 0, "turn": 0.0, "flow": 0.0, "slam": 1.0,
            "hop": 0.0, "hopto": 0.0, "count": 0, "hit": 9.0, "power": 1.0}


def render(f, rgb):
    st, c, a, dt = f.state, f.colour, f.audio, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, far, top = s.ear, dt / s.span, st["far"], st["top"]
    if f.discontinuity:
        st["gone"] = st["beat"] = 0
        st["ajar"][:] = 0
    alive = float(min(1.0, 0.2 + 3 * f.energy))
    storm = float(np.clip((s.storm - 0.58) / 0.3, 0, 1))
    raging = storm > 0.3
    late = s.drops >= 2
    look = np.array([c["lacquer"], c["turquoise"], c["pink"]], np.float32)

    # --- one more shell gives every two bars. After the first drop they go back together instead.
    if s.drop:
        st["gone"], st["flow"], st["beat"] = 4, 0.0, 0
    if ear.beat:
        st["beat"] += 1
        if not raging and st["beat"] % 8 == 0:
            st["gone"] = (st["gone"] + (-1 if s.drops else 1)) % 5
    scene = s.scene % 3 if raging else 0
    goal = (np.arange(4) < (4 if raging else st["gone"])).astype(np.float32)
    quick = 0.10 + 0.10 * np.arange(4) if s.since < 4 else np.full(4, 0.5 if raging else 0.9)
    st["ajar"] += ((goal - st["ajar"]) * (1 - np.exp(-beats / quick))).astype(np.float32)
    ajar = st["ajar"]
    st["turn"] += beats * (0.02 + 0.05 * storm)
    if ear.beat:
        st["turn"] += 0.018
    st["slam"] = 1.0
    if scene == 2:                                              # shut on the first beat of a bar, burst on the second
        shut = np.clip(1 - ((s.ear.beats - 0) % 4 + a.beat) / 1.0, 0, 1)
        st["slam"] = 1 - float(shut) ** 0.5
        if (ear.beats % 4) == 3:
            st["slam"] = 1 - float(a.beat) ** 3                 # and they creep in just before

    # --- the shells
    which = np.full(len(far), -1)
    if scene == 1:                                              # dolls without end, each born inside the last
        st["flow"] += beats * 0.5 + 0.25 * float(ear.beat)
        lane = st["flow"] - far * FLOW
        which = np.floor(lane).astype(int) % 3
        part = lane % 1.0
        body = np.clip((part - 0.34) * 14, 0, 1) * np.clip((0.80 - part) * 14, 0, 1) * (far > 0.15)
        lip = np.clip((part - 0.62) * 14, 0, 1) * body
    else:
        body, lip = np.zeros(len(far), np.float32), np.zeros(len(far), np.float32)
        rattle = 0.030 * float(ear.thump) * storm
        for k in range(3, -1, -1):                              # smallest first, so a bigger one covers it
            start = float(OPEN[k] * ajar[k]) * (st["slam"] if raging else 1.0) + rattle * (1 if k % 2 else -1) * float(ajar[k])
            end = float(SIZE[k]) + rattle * (1 if k % 2 else -1)
            on = np.clip((far - start) * 60, 0, 1) * np.clip((end - far) * 60, 0, 1)
            hides = (far > start) & (far < end + 0.03)
            edge = np.clip((start + 0.11 - far) * 60, 0, 1)
            body = np.where(hides, on * (0.13 + 0.87 * edge), body)
            lip = np.where(hides, np.clip(1 - (far - start) / 0.025, 0, 1) * on * float(ajar[k] > 0.03), lip)
            which = np.where(hides, k % 3, which)
    if late and raging:                                         # the tops are on the wrong bottoms
        which = np.where(top, which + 1 + s.scene, which) % 3
    paint = np.abs((far * 6 + st["spin"] * st["turn"] * 6 + 0.5) % 1.0 - 0.5)
    dots = np.clip((0.09 - paint) * 40, 0, 1) * (body > 0.05) * (which == 0) * (far > 0.12) * (1 - storm)
    dim = 1 - 0.30 * h.shine
    force = float((0.55 + 0.35 * storm + 0.20 * ear.thump * max(storm, 0.4)) * alive * dim)
    out = look[which % 3] * (body * st["face"] * force)[:, None]
    out += np.outer(lip * st["face"] * float((0.30 + 0.55 * storm) * alive * dim), c["cream"])
    out += np.outer(dots * st["face"] * float(0.45 * alive * dim), c["cream"])
    out *= s.light

    # --- the gold one: a line in the crack while the shells are shut, a doll of her own when they're not
    if h.note:
        st["count"] += 1
        st["hit"] = 0.0
        st["power"] = 0.7 + 0.3 * float(h.level)
        st["hopto"] = (0.05 + 0.09 * float(np.clip(h.pitch, 0, 1))) * (1 if st["count"] % 2 else -1)
    st["hit"] += 0.0 if h.on and st["hit"] < 0.05 else beats
    room = float(min(1.0, ajar.mean() * 1.3)) if scene != 2 else 1.0
    hop = st["hopto"] * float(np.exp(-st["hit"] / 1.2)) * room
    st["hop"] += (hop - st["hop"]) * (1 - np.exp(-beats / 0.07))
    strike = float(np.exp(-st["hit"] / 0.5)) * st["power"]
    tall = (0.018 + 0.062 * room + 0.022 * strike) * f.size
    gap = np.abs(st["waist"] - float(st["hop"]))
    doll = np.clip((tall - gap) * 70, 0, 1) * np.maximum(st["face"], 0.4)
    clear = np.clip((tall + 0.03 - gap) * 70, 0, 1)             # a dark edge round her, so she stands out
    out *= (1 - 0.95 * clear)[:, None]
    glow = float((0.45 + 0.85 * strike) * alive * s.hero_light)
    out += np.outer(doll * glow, c["gold"])
    out += np.outer(np.clip((0.4 * tall - gap) * 70, 0, 1) * st["face"] * glow * strike * 0.6, c["cream"])
    rgb[st["keep"]] += out
