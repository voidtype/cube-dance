"""IJDK: a machine that shrugs. I just don't know, so nothing on the cube agrees, until it all does.

Four looks. REELS: the posts are fruit-machine reels, coloured blocks clunking up or down on the
kicks, each with its own answer, that spin, stop one by one and hit the jackpot in one colour.
SIGNPOSTS: dashes with a sharp front march along the edges, every edge pointing its own way, then
all the same way. THE QUESTION MARK: in the breakdown a line draws a big ? on one side of the cube,
hook, stem and a dot that hops on the beat, and it wonders its way round to the next side.
THE ARROWHEAD: the bass (the hero) is a cream chevron, a corner with its three arms, that points
somewhere else on every growl. "There? No, there."

The intro is one lonely reel, then more that disagree. The first drop is the jackpot, reels agreeing.
The second drop is the answer: every light points at one single corner, and then it changes its mind.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Justin Hawkes - IJDK", "artist": "", "bpm": 174, "seconds": 188}
SWATCHES = {"mustard": "#ffb400", "pink": "#ff1f6b", "teal": "#00c8a8", "cream": "#fff0cf", "doubt": "#4a22d8"}
KNOBS = {"arrow": Knob(1.0, 0, 1.5), "machine": Knob(0.9, 0.2, 1.2)}
PADS = {"agree": Pad("hold", "mustard"), "ask": Pad("hold", "doubt")}


def setup(cube):
    g, rng = Place(cube), cube.rng
    xyz01 = np.asarray(cube.xyz01)
    # Which way each light's edge runs, and how far along it is
    axis = np.abs(np.stack((g.x, g.y, g.z), 1)).argmin(axis=1)
    # Round each side: the ? is a path over the top rail, half a post, and a dot under it
    marks = []
    for u, v, side in ((g.x, g.z, 1), (g.z, g.x, -1), (-g.x, g.z, -1), (-g.z, g.x, 1)):
        # u runs left to right on the side where v * side is 1
        face = v * side > 0.74
        path = np.full(cube.n, 9.0, np.float32)
        left, top, right = u < -0.74, g.y > 0.74, u > 0.74
        path[face & left & (g.y > 0.25)] = ((g.y - 0.25) / 0.75 * 0.2)[face & left & (g.y > 0.25)]
        path[face & top] = (0.2 + 0.4 * (u + 1) / 2)[face & top]
        stem = face & right & ~top & (g.y > -0.35)
        path[stem] = (0.6 + 0.4 * (1 - g.y) / 1.35)[stem]
        marks.append((path, np.where(face & (g.y < -0.74), np.abs(u), 9.0), face))
    return {
        "hero": Hero("bass", 60, 420), "score": Score(), "at": g, "marks": marks, "rng": rng,
        "along": xyz01[np.arange(cube.n), axis], "axis": axis,
        "strip": rng.integers(0, 3, (4, 12)), "reel": np.zeros(4), "goal": np.zeros(4),
        "way": rng.choice([-1.0, 1.0], 12), "march": np.zeros(12), "paint": np.arange(12) * 5 % 3,
        "arrow": 7, "last": 7, "flip": 9.0, "beats": 0.0, "answer": 2, "asked": 0.0, "kick": 0.0, "shrug": 0.0,
        "pull": 0.0, "chosen": -1,
    }


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    g, h, rng = st["at"], st["hero"], st["rng"]
    s = st["score"].follow(f, h)
    ear, db = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(beats=0.0, asked=0.0, flip=9.0)
    alive = min(1.0, 3 * f.energy)
    pal = np.stack((c["mustard"], c["pink"], c["teal"]))
    st["beats"] += db
    st["flip"] += db
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-db / 0.45)
    st["shrug"] = 1.0 if ear.snap else st["shrug"] * np.exp(-db / 0.5)
    raging = s.storm > 0.6 and s.drops > 0
    now = s.since if raging else st["beats"]
    bar4 = (now + 12) % 16 if raging else now % 16  # a round of the machine. A drop lands on the jackpot.
    round_, scene = int((now + 12) // 16), int(now // 32)
    agree = raging and bar4 >= 12 or f.pad["agree"].active
    asking = (s.calm > 4 and s.opened >= 8 and not raging) or f.pad["ask"].active
    st["asked"] = st["asked"] + db if asking else 0.0

    second = s.drops % 2 == 0 and s.drops > 0
    if raging:
        look = (("answer", "signs", "answer", "reels") if second else ("reels", "signs", "reels", "signs"))[scene % 4]
    else:
        look = "ask" if asking else "signs" if s.drops or s.opened > 64 else "reels"

    st["united"] = None
    # --- the reels: posts of coloured blocks that clunk ---
    if look == "reels":
        if ear.beat:
            if agree:
                st["goal"] += 1
            else:  # half of them move, not the same way
                st["goal"] += rng.integers(-1, 2, 4)
        stopped = np.ones(4, bool)
        if raging and 8 <= bar4 < 12:
            stopped = bar4 - 8 > np.arange(4)
            st["goal"] += np.where(stopped, 0, 3.5 * db)
        if agree or raging and bar4 >= 8:
            st["goal"][stopped] = np.round(st["goal"][stopped])
        st["reel"] += (st["goal"] - st["reel"]) * (1 - np.exp(-db / 0.12))
        n = 4 if raging else 1 + min(3, s.opened // 12)
        spot = g.up * 3 + st["reel"][g.quarter]
        cell = np.floor(spot).astype(int)
        gap = np.abs(spot - cell - 0.5)
        sym = st["strip"][g.quarter, cell % 12]
        if agree:
            sym = np.full(len(sym), round_ % 3)
        elif raging and bar4 >= 8:
            sym = np.where(stopped[g.quarter], round_ % 3, sym)
        # Apart, blocks differ in size too. Agreed, they are one bold set.
        half = 0.40 if agree else np.array([0.36, 0.2, 0.1])[sym]
        on = (gap < half) & (g.post | g.corner) & (np.minimum(1 - np.abs(g.x), 1 - np.abs(g.z)) < 0.12)
        on &= g.quarter < n
        level = (0.35 + 0.65 * st["kick"]) if agree else 0.38 + 0.3 * st["kick"]
        rgb += pal[sym] * (on * level * alive * k["machine"])[:, None]

    # --- signposts: dashes with a hard front, pointing along the edges ---
    elif look == "signs":
        half_way = raging and bar4 >= 8
        axis = round_ % 3
        if ear.snap and not half_way:
            some = rng.integers(0, 12, 3)
            st["way"][some] *= -1  # changed their minds
        st["march"] += db * (1.0 if raging else 0.5) * (0.6 + 0.7 * st["kick"])
        if half_way:  # four edges, one direction, one colour
            way = 1.0 if round_ % 2 else -1.0
            phase = (st["along"] * way * 1.5 - st["march"][0]) % 1.0
            on, paint = st["axis"] == axis, np.full(len(phase), round_ % 3)
        else:
            e = g.edge
            phase = (st["along"] * st["way"][e] * 1.5 - st["march"][e] - e * 0.37) % 1.0
            shown = 7 if raging else 3 + min(3, s.opened // 48)
            on = (e * 7 + int(now // 8) * 5) % 12 < shown
            paint = st["paint"][e]
        dash = np.where(phase > 0.5, ((phase - 0.5) * 2) ** 2, 0)
        if half_way:  # the growl runs along the sharp ends, and no arrowhead gets in the way
            st["united"] = on * (phase > 0.8)
        rgb += pal[paint] * (on * dash * (0.7 + 0.3 * st["kick"]) * alive * k["machine"])[:, None]

    # --- the answer: everything points at one corner ---
    elif look == "answer":
        if int(now // 8) != st["chosen"]:
            st["chosen"] = int(now // 8)
            st["answer"] = int(rng.choice([v for v in range(8) if v != st["answer"]]))
        st["pull"] += db * (0.35 + 0.8 * st["kick"])
        d = g.gaps[:, st["answer"]]
        phase = (d * 1.6 + st["pull"]) % 1.0
        ring = np.where(phase < 0.42, 1 - phase / 0.42 * 0.6, 0)
        tone = np.floor(d * 1.6 + st["pull"]).astype(int) % 3
        rgb += pal[tone] * (ring * np.clip(1.25 - 0.5 * d, 0.2, 1) * (0.65 + 0.35 * st["kick"]) * alive * k["machine"])[:, None]

    # --- the question mark ---
    if look == "ask":
        turn = int(st["asked"] // 16)
        t = st["asked"] % 16
        path, dot, face = st["marks"][turn % 4]
        drawn, gone = np.clip(0.15 + t / 4, 0, 1), np.clip((t - 14) / 2, 0, 1)
        line = (path <= drawn) & (path >= gone) & (path < 2)
        tip = np.clip(1 - np.abs(path - drawn) / 0.05, 0, 1) * (drawn < 1)
        rgb += c["doubt"] * (line * 0.95 * alive)[:, None] + c["cream"] * (tip * alive)[:, None]
        hop = 0.14 + 0.2 * max(st["kick"], ear.thump) if t > 3.4 and gone < 1 else 0.0
        rgb += c["pink"] * ((dot < hop) * alive)[:, None]

    # --- the shrug: on the snare both shoulders come up ---
    if s.drive > 0.5:
        reach = 0.42 * st["shrug"]
        side = np.abs(g.z) > 0.86 if round_ % 2 else np.abs(g.x) > 0.86
        lift = (g.y > 0.86) & side & (g.arm < 2 * reach) & (st["shrug"] > 0.15)
        rgb += c["doubt"] * (lift * 0.8 * st["shrug"] * alive)[:, None]

    rgb *= s.light

    # --- the hero: an arrowhead that can't decide ---
    if h.note and st["flip"] > 0.45:
        st["last"], st["flip"] = st["arrow"], 0.0
        st["arrow"] = int(rng.choice([v for v in range(8) if v != st["arrow"]]))
    power = h.level * h.shine * alive * k["arrow"] * s.hero_light
    if look == "ask":
        power *= 0.5
    if look == "signs" and st["united"] is not None:
        rgb += c["cream"] * (st["united"] * power)[:, None]
    elif power > 0.02:
        if look == "answer":
            d = g.gaps[:, st["answer"]]
        elif agree:  # all four arrowheads point up, or down
            row = [2, 3, 6, 7] if round_ % 2 else [0, 1, 4, 5]
            d = g.gaps[:, row].min(axis=1)
        else:
            d = g.gaps[:, st["arrow"]]
        arm = 0.14 + 0.22 * h.level + 0.10 * np.exp(-st["flip"] / 0.3)
        if agree and look != "answer":
            arm = min(arm, 0.27)
        tail = arm + 0.07
        shape = np.where(d < arm, 1.0, np.where((d > tail) & (d < tail + 0.07), 0.6, 0.0))
        rgb *= (1 - 0.9 * np.minimum(1, power) * (d < tail + 0.12))[:, None]
        rgb += c["cream"] * (shape * power)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
