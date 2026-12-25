"""IJDK: a machine that shrugs. I just don't know, so nothing on the cube agrees, until it all does.

Four looks. REELS: the posts are fruit-machine reels, coloured blocks clunking up or down on the
kicks, each with its own answer, that spin, stop one by one and hit the jackpot in one colour.
SIGNPOSTS: dashes with a sharp front march along the edges, every edge pointing its own way, then
all the same way. THE QUESTION MARK: in the breakdown a line draws a big ? on one side of the cube,
hook, stem and a dot that hops on the beat (its twin on the far side), and then wonders round to the next.
THE ARROWHEAD: the bass (the hero) is a cream chevron, a corner with its three arms, that points
somewhere else on every growl. "There? No, there."

The intro is one lonely reel of thin outlines, then more that disagree, but never all four. The first
drop is the jackpot: all four reels solid in one colour, and coins roll out of the corners. The second
drop is THE ARGUMENT: one corner claims the answer with its three whole edges, a rival corner grows a
beat at a time in another colour, and where the two overlap is a third. The claim's own post and the
one opposite it stay solid, so every side of the cube can see who is talking. Then it goes dark, the rival has
won, and the next doubt starts. Later they argue twice as fast, and it ends on the biggest jackpot.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers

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
        "pull": 0.0, "chosen": -1, "rival": 5, "moved": np.zeros(4, bool),
        "loud": 0.0, "storming": False,
        # The posts with their corner pieces, and which one each corner stands on
        "column": (g.post | g.corner) & (np.minimum(1 - np.abs(g.x), 1 - np.abs(g.z)) < 0.12),
        "stands": (np.arctan2(cube.corner_xyz[:, 2], cube.corner_xyz[:, 0]) / (np.pi / 2) % 4).astype(int),
        "coins": Walkers(cube, 4), "xyz": np.stack((g.x, g.y, g.z), 1),
    }


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    g, h, rng = st["at"], st["hero"], st["rng"]
    s = st["score"].follow(f, h)
    ear, db = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(beats=0.0, asked=0.0, flip=9.0, storming=False)
    alive = min(1.0, 3 * f.energy)
    pal = np.stack((c["mustard"], c["pink"], c["teal"]))
    st["beats"] += db
    st["flip"] += db
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-db / 0.45)
    st["shrug"] = 1.0 if ear.snap else st["shrug"] * np.exp(-db / 0.5)
    # A bar without kicks inside a chorus isn't its end. That takes the loudness going too.
    st["loud"] += (f.energy - st["loud"]) * (1 - np.exp(-db / 3))
    st["storming"] = s.drops > 0 and (s.storm > 0.6 or st["storming"] and st["loud"] > 0.85)
    raging = st["storming"]
    now = s.since if raging else st["beats"]
    bar4 = (now + 12) % 16 if raging else now % 16  # a round of the machine. A drop lands on the jackpot.
    round_, scene = int((now + 12) // 16), int(now // 32)
    agree = raging and bar4 >= 12 or f.pad["agree"].active
    asking = (s.calm > 4 and s.opened >= 8 and not raging) or f.pad["ask"].active
    st["asked"] = st["asked"] + db if asking else 0.0

    second = s.drops % 2 == 0 and s.drops > 0
    if raging:
        look = (("argue", "signs", "argue", "reels") if second else ("reels", "signs", "reels", "signs"))[scene % 4]
    else:
        look = "ask" if asking else "signs" if s.drops or s.opened > 64 else "reels"
    if f.pad["ask"].active:
        look = "ask"
    elif f.pad["agree"].active:  # the jackpot, whatever was on
        look = "reels"

    st["united"] = None
    # --- the reels: posts of coloured blocks that clunk ---
    if look == "reels":
        if ear.beat:
            before = st["goal"].copy()
            if agree:
                st["goal"] += 1
            else:  # half of them move, not the same way
                st["goal"] += rng.integers(-1, 2, 4)
            st["moved"] = st["goal"] != before
        stopped = np.ones(4, bool)
        if raging and 8 <= bar4 < 12:
            stopped = bar4 - 8 > np.arange(4)
            st["goal"] += np.where(stopped, 0, 3.5 * db)
        if agree or raging and bar4 >= 8:
            st["goal"][stopped] = np.round(st["goal"][stopped])
        st["reel"] += (st["goal"] - st["reel"]) * (1 - np.exp(-db / 0.12))
        n = 4 if raging or agree else 1 + min(2, s.opened // 12)
        order = np.array([0, 2, 1, 3])[g.quarter]  # the second reel stands opposite the first
        spot = g.up * 3 + st["reel"][g.quarter]
        cell = np.floor(spot).astype(int)
        gap = np.abs(spot - cell - 0.5)
        sym = st["strip"][g.quarter, cell % 12]
        if agree:
            sym = np.full(len(sym), round_ % 3)
        elif raging and bar4 >= 8:
            sym = np.where(stopped[g.quarter], round_ % 3, sym)
        # Apart, blocks differ in size too. Agreed, they are one bold set.
        solid = f.pad["agree"].active or agree and raging and bar4 < 14  # the jackpot itself: whole posts, then they break into blocks
        half = 0.51 if solid else 0.40 if agree else np.array([0.42, 0.3, 0.16] if raging else [0.36, 0.2, 0.1])[sym]
        full = gap < half
        bold = np.zeros(len(gap), bool)
        if not raging and not agree:  # still wondering: outlines, and one big solid block a reel that clunks along
            bold = (cell % 3 == 1) & (gap < 0.46)
            full = bold | full & (gap > half - 0.07)
        on = full & st["column"] & (order < n)
        level = (0.72 + 0.28 * st["kick"]) if agree else 0.68 + 0.22 * st["kick"] if raging else 0.4 + 0.2 * st["kick"]
        if raging and 11.5 <= bar4 < 12:
            level = 0.0  # the breath before the jackpot
        rgb += pal[sym] * (on * np.where(bold, level + 0.3, level) * alive * k["machine"])[:, None]
        if f.pad["agree"].active:  # held by hand, it ties the posts together over the top
            tie = (g.y > 0.86) & (np.abs(g.z) > 0.86) & ~st["column"]
            rgb += pal[round_ % 3] * (tie * 0.95 * alive * k["machine"])[:, None]
        if agree and raging:  # it pays out: coins roll from the corners along the rails, later the top ones too
            rail = (st["axis"] != 1) & ~g.post & ((g.y < 0) | (now >= 64))
            coin = rail & ((g.arm * 2.5 - bar4 * 1.25) % 1.0 < (0.14 if now >= 64 else 0.22))
            rgb += pal[(round_ + 1) % 3] * (coin * 0.95 * alive * k["machine"])[:, None]

        elif raging and now >= 64:  # and the coins from last time are still rolling about, lost
            st["coins"].move(db * (0.12 + 0.35 * st["kick"]))
            lost = st["coins"].light(0.3).max(axis=1) > 0.4
            rgb *= ~lost[:, None]
            rgb += c["mustard"] * (lost * alive * k["machine"])[:, None]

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
            # A thick square gate goes the same way, a trip every four beats. Dashes inside it change colour.
            gate = np.abs(st["xyz"][:, axis] - way * (((bar4 - 8) / 4 % 1.0) * 2.5 - 1.25)) < 0.26
        else:
            e = g.edge
            phase = (st["along"] * st["way"][e] * 1.5 - st["march"][e] - e * 0.37) % 1.0
            shown = 7 if raging else 3 + min(3, s.opened // 48)
            on = (e * 7 + int(now // 8) * 5) % 12 < shown
            paint = st["paint"][e]
        head = 0.5
        dash = np.where(phase > head, 1.0, np.where(phase > head - 0.22, 0.22, 0.0))  # a hard head and a dim tail
        if half_way:  # the growl runs along the sharp ends, and no arrowhead gets in the way
            rgb += pal[(round_ + 1) % 3] * (gate * ~on * 0.9 * alive * k["machine"])[:, None]
            paint = np.where(gate, (round_ + 2) % 3, paint)
            st["united"] = on * (phase > 0.8)
        rgb += pal[paint] * (on * dash * (0.7 + 0.3 * st["kick"]) * alive * k["machine"])[:, None]

    # --- the argument: two corners each say it's them ---
    elif look == "argue":
        period = 4 if now >= 64 else 8
        turn, u = int(now // period), now % period
        if turn != st["chosen"]:  # the rival was right. A new one starts to doubt it.
            st["chosen"], was = turn, st["answer"]
            st["answer"] = st["rival"]
            st["rival"] = int(rng.choice([v for v in range(8) if v not in (st["answer"], was)]))
            st["arrow"] = st["answer"]
        st["pull"] += db * (0.35 + 0.8 * st["kick"])
        d, e = g.gaps[:, st["answer"]], g.gaps[:, st["rival"]]
        claim = d < 0.93  # a solid ball nearly as big as the edge: three edges, not the corners past them
        size = 0.0 if u < 2 else min(0.93, 0.30 + 0.13 * np.floor((u - 1) * 8 / period))
        doubt = e < size
        one = claim & ((u < 1.5) | ((d * 2.2 + st["pull"]) % 1.0 < 0.62))
        here = st["stands"][st["answer"]]
        one = (one | st["column"] & ((g.quarter == here) | (g.quarter == (here + 2) % 4))) & ~doubt
        two = doubt & ~claim & ((e * 3 + st["pull"]) % 1.0 < 0.7)
        both = claim & doubt
        # As it's claimed, the rest of the frame points at it
        shaft = ~claim & ~one & (u < 2) & (period == 8) & ((d * 2.6 + 2 * st["pull"]) % 1.0 < 0.45)
        level = (0.72 + 0.28 * st["kick"]) * alive * k["machine"] * (0.0 if u > period - 0.4 else 1.0)
        for part, tone in ((one, turn), (two, turn + 1), (both, turn + 2), (shaft, turn + 1)):
            rgb += pal[tone % 3] * (part * level)[:, None]

    # --- the question mark ---
    if look == "ask":
        turn = int(st["asked"] // 16)
        t = st["asked"] % 16
        drawn, gone = np.clip(0.15 + t / 4, 0, 1), np.clip((t - 14) / 2, 0, 1)
        sides = (turn, turn + 2)
        if f.pad["ask"].active:  # asked by hand: all four sides, whole, at once
            drawn, gone, sides = 1.0, 0.0, range(4)
        hop = 0.14 + 0.2 * max(st["kick"], ear.thump) if drawn == 1 and gone < 1 else 0.0
        for side in sides:
            path, dot, _ = st["marks"][side % 4]
            line = (path <= drawn) & (path >= gone) & (path < 2)
            tip = np.clip(1 - np.abs(path - drawn) / 0.05, 0, 1) * (drawn < 1)
            rgb += c["doubt"] * (line * 0.95 * alive)[:, None] + c["cream"] * (tip * alive)[:, None]
            rgb += c["pink"] * ((dot < hop) * alive)[:, None]

    # --- the shrug: on the snare both shoulders come up ---
    if s.drive > 0.5 and look != "argue" and not (raging and agree):
        reach = 0.42 * st["shrug"]
        side = np.abs(g.z) > 0.86 if round_ % 2 else np.abs(g.x) > 0.86
        lift = (g.y > 0.86) & side & (g.arm < 2 * reach) & (st["shrug"] > 0.15)
        rgb += c["doubt"] * (lift * 0.8 * st["shrug"] * alive)[:, None]

    rgb *= s.light

    # --- the hero: an arrowhead that can't decide ---
    if h.note and st["flip"] > 0.45:
        st["last"], st["flip"] = st["arrow"], 0.0
        if look == "argue":  # each growl takes the other side
            st["arrow"] = st["rival"] if st["arrow"] == st["answer"] else st["answer"]
        else:
            st["arrow"] = int(rng.choice([v for v in range(8) if v != st["arrow"]]))
    power = h.level * h.shine * alive * k["arrow"] * s.hero_light
    if look == "ask":
        power *= 0.5
    if look == "signs" and st["united"] is not None:
        rgb += c["cream"] * (st["united"] * power)[:, None]
    elif power > 0.02:
        if agree and look != "argue":  # all four arrowheads point up, or down
            row = [2, 3, 6, 7] if round_ % 2 else [0, 1, 4, 5]
            d = g.gaps[:, row].min(axis=1)
        else:
            d = g.gaps[:, st["arrow"]]
        arm = 0.14 + 0.22 * h.level + 0.10 * np.exp(-st["flip"] / 0.3)
        if agree and look != "argue":
            arm = min(arm, 0.27)
        tail = arm + 0.07
        shape = np.where(d < arm, 1.0, np.where((d > tail) & (d < tail + 0.07), 0.6, 0.0))
        rgb *= (1 - 0.9 * np.minimum(1, power) * (d < tail + 0.12))[:, None]
        rgb += c["cream"] * (shape * power)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
