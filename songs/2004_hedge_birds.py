"""Two birds in a hedge, copying each other's accent. One perches in a corner and says something: a lemon
zigzag scratched along the frame, a tooth for every note. The other sits in the corner furthest away and says
it back in hot pink, with one kink wrong, and that mistake goes into what the first bird says next. So it
begins as a squiggle on a single post and grows, kink by kink, into a crooked path that makes no sense.

At the drop both shout the same mangled zigzag at once from opposite corners. Then they bicker, an edge each,
beat about, go back to talking, and chase each other's tails round the cube. After the second drop they've swapped accents:
the teeth are wider, each bird's line ends in the other one's colour, and it's drawn from the tail backwards.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Talk Like That", "artist": "The Presets", "bpm": 134.98, "seconds": 221}
SWATCHES = {"lemon": "#ffe600", "pink": "#ff0f7b", "beak": "#fff8d8", "hedge": "#0a5a1e"}
KNOBS = {"teeth": Knob(3.0, 1.0, 6.0), "hedge": Knob(1.0, 0.0, 2.0)}
PADS = {"squawk": Pad("fire", "lemon"), "answer": Pad("fire", "pink")}
LOOP = [0, 1, 3, 7, 6, 4, 0]     # round six edges, never the same face twice, back where it began


def setup(cube):
    at = Place(cube)
    size = np.abs(cube.xyz)
    lean = {4: size[:, 1] - size[:, 2], 2: size[:, 0] - size[:, 2], 1: size[:, 0] - size[:, 1]}
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": at,
            "lean": {k: np.clip(x / 0.31, -1, 1).astype(np.float32) for k, x in lean.items()},
            "path": [1, 3], "said": [1, 3], "pen": 0.0, "goal": 0.0, "turn": 0, "beat": 0, "squawk": np.zeros(2),
            "round": 0.0, "shout": 9.0, "thump": 0.0, "leaf": at.grain > 0.90, "sway": 0.0, "rally": 9.0, "edge": (0, 1),
            "pulse": 0.0, "rows": 0, "into": 0.0}


def scratch(f, rgb, path, head, tail, colour, end=None, teeth=3.0, beak=1.0, loud=1.0, wide=0.32):
    """A zigzag along a path of corners, from ``tail`` to ``head`` in edges."""
    v = f.state
    for j in range(max(0, int(tail)), min(len(path) - 1, int(np.ceil(head)))):
        idx, along = f.cube.route(path[j], path[j + 1])
        u = along + j
        on = (u <= head) & (u >= tail)
        zig = 1 - 4 * np.abs((u * teeth) % 1 - 0.5)
        line = np.clip(2.2 - np.abs(v["lean"][path[j] ^ path[j + 1]][idx] - zig) / wide, 0, 1) * on
        tone = colour
        if end is not None:                          # talking like the other one by the end of the line
            tone = np.where((u > (head + tail) / 2)[:, None], end, colour)
        rgb[idx] = np.maximum(rgb[idx], tone * (line * loud)[:, None])
        if beak > 0:
            tip = np.clip(1.6 - np.abs(u - head) / 0.06, 0, 1) * beak
            rgb[idx] = np.maximum(rgb[idx], f.colour["beak"] * tip[:, None])


def misheard(rng, path, longer):
    """The same phrase with one kink wrong, and often one kink more."""
    new = list(path)
    if longer and len(new) < 7:
        new.append(new[-1] ^ int(rng.choice([4, 2, 1])))
        if len(new) > 2 and new[-1] == new[-3]:
            new[-1] = new[-2] ^ int(rng.choice([b for b in (4, 2, 1) if new[-2] ^ b != new[-3]]))
    if len(new) > 3:                                 # swap two turns: same start, same end, wrong way there
        k = int(rng.integers(1, len(new) - 1))
        new[k] = new[k - 1] ^ new[k] ^ new[k + 1]
    return new


def render(f, rgb):
    v, c, h, g, rng = f.state, f.colour, f.state["hero"], f.state["at"], f.cube.rng
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v.update(path=[1, 3], said=[1, 3], pen=0.0, goal=0.0, turn=0, beat=0, rows=0, into=0.0)
    # The first row starts at the drop, or after eight bars of talk if the beat has been there all along
    v["into"] += beats
    row = s.drop or v["rows"] == 0 and s.opened >= 32 and ear.beat and s.storm > 0.6 and s.togo > 90
    if row:
        v["rows"] += 1
        v["into"] = 0.0
    storm = v["rows"] > 0 and s.storm > 0.45
    scene, second = int(v["into"] / 32 + 0.01) % 4, v["rows"] > 0 and v["rows"] % 2 == 0
    v["thump"] = max(ear.thump, v["thump"] * np.exp(-f.dt / 0.12))
    v["pulse"] = 1.0 if h.note else v["pulse"] * np.exp(-f.dt / 0.18)
    v["shout"] += beats
    v["rally"] += beats
    v["sway"] += beats
    if row:
        while len(v["path"]) < 6:
            v["path"] = misheard(rng, v["path"], True)
        v.update(shout=0.0, beat=0)
        v["squawk"][:] = 1
    for i, pad in enumerate(("squawk", "answer")):
        if f.pad[pad].pressed:
            v["squawk"][i] = 1
            v["pulse"] = 1.0
    if ear.beat:
        v["beat"] += 1
    here, far = c["lemon"], c["pink"]
    teeth = f.knob["teeth"] * (0.5 if second else 1)
    hedge = v["leaf"] * (np.sin(v["sway"] * 0.8 + g.lane * 40) > 0.2) * (g.y < 0.1)
    rgb += c["hedge"] * (hedge * (0.55 * f.knob["hedge"] * (0.25 if storm else 1.0)))[:, None]
    loud = 0.62 + 0.45 * v["pulse"]
    if storm:
        loud = max(loud, 0.72 + 0.4 * v["thump"], 1.25 - 0.1 * v["into"])
    mine = v["path"]
    yours = [p ^ 7 for p in mine]
    ends = (far, here) if second else (None, None)

    if not storm or scene == 2:
        # Call for four beats, answer for four. The line is drawn a tooth at a time, by the notes
        say = v["said"]
        if ear.beat and v["beat"] % 4 == 0:
            v["turn"] ^= 1
            if v["turn"]:
                v["said"] = misheard(rng, mine, v["beat"] % 16 == 4)
            else:
                v["path"] = v["said"] = list(v["said"])
                if v["beat"] % 64 == 0 and len(v["path"]) > 5:
                    v["path"] = v["said"] = v["path"][:3]   # lost for words: back to something short
            v["pen"] = v["goal"] = 0.0
            say = v["said"]
        legs = len(say) - 1
        if h.note:
            v["goal"] += max(1 / 3, legs / 6)
            v["squawk"][v["turn"]] = 1
        v["goal"] = min(legs, max(v["goal"], legs * ((v["beat"] % 4) + f.audio.beat - 0.6) / 3.0))
        v["pen"] += (v["goal"] - v["pen"]) * (1 - np.exp(-f.dt / 0.045))
        if v["turn"]:
            scratch(f, rgb, [p ^ 7 for p in say], v["pen"], 0, far, None, teeth, 1.0, loud)
        else:
            scratch(f, rgb, say, v["pen"], 0, here, None, teeth, 1.0, loud)
        # What was just said hangs in the air a moment, darker
        fade = max(0.0, 1 - ((v["beat"] % 4) + f.audio.beat) / 1.5)
        if fade > 0:
            old = mine if v["turn"] else [p ^ 7 for p in mine]
            scratch(f, rgb, old, len(old) - 1, 0, here if v["turn"] else far, None, teeth, 0, 0.5 * fade)
    elif scene == 0:
        # Both at once, the same nonsense. Four beats a shout, and a new kink every eight
        if ear.beat and v["beat"] % 4 == 0 and v["shout"] > 1:
            v["shout"] = 0.0
            if v["beat"] % 8 == 0:
                v["path"] = mine = misheard(rng, mine, len(mine) < 6)
                yours = [p ^ 7 for p in mine]
            v["squawk"][:] = 1
        legs, k = len(mine) - 1, v["shout"]
        wide = 0.40 + 0.35 * np.exp(-v["into"] / 4)
        head, tail = legs * min(1.0, k / (0.4 if v["into"] < 1 else 1.0)), legs * float(np.clip((k - 2.8) / 1.2, 0, 1))
        if second:
            head, tail = legs - tail, legs - head
        scratch(f, rgb, mine, head, tail, here, ends[0], teeth, k < 1.2, loud, wide)
        scratch(f, rgb, yours, head, tail, far, ends[1], teeth, k < 1.2, loud, wide)
    elif scene == 1:
        # Bickering: an edge each, turn about, further round every time
        if ear.beat:
            v["turn"] ^= 1
            at = v["edge"][1]
            v["edge"] = (at, at ^ (4, 2, 1)[v["beat"] // 2 % 3])
            v["rally"] = 0.0
            v["squawk"][v["turn"]] = 1
        a, b = v["edge"]
        far_side = 7 if v["turn"] else 0
        head = min(1.0, v["rally"] * 4)
        scratch(f, rgb, [a ^ far_side, b ^ far_side], head, 0, far if v["turn"] else here, None, teeth, 1, 1.0)
        scratch(f, rgb, [a ^ 7 ^ far_side, b ^ 7 ^ far_side], 1, min(1.0, v["rally"] * 1.6),
                here if v["turn"] else far, None, teeth, 0, 0.7)
    else:
        # Round and round after each other's tails
        v["round"] = (v["round"] + beats * (0.55 + 0.5 * v["pulse"]) * (-1 if second else 1)) % 6
        for start, tone, end in ((0, here, ends[0]), (3, far, ends[1])):
            head = (v["round"] + start) % 6 + 6
            scratch(f, rgb, LOOP + LOOP[1:], head, head - 1.9, tone, end, teeth, 1, loud)
            if head > 11.9 or head < 7.9:
                scratch(f, rgb, LOOP + LOOP[1:], head - 6, max(0, head - 7.9), tone, end, teeth, 1, loud)

    # The birds themselves: the corner each one's speaking from opens like a beak
    v["squawk"] *= np.exp(-f.dt / 0.22)
    for i, (perch, tone) in enumerate(((mine[0], here), (mine[0] ^ 7, far))):
        idx = f.cube.corner[perch]
        gape = np.abs(f.cube.xyz[idx, 1] - f.cube.corner_xyz[perch, 1] * 0.88) < 0.03 + 0.17 * v["squawk"][i]
        rgb[idx] = np.maximum(rgb[idx], tone * (gape * (0.25 + 0.9 * v["squawk"][i]))[:, None])
    rgb *= max(s.light, 0.0) if storm else s.hero_light
