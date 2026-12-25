"""Burn It Up: the cube is a powder trail. One white-hot fuse tip eats along all twelve edges in a single
unbroken line, spitting a sparkler burst on every note of the hook, and the edge behind it catches fire,
gutters and goes to charcoal. In the breakdown only embers breathe while the tip creeps on in the dark.
On the drop the tip reaches the keg: that corner blows a hard shell across the cube, and the burn forks at
every corner, 3 tips to 6 to 3, racing to meet and blow the far corner. Snares relight a dead edge.
Eight bars on, four pilot flames hunt each other round the trail, lurching on the beat; then it's lit from
both ends, blue against orange, and blows wherever the two tips collide. The second drop burns gas blue,
and the third opens with that collision."""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Burn It Up", "artist": "Bensley", "bpm": 174, "seconds": 158}
SWATCHES = {"tip": "#FFF0C0", "flame": "#FF6A00", "coal": "#C01000", "gas": "#0A50FF", "gastip": "#A0F0FF"}
KNOBS = {"burn": Knob(1.0, 0.5, 2.0)}
SIDE = 2.6


def trail():
    """A closed walk over every edge of the cube. The uprights are burnt twice, so it never has to jump."""
    left = {c: [c ^ 1, c ^ 4, c ^ 2, c ^ 2] for c in range(8)}
    stack, walk = [0], []
    while stack:
        here = stack[-1]
        if left[here]:
            there = left[here].pop(0)
            left[there].remove(here)
            stack.append(there)
        else:
            walk.append(stack.pop())
    return walk[:-1]


def setup(cube):
    way = trail()
    noise = cube.rng.random(4096).astype(np.float32)
    cell = np.floor(cube.xyz * 9).astype(int)
    return {
        "hero": Hero("lead", 300, 900), "score": Score(), "way": way,
        "steps": [cube.route(a, b) for a, b in zip(way, way[1:] + way[:1])],
        "xyz": cube.xyz.astype(np.float32), "corner": np.asarray(cube.corner_xyz, np.float32),
        # Along the frame from each corner, in edges: 3 is the opposite corner
        "far": [(np.abs(cube.xyz - c).sum(axis=1) / SIDE).astype(np.float32) for c in cube.corner_xyz],
        "column": (cell[:, 0] * 37 + cell[:, 2] * 101) % 509, "lift": (cube.xyz[:, 1] * 9).astype(np.float32),
        "noise": noise, "each": np.arange(cube.n) * 13,
        "coal": noise[(cell * [7, 131, 1931]).sum(axis=1) % 4096],
        "age": np.full(cube.n, 99, np.float32), "blue": np.zeros(cube.n, np.float32),
        "p": 0.0, "q": 8.0, "clock": 0.0, "front": 0.0, "keg": 0, "blasts": [], "spit": 9.0, "beat": 0, "turn": 0, "mode": 0,
    }


def eat(st, old, new, blue):
    """Burn the trail from old to new, in edges."""
    lo, hi = min(old, new), max(old, new)
    for k in range(int(np.floor(lo)), int(np.floor(hi)) + 1):
        led, far = st["steps"][k % 16]
        a, b = np.searchsorted(far, [lo - k, hi - k])
        st["age"][led[a:b]] = 0.0
        st["blue"][led[a:b]] = blue


def where(st, p):
    k = int(np.floor(p))
    a, b = st["corner"][st["way"][k % 16]], st["corner"][st["way"][(k + 1) % 16]]
    return a + (b - a) * (p - k)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["age"][:] = 99.0
        st["blasts"].clear()
        st["spit"] = 9.0
    go = 0.0 if f.freeze else beats * (-1 if f.reverse else 1)
    st["clock"] += go
    st["age"] += abs(go)
    st["spit"] += beats
    st["blasts"] = [[at, r + 1.0 * beats, hue] for at, r, hue in st["blasts"] if r < 3.4]
    storm = s.storm > 0.6
    calm = s.calm > 6
    act = (s.drops - 1) % 3 if s.drops else 0
    if s.drop:
        st["keg"] = st["way"][int(round(st["p"])) % 16]
        st["p"] = float(round(st["p"]))
        st["q"], st["front"] = st["p"] + 16.0, 0.0
        st["age"][:] = 99.0
        st["blasts"] = [[st["corner"][st["keg"]], 0.0, float(act == 1)],
                        [st["corner"][st["keg"] ^ 7], 0.0, float(act == 1)]]
    if h.note:
        st["spit"] = 0.0

    # --- the burn: which lights have just been reached
    tips, hue = [], []
    if storm:
        mode = (max(0, s.scene) + (2 if act == 2 else 0)) % 3
        if mode != st["mode"]:
            st["mode"], st["q"], st["front"] = mode, st["p"] + 16.0, 0.0
        if mode == 0:  # forks at every corner until the tips meet
            old, st["front"] = st["front"], st["front"] + 0.75 * abs(go)
            far = st["far"][st["keg"]]
            new = (far >= old) & (far < st["front"])
            st["age"][new], st["blue"][new] = 0.0, float(act == 1)
            if st["front"] >= 3:
                st["keg"] ^= 7
                st["front"] = 0.0
                st["blasts"].append([st["corner"][st["keg"]], 0.0, float(act == 1)])
        elif mode == 1:  # four pilots, an even gap apart, that lurch on the beat
            step = go * (0.35 + 1.3 * ear.thump)
            for j in range(4):
                p = st["p"] + 4 * j
                eat(st, p, p + step, float(act == 1 or j % 2))
                tips.append(where(st, p + step))
                hue.append(float(act == 1 or j % 2))
            st["p"] = (st["p"] + step) % 16
        else:  # both ends at once
            step = go * 1.0
            eat(st, st["p"], st["p"] + step, 0.0)
            eat(st, st["q"], st["q"] - step, 1.0)
            st["p"] += step
            st["q"] -= step
            if st["q"] <= st["p"]:
                st["blasts"].append([where(st, st["p"]), 0.0, 0.0])
                st["q"] = st["p"] + 16.0
            tips, hue = [where(st, st["p"]), where(st, st["q"])], [0.0, 1.0]
        if ear.snap:  # a dead edge goes up again
            st["turn"] += 1
            led, far = st["steps"][(st["turn"] * 7) % 16]
            some = led[(far > 0.15) & (far < 0.85)]
            st["age"][some], st["blue"][some] = 0.25, float(act == 1)
    else:
        pace = 0.25 if calm else 0.3 if s.opened < 32 and not s.drops else 0.5
        pace *= 1 + 1.5 * np.exp(-st["spit"] * 2)  # each note tugs it along
        if s.togo < 8:  # arrive at a corner as the drop lands
            goal = np.ceil(st["p"] + 0.3 * s.togo)
            pace = min(2.0, (goal - st["p"]) / max(s.togo, 0.3))
        eat(st, st["p"], st["p"] + go * pace, 0.0)
        st["p"] = (st["p"] + go * pace) % 16
        tips, hue = [where(st, st["p"])], [0.0]

    # --- what it leaves behind
    age, blue = st["age"], st["blue"][:, None]
    burn = f.knob["burn"] * (2.1 if storm else 1.6 if calm else 4.5)
    lit = np.flatnonzero(age < burn)
    climb = np.floor(st["lift"][lit] - st["clock"] * 4).astype(int)
    tongue = st["noise"][(climb * 61 + st["column"][lit] * 17) % 4096]
    fuel = 1 - age[lit] / burn
    fire = (tongue < 1.25 * fuel) * (0.25 + 0.75 * fuel) * (0.65 + 0.35 * max(ear.thump, 0.5 * ear.crack))
    white = np.clip(1 - age / 0.3, 0, 1)
    hot = c["flame"] * (1 - blue[lit]) + c["gas"] * blue[lit]
    rgb[lit] += hot * (fire * (0.95 if storm else 0.65))[:, None]
    # Charcoal: a few lumps glow and breathe long after the flame has gone
    lump = st["coal"]
    breath = 0.5 + 0.5 * np.sin(st["clock"] * 0.4 + lump * 90)
    ember = (lump < (0.22 if calm else 0.10)) * (age > burn * 0.6) * (age < 60) * breath
    rgb += c["coal"] * (ember * (0.75 if calm else 0.3 if not storm else 0.1))[:, None]

    # --- the keg: a hard shell that puts everything inside it out
    for at, r, tint in st["blasts"]:
        gap = np.sqrt(np.square(st["xyz"] - at).sum(axis=1))
        size = 0.4 + r * 1.2
        if r < 2.0:
            rgb[(gap < size - 0.3) & (gap > 0.8)] *= 0.12
        shell = (np.abs(gap - size) < 0.28) * max(0.0, 1 - (r / 3.4) ** 2)
        core = (gap < 0.8) * np.exp(-r * 1.1)
        rgb += (c["flame"] * (1 - tint) + c["gastip"] * tint) * shell[:, None]
        rgb += (c["tip"] * (1 - tint) + c["gastip"] * tint) * core[:, None]
    rgb *= s.light

    # --- the tips, and the sparks they spit on each note
    heat = min(1.0, 4 * f.energy) * s.hero_light
    new = np.flatnonzero(white)
    rgb[new] += (c["tip"] * (1 - blue[new]) + c["gastip"] * blue[new]) * (
        white[new] * (0.9 if storm else 0.55) * heat)[:, None]
    flick = st["noise"][(st["each"] + int(st["clock"] * 8) * 977) % 4096]
    for at, tint in zip(tips, hue):
        gap = np.sqrt(np.square(st["xyz"] - at).sum(axis=1))
        light = np.clip(2 - gap / (0.09 + 0.07 * h.level), 0, 1)
        reach = 0.25 + 0.9 * min(1.0, st["spit"] * 1.6)
        light = light + (gap < reach) * (flick > 0.72) * np.exp(-st["spit"] * 1.8)
        paint = c["tip"] * (1 - tint) + c["gastip"] * tint
        on = np.flatnonzero(light)
        light = (np.minimum(light[on], 1) * heat)[:, None]
        rgb[on] = rgb[on] * (1 - 0.8 * light) + paint * light
