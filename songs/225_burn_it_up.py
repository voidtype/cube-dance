"""Burn It Up: the cube is a powder trail. One white-hot fuse tip eats along all twelve edges in a single
unbroken line, spitting a sparkler burst on every note of the hook, and the edge behind it catches fire,
gutters and goes to charcoal. Before the first drop a slow tilted sheet of red heat cuts right through the
frame, orange at its heart, and leaves embers glowing all round the cube behind it.
Drop one: the tip reaches the keg, that corner's three edges go up white against the opposite corner's
in orange, and the burn forks at every corner, racing across to blow the far one. Then four pilots hunt.
Drop two is a gas hob: a burning ring round the floor that the hook lights edge by edge, and hard blue jets
that leave a different post on each beat, later two at a time, and run on along the top. Then gas leaks: a cold blue line climbs the cube in the dark.
Drop three lights it: an orange fireball and a blue one, white where they overlap. Fuses burn from both ends,
the fork comes back, and at the end the two fireballs ride the pilots, turning white wherever they meet."""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Score, turned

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
    x, y, z = cube.xyz.T
    height = ((y - y.min()) / (y.max() - y.min())).astype(np.float32)
    floor = height < 0.155
    side = np.where(np.abs(x) > np.abs(z), np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    post = (np.abs(x) > 0.68 * x.max()) & (np.abs(z) > 0.68 * z.max()) & ~floor
    return {
        "height": height, "floor": np.flatnonzero(floor), "side": side[floor], "hob": 0, "flash": -1,
        "posts": [np.flatnonzero(post & ((x > 0) == a) & ((z > 0) == b)) for a, b in ((1, 1), (0, 0), (1, 0), (0, 1))],
        "top": np.flatnonzero(height > 0.845), "roof": [
            int(np.argmin(np.abs(cube.corner_xyz - [a * 1.3, 1.3, b * 1.3]).sum(axis=1)))
            for a, b in ((1, 1), (-1, -1), (1, -1), (-1, 1))],
        "woke": np.full(cube.n, 99, np.float32),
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
        st["woke"][:] = 99.0
        st["blasts"].clear()
        st["spit"] = 9.0
    go = 0.0 if f.freeze else beats * (-1 if f.reverse else 1)
    st["clock"] += go
    st["age"] += abs(go)
    st["woke"] += abs(go)
    st["spit"] += beats
    st["blasts"] = [[at, r + 1.0 * beats, hue] for at, r, hue in st["blasts"] if r < 3.4]
    storm = s.storm > 0.6
    calm = s.calm > 6
    act = (s.drops - 1) % 3 if s.drops else 0
    if s.drop:
        st["keg"] = st["way"][int(round(st["p"])) % 16]
        st["p"] = float(round(st["p"]))
        st["q"], st["front"] = st["p"] + 16.0, -0.75  # the fork sets off a beat later
        st["age"][:] = 99.0
        st["blasts"] = []
        st["flash"] = st["keg"]  # the corner this drop goes off in
    if h.note:
        st["hob"] += 1
        st["spit"] = 0.0

    # --- the burn: which lights have just been reached
    tips, hue, forked, hob = [], [], False, False
    if storm:
        mode = (max(0, s.scene) + (2 if act == 2 else 0)) % 3
        if mode != st["mode"]:
            st["mode"], st["q"], st["front"] = mode, st["p"] + 16.0, 0.0
        if mode == 0 and act == 1:
            hob = True
        elif mode == 0:  # forks at every corner until the tips meet
            forked = True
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
        if ear.snap and not hob:  # a dead edge goes up again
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
    burn = f.knob["burn"] * (2.5 if storm else 1.6 if calm else 4.5)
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
    ember = (lump < 0.10) * (age > burn * 0.6) * (age < 60) * breath
    heated = not storm and act == 0 and (calm or (not s.drops and s.opened >= 32))
    if heated:  # a tilted sheet of heat cuts through the frame, and what it touched glows on behind it
        sheet = np.abs(turned(st["xyz"], st["clock"] * 0.07, 0.75, 0.3)[:, 1] - 1.1 * np.sin(st["clock"] * 0.13))
        near = min(1.0, s.togo / 8)  # it thins to nothing as the fuse nears the keg
        st["woke"][sheet < 0.2 * near] = 0.0
        ember = np.maximum(ember, (lump < 0.34) * np.clip(1.2 - st["woke"] / 20, 0, 1) * (0.6 + 0.4 * breath) * near)
        cut = sheet < 0.2 * near
        rgb[cut] = c["coal"] * 0.9
        rgb[sheet < 0.07 * near] = c["flame"] * 0.9
        ember[cut] = 0
    elif calm:  # gas: a cold line climbs, with slivers of blue hanging under it
        under = 0.17 + 0.68 * min(1.0, s.calm / 56) - st["height"]
        rgb += c["gas"] * ((under > 0) * (lump > 0.86) * (0.25 + 0.35 * breath))[:, None]
        rgb[np.abs(under) < 0.018 + 0.012 * h.level] = c["gastip"] * 0.8
        ember = ember * (under < 0)
    rgb += c["coal"] * (ember * (0.75 if calm or heated else 0.3 if not storm else 0.1))[:, None]

    # --- the keg: a hard shell that puts everything inside it out
    for at, r, tint in st["blasts"]:
        gap = np.sqrt(np.square(st["xyz"] - at).sum(axis=1))
        size = 0.4 + r * 1.2
        if r < 2.0:
            rgb[(gap < size - 0.3) & (gap > 0.8)] *= 0.12
        shell = (np.abs(gap - size) < 0.2) * max(0.0, 1 - (r / 3.4) ** 2)
        core = (gap < 0.8) * np.exp(-r * 1.1)
        rgb += (c["flame"] * (1 - tint) + c["gastip"] * tint) * shell[:, None]
        rgb += (c["tip"] * (1 - tint) + c["gastip"] * tint) * core[:, None]

    # --- what each drop looks like
    t = s.since
    if storm and act == 0 and t < 4:  # the keg's three edges and the far corner's, each eaten from its corner
        near, away = st["far"][st["flash"]], st["far"][st["flash"] ^ 7]
        rgb[(near < 1.03) & (near >= (t - 1) / 1.2)] = c["tip"] if t < 1 else c["flame"]
        rgb[(away < 1.03) & (away >= t - 1)] = c["flame"]
    elif forked and t >= 4 and 0 <= st["front"] < 1.03:  # a blown corner's edges burn solid until the fork eats them
        near = st["far"][st["keg"]]
        rgb[(near < 1.03) & (near >= st["front"])] = c["flame"]
    if hob:
        fresh = t < 1
        ring = st["side"] == st["hob"] % 4  # each note of the hook moves the hot edge round the ring
        last = st["side"] == (st["hob"] + 2) % 4  # once it's caught, only the edge facing the hot one burns blue
        rgb[st["floor"][last | (t < 8)]] = c["gas"] * (0.3 + 0.3 * ear.thump)
        rgb[st["floor"][ring | fresh]] = c["gastip"] * (1.0 if fresh else 0.45 + 0.55 * np.exp(-st["spit"]))
        for k, post in enumerate(st["posts"]):
            up, late = st["height"][post], t - 1 - (k if t < 16 else k // 2 * 2)  # then in pairs
            if fresh:
                rgb[post[up < 0.8]] = c["gas"]
                rgb[post[(up > 0.45) & (up < 0.8)]] = c["gastip"]
            elif late >= 0:
                late %= 4
                head, tail = 0.5 + 0.6 * late, 0.55 * (late - 0.4)
                on = (up < head) & (up > tail)
                rgb[post[on]] = c["gas"]
                rgb[post[on & (up > head - 0.3)]] = c["gastip"]
                run = (late - 0.7) * 0.9  # over the top and away along both edges
                along = st["far"][st["roof"][k]][st["top"]]
                on = (along < min(run, 1.05)) & (along > run - 0.65)
                rgb[st["top"][on]] = c["gas"]
                rgb[st["top"][on & (along > run - 0.25)]] = c["gastip"]
    balls = None
    if storm and act == 2 and t < 6:  # two fireballs in neighbouring corners: they burn out from the inside
        size = 2.05 + 0.08 * t
        balls = [(st["corner"][st["flash"] ^ k], size, max(0.0, t - 1.5) * 0.58) for k in (0, 4)]
    elif storm and act == 2 and s.scene >= 2 and len(tips) > 1:  # and later they ride the tips
        size = 0.75 + 0.3 * ear.thump
        balls = [(tips[0], size, 0.0), (tips[1], size, 0.0)]
    if balls:
        a, b = ((gap < size) & (gap >= core) for gap, size, core in (
            (np.sqrt(np.square(st["xyz"] - at).sum(axis=1)), size, core) for at, size, core in balls))
        rgb[a], rgb[b] = c["flame"], c["gas"]
        rgb[a & b] = c["tip"]
        if t < 1:  # white-hot as they go off, with the overlap in orange, then the colours swap over
            rgb[a], rgb[b], rgb[a & b] = c["tip"], c["gastip"], c["flame"]
    rgb *= s.light

    # --- the tips, and the sparks they spit on each note
    heat = min(1.0, 4 * f.energy) * s.hero_light
    new = np.flatnonzero(white)
    rgb[new] += (c["tip"] * (1 - blue[new]) + c["gastip"] * blue[new]) * (
        white[new] * (0.9 if storm else 0.55) * heat)[:, None]
    flick = st["noise"][(st["each"] + int(st["clock"] * 8) * 977) % 4096]
    if forked:  # the fork's burning ends swell with the hook and spit back along the edge
        back = st["front"] - st["far"][st["keg"]]
        light = np.maximum(np.abs(back) < 0.03 + 0.08 * h.level,
                           (np.abs(back) < 0.1 + 0.35 * min(1.0, st["spit"] * 1.6)) * (flick > 0.72) * np.exp(-st["spit"] * 1.8))
        on = np.flatnonzero(light)
        light = (light[on] * heat)[:, None]
        rgb[on] = rgb[on] * (1 - 0.8 * light) + c["tip"] * light
    for at, tint in zip(tips, hue):
        gap = np.sqrt(np.square(st["xyz"] - at).sum(axis=1))
        light = np.clip(2 - gap / (0.09 + 0.07 * h.level), 0, 1)
        reach = 0.25 + 0.9 * min(1.0, st["spit"] * 1.6)
        light = light + (gap < reach) * (flick > 0.72) * np.exp(-st["spit"] * 1.8)
        paint = c["tip"] * (1 - tint) + c["gastip"] * tint
        on = np.flatnonzero(light)
        light = (np.minimum(light[on], 1) * heat)[:, None]
        rgb[on] = rgb[on] * (1 - 0.8 * light) + paint * light
