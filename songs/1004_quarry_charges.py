"""Quarry charges. The front of the cube is a pale limestone face, cut in level beds of stone. A line of red
charges along its foot counts off the beats, and every sung note opens a molten crack that climbs a front post
and runs along the lip. On the drop the base is blown away, the face hangs whole for a beat, then slumps into a
skirt of dust. From there slabs of rock fall through the frame on the beat, each landing in a splash of dust, and
every eight bars the whole face peels off slantwise instead. The second drop peels from both ends at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bring You Down Feat. George Maple", "artist": "Flume", "bpm": 170.0, "seconds": 278}
SWATCHES = {"stone": "#ffe3b0", "dust": "#c07a35", "charge": "#ff1408", "molten": "#ff6a10", "dusk": "#23408c"}
BEDS = 7
PAINTS = tuple(SWATCHES)


def setup(cube):
    at = Place(cube)
    at.x, at.y, at.z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    x, y, z = at.x, at.y, at.z
    rng = cube.rng
    front = np.clip((z - 0.55) * 8, 0, 1)
    # Beds of stone that dip slightly, each its own shade, with a dark joint between
    level = (y + 0.22 * x + 1.22) / 2.44 * BEDS
    bed = np.clip(level.astype(int), 0, BEDS - 1)
    shade = np.array([.9, .12, 1, .1, .7, .15, 1])[bed] * (level % 1 > 0.2)
    # Cracks climb a front post, then cross the lip to the other
    ways = []
    for a, b, c in ((1, 3, 7), (5, 7, 3)):
        up, go = cube.route(a, b)
        over, on = cube.route(b, c)
        ways.append((np.concatenate((up, over)), np.concatenate((go, on + 1)).astype(np.float32)))
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "at": at, "front": front.astype(np.float32), "skew": (0.55 * y).astype(np.float32),
            "sides": (0.09 + 0.91 * front).astype(np.float32), "bed": bed, "shade": shade.astype(np.float32), "ways": ways,
            "holes": np.linspace(-0.96, 0.96, 8), "order": rng.permutation(8), "beat": 0, "slabs": [], "blasts": [],
            "cracks": [], "jolt": np.zeros(BEDS), "dust": 0.0, "peel": 9.0, "side": 1, "n": 0, "drift": 0.0, "voice": 0.0}


def render(f, rgb):
    m, c = f.state, f.colour
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z = g.x, g.y, g.z
    if f.discontinuity:
        m["slabs"], m["blasts"], m["cracks"] = [], [], []
        m["peel"], m["dust"] = 9.0, 0.0
    alive = min(1.0, 3 * f.energy)
    busy = float(np.clip(max(s.storm, 1.25 * s.drive - 0.15), 0, 1))
    storm = s.storm
    after = s.since
    narrow = 0.3 + 0.7 * np.clip(s.togo / 12, 0, 1)  # the build goes quiet and dark

    paint = {name: np.zeros(g.n, np.float32) for name in PAINTS}  # one layer of light for each colour

    def add(name, amount, much=1.0):
        paint[name] += amount * np.float32(much)

    # What each hit does
    peeling = s.scene % 2 == 1 and storm > 0.4
    if ear.beat:
        m["beat"] += 1
        if busy > 0.35 and after > 3.5 and m["beat"] % 2 == 0:
            if peeling:
                m["peel"], m["side"] = 0.0, -m["side"]
            else:
                m["n"] += 1
                m["slabs"] = m["slabs"][-3:] + [[0.0, 0.42 if m["n"] % 2 else -0.42, False]]
    if ear.snap and busy > 0.3:
        m["n"] += 1
        m["blasts"] = m["blasts"][-2:] + [[0.0, m["holes"][m["order"][m["n"] % 8]]]]
        m["jolt"][(m["n"] * 4) % BEDS] = 1.0
    m["jolt"] *= np.exp(-beats / 0.9)
    m["dust"] *= np.exp(-beats / 2.2)
    m["drift"] += beats * 0.15
    m["peel"] += beats

    # The face itself. In the last moment before it falls it is one clean pale wall.
    hang = after < 1.0
    fall = 0.0 if after > 5 or hang else 0.13 * (after - 1) ** 2.2
    glow = 0.20 + 0.10 * ear.voice + 0.16 * busy + 0.10 * ear.rumble * busy
    wall = m["shade"] * (glow + 0.8 * m["jolt"][m["bed"]] * (0.4 + 0.6 * busy))
    if hang:
        add("stone", (y > -0.45) * m["sides"], 1.1)
    elif after < 5:
        top = 1.15 - fall
        slump = (y + 0.22 * x < top) * m["shade"]
        add("stone", slump * m["sides"], 0.8)
        m["dust"] = max(m["dust"], min(1.0, 0.45 * (after - 0.6)))
    else:
        add("stone", wall * m["front"], alive * narrow)
    # Dusk behind the rock while the song is quiet
    add("dusk", (1 - m["front"]) * (0.05 + 0.4 * (y > 0.7)), alive * (1 - busy) * narrow)

    # Slabs of rock drop through the frame and land in dust
    for one in m["slabs"]:
        one[0] += beats
        high = 1.15 - 0.62 * one[0] ** 2
        if high < -0.95 and not one[2]:
            one[2] = True
            m["dust"] = 1.0
        if high > -1.4:
            gap = np.abs(y - high - one[1] * x)
            add("stone", np.clip((0.2 - gap) * 14, 0, 1) * m["sides"], 1.15 * max(busy, 0.4))
    m["slabs"] = [o for o in m["slabs"] if o[0] < 2.3]

    # The face peels away behind a slanting edge
    if m["peel"] < 2.4:
        gone = -1.7 + 2.0 * m["peel"]
        place = m["side"] * x + m["skew"]
        if s.drops % 2 == 0:
            place = 1.35 - 1.7 * np.abs(x) + m["skew"]
        behind = gone - place
        sheet = np.clip(behind * 12, 0, 1) * np.clip(1.5 * (0.95 - behind), 0, 1)
        add("stone", sheet * m["sides"], 1.1 * busy)
        add("charge", np.clip(1 - np.abs(behind) * 7, 0, 1) * m["sides"], 1.2 * busy)
        if m["peel"] > 1.4:
            m["dust"] = max(m["dust"], 0.75)

    # Dust: a ragged skirt round the foot, thrown up by each landing
    ragged = 0.75 + 0.25 * np.sin(5 * x + 3 * z + 6 * m["drift"]) * np.sin(4 * z - 5 * m["drift"])
    tall = (0.04 + 0.08 * ear.rumble + 0.5 * m["dust"]) * ragged
    skirt = np.clip((tall - (y + 1)) * 7, 0, 1)
    grit = 0.45 + 0.55 * np.square(np.sin(6.283 * (g.grain + m["drift"] * (0.4 + g.grain))))
    add("dust", skirt * grit * m["sides"], busy * (0.55 + 0.6 * m["dust"]))

    # A charge going off: a shell of red light opening from its hole
    for one in m["blasts"]:
        one[0] += beats
        r = 0.25 + 1.0 * one[0]
        far = np.sqrt(np.square(x - one[1]) + np.square(y + 1) + np.square(z - 1))
        add("molten", np.clip(1.6 - np.abs(far - r) * 7, 0, 1), np.exp(-one[0] / 0.8) * busy)
    m["blasts"] = [o for o in m["blasts"] if o[0] < 2.6]

    # The charges, counting off along the foot
    count = m["beat"] % 8
    foot = (y < -0.72) * (z > 0.72)
    for i, hole in enumerate(m["holes"]):
        if i <= count:
            spot = np.clip((0.13 - np.abs(x - hole)) * 20, 0, 1) * foot
            add("charge", spot, alive * (1.3 if i == count else 0.75) * (1 - 0.4 * storm))
            if i == count:
                add("stone", spot, 0.8 * alive * ear.thump)

    m["voice"] += (h.shine - m["voice"]) * (1 - np.exp(-beats / 0.3))
    rgb += np.stack([paint[k] for k in PAINTS], 1) @ np.stack([c[k] for k in PAINTS])
    rgb *= (1 - 0.35 * m["voice"] * (1 - 0.5 * busy)) * s.light

    # The voice: a molten crack up a post and over the lip
    if h.note and (not m["cracks"] or m["cracks"][-1][0] > 0.45):
        last = m["cracks"][-1][1] if m["cracks"] else 1
        m["cracks"] = m["cracks"][-2:] + [[0.0, 1 - last]]
    for i, one in enumerate(m["cracks"]):
        one[0] += beats * 0.8
        idx, along = m["ways"][one[1]]
        behind = one[0] - along
        seam = np.clip(behind * 14, 0, 1) * np.exp(-np.maximum(behind, 0) / 0.55)
        jag = 0.6 + 0.4 * np.sign(np.sin(46 * along + 3 * np.sin(17 * along)))
        level = alive * s.hero_light * (0.55 + 0.6 * h.level)
        rgb[idx] += c["molten"] * (seam * jag * level * 1.3)[:, None]
        rgb[idx] += c["stone"] * (np.clip(1 - np.abs(behind - 0.07) * 9, 0, 1) * level * 1.3)[:, None]
    m["cracks"] = [o for o in m["cracks"] if o[0] < 3.4]
