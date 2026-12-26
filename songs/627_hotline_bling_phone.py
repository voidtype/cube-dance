"""A phone left face down on a table. In the dark a thin peach glow leaks out round the bottom edge, and
each buzz shoves it a few centimetres sideways, so the light squeezes out of one side and then the other.
The drop flips it over: a tall lit rectangle swings upright on its hinge, notch at the top, with a green
and a red button at its feet. It rings, two beats at a time, and each ring goes out across the cube as a
square outline that dies before it reaches anyone. The voice fills the screen's sides. Nobody picks up,
so every eight bars it swings like a door to another side and tries there. After the second drop a lilac
phone stands opposite and rings back, always while the other one is resting.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hotline Bling", "artist": "Drake", "bpm": 135, "seconds": 267}
SWATCHES = {"peach": "#ff8a4a", "screen": "#ffd9b8", "slate": "#26324d", "lilac": "#a06bff", "answer": "#18e05a",
            "decline": "#ff1838"}
DOWN = 0
SIDES = np.array([[0, -1, 0], [0, 0, 1], [1, 0, 0], [0, 0, -1], [-1, 0, 0]], np.float32)  # face down, then upright


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    half = float(np.abs(cube.corner_xyz).max())
    return {
        "hero": Hero("voice", 230, 900), "score": Score(), "at": Place(cube), "xyz": xyz, "half": half,
        "side": DOWN, "was": DOWN, "turn": 1.0, "scene": 0, "push": np.zeros(2), "goal": np.zeros(2), "buzz": 0.0,
        "beats": 0, "rings": [], "t": 0.0, "way": 0, "shake": 0.0, "two": 0.0, "voice": 0.0, "far": 0.0,
        "ring": np.zeros(2),
    }


def turn_to(st, side):
    if side != st["side"]:
        st["was"], st["side"], st["turn"] = st["side"], side, 0.0


def sheet(xyz, half, a, b, angle):
    """Metres from a face-sized sheet as it swings on the edge between side a and side b."""
    p = xyz - half * (a + b)
    c, s = np.float32(np.cos(angle)), np.float32(np.sin(angle))
    reach = p @ (-b * c - a * s)
    return np.where(reach > -0.2, np.abs(p @ (a * c - b * s)), 9.0)


def phone(st, a, up_level, level, rgb, body, glow, c, ring, scale):
    """The upright phone on side a: a lit outline with a notch, two buttons, and the voice up its sides."""
    xyz, half = st["xyz"], st["half"]
    on = np.abs(xyz @ a - half) < 0.17
    across = np.float32([a[2], 0, -a[0]])
    u, v = xyz @ across, xyz[:, 1]
    notch = on & (v > half - 0.25) & (np.abs(u) < 0.30)
    shell = on & ~notch
    rgb += (shell * (0.42 + 0.40 * ring) * scale)[:, None] * body
    tall = on & (np.abs(u) > half - 0.25) & (np.abs(v) < half * 1.05 * up_level)
    rgb[tall] *= 0.25
    rgb += (tall * (0.35 + 0.65 * level) * scale)[:, None] * glow
    feet = on & (v < -half + 0.25)
    for where, name, size in ((-0.55, "decline", 0.18), (0.55, "answer", 0.18 + 0.12 * ring)):
        off = np.abs(u - where)
        rgb[feet & (off < size + 0.12)] = 0
        rgb += (feet & (off < size))[:, None] * c[name] * ((0.45 + 0.55 * ring) * min(1, scale))


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, xyz, half = st["hero"], st["at"], st["xyz"], st["half"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"].clear()
    st["t"] += beats
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.5
    st["voice"] += (h.level - st["voice"]) * (1 - np.exp(-beats / 0.12))

    # Which side it's on. Upright for the chorus, back on its face when the beat goes
    if s.drop:
        st["scene"], st["beats"] = 0, 0
        turn_to(st, 1 + (s.drops - 1) % 4)
    elif storm:
        if st["side"] == DOWN:
            turn_to(st, 1)
        elif s.scene != st["scene"]:
            st["scene"] = s.scene
            turn_to(st, 1 + st["side"] % 4)
    elif s.storm < 0.35 and st["side"] != DOWN:
        turn_to(st, DOWN)
    st["turn"] = min(1.0, st["turn"] + beats / (1.0 if st["was"] == DOWN else 1.6))
    st["two"] += (float(storm and s.drops >= 2) - st["two"]) * (1 - np.exp(-beats / 2))
    a = SIDES[st["side"]]
    settled = st["turn"] >= 1

    # The slate dark: a thud in the feet of the cube, a grey click in its top corners
    rgb += ((g.up < 0.12) & g.corner)[:, None] * c["slate"] * (0.9 * ear.thump * alive)
    rgb += ((g.up > 0.88) & g.corner)[:, None] * c["slate"] * (0.8 * ear.crack * alive)

    if st["side"] == DOWN:
        # Buzzing on the table: every hit skids it, and it rattles for a moment
        if ear.kick or ear.snap:
            st["way"] = (st["way"] + 1) % 4
            st["goal"] = np.array([[1, 0.3], [-0.3, 1], [-1, -0.3], [0.3, -1]][st["way"]], float)
            st["buzz"] = 1.0
        st["buzz"] *= np.exp(-beats / 0.8)
        st["push"] += (st["goal"] * (0.35 + 0.65 * st["buzz"]) - st["push"]) * (1 - np.exp(-beats / 0.12))
        rattle = 0.10 * st["buzz"] * np.sin(st["t"] * 38)
        lean = (xyz[:, 0] * (st["push"][0] + rattle) + xyz[:, 2] * (st["push"][1] - rattle)) / half
        gap = np.clip(0.42 + 0.75 * lean, 0, 1.2)          # how much light gets out on this side
        rise = np.maximum(xyz[:, 1] + half - 0.05, 0)
        leak = np.exp(-rise / (0.05 + 0.20 * gap + 0.10 * st["voice"])) * gap
        rgb += (leak * (0.42 + 0.50 * st["buzz"] + 0.30 * st["voice"]) * alive * st["turn"])[:, None] * c["peach"]

    rgb *= s.light
    ring = st["ring"]
    ring *= np.exp(-beats / 0.45)
    if storm:
        # Rings: beats 1 and 2 of each four are this phone's, 3 and 4 the other one's
        if ear.beat:
            q = st["beats"] % 4
            st["beats"] += 1
            if q < 2 and settled:
                ring[0] = 1.0
                st["rings"].append([a.copy(), 0.12, 1.0, "peach"])
            elif q >= 2 and st["two"] > 0.5 and settled:
                ring[1] = 1.0
                st["rings"].append([-a, 0.12, 1.0, "lilac"])
        light = s.hero_light
        if settled:
            fill = 0.15 + 0.85 * st["voice"]
            phone(st, a, fill, st["voice"], rgb, c["peach"], c["screen"], c, ring[0], light)
            if st["two"] > 0.05:
                phone(st, -a, 0.12 + 0.4 * ring[1], 0.5, rgb, c["lilac"], c["screen"], c, ring[1], light * st["two"])
        else:
            e = st["turn"] ** 2 * (3 - 2 * st["turn"])
            d = sheet(xyz, half, SIDES[st["was"]], a, e * np.pi / 2)
            rgb += (np.clip((0.17 - d) / 0.03, 0, 1) * light)[:, None] * c["screen"]
            rgb += ((d < 0.34) * 0.35 * light)[:, None] * c["peach"]
    keep = []
    for w in st["rings"][-5:]:
        w[1] += beats * 0.85
        w[2] *= np.exp(-beats / 1.0)
        if w[2] > 0.06 and w[1] < 2.3 and storm:
            d = np.abs(xyz @ w[0] - (half - 0.17 - w[1]))
            rgb += (np.clip(1.4 - d / 0.08, 0, 1) * w[2] * s.hero_light)[:, None] * c[w[3]]
            keep.append(w)
    st["rings"] = keep
    np.clip(rgb, 0, 1, out=rgb)
