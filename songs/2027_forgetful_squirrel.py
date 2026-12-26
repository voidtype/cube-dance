"""A squirrel who thinks it's all his. One russet dash with a big round tail bolts up a post, over the roof and
down the next with an acorn, stops dead in a floor corner, pats it down, and shoots a glance along the
floor to the left and the right. Every "my" is a pat: a gold ring that thumps out of the corner he's in. Then he's off,
and all that's left is one ember in the dark where he buried it. He forgets every one.
The drop is spring. The buried corners kick up green oak shoots, lobed leaves and all, straight up the posts and
out along the roof, and he tears round between them in a panic while one springs up again under his feet every bar.
By the second drop it's autumn already, and by the third two trees have turned and two haven't; each "my" now drops a new acorn down all four trunks."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "My My My", "artist": "Armand Van Helden", "bpm": 127.52, "seconds": 182}
SWATCHES = {"russet": "#ff3a06", "acorn": "#ffc23a", "cream": "#ffe2b0", "shoot": "#35e016", "leaf": "#0c7d1c",
            "autumn": "#ff8a00"}
KNOBS = {"tail": Knob(1.0, 0.5, 1.6), "leaves": Knob(1.0, 0.2, 1.4)}
PADS = {"mine": Pad("fire", "acorn"), "sprout": Pad("fire", "shoot")}
FLOOR = (0, 1, 5, 4)      # floor corners going round


def setup(cube):
    at = Place(cube)
    side = np.array([np.where((at.quarter == at.quarter[cube.corner[c][0]]), 1, 0) for c in FLOOR], bool)
    wave = np.abs(np.sin(at.up * np.pi * 4.0 + (at.run % 2) * 0.5 * np.pi))       # oak lobes, alternate on each strip
    roof = np.abs(np.sin(at.arm * np.pi * 3.0 + (at.run % 2) * 0.5 * np.pi))
    return {"hero": Hero("voice", 280, 1200), "score": Score(), "at": at, "side": side,
            "is_post": (np.minimum(np.abs(at.x), np.abs(at.z)) > 0.68), "is_roof": at.y > 0.68, "is_floor": at.y < -0.80,
            "lobe": np.where(wave > 0.5, 1.0, 0.0).astype(np.float32), "lobe_roof": np.where(roof > 0.55, 1.0, 0.0).astype(np.float32),
            "turned": (side[0] | side[2]).astype(np.float32), "xyz": cube.xyz.astype(np.float32), "legs": [[0, 2, 0.0]], "clock": 0.0, "here": 0, "plan": [], "turn": 0,
            "buried": np.zeros(4), "pats": [], "grow": np.zeros(4), "speed": np.zeros(4), "goal": np.zeros(4),
            "crown": 0.0, "nuts": [], "patted": 9.0, "bar": 0}


def near(s, spot):
    d = s["xyz"] - np.asarray(spot, np.float32)
    return np.sqrt(np.einsum("ij,ij->i", d, d))


def render(f, rgb):
    s, h, at, c = f.state, f.state["hero"], f.state["at"], f.colour
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["legs"], s["plan"], s["pats"], s["nuts"] = [[0, 2, 0.0]], [], [], []
        s["here"], s["clock"], s["crown"] = 0, 0.0, 0.0
        s["buried"][:] = s["grow"][:] = s["goal"][:] = s["speed"][:] = 0
    spring = sc.storm > 0.5 and sc.drops > 0 or sc.storm > 0.8
    corner = f.cube.corner_xyz
    before = s["clock"]
    s["clock"] += beats
    my = f.pad["mine"].pressed or (h.note and s["patted"] > 0.3)
    s["patted"] += beats

    # --- where he runs. Always dash, stop dead, dash. -----------------------------------
    legs = s["legs"]
    if spring:                                            # no time to stop: an edge a beat, any way out
        going = 1.9 if s["clock"] % 1 < 0.62 else 0.5
        if legs[-1][2] >= 1.0:
            _, at_, _ = legs[-1]
            was = legs[-1][0]
            ways = [at_ ^ d for d in (4, 2, 1) if at_ ^ d != was]
            legs.append([at_, int(ways[int(f.cube.rng.integers(2))]), 0.0])
        still = False
    else:
        step = s["clock"] % 8                             # three beats of running, three pats, a look round
        if int(before // 8) != int(s["clock"] // 8) or (not s["plan"] and step < 0.5):
            a = legs[-1][1] & ~2
            b = a ^ (4 if (s["turn"] // 1) % 2 else 1)
            s["turn"] += 1
            s["plan"] = [[a, a | 2], [a | 2, b | 2], [b | 2, b]]
            if legs[-1][1] & 2:                           # caught on the roof when the music calmed down
                s["plan"] = s["plan"][1:]
        still = legs[-1][2] >= 1.0 and not s["plan"]
        if legs[-1][2] >= 1.0 and s["plan"]:
            legs.append([*s["plan"].pop(0), 0.0])
        going = 0.0 if still else 1.9 if s["clock"] % 1 < 0.6 else 0.35
        if legs[-1][2] >= 1.0:
            going = 0.0
            if still:
                s["buried"][FLOOR.index(legs[-1][1] & ~2)] = 1.0
    for leg in legs:
        leg[2] += beats * going
    s["legs"] = legs = [leg for leg in legs if leg[2] < 1.7 or leg is legs[-1]][-4:]
    a, b, gone = legs[-1]
    head = corner[a] + (corner[b] - corner[a]) * min(gone, 1.0)

    # --- spring ---------------------------------------------------------------------------
    if sc.drop:
        s["grow"][:] = 0
        s["speed"][:] = 0
        s["goal"][:] = [1, 0.45, 1, 0.45]
        s["crown"], s["bar"] = 0.0, 0
    if spring:
        if ear.beat:
            s["bar"] += 1
            s["goal"] = np.minimum(1.0, s["goal"] + 0.3)
            if sc.scene % 2:                              # two tall and two saplings, swapping over
                s["goal"][(s["bar"] // 8 % 2)::2] = 0.3
            s["speed"] += 1.1 * (s["grow"] > 0.6)         # every kick jolts them
        if f.pad["sprout"].pressed or (ear.beat and s["bar"] % 4 == 0 and s["bar"] > 7):
            k = FLOOR.index(b & ~2)                       # right under his feet
            s["grow"][k], s["speed"][k], s["goal"][k] = 0.0, 5.0, max(0.3, s["goal"][k])
        s["crown"] = min(1.0, s["crown"] + beats / 8)
    else:
        s["goal"][:] = 0
        s["crown"] = max(0.0, s["crown"] - beats / 2)
        if f.pad["sprout"].pressed:
            s["speed"] += 6
    step = min(beats, 0.1)
    s["speed"] += step * (26 * (s["goal"] - s["grow"]) - 4.5 * s["speed"])
    s["grow"] = np.clip(s["grow"] + step * s["speed"], 0, 1.25)
    if s["grow"].max() > 0.03:
        # The second time it's autumn, and after that half the wood has turned and half hasn't
        old = {0: 0.0, 1: 0.0, 2: 1.0}.get(sc.drops, s["turned"])
        old = np.broadcast_to(np.float32(old), (at.n,))[:, None]
        top = c["shoot"] * (1 - old) + c["autumn"] * old
        low = c["leaf"] * (1 - old) + c["russet"] * 0.6 * old
        tall = s["grow"] @ s["side"].astype(np.float32)
        below = tall - at.up
        tip = np.clip(1 - np.abs(below - 0.07) * 11, 0, 1) * (tall > 0.05) * (tall < 1.12)
        up = np.clip(below * 40, 0, 1) * s["is_post"] * (tall > 0.03)
        leafy = up * (0.16 + 0.84 * s["lobe"]) * (0.55 + 0.4 * ear.thump + 0.5 * tip)
        wide = s["crown"] * (0.72 + 0.2 * np.sin(s["clock"] * np.pi / 8)) * (tall > 0.8)
        crown = s["is_roof"] * ~s["is_post"] * (at.arm < wide) * (0.12 + 0.88 * s["lobe_roof"]) * (0.65 + 0.3 * ear.thump)
        lit = (leafy + crown) * f.knob["leaves"] * (1 - 0.45 * h.shine)
        rgb += low * (lit * (1 - at.up))[:, None] + top * (lit * (0.3 + 0.7 * at.up) + 0.9 * tip * up)[:, None]

    # --- what he's buried, and forgotten ------------------------------------------------
    if s["buried"].any():
        for k, w in enumerate(s["buried"]):
            if w > 0.02:
                d = near(s, corner[FLOOR[k]])
                rgb += c["autumn"] * (np.clip(1.6 - d / 0.13, 0, 1) * 0.4 * w * (0.7 + 0.3 * np.sin(s["clock"] * 0.8 + 2 * k)))[:, None]
        if spring:
            s["buried"] *= np.exp(-beats / 2)
    rgb *= sc.light

    # --- him ------------------------------------------------------------------------------
    show = sc.hero_light
    for a_, b_, g in legs:
        idx, along = f.cube.route(a_, b_)
        behind = g - along
        streak = np.clip(behind * 40, 0, 1) * np.clip(1 - behind / 0.55, 0, 1)
        rgb[idx] = rgb[idx] * (1 - np.clip(streak * 2, 0, 1))[:, None] + c["russet"] * (streak * show)[:, None]
    # the tail: a round brush held up behind, flicking
    back = max(0.0, min(gone, 1.0) - 0.20)
    puff = corner[a] + (corner[b] - corner[a]) * back
    lift = np.array([0, 0.20 + 0.10 * np.sin(s["clock"] * np.pi * 2) * still, 0]) if not still else np.array([0, 0.42 + 0.06 * np.sin(s["clock"] * np.pi * 4), 0])
    size = (0.34 + 0.05 * ear.thump) * f.knob["tail"] * f.size
    d = near(s, puff + lift)
    hair = np.clip((size - d) * 25, 0, 1) * (0.65 + 0.35 * at.grain)
    rgb *= (1 - hair)[:, None]
    rgb += c["russet"] * (hair * show * 0.95)[:, None]
    face = np.clip(1.5 - near(s, head) / 0.10, 0, 1)
    rgb += c["cream"] * (face * show)[:, None]

    # --- mine, mine, mine -------------------------------------------------------------------
    tick = int(before) != int(s["clock"])
    if my or (still and tick and h.held < 0.1 and s["clock"] % 8 < 6.5 and f.energy > 0.08):
        s["patted"] = 0.0
        s["pats"] = s["pats"][-2:] + [[0.0, head.copy()]]
        if spring and sc.drops > 1:
            s["nuts"] = s["nuts"][-2:] + [1.15]
    for pat in s["pats"]:
        pat[0] += beats
        if pat[0] < 1.3:
            d = near(s, pat[1])
            r = 0.95 * (1 - np.exp(-pat[0] * 3.2))
            ring = np.clip(1.5 - np.abs(d - r) / 0.07, 0, 1) + np.clip(1.5 - d / 0.16, 0, 1)
            rgb += c["acorn"] * (ring * show * np.exp(-pat[0] / 0.55) * 1.1)[:, None]
    s["pats"] = [p for p in s["pats"] if p[0] < 1.3]
    for i, y in enumerate(s["nuts"]):                      # new acorns down every trunk
        s["nuts"][i] = y - beats * (0.45 + 0.9 * (1.15 - y))
        rgb += c["cream"] * (np.clip(1.6 - np.abs(at.up - y) / 0.035, 0, 1) * s["is_post"] * show)[:, None]
    s["nuts"] = [y for y in s["nuts"] if y > -0.05]

    # Left... right... nobody saw
    if still and s["clock"] % 8 > 6:
        t = s["clock"] % 8 - 6
        way = 4 if t < 1 else 1
        idx, along = f.cube.route(b, b ^ way)
        look = np.sin(np.pi * np.clip(t % 1 * 1.1, 0, 1)) * 0.75
        rgb[idx] += c["cream"] * (np.clip(1.5 - np.abs(along - look) / 0.035, 0, 1) * show)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
    f.light("mine", c["acorn"], 0.3 + 0.7 * h.level)
