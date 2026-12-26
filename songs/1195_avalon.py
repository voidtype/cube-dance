"""The Isle of Glass. A steep hill of clear facets climbs out of black water at the near corner of the cube,
one lamp turning somewhere inside it, so each bar other faces catch: pear green, honey, pale rose. Every
piano note rings out across the lake along the floor, reaches the far shore and comes back. The drop opens
the hill like a flower, petal by petal down to the water, and an apple tree is standing in the light, its
gold fruit falling upwards in twos and threes. The second time there's an orchard, and it's in blossom.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Avalon (Original Mix)", "artist": "Maduk", "bpm": 174, "seconds": 315}
SWATCHES = {"pear": "#a6e62e", "honey": "#ff9f1c", "rose": "#ff8fa6", "moon": "#d8f4ff", "lake": "#0b2f6b"}
KNOBS = {"lamp": Knob(1.0, 0.2, 1.4), "fruit": Knob(1.0, 0.2, 1.4)}
PADS = {"apple": Pad("fire", "honey"), "ring": Pad("fire", "moon"), "blossom": Pad("hold", "rose")}
FACES = 54


def hill(at, rng):
    """Which facet of the glass hill each light is in, how near it is to a seam, and what stays dry."""
    p = np.stack((at.x, at.y, at.z), 1)
    turn = np.pi / 4 + np.arange(9) * 2 * np.pi / 9 + rng.uniform(-0.2, 0.2, 9)
    steep = rng.uniform(0.42, 0.62, 9)
    out = np.stack((np.cos(turn), steep, np.sin(turn)), 1)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    lean = (p - np.array([0.92, 1.5, 0.92])) @ out.T
    body = lean.max(axis=1) < 0.16
    wedge = np.sort(lean, axis=1)
    # Each side is cut again by slanting planes, so no two facets are the same height
    side = lean.argmax(axis=1)
    slant = (at.y + 1) * 2.3 + 0.55 * np.sin(2.4 * side) + 0.75 * (at.x - at.z) * np.cos(1.7 * side)
    level = np.clip(np.floor(slant), 0, 5).astype(int)
    seam = (wedge[:, -1] - wedge[:, -2] < 0.045) | (np.abs(slant - np.round(slant)) < 0.07)
    _, face = np.unique(side * 6 + level, return_inverse=True)
    return face % FACES, seam, body


def setup(cube):
    at, rng = Place(cube), cube.rng
    face, seam, body = hill(at, rng)
    trees = []
    for way in (1, -1):  # the near corner, and the one across from it
        x, z = at.x * way, at.z * way
        trunk = np.flatnonzero(at.post & (x > 0.6) & (z > 0.6))
        crown = np.flatnonzero((at.y > 0.72) & ((x > 0.72) | (z > 0.72)))
        reach = (2 - x[crown] - z[crown]) / 2        # 0 at the trunk, 1 at the end of the branch
        roots = np.flatnonzero((at.y < -0.80) & ((x > 0.72) | (z > 0.72)))
        foot = np.sqrt((x - 1) ** 2 + (z - 1) ** 2)
        lean = np.arctan2(np.hypot(x - 0.95, z - 0.95), at.y + 1.12)   # from straight up to flat out
        leaf = (np.floor((x[crown] - z[crown] + 2) * 5.5 + 0.7 * at.y[crown]) * 7.3 % 1)
        trees.append({"trunk": trunk, "ty": at.up[trunk], "crown": crown, "reach": reach, "leaf": leaf,
                      "span": (x[crown] - z[crown]) * 5.5 + 0.7 * at.y[crown], "roots": roots,
                      "rr": (2 - x[roots] - z[roots]) / 2, "lean": lean,
                      "petal": (np.arctan2(z - 0.95, x - 0.95) / (2 * np.pi) * 10) % 1})
        if way > 0:
            lake = np.flatnonzero((at.y < -0.76) & ~(body & (foot < 0.35)))
            st_lake = (lake, foot[lake] / np.sqrt(8))
    posts = [np.flatnonzero((at.x * a > 0.72) & (at.z * b > 0.72)) for a, b in ((1, 1), (-1, 1), (1, -1), (-1, -1))]
    return {"hero": Hero("lead", 350, 1000), "score": Score(), "at": at, "face": face, "seam": seam, "body": body,
            "trees": trees, "lake": st_lake, "posts": posts, "glow": np.zeros((FACES, 3), np.float32),
            "want": np.zeros((FACES, 3), np.float32), "tall": np.array([at.up[face == i].mean() if (face == i).any() else 0
                                                                      for i in range(FACES)]),
            "risen": 0.0, "bar": 0, "rings": [], "fruit": [], "post": 0, "gap": 9.0, "sway": 0.0, "grown": 0.0,
            "pulse": 0.0, "turn": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["risen"], st["grown"], st["rings"], st["fruit"] = 0.0, 0.0, [], []
        st["glow"][:] = st["want"][:] = 0
    alive = min(1.0, 5 * f.energy)
    storm = s.storm > 0.4 and s.drops > 0
    second = s.drops > 0 and s.drops % 2 == 0
    scene = s.scene % 4 if storm else -1
    st["risen"] = min(1.0, st["risen"] + step * (f.energy > 0.03) / 40)
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * np.exp(-step / 0.45)
    st["sway"] += step * 0.18
    st["gap"] += step
    st["turn"] += step
    glass = not storm or scene == 2

    # --- The hill. One lamp inside, so only a few faces catch at a time, and they change together.
    every = 4 if s.drive < 0.5 else 2
    if st["turn"] >= every and (ear.beat or st["turn"] > every + 0.3):
        st["turn"], st["bar"] = 0.0, st["bar"] + 1
        pick = f.cube.rng.permutation(FACES)[:9 if s.drive > 0.5 else 6]
        st["want"][:] = 0
        for i, face in enumerate(pick):
            st["want"][face] = c[("pear", "honey", "rose")[(i + st["bar"]) % 3]] * (1.0, 0.7, 0.45)[i % 3]
    if h.note and glass:  # and the face as high as the note answers it
        away = np.abs(st["tall"] - 0.15 - 0.75 * np.clip(h.pitch, 0, 1)) + 0.1 * f.cube.rng.random(FACES)
        st["glow"][int(away.argmin())] = c["moon"]
    st["glow"] += (st["want"] - st["glow"]) * (1 - np.exp(-step / 0.55))
    if glass:
        dry = st["body"] & (at.up < 1.05 * st["risen"] + 0.02)
        shown = np.flatnonzero(dry)
        lamp = alive * k["lamp"] * (0.62 + 0.38 * ear.thump * s.drive)
        rgb[shown] += st["glow"][st["face"][shown]] * lamp
        edge = np.flatnonzero(dry & st["seam"])
        rgb[edge] *= 0.2
        rgb[edge] += c["moon"] * (alive * (0.16 + 0.60 * ear.crack * s.drive))
        # the lip of water it's climbing out of
        if st["risen"] < 1:
            lip = np.flatnonzero(st["body"] & (np.abs(at.up - 1.05 * st["risen"]) < 0.02))
            rgb[lip] += c["moon"] * (0.7 * alive)

    # --- The drop: the hill opens from the top, leaning back petal by petal until it lies on the water
    t = s.since
    trees = st["trees"] if second or scene == 3 else st["trees"][:1]
    if s.drop:
        st["grown"], st["fruit"] = 0.0, []
    if storm and t < 6:
        for n, tree in enumerate(st["trees"][:2 if second else 1]):
            opened = 0.12 + 1.75 * (min(t, 5.0) / 5.0) ** 0.8
            for m, late in ((0, 0.0), (1, 0.42)):  # an inner set of petals follows the outer
                half = np.abs(tree["petal"] - (0.25 if m else 0.75)) < 0.21
                off = tree["lean"] - (opened - late)
                on = np.flatnonzero(half & (np.abs(off) < 0.17))
                rgb[on] += c["pear" if m == n else "rose"] * (1.0 * min(1.0, 6 - t))
                tip = np.flatnonzero(half & (np.abs(off - 0.17) < 0.035))
                rgb[tip] += c["moon"] * min(1.0, 6 - t)

    # --- The apple tree
    if storm:
        st["grown"] = min(1.0, st["grown"] + step / 10)
        bloom = scene == 1 or second and scene != 3 or f.pad["blossom"].held
        for tree in trees:
            ty = tree["ty"]
            sap = (ty - (1 - st["pulse"]) * 1.1)       # a bead of light climbs the trunk each beat
            rgb[tree["trunk"]] += c["honey"] * (0.30 * (at.lane[tree["trunk"]] < 0.75)
                                                 + 0.75 * (np.abs(sap) < 0.10))[:, None]
            if scene == 2:
                continue
            edge = 0.12 + 0.80 * st["grown"]
            wind = 0.55 * np.sin(st["sway"] * 2 * np.pi / 4)
            clump = (tree["span"] + wind) % 1 < (0.62 if not bloom else 0.40)
            leaves = clump & (tree["reach"] < edge) & (tree["leaf"] < 0.85)
            shade = 0.38 + 0.62 * ((tree["leaf"] * 5 + ear.beats * 0.5) % 1 > 0.5)
            rgb[tree["crown"]] += c["rose" if bloom else "pear"] * (leaves * shade * 0.8)[:, None]
            if scene == 3:  # the whole tree again, upside down in the lake
                rgb[tree["roots"]] += c["pear"] * (0.45 * (tree["rr"] < edge)
                                                   * (np.sin(tree["rr"] * 40 - st["sway"] * 14) > 0.1))[:, None]
            else:           # roots, as long as the bass is loud
                rgb[tree["roots"]] += c["honey"] * (0.6 * (tree["rr"] < 0.12 + 0.42 * ear.rumble))[:, None]
    rgb *= (1 - 0.30 * h.shine) * s.light

    # --- The piano. Each note is a ring out over the water, there and back.
    if (h.note and st["gap"] > 0.4) or f.pad["ring"].pressed:
        st["rings"] = st["rings"][-5:] + [[0.0, float(h.pitch)]]
    idx, far = st["lake"]
    hero = alive * s.hero_light
    for one in st["rings"]:
        one[0] += step / 4.5
        gone = one[0]
        if gone < 2:
            reach = gone if gone < 1 else 2 - gone
            on = np.flatnonzero(np.abs(far - reach) < 0.028 + 0.012 * (gone < 1))
            tone = c["moon"] if gone < 1 else c["rose"]
            rgb[idx[on]] *= 0.2
            rgb[idx[on]] += tone * (hero * (1.0 - 0.38 * gone))
    # In the drop each one also lets go an apple, and apples here fall up
    if storm and t > 1 and (h.note and st["gap"] > 0.4 or st["gap"] > 4 and ear.beat) or f.pad["apple"].pressed:
        st["post"] = (st["post"] + 1) % 4
        st["fruit"] = st["fruit"][-7:] + [[0.0, (1, 2, 0, 3)[st["post"]], 0.0]]
    if h.note and st["gap"] > 0.4 or st["gap"] > 4:
        st["gap"] = 0.0
    for one in st["fruit"]:
        one[0] += step
        old = one[0]
        if old > 9:
            continue
        where = st["posts"][one[1]]
        slow = min(1.0, old / 5.0)
        up = 0.03 + 0.90 * slow * slow * (3 - 2 * slow)    # leaves gently, lands gently, stays among the leaves
        gap = np.hypot((at.up[where] - up) * 2.6, 0.7 * (np.abs(at.x[where]) + np.abs(at.z[where]) - 2.0))
        ripe = k["fruit"] * s.hero_light * min(1.0, (9 - old) / 2)
        halo = where[gap < 0.27]
        rgb[halo] *= 0.15
        rgb[where[gap < 0.17]] += c["honey"] * ripe
        rgb[where[gap < 0.07]] += c["moon"] * (0.6 * ripe)
        stalk = where[(gap >= 0.21) & (gap < 0.27) & (at.up[where] < up)]
        rgb[stalk] += c["pear"] * (0.8 * ripe)
    np.clip(rgb, 0, 1, out=rgb)
