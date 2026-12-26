"""The Isle of Glass. A steep hill of clear facets climbs out of black water in the middle of the front, one
lamp jumping about inside it, so every bar other faces catch: pear green, honey, pale rose. Every piano note
rings out across the lake along the floor, reaches the far shore and comes back, and each snare throws a ring
of light off the peak, out along the top and down the posts. Before the drop the hill sinks back into the
lake. The drop opens it like a flower, petal by petal down to the water, and two apple trees are standing in
the light, branches meeting overhead, gold fruit falling upwards. Later it's an orchard, and it's in blossom.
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
    turn = np.pi / 2 + np.arange(9) * 2 * np.pi / 9 + rng.uniform(-0.2, 0.2, 9)
    steep = rng.uniform(0.72, 0.95, 9)
    out = np.stack((np.cos(turn), steep, np.sin(turn)), 1)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    lean = (p - np.array([0.0, 1.35, 0.75])) @ out.T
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
    for a, b in ((1, 1), (-1, 1), (1, -1), (-1, -1)):  # the two in front, then the two behind
        x, z = at.x * a, at.z * b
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
    foot = np.hypot(at.x, at.z - 1)
    lake = np.flatnonzero(at.y < -0.76)
    st_lake = (lake, foot[lake] / np.sqrt(5))
    halo = np.where(at.y > 0.76, np.hypot(at.x, at.z - 1), np.where(at.z > 0, 1.0, 2.2) + (1 - at.y))
    posts = [np.flatnonzero((at.x * a > 0.72) & (at.z * b > 0.72)) for a, b in ((1, 1), (-1, 1), (1, -1), (-1, -1))]
    lit = [face == i for i in range(FACES)]
    side = np.array([at.x[m].mean() if m.any() else 99.0 for m in lit])
    return {"halo": halo, "side": side, "glint": 9.0, "sunk": 1.0, "hero": Hero("lead", 350, 1000), "score": Score(), "at": at, "face": face, "seam": seam, "body": body,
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
        st["risen"], st["grown"], st["rings"], st["fruit"], st["glint"] = 0.0, 0.0, [], [], 9.0
        st["glow"][:] = st["want"][:] = 0
    alive = min(1.0, 5 * f.energy)
    storm = s.storm > 0.4 and s.drops > 0
    second = s.drops > 0 and s.drops % 2 == 0
    scene = s.scene % 4 if storm else -1
    st["risen"] = min(1.0, st["risen"] + step * (f.energy > 0.03) / (12 if s.drive > 0.5 else 40))
    sink = 0.30 + 0.70 * float(np.clip((s.togo - 2) / 24, 0, 1))      # back into the lake before the drop
    st["sunk"] += (sink - st["sunk"]) * (1 - np.exp(-step / 0.8))
    high = st["risen"] * st["sunk"]
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * np.exp(-step / 0.45)
    st["sway"] += step * 0.18
    st["gap"] += step
    st["turn"] += step
    glass = not storm or scene == 2

    # --- The hill. One lamp inside, so only a few faces catch at a time, and they change together.
    every = 4 if s.drive < 0.5 else 2
    if st["turn"] >= every and (ear.beat or st["turn"] > every + 0.3):
        st["turn"], st["bar"] = 0.0, st["bar"] + 1
        lamp_side = 1 if st["bar"] % 2 else -1     # the lamp jumps from one half of the hill to the other
        order = np.where(st["side"] > 9, 9.0, f.cube.rng.random(FACES) + 0.7 * (st["side"] * lamp_side < -0.15))
        pick = np.argsort(order)[:22 if s.drive > 0.5 else 15]
        st["want"][:] = 0
        for i, face in enumerate(pick):
            st["want"][face] = c[("pear", "honey", "rose")[(i + st["bar"]) % 3]] * (1.0, 0.8, 0.6)[i % 3]
    if h.note and glass:  # and the face as high as the note answers it
        away = np.abs(st["tall"] - 0.15 - 0.75 * np.clip(h.pitch, 0, 1)) + 0.1 * f.cube.rng.random(FACES)
        st["glow"][int(away.argmin())] = c["moon"]
    st["glow"] += (st["want"] - st["glow"]) * (1 - np.exp(-step / 0.55))
    if glass:
        dry = st["body"] & (at.up < 1.05 * high + 0.02)
        shown = np.flatnonzero(dry)
        lamp = alive * k["lamp"] * (1 - 0.45 * s.drive * (1 - ear.thump))
        rgb[shown] += st["glow"][st["face"][shown]] * lamp
        edge = np.flatnonzero(dry & st["seam"])
        rgb[edge] *= 0.2
        rgb[edge] += c["moon"] * (alive * (0.16 + 0.60 * ear.crack * s.drive))
        # the lip of water it's climbing out of
        if high < 0.98:
            lip = np.flatnonzero(st["body"] & (np.abs(at.up - 1.05 * high) < 0.03))
            rgb[lip] += c["moon"] * (0.7 * alive)

    # --- The drop: the hill opens from the top, leaning back petal by petal until it lies on the water
    t = s.since
    trees = st["trees"] if second or scene == 3 else st["trees"][:2]
    if s.drop:
        st["grown"], st["fruit"] = 0.0, []
    if storm and t < 6:
        for n, tree in enumerate(st["trees"][:4 if second else 2]):
            opened = 0.12 + 1.75 * (min(t, 5.0) / 5.0) ** 0.8
            for m, late in ((0, 0.0), (1, 0.42)):  # an inner set of petals follows the outer
                half = np.abs(tree["petal"] - (0.25 if m else 0.75)) < 0.21
                off = tree["lean"] - (opened - late)
                on = np.flatnonzero(half & (np.abs(off) < 0.17))
                rgb[on] += c["pear" if m == n % 2 else "rose"] * (1.0 * min(1.0, 6 - t))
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
            shade = 0.42 + 0.40 * ear.crack + 0.58 * ((tree["leaf"] * 5 + ear.beats * 0.5) % 1 > 0.5)
            rgb[tree["crown"]] += c["rose" if bloom else "pear"] * (leaves * shade * 0.8)[:, None]
            if scene == 3:  # the whole tree again, upside down in the lake
                rgb[tree["roots"]] += c["pear"] * (0.45 * (tree["rr"] < edge)
                                                   * (np.sin(tree["rr"] * 40 - st["sway"] * 14) > 0.1))[:, None]
            else:           # roots, as long as the bass is loud
                rgb[tree["roots"]] += c["honey"] * (0.6 * (tree["rr"] < 0.12 + 0.42 * ear.rumble))[:, None]
    # --- Each snare: a ring of light off the peak, out along the top and down the posts
    st["glint"] += step
    if ear.snap and st["glint"] > 0.7:
        st["glint"] = 0.0
    if st["glint"] < 1.6 and s.drive > 0.3 and s.togo > 8:
        reach = 2.9 * st["glint"] / 1.6
        ring = np.flatnonzero((np.abs(st["halo"] - reach) < 0.20) & (at.y > -0.6))
        rgb[ring] *= 0.2
        rgb[ring] += c["rose" if storm else "honey"] * (alive * s.drive * (1 - 0.35 * st["glint"]))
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
        st["fruit"] = st["fruit"][-7:] + [[0.0, (1, 0, 1, 0)[st["post"]], 0.0]]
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
