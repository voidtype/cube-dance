"""A clothes grub loose in the good cashmere. The frame is wrapped in raspberry knit, rows of slanted stitches
that every kick tugs along, and fat cream grubs eat it: each snare is one bite, and the hole stays black.

Verses: one grub goes round the front face, longer with every mouthful, bare frame behind it. Drops: everything is
freshly knitted, and a grub in every corner eats towards the middle of each edge until they meet there and gulp.
Then they have only each other: four grubs chase round the front, and on every snare two of them swallow half of
the two in front, then the other way about. The growling bass is their stomachs: each note sends a bulge down
every body. Before a drop the knit unravels to a few loose threads.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Gobble", "artist": "Kove", "bpm": 174.0, "seconds": 281}
SWATCHES = {"raspberry": "#e0115f", "plum": "#6a0636", "cream": "#fff1cf", "jaw": "#ff8a1c", "raw": "#ff5a8a"}
KNOBS = {"wool": Knob(1.0, 0.3, 1.4), "grub": Knob(1.0, 0.5, 1.3)}
BITES = 12      # mouthfuls to finish an edge
SEGMENT = 0.13  # one ring of a grub, in edges


def setup(cube):
    x, y, z = cube.xyz.T
    at = Place(cube)
    # Round the front face, 0 to 4 edges: bottom left to right, up, back along the top, down
    big = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-3)
    px, py = x / big, y / big
    ring = np.where(-py >= np.abs(px), (px + 1) / 2, np.where(px >= np.abs(py), 1 + (py + 1) / 2,
                    np.where(py >= np.abs(px), 2 + (1 - px) / 2, 3 + (1 - py) / 2))) % 4
    # Which way each edge runs, for the stitches. A corner takes the way it's furthest along.
    pos = np.abs(cube.xyz)
    along = np.take_along_axis(cube.xyz, pos.argmin(axis=1)[:, None], 1)[:, 0]
    lane = (x + y + z) - along  # different on each strip round the truss, so rows of stitches lean
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": at, "arm": np.clip(at.arm, 0, 1),
            "ring": ring.astype(np.float32), "along": along, "lane": lane, "front": z > 0.95, "back": z < -0.95,
            "bites": 0, "jaw": 0.0, "since": 9.0, "gulp": 9.0, "tug": 0.0, "pull": 0.0, "chew": 0.0, "knit": 9.0,
            "bulge": 9.0, "mouth": 0.0, "head": 0.0, "swap": 1.0, "swapped": 0.0, "chase": 0.0, "goal": 0.0,
            "kick": 0.0, "scene": -1, "raging": False}


def grub(d, length, bulge, chew):
    """How brightly a grub shows this far behind its nose, and how much of that is jaw. All in edges."""
    body = (d > 0) & (d < length)
    groove = (d / SEGMENT % 1) > 0.24
    fat = 0.50 + 0.50 * np.clip(1 - np.abs(d - bulge) / 0.13, 0, 1)
    jaw = (d > 0) & (d < 0.085 + 0.05 * chew)
    return np.where(jaw, 0.0, body * groove * fat), jaw


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)
    front, back = st["front"], st["back"]
    if f.discontinuity:
        st.update(bites=0, jaw=0.0, head=0.0, gulp=9.0, since=9.0, bulge=9.0, scene=-1)

    busy = max(s.drive, s.storm)
    st["raging"] = s.storm > (0.4 if st["raging"] else 0.52)
    kind = "corners" if st["raging"] and (s.scene + (s.drops > 1) * (s.drops % 2 == 0)) % 2 == 0 else \
           "tails" if st["raging"] else "alone"
    if s.drop or kind != st["scene"]:
        st.update(bites=0, jaw=0.0, head=0.0, knit=0.7 if s.drop else 0.0, gulp=9.0, scene=kind)

    # A bite on every snare, or on time if they're too busy to hear
    for name in ("since", "gulp", "knit", "bulge"):
        st[name] = min(99.0, st[name] + beats)
    quick = 0.9 if kind == "alone" and busy > 0.6 else 1.5
    bite = (ear.snap and st["since"] > quick or st["since"] > 2.6) and alive > 0.4 and st["gulp"] > 1.0
    if bite:
        st["since"], st["chew"] = 0.0, 1.0
        st["swap"] = -st["swap"]
        st["bites"] += 1
        if st["bites"] > (BITES if kind != "alone" else 29):
            st.update(bites=0, jaw=0.0, head=0.0, gulp=0.0, knit=-1.0)
    st["chew"] *= np.exp(-beats / 0.35)
    if ear.kick:
        st["pull"] += 0.5
        st["kick"] = 1.0
    st["kick"] *= np.exp(-beats / 0.4)
    snappy = 1 - np.exp(-dt / 0.05)
    st["tug"] += (st["pull"] - st["tug"]) * snappy
    st["jaw"] += (0.16 + 0.84 * st["bites"] / BITES - st["jaw"]) * snappy
    st["head"] += (0.35 + st["bites"] / 8 - st["head"]) * snappy
    st["swapped"] += (st["swap"] - st["swapped"]) * snappy
    if h.note:
        st["bulge"] = 0.0
    bulge = 0.08 + 0.55 * st["bulge"]

    # --- the knit, where it hasn't been eaten ---
    q = (st["along"] / 0.17 + st["lane"] * 2.3 + st["tug"]) % 1
    stitch = q < np.where(front, 0.36, 0.24)
    row = ((st["along"] / 0.17 + st["lane"] * 2.3 + st["tug"]) // 1 % 4) < 1
    arm, ring = st["arm"], st["ring"]
    if kind == "corners":
        left = arm > st["jaw"] * 1.04
        raw = np.clip(1 - np.abs(arm - st["jaw"] * 1.04 - 0.03) / 0.05, 0, 1)
        amount = 1.0
    elif kind == "tails":
        left, raw, amount = ~front & ((ring + st["chase"] * 0.5) % 1 < 0.45), 0.0, 0.8
    else:
        left = np.where(front, ring > st["head"], True)
        raw = np.clip(1 - np.abs(ring - st["head"] - 0.03) / 0.05, 0, 1) * front
        amount = 0.45 + 0.55 * busy
    grown = np.clip(st["knit"] * 1.6, 0, 1)  # cast on again from the bottom
    left = left & (st["at"].up <= grown)
    # Before a drop it unravels
    loose = np.clip(1 - s.togo / 10, 0, 1) if s.togo < 10 else 0.0
    left = left & (st["at"].lane >= loose * 0.92)
    wool = stitch * left * alive * f.knob["wool"] * amount
    wool = wool * np.where(front, 0.62 + 0.30 * st["kick"], 0.40 + 0.2 * st["kick"])
    fresh = np.exp(-max(0.0, st["knit"]) / 2.5) * (s.since < 8)
    rgb += c["raspberry"] * (wool * (1 + 0.5 * fresh) * ~row)[:, None]
    rgb += c["plum"] * (wool * row * 1.1)[:, None]  # one stitch in four is darker
    if fresh > 0.05:  # a drop knits everything at once, gaps and all
        rgb += c["raspberry"] * (~stitch * left * front * fresh * 0.45)[:, None]
    rgb += c["raw"] * (raw * st["chew"] * left * 0.9)[:, None]
    rgb *= s.light

    # --- the grubs ---
    glow = np.zeros(f.cube.n, np.float32)
    jaws = np.zeros(f.cube.n, bool)
    show = np.where(front, 1.0, 0.55)
    if st["gulp"] < 1.0:
        # They've met. One swallow in the middle of every edge, and a black frame round it.
        rgb *= np.clip(st["gulp"] * 2 - 1, 0, 1)
        lump = 0.34 * (1 - st["gulp"]) + 0.05
        where = arm > 1 - lump if kind != "alone" else np.abs((ring - 0.5) % 1 - 0.5) < lump
        glow += where * show * (1 - 0.5 * st["gulp"])
    elif kind == "corners":
        nose = st["jaw"] * 1.04 + 0.06 * st["chew"]
        body, jaw = grub(nose - arm, np.where(front, 0.22 + 0.45 * st["jaw"], 0.16 + 0.2 * st["jaw"]), bulge, st["chew"])
        glow += body * show
        jaws |= jaw
    elif kind == "tails":
        st["goal"] += beats * (0.10 + 0.35 * st["kick"] + 0.30 * st["chew"])
        st["chase"] += (st["goal"] - st["chase"]) * snappy
        way = np.where(back, -ring, ring)
        behind = (st["chase"] - way) % 1.0
        odd = np.floor((st["chase"] - way) % 4.0) % 2
        length = 0.52 + 0.34 * st["swapped"] * (1 - 2 * odd)
        body, jaw = grub(behind, length, bulge, st["chew"])
        glow += body * np.where(front, 1.0, np.where(back, 0.5, 0.0))
        jaws |= jaw & (front | back)
    else:
        nose = st["head"] + 0.07 * st["chew"]
        body, jaw = grub(nose - ring, 0.35 + 0.42 * st["head"], bulge, st["chew"])
        glow += body * front
        jaws |= jaw & front
    level = alive * s.hero_light * f.knob["grub"]
    rgb *= 1 - 0.9 * np.clip(glow + jaws, 0, 1)[:, None]
    rgb += c["cream"] * (glow * level * (0.72 + 0.28 * h.level))[:, None]
    rgb += c["jaw"] * (jaws * show * level * (0.7 + 0.3 * st["chew"]))[:, None]
