"""Food colouring in a saucer of milk, and a fingertip of soap.

The foot of the cube is calm white milk with a blot of magenta on the left and turquoise on the right.
Every kick is a soapy finger in the middle: a ring runs out through the milk and the colours bolt for
the rim, up the front posts and in along the top, each with a mushroom cap on its head. They stop at a
dark seam and never touch. Then they creep back.

The drop squeezes in the whole bottle. The plumes fill the walls, turn over at the ceiling and come
down folded into each other in hard stripes, finer every eight bars and never mixed. Each kick now
pushes a clean round hole in the pattern, each clap folds it over so it runs the other way, and the
lead opens a pearl mushroom that curls out from the middle of its stalk.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Vivid", "artist": "sumthin sumthin", "bpm": 107.0, "seconds": 209}
SWATCHES = {"magenta": "#ff0a86", "turquoise": "#00d8d0", "milk": "#fff1da", "soap": "#ffffff"}
FINGERS = np.array([[0.0, -1.3, 1.3], [-1.3, 0.75, 1.3], [1.3, -0.75, 1.3], [0.0, 1.3, 1.3], [1.3, 0.75, 1.3],
                    [-1.3, -0.75, 1.3]], np.float32)


def setup(cube):
    at = Place(cube)
    at.x, at.up, at.z = (v.astype(np.float32) for v in (at.x, at.up, at.z))
    front = np.flatnonzero(at.z > 0.45)
    wide, up = np.abs(at.x), at.up
    # The way a plume takes: out along the floor, up a post, in along the top. 0 to 1.
    way = np.where(wide > 0.72, 0.25 + 0.5 * up, np.where(up < 0.5, 0.33 * wide, 0.76 + 0.33 * (0.72 - wide)))
    back = (1 - at.z) / 2
    return {"hero": Hero("lead", 330, 900), "score": Score(), "at": at, "way": (way + 0.22 * back).astype(np.float32),
            "near": (1 - 0.80 * back ** 0.7).astype(np.float32), "right": (at.x > 0).astype(int), "front": front,
            "far": [np.linalg.norm(cube.xyz - p, axis=1).astype(np.float32) for p in FINGERS],
            "plume": np.array([0.16, 0.16]), "flow": 0.0, "push": 0.0, "sense": 1.0, "drift": 0.0, "holes": [],
            "touch": 0, "caps": [], "count": 0, "flip": 0, "clap": 0.0, "wild": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 3 * f.energy)
    way, near = st["way"], st["near"]
    if f.discontinuity:
        st["holes"].clear(), st["caps"].clear()
        st["plume"][:], st["wild"] = 0.16, 0.0
    coming = s.togo < 90
    wild = s.drops > 0 and (s.since < 20 or s.calm < 10 and not coming)
    st["wild"] += (wild - st["wild"]) * (1 - np.exp(-beats / (0.15 if wild else 1.0)))
    wild = st["wild"]
    hush = float(np.clip(s.togo / 8, 0, 1)) if s.togo < 8 else 1.0  # the last bars: it all draws in
    build = float(np.clip(1 - s.togo / 64, 0, 1)) if coming else 0.0

    st["drift"] += beats * (0.10 + 0.25 * ear.rumble)
    clap = ear.snap and st["clap"] < 0.30
    st["clap"] = 1.0 if clap else st["clap"] * np.exp(-beats / 0.5)
    if clap and wild > 0.5:
        st["flip"] += 1
    way_round = 1.0 if st["flip"] % 2 == 0 else -1.0
    st["sense"] += (way_round - st["sense"]) * (1 - np.exp(-beats / 0.18))
    touch = ear.kick or s.drop
    if touch:
        st["touch"] += 1
        where = 0 if wild < 0.5 or s.drop else st["touch"] % len(FINGERS)
        st["holes"] = st["holes"][-2:] + [[0.0, where]]
        st["push"] = 1.0
    st["push"] *= np.exp(-beats / 0.35)
    for hole in st["holes"]:
        hole[0] += beats
    st["holes"] = [one for one in st["holes"] if one[0] < 2.2]
    st["flow"] += beats * st["sense"] * (0.05 + 0.10 * ear.rumble + 0.34 * st["push"])

    if h.note:
        st["count"] += 1
        side = st["count"] % 2
        st["caps"] = st["caps"][-3:] + [[0.0, side, 0.34 + 0.5 * h.pitch]]
        if wild < 0.5:
            st["plume"][side] += 0.10

    # --- how far each plume has run
    rest = 0.17 + 0.30 * build
    if touch:
        st["plume"] += 0.20 + 0.14 * build
    goal = (rest * (1 - wild) + 1.3 * wild) * (0.35 + 0.65 * hush)
    st["plume"] += (goal - st["plume"]) * (1 - np.exp(-beats / (0.25 if wild > 0.5 else 1.5)))
    np.clip(st["plume"], 0.03, 1.3, out=st["plume"])
    curl = (0.030 * np.sin(17 * g.up + 5 * g.x + 5 * st["drift"]) + 0.034 * np.sin(6 * g.x - 3 * st["drift"] + 4 * g.z)) * (0.6 + 0.8 * wild)
    path = way + curl
    behind = st["plume"][st["right"]] - path  # how long since the head went by, along the way

    # --- the milk
    level = 0.10 + 0.03 * np.sin(4 * g.x + 6 * st["drift"]) + 0.05 * ear.rumble
    milk = np.clip((level - g.up) * 30, 0, 1) * (0.42 + 0.20 * ear.rumble) * (1 - 0.75 * wild) * (0.25 + 0.75 * hush)
    rgb += c["milk"] * (milk * near)[:, None]

    # --- the colours
    fine = 4.6 + 1.2 * min(3, s.scene % 4) * wild + 0.8 * (s.drops > 1)
    lay = path * fine - st["flow"] * fine * (0.4 + 0.6 * wild)
    if wild > 0.5 and s.scene % 2 == 1:  # folded: every other strip comes down as its neighbour goes up
        lay = np.where(np.sin(5.5 * g.x + 2.5 * g.z + 1.5) > 0, lay, path * fine + st["flow"] * fine)
    fold = np.floor(lay).astype(int)
    part = lay - fold
    broad = 0.54 + 0.14 * st["push"] + 0.06 * (1 - wild)
    ink = np.clip((broad / 2 - np.abs(part - 0.5)) * 14, 0, 1)
    here = np.clip(behind * 40, 0, 1)
    side = (st["right"] + (fold if wild > 0.5 else 0)) % 2
    tone = np.where((side == 0)[:, None], c["magenta"], c["turquoise"])
    seam = np.clip((np.abs(g.x + 0.10 * np.sin(4 * st["drift"])) - 0.05) * 25, 0, 1) if wild < 0.5 else 1.0
    m = ink * here * near * seam * (0.72 + 0.28 * wild)
    rgb *= (1 - 0.9 * ink * here)[:, None]
    rgb += tone * m[:, None]
    # the mushroom on the head of each one
    if wild < 0.5:
        cap = np.clip((0.050 - np.abs(behind - 0.05)) * 40, 0, 1) * near * seam
        rgb += tone * (cap * 0.8)[:, None]
        rgb += c["milk"] * (np.clip((0.014 - np.abs(behind)) * 90, 0, 1) * near * 0.6)[:, None]

    # --- the finger: a clean hole, and the ring at its edge
    for age, where in st["holes"]:
        size = (1.15 if wild > 0.5 else 2.6) * (1 - np.exp(-age / 0.45))
        gone = max(0.0, 1 - age / (1.3 if wild > 0.5 else 1.8))
        far = st["far"][where]
        if wild > 0.5:
            rgb *= (1 - np.clip((size - far) * 12, 0, 1) * min(1.0, 2.5 * gone))[:, None]
        rgb += c["milk"] * (np.clip((0.11 - np.abs(far - size)) * 18, 0, 1) * gone * (0.9 if wild > 0.5 else 0.7) * near)[:, None]
    rgb *= alive * s.light * (1 - 0.35 * h.shine)

    # --- the lead: a pearl mushroom, its two horns curling back down the stalk
    for cap in st["caps"]:
        cap[0] += beats * (0.35 if h.on and cap is st["caps"][-1] else 1.0)
    st["caps"] = [one for one in st["caps"] if one[0] < 1.5]
    here, left = st["front"], 1 - st["right"][st["front"]]
    for age, side, spot in st["caps"]:
        off = np.abs(way[here] - spot)
        open_ = 0.03 + 0.13 * (1 - np.exp(-age / 0.35))
        horn = np.clip((0.035 - np.abs(off - open_)) * 60, 0, 1)
        stalk = np.clip((open_ - off) * 60, 0, 1) * 0.30
        mark = np.maximum(horn, stalk) * (left != side) * (1 - age / 1.5)
        rgb[here] *= (1 - 0.8 * np.minimum(1, mark * 2))[:, None]
        rgb[here] += c["soap"] * (mark * 1.15 * alive * s.hero_light)[:, None]
