"""One berry per kiss. A sprig of mistletoe hangs from the middle of one top edge: olive leaves in
pairs, milk-white pearls between them. Two blushes, coral and rose, climb towards it a step for
every sung syllable. When they touch they kiss, one pearl is plucked and falls through the empty
middle of the cube, seen only as a pale line sliding down two posts, and lands as a ring on the floor.

The intro and the breakdown are three leaves and two shy blushes in the dark. In the last beats before
the drop the last pearl falls by itself. It lands, a soft white shell opens out from that spot, and
behind it the sprig sprouts out along the edge and down both posts. The doorway then moves round the
cube with the scenes, and from the second drop two sprigs grow back to back with four blushes.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "One Kiss (with Dua Lipa)", "artist": "Calvin Harris, Dua Lipa", "bpm": 124.0, "seconds": 214}
SWATCHES = {"olive": "#7f9e12", "moss": "#2a8a1c", "pearl": "#fff2dc", "coral": "#ff5226", "rose": "#ff1668"}
KNOBS = {"leaves": Knob(1.0, 0.1, 1.3), "blush": Knob(1.0, 0.3, 1.4)}
PADS = {"kiss": Pad("fire", "rose")}
HALF, STEP, PEARLS = 1.3, 0.42, 6  # metres: half an edge, one pair of leaves


def setup(cube):
    x, y, z = cube.xyz.T
    doors = []  # one doorway for each side: front, right, back, left
    for along, out, way in ((x, z, 1), (z, x, 1), (x, z, -1), (z, x, -1)):
        there = out * way > 0.95
        post = np.abs(along) > 0.95
        top = (y > 0.95) & there
        legs = there & post & ~top
        # metres from the middle of the lintel, along it and then down the post
        far = np.where(top, np.abs(along), HALF + 1.0 - y)
        far = np.where(top | legs, far, 99.0)
        side = np.sign(along)
        # leaves lean outwards: the lower line of lights sits further along than the upper one
        lean = np.where(top, (1.3 - y) / 0.3, (1.3 - np.abs(along)) / 0.3)
        cell = (far - 0.10 * lean) / STEP
        leaf = np.floor(cell)
        part = cell - leaf
        shape = (np.abs(part - 0.56) < 0.33) & (far < 90)
        node = far / STEP
        berry = (np.abs(node - np.round(node)) < 0.17) & (far < 90) & (lean < 0.6)
        idx = np.flatnonzero(far < 90)
        doors.append({"idx": idx, "far": far[idx], "side": side[idx], "leaf": leaf[idx], "shape": shape[idx],
                      "berry": berry[idx], "node": np.round(node[idx]).astype(int),
                      "tone": ((leaf[idx] + (side[idx] > 0)) % 2)[:, None],
                      "posts": np.flatnonzero(there & post & (np.abs(y) < 1.36)),
                      "spot": np.sqrt(along**2 + (y + 1.3)**2 + (out - way * 1.3)**2).astype(np.float32)})
    return {"hero": Hero("voice"), "score": Score(), "at": Place(cube), "doors": doors, "y": y,
            "floor": y < -0.95, "grow": 0.8, "step": 0.0, "place": 1.0, "swap": 0, "left": PEARLS, "kiss": 0.0,
            "falls": [], "shell": 99.0, "nod": 0.0, "pulse": 0.0, "away": 0.0, "tip": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["falls"].clear()
        st.update(step=0.0, place=1.0, left=PEARLS, shell=99.0, away=0.0)
    if s.drop:
        st.update(shell=0.0, left=PEARLS, grow=0.0, step=0.0, place=1.0, away=0.0)
        st["falls"].clear()
    st["shell"] += beats
    st["nod"] = 1.0 if ear.beat else st["nod"] * np.exp(-beats / 0.35)
    st["pulse"] = 1.0 if h.note else st["pulse"] * np.exp(-beats / 0.5)
    st["tip"] = max(ear.air, st["tip"] * np.exp(-beats / 0.2))
    st["kiss"] *= np.exp(-beats / 0.7)

    turn = int(s.scene) % 4 if s.storm > 0.3 else 0
    front = turn if s.drops else 0
    both = s.drops >= 2 and s.storm > 0.4
    shown = [front, (front + 2) % 4] if both else [front]

    # --- the blushes: a step closer for every syllable, then the kiss -------------------
    st["away"] = max(0.0, st["away"] - beats)
    if h.note and st["away"] <= 0:
        st["step"] += 1
    steps = 7.0
    goal = max(0.0, 1 - st["step"] / steps)
    st["place"] += (goal - st["place"]) * (1 - np.exp(-beats / 0.22))
    if (st["place"] < 0.05 and st["away"] <= 0 and st["step"] >= steps) or f.pad["kiss"].pressed:
        st.update(kiss=1.0, step=0.0, away=2.0, swap=1 - st["swap"], left=st["left"] - 1)
        st["falls"] = st["falls"][-2:] + [[0.0, front]]
        if st["left"] <= 0:
            st["left"], st["grow"] = PEARLS, 0.3  # picked clean, so it sprouts again
    elif st["away"] > 0.9:
        st["place"] = 0.0  # they hold it a moment
    long = 0.8 + 3.2 * s.storm
    st["grow"] += (long - st["grow"]) * (1 - np.exp(-beats / 2.0))
    reach = 1.15 + 1.9 * s.storm  # how far down they start from

    for d in (st["doors"][i] for i in shown):
        idx, far = d["idx"], d["far"]
        # leaves, nodding in turn on the beat
        out = far < st["grow"]
        turned = 0.5 + 0.7 * ((d["leaf"] + ear.beats) % 2 == 0) * st["nod"]
        leaf = d["shape"] * out * turned * (0.35 + 0.65 * s.drive) * f.knob["leaves"]
        body = c["moss"] + (c["olive"] - c["moss"]) * d["tone"]
        rgb[idx] += body * (leaf * alive * (1 - 0.35 * h.shine))[:, None]
        # pearls, the ones nobody has kissed for yet, repeated all along the sprig
        ripe = d["berry"] & (d["node"] % PEARLS < st["left"]) & out
        rgb[idx] += c["pearl"] * (ripe * (0.42 + 0.25 * st["nod"] * s.drive + 0.3 * st["tip"] * s.drive) * alive)[:, None]

    # --- a plucked pearl: a pale line down two posts, then a ring on the floor --------------
    alone = 4 - s.togo if s.togo < 4 and s.calm > 10 else -1.0
    falling = [(age, side) for age, side in st["falls"]] + ([(alone / 4 * 1.4, front)] if alone > 0 else [])
    for one in st["falls"]:
        one[0] += beats
    st["falls"] = [one for one in st["falls"] if one[0] < 4.5]
    pearls = np.zeros(f.cube.n, np.float32)
    for age, side in falling:
        d = st["doors"][side]
        if age < 1.5:
            high = 1.1 - 2.3 * (age / 1.5) ** 1.7
            posts = d["posts"]
            pearls[posts] = np.maximum(pearls[posts], np.abs(st["y"][posts] - high) < 0.07)
        else:
            ring = (age - 1.5) * 1.25
            pearls = np.maximum(pearls, (st["floor"] & (np.abs(d["spot"] - ring) < 0.13)) * (1 - (age - 1.5) / 3) * 0.8)

    rgb *= s.light
    # --- the drop: the last pearl has landed and its shell opens ------------------------------
    if st["shell"] < 4.5:
        for i in shown:
            gap = st["shell"] * 0.95 - st["doors"][i]["spot"]
            shell = (np.abs(gap) < 0.28) + 0.30 * ((gap > 0.28) & (gap < 1.0))
            pearls = np.maximum(pearls, shell * (1 - st["shell"] / 5.5))
    rgb += c["pearl"] * (pearls * min(1.0, 2 * alive))[:, None]

    # --- the two of them, on top ------------------------------------------------------------
    glow = (0.38 + 0.62 * max(h.shine * 0.7, st["pulse"])) * alive * s.hero_light * f.knob["blush"]
    size = (0.18 + 0.07 * st["pulse"] + 0.10 * s.storm) * f.size
    middle = st["place"] * reach + 0.02
    left, right = ("coral", "rose") if st["swap"] else ("rose", "coral")
    for d in (st["doors"][i] for i in shown):
        idx = d["idx"]
        gap = np.abs(d["far"] - middle - 0.7 * size)
        block = np.clip((size - gap) * 14, 0, 1)
        tail = 0.30 * np.clip(1 - (d["far"] - middle - size) / 0.55, 0, 1) * (d["far"] > middle + size) * s.storm
        light = np.maximum(block, tail)[:, None]
        tone = np.where((d["side"] > 0)[:, None], c[left], c[right])
        rgb[idx] = rgb[idx] * (1 - 0.9 * block * s.hero_light)[:, None] + tone * light * glow
        if st["kiss"] > 0.02:  # one warm mouth where they meet
            mouth = np.clip((0.22 + 0.5 * (1 - st["kiss"]) - d["far"]) * 12, 0, 1) * st["kiss"]
            rgb[idx] += (0.5 * c["rose"] + 0.5 * c["pearl"]) * (mouth * alive * s.hero_light)[:, None]
    f.light("kiss", c["rose"], 1 - 0.8 * st["place"])
