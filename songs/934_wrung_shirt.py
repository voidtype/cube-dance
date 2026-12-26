"""A guitarist's black shirt, soaked through and then wrung out. Salt-white beads swell along the
top front edge, get too heavy and run down the posts in crooked jerks, one jerk a beat, into a
puddle, while a navy sweat patch spreads from both shoulders.
At the drop the shirt is wrung: the posts turn into twisted cloth, neighbours turning opposite ways,
the growl doing the twisting, and every kick squeezes a hot amber gush out of the waist, up and down
the posts and along the edges until it meets in the middle. The snare flings salt water off.
Every eight bars the grip changes: posts, then the edges, then the wet shirt is swung round overhead,
then all of it is wrung together. The second drop twists the other way and squeezes from both ends.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Breakn' A Sweat", "artist": "Skrillex", "bpm": 140.0, "seconds": 303}
SWATCHES = {"salt": "#eef4ff", "amber": "#ff9410", "ember": "#ff2f00", "wet": "#1b2fb8"}
BEADS = 16


def setup(cube):
    g = Place(cube)
    ax, ay, az = np.abs(g.x), np.abs(g.y), np.abs(g.z)
    post = (ax > 0.76) & (az > 0.76)
    level = ay > 0.76
    rail, side = level & (az > 0.76) & ~post, level & (ax > 0.76) & ~post
    # How far a bead has run: in along the top edge to 1, down the post to 3, then into the puddle
    run = np.where(post, 2 - g.y, np.where(g.y > 0, ax, 4 - ax))
    run[side] = 99.0
    # How far the squeezed water has gone: 0 at the waist of a post, 1 at its ends, 2 mid-edge
    gush = np.where(post, ay, np.where(rail, 2 - ax, 2 - az))
    c, sx, sy, sz = 0.885, np.sign(g.x), np.sign(g.y), np.sign(g.z)
    about = np.where(post, np.arctan2(g.z - c * sz, g.x - c * sx),
                     np.where(rail, np.arctan2(g.z - c * sz, g.y - c * sy), np.arctan2(g.x - c * sx, g.y - c * sy)))
    length = np.where(post, g.y, np.where(rail, g.x, g.z))
    way = np.where(post, sx * sz, sy)
    quad = (g.x > 0) + 2 * (g.z > 0)
    spot = ((gush * 8).astype(int) + 17 * quad.astype(int) + 68 * (g.y > 0) + 136 * side) % 272
    rng = cube.rng
    st = {
        "hero": Hero("bass", 60, 420), "score": Score(), "post": post.astype(np.float32),
        "rails": (~post).astype(np.float32), "gush": gush.astype(np.float32),
        "coil": (about / TAU).astype(np.float32), "length": length.astype(np.float32),
        "way": way.astype(np.float32), "spot": spot, "luck": rng.random((16, 272)).astype(np.float32),
        "depth": np.where(g.z > 0.7, 1.0, 0.55).astype(np.float32),
        "clock": (np.arctan2(g.y, g.x) / np.pi).astype(np.float32), "front": g.z > 0,
        "quads": [], "rng": rng, "ragged": (0.10 * np.sin(17 * g.x + 9 * g.y) + 0.07 * np.sin(31 * g.y)).astype(np.float32),
        "run": run.astype(np.float32),
        # beads: three in four at the front
        "q": np.array([(i % 2) + 2 * (i % 4 < 3 or i % 8 == 3) for i in range(BEADS)]),
        "pos": np.zeros(BEADS), "goal": np.zeros(BEADS), "size": np.zeros(BEADS), "full": np.zeros(BEADS),
        "free": np.zeros(BEADS, bool),
        "gushes": [], "rot": 0.0, "swing": 0.0, "swing_to": 0.0, "patch": 0.15, "flings": 0, "tick": 0.0, "squeeze": 0.0,
    }
    for q in range(4):
        idx = np.flatnonzero((quad == q) & ~side)
        st["quads"].append((idx, st["run"][idx]))
    for i in range(BEADS):
        fresh(st, i)
        st["size"][i] = st["full"][i] * rng.random()
    return st


def fresh(st, i):
    st["pos"][i] = st["goal"][i] = st["rng"].uniform(0.08, 0.92)
    st["size"][i], st["full"][i], st["free"][i] = 0.02, st["rng"].uniform(0.09, 0.15), False


def beads(f, st, s, h, jerk, busy, layer):
    """Swell, let go, run down in jerks. Adds brightness into layer."""
    beats, rng = f.dt / s.span, st["rng"]
    hang = ~st["free"]
    st["size"][hang] += beats * (0.008 + 0.022 * h.level + 0.03 * busy)
    if jerk:
        st["free"] |= st["size"] > st["full"]
        moving = st["free"] & (rng.random(BEADS) < 0.8)
        st["goal"][moving] += rng.uniform(0.25, 0.8, int(moving.sum())) * (1 + 0.7 * busy)
    st["size"] = np.minimum(st["size"], 0.17)
    st["pos"] += (st["goal"] - st["pos"]) * (1 - np.exp(-beats / 0.12))
    for i in range(BEADS):
        if st["pos"][i] > 4.0:
            fresh(st, i)
        idx, run = st["quads"][st["q"][i]]
        behind = st["pos"][i] - run
        drop = np.clip((st["size"][i] - np.abs(behind)) * 30, 0, 1)
        if st["free"][i]:
            drop = np.maximum(drop, 0.34 * (behind > 0) * np.clip(1 - behind / 0.7, 0, 1) * (run > 0.05))
        layer[idx] = np.maximum(layer[idx], drop)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["gushes"].clear()
        st.update(patch=0.15, squeeze=0.0)
    alive, busy, second = min(1.0, 3 * f.energy), s.drive, s.drops >= 2 and s.drops % 2 == 0
    storm = s.storm
    turn = -1.0 if second else 1.0
    act = s.scene % 4 if storm > 0.4 else -1
    depth = st["depth"]

    # --- the patch spreading from the shoulders --------------------------------------
    want = 0.95 if busy < 0.5 else 0.75
    st["patch"] += (want - st["patch"]) * (1 - np.exp(-beats / 24))
    if s.drop:
        st["patch"] = 0.2
    size = st["patch"] + 0.22 * ear.thump * busy
    wet = np.clip((size - np.abs(st["run"] - 1) + st["ragged"]) * 14, 0, 1) * depth
    rgb += c["wet"] * (wet * alive * (0.30 + 0.35 * h.level) * (1 - 0.75 * storm))[:, None]

    # --- the twist: cloth turning under the growl --------------------------------------
    st["rot"] += turn * beats * (0.08 + 0.75 * h.level) * (0.3 + 0.7 * busy)
    tight = 1.1 + 1.0 * h.pitch
    st["squeeze"] += (tight - st["squeeze"]) * (1 - np.exp(-beats / 0.4))
    if act != 2 and busy > 0.05:
        fold = (st["length"] * st["squeeze"] - turn * st["way"] * st["coil"] - st["way"] * st["rot"]) % 1.0
        cloth = np.clip((0.48 - np.abs(fold - 0.5) * 2) * 9, 0, 1)
        where = st["post"] if act in (-1, 0) else st["rails"] if act == 1 else 1.0
        pinch = 0.25 + 0.75 * np.clip(np.abs(st["length"]) * 2.4, 0, 1)  # thinnest in the grip
        hot = c["ember"] + (c["amber"] - c["ember"]) * 0.55 * h.pitch
        rgb += hot * (cloth * where * pinch * depth * busy * (0.22 + 0.78 * h.level) * (0.6 + 0.4 * storm))[:, None]
    elif act == 2:
        # the wet shirt swung round and round, a jump for every kick
        if ear.kick:
            st["swing_to"] += 0.25
        st["swing_to"] += beats * (0.06 + 0.20 * h.level)
        st["swing"] += (st["swing_to"] - st["swing"]) * (1 - np.exp(-beats / 0.15))
        lag = (st["swing"] + turn * st["clock"] * np.where(st["front"], 1, -1)) % 1.0
        arm = np.clip((0.13 - lag) * 40, 0, 1)
        tail = np.clip(1 - lag / (0.35 + 0.35 * h.level), 0, 1) * (1 - arm)
        rgb += c["amber"] * (arm * depth * busy)[:, None]
        rgb += c["ember"] * (tail * depth * busy * (0.25 + 0.75 * h.level))[:, None]

    # --- the kick squeezes it out ----------------------------------------------------------
    if s.drop:
        st["gushes"] = [[0.0, 1.0]]
    elif ear.kick and busy > 0.3:
        st["gushes"] = st["gushes"][-2:] + [[0.0, 0.0]]
    way = 2 - st["gush"] if (act == 1) != second else st["gush"]
    for one in st["gushes"]:
        one[0] += beats
        age, big = one
        head = 2.3 * (age / (1.0 + 0.8 * big)) ** 0.7
        gone = np.clip(1.6 + big - age, 0, 1)
        back = head - way
        body = np.clip(back * 14, 0, 1) * np.clip((0.55 + 0.7 * big - back) * 5, 0, 1)
        power = body * depth * gone * (0.65 + 0.35 * max(storm, big))
        rgb *= (1 - 0.8 * body * gone)[:, None]
        rgb += c["amber"] * power[:, None]
        rgb += c["salt"] * (power * 0.45 * (back < 0.14))[:, None]
    st["gushes"] = [one for one in st["gushes"] if one[0] < 1.6 + one[1]]

    # --- the snare flings the drops off ------------------------------------------------------
    if ear.snap:
        st["flings"] += 1
    if ear.crack > 0.05 and busy > 0.3:
        fling = st["luck"][st["flings"] % 16][st["spot"]] < 0.16 + 0.10 * storm
        rgb += c["salt"] * (fling * ear.crack * busy * depth)[:, None]

    # --- the beads, on top of everything ---------------------------------------------------------
    st["tick"] += beats
    jerk = ear.beat or st["tick"] > 1.4
    if jerk:
        st["tick"] = 0.0
    layer = np.zeros(f.cube.n, np.float32)
    beads(f, st, s, h, jerk, busy, layer)
    rgb *= s.light
    rgb *= (1 - 0.7 * layer)[:, None]
    rgb += c["salt"] * (layer * alive * s.hero_light * (1 - 0.45 * storm))[:, None]
