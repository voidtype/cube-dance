"""A guitarist's black shirt, soaked through and then wrung out. Salt-white beads swell along the
top front edge, get too heavy and run along it and down one front post in crooked jerks, one lurch
a beat, while a navy sweat patch spreads from that shoulder. The rest of the cube stays black.
At the drop the shirt is wrung: the posts turn into twisted cloth, neighbours turning opposite ways,
the growl doing the twisting, and a hot amber gush bursts out of the waist on the very first beat,
then again with every kick. The snare flings salt water off.
Every eight bars the grip changes: posts, then the edges, then the wet shirt is swung round overhead,
then all of it is wrung together. The second drop twists the other way and squeezes from the bottom up,
and the beads change to the other shoulder.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Breakn' A Sweat", "artist": "Skrillex", "bpm": 140.0, "seconds": 303}
SWATCHES = {"salt": "#eef4ff", "amber": "#ff6a00", "ember": "#e01800", "wet": "#1b2fb8"}
BEADS = 10


def setup(cube):
    g = Place(cube)
    ax, ay, az = np.abs(g.x), np.abs(g.y), np.abs(g.z)
    post = (ax > 0.76) & (az > 0.76)
    level = ay > 0.76
    rail, side = level & (az > 0.76) & ~post, level & (ax > 0.76) & ~post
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
    # One long way for the beads: along the top front edge, down one front post, into the puddle
    front = g.z > 0.76
    ways = []
    for side_ in (1, -1):
        across = g.x * side_
        way_ = np.where(front & (g.y > 0.76) & (across < 0.76), 1 + across,
                        np.where(front & (across > 0.76), 2.76 - g.y,
                                 np.where(front & (g.y < -0.76) & (across > -0.2), 4.52 - across, 99.0)))
        idx = np.flatnonzero(way_ < 90)
        ways.append((idx, way_[idx].astype(np.float32)))
    # From the bottom up: 0 in the middle of a floor edge, 2 in the middle of a top one
    middle = np.where(rail, ax, az)
    rising = np.where(post, 1 + 0.6 * g.y, np.where(g.y < 0, 0.4 * middle, 2 - 0.4 * middle))
    st = {
        "ways": ways, "rising": rising.astype(np.float32), "near": np.where(front, 1.0, 0.0).astype(np.float32),
        "full": 0.0, "last": 9.0,
        "hero": Hero("bass", 60, 420), "score": Score(), "post": post.astype(np.float32), "side": sx,
        "rails": (~post).astype(np.float32), "gush": gush.astype(np.float32),
        "coil": (about / TAU).astype(np.float32), "length": length.astype(np.float32),
        "way": way.astype(np.float32), "spot": spot, "luck": rng.random((16, 272)).astype(np.float32),
        "depth": np.where(g.z > 0.7, 1.0, 0.55).astype(np.float32),
        "clock": (np.arctan2(g.y, g.x) / np.pi).astype(np.float32), "front": g.z > 0,
        "rng": rng, "ragged": (0.10 * np.sin(17 * g.x + 9 * g.y) + 0.07 * np.sin(31 * g.y)).astype(np.float32),
        "pos": np.zeros(BEADS), "goal": np.zeros(BEADS), "size": np.zeros(BEADS), "most": np.zeros(BEADS),
        "loose": np.zeros(BEADS, bool),
        "gushes": [], "rot": 0.0, "swing": 0.0, "swing_to": 0.0, "patch": 0.15, "flings": 0, "tick": 0.0, "squeeze": 0.0,
    }
    for i in range(BEADS):
        fresh(st, i)
        st["size"][i] = st["most"][i] * rng.random()
    return st


def fresh(st, i):
    st["pos"][i] = st["goal"][i] = st["rng"].uniform(0.05, 1.65)
    st["size"][i], st["most"][i], st["loose"][i] = 0.02, st["rng"].uniform(0.10, 0.17), False


def beads(f, st, s, h, jerk, busy, layer, some, way):
    """Swell, let go, run down in jerks. Adds brightness into layer."""
    beats, rng = f.dt / s.span, st["rng"]
    hang = ~st["loose"]
    st["size"][hang] += beats * (0.008 + 0.022 * h.level + 0.03 * busy)
    if jerk:
        st["loose"] |= st["size"] > st["most"]
        moving = st["loose"] & (rng.random(BEADS) < 0.8)
        st["goal"][moving] += rng.uniform(0.35, 0.95, int(moving.sum())) * (1 + 0.7 * busy)
    st["size"] = np.minimum(st["size"], 0.17)
    st["pos"] += (st["goal"] - st["pos"]) * (1 - np.exp(-beats / 0.12))
    idx, run = way
    here = np.zeros(len(idx), np.float32)
    for i in range(BEADS):
        if st["pos"][i] > 4.6:
            fresh(st, i)
        if i >= some:
            continue
        behind = st["pos"][i] - run
        drop = np.clip((st["size"][i] - np.abs(behind)) * 30, 0, 1)
        if st["loose"][i]:
            drop = np.maximum(drop, 0.30 * (behind > 0) * np.clip(1 - behind / 0.3, 0, 1))
        here = np.maximum(here, drop)
    layer[idx] = here


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["gushes"].clear()
        st.update(patch=0.15, squeeze=0.0)
    alive, second = min(1.0, 3 * f.energy), s.drops >= 2 and s.drops % 2 == 0
    # The bass leaves gaps in a half-time drop. While the chorus is still loud, keep going at full tilt.
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    full = 0.9 if s.drops and f.energy > 0.15 and (chorus or s.since < 16) else 0.0
    st["full"] += (full - st["full"]) * (1 - np.exp(-beats / (0.3 if full > st["full"] else 1.5)))
    busy, storm = max(s.drive, st["full"]), max(s.storm, st["full"])
    if s.drop:
        busy = storm = 1.0
    turn = -1.0 if second else 1.0
    act = s.scene % 4 if storm > 0.4 else -1
    depth, near = st["depth"], st["near"]
    path = st["ways"][s.drops % 2]
    # almost dark for the beat before a drop, wide open on it
    hush = 0.06 if s.togo < 1.05 and s.since > 19 else 1.0
    light, hero_light = (1.0, 1.0) if s.since < 3 else (s.light * hush, s.hero_light * hush)

    # --- the patch spreading from the shoulder --------------------------------------
    st["patch"] += (1.9 - st["patch"]) * (1 - np.exp(-beats / 14))
    if s.drop:
        st["patch"] = 0.3
    if storm < 0.6:
        idx, run = path
        size = st["patch"] + 0.5 * ear.thump * busy
        wet = np.clip((size - np.abs(run - 2) + 2 * st["ragged"][idx]) * 9, 0, 1)
        dry = np.clip(1 - 1.7 * storm, 0, 1)
        rgb[idx] += c["wet"] * (wet * alive * (0.40 + 0.25 * h.level + 0.25 * ear.thump * busy) * dry)[:, None]

    # --- the twist: cloth turning under the growl --------------------------------------
    st["rot"] += turn * beats * (0.08 + 0.75 * h.level) * (0.3 + 0.7 * busy)
    tight = 0.8 + 0.7 * h.pitch
    st["squeeze"] += (tight - st["squeeze"]) * (1 - np.exp(-beats / 0.4))
    if act != 2 and busy > 0.05:
        fold = (st["length"] * st["squeeze"] - turn * st["way"] * st["coil"] - st["way"] * st["rot"]) % 1.0
        cloth = np.clip((0.33 + 0.12 * storm - np.abs(fold - 0.5) * 2) * 9, 0, 1)
        where = np.maximum(0.45 * near, st["post"] if act == 0 else st["rails"]) if act in (0, 1) else 1.0
        if act == -1:  # only the one sleeve before the drop
            where = st["post"] * near * (st["side"] == (1 if s.drops % 2 == 0 else -1))
        pinch = 0.25 + 0.75 * np.clip(np.abs(st["length"]) * 2.4, 0, 1)  # thinnest in the grip
        hot = c["ember"] + (c["amber"] - c["ember"]) * 0.35 * h.pitch
        rgb += hot * (cloth * where * pinch * depth * busy * (0.38 + 0.22 * storm + 0.40 * h.level) * (0.45 + 0.55 * storm))[:, None]
    elif act == 2:
        # the wet shirt swung round and round, a jump for every kick
        if ear.kick:
            st["swing_to"] += 0.25
        st["swing_to"] += beats * (0.06 + 0.20 * h.level)
        st["swing"] += (st["swing_to"] - st["swing"]) * (1 - np.exp(-beats / 0.15))
        lag = (st["swing"] + turn * st["clock"] * np.where(st["front"], 1, -1)) % 1.0
        arm = np.clip((0.13 - lag) * 40, 0, 1)
        tail = np.clip(1 - lag / (0.30 + 0.25 * h.level), 0, 1) * (1 - arm)
        rgb += c["amber"] * (arm * depth * busy)[:, None]
        rgb += c["ember"] * (tail * depth * busy * (0.25 + 0.75 * h.level))[:, None]

    # --- the kick squeezes it out ----------------------------------------------------------
    st["last"] += beats
    if s.drop:
        st["gushes"] = [[0.0, 1.0]]
        st["last"] = 0.0
    elif storm > 0.4 and busy > 0.3 and (ear.kick or ear.beat and st["last"] > 1.8):
        st["last"] = 0.0
        st["gushes"] = st["gushes"][-1:] + [[0.0, 0.0]]
    way = st["rising"] if second else 2 - st["gush"] if act == 1 else st["gush"]
    wash = near
    amber, salt, keep = np.zeros((3, f.cube.n), np.float32)
    for one in st["gushes"]:
        one[0] += beats
        age, big = one
        # the drop's own is already out of the waist on the beat, and the whole frame runs with it
        head = 1.0 + 1.4 * min(1.0, age / 0.8) if big else 2.3 * age ** 0.7
        gone = np.clip((1.5 + big - age) * 2, 0, 1)
        back = head - way
        body = np.clip(back * 14, 0, 1) * np.clip((0.46 + 0.9 * big - back) * 8, 0, 1)
        power = body * (depth if big else wash) * gone
        amber += power
        salt += power * 0.45 * (back < 0.10)
        keep = np.maximum(keep, 0.85 * body * gone * (1.0 if big else wash))
    st["gushes"] = [one for one in st["gushes"] if one[0] < 1.5 + one[1]]

    # --- the snare flings the drops off ------------------------------------------------------
    if ear.snap:
        st["flings"] += 1
    if ear.crack > 0.05 and busy > 0.3:
        fling = st["luck"][st["flings"] % 16][st["spot"]] < 0.09 + 0.05 * storm
        salt += fling * ear.crack * busy * depth * np.clip(storm * 2, 0, 1)
        idx = path[0]  # before the drop it's only shaken off that one sleeve
        salt[idx] += (st["luck"][st["flings"] % 16][st["spot"][idx]] < 0.3) * ear.crack * busy * (storm < 0.4)

    rgb *= (1 - keep)[:, None]
    rgb += c["amber"] * amber[:, None] + c["salt"] * salt[:, None]

    # --- the beads, on top of everything ---------------------------------------------------------
    st["tick"] += beats
    jerk = ear.beat or st["tick"] > 1.4
    if jerk:
        st["tick"] = 0.0
    layer = np.zeros(f.cube.n, np.float32)
    beads(f, st, s, h, jerk, busy, layer, 4 if storm > 0.5 else BEADS, path)
    rgb *= light
    rgb *= (1 - 0.7 * layer)[:, None]
    rgb += c["salt"] * (layer * alive * hero_light * (1 - 0.45 * storm))[:, None]
