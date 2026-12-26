"""A joiner's plane on a splintery plank. One top edge bristles with crooked tan splinters; a low walnut
block with a bright iron glides along it without hurry and leaves honey wood as flat as glass. Behind it a
shaving hangs down the post, and every sung syllable peels it one coil longer. In a breakdown the plane
rests and only the curl turns in the dark. The drop is the perfect stroke: the plane crosses in one go and a
single unbroken shaving spools off through the whole cube in slow gold coils, the bare rail gleaming above.
Every eight bars, and at every later drop, a new stroke runs along a different edge and strips the old coil."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "Smooth Operator (Tiktok Remix)", "artist": "Scammacist", "bpm": 130.0, "seconds": 242}
SWATCHES = {"splinter": "#d08a45", "walnut": "#8c2a06", "honey": "#ff9410", "gold": "#ffb52e", "pale": "#ffe9b0",
            "iron": "#e8f2ff", "bench": "#6a1c04"}

RING = ((3, 7), (7, 6), (6, 2), (2, 3))  # the top edges, front one first
# For each grand stroke: axis it runs along, the edge being planed, which way
STROKES = ((0, (3, 7), 1), (2, (7, 6), -1), (1, (5, 7), 1), (0, (7, 3), -1))


def setup(cube):
    rng, xyz = cube.rng, cube.xyz
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    legs = []
    for a, b in RING:
        idx, along = cube.route(a, b)
        cell = (along * 34 + 3 * rng.random(len(cube.runs))[run[idx]]).astype(int)
        # Splinters: short crooked pieces, each strip broken in its own places
        chance = rng.random((len(cube.runs), 40))[run[idx], cell]
        rough = np.where(chance > 0.45, 0.55 + 0.9 * (chance - 0.45), 0).astype(np.float32)
        c = cube.corner_xyz[a]
        post = np.flatnonzero((np.abs(xyz[:, 0] - c[0]) < 0.42) & (np.abs(xyz[:, 2] - c[2]) < 0.42) & (xyz[:, 1] < 0.98))
        mid = np.sign(c) * 1.16
        turn = np.arctan2(xyz[post, 2] - mid[2], xyz[post, 0] - mid[0]) / TAU
        legs.append({"idx": idx, "along": along.astype(np.float32), "rough": rough, "lane": chance.astype(np.float32),
                     "post": post, "turn": turn.astype(np.float32), "down": ((0.98 - xyz[post, 1]) / 2.3).astype(np.float32)})
    grand = []
    for axis, (a, b), way in STROKES:
        o = [j for j in range(3) if j != axis]
        idx, along = cube.route(a, b)
        ends = np.concatenate([cube.corner[k] for k in range(8) if cube.corner_xyz[k][1] < 0 and k in (a & 5, b & 5)])
        grand.append({"u": (0.5 + way * xyz[:, axis] / 2.7).astype(np.float32),
                      "turn": (np.arctan2(xyz[:, o[1]], xyz[:, o[0]]) / TAU).astype(np.float32),
                      "idx": idx, "along": along.astype(np.float32), "ends": np.unique(ends)})
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "legs": legs, "grand": grand,
            "pass": 0.0, "leg": 0, "curl": 0.12, "want": 0.12, "spin": 0.0, "falls": [], "stroke": 99.0, "which": 0,
            "seen": 0, "big": 0.0, "pulses": [], "peel": 0.0, "jump": 0.0}


def coil(st, spin, turns, half):
    """The ribbon wound round an axis: how much of it each light sees, and how near its bright lip."""
    q = (st["turn"] + turns * st["u"] - spin) % 1.0
    return np.clip((half - np.abs(q - 0.5)) * 40, 0, 1), np.clip((q - 0.5 + half) / (2 * half), 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats, ear = f.dt / s.span, s.ear
    if f.discontinuity:
        st["falls"].clear(), st["pulses"].clear()
        st.update(stroke=99.0, big=0.0, curl=0.12, want=0.12)
        st["pass"] = 0.0
    alive = 0.12 + 0.88 * min(1.0, 3 * f.energy)
    goal = float(np.clip((s.storm - 0.62) * 5, 0, 1))
    st["big"] += (goal - st["big"]) * (1 - np.exp(-f.dt / (0.05 if s.since < 1 else 0.5)))
    big, small = st["big"], 1 - st["big"]
    st["peel"] = 1.0 if h.note else st["peel"] * np.exp(-beats / 0.7)
    st["jump"] = 1.0 if ear.beat else st["jump"] * np.exp(-beats / 0.35)
    st["spin"] += beats * (0.055 + 0.05 * h.shine)

    # --- one edge, one plane, one curl ---------------------------------------------------
    glide = s.drive if s.drive > 0.3 else 0.0  # in a breakdown the plane rests
    st["pass"] += beats / 16 * glide * small
    if h.note:
        st["want"] = min(1.0, st["want"] + 0.09)
    st["curl"] += (st["want"] - st["curl"]) * (1 - np.exp(-beats / 0.5))
    if st["pass"] >= 1.12:  # end of the plank: the curl lets go, and the next edge is rough
        st["falls"] = st["falls"][-1:] + [[st["leg"], st["curl"], 0.0]]
        st["leg"], st["curl"], st["want"] = (st["leg"] + 1) % 4, 0.0, 0.12
        st["pass"] = 0.0
    if small > 0.02:
        leg, p = st["legs"][st["leg"]], st["pass"]
        near = leg["along"] - p
        ahead, behind = near > 0.10, near < -0.13
        block = np.abs(near + 0.015) < 0.095
        moving = 0.35 + 0.65 * s.drive
        bristle = leg["rough"] * ahead * (0.85 + 0.9 * st["jump"] * s.drive * (leg["lane"] > 0.76)) * moving
        rgb[leg["idx"]] += c["splinter"] * (bristle * small * alive)[:, None]
        glint = np.clip(1 - np.abs((near + 0.13) + 1.1 * ((0.12 * st["spin"] * 16) % 1.0)) / 0.07, 0, 1)
        rgb[leg["idx"]] += (c["honey"] * 0.42 + c["pale"] * (0.5 * glint)[:, None]) * (behind * small * alive * moving)[:, None]
        rgb[leg["idx"]] += c["walnut"] * (block * small * alive * 0.85)[:, None]
        rgb[leg["idx"]] += c["iron"] * ((np.abs(near - 0.088) < 0.013) * small * alive * (0.55 + 0.45 * st["peel"]))[:, None]
        # The plank before this one keeps its shine for a while
        old = st["legs"][st["leg"] - 1]
        if st["score"].opened > 16 and p < 0.6:
            rgb[old["idx"]] += c["honey"] * (0.30 * (1 - p / 0.6) * small * alive * s.drive)

    # --- the perfect stroke -------------------------------------------------------------
    if s.drop or (big > 0.5 and s.scene != st["seen"] and s.since > 8) or (goal > 0.5 and st["stroke"] > 90):
        st["which"] = (s.drops - 1) % 4 if s.drop else (st["which"] + 1) % 4
        st["stroke"] = 0.0
        st["pulses"].clear()
    st["seen"] = s.scene
    if goal < 0.1 and big < 0.05:
        st["stroke"] = 99.0
    elif st["stroke"] < 90:
        st["stroke"] = min(80.0, st["stroke"] + beats)
    if h.note and big > 0.5:
        st["pulses"] = st["pulses"][-4:] + [0.0]
    st["pulses"] = [a + beats for a in st["pulses"] if a < 5]
    hot = None
    if big > 0.02 and st["stroke"] < 90:
        g = st["grand"][st["which"]]
        front = 0.16 + 0.96 * (min(1.0, st["stroke"] / 5)) ** 0.8
        turns = 2.0 + 1.0 * (s.drops % 2 == 0)
        lit, lip = coil(g, st["spin"] * 1.6, turns, 0.14)
        made = g["u"] < front
        body = lit * made * big * (0.60 + 0.30 * ear.rumble)
        rgb += (c["honey"] * (1 - 0.55 * lip)[:, None] + c["gold"] * (0.75 * lip)[:, None]) * body[:, None]
        if front < 1.05 and s.since > 20:  # the last coil is still there until this stroke has gone by
            prev, _ = coil(st["grand"][st["which"] - 1], st["spin"] * 1.6, turns, 0.14)
            rgb += c["honey"] * (prev * ~made * big * 0.35)[:, None]
        # Bare rail, gleaming, with the plane at the end of it
        near = g["along"] - front
        sheen = np.clip(1 - np.abs((g["along"] - st["stroke"] / 8) % 1.0 - 0.5) / 0.10, 0, 1)
        rgb[g["idx"]] *= 0.25
        rgb[g["idx"]] += (c["honey"] * 0.50 + c["pale"] * (0.65 * sheen)[:, None]) * ((near < -0.10) * big)[:, None]
        rgb[g["idx"]] += c["walnut"] * ((np.abs(near) < 0.09) * big)[:, None]
        rgb[g["idx"]] += c["iron"] * ((np.abs(near - 0.10) < 0.02) * big)[:, None]
        rgb[g["ends"]] += c["bench"] * (st["jump"] * big * 0.8)  # the bench knocks with the kick
        hot = lit * made, g["u"], front
    rgb *= (1 - 0.25 * h.shine) * s.light

    # --- the voice: the shaving itself ----------------------------------------------------
    if small > 0.02:
        for leg_at, length, gone in [[st["leg"], st["curl"], None]] + st["falls"]:
            leg = st["legs"][leg_at]
            top = 0.0 if gone is None else 0.5 * gone * gone  # a loose one drops
            d = leg["down"] - top
            q = (leg["turn"] + 3.0 * d - 2.5 * st["spin"]) % 1.0
            ribbon = (q < 0.50) * (d > 0) * (d < length)
            tip = np.clip(1 - np.abs(d - length) / 0.10, 0, 1)
            glow = (0.42 + 0.25 * h.shine + 0.75 * tip * st["peel"]) if gone is None else 0.4
            tone = c["gold"] + (c["pale"] - c["gold"]) * (q < 0.13)[:, None]
            rgb[leg["post"]] += tone * (ribbon * glow * small * alive * s.hero_light)[:, None]
    for one in st["falls"]:
        one[2] += beats * 0.6
    st["falls"] = [one for one in st["falls"] if one[2] < 1.6]
    if hot is not None:
        lit, u, front = hot
        run = np.zeros_like(u)
        for age in st["pulses"]:  # each syllable runs back down the ribbon from the plane
            place = min(front, 1.0) - 0.30 * age
            run = np.maximum(run, np.clip(1.6 - np.abs(u - place) / 0.085, 0, 1) * np.exp(-age / 2.2))
        rgb += c["pale"] * (run * lit * big * 0.95 * s.hero_light)[:, None]
