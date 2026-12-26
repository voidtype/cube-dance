"""Two iron blocks learning each other's temperature. A frost-blue one comes down the left of the
front and a furnace-orange one down the right, shoved closer by each kick, until they touch in the
middle. From then on every snare lets a blush soak further into the cold one and a grey bruise into
the hot one. In the build they press into one small bright joint. At the drop the old colours are
driven out to the far ends and one deep rose follows from the joint, on both sides at once; then the
two lean on each other, pass straight through each other, and share one current. When they part,
each keeps a hand-sized patch of the other's old colour. The lead leaves warm and cold handprints."""
import numpy as np
from cube_dance.program import Knob, Pad, colour
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Empathy - Original Mix", "artist": "June Miller", "bpm": 172, "seconds": 276}
SWATCHES = {"frost": "#2f8cff", "furnace": "#ff6a10", "rose": "#ff1450", "blush": "#ff7fa0", "bruise": "#7a6f88"}
KNOBS = {"hands": Knob(1.0, 0, 1.4), "shove": Knob(1.0, 0.3, 1.8)}
PADS = {"touch": Pad("fire", "blush"), "part": Pad("fire", "frost")}


def setup(cube):
    g = Place(cube)
    ax, ay, az = np.abs(g.x), np.abs(g.y), np.abs(g.z)
    # How far heat has to travel along the iron from the joint: 0 mid front, 1 the corners, 2 mid post
    reach = np.where(ax > 0.86, 1 + np.clip(1 - ay, 0, 1) + np.clip(1 - az, 0, 1), ax)
    hot = g.x > 0
    near = np.flatnonzero(g.z > 0.55)
    kept = []
    for px, py, name in ((-1, 0.2, "furnace"), (1, -0.2, "frost")):
        off = np.sqrt(np.square(g.x - px) + np.square(g.y - py) + np.square(g.z - 1))
        idx = np.flatnonzero(off < 0.27)
        kept.append((idx, np.clip((0.24 - off[idx]) * 18, 0, 1).astype(np.float32), name))
    both = {}
    for name, right, left in (("old", "furnace", "frost"), ("mark", "bruise", "blush")):
        a, b = colour(SWATCHES[left]), colour(SWATCHES[right])
        both[name] = a + (b - a) * hot[:, None].astype(np.float32)
    return {
        **both, "kept": kept, "front": near, "fx": g.x[near], "fy": g.y[near], "fz": np.square(g.z[near] - 1),
        "hero": Hero("lead", 300, 1300), "score": Score(), "at": g,
        "reach": reach.astype(np.float32), "flow": (np.where(hot, 1, -1) * reach).astype(np.float32), "hot": hot,
        "face": np.where(g.z > 0.8, 1.0, np.where(g.z < -0.8, 0.42, 0.6)).astype(np.float32),
        "ribs": (np.abs(reach * 5 % 1.0 - 0.5) < 0.40).astype(np.float32),   # seams in the cast iron
        "near": 0.0, "soak": 0.0, "fire": 0.0, "kick": 0.0, "snap": 0.0, "wave": 9.0, "back": 9.0,
        "lean": 0.0, "lean_to": 0.0, "pass": 0.0, "current": 0.0, "press": 0.0, "hands": [], "n": 0, "burst": 9.0, "was": False,
    }


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, reach, hot, face = s.ear, v["reach"], v["hot"], v["face"]
    if f.discontinuity:
        v["hands"], v["burst"], v["wave"], v["back"] = [], 9.0, 9.0, 9.0
        v["near"] = v["soak"] = v["fire"] = 0.0
    beats, alive = dt / s.span, min(1.0, 3 * f.energy)
    raging = s.storm > (0.35 if v["was"] else 0.5)   # loud stretches between the choruses stay hot
    if v["was"] and not raging:   # they part, and each keeps a little of the other
        v["near"], v["soak"] = 0.45, 0.25
    v["was"] = raging
    v["fire"] += (raging - v["fire"]) * (1 - np.exp(-beats / (0.15 if raging else 1.5)))
    fire, cool = v["fire"], 1 - v["fire"]
    build = ear.lift * (not raging)

    for name in ("wave", "back", "burst"):
        v[name] += beats
    if ear.kick:
        v["kick"], v["wave"] = 1.0, 0.0
    snared = ear.snap and v["snap"] < 0.35 and not ear.kick
    if snared:
        v["snap"], v["back"] = 1.0, 0.0
    v["kick"] *= np.exp(-beats / 0.6)
    v["snap"] *= np.exp(-beats / 0.6)
    kick, snap = v["kick"], v["snap"]
    if f.pad["part"].pressed:
        v["near"], v["soak"] = 0.0, 0.0
    if s.drop or f.pad["touch"].pressed:
        v["burst"], v["hands"] = 0.0, []
    if not raging:
        v["near"] = min(1.0, v["near"] + beats * (0.011 if s.drive > 0.4 else 0.006) + beats * 0.03 * build)
        if snared and v["near"] > 0.85:
            v["soak"] = min(1.3, v["soak"] + 0.022)
    v["press"] += (build - v["press"]) * (1 - np.exp(-beats / 1.0))

    # --- apart, then touching: two cast blocks sliding down the frame towards the joint -----------
    if cool > 0.02:
        shove = 0.24 * kick * s.drive * f.knob["shove"]
        gap = max(0.0, 1.45 * (1 - v["near"]) - shove)
        long = (0.60 + 0.20 * ear.rumble + 0.25 * v["near"]) * (1 - 0.72 * v["press"])
        block = np.clip((reach - gap) * 20, 0, 1) * np.clip((gap + long - reach) * 20, 0, 1) * v["ribs"]
        if s.drive < 0.5:   # out of the beat they breathe, one in and one out
            sway = 0.5 + 0.5 * np.sin(2 * np.pi * v["current"] / 2 + np.pi * hot + 2.2 * reach)
            block *= 0.35 + 0.65 * sway
        own = np.clip((reach - v["soak"]) * 3.5, 0, 1)[:, None]   # 1 where it still has its old heat
        turning = own * (1 - own) * 4
        old, mark = v["old"], v["mark"]
        tone = c["rose"] + (old - c["rose"]) * own
        tone = tone + (mark - tone) * (turning * 0.8 * (v["soak"] > 0.05))
        rgb += tone * (block * face * cool * alive * (0.45 + 0.4 * max(kick, 0.6 * snap) * s.drive) * (1 - 0.4 * v["press"]))[:, None]
        # the leading faces ring on the snare
        lip = np.clip(1.4 - np.abs(reach - gap - 0.05) * 14, 0, 1)
        rgb += c["blush"] * (lip * face * snap * s.drive * cool * (0.35 + 0.65 * v["near"]))[:, None]
        # snares also strike the far ends, so the posts answer while the blocks are in the middle
        ends = np.clip((reach - 2.0 + 0.5 * snap) * 14, 0, 1) * snap * s.drive
        rgb += old * (ends * face * cool * alive * (1 - 0.7 * v["press"]))[:, None]
    v["current"] += beats * (0.25 + 0.35 * fire + 0.5 * kick * fire)

    # --- one temperature ----------------------------------------------------------------------------
    if fire > 0.02:
        order = (0, 1, 2, 3) if s.drops < 2 or s.drops % 2 else (2, 3, 0, 1)
        scene = order[s.scene % 4]
        deep = np.zeros(g.n, np.float32)
        pale = np.zeros(g.n, np.float32)
        if scene == 0:   # beats go out from the joint and come home
            out, home = 1.7 * v["wave"], 2.0 - 1.7 * v["back"]
            deep = np.clip((0.40 - np.abs(reach - out)) * 14, 0, 1) * (out < 2.4)
            pale = np.clip((0.27 - np.abs(reach - home)) * 14, 0, 1) * (home > -0.3)
            deep = np.maximum(deep, np.clip((0.15 + 0.42 * ear.rumble - reach) * 14, 0, 1))
        elif scene == 1:   # leaning on each other: one beam through both, tipping over on every beat
            if ear.beat:
                v["lean_to"] += np.pi / 8
            v["lean"] += (v["lean_to"] - v["lean"]) * (1 - np.exp(-beats / 0.15))
            a, b = np.cos(v["lean"]), np.sin(v["lean"])
            off, along = np.abs(g.y * a - g.x * b), g.x * a + g.y * b
            deep = np.clip((0.30 + 0.24 * kick - off) * 14, 0, 1)
            pale = np.clip((0.10 + 0.16 * snap - off) * 14, 0, 1) * (along > 0)
            cross = np.abs(g.x * a + g.y * b)
            deep = np.maximum(deep, 0.9 * snap * np.clip((0.3 * snap - cross) * 14, 0, 1))
        elif scene == 2:   # straight through each other, and lit twice where they overlap
            v["pass"] += beats / 4
            swing = 1.02 * np.cos(2 * np.pi * v["pass"])
            wide = 0.32 + 0.16 * kick
            one = np.clip((wide - np.abs(g.x + swing)) * 14, 0, 1)
            two = np.clip((wide - np.abs(g.x - swing)) * 14, 0, 1)
            deep, pale = np.maximum(one, two), one * two
            rgb += c["frost"] * (one * (1 - two) * (np.abs(g.x + swing) > wide - 0.11) * face * fire)[:, None]
            rgb += c["furnace"] * (two * (1 - one) * (np.abs(g.x - swing) > wide - 0.11) * face * fire)[:, None]
            deep = np.maximum(deep, np.clip((snap * 0.55 - np.abs(g.y)) * 14, 0, 1) * snap)
        else:   # one current running through both, from the cold end to the hot
            place = (v["flow"] - 1.6 * v["current"]) % 1.0
            deep = np.clip((0.34 + 0.14 * kick - place) * 14, 0, 1) * np.clip(place * 14, 0, 1)
            pale = np.clip((0.12 - np.abs(place - 0.12)) * 14, 0, 1) * (0.35 + 0.65 * snap)
        power = fire * face * (0.8 + 0.2 * kick)
        rgb += c["rose"] * (deep * (1 - 0.6 * pale) * power)[:, None]
        rgb += c["blush"] * (pale * power)[:, None]
    # The drop: old colours driven out along the iron, with the shared one close behind
    gone = v["burst"]
    if gone < 3.0:
        front = 0.15 + 1.1 * gone
        rose = np.clip((front - reach) * 14, 0, 1) * np.clip((reach - front + 0.85) * 6, 0, 1)
        chased = np.clip((0.2 - np.abs(reach - front - 0.2)) * 14, 0, 1)
        rgb *= np.clip(gone - 1, 0, 1)
        rgb += (c["rose"] * rose[:, None] + v["old"] * chased[:, None]) * (face * np.clip((3 - gone) / 1.5, 0, 1))[:, None]
    # What each kept of the other, for good
    if s.drops and gone > 2:
        for idx, patch, name in v["kept"]:
            rgb[idx] *= (1 - patch)[:, None]
            rgb[idx] += c[name] * (patch * alive * (0.65 + 0.35 * kick))[:, None]
    rgb *= s.light

    # --- the hero: the lead presses a hand on the other one -------------------------------------------
    if h.note and alive > 0.3:
        v["n"] += 1
        side = -1 if v["n"] % 2 else 1
        v["hands"] = v["hands"][-3:] + [[0.0, side * (0.98 if v["n"] % 4 < 2 else 0.5), h.pitch]]
    front = v["front"]
    for i, one in enumerate(v["hands"]):
        if not (h.on and i == len(v["hands"]) - 1):
            one[0] += beats
        glow = np.exp(-one[0] / 0.7) * s.hero_light * f.knob["hands"] * alive
        if glow < 0.04:
            continue
        py = -0.75 + 1.5 * one[2] if abs(one[1]) > 0.9 else (1.0 if one[2] > 0.5 else -1.0)
        near = np.sqrt(np.square(v["fx"] - one[1]) + np.square(v["fy"] - py) + v["fz"])
        palm = np.clip((0.36 - near) * 16, 0, 1) * glow
        core = np.clip((0.2 - near) * 8, 0, 1)[:, None]
        tint = c["furnace"] if one[1] < 0 else c["frost"]
        rgb[front] *= (1 - 0.9 * palm)[:, None]
        rgb[front] += (tint + (1 - tint) * 0.65 * core) * palm[:, None]
    np.clip(rgb, 0, 1, out=rgb)
