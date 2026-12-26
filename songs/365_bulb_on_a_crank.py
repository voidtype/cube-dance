"""Emerald City, and the trick behind it. Spires of cut emerald push up through the floor at different
speeds, each with a hard mint tip, and their facets glint although nobody can see where the light comes
from. A yellow brick road runs along the front of the floor to a gate in the middle, a brick a beat.

The drop pulls the little curtain aside: black drapes part from the middle of the front, and there is
one warm bulb on a crank. From then on every glitter plainly belongs to it. It's hauled round the front of the
frame a quarter turn a beat, and whatever it passes blazes mint and goes dead behind it. The kick throws
the spires up, the snare cracks half the facets white, the road winds up the posts. Later the bulb swings on
its cord instead, and then the crank runs backwards at double speed.

The tune builds: each note shoots one tower of the front up to the roof, a pale green needle.
"""

import numpy as np

from cube_dance.program import colour
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Emerald City", "artist": "Hugh Hardie/Pola & Bryson", "bpm": 174.0, "seconds": 315}
SWATCHES = {"emerald": "#00c853", "bottle": "#005a36", "mint": "#38ffa0", "brick": "#ffd000", "bulb": "#ffb04a"}
TOWERS = 8  # across the front


def setup(cube):
    at, rng = Place(cube), cube.rng
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    along = p[np.arange(cube.n), axis]
    post = axis == 1
    # Facets: every edge is cut in seven, and every face of a corner piece is one more
    facet = at.edge * 7 + np.clip(((along + 1) * 3.5).astype(int), 0, 6)
    facet = np.where(at.corner, 84 + at.near * 3 + np.abs(p).argmax(axis=1), facet)
    count = 108
    size = np.maximum(np.bincount(facet, minlength=count), 1)
    middle = np.stack([np.bincount(facet, p[:, j], count) / size for j in range(3)], 1)
    normal = middle * 0.35 + rng.normal(size=(count, 3)) * 0.75
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    # Spires: every strip of a post is its own, and the rails are cut into blocks that belong to one
    names = np.where(post, at.run + 400, at.edge * 10 + np.clip(((along + 1) * 3).astype(int), 0, 5))
    _, spire = np.unique(names, return_inverse=True)
    spires = int(spire.max()) + 1
    return {
        "hero": Hero("stab", 320, 1300), "score": Score(), "at": at, "facet": facet, "middle": middle,
        "normal": normal, "tone": (0.55 + 0.45 * rng.random(count)).astype(np.float32), "half": rng.permutation(count) % 2,
        "spire": spire, "tall": np.full(spires, 0.1), "want": np.full(spires, 0.1), "pace": rng.uniform(0.25, 1.0, spires),
        "post": post, "rail": axis == 0, "floor": (axis == 0) & (at.y < -0.8) & (at.z > 0),
        # height as a spire sees it: floor rails are its foot, roof rails its very top
        "high": np.where(post, at.up, np.where(at.y < 0, 0.02, 0.97)).astype(np.float32),
        "front": np.where(at.z > 0.5, 1.0, 0.4).astype(np.float32),
        # The road: in from both ends of the floor to the gate, then on up the two front posts
        "road": np.where(at.z > 0.7, np.where((axis == 0) & (at.y < 0), np.abs(at.x), np.where(post, 1 + at.up * 2, 9)), 9).astype(np.float32),
        "tower": np.clip(((at.x + 1) / 2 * TOWERS).astype(int), 0, TOWERS - 1), "faces": at.z > 0.75,
        "needle": np.zeros(TOWERS), "turn": 0, "beat": 9.0, "crack": 0.0, "walk": 0.0, "step": 0, "flip": 0, "hidden": 0.0,
        "metal": np.array([colour(SWATCHES[k]) for k in ("emerald", "bottle", "mint", "brick", "bulb")]),
    }


def render(f, rgb):
    m, h, g = f.state, f.state["hero"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    if f.discontinuity:
        m["needle"][:] = 0
        m.update(crack=0.0, beat=9.0)
    alive = min(1.0, 3 * f.energy)
    full = float(np.clip(1.5 * max(s.storm, s.drive * (s.drops > 0)) - 0.25, 0, 1))
    front, high = m["front"], m["high"]
    scene = (s.scene + (s.drops > 1)) % 3

    # --- the beat ------------------------------------------------------------------------
    m["beat"] += beats
    m["crack"] = 1.0 if ear.snap else m["crack"] * np.exp(-beats / 0.35)
    if ear.snap:
        m["flip"] ^= 1
    want, tall = m["want"], m["tall"]
    if ear.beat:
        m["beat"], m["turn"] = 0.0, m["turn"] + 1
        low, top = (0.15, 0.55 + 0.45 * min(1.0, s.opened / 96)) if full < 0.5 else (0.2, 1.0)
        some = rng.random(len(want)) < 0.25 + 0.35 * full
        want[some] = rng.uniform(low, top, int(some.sum()))
    if s.drive < 0.4:  # with no beat they sink back, slowly, each to its own height
        want += (0.12 + 0.5 * m["pace"] - want) * min(1.0, 0.1 * beats)
    speed = m["pace"] * (0.6 + 4.0 * full) + 5.0 * full * ear.thump
    tall += (want - tall) * (1 - np.exp(-beats * speed))
    swing = min(1.0, m["beat"] / 0.7)
    swing = swing * swing * (3 - 2 * swing)
    m["walk"] += beats * (0.25 + 0.75 * s.drive)

    # --- where the bulb is --------------------------------------------------------------------
    if full > 0.3 and s.drops:
        if scene == 1:  # swinging on its cord from the middle of the roof
            goal = 0.75 - 0.42 * np.sin(np.pi * (m["turn"] + swing) / 2)
        else:
            goal = (m["turn"] - 1 + swing) * (0.25 if scene == 0 else -0.5)
        goal = 0.25 if s.since < 1.2 else goal  # found hanging from the middle of the roof
        a = 2 * np.pi * goal
        lamp = np.array([np.cos(a), np.sin(a)])
        lamp = lamp / np.abs(lamp).max()
        bulb = np.array([lamp[0], lamp[1], 1.0])
    else:  # behind the curtain: somewhere inside, drifting
        m["hidden"] += beats / 16
        a = 2 * np.pi * m["hidden"]
        bulb = np.array([0.8 * np.cos(a), 0.6 * np.sin(1.7 * a), 0.3 + 0.3 * np.sin(a)])

    # --- cut emerald: a facet answers when it's turned to the bulb --------------------------------
    ray = bulb - m["middle"]
    far = np.linalg.norm(ray, axis=1)
    facing = (ray * m["normal"]).sum(axis=1) / np.maximum(far, 0.1)
    glint = np.clip((np.abs(facing) - 0.72) * 9, 0, 1)
    near = np.clip(2.0 - far / 0.72, 0, 1)
    glitter = np.maximum(near, glint * np.clip(1.9 - far, 0, 1) * 0.6) if full > 0.3 else glint * 0.55
    split = (m["half"] == m["flip"]) * m["crack"] * (0.25 + 0.75 * s.drive)
    facet = m["facet"]
    shine, struck, tone = glitter[facet], split[facet], m["tone"][facet]

    # --- the spires --------------------------------------------------------------------------
    top = tall[m["spire"]]
    stone = high < top
    tip = stone & (high > top - 0.10) & (m["post"] | (g.y > 0))
    k = alive * front
    # Once the bulb is out, stone far from it is only a dark shape
    town = 0.6 if full < 0.3 else 0.22 + 1.1 * np.clip(1.6 - far / 1.5, 0, 1)[facet]
    emerald = stone * tone * k * town * (0.42 + 0.33 * ear.thump * s.drive + 0.35 * shine)
    bottle = stone * k * 0.35 * town
    mint = tip * k * (0.6 + 0.4 * full) + np.maximum(stone, full * (shine > 0.5)) * shine * k * (0.9 + 0.25 * ear.thump) + struck * stone * k * 0.8

    # --- the yellow brick road -----------------------------------------------------------------
    road = m["road"]
    lay = (road * 5 + m["walk"]) if full < 0.5 else (road * 5 - 2 * m["walk"])
    bricks = (road < 1 + 2.1 * full * (scene == 2)) & (lay % 1.0 < 0.72)
    laid = (np.floor(lay) % 4 == 0)
    brick = bricks * alive * (0.22 * (1 - 0.7 * full) + 0.8 * laid * (0.4 + 0.6 * ear.thump)) * np.where(road < 1, 1.0, 0.75 * laid)
    gate = (road < 0.16) * alive * (0.5 + 0.5 * h.level)
    brick = np.maximum(brick, gate)
    plain = 1 - 0.8 * (brick > 0)
    emerald, bottle, mint = emerald * plain, bottle * plain, mint * plain

    # --- the bulb itself -------------------------------------------------------------------------
    lit = np.zeros_like(emerald)
    if full > 0.3 and s.drops:
        gap = np.hypot(g.x - bulb[0], g.y - bulb[1])
        lit = m["faces"] * np.clip(1.5 - gap / (0.30 + 0.25 * max(0.0, 1 - s.since / 3)), 0, 1) * alive * 1.5
        dim = 1 - 0.95 * np.clip(lit, 0, 1)  # nothing green on the glass
        emerald, bottle, mint, brick = emerald * dim, bottle * dim, mint * dim, brick * dim
        if s.since < 4:  # the curtain: black, parting from the middle, with a lit hem
            open_ = 1.25 * np.clip((s.since + 0.25) / 1.1, 0, 1)
            wide = np.abs(g.x)
            seen = wide < open_
            hem = (np.abs(wide - open_) < 0.07) * front * 0.9
            emerald, bottle, brick = emerald * seen, bottle * seen + 0.6 * ~seen * (g.x * 9 % 1.0 < 0.3), brick * seen
            mint = mint * seen + hem
    drawn = np.stack((emerald, bottle, mint, brick, lit), 1) @ m["metal"]
    rgb += (drawn * (s.light * (1 - 0.22 * h.shine))).astype(np.float32)

    # --- the tune: a tower shot up to the roof ----------------------------------------------------
    if h.note:
        m["step"] = (m["step"] + 3) % TOWERS
        m["needle"][m["step"]] = 1.0
    needle = m["needle"]
    held = max(0.0, h.level * h.on)
    needle *= np.exp(-beats / 0.45)
    needle[m["step"]] = max(needle[m["step"]], 0.6 * held * (h.since < 0.8))
    if needle.max() > 0.03:
        glow = needle[m["tower"]] * m["faces"] * alive * s.hero_light * (1 - 0.35 * full)
        rgb += (glow[:, None] * (0.92 * m["metal"][2] + 0.08)).astype(np.float32)
