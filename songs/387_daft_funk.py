"""A pyramid stage in the dark: black slopes ruled with thin red lines, every fourth one chrome.

Each face of the cube is a slope. Its base is the bottom rail, its sides are the posts and its
tip is the middle of the top rail, where the lines from both posts meet. In the intro the lines
count up from base to tip, one a beat, on one side first, then two, then all four. The drop
splits it open at the points: the tips part, a white crack runs down the slopes, and gold blocks
of funk come out, one for each stab that's heard, and step down the sides half a beat at a time,
round the corners and out along the base. The next drop stands the pyramid on its tip and the
blocks climb. In the breakdown it's a black shape again: a red base, and one chrome line going up.
"""

import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Daft Funk", "artist": "Emperor", "bpm": 176.0, "seconds": 283}
SWATCHES = {"red": "#ff1408", "chrome": "#cfe6ff", "gold": "#ffb000", "amber": "#ff6a00", "white": "#fffaf0"}

ROWS = 24         # lines from the middle of the base, up a post, to the tip
STEP = 0.25       # a block's length and its step, where a whole edge is 1
STEPS = 8         # from one end of the slope to the other


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    half = (1 - np.minimum(1, np.abs(p[np.arange(cube.n), axis]))) / 2  # 0 at a corner, 0.5 mid-rail
    # How far up the slope: -0.5 mid-base, 0 at the foot of a post, 1 at its head, 1.5 at the tip
    slope = np.where(axis == 1, at.up, np.where(at.y < 0, -half, 1 + half)).astype(np.float32)
    row = np.clip((slope + 0.5) / 2 * ROWS, 0, ROWS - 1e-3)
    return {
        "hero": Hero("stab", 260, 1500), "score": Score(), "at": at, "slope": slope,
        "row": np.floor(row).astype(int), "line": np.abs(row % 1 - 0.5) < 0.24, "arm": at.quarter,
        "base": (axis != 1) & (at.y < 0),
        "blocks": [], "wait": 0.0, "next": 0, "count": 0.0, "open": 0.0, "tip": 0.0, "jolt": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, arm = s.ear, st["arm"]
    if f.discontinuity:
        st["blocks"], st["count"] = [], 0.0
    beats = f.dt / s.span
    storm = float(np.clip(1.6 * s.storm - 0.45, 0, 1))
    calm = float(np.clip((s.calm - 4) / 6, 0, 1)) * (1 - storm)
    flip = storm > 0.3 and s.drops > 0 and s.drops % 2 == 0  # every other drop stands on its tip
    slope = 1 - st["slope"] if flip else st["slope"]
    row = ROWS - 1 - st["row"] if flip else st["row"]
    line = st["line"]
    chrome = row % 4 == 3
    if s.drop:
        st["blocks"], st["wait"], st["next"], st["count"] = [], 0.0, 0, 0.0
    st["count"] += beats
    st["wait"] -= beats
    st["tip"] = 1.0 if h.note else st["tip"] * np.exp(-beats / 0.5)
    count = st["count"]
    scene = s.scene % 3
    heard = 0.4 + 0.6 * min(1.0, 2 * f.energy)

    # --- counting up: a line a beat, then a bar or two to look at it, then again ---------------
    rise = (1 - storm) * (1 - calm) * heard
    if rise > 0.02:
        fast = 2.0 if s.togo < 33 else 1.0  # twice as fast when a drop is near
        now = count * fast % 32
        act = min(2, s.opened // 28)
        sides = arm == 0 if act == 0 else arm % 2 == 0 if act == 1 else np.ones(len(arm), bool)
        on = line & sides & (row <= now)
        fresh = np.exp(-np.maximum(now - row, 0) / 1.2)
        glow = np.where(on, 0.6 + 0.6 * fresh, 0) * np.clip((32 - now) / 2, 0, 1) * rise
        rgb += np.where(chrome[:, None], c["chrome"], c["red"]) * glow[:, None]
        # The point answers the stabs once the count has reached it
        if now >= ROWS:
            rgb += c["gold"] * (((slope > 1.4) & sides) * st["tip"] * rise)[:, None]

    # --- the breakdown: a black shape, its base, and one line climbing it ------------------------
    if calm > 0.02:
        climb = count / 16 % 1.0 * 2.3 - 0.5
        behind = climb - slope
        rgb += c["red"] * (st["base"] * (0.4 + 0.4 * ear.voice) * calm)[:, None]
        trail = np.clip(1 - behind / 0.7, 0, 1) ** 2 * (behind > 0) * line
        rgb += c["chrome"] * ((trail * 0.9 + (np.abs(behind) < 0.05)) * calm * heard)[:, None]
        rgb += c["gold"] * ((np.abs(slope - 1.5) < 0.12) * st["tip"] * calm)[:, None]

    # --- the drop ---------------------------------------------------------------------------------
    goal = storm * (0.14 + 0.12 * ear.thump + 0.12 * (scene == 2))
    st["open"] += (goal - st["open"]) * (1 - np.exp(-f.dt / 0.04))
    mouth = 1.5 - st["open"]
    if storm > 0.02:
        # The ruled slopes stay as a drawing. In the third scene the count races up them.
        rule = np.full(len(slope), 0.42, np.float32)
        if scene == 2:
            chase = (count * 3 - row) % ROWS
            rule = np.where(chase < 7, 1.0 - chase / 9, 0.12)
        if s.since < 3:  # the crack runs down from the point and leaves the lines ringing
            front = 1.5 - s.since * 1.0
            rule = np.where(slope > front, 1.0 * np.exp(-s.since / 2) + 0.2, 0.15)
        glow = line * rule * (slope < mouth) * storm
        rgb += np.where(chrome[:, None], c["chrome"] * 0.9, c["red"]) * glow[:, None]
        if s.since < 3:
            crack = np.clip(2 - np.abs(slope - front) / 0.06, 0, 1)
            rgb += c["white"] * (crack * storm)[:, None]
    rgb *= s.light

    # --- the hero: a gold block for every stab, stepping down the side ------------------------------
    if storm > 0.4 and st["wait"] <= 0 and (h.note or h.on and st["wait"] < -1.0 or s.drop):
        k = st["next"]
        st["next"] += 1
        st["wait"] = 0.9 if scene != 1 else 0.45
        if s.drop:
            who = (0, 1, 2, 3)
        elif scene == 1:  # one side at a time, going round
            who = (k % 4,)
        else:  # two opposite sides, then the other two
            who = (k % 2, k % 2 + 2)
        st["blocks"] += [[0.0, a] for a in who]
    st["blocks"] = [b for b in st["blocks"] if b[0] < STEPS / 2 + 0.1][-20:]
    level = storm * s.hero_light
    for b in st["blocks"]:
        b[0] += beats
        steps = b[0] * 2
        whole = np.floor(steps)
        down = whole + min(1.0, (steps - whole) * 5)  # a quick step, then it stands
        head = 1.5 - STEP * down
        inside = (arm == b[1]) & (slope >= head) & (slope < head + STEP - 0.03)
        if not inside.any():
            continue
        land = np.exp(-(steps - whole) / 0.35)
        rgb[inside] = c["gold"] * ((0.72 + 0.28 * h.level) * level)
        lip = inside & (slope < head + 0.05)
        rgb[lip] = (c["gold"] * (1 - land) + c["white"] * land) * level
        # A dark stair under each block, so it keeps hard sides
        rgb[(arm == b[1]) & (slope < head) & (slope > head - 0.05)] *= 0.05
    if storm > 0.02:  # light from inside, at the edges of the split
        lips = np.abs(slope - mouth) < 0.035
        rgb[lips] += c["amber"] * ((0.5 + 0.5 * st["tip"]) * level)
