"""Eight padlocks. A heavy gunmetal lump hangs on every corner and the edges between them lie dull and slack.
A small peach key walks to one lock after another and rattles in it, and every few tries a shackle springs and
its two ends shoot away down the edges. The drop pops all that are left: the locks fall down the posts and thud
on the floor, and the frame itself comes loose, four peach bars floating up to bump on the ceiling. Every eight
bars the loose frame turns over and drifts another way. On later drops it comes apart into two that pass each
other. When the song calms, the locks clunk shut again one by one.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "be free", "artist": "JEV", "bpm": 128.0, "seconds": 170}
SWATCHES = {"gun": "#33465e", "steel": "#a9c6e6", "peach": "#ff8748", "cream": "#ffe2c4", "lilac": "#8a6cff"}
LONG = 0.56  # half the length of a floating bar, metres


def setup(cube):
    at = Place(cube)
    d = at.gaps.astype(np.float32) * 2.6
    near, gap = at.near, d[np.arange(cube.n), at.near]
    # which way each light lies from its corner: 0 along x, 1 along y, 2 along z
    way = np.abs(cube.xyz - cube.corner_xyz[near]).argmax(axis=1)
    # a shackle uses two of a corner's three edges, always the post and one rail
    rail = np.where((near ^ (near >> 1) ^ (near >> 2)) & 1, 0, 2)
    others = [np.stack([cube.xyz[:, j] / 1.3 for j in range(3) if j != a], 1).astype(np.float32) for a in range(3)]
    return {
        "hero": Hero("voice", 320, 1100), "score": Score(), "at": at, "gap": gap, "near": near,
        "loop": (way == 1) | (way == rail), "others": others,
        "along": [np.flatnonzero(np.abs(cube.xyz[:, [j for j in range(3) if j != a]]).min(axis=1) > 0.94) for a in range(3)],
        "shut": np.ones(8), "sprung": np.full(8, 99.0), "clank": np.zeros(8),
        "from": 3, "to": 7, "step": 0.0, "tries": 0, "back": 0.0, "free": 0.0, "was": False, "sparks": [], "beat": 0.0,
    }


def paint(rgb, tone, much):
    """Add light only where there is some."""
    lit = np.flatnonzero(much > 0.004)
    rgb[lit] += tone * much[lit, None].astype(np.float32)


def next_lock(s, rng):
    """The key goes to a neighbour, shut ones first, and not straight back."""
    ways = [s["to"] ^ d for d in (4, 2, 1) if s["to"] ^ d != s["from"]]
    good = [w for w in ways if s["shut"][w] > 0.5] or ways
    s["from"], s["to"] = s["to"], int(good[int(rng.integers(len(good)))])


def render(f, rgb):
    st, c = f.state, f.colour
    h, at, y = st["hero"], st["at"], f.cube.xyz[:, 1]
    s = st["score"].follow(f, h)
    ear = s.ear
    db = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st.update(shut=np.ones(8), sprung=np.full(8, 99.0), clank=np.zeros(8), step=0.0, tries=0, back=0.0, free=0.0, was=False, sparks=[])
    alive = min(1.0, 0.25 + 3 * f.energy)
    shut, sprung, clank = st["shut"], st["sprung"], st["clank"]
    sprung += db
    clank *= np.exp(-db / 0.45)
    if s.drop:
        sprung[shut > 0.5] = 0.0
        shut[:] = 0.0
        st["was"], st["sparks"], st["free"] = True, [], 1.0
    loose = st["was"] and s.storm > 0.42
    st["free"] += (float(loose) - st["free"]) * (1 - np.exp(-db / (0.3 if loose else 2.0)))
    free = st["free"]
    if st["was"] and not loose and s.since > 20:  # calm again: they lock themselves, one a bar
        st["was"], st["back"] = False, 0.0
    if not st["was"] and s.drops and shut.sum() < 8 and st["tries"] % 5 != 4:
        st["back"] += db
        if st["back"] > 3:
            k = int(np.flatnonzero(shut < 0.5)[(int(s.ear.beats) * 3) % int((shut < 0.5).sum())])
            shut[k], clank[k], st["back"] = 1.0, 1.0, 0.0

    gap, near = st["gap"], st["near"]
    # --- the locks -----------------------------------------------------------------
    mine = shut[near]
    lump = at.corner
    rim = np.abs(gap - 0.335) < 0.035
    hit = clank[near]
    paint(rgb, c["gun"], (mine * lump * (0.75 + 0.6 * hit) * alive))
    paint(rgb, c["steel"], (mine * (rim * (0.35 + 0.65 * hit) + st["loop"] * ~at.corner * (np.abs(gap - 0.56) < 0.13) * (0.7 + 0.3 * hit)) * alive))
    # the slack frame between them, barely there
    paint(rgb, c["gun"], ((at.arm > 0.52) * (at.arm < 0.92) * 0.13 * alive * (1 - free)))
    # a sprung shackle: both its ends fly off down the edges
    gone = sprung[near]
    if (sprung < 2.2).any():
        fly = 0.45 + 1.0 * gone
        paint(rgb, c["cream"], (st["loop"] * (np.abs(gap - fly) < 0.13) * np.clip(1.6 - gone, 0, 1)))
    # kicks knock two locks across from each other
    if ear.beat and s.drive > 0.4 and not loose:
        k = (0, 5, 3, 6)[ear.beats % 4]
        clank[[k, 7 - k]] = np.maximum(clank[[k, 7 - k]], 0.75)

    # --- the drop: they fall, and lie there ------------------------------------------
    b = s.since
    if free > 0.02:
        fall = 1.3 - 2.45 * min(b, 1.0) ** 2
        if 1.0 < b < 1.6:
            fall += 0.9 * (b - 1.0) * (1.6 - b)
        body = np.abs(y - fall) < 0.27
        rest = np.clip(1.15 - b / 24, 0.35, 1)
        paint(rgb, c["gun"], ((at.post | at.corner) * body * free * (1.6 if b < 1 else 1.2 * rest)))
        paint(rgb, c["steel"], (at.post * (np.abs(np.abs(y - fall) - 0.25) < 0.03) * free * rest))
        thud = np.exp(-max(0.0, b - 1.0) / 0.7) if b >= 0.97 else 0.0
        paint(rgb, c["peach"], ((y < -1.15) * (gap > 0.3) * thud * 0.9))

        # --- the frame, weightless ---------------------------------------------------
        axis = (1, 0, 1, 2)[s.scene % 4]
        idx, side = st["along"][axis], st["others"][axis]
        two = s.drops >= 2
        age = max(0.0, b - 0.6) if b < 900 else 0.0
        up = 1 - np.exp(-age / 1.1)
        sway = np.sin(TAU * age / 8 - 1.2)
        pair = np.sign(side[idx, 0] * side[idx, 1])  # +1 and -1 are the two bars across from each other
        lean = 0.16 * np.sin(TAU * age / 16) * side[idx, 0] + 0.13 * np.cos(TAU * age / 16) * side[idx, 1]
        mid = (0.66 * sway * (pair if two else 1.0) + 0.12 + lean) * up - 0.72 * (1 - up) + 0.05 * ear.thump
        line = f.cube.xyz[idx, axis]
        off = np.abs(line - mid)
        inside = off < LONG
        cap = np.abs(off - LONG) < 0.07
        tone = np.where((pair > 0)[:, None], c["peach"], c["lilac"]) if two else np.broadcast_to(c["peach"], (len(idx), 3))
        shown = free * np.clip(b * 2.2 - 1.2, 0, 1)
        rgb[idx] += tone * (inside * shown * (0.50 + 0.25 * ear.thump + 0.25 * h.shine))[:, None]
        rgb[idx] += c["cream"] * (cap * shown)[:, None]
        # it bumps on the ceiling, softly
        far = f.cube.xyz[:, axis] * (1.0 if axis == 1 or not s.scene % 2 else -1.0)
        tap = np.exp(-np.square((sway - 1) / 0.10)) * shown
        paint(rgb, c["cream"], ((far > 1.2) * (gap > 0.3) * tap * 0.55))

    rgb *= s.light

    # --- the key ----------------------------------------------------------------------
    st["beat"] += db
    if free < 0.6:
        st["step"] += db
        if st["step"] >= 4:
            st["step"] -= 4
            st["tries"] += 1
            if st["tries"] % 4 == 3 and shut.sum() > 3 and shut[st["to"]] > 0.5 and s.togo > 6:
                shut[st["to"]], sprung[st["to"]] = 0.0, 0.0
            next_lock(st, f.cube.rng)
        walk = st["step"] / 2
        there = 1.0 if walk >= 1 else walk * walk * (3 - 2 * walk)
        there = 0.12 + 0.72 * there
        if walk >= 1:  # rattling in the lock, harder on each sung note
            there += (0.02 + 0.03 * h.level) * np.sign(np.sin(TAU * 2 * st["step"]))
            if h.note:
                clank[st["to"]] = 1.0
        idx, along = f.cube.route(st["from"], st["to"])
        back = (there - along) * 2.6
        bit = (np.abs(back) < 0.09) * 1.0
        teeth = ((back > 0.15) * (back < 0.80) * ((back * 6.2) % 1.0 < 0.62)) * 1.0
        glow = (0.65 + 0.35 * h.shine) * (1 - free) * s.hero_light * alive
        rgb[idx] = np.maximum(rgb[idx], (c["cream"] * bit[:, None] + c["peach"] * teeth[:, None]) * glow)
        if walk >= 1:
            hole = (near == st["to"]) * (gap < 0.2)
            paint(rgb, c["peach"], (hole * (0.35 + 0.65 * h.shine) * (1 - free) * s.hero_light))

    # --- the voice, once it's free: every note lets a light go, up a post and away -------
    if free > 0.4:
        if h.note and s.since > 1.5:
            st["sparks"] = st["sparks"][-5:] + [[0.0, (len(st["sparks"]) * 3 + ear.beats) % 4, h.pitch]]
        for one in st["sparks"]:
            one[0] += db
            rise = -0.9 + 1.0 * one[2] + 1.5 * one[0]
            dot = at.post * (at.quarter == one[1]) * np.clip(1.6 - np.abs(y - rise) / 0.10, 0, 1)
            if rise > 1.2:  # and out along the top
                dot = (y > 1.2) * (at.quarter == one[1]) * np.clip(1.6 - np.abs(gap - (rise - 1.2)) / 0.10, 0, 1)
            paint(rgb, c["cream"], (dot * free * np.clip(2.6 - one[0], 0, 1) * s.hero_light * 1.2))
        st["sparks"] = [one for one in st["sparks"] if one[0] < 2.6]
    np.clip(rgb, 0, 1, out=rgb)
