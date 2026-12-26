"""The jaws at the quarry. Two ridged iron plates stand in a V, wide at the roof and a finger apart at the
floor. A blue-grey boulder drops in at the lip and every kick bites it: it falls a notch, smaller, and the rust
teeth beside it glow with the strain. What's left is spat out of the gap as hard little cubes of gravel that hop
along the floor and up the posts in sixteenths; each stab of the riff cracks the rock white and throws more.

Intro: one plate alone, chewing pebbles, then both. Breakdown: the biggest rock hangs at the lip, swelling, while
rust dust sinks past it. Drop: it falls in and jams, jaws trembling and red hot, for four beats; then it splits,
the halves fly apart and the gravel bursts out. Second drop: the jaws have turned a quarter, run hotter, and there
is ore in the stone.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Krush Groove", "artist": "Wax Motif", "bpm": 126.0, "seconds": 262}
SWATCHES = {"stone": "#3a62b8", "dark": "#5a4a86", "chip": "#cfe4ff", "rust": "#d42a06", "hot": "#ff5a08", "ore": "#ffc21a"}
FALLS = np.array([0.95, 0.38, -0.30, -0.95])   # where the rock sits after each bite
SIZES = np.array([0.46, 0.33, 0.22, 0.13])
CELL = 0.03
BITS = 48


def setup(cube):
    at = Place(cube)
    views = []
    for u, v in ((at.x, at.z), (at.z, at.x)):  # the V seen along one side of the cube, then along the other
        rail = (at.y < -0.8) & (np.abs(v) > 0.8) & (np.abs(u) < 0.85)
        post = (np.abs(u) > 0.8) & (np.abs(v) > 0.8)
        way = np.where(rail, np.abs(u), 1.0 + (at.y + 1))
        cell = np.clip((way / CELL).astype(int), 0, 109) + 110 * ((u > 0) * 1 + (v > 0) * 2)
        cell[~(rail | post)] = 440  # nothing lands here
        flat = (np.abs(at.y) > 0.8) & (np.abs(v) > 0.8) & (np.abs(u) < 0.85)  # rails between the jaws
        iron = np.where(flat, np.abs(u), np.where(post, at.y, v))
        views.append({"u": u.astype(np.float32), "cell": cell, "flat": flat, "tooth": iron.astype(np.float32),
                      "crack": np.abs(u - 0.22 * np.sign(np.sin(at.y * 9 + v * 5)) * (np.sin(at.y * 23) > 0))})
    lump = 0.10 * np.sin(at.lane * 40) + 0.06 * np.sin(at.lane * 97)
    vein = (np.sin(at.y * 9 + at.x * 8 + at.z * 6 + at.lane * 6) > 0.55).astype(np.float32)
    chunk = np.floor(at.y * 3.3 + at.lane * 3) * 3 + np.floor((at.x + at.z) * 2.6)  # the rock's flat faces, some in shadow
    facet = (0.22 + 0.78 * ((np.sin(chunk * 12.9 + at.quarter * 3) * 43.7) % 1.0) ** 1.4).astype(np.float32)
    return {"hero": Hero("stab", 300, 1100), "score": Score(), "at": at, "views": views, "lump": lump.astype(np.float32), "facet": facet, "y": at.y.astype(np.float32), "small": np.where(at.corner, 0.3, 1.0).astype(np.float32), "vein": vein,
            "rng": cube.rng, "rock": np.array([0.95, -0.3]), "fat": np.array([0.4, 0.2]), "bite": 0, "slip": 0.0, "heat": 0.0,
            "crack": 0.0, "dust": 0.0, "split": 99.0, "burst": False, "jam": 0.0,
            "age": np.full(BITS, 99.0), "path": np.zeros(BITS, int), "pace": np.ones(BITS), "leap": np.ones(BITS), "next": 0}


def spit(st, many, force=1.0):
    k = (st["next"] + np.arange(many)) % BITS
    st["next"] = (st["next"] + many) % BITS
    st["age"][k] = -0.25 * (np.arange(many) // 4)  # they leave the gap a sixteenth apart
    st["path"][k] = np.arange(many) + st["rng"].integers(0, 4)
    st["pace"][k] = st["rng"].uniform(0.7, 1.3, many)
    st["leap"][k] = st["rng"].uniform(0.35, 1.25, many) * force


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["age"][:] = 99.0
        st["split"], st["jam"] = 99.0, 0.0
    far = f.track.progress if f.track else None
    second = s.drops >= 2 or s.drops > 0 and (far or 0) > 0.5  # also when mixed in late
    view = st["views"][1 if second else 0]
    u, flat = view["u"], view["flat"]
    alive = min(1.0, 3 * f.energy)
    working = s.drive > 0.4
    act = 9 if s.drops else s.opened // 32

    # --- the drop: it jams, then gives
    if s.drop:
        st["jam"], st["burst"], st["split"] = 1.0, True, 99.0
        st["rock"][:] = 1.3
    jammed = s.since < 4
    if st["burst"] and not jammed:
        st["burst"], st["split"], st["bite"] = False, 0.0, 0
        spit(st, 32, 1.4)
    st["split"] += beats

    # --- the bite
    if ear.beat and working and not jammed:
        st["bite"] += 1
        st["slip"] = 1.0
        if st["bite"] % 4 == 3:
            spit(st, 8)
        for k in (0, 1):
            if (st["bite"] + 2 * k) % 4 == 0:  # a new rock tips in from above
                st["rock"][k], st["fat"][k] = 1.5, 0.5
    st["slip"] *= np.exp(-beats / 0.3)
    if h.note:
        st["crack"] = 1.0
        if working:
            spit(st, 4, 0.8)
    st["crack"] *= np.exp(-beats / 0.45)
    st["heat"] += ((1.0 if jammed else 0.25 + 0.3 * second if working else 0.0) - st["heat"]) * (1 - np.exp(-beats / 0.8))

    grow = {0: 0.6, 1: 0.8}.get(act, 1.0)
    pair = act > 8 and s.scene % 2 == 1 and working
    stone = np.zeros(at.n, np.float32)
    strain = np.zeros(at.n, np.float32)
    squeeze = 0.16 * st["slip"]
    for k in (0, 1):
        if k and not pair:
            continue
        if jammed:
            y0, tall, wide = 0.35 + 0.02 * np.sin(s.since * 2 * np.pi * 4), 0.62, 1.0
            st["rock"][0] += (y0 - st["rock"][0]) * (1 - np.exp(-beats / 0.08))
            st["fat"][0] = tall
        elif not working:
            swell = np.clip(1 - s.togo / 32, 0, 1)
            y0, tall = 1.0 + 0.04 * np.sin(f.t / s.span * np.pi / 4), 0.22 + 0.38 * swell
            st["rock"][0] += (y0 - st["rock"][0]) * (1 - np.exp(-beats / 0.6))
            st["fat"][0] += (tall - st["fat"][0]) * (1 - np.exp(-beats / 1.0))
        else:
            b = (st["bite"] + 2 * k) % 4
            st["rock"][k] += (FALLS[b] - st["rock"][k]) * (1 - np.exp(-beats / 0.10))
            st["fat"][k] += (SIZES[b] * grow - st["fat"][k]) * (1 - np.exp(-beats / 0.12))
        y, tall = st["rock"][k], st["fat"][k]
        gap = 0.10 + 0.42 * (np.clip(y, -1, 1) + 1) - squeeze
        off = np.abs(st["y"] - y) - tall * (1 + 3 * st["lump"] * (~flat))
        here = np.where(flat, np.maximum(off, np.abs(u) - gap * grow - st["lump"]), off)
        stone = np.maximum(stone, np.clip(0.5 - here / 0.03, 0, 1))
        strain = np.maximum(strain, np.clip(1 - (np.abs(st["y"] - y) - tall) / 0.6, 0, 1) ** 2)

    # --- iron: teeth lit only where they are working
    teeth = (((view["tooth"] + 0.04 * st["slip"]) / 0.21) % 1.0 < 0.42)
    plate = ~flat | (np.abs(u) > 0.10 + 0.42 * (at.y + 1) - squeeze + 0.08)
    iron = teeth * plate * (0.07 + strain * (0.6 + 0.4 * st["slip"] + 0.4 * st["heat"])) * (1 - stone)
    if act == 0:
        iron = iron * (u < -0.5)
        stone = stone * (u < 0.1)
    metal = c["rust"] * (1 - st["heat"]) + c["hot"] * st["heat"]
    rgb += iron[:, None] * metal * (0.9 * alive)

    # --- the rock, and its cracks
    body = st["facet"] * (0.9 + 0.35 * st["slip"] + 0.5 * jammed)
    if jammed:
        st["crack"] = max(st["crack"], (s.since / 4) ** 2)
    lit = stone * body
    rgb += lit[:, None] * (c["dark"] if second else c["stone"]) * alive
    if second:
        rgb += (stone * st["vein"] * 0.95)[:, None] * c["ore"] * alive

    # --- split: the two halves fly out along the rails and up and down the posts
    if st["split"] < 2.5:
        q = st["split"]
        go = 1 - np.exp(-q / 0.5)
        half = np.abs(np.where(flat, np.abs(u) - go, np.abs(at.y - 0.3) - 1.0 * go)) < 0.16 * (1 - q / 2.5) + 0.03
        side = (np.abs(u) > 0.8) | flat
        rgb += (half * side * (1 - q / 2.5))[:, None] * c["chip"] * 0.95

    # --- rust dust at the lip, sinking in the quiet
    st["dust"] = (st["dust"] + beats / 16) % 1.0
    deep = 0.3 if working else 1.5
    speck = ((at.grain * 5 + st["dust"] + st["y"] * 0.8) % 1.0 < (0.03 if working else 0.10)) & (st["y"] > 1 - deep)
    rgb += (speck * (0.55 * (1 - stone)))[:, None] * c["hot"] * alive

    rgb *= s.light
    # --- the hero: the white cracks and the gravel
    if st["crack"] > 0.04:
        line = (view["crack"] < 0.05) | (np.abs((st["y"] * 3.1 + 7 * at.lane) % 1.0 - 0.5) < 0.05)
        rgb += (stone * line * st["crack"] * 1.0)[:, None] * c["chip"] * s.hero_light * alive

    st["age"] += beats
    age = np.floor(st["age"] * 4) / 4 + 0.05  # they jump in sixteenths
    on = (st["age"] >= 0) & (st["age"] < 3)
    if on.any():
        a, pace = age[on], st["pace"][on]
        run = a * pace * 0.9
        after = np.maximum(run - 1, 0)
        hop = st["leap"][on] * np.abs(np.sin(np.pi * after * 0.8)) * np.exp(-after * 0.45)
        place = np.clip(((np.minimum(run, 1) + hop) / CELL).astype(int), 2, 107) + 110 * (st["path"][on] % 4)
        grid = np.zeros(441, np.float32)
        for d in (-2, -1, 0, 1, 2):
            np.maximum.at(grid, place + d, (1 - (a / 3) ** 2).astype(np.float32))
        grid[440] = 0
        rgb += (grid[view["cell"]] * st["small"])[:, None] * (c["ore"] if second and s.scene % 2 == 0 else c["chip"]) * s.hero_light
    np.minimum(rgb, 1.0, out=rgb)
