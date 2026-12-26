"""Rare Earth: a black quarry with four minerals in it that nobody has named.

At first the frame is only a pit: a dull feldspar-pink ledge round the rim, and two buckets on one
line, one going down a front post as the other comes up, bringing nothing but grey. When a pick
strikes, a thread of odd colour shows in the rock, rose on one front post and sea green on the other.
The drop splits the pit open one post at a time, four bangs in four beats, each crack racing along the
frame from where the pick hit: rose, green, lilac, silvery yellow, all in broken facets with black
rock between. The bass forces the seams wider. Then the buckets haul the colours out, the rock turns
to sliding strata, and one great fault swings through the whole pit. The second drop starts with
lilac and yellow in front, and goes straight to strata.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Rare Earth", "artist": "Break", "bpm": 174, "seconds": 265}
SWATCHES = {"rose": "#ff5a78", "sea": "#16e08c", "lilac": "#8a4dff", "silver": "#e6e25a",
            "ledge": "#8f4a48", "grey": "#8a94a0", "spark": "#fff6e6"}
POSTS = ((-1, 1), (1, 1), (1, -1), (-1, -1))  # both front posts split first
STRIKE = (0.25, -0.3, 0.4, -0.1)              # how high the pick hits each one


def setup(cube):
    at = Place(cube)
    rng = np.random.default_rng(2631)
    reach, own = [], []
    for (sx, sz), y0 in zip(POSTS, STRIKE):
        off = np.maximum(np.abs(at.x - sx), np.abs(at.z - sz))
        off = np.where(off < 0.16, 0, off)
        reach.append(np.abs(at.y - y0) + off)   # how far a crack has to run to get here
        own.append(off)
    reach = np.array(reach, np.float32)
    nearest = np.array(own).argmin(axis=0)
    mine = reach[nearest, np.arange(cube.n)]
    flat = np.where(at.post, at.y, np.where(np.abs(at.x) < np.abs(at.z), at.x, at.z))
    chip = rng.random((64, 97)).astype(np.float32)
    row = (at.run * 7) % 97
    cell = ((flat + 1.2) * 9 + 2 * at.lane).astype(int) % 64   # facets about 14 cm long
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": at, "mine": mine * (0.8 + 0.4 * at.lane),
            "who": nearest, "chip": chip[cell, row], "tone": chip[(cell + 31) % 64, row],
            "strike": np.abs(at.y - np.array(STRIKE)[nearest]) + 3 * (~at.post),
            "xyz": np.asarray(cube.xyz, np.float32),
            "len": np.zeros(4), "hot": np.zeros(4), "pick": np.zeros(4), "n": 0, "haul": 0.0,
            "notch": 0.0, "goal": 0.0, "swing": 0.0, "picks": 0, "bass": 0.0}


def render(f, rgb):
    st, c, h, at = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["len"][:] = st["hot"][:] = st["pick"][:] = 0
    alive = 0.35 + 0.65 * min(1.0, 3 * f.energy)
    held = 0.25 + 0.75 * np.clip((s.togo - 1) / 10, 0, 1)      # the build closes in on itself
    minerals = np.array([c["rose"], c["sea"], c["lilac"], c["silver"]])
    if s.drops >= 2:
        minerals = minerals[[2, 3, 0, 1]]      # the second time it is lilac and yellow in front
    storm, who, y = s.storm, st["who"], at.y
    raging = storm > 0.5 or (s.drops > 0 and s.drive > 0.7)
    st["bass"] += (h.level - st["bass"]) * (1 - np.exp(-beats / 0.25))
    scene = (s.scene + (2 if s.drops >= 2 else 0)) % 4 if raging else -1

    if s.drops and s.since < 4:
        scene = 0                              # nothing else shows during the four bangs

    # --- what the drums do ---
    st["hot"] *= np.exp(-beats / 0.55)
    st["pick"] *= np.exp(-beats / (0.45 if raging else 0.9))
    if s.drop:
        st["n"], st["len"][:] = 0, 0.0
        st["goal"] = st["notch"]
    if ear.beat:
        n = st["n"]
        st["n"] += 1
        st["goal"] += 1
        if s.since < 3.7 and s.drops:
            st["hot"][min(3, int(s.since + 0.4))] = 1.4
        else:
            pair = n % 2
            st["hot"][[pair, pair + 2]] = 1.0
    if ear.snap:
        st["picks"] += 1
        st["pick"][st["picks"] % 2] = 1.0
        if raging:
            st["pick"][2 + st["picks"] % 2] = 1.0
    st["notch"] += (st["goal"] - st["notch"]) * (1 - np.exp(-beats / 0.12))
    st["haul"] += beats * (0.5 if raging else 0.25)
    st["swing"] += beats * 0.10

    # --- how far each seam is open ---
    if raging:
        wide = (1.15 if scene == 0 else 0.62) + 0.45 * st["bass"] * h.pitch + 0.3 * st["bass"]
        goal = np.full(4, wide) + 0.55 * np.minimum(st["hot"], 1)
        if s.since < 4 and s.drops:
            goal = np.where(np.arange(4) <= s.since + 0.1, 2.1, 0.0)
    else:
        thread = 0.16 + 0.25 * h.shine + 0.45 * s.drive
        goal = np.array([thread, thread, 0.3 * s.drive, 0.3 * s.drive]) * (0.35 + 0.65 * st["pick"]) * held
    st["len"] += (goal - st["len"]) * (1 - np.exp(-beats / np.where(goal > st["len"], 0.10, 0.6)))
    span = st["len"][who]
    crack = np.clip((span - st["mine"]) * 14, 0, 1)
    lip = np.clip(1 - np.abs(span - st["mine"] - 0.05) / 0.07, 0, 1) * (span > 0.1)
    facet = np.where(st["chip"] > 0.55, 0.30 + 0.70 * st["tone"], 0.03)
    tint = minerals[who]

    # --- the pit: rim, line and buckets ---
    quiet = 1 - 0.85 * storm
    rim = (y > 0.86) & ~at.post & (at.lane < 0.8)
    rgb += c["ledge"] * (rim * (0.42 + 0.3 * ear.thump * s.drive) * quiet * alive * held)[:, None]
    front = at.post & (at.z > 0)
    ride = np.cos(np.pi * st["haul"])
    ride = np.sign(ride) * abs(ride) ** 0.6 * 0.78
    if scene in (-1, 1):
        side = np.where(at.x < 0, 1.0, -1.0) * np.where(at.z > 0, 1.0, -1.0)
        gap = y - side * ride
        load = np.clip((0.24 if scene == 1 else 0.17) - np.abs(gap), 0, 0.02) * 50
        rope = (gap > 0.2) * (at.lane < 0.6)
        if scene == 1:
            swap = minerals[(who + s.scene + st["n"] // 4) % 4]
            rgb += swap * (at.post * load * 1.2 + at.post * rope * 0.25)[:, None]
            # a full bucket tips out along the rail where it stops
            tip = np.clip((abs(ride) - 0.45) * 3, 0, 1)
            floor = (np.sign(y) == np.sign(side * ride)) & ~at.post
            spill = np.clip((tip * 0.75 - (st["mine"] - 1)) * 8, 0, 1) * floor * (st["chip"] > 0.25)
            rgb += swap * (spill * 0.75)[:, None]
        else:
            rgb += c["grey"] * (front * (load * 0.95 + rope * 0.22) * alive * held)[:, None]
            bed = (y < -0.86) & ~at.post & (st["chip"] > 0.55)
            rgb += c["grey"] * (bed * (0.18 + 0.5 * ear.thump * s.drive) * alive * held)[:, None]

    # --- strata sliding past, one notch a beat ---
    if scene == 2:
        layer = (y + 1) * 3.2 + 0.7 * at.lane + st["notch"] + 0.35 * at.x
        band = np.floor(layer).astype(int)
        part = layer - band
        on = (part < 0.60 + 0.2 * st["bass"]) * (st["chip"] > 0.3)
        beat = 0.55 + 0.3 * st["bass"] + 0.25 * ear.thump * (band % 2 == st["n"] % 2)
        rgb += minerals[band % 4] * (on * beat * np.where(at.z > 0, 1.0, 0.6))[:, None]

    # --- one great fault through the whole pit ---
    if scene == 3:
        lean = 0.6 * np.sin(0.8 * st["swing"] * np.pi) + 0.25 * np.sin(np.pi * st["notch"] / 2)
        p = turned(st["xyz"], yaw=0.5 * np.sin(st["swing"] * 2), roll=0.75 + lean)
        away = np.abs(p[:, 1] + 0.12 * (st["chip"] - 0.5))
        gash = np.clip((0.34 + 0.22 * st["bass"] + 0.14 * ear.thump - away) * 16, 0, 1)
        side = np.where(p[:, 1] > 0, 0, 1) + 2 * (p[:, 0] > 0)
        rgb += minerals[side] * (gash * facet * 1.15)[:, None]

    # --- the seams themselves, the bass burning in them ---
    burn = (0.55 + 0.45 * st["bass"]) * (0.8 + 0.5 * st["hot"][who]) if raging else 0.75 * alive
    rgb += tint * (crack * facet * burn)[:, None]
    rgb *= s.light
    rgb += (0.5 * tint + 0.5 * c["spark"]) * (lip * (0.9 if raging else 0.5) * s.hero_light)[:, None]
    # the pick
    struck = st["pick"][who] * (span > 0.15 if raging else 0.8)
    chipx = np.clip((0.10 + 0.22 * struck - st["strike"]) * 20, 0, 1) * struck
    rgb += c["spark"] * (chipx * (0.95 if raging else 0.6) * s.hero_light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
