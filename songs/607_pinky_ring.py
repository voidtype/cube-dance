"""A pinky ring in a velvet booth. One fat square diamond sits on a single upper corner and glints, slow
and lazy, with the whistling synth. Below it three smoky burgundy lines, the booth, lean back a little on
each snare and the lowest one swells on each kick. The booth thins and darkens just before a hook. There's
no bang: at the hook the booth plumps up and the stone rolls along the top edge like a coin over knuckles,
tosses long champagne facets across the frame at every knuckle, and settles back on its corner. With the
beat gone only the gold band of the ring is left, one glint going round it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "13 Big Poppa (2005 Remaster)", "artist": "", "bpm": 169.04, "seconds": 252}
SWATCHES = {"velvet": "#7a0824", "wine": "#3a0418", "champagne": "#ffc873", "ice": "#eef6ff", "gold": "#d98a1c"}
HOME = 7
THERE_AND_BACK, ALL_ROUND, OTHER_WAY = (7, 3, 7), (7, 3, 2, 6, 7), (7, 6, 7)
LINES = (-1.17, -0.62, -0.05)  # the booth's horizontals, in metres


def setup(cube):
    at = Place(cube)
    xyz = np.asarray(cube.xyz, np.float32)
    ring = np.where(np.abs(at.x) > np.abs(at.z), np.where(at.x > 0, 1 + at.z, 5 - at.z), np.where(at.z > 0, 3 - at.x, 7 + at.x)) / 2
    outer = (at.up > 0.965) | (np.maximum(np.abs(at.x), np.abs(at.z)) > 0.93)
    return {"hero": Hero("lead", 700, 2150), "score": Score(fade=False), "at": at, "xyz": xyz, "corner": np.asarray(cube.corner_xyz),
            "ring": ring % 4, "rail": np.flatnonzero((at.up > 0.93) & outer), "low": np.flatnonzero(at.up < 0.75),
            "trip": 0.0, "walk": THERE_AND_BACK, "trips": 0, "rolling": False, "hook": 0.0, "lean": 0.0, "wait": 9.0,
            "toss": 0.0, "step": 0, "turn": 0.0, "slow": 0.0, "spark": 0.0, "smoke": 0.0, "bare": 0.0, "hush": 0.0, "puff": 0.0}


def _where(walk, trip):
    """Where the stone is on its walk, two knuckles to an edge. It rests a moment on each one."""
    knuckle = trip * 2 * (len(walk) - 1)
    whole = int(knuckle)
    t = np.clip((knuckle - whole) * 1.35, 0, 1)
    return whole, (whole + t * t * (3 - 2 * t)) / 2


def render(f, rgb):
    st, c, h, at, xyz = f.state, f.colour, f.state["hero"], f.state["at"], f.state["xyz"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["trip"], st["rolling"], st["hook"], st["trips"] = 0.0, False, 0.0, 0
    fast = 2 if s.span < 0.46 else 1  # the grid counts it double time
    beats = f.dt / s.span / fast
    alive = min(1.0, 3 * f.energy)
    st["slow"] += beats
    st["wait"] += beats

    song = f.track if f.track and f.track.phrase else None
    chorus = song.phrase.kind == "chorus" if song else s.storm > 0.6 and s.drops > 0
    hooked = bool(chorus and alive > 0.3)
    st["hook"] += (hooked - st["hook"]) * (1 - np.exp(-beats / (0.4 if hooked else 1.5)))
    gone = 1.0 if ear.drive < 0.35 or song and song.phrase.kind in ("bridge", "outro") else 0.0
    st["bare"] += (gone - st["bare"]) * (1 - np.exp(-beats / 2))
    # Just before a hook the booth thins out and darkens, so the hook opens wide
    hush = float(np.clip((7 - s.togo) / 5, 0, 1)) if s.togo < 7 and not hooked else 0.0
    st["hush"] += (hush - st["hush"]) * (1 - np.exp(-beats / (0.5 if hush else 0.1)))
    st["puff"] = 1.0 if ear.kick else st["puff"] * np.exp(-beats / 0.35)
    hook, bare = st["hook"], st["bare"] * (1 - st["hook"])

    # The stone: at home, or on a walk of sixteen beats that always ends back on its corner
    if not st["rolling"] and hooked and (s.drop or ear.beat):
        st["rolling"], st["trip"], st["step"], st["toss"] = True, 0.0, 0, 1.0
        st["walk"] = (THERE_AND_BACK, ALL_ROUND, OTHER_WAY, ALL_ROUND)[st["trips"] % 4]
        st["trips"] += 1
    along = 0.0
    if st["rolling"]:
        st["trip"] += beats / 16
        if st["trip"] >= 1:
            st["rolling"], st["trip"] = False, 0.0
            st["toss"] = 1.0
        else:
            step, along = _where(st["walk"], st["trip"])
            if step != st["step"]:
                st["step"], st["toss"] = step, 1.0
    st["toss"] *= np.exp(-beats / 1.8)
    leg = min(int(along), len(st["walk"]) - 2)
    a, b = st["corner"][st["walk"][leg]], st["corner"][st["walk"][leg + 1]]
    stone = a + (b - a) * (along - leg) if st["rolling"] else st["corner"][HOME]
    p = xyz - np.asarray(stone, np.float32)

    # It's a square stone stood on its point. Rolling turns it a quarter for every knuckle.
    if h.note:
        st["spark"] = 1.0
    st["spark"] *= np.exp(-beats / 0.9)
    st["turn"] += beats * 0.05
    roll = np.pi / 4 + along * np.pi + 0.10 * np.sin(st["slow"] * np.pi / 8)
    way = (b - a) / 2.6 if st["rolling"] else np.array([1.0, 0.0, 0.0])
    flat = p @ way.astype(np.float32)
    side = p @ np.array([-way[2], 0, way[0]], np.float32)
    e, g = np.cos(roll), np.sin(roll)
    u, v = e * flat + g * p[:, 1], -g * flat + e * p[:, 1]
    far = np.maximum(np.maximum(np.abs(u), np.abs(v)), np.abs(side) * 0.9)
    gem = far < 0.40 + 0.04 * h.level
    rim = gem & (far > 0.31)
    m = np.flatnonzero(gem)
    facet = ((np.arctan2(v[m], u[m]) / (np.pi / 2) + 4.5) % 4).astype(int) * 2 + (side[m] > 0)
    lit = (int(st["slow"] / 2) * 3 + int(8 * h.pitch)) % 8
    face = np.array([0.30, 0.55, 0.22, 0.42, 0.30, 0.60, 0.24, 0.45])[(facet + int(st["slow"] / 4)) % 8]
    glint = np.where(facet == lit, 1.0, 0.0) * (0.25 + 0.9 * h.shine) + 0.5 * st["spark"]

    # The booth, smoky, leaning back on the snare
    if ear.snap and st["wait"] > 0.8:
        st["wait"] = 0.0
    goal = max(0.0, 1 - st["wait"] / 0.35) if st["wait"] < 0.35 else 0.0
    st["lean"] += ((1.0 if goal > 0 else 0.0) - st["lean"]) * (1 - np.exp(-beats / (0.09 if goal > 0 else 0.6)))
    st["smoke"] += beats
    k = st["low"]
    tip = xyz[k, 1] - (0.03 + 0.19 * st["lean"]) * (xyz[k, 0] + xyz[k, 2])
    smoke = 0.55 + 0.45 * np.sin(2 * np.pi * (st["ring"][k] * 0.5 - st["smoke"] / 16)) * np.sin(2 * np.pi * (st["ring"][k] * 0.75 + st["smoke"] / 23 + at.up[k]))
    booth = np.zeros(len(k), np.float32)
    fat = (0.115 + 0.03 * ear.rumble + 0.05 * hook) * (1 - 0.6 * st["hush"])
    for i, line in enumerate(LINES):
        if i == 2 and not s.drops and hook < 0.1 and s.opened < 32:
            continue  # the third line comes in later
        up = 0.16 * st["puff"] * (1 - st["hush"]) if i == 0 else 0.0
        booth = np.maximum(booth, (np.abs(tip - line - up / 2) < fat + up / 2) * (1.0, 0.85, 0.75)[i])
    deep = (0.52 + 0.30 * st["lean"] + 0.22 * ear.rumble + 0.30 * hook) * alive * (1 - 0.85 * bare) * (1 - 0.65 * st["hush"])
    rgb[k] += (c["wine"] + (c["velvet"] - c["wine"]) * smoke[:, None]) * (booth * deep * (0.5 + 0.8 * smoke))[:, None]

    # Long champagne facets: sheets of light through the stone, lit where they cut the frame
    show = max(st["toss"] * hook, 0.0) if st["rolling"] else 0.7 * st["toss"] * hook
    show = show * 0.85 + 0.30 * hook
    if show > 0.02:
        ang = np.pi / 8 + along * np.pi / 2 + 0.5 * st["turn"]
        reach = np.sqrt(np.square(p).sum(axis=1))
        rays = np.zeros(len(p), np.float32)
        for i in range(3):
            w = ang + i * np.pi / 3
            d = np.abs(np.cos(w) * flat + np.sin(w) * p[:, 1] + (0.55, -0.45, 0.2)[i] * side)
            rays = np.maximum(rays, (d < 0.035 + 0.030 * reach) * (1.0, 0.75, 0.6)[i])
        on = np.flatnonzero((rays > 0) & ~gem)
        rgb[on] += c["champagne"] * (rays[on] * float(show * alive * (0.75 + 0.35 * st["spark"])))[:, None]

    # The ring's gold band, with one glint going round
    band = max(bare, 0.55 * hook, 0.4 * (1 - st["hush"]))  # in the verses only its glint shows
    if band > 0.02:
        gap = np.abs((st["ring"] - st["slow"] / 8 + 2) % 4 - 2)
        gap = gap[st["rail"]]
        rgb[st["rail"]] += c["gold"] * ((0.22 + 0.8 * (gap < 0.22)) * band * alive).astype(np.float32)[:, None]

    # The sparkle: thin arms reaching out from the stone for as long as the whistle holds
    arm = 0.40 + 0.95 * h.level * h.shine + 0.2 * st["spark"]
    if h.shine > 0.03:
        out = np.flatnonzero((np.abs(p).min(axis=1) < 0.17) & ~gem)
        near = np.sort(np.abs(p[out]), axis=1)
        ray = (near[:, 1] < 0.17) * np.clip((arm - near[:, 2]) / 0.05, 0, 1) * (1 - near[:, 2] / 1.7).clip(0, 1)
        rgb[out] += c["champagne"] * (ray * h.shine * alive * 0.95).astype(np.float32)[:, None]

    cut = np.where(rim[m], 0.95, face) + glint
    tint = c["ice"] + (c["champagne"] - c["ice"]) * np.where((facet % 3 == 0) & ~rim[m], 0.75, 0.0)[:, None]
    rgb[m] = rgb[m] * 0.05 + tint * ((1 - 0.5 * st["hush"]) * np.minimum(cut, 1.4) * (0.62 + 0.45 * max(h.shine, st["spark"], 0.7 * hook)) * alive)[:, None]
