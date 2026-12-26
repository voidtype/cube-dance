"""The top of the cube is one dark bough and grey-green moss hangs from it at every length, ragged
at the ends, with mauve dusk between the strands. The sub sways it, and both the sway and the
light run down each strand late, so the tips answer after the bough. Every clear note is a drop of
dew that slides down one strand. The drop is a gust: all the moss is torn sideways along the
bough, the posts are bare for a moment, and there somebody stands with a lantern. The moss swings
back and there's nobody. Each new gust finds the lantern on the other front post, and by the second drop
there are two of them. While the beat is on the swamp is awake: a ring runs over the black water and up the
posts on every kick, a swarm of fireflies jumps on every snare, and the bass lifts the mauve mist up the posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Spanish Moss", "artist": "Of The Trees", "bpm": 154.0, "seconds": 158}
SWATCHES = {"moss": "#6fae7c", "silver": "#dcffe6", "bough": "#2c3a10", "dusk": "#7a3a9c", "lantern": "#ff8a1e",
            "wick": "#ffe9b0"}
BINS = 180   # strands round the frame
STEPS = 16   # memory of the sway, in steps per beat
KEEP = 64


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        spot, much = lit if where is None else where[lit], much[lit].astype(np.float32)
        for k in range(3):
            rgb[spot, k] += tone[k] * much


def setup(cube):
    x, y, z = cube.xyz.T
    rng = cube.rng
    # Clumps of moss: two to four strands of about one length, then a gap where the dusk shows
    length = np.zeros(BINS, np.float32)
    at = 0
    while at < BINS:
        wide = int(rng.integers(2, 5))
        long = rng.choice([0.45, 0.9, 1.4, 1.9, 2.4], p=[0.18, 0.2, 0.22, 0.2, 0.2])
        length[at:at + wide] = long * rng.uniform(0.82, 1.1, len(length[at:at + wide]))
        at += wide + int(rng.integers(1, 4))
    depth = np.clip(1.35 - y, 0, 2.7).astype(np.float32)
    top = y > 0.95
    lane = np.zeros(cube.n, np.float32)
    for part in cube.runs:
        lane[part] = rng.random()
    corner = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])  # near, right, left, back
    figure = []
    for cx, cz in corner:
        near = np.hypot(x - 1.17 * cx, z - 1.17 * cz)
        post = np.flatnonzero((x * cx > 0.95) & (z * cz > 0.95))
        pool = np.flatnonzero((y < -0.95) & (near < 1.5))
        figure.append((post, y[post], pool, near[pool]))
    spread = np.sqrt(np.square(x) * 0.5 + np.square(z - 1.3)) + np.clip(y + 1.25, 0, 3)  # over the water, then up
    patch = np.floor((x + 1.4) / 0.21) * 31 + np.floor((y + 1.4) / 0.21) * 57 + np.floor((z + 1.4) / 0.21) * 113
    return {"spread": spread.astype(np.float32), "patch": (np.sin(patch * 12.9898) * 43758.5453 % 1.0).astype(np.float32),
            "more": np.maximum(np.roll(length, 1), np.roll(length, -2)) * 0.45, "rings": [], "swarm": 0, "flash": 9.0, "mist": 0.0,
            "banks": (depth * 2.6 + 0.35 * np.sin(2 * np.arctan2(z, x))).astype(np.float32),
            "swell": (0.18 * np.sin(12 * np.arctan2(z, x)) - 2.65 + depth).astype(np.float32),
            "hero": Hero("lead", 330, 1300), "score": Score(), "at": Place(cube), "length": length,
            "angle": (np.degrees(np.arctan2(z, x)) % 360 / 360 * BINS).astype(np.float32), "depth": depth,
            "bend": depth ** 1.3, "late": np.minimum(KEEP - 1, depth * 1.0 * STEPS).astype(int), "top": top,
            "bough": y > 1.15, "low": y < -0.95, "x": x, "lane": lane, "figure": figure,
            "sway": 0.0, "speed": 0.0, "side": 1, "past": np.zeros(KEEP, np.float32), "glow": np.zeros(KEEP, np.float32), "tick": 0.0,
            "grown": 0.3, "gust": 0.0, "blow": 99.0, "wind": 1, "blown": 0.0, "gusts": 0, "scene": 0,
            "dew": [], "hang": np.flatnonzero((np.abs(x) > 0.95) & (np.abs(z) > 0.95)), "place": 0, "dusk": 0.0}


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear, storm = m.ear, m.storm
    beats = dt / m.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s["past"][:] = s["glow"][:] = 0
        s["dew"].clear()
        s["rings"].clear()
        s.update(sway=0.0, speed=0.0, gust=0.0, blow=99.0, grown=0.3)

    # --- gusts: one on the drop, a new one every eight bars of it -----------------------------
    fresh = m.scene != s["scene"] and storm > 0.7 and m.since > 8
    s["scene"] = m.scene
    if m.drop or fresh:
        s["blow"], s["wind"] = 0.0, -s["wind"]
        s["gusts"] += 1
    s["blow"] += beats
    want = 1.0 if s["blow"] < 4.0 else 0.0
    s["gust"] += (want - s["gust"]) * (1 - np.exp(-beats / (0.12 if want else 0.5)))
    if s["blow"] - beats < 4.0 <= s["blow"]:
        s["speed"] = -9.0 * s["wind"]  # it all swings back, too far
    gust = s["gust"]
    s["blown"] += beats * (0.4 + 2.2 * gust) * s["wind"]

    # --- the sway: a heavy pendulum the sub pushes ---------------------------------------------
    if ear.kick:
        s["side"] = -s["side"]
        s["speed"] += s["side"] * (1.6 + 2.6 * storm)
    if beats > 0:
        s["speed"] += (-2.6 * s["sway"] - 0.55 * s["speed"]) * min(beats, 0.2)
        s["sway"] = float(np.clip(s["sway"] + s["speed"] * min(beats, 0.2), -4, 4))
    s["tick"] += beats * STEPS
    steps = int(s["tick"])
    s["tick"] -= steps
    for name, now in (("past", s["sway"]), ("glow", ear.rumble)):
        if steps:
            k = min(steps, KEEP)
            s[name][k:] = s[name][:-k].copy()
            s[name][:k] = now
    grown = 0.44 + 0.56 * max(storm, 0.45 * min(1.0, m.opened / 48), 0.7 * (m.drops > 0))
    s["grown"] += (grown - s["grown"]) * (1 - np.exp(-beats / (0.3 if m.since < 6 else 4)))

    # --- dusk through the gaps -------------------------------------------------------------------
    depth, late = s["depth"], s["late"]
    s["dusk"] += ((1 - 0.6 * storm) - s["dusk"]) * (1 - np.exp(-beats / 4))
    sky = np.clip((depth - 0.5) / 2.2, 0, 1) * s["dusk"] * alive * (1 - gust)
    strand = (s["angle"] + s["past"][late] * s["bend"] * 1.15) % BINS
    which = np.minimum(strand.astype(int), BINS - 1)
    go = m.drive * alive * (0.75 + 0.25 * storm)
    full = np.maximum(s["length"], s["more"] * min(0.8, go))  # in the beat the moss is thicker
    long = full[which] * s["grown"] * (1 - 0.86 * gust)
    hung = depth < long
    add(rgb, c["dusk"], 0.17 * sky * ~hung)
    # --- the swamp wakes up: mist on the bass, rings on the kick, fireflies on the snare ---------------
    s["mist"] += (ear.rumble - s["mist"]) * (1 - np.exp(-dt / (0.05 if ear.rumble > s["mist"] else 0.25)))
    still = 1 - 0.45 * gust
    if go > 0.05:
        over = np.float32(0.05 + 0.48 * s["mist"]) + s["swell"]
        layer = (s["banks"] + np.float32(0.25 * s["blown"] % 1.0)) % 1.0 < 0.40  # it lies in banks
        add(rgb, c["dusk"], np.clip(over * 9, 0, 1) * layer * ~hung * (0.30 + 0.40 * s["mist"]) * go * still)
    if ear.kick and go > 0.3:
        s["rings"] = s["rings"][-2:] + [0.0]
    for k, age in enumerate(s["rings"]):
        s["rings"][k] = age = age + beats
        behind = 0.1 + 2.1 * age - s["spread"]
        ring = np.clip(behind * 14, 0, 1) * np.clip(1.2 - behind / 0.24, 0, 1)
        add(rgb, c["silver"] * 0.6 + c["moss"] * 0.4, ring * np.clip(1.7 - age, 0, 1) * 0.8 * go * still)
    s["rings"] = [age for age in s["rings"] if age < 1.7]
    s["flash"] += beats
    if ear.snap and go > 0.3:
        s["swarm"], s["flash"] = s["swarm"] + 1, 0.0
    if s["flash"] < 2.5:
        some = (s["patch"] + 0.381966 * s["swarm"]) % 1.0 < 0.12
        add(rgb, c["lantern"] * 0.7 + c["wick"] * 0.3, some * np.exp(-s["flash"] / 0.9) * 0.9 * go * still)
    # --- the bough ------------------------------------------------------------------------------
    add(rgb, c["bough"], s["bough"] * np.float32(0.48 * alive))

    # --- the moss -------------------------------------------------------------------------------
    pulse = s["glow"][late]
    tip = hung & (depth > long - 0.13) & (long > 0.4)
    body = hung * (0.15 + 0.13 * go + (0.12 + 0.62 * storm) * pulse) * (~s["bough"]) * (1 - 0.5 * h.shine * (1 - storm))
    add(rgb, c["moss"], body * np.float32(alive))
    add(rgb, c["silver"], tip * (0.18 + 0.62 * pulse) * np.float32(alive * (1 - gust)))

    # --- torn sideways along the bough --------------------------------------------------------------
    if gust > 0.02:
        flow = (s["x"] * 0.55 - s["blown"] * (0.7 + 0.5 * s["lane"]) + 7 * s["lane"]) % 1.0
        flow = flow if s["wind"] > 0 else 1 - flow
        streak = s["top"] * (flow > 0.42) * (0.25 + 0.95 * np.clip((flow - 0.42) / 0.58, 0, 1) ** 2)
        add(rgb, c["moss"] * 0.45 + c["silver"] * 0.55, streak * gust * alive)
        water = s["low"] * (flow < 0.58) * (0.25 + 0.95 * np.clip(1 - flow / 0.58, 0, 1) ** 2)  # and the water runs the other way
        add(rgb, c["dusk"] * 0.8 + c["silver"] * 0.2, water * gust * alive)
    rgb *= m.light

    # --- somebody, for as long as the posts are bare ---------------------------------------------------
    seen = np.clip((s["blow"] - 0.1) * 6, 0, 1) * gust if s["blow"] < 5 else 0.0
    if seen > 0.02:
        n = s["gusts"] - 1
        who = [0, 2] if m.drops > 1 else [(0, 2)[n % 2]]  # always a front post, and later both
        for one in who:
            post, py, pool, near = s["figure"][one]
            lift = -0.42 + 0.05 * np.sin(s["blow"] * 1.6)
            coat = (py < 0.30) & (py > -0.95)
            head = (py < 0.62) & (py > 0.40)
            lamp = np.abs(py - lift) < 0.15
            rgb[post] += c["dusk"] * (0.55 * (coat | head) * ~lamp * seen)[:, None]
            rgb[post] += c["wick"] * (1.2 * lamp * seen)[:, None]
            rgb[pool] += c["lantern"] * (np.clip(1.4 - near, 0, 1) * 0.95 * seen)[:, None]

    # --- dew: a drop for every note, sliding down one strand --------------------------------------------
    if h.note:
        spots = (22.5, 67.5, 157.5, 112.5)  # the four posts, in strands round the frame
        s["place"] = (s["place"] + 1) % 4
        s["dew"] = s["dew"][-5:] + [[0.0, spots[s["place"]] + (h.pitch - 0.5) * 5, 0.85 + 0.4 * h.pitch]]
    posts = s["hang"]
    if s["dew"]:
        mine, deep, wet = strand[posts], depth[posts], np.zeros((2, len(posts)), np.float32)
        for drop in s["dew"]:
            drop[0] += beats
            fall = 0.35 + 1.15 * drop[0] ** 1.4
            on = np.abs(mine - drop[1]) < 2.2
            wet[0] += on & (np.abs(deep - fall) < 0.10)
            wet[1] += on & (deep < fall) & (deep > fall - 0.65)
        shown = alive * (1 - gust) * m.hero_light
        rgb[posts] += c["silver"] * (1.15 * shown * wet[0])[:, None] + c["moss"] * (0.8 * shown * wet[1])[:, None]
        s["dew"] = [d for d in s["dew"] if d[0] < 2.2]
