"""Sisyphus as a stagehand. A sandbag of dull ochre is winched up one post, a notch a beat, and slips back
at the end of every bar. Its rope runs over the top to the next post, and the growl of the bass strains
along it as hot dashes. Before a drop the rope lets go, and on the beat all four posts stand full of gold
sand from floor to ceiling. Every kick hammers them down and the floor flashes white under the weight, then the crew
winches them straight back up, for nothing. All four fall together, then in diagonal pairs, then as a wave
round the posts, and from the second drop on the ropes along the top beams glow and strain as well.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Work for Nothing", "artist": "Decimal Bass", "bpm": 173, "seconds": 289}
SWATCHES = {"ochre": "#b87516", "rust": "#d63a08", "hot": "#ffc266", "iron": "#38506e", "gold": "#ffa414", "white": "#fff4e0"}
RING = (5, 1, 0, 4)  # the feet of the four posts, going round


def setup(cube):
    g = Place(cube)
    ropes, posts, reach = [], [], []
    for i, foot in enumerate(RING):
        nxt = RING[(i + 1) % 4]
        legs = [cube.route(foot, foot + 2), cube.route(foot + 2, nxt + 2), cube.route(nxt + 2, nxt)]
        idx, along = np.concatenate([a for a, _ in legs]), np.concatenate([b + j for j, (_, b) in enumerate(legs)])
        # keep to the frame's outer lines, so the rope stays a line through the corners
        flat = np.sort(1 - np.abs(np.stack((g.x, g.y, g.z), 1)[idx]), axis=1)
        thin = flat[:, 1] < 0.20
        ropes.append((idx[thin], along[thin].astype(np.float32)))
        px, _, pz = np.sign(cube.corner_xyz[foot])
        posts.append(np.flatnonzero((np.abs(g.x - px) < 0.32) & (np.abs(g.z - pz) < 0.32)))
        reach.append(((np.abs(g.x - px) + np.abs(g.z - pz)) / 2).astype(np.float32))
    return {"hero": Hero("bass"), "score": Score(), "at": g, "ropes": ropes, "posts": posts, "reach": reach,
            "poles": [np.flatnonzero((g.post | g.corner) & (d < 0.30) & (g.up > 0.14)) for d in reach],
            "ground": np.flatnonzero(g.up <= 0.14), "ropeway": np.flatnonzero((g.up > 0.90) & ~g.post & ~g.corner),
            "col": np.ones(4), "white": np.zeros(4), "gap": 9.0, "hits": 0,
            "feet": [np.flatnonzero(d < 0.17) for d in reach],
            "floor": np.flatnonzero(g.up < 0.14), "h": 0.08, "who": 0, "fell": [], "pulls": [], "tick": 0.0,
            "nearest": np.argmin(np.stack(reach), axis=0), "down": np.zeros(4), "count": 0, "crank": 0.0, "leak": 0.0}


def bag(s, f, rgb, i, h, bright, big=0.14):
    """A fat sack of dots on post i, its bottom at height h, with a sagging hard outline."""
    g, idx = s["at"], s["posts"][i]
    y = g.up[idx] - h
    sack = (y > 0) & (y < 2 * big)
    dots = 0.65 + 0.35 * (g.grain[idx] > 0.45)
    neck = (y >= 2 * big) & (y < 2 * big + 0.035)
    rgb[idx] += f.colour["ochre"] * (sack * dots * bright)[:, None] + f.colour["hot"] * (neck * bright * 0.8)[:, None]
    # it leaks: a few grains trickle down below it
    fall = (g.up[idx] * 2.2 + s["leak"] + g.grain[idx] * 0.12) % 1.0
    rgb[idx] += f.colour["rust"] * ((y < 0) * (fall < 0.09) * bright * 0.8)[:, None]


def rope(s, f, rgb, i, h, bright, strain, pulls=()):
    idx, along = s["ropes"][i]
    on = along > h + 0.26
    dash = ((along * 11 - s["crank"]) % 1.0) < 0.42
    rgb[idx] += f.colour["iron"] * (on * dash * bright * 0.8)[:, None]
    if strain > 0.02:  # the growl pulls hard on it
        rgb[idx] += (f.colour["hot"] + f.colour["ochre"]) * (0.5 * on * dash * strain)[:, None]
    for age, size in pulls:
        there = 3.0 - age * 3.2
        rgb[idx] += f.colour["hot"] * (on * (np.abs(along - there) < 0.10) * size)[:, None]


def hammer(f, rgb, s, sc, beats, alive):
    """The drop: columns of gold sand, smashed down to a white floor by every kick and winched back up."""
    g, c, ear, h = s["at"], f.colour, sc.ear, s["hero"]
    s["gap"] += beats
    act = (sc.scene + sc.drops - 1) % 3
    if sc.drop:
        s["col"][:], s["white"][:], s["gap"], s["hits"] = 1.0, 1.0, 0.0, 0
        s["down"] = np.zeros(4)
    elif (ear.kick or ear.beat and s["gap"] > 2.4) and s["gap"] > 1.6:
        s["gap"] = 0.0
        s["hits"] += 1
        n = s["hits"]
        s["down"] = np.array([1, 1, 1, 1] if act == 0 else [n % 2, (n + 1) % 2] * 2 if act == 1 else
                             [(i - n) % 4 == 0 or (i - n) % 4 == 1 for i in range(4)], float)
        s["white"] = np.maximum(s["white"], s["down"])
    s["white"] *= np.exp(-beats / 0.75)
    a = s["gap"]
    for i, idx in enumerate(s["poles"]):
        if s["down"][i]:  # falls in a third of a beat, then back up in jerks
            goal = 1 - 0.86 * (a / 0.3) ** 2 if a < 0.3 else 0.14 + 0.86 * min(1.0, (np.floor((a - 0.3) * 4) + 1) / 9)
        else:
            goal = 1.0
        s["col"][i] = goal
        y = g.up[idx]
        body = y < goal
        grain = 0.72 + 0.28 * (g.grain[idx] > 0.35)
        rgb[idx] += c["gold"] * (body * grain * (0.72 + 0.30 * s["tick"]))[:, None]
        rgb[idx] += c["hot"] * ((body & (y > goal - 0.09)) * (0.5 + 0.5 * h.level))[:, None]
        # what's left hanging: the empty rope above it
        rgb[idx] += c["iron"] * ((~body) * ((y * 14 - s["crank"]) % 1.0 < 0.4) * 0.7)[:, None]
    s["crank"] += beats * 3
    idx = s["ground"]
    white = s["white"][s["nearest"][idx]]
    rgb[idx] += c["rust"] * (0.09 + 0.55 * s["tick"]) * (1 - white)[:, None] + c["white"] * (1.1 * white)[:, None]
    strength = (0.0, 0.0, 0.55, 0.8, 1.0)[min(4, sc.drops)]
    if strength:
        idx = s["ropeway"]
        dash = (g.around[idx] * 16 - s["crank"] * 0.25) % 1.0 < 0.40 + 0.35 * s["white"].max()
        rgb[idx] += c["gold"] * (dash * strength * (0.45 + 0.65 * max(h.level, s["white"].max())))[:, None]
    rgb *= max(0.7, alive)


def render(f, rgb):
    s, c = f.state, f.colour
    h, g = s["hero"], s["at"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["fell"], s["pulls"] = [], []
    alive = min(1.0, 3 * f.energy)
    s["tick"] = 1.0 if ear.beat else s["tick"] * np.exp(-beats / 0.35)
    s["leak"] += beats * 0.45
    s["fell"] = [[a + beats, i, z] for a, i, z in s["fell"] if a < 7]
    if h.note:
        s["pulls"].append([0.0, 1.0])
    s["pulls"] = [[a + beats, z] for a, z in s["pulls"][-4:] if a < 1]

    storm = sc.storm > 0.6 and sc.since < 900
    if storm:
        hammer(f, rgb, s, sc, beats, alive)
        s["h"], s["shown"] = 0.05, 0.05
        s["fell"] = []
        return
    loads = []  # (post, height, brightness)
    # Slow work: up a notch a beat, back a little each bar
    if ear.beat:
        s["count"] += 1
        s["h"] += -0.055 if s["count"] % 4 == 0 else 0.042
        s["shown"] = s.get("shown", s["h"])
        if s["h"] > 0.70:  # nearly there, and it's gone
            s["fell"].append([0.0, s["who"], 0.6])
            s["h"], s["who"] = 0.03, (s["who"] + 1) % 4
    if ear.kick and not ear.beat:
        s["h"] = max(0.02, s["h"] - 0.006)
    goal = s["h"]
    if sc.togo < 1:
        goal = max(0.0, s.get("shown", 0.5) if sc.togo > 0.9 else 0.72 * (1 - (1 - sc.togo) ** 2))
    elif sc.togo < 16:  # one great heave towards the drop, on the post out front
        if s["who"]:
            s["who"], s["shown"] = 0, 0.14
        goal = max(goal, 0.72 - 0.035 * sc.togo)
        s["h"] = min(goal, 0.69)
    was = s.get("shown", goal)
    s["shown"] = goal if sc.togo < 1 else was + (goal - was) * (1 - np.exp(-beats / 0.10))
    s["crank"] += (s["shown"] - was) * 22
    loads.append((s["who"], s["shown"], 0.95))
    # the stagehand's end of the rope: a crank of bars on the next post that steps round
    idx = s["posts"][(s["who"] + 1) % 4]
    y = g.up[idx]
    bars = (y > 0.06) & (y < 0.30) & ((y * 25 + s["count"]) % 3 < 1)
    rgb[idx] += c["iron"] * (bars * (0.5 + 0.8 * s["tick"]) * alive)[:, None]

    # --- grit: it skids out along the floor both ways, and stays where it stopped
    idx = s["floor"]
    grain = g.grain[idx]
    for age, i, size in s["fell"]:
        d = s["reach"][i][idx]
        front = 2.0 * min(1.0, size) * (1 - np.exp(-age / 0.9))
        speed = np.exp(-age / 1.3)
        body = (d < front) & (d > front * 0.5 * (1 - np.exp(-age / 2.0)) - 0.02)
        edge = (d < front) & (d > front - 0.16 - 0.25 * speed)
        thin = grain > 0.35 + 0.5 * (1 - speed)
        out = np.clip((7 - age) / 4, 0, 1)
        rgb[idx] += c["rust"] * (body * thin * out * (0.35 + 0.9 * speed) * size)[:, None]
        rgb[idx] += c["hot"] * (edge * (grain > 0.4) * speed * size * 1.1)[:, None]
        for j, p in enumerate(s["feet"]):  # it splashes up each post it reaches, less each time
            hop = min(abs(i - j), 4 - abs(i - j))
            late = age - (0.0, 0.62, 1.7)[hop]
            if 0 < late < 2.2:
                top = (0.70, 0.45, 0.60)[hop] * size * np.sin(late / 2.2 * np.pi) ** 0.7
                splash = (g.up[p] < top) & (g.grain[p] > 0.25 + 0.6 * g.up[p] / max(top, 0.01))
                tip = np.abs(g.up[p] - top) < 0.03
                rgb[p] += c["rust"] * (splash * 1.5)[:, None] + c["hot"] * (tip * 0.9 * (1 - late / 2.2))[:, None]
    d = s["reach"][s["who"]][idx]  # swept into a bank along two edges, burning a little on the beat
    rgb[idx] += c["rust"] * ((d < 1.0) * (0.42 + 0.30 * s["tick"]) * alive)[:, None]

    for i, up, b in loads:
        bag(s, f, rgb, i, up, b * alive * (1.15 + 0.35 * s["tick"]), 0.16)
    rgb *= sc.light if sc.togo > 1.2 else max(sc.light, 0.0)
    # --- the rope, last: the growl. It has just let go when a drop lands, and is thrown back over
    for n, (i, up, b) in enumerate(loads[:2]):
        rope(s, f, rgb, i, up, 0.7 * alive * sc.light * (sc.since > 2), (0.0 if n or sc.since < 2 else 1.3) * h.level**1.5 * h.shine * sc.hero_light,
             [(a, z * sc.hero_light) for a, z in s["pulls"] if sc.since > 2])
    if sc.togo < 1:  # the only thing to see in the dark: it's falling
        bag(s, f, rgb, s["who"], s["shown"], 0.7)
