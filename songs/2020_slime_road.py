"""A yellow slime mould solving the way home. It oozes out of one corner along every edge at once, thin
fingers with bright tips, its insides sloshing forward and back, feeling for eight pale oat flakes in the
corners. Then it thinks: the useless branches thin and go grey, one by one. At the drop only the shortest
road through all eight is left, every strip of it fat and throbbing on the kick, and each note of the lead
is a white-hot gulp swallowed along the whole road. Every eight bars it finds another road. In the later
drops a second, scarlet mould comes from the far end and the two push against each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Boris Brejcha - Take It Smart", "artist": "", "bpm": 125.0, "seconds": 435}
SWATCHES = {"slime": "#f2e600", "tip": "#fbffb0", "grey": "#5c5878", "oat": "#ffe9cf", "rival": "#ff1c2e",
            "gulp": "#ffffff"}
KNOBS = {"gulps": Knob(1.0, 0, 1.5), "ooze": Knob(1.0, 0.3, 2.0)}
PADS = {"gulp": Pad("fire", "gulp"), "think again": Pad("fire", "slime"), "rival": Pad("hold", "rival")}
ROADS = ((5, 7, 3, 1, 0, 2, 6, 4), (7, 6, 2, 3, 1, 5, 4, 0), (3, 7, 5, 1, 0, 4, 6, 2), (6, 7, 5, 4, 0, 1, 3, 2))


def setup(cube):
    g = Place(cube)
    edges = [(a, a | d) for a in range(8) for d in (4, 2, 1) if not a & d]
    pos = (cube.xyz + 1.3) / 2.6
    axis = np.array([{4: 0, 2: 1, 1: 2}[a ^ b] for a, b in edges])
    # which edge each light is nearest to, and how far along
    gap = np.stack([np.linalg.norm(np.delete(cube.xyz - cube.corner_xyz[a], k, axis=1), axis=1)
                    for (a, b), k in zip(edges, axis)], 1)
    edge = gap.argmin(axis=1)
    t = np.clip(pos[np.arange(cube.n), axis[edge]], 0, 1)
    A, B = (np.array([e[i] for e in edges])[edge] for i in (0, 1))
    hops = np.array([[bin(i ^ j).count("1") for j in range(8)] for i in range(8)])
    far, road, used = [], [], []
    for way in ROADS:
        far.append(np.minimum(hops[way[0]][A] + t, hops[way[0]][B] + 1 - t).astype(np.float32))
        s = np.full(cube.n, -9.0, np.float32)
        on = np.zeros(12, bool)
        for i, (a, b) in enumerate(zip(way, way[1:])):
            e = edges.index((min(a, b), max(a, b)))
            on[e] = True
            s = np.where(edge == e, i + (t if a < b else 1 - t), s)
        road.append(s.astype(np.float32))
        used.append(on)
    rank = np.zeros(cube.n)
    for e in range(12):  # strips of an edge from the innermost outwards
        lanes = np.unique(g.lane[(edge == e) & ~g.corner])
        rank[edge == e] = np.searchsorted(lanes, g.lane[edge == e]) / len(lanes) % 1.0
    rank[g.corner] = g.lane[g.corner]
    return {"hero": Hero("lead", 280, 1100), "score": Score(), "at": g, "edge": edge, "far": far, "road": road,
            "used": used, "rank": rank.astype(np.float32), "oat": g.gaps.min(axis=1) < 0.075, "near": g.near,
            "way": 0, "grow": 0.15, "slosh": 0.0, "phase": 0.0, "use": np.ones(12), "gulps": [], "fat": 0.0,
            "ate": np.zeros(8), "found": 0.0, "act": -1, "throb": 0.0, "calm": False}


def render(f, rgb):
    m, c, k = f.state, f.colour, f.knob
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear = s.ear
    b = f.dt / s.span
    if f.discontinuity:
        m.update(grow=0.15, act=-1, found=0.0, calm=False)
        m["gulps"].clear()
        m["use"][:] = 1
        m["ate"][:] = 0
    alive = min(1.0, 4 * f.energy)
    storm = s.storm if s.drops else 0.0
    fat = storm > 0.4
    calm = s.drive < 0.5

    # --- growing, thinking, finding ------------------------------------------------------------
    if calm and s.calm > 2 and not m["calm"] and s.drops:  # it forgets, and starts again in the dark
        m["way"] = (m["way"] + 1) % 4
        m["grow"] = 0.15
        m["use"][:] = 1
        m["ate"][:] = 0
    m["calm"] = calm and s.calm > 2
    act = s.scene + 100 * s.drops if fat else -1
    if act != m["act"] or f.pad["think again"].pressed:
        if fat:
            m["way"] = (m["way"] + (m["act"] != -1)) % 4
            m["found"] = 0.0
            m["gulps"].clear()
        else:
            m["grow"] = max(m["grow"], 3.3)
            m["use"][:] = m["used"][m["way"]]
        m["act"] = act
    m["found"] += b * 5.5  # edges of road found since
    m["grow"] = min(3.4, m["grow"] + b * k["ooze"] * (0.055 if calm else 0.035) * alive)
    if m["grow"] > 3.2 or calm and s.calm > 40:
        spare = np.flatnonzero(~m["used"][m["way"]])
        done = m["use"][spare]
        if done.max() > 0.01:
            j = spare[int(np.argmax(done > 0.01))]
            m["use"][j] = max(0.0, m["use"][j] - b / 5)
    if h.note or f.pad["gulp"].pressed:
        m["gulps"] = m["gulps"][-7:] + [0.0]
    m["gulps"] = [q + b * (2.2 if fat else 1.1) for q in m["gulps"] if q < 7.6]
    if ear.beat:
        m["throb"] = 1.0
    m["throb"] *= np.exp(-b / 0.33)
    m["phase"] += b / 8
    m["slosh"] += b * (0.35 * np.cos(TAU * m["phase"]) + 0.06)  # mostly there, a bit less back

    far, road, rank = m["far"][m["way"]], m["road"][m["way"]], m["rank"]
    if not fat:
        # --- thin fingers feeling along every edge -------------------------------------------------
        tip = m["grow"] + 0.30 * (g.lane - 0.5)
        use = m["use"][m["edge"]]
        vein = (rank < 0.42 + 0.14 * m["throb"] * s.drive) * (far < tip)
        band = (1.6 * far - m["slosh"] + 0.15 * g.lane) % 1.0 < 0.42
        head = vein * (far > tip - 0.10) * (m["grow"] < 3.3)
        live = use > 0.5
        glow = alive * (0.45 + 0.30 * m["throb"] * s.drive)
        rgb += c["slime"] * (vein * live * (0.09 + 0.75 * band) * glow)[:, None]
        rgb += c["grey"] * (vein * ~live * (rank < 0.2) * 0.55 * alive)[:, None]
        rgb += c["tip"] * (head * 1.0 * alive)[:, None]
        gulp = np.zeros(f.cube.n, bool)
        for q in m["gulps"]:
            gulp |= np.abs(far - q) < 0.075
        gulp &= (far < tip) & live & (rank < 0.6)
    else:
        # --- the one road left ------------------------------------------------------------------------
        on = (road > -1) & (road < m["found"])
        width = 0.34 + 0.66 * m["throb"]
        body = on & (rank < width)
        band = (0.75 * road - 0.8 * m["slosh"] - 0.06 * ear.beats) % 1.0 < 0.56
        glow = alive * storm * (0.75 + 0.35 * m["throb"])
        two = s.drops >= 2 or f.pad["rival"].held
        meet = 3.5 + 1.6 * np.sin(TAU * m["phase"] / 2) + 0.35 * m["throb"]
        theirs = body & (road > meet) if two else np.zeros_like(body)
        rgb += c["slime"] * ((body & ~theirs) * (0.10 + 0.90 * band) * glow)[:, None]
        rgb += c["rival"] * (theirs * (0.10 + 0.90 * ~band) * glow)[:, None]
        if two:
            rgb += c["tip"] * (on * (np.abs(road - meet) < 0.06) * glow)[:, None]
        lost = (road < -1) & (rank < 0.2) & ((9 * far) % 1.0 < 0.35)
        rgb += c["grey"] * (lost * 0.55 * alive)[:, None]
        if m["found"] < 8:
            rgb += c["gulp"] * ((np.abs(road - m["found"]) < 0.22) * 1.1)[:, None]
        gulp = np.zeros(f.cube.n, bool)
        for q in m["gulps"]:
            gulp |= np.abs(road - q) < 0.17
        gulp &= on

    # --- the oats, eight pale specks until they're eaten ----------------------------------------------
    start = f.cube.corner_xyz[ROADS[m["way"]][0]]
    steps = (np.abs(f.cube.corner_xyz - start) > 1).sum(axis=1)
    m["ate"] += (((steps < m["grow"]) | fat) - m["ate"]) * (1 - np.exp(-b / 0.8))
    ate = m["ate"][m["near"]]
    flare = 4 * ate * (1 - ate)
    rgb += c["oat"] * (m["oat"] * ((1 - ate) * 0.6 + flare) * (0.35 + 0.65 * alive))[:, None]
    rgb += c["slime"] * (m["oat"] * ate * (0.25 + 0.6 * m["throb"]) * alive * (not fat))[:, None]

    # --- the lead goes down in gulps ---------------------------------------------------------------------
    rgb *= (1 - 0.30 * h.shine) * s.light
    rgb *= (1 - gulp * s.hero_light)[:, None]
    rgb += c["gulp"] * (gulp * k["gulps"] * s.hero_light * alive * 1.15)[:, None]
    f.light("gulp", c["gulp"], 0.3 + 0.7 * h.level)
