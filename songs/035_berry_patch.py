"""Berries bursting. Round beaded berries hang on a dark frame, go from sour green through raspberry
to purple, and each note of the lead bursts the ripest: a hot core, a splitting skin, then juice that
runs along the rail, down the post and pools on the floor, drying slowly into beads.

The intro is one green bunch on one corner. A breakdown is a thin vine drawing itself with small fruit.
The first drop is one giant berry flung apart into eight pieces, one in each corner, whose juice then pours
down all four posts. The second is the press: a hard white plate comes down and crushes everything to
a purple pulp. Between them a big berry tumbles round the frame, fruit falls into a rising jam, and
the press stamps.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Berry Patch - Halogenix Remix", "artist": "Machinedrum/Holly/Halogenix", "bpm": 172, "seconds": 207}
SWATCHES = {"sour": "#5fd800", "rasp": "#ff0838", "purple": "#7a08ff", "juice": "#c4008c", "cream": "#ffd9e6"}
KNOBS = {"juice": Knob(1.0, 0.0, 1.5), "size": Knob(1.0, 0.6, 1.5)}
PADS = {"burst": Pad("fire", "rasp"), "press": Pad("hold", "cream")}


def setup(cube):
    c = np.asarray(cube.corner_xyz)
    ring = [i for i in range(8) if c[i, 1] > 0]
    ring.sort(key=lambda i: np.arctan2(c[i, 2], c[i, 0]))
    down = [i ^ 2 for i in ring]
    side = 2.6

    def pour(q, start, flow):
        """Juice arriving at upper corner q after `start` metres: down the post, then along the floor."""
        idx, p = cube.route(ring[q], down[q])
        flow[idx] = np.minimum(flow[idx], start + p * side)
        for e in (1, -1):
            idx, p = cube.route(down[q], down[(q + e) % 4])
            flow[idx] = np.minimum(flow[idx], start + side + p * side)

    sites, flows, tops = [], [], []
    for q in range(4):
        flow = np.full(cube.n, 99.0)
        sites.append(c[ring[q]]), tops.append(True)
        pour(q, 0.0, flow), flows.append(flow)
        n = (q + 1) % 4
        for u in (0.36, 0.68):  # along the top rail
            flow = np.full(cube.n, 99.0)
            idx, p = cube.route(ring[q], ring[n])
            pour(q, u * side, flow), pour(n, (1 - u) * side, flow)
            flow[idx] = np.abs(p - u) * side
            sites.append(c[ring[q]] * (1 - u) + c[ring[n]] * u), flows.append(flow), tops.append(False)
        flow = np.full(cube.n, 99.0)  # halfway down the post
        u = 0.45
        pour(q, -u * side, flow)
        flow[flow < 0] = 99.0
        sites.append(c[ring[q]] * (1 - u) + c[down[q]] * u), flows.append(flow), tops.append(False)
    sites = np.array(sites, np.float32)
    gap = np.stack([np.linalg.norm(cube.xyz - p, axis=1) for p in sites], 1).astype(np.float32)
    allpour = np.full(cube.n, 99.0)
    for q in range(4):
        pour(q, 0.0, allpour)
    # The vine: along the top, down a post, along the floor and up again
    walk = [ring[0], ring[1], down[1], down[2], ring[2], ring[3], down[3], down[0], ring[0]]
    vine = np.full(cube.n, 99.0)
    for k in range(8):
        idx, p = cube.route(walk[k], walk[k + 1])
        vine[idx] = np.minimum(vine[idx], k + p)
    return {"hero": Hero("lead", 320, 900), "score": Score(), "at": Place(cube), "rng": cube.rng,
            "gap": gap, "flow": np.stack(flows, 1).astype(np.float32),
            "dried": beads(np.stack(flows, 1).astype(np.float32), 0, 0.26), "sites": sites,
            "to_corner": (np.linalg.norm(cube.xyz[:, None] - c[None], axis=2).min(axis=1)).astype(np.float32),
            "pour": allpour.astype(np.float32), "vine": vine.astype(np.float32), "walk": c[walk], "xyz": cube.xyz.astype(np.float32),
            "berries": {}, "stains": [], "last": 0, "wait": 9.0, "grow": 0.0, "beats": 0.0, "roll": 0.0,
            "squeeze": 0.0, "jam": 0.0, "falls": [], "stamp": 9.0, "glint": 0.0, "count": 0}


def beads(d, phase=0.0, pitch=0.15):
    """Round drupelets in shells about a berry's middle, with dark between them."""
    return np.clip(2.2 * np.cos((d / pitch - phase) * 2 * np.pi) + 0.9, 0, 1)


def ripe(c, r):
    """Green, raspberry, purple."""
    return c["sour"] + (c["rasp"] - c["sour"]) * r * 2 if r < 0.5 else c["rasp"] + (c["purple"] - c["rasp"]) * (r * 2 - 1)


def render(f, rgb):
    v, c, g = f.state, f.colour, f.state["at"]
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        v["berries"].clear(), v["stains"].clear(), v["falls"].clear()
        v.update(grow=0.0, jam=0.0, stamp=9.0)
    alive = min(1.0, 4 * f.energy)
    v["beats"] += dt
    v["wait"] += dt
    v["stamp"] += dt
    v["squeeze"] = 1.0 if ear.beat else v["squeeze"] * np.exp(-dt / 0.4)
    v["glint"] = 1.0 if h.note else v["glint"] * np.exp(-dt / 0.35)
    rng, size = v["rng"], f.knob["size"] * f.size
    storm = s.storm > 0.5
    early = s.drops == 0
    act = (s.scene + s.drops - 1) % 4 if storm and s.drops else -1
    dropping = s.since < 8
    # --- what grows ---------------------------------------------------------
    berries = v["berries"]
    want = 1 if early and s.opened < 8 else 3 if early else 6 if act == 0 else 4
    v["grow"] += dt * alive
    if len(berries) < want and v["grow"] > (0.8 if storm else 1.5) and s.since > 4:
        v["grow"] = 0.0
        if early and s.opened < 8:  # one bunch, on this corner and then the one across
            free = [8 if v["last"] == 0 else 0]
        else:
            free = [i for i in range(16) if i not in berries and i != v["last"] and (act != 2 or i % 4 != 3)]
            if berries:  # as far from the others as it can be
                near = np.array([min(np.linalg.norm(v["sites"][i] - v["sites"][j]) for j in berries) for i in free])
                free = [free[i] for i in np.argsort(-near)[:4]]
        berries[int(rng.choice(free))] = 0.0
    for i in berries:
        berries[i] = min(1.0, berries[i] + dt * alive / (7.0 if early or s.drive < 0.5 else 4.0))

    # --- the lead bursts the ripest -----------------------------------------
    pop = f.pad["burst"].pressed or h.note and v["wait"] > (0.9 if storm else 1.8)
    # Fruit that is overripe goes with the beat when there's no lead to burst it
    pop = pop or ear.beat and v["wait"] > 3.5 and berries and max(berries.values()) >= 1
    if pop and berries:
        i = max(berries, key=berries.get)
        if berries[i] > 0.3 or f.pad["burst"].pressed:
            v["stains"].append([i, 0.0, berries.pop(i)])
            v["last"], v["wait"] = i, 0.0
            v["count"] += 1
            del v["stains"][:-4]

    if s.drop:
        berries.clear(), v["stains"].clear(), v["falls"].clear()
        v["jam"] = 0.0

    y = v["xyz"][:, 1]
    world = np.zeros_like(rgb)

    def add(amount, col):
        amount = np.asarray(amount, np.float32)
        for k in range(3):
            if col[k] > 0.01:
                world[:, k] += amount * float(col[k])

    # --- a breakdown: the vine draws itself ----------------------------------
    calm = float(np.clip(1.2 - 2 * s.drive, 0, 1)) * alive if not dropping else 0.0
    if calm > 0.02:
        tip = (v["beats"] / 4) % 10
        back = (tip - v["vine"])
        add(calm * 0.6 * ((back > 0) & (back < 1.6)), c["sour"])
        add(calm * np.clip(1.5 - np.abs(back) * 18, 0, 1), c["cream"])
        for k in range(3):  # small fruit left hanging behind the tip
            add(calm * inside(np.abs(back - 0.35 - 0.45 * k) * 2.6 - 0.05 - 0.05 * k), ripe(c, 0.3 + 0.35 * k))

    # --- scenes of the storm -------------------------------------------------
    if act == 1 and not dropping:  # a big berry tumbles round the frame, corner to corner
        v["roll"] += dt / 2
        k, u = int(v["roll"]) % 8, v["roll"] % 1
        u = u * u * (3 - 2 * u)
        mid = v["walk"][k] * (1 - u) + v["walk"][k + 1] * u
        d = np.sqrt(np.square(v["xyz"] - mid.astype(np.float32)).sum(axis=1))
        r = (0.62 + 0.14 * v["squeeze"]) * size
        ball = inside(d - r)
        add(ball * beads(d, 2 * v["roll"], 0.19), c["purple"])
        add(0.9 * skin(d - r, 0.07), c["rasp"])
        trail = (v["roll"] % 8 - v["vine"]) % 8  # and smears what it rolled over
        add(0.32 * (trail < 1.7) * (1 - trail / 1.7) * (1 - ball), c["juice"])
    elif act == 2:  # fruit falls down the posts into a rising jam
        v["jam"] = min(1.0, v["jam"] + dt / 40)
        if ear.beat:
            v["falls"].append([v["count"] % 4, 0.0])
            v["count"] += 1
            del v["falls"][:-4]
        level = -1.3 + 0.95 * v["jam"]
        wave = level + 0.09 * np.sin(3 * g.x + 1.6 * v["beats"]) * np.cos(2.4 * g.z - 0.9 * v["beats"])
        under = inside(y - wave)
        add(0.30 * under * (np.sin(9 * y + 7 * g.x + v["beats"]) * np.sin(8 * g.z - v["beats"]) > 0.1), c["purple"])
        add(0.9 * skin(y - wave, 0.09), c["juice"])
        for q, age in v["falls"]:
            fall = 1.3 - 2.6 * (age / 1.6) ** 2
            post = v["sites"][4 * q]
            flat = np.hypot(v["xyz"][:, 0] - post[0], v["xyz"][:, 2] - post[2])
            if fall > level:
                d = np.hypot(flat, y - fall)
                add(inside(d - 0.24 * size) * beads(d, 0, 0.12), c["rasp"])
            else:  # splash: a ring runs out along the surface
                out = age - 1.6 * np.sqrt((1.3 - level) / 2.6)
                add(1.3 * skin(flat - 1.1 * out, 0.12) * (np.abs(y - level) < 0.25) * np.exp(-1.2 * out), c["rasp"])
        v["falls"] = [[q, age + dt] for q, age in v["falls"] if age < 4]
    if act != 2:
        v["jam"] = 0.0
    pressing = act == 3 or f.pad["press"].held
    if pressing and not dropping and ear.beat and v["stamp"] > 7.5:
        v["stamp"] = 0.0
    second = s.drops % 2 == 0 and s.since < 8
    if second or pressing and v["stamp"] < 8:
        # The press comes down in one beat, holds, and lifts. Pulp is squeezed out under it.
        age = s.since if second else v["stamp"]
        plate = 1.24 - (1.9 if second else 1.3) * np.clip((age - 0.4) / (2.6 if second else 1), 0, 1) ** 0.7
        if age > 5:
            plate += (1.4 - plate) * ((age - 5) / 3) ** 2
        add(1.0 * (np.abs(y - plate) < 0.07 + 0.16 * np.exp(-age / 0.5)), c["cream"])
        pulp = plate - 0.07 - (0.75 + 0.2 * v["squeeze"]) * min(1.0, age) * np.clip(4 - age / 2, 0, 1)
        add(((y < plate - 0.07) & (y > pulp)) * beads(y - plate, 1.2 * age, 0.2), c["purple"])
        run = plate - 2.4 * age / 3 * (0.6 + 0.4 * np.sin(17 * g.quarter))
        add(0.8 * g.post * (y < plate) * (y > run) * np.clip(1.6 - age / 5, 0, 1), c["juice"])
    elif s.since < 8:
        # The giant berry: eight pieces hit the corners, then all of it pours
        age, d = s.since, v["to_corner"]
        r = (0.55 + 0.4 * np.exp(-age / 0.7)) * np.clip(1.5 - age / 6, 0, 1)
        piece = inside(d - r) * beads(d, 1.5 * age, 0.2)
        hot = np.exp(-age / 0.8)
        add(piece, c["rasp"] * hot + c["purple"] * (1 - hot))
        add(1.2 * skin(d - r, 0.06), c["rasp"])
        gone = 0.95 * age
        flow = v["pour"]
        add((flow < gone) * 0.8 * np.clip((8 - age) / 3, 0, 1), c["juice"])
        add(1.2 * (np.abs(flow - gone) < 0.10), c["rasp"])

    # --- juice, kept until it dries ------------------------------------------
    keep = []
    for i, age, r in v["stains"]:
        flow = v["flow"][:, i]
        reach = (2.9 if s.drive > 0.5 else 1.9) * (1 - np.exp(-age / 3))
        wet = np.clip(1.15 - age / 8, 0, 1) * f.knob["juice"]
        dry = np.clip(age / 4, 0, 1)
        streak = (flow < reach) * (1 - dry + dry * v["dried"][:, i])
        add(1.0 * wet * streak, c["juice"] if r > 0.6 else c["rasp"])
        add(1.1 * np.exp(-age / 6) * (np.abs(flow - reach) < 0.07), c["rasp"])  # the drop at its tip
        if age < 9:
            keep.append([i, age + dt, r])
    v["stains"] = keep
    rgb += world * (s.light * (1 - 0.45 * h.shine * (s.since > 4)))

    # --- the fruit and its bursting, on top -----------------------------------
    best = max(berries, key=berries.get) if berries else -1
    for i, r in berries.items():
        d = v["gap"][:, i]
        around = (0.24 + 0.30 * r) * size * (1 + 0.12 * v["squeeze"] * s.drive)
        lit = inside(d - around) * beads(d, 0.0, 0.17)
        glow = 1.2 if i == best else 0.85
        rgb += (lit * glow * s.hero_light * alive)[:, None] * ripe(c, r)
        if i == best and v["glint"] > 0.05:  # every note glints on the next one to go
            rgb += (inside(d - 0.11) * v["glint"] * s.hero_light)[:, None] * c["cream"]
    for i, age, r in v["stains"]:
        if age < 3:
            d = v["gap"][:, i]
            out = 1.15 * (1 - np.exp(-age / 0.8)) * size
            rgb += (1.3 * skin(d - out, 0.10) * np.exp(-age / 0.9) * s.hero_light)[:, None] * c["rasp"]
            rgb += (inside(d - 0.34 * size * np.exp(-age / 0.7)) * np.exp(-age / 0.6) * s.hero_light)[:, None] * c["cream"]
    np.clip(rgb, 0, 1, out=rgb)
