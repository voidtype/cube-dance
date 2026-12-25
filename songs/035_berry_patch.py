"""Berries bursting. Round beaded berries hang on a dark frame, go from sour green through raspberry
to purple, and each note of the lead spits a white seed that runs down the frame and bursts the ripest:
a hot core, a splitting skin, then juice that runs along the rail and down the post, drying into beads.

The intro is one green bunch on one corner; quiet parts are a thin vine drawing itself. Before a chorus
everything goes out but one berry, which swells on its corner until it's too big. Then each drop is its own:
it bursts into eight pieces that pour down the posts; a white press crushes it from above; a knife cuts it in
two, raspberry and sour green, and the halves slide apart; two berries knock together, white where they
overlap. Between them a berry is sliced, one tumbles round the frame, fruit falls into rising jam, and the
press stamps. Late on, there are two knives, two tumbling berries, and the press comes from the side.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin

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
    at = Place(cube)
    for name in ("x", "y", "z"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    return {"hero": Hero("lead", 320, 900), "growl": Hero("bass", 60, 260), "score": Score(), "at": at, "rng": cube.rng,
            "gap": gap.T.copy(), "flow": np.stack(flows).astype(np.float32),
            "dried": beads(np.stack(flows).astype(np.float32), 0, 0.26), "sites": sites,
            "to_corner": (np.linalg.norm(cube.xyz[:, None] - c[None], axis=2).min(axis=1)).astype(np.float32),
            "pour": allpour.astype(np.float32), "vine": vine.astype(np.float32), "walk": c[walk], "xyz": cube.xyz.astype(np.float32),
            "berries": {}, "stains": [], "last": 0, "wait": 9.0, "grow": 0.0, "beats": 0.0, "roll": 0.0,
            "squeeze": 0.0, "jam": 0.0, "falls": [], "stamp": 9.0, "glint": 0.0, "count": 0,
            "seeds": [], "spat": 9.0, "soft": 0.0, "swell": 0.0, "home": 1}


def beads(d, phase=0.0, pitch=0.15):
    """Round drupelets in shells about a berry's middle, with dark between them."""
    return np.clip(2.2 * np.cos((d / pitch - phase) * 2 * np.pi) + 0.9, 0, 1)


def ripe(c, r):
    """Green, raspberry, purple."""
    return c["sour"] + (c["rasp"] - c["sour"]) * r * 2 if r < 0.5 else c["rasp"] + (c["purple"] - c["rasp"]) * (r * 2 - 1)


def spun(t):
    """A turn that snaps on each beat and rests before the next."""
    return np.floor(t) + 1 - (1 - t % 1) ** 4


def sliced(xyz, mid, r, normals, gap):
    """A berry cut by one or two knives and pulled apart: its two flesh colours, and the white cuts."""
    p = xyz - np.asarray(mid, np.float32)
    push, sign, near, there = 0.0, 1.0, 9.0, 1.0
    for n in normals:
        n = np.asarray(n, np.float32)
        d = p @ n
        push = push + (np.sign(d) * gap)[:, None] * n
        sign, near = sign * np.sign(d), np.minimum(near, np.abs(np.abs(d) - gap))
        there = there * (np.abs(d) > gap)
    body = inside(ball(p - push, r)) * there
    cut = body * (near < 0.09)
    return body * (sign > 0) * (1 - cut), body * (sign <= 0) * (1 - cut), cut


def render(f, rgb):
    v, c, g = f.state, f.colour, f.state["at"]
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        v["berries"].clear(), v["stains"].clear(), v["falls"].clear(), v["seeds"].clear()
        v.update(grow=0.0, jam=0.0, stamp=9.0, soft=0.0, swell=0.0)
    alive = min(1.0, 4 * f.energy)
    v["beats"] += dt
    v["wait"] += dt
    v["stamp"] += dt
    v["squeeze"] = 1.0 if ear.beat else v["squeeze"] * np.exp(-dt / 0.4)
    growl = v["growl"].hear(f.audio, ear, f.dt, s.span)
    # The lead spits the seeds. Where it's silent the bass does.
    v["spat"] += dt
    note = v["spat"] > 0.45 and h.note or h.held < 0.25 and v["spat"] > 0.9 and growl.note
    v["glint"] = 1.0 if note else v["glint"] * np.exp(-dt / 0.35)
    rng, size = v["rng"], f.knob["size"] * f.size
    storm = s.storm > 0.5
    early = s.drops == 0
    late = s.drops > 2
    v["soft"] += ((f.energy < 0.82) - v["soft"]) * (1 - np.exp(-dt / 6))
    soft = v["soft"] > 0.55 and s.since > 16
    act = (s.scene + s.drops - 1) % 4 if s.drops and not soft else -1
    kind = (s.drops - 1) % 4
    dropping = s.since < (8 if kind < 2 else 12)
    # The last bars before a chorus: one berry alone, swelling
    hush = s.togo < 16 and s.since > 20
    v["swell"] = min(1.0, v["swell"] + dt / 12) if hush else 0.0
    # --- what grows ---------------------------------------------------------
    berries = v["berries"]
    want = 1 if early and s.opened < 8 or soft or act in (0, 1) else 3 if early else 2
    while len(berries) > want:
        berries.pop(min(berries, key=berries.get))
    v["grow"] += dt * alive
    if len(berries) < want and v["grow"] > (0.8 if storm else 1.5) and not dropping and not hush:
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
    pop = f.pad["burst"].pressed or note and not hush and v["wait"] > (3.0 if storm else 1.8)
    # Fruit that is overripe goes with the beat when there's no lead to burst it
    pop = pop or ear.beat and not hush and v["wait"] > 5 and berries and max(berries.values()) >= 1
    if pop and berries:
        i = max(berries, key=berries.get)
        if berries[i] > 0.3 or f.pad["burst"].pressed:
            v["stains"].append([i, 0.0, berries.pop(i)])
            v["last"], v["wait"] = i, 0.0
            v["count"] += 1
            del v["stains"][:-2]
    if note and not dropping:
        v["seeds"].append([4 * ((v["home"] + 1) % 4) if hush else max(berries, key=berries.get) if berries else v["last"], 0.0])
        v["spat"] = 0.0
        del v["seeds"][:-4]

    if s.drop:
        berries.clear(), v["stains"].clear(), v["falls"].clear(), v["seeds"].clear()
        v["jam"], v["home"] = 0.0, v["home"] + 1

    y = v["xyz"][:, 1]
    world = np.zeros_like(rgb)

    def add(amount, col, to=world):
        amount = np.asarray(amount, np.float32)
        for k in range(3):
            if col[k] > 0.01:
                to[:, k] += amount * float(col[k])

    # --- a breakdown: the vine draws itself ----------------------------------
    calm = alive if not dropping and (soft or early and s.opened >= 4 and s.drive < 0.5) else 0.0
    if calm > 0.02:
        tip = (v["beats"] / 4) % 10
        back = (tip - v["vine"])
        add(calm * 0.6 * ((back > 0) & (back < (0.7 if early else 1.6))), c["sour"] if early else c["purple"])
        add(calm * np.clip(1.5 - np.abs(back) * 18, 0, 1), c["cream"])
        for k in range(3):  # small fruit left hanging behind the tip
            add(calm * inside(np.abs(back - 0.2 - (0.2 if early else 0.45) * k) * 2.6 - 0.05 - 0.05 * k), ripe(c, 0.3 + 0.35 * k))

    # --- scenes of the storm -------------------------------------------------
    if act == 0 and not dropping:  # a berry swings round the frame, and the knife turns on every beat
        way = spun(v["beats"] / 2) * np.pi / 4
        turn = spun(v["beats"]) * np.pi / 5
        mid = (0.95 * np.cos(way), 0.45 * np.sin(v["beats"] / 5), 0.95 * np.sin(way))
        blades = [(np.cos(turn) * 0.8, 0.6, np.sin(turn) * 0.8)]
        if late:
            blades.append((np.sin(turn), 0.0, -np.cos(turn)))
        one, two, cut = sliced(v["xyz"], mid, 1.28 * size, blades, 0.04 + 0.13 * v["squeeze"])
        add(one, c["rasp"]), add(0.85 * two, c["purple"] if late else c["sour"]), add(cut, c["cream"])
    elif act == 1 and not dropping:  # a big berry tumbles round the frame, corner to corner
        v["roll"] += dt / 2
        k, u = int(v["roll"]) % 8, v["roll"] % 1
        u = u * u * (3 - 2 * u)
        mid = v["walk"][k] * (1 - u) + v["walk"][k + 1] * u
        d = np.sqrt(np.square(v["xyz"] - mid.astype(np.float32)).sum(axis=1))
        r = (0.82 + 0.16 * v["squeeze"]) * size
        solid = inside(d - r)
        add(solid * beads(d, 2 * v["roll"], 0.19), c["purple"])
        add(0.9 * skin(d - r, 0.07), c["rasp"])
        if late:  # a raw one rolls the other way, and where they meet it's white
            j = (8 - v["roll"] % 8) % 8
            k, u = int(j), j % 1
            u = u * u * (3 - 2 * u)
            mid = v["walk"][k] * (1 - u) + v["walk"][k + 1] * u
            e = np.sqrt(np.square(v["xyz"] - mid.astype(np.float32)).sum(axis=1))
            other = inside(e - r)
            add(other * (1 - solid) * beads(e, 2 * v["roll"], 0.19), c["sour"])
            add(1.2 * other * solid, c["cream"])
        trail = (v["roll"] % 8 - v["vine"]) % 8  # and smears what it rolled over
        add(0.32 * (trail < 1.7) * (1 - trail / 1.7) * (1 - solid), c["juice"])
    elif act == 2 and not dropping:  # fruit falls down the posts into a rising jam
        v["jam"] = min(1.0, v["jam"] + dt / 40)
        if ear.beat:
            v["falls"].append([v["count"] % 4, 0.0])
            v["count"] += 1
            del v["falls"][:-4]
        level = -1.2 + (1.3 if late else 0.9) * v["jam"]
        # Late on the whole bowl rocks
        tip = (0.45 if late else 0.12) * np.sin(v["beats"] * np.pi / 4)
        wave = level + tip * g.x + 0.07 * np.sin(3 * g.z + 1.6 * v["beats"])
        under = inside(y - wave)
        add(0.55 * under * beads(y - wave, 0.0, 0.3), c["purple"])
        add(1.2 * skin(y - wave, 0.11), c["rasp"])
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
    second = kind == 1 and s.since < 8
    if second or not dropping and pressing and v["stamp"] < 8:
        # The press comes down in one beat, holds, and lifts. Pulp is squeezed out under it.
        age = s.since if second else v["stamp"]
        side = 0 if second or not late else 1 + int(v["beats"] / 8) % 2
        up = y if not side else v["xyz"][:, 0] if side == 1 else -v["xyz"][:, 2]
        if second:  # it hits at full weight, then drives the fruit into the floor in three shoves
            plate = 1.2 - 0.8 * min(3.0, spun(max(age - 1, 0.0))) if age < 5 else -1.2 + 0.85 * (age - 5)
            add(1.0 * (np.abs(up - plate) < 0.10 + 0.16 * np.exp(-(age % 1) / 0.4)), c["cream"])
            deep = 1.25 * np.clip(1 - age / 9, 0, 1)
        else:
            plate = 1.24 - 1.3 * np.clip((age - 0.4), 0, 1) ** 0.7
            if age > 5:
                plate += (1.4 - plate) * ((age - 5) / 3) ** 2
            add(1.0 * (np.abs(up - plate) < 0.07 + 0.14 * np.exp(-age / 0.5)), c["cream"])
            deep = (0.7 + 0.2 * v["squeeze"]) * min(1.0, age) * np.clip(4 - age / 2, 0, 1)
        pulp = (up < plate - 0.1) & (up > plate - 0.1 - deep)
        solid = np.exp(-age / 1.5) if second else 0.0
        add(pulp * np.maximum(solid, beads(up - plate, 1.2 * age, 0.2)), c["purple"])
        if not side:
            run = plate - 0.8 * age * (0.6 + 0.4 * np.sin(17 * g.quarter))
            add(0.8 * g.post * (y < plate - 0.1) * (y > run) * (1 - pulp) * np.clip(1.6 - age / 5, 0, 1), c["juice"])
    elif dropping and kind == 0:
        # The swollen berry goes off on its corner, eight pieces hit the corners, then all of it pours
        age, d = s.since, v["to_corner"]
        if age < 1:
            d = v["gap"][4 * (v["home"] % 4)]
            r = 1.9 + 0.55 * (1 - (1 - age) ** 3)
            add(inside(d - r) * (d > 1.7 * age - 0.5), c["rasp"])
            add((np.abs(d - r) < 0.12) + (d < 0.7 * (1 - age)), c["cream"])
        else:
            age -= 1
            r = (0.45 + 0.4 * np.exp(-age / 0.7)) * np.clip(1.5 - age / 6, 0, 1)
            piece = inside(d - r) * beads(d, 1.5 * age, 0.2)
            hot = np.exp(-age / 0.8)
            add(piece, c["rasp"] * hot + c["purple"] * (1 - hot))
            add(1.2 * skin(d - r, 0.06), c["cream"])
            gone = 1.05 * (age % 3.5)  # and once more, a bar later
            flow = v["pour"]
            add((flow < gone) * (flow > gone - 1.6) * 0.8 * np.clip((8 - age) / 3, 0, 1), c["juice"])
            add(1.0 * (np.abs(flow - gone) < 0.10), c["cream"])
    elif dropping and kind == 2:
        # The knife: straight through a berry nearly as big as the cube, and the halves slide apart
        age = s.since
        turn = spun(age / 2) * np.pi / 4
        gap = 0.05 + 0.75 * (1 - np.exp(-age / 3)) + 0.12 * v["squeeze"]
        one, two, cut = sliced(v["xyz"], (0.55, 0.35, 0.55), 2.0 * np.clip(1.15 - age / 36, 0, 1) - 0.1,
                               [(0.8 * np.cos(turn), 0.6, 0.8 * np.sin(turn))], gap)
        add(one, c["rasp"]), add(two, c["sour"]), add(1.2 * cut, c["cream"])
    elif dropping:
        # Two berries as big as a side knock together on the beat: white wherever both are
        age = s.since
        way = spun(age / 4) * np.pi / 2 - np.pi / 2 if age >= 4 else 0.0
        out = 1.3 + 0.35 * np.sin(np.pi * (age % 1))
        co, si = np.cos(way), np.sin(way)
        a, b = (ball(v["xyz"] - np.array([k * out * co - 1.2 * si, 0.95, k * out * si + 1.2 * co], np.float32),
                     2.05 * np.clip(1.15 - age / 48, 0.7, 1)) for k in (1, -1))
        one, two = inside(a), inside(b)
        old = np.clip(age / 3, 0, 1)
        add(one * (1 - two) * (1 - old + old * beads(a, age / 2, 0.24)), c["rasp"])
        add(two * (1 - one) * (1 - old + old * beads(b, age / 2, 0.24)), c["purple"])
        add(1.2 * one * two, c["cream"])

    # --- juice, kept until it dries ------------------------------------------
    keep = []
    for i, age, r in v["stains"]:
        flow = v["flow"][i]
        reach = (1.3 if early else 2.4 if s.drive > 0.5 else 1.7) * (1 - np.exp(-age / 3))
        wet = np.clip(1.15 - age / 6, 0, 1) * f.knob["juice"]
        dry = np.clip(age / 4, 0, 1)
        streak = (flow < reach) * (1 - dry + dry * v["dried"][i])
        add(1.0 * wet * streak, c["juice"] if r > 0.6 else c["rasp"])
        add(1.1 * np.exp(-age / 6) * (np.abs(flow - reach) < 0.07), c["rasp"])  # the drop at its tip
        if age < 7:
            keep.append([i, age + dt, r])
    v["stains"] = keep
    # Alone in the dark before the chorus: the berry that's about to go
    if v["swell"] > 0:
        world *= 0.0 if v["swell"] > 0.15 else 1 - v["swell"] / 0.15
        d = v["gap"][4 * ((v["home"] + 1) % 4)]
        big = (0.25 + 0.75 * v["swell"] ** 1.5 + 0.10 * v["squeeze"]) * size
    world *= float(s.light * (1 - 0.45 * h.shine * (s.since > 4)))
    rgb += world

    # --- the fruit and its bursting, on top -----------------------------------
    best = max(berries, key=berries.get) if berries else -1
    if v["swell"] > 0:
        add(inside(d - big) * beads(d, 0.0, 0.17) * s.hero_light, ripe(c, v["swell"]), rgb)
        add(skin(d - big, 0.05) * (v["swell"] * s.hero_light), c["cream"], rgb)
        alive *= max(0.0, 1 - v["swell"] / 0.15)
    for i, r in berries.items():
        d = v["gap"][i]
        around = (0.24 + 0.30 * r) * size * (1 + 0.12 * v["squeeze"] * s.drive)
        lit = inside(d - around) * beads(d, 0.0, 0.17)
        glow = 1.2 if i == best else 0.85
        add(lit * (glow * s.hero_light * alive), ripe(c, r), rgb)
        if i == best and v["glint"] > 0.05:  # every note glints on the next one to go
            add(inside(d - 0.11) * (v["glint"] * s.hero_light), c["cream"], rgb)
    # A seed for every note: white, hard, and off down the frame
    for i, age in v["seeds"]:
        flow = v["flow"][i]
        add((np.abs(flow - 1.3 * age) < 0.11) * (1.2 * s.hero_light), c["cream"], rgb)
    v["seeds"] = [[i, age + dt] for i, age in v["seeds"] if age < 2.6]
    for i, age, r in v["stains"]:
        if age < 3 and not hush:
            d = v["gap"][i]
            out = 1.15 * (1 - np.exp(-age / 0.8)) * size
            add(skin(d - out, 0.10) * (1.3 * np.exp(-age / 0.9) * s.hero_light), c["rasp"], rgb)
            add(inside(d - 0.34 * size * np.exp(-age / 0.7)) * (np.exp(-age / 0.6) * s.hero_light), c["cream"], rgb)
    np.clip(rgb, 0, 1, out=rgb)
