"""Dodgems: three stubby cars with rubber bumpers, mustard, petrol blue and crimson, veer round the floor and miss
each other by a hair, each with a pole spitting sparks on the roof mesh above it. The growling bass is their
motor: it swells the bodies and feeds the sparks. At the drop nobody misses. Two cars slam together at the foot of
a post and one is thrown up it, a different post each time. Later the arena tips on its side, then upside down.
While the drums play the whole side facing the crowd is at it: on each kick four big cars ram head-on in the middle of the
floor and the roof and bounce apart, each snare rains sparks down the posts, and the bass stacks up the tyre barriers.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "Swerve", "artist": "Phace/Mefjus", "bpm": 172.0, "seconds": 300}
SWATCHES = {"mustard": "#ffb000", "petrol": "#0090a8", "crimson": "#f00028", "spark": "#e8f4ff", "rubber": "#ff5a1e"}
KNOBS = {"sparks": Knob(1.0, 0.0, 1.6), "car size": Knob(1.0, 0.6, 1.6)}
PADS = {"bump": Pad("fire", "rubber"), "power cut": Pad("hold", "petrol")}
# An arena is a square of corners to drive round, and the step from each to its partner across the cube
ARENAS = (((0, 1, 5, 4), 2), ((0, 1, 3, 2), 4), ((2, 3, 7, 6), 2), ((4, 5, 7, 6), 4))
STEPS = (1, 2, 1, 1, 2, 1, 2, 2)  # corners between one bump and the next
CAR = 0.27  # half a car, in edges


def _once(parts):
    """One place on the square for each light. A corner piece is on two sides: keep the one it sticks out along."""
    idx, u = np.concatenate([i for i, _ in parts]), np.concatenate([v for _, v in parts])
    order = np.argsort(-np.abs(u - np.round(u)), kind="stable")
    idx, first = np.unique(idx[order], return_index=True)
    return idx, u[order][first]


def setup(cube):
    arenas = []
    for ring, over in ARENAS:
        floor, roof, posts = [], [], []
        for across, out in ((0, floor), (over, roof)):
            for k in range(4):
                idx, along = cube.route(ring[k] ^ across, ring[(k + 1) % 4] ^ across)
                keep = (along >= 0) & (along <= 1)
                out.append((idx[keep], (k + along[keep]).astype(np.float32)))
        for k in range(4):
            idx, along = cube.route(ring[k], ring[k] ^ over)
            posts.append((idx, along.astype(np.float32)))
        arenas.append((_once(floor), _once(roof), posts))
    at, p = Place(cube), np.clip(cube.xyz / 1.3, -1, 1).astype(np.float32)
    face = np.flatnonzero(p[:, 2] < -0.74)            # the side the crowd sees, after the turn
    flat = np.abs(p[face, 1]) > np.abs(p[face, 0])
    out = np.where(flat, np.abs(p[face, 0]), 2 - np.abs(p[face, 1]))  # 0 mid-rail, 1 in a corner, 2 halfway up a post
    level = np.flatnonzero((p[:, 2] < -0.74) & (np.abs(p[:, 1]) > 0.74))
    posts = np.flatnonzero(at.post)
    near = at.gaps[:, [0, 2, 4, 6]].min(axis=1)
    tyres = np.flatnonzero((near < 0.62) & ~((p[:, 2] < -0.74) & (np.abs(p[:, 1]) > 0.74)) & (near * 14 % 1 < 0.6))
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": at, "arenas": arenas,
            "face": face, "out": out.astype(np.float32), "level": level, "wide": np.abs(p[level, 0]),
            "whose": (p[level, 0] > 0) * 1 + (p[level, 1] > 0) * 2, "poles": posts, "tall": p[posts, 1], "slot": at.lane[posts] * 3,
            "tyres": tyres, "near": near[tyres], "ram": 9.0, "rams": 0, "rain": 9.0, "low": 0.0,
            "from": np.array([-0.3, 0.3, 2.0]), "to": np.array([-0.3, 0.3, 2.0]), "t": 1.0, "k": 0, "pair": 0,
            "flyer": -1, "corner": 0, "up_from": 0, "crash": 0.0, "crash_at": 0.0, "real": False, "arena": 0, "power": 1.0,
            "arc": np.zeros(3), "shape": cube.rng.random(cube.n).astype(np.float32), "tick": 0.0, "seed": 0, "beat": 0.0}


def _gap(u, where):
    """Signed distance round a square four edges long."""
    return (u - where + 2) % 4 - 2


def _next(st, hair):
    """Send the cars to where the next two of them meet."""
    st["k"] += 1
    st["pair"] = (st["pair"] + 1) % 3
    a, b, c = st["pair"], (st["pair"] + 1) % 3, (st["pair"] + 2) % 3
    corner = (st["corner"] + STEPS[st["k"] % len(STEPS)]) % 4
    st["from"] = st["to"].copy()
    goal = np.empty(3)
    goal[a], goal[b], goal[c] = corner - CAR - hair, corner + CAR + hair, corner + 2
    # Everyone keeps to the order they are in, so nobody drives through anybody
    st["to"] = st["from"] + _gap(goal, st["from"])
    st["corner"], st["t"] = corner, 0.0


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = 0.0 if f.freeze else dt / s.span
    if f.discontinuity:
        st.update(flyer=-1, crash=0.0, t=1.0, ram=9.0, rain=9.0)
    alive = min(1.0, 4 * f.energy)
    going = s.drive > 0.5
    chorus = s.drops > 0 and going
    act = (s.scene + max(0, s.drops - 1)) % 4 if chorus else 0
    st["power"] += ((0.0 if f.pad["power cut"].held else 1.0 if going else 0.35) - st["power"]) * (1 - np.exp(-beats / 1.0))
    hair = 0.0 if chorus else 0.045

    # --- driving. A bump, or a near miss, every two beats; every four or eight when the beat is away
    every = 2.0 if chorus else 4.0 if going else 8.0
    st["beat"] += beats
    st["t"] += beats / every
    st["crash"] *= np.exp(-beats / 0.45)
    due = st["t"] >= 1.0 or st["t"] > 0.8 and ear.beat
    if due or s.drop or f.pad["bump"].pressed:
        hard = chorus or s.drop or f.pad["bump"].pressed
        st["real"], st["crash"], st["crash_at"] = hard, 1.0 if hard else 0.35, float(st["corner"])
        # The one behind is thrown, and has to hurry to its next meeting
        st["flyer"] = (st["pair"] if st["k"] % 2 else (st["pair"] + 1) % 3) if hard else -1
        st["up_from"] = st["corner"]
        st["arena"] = act if chorus or s.drop else 0
        _next(st, hair)
    t = min(1.0, st["t"])
    rush = 0.45 * t + 0.55 * (0.5 + 4 * (t - 0.5) ** 3)  # fast off the bumpers, loiter, fast into the next
    here = st["from"] + (st["to"] - st["from"]) * rush
    fly = st["flyer"]
    height = 0.0
    if fly >= 0:
        air = min(1.0, t / 0.66)
        height = 4 * air * (1 - air) * 0.86
        if t < 0.66:
            here[fly] = st["from"][fly]
        else:
            here[fly] = st["from"][fly] + (st["to"][fly] - st["from"][fly]) * ((t - 0.66) / 0.34)

    floor, roof, posts = st["arenas"][st["arena"]]
    paint = (c["mustard"], c["petrol"] * 1.15, c["crimson"])
    growl = h.level * (0.5 + 0.5 * h.shine)
    size = CAR * f.knob["car size"]
    glow = alive * (0.35 + 0.35 * st["power"] + 0.30 * growl)

    # --- the big ones, facing the crowd, whenever the drums play
    lull = s.drive < 0.4  # no drums: the same four creep up to each other once a bar and roll back
    go = max(s.drive, 0.8) * alive * (0.3 + 0.7 * st["power"]) * (1.0 if s.drops else 0.6)
    st["low"] += (ear.rumble - st["low"]) * (1 - np.exp(-dt / (0.03 if ear.rumble > st["low"] else 0.14)))
    st["ram"] += beats
    st["rain"] += beats
    if ear.kick or lull and st["ram"] > 3.5 and ear.beat:
        st["ram"], st["rams"] = 0.0, st["rams"] + 1
    if ear.snap:
        st["rain"] = 0.0
    if go > 0.05:
        on = st["near"] < 0.06 + 0.52 * max(st["low"], 0.6 * growl)  # tyres, stacked out from the corners
        rgb[st["tyres"][on]] += c["rubber"] * np.float32((0.35 + 0.45 * st["low"]) * go)
        if st["rain"] < 1.5:  # sparks down the posts
            y = st["tall"]
            drops = ((y * 4 + 5 * st["rain"] + st["slot"]) % 1 < 0.42) & (y > 1 - 2.6 * st["rain"])
            rgb[st["poles"][drops]] += c["spark"] * np.float32(go * 0.95 * min(1.0, 1.5 - st["rain"]))
        apart = (0.30 if s.drops else 0.38) + 0.44 * (1 - np.exp(-st["ram"] / (1.6 if lull else 0.4)))
        off = np.abs(st["wide"] - apart)
        half = 0.27 * size / CAR
        shine = go * (0.55 + 0.45 * np.exp(-st["ram"] / 0.6))
        tones = np.stack(paint)[(st["whose"] + st["rams"]) % 3]
        tones[(off > half - 0.07)] = c["spark"]
        on = off < half
        rgb[st["level"][on]] = tones[on] * np.float32(shine)
        if st["ram"] < 1.2:  # the shock runs out from the middle and up the posts
            wave = np.abs(st["out"] - 1.8 * st["ram"]) < 0.10
            rgb[st["face"][wave]] = (0.6 * c["rubber"] + 0.4 * c["spark"]) * np.float32(go * (1.3 - st["ram"]))

    idx, u = floor
    roof_idx, roof_u = roof
    for k in range(3):
        if not going and s.drops and k != st["k"] % 3 and st["power"] < 0.5:
            dim = 0.30  # power cut: one car creeps, the others stand with their lamps low
        else:
            dim = 1.0
        if k == fly and height > 0.02:
            continue
        d = np.abs(_gap(u, here[k]))
        body = d < size * (0.50 + 0.20 * growl)
        bumper = (d > size * 0.82) & (d < size)
        rgb[idx[body]] += paint[k] * np.float32(glow * dim)
        rgb[idx[bumper]] += (0.45 * paint[k] + 0.55 * c["spark"]) * np.float32(alive * dim * (0.35 + 0.65 * st["power"]))

    # --- the pole's end on the mesh: a bright shoe, and arcs that jump sideways with the bass and the snare
    st["tick"] += dt / s.span * 4
    if h.note or ear.snap:
        st["arc"][(st["k"] + st["seed"]) % 3] = 1.0
        st["seed"] += 1
    st["arc"] *= np.exp(-beats / 0.5)
    step = np.floor(st["tick"] / 2)  # the arcs re-form twice a beat, not faster
    for k in range(3):
        if k == fly and height > 0.02:
            continue
        d = np.abs(_gap(roof_u, here[k]))
        shoe = d < 0.045
        reach = 0.10 + 0.42 * st["arc"][k]
        teeth = np.sin(roof_u * 47.0 + 2.4 * step + k) > 0.15
        spit = (d < reach) & teeth & (d > 0.06)
        on = np.flatnonzero(shoe | spit)
        rgb[roof_idx[on]] += ((shoe[on] * 0.8 + spit[on] * st["arc"][k] * f.knob["sparks"]) * alive * (0.3 + 0.7 * st["power"]))[:, None].astype(np.float32) * c["spark"]

    # --- the bump: rubber flares both ways from the corner, and one car goes up the post
    if st["crash"] > 0.03:
        d = np.abs(_gap(u, st["crash_at"]))
        ring = 0.75 * (1 - st["crash"])
        flare = (d > ring - 0.08) & (d < ring + 0.08) if st["real"] else d < 0.05
        rgb[idx] += (flare * st["crash"] * alive)[:, None].astype(np.float32) * (0.5 * c["rubber"] + 0.5 * c["spark"])
    if fly >= 0 and height > 0.02:
        post, v = posts[st["up_from"] % 4]
        d = np.abs(v - height)
        body, bumper = d < 0.17, (d > 0.21) & (d < 0.26)
        trail = (v < height - 0.28) & (np.sin(v * 60.0) > 0.0) & (t < 0.33)
        rgb[post] += (body * alive)[:, None].astype(np.float32) * paint[fly]
        rgb[post] += (bumper * alive)[:, None].astype(np.float32) * c["spark"]
        rgb[post] += (trail * alive * 0.55)[:, None].astype(np.float32) * paint[fly]
    rgb *= max(s.light, 0.0) if not h.shine > 0.5 else max(s.light, s.hero_light * 0.6)
