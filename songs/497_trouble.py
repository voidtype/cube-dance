"""A wasps' nest under a tin roof. A paper ball hums amber in the top front corner, swelling with the
singer, and every line he sings lets a few wasps out along the frame. Cold blue tin rattles overhead on the snares.
The drop knocks the nest down: it bounces across the front of the floor while yellow and black knots boil
out of it and dive at the corners, leaving the air hot behind them. Later the swarm flies as one huge
striped wasp, and as two clouds that slam together. In the breakdown blue smoke calms them and the nest is
built again on the other side, layer by layer. The second time it falls it splits, and both halves are furious."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "Trouble", "artist": "Sub Focus/Rudimental/Chronixx/Maverick Sabre", "bpm": 172, "seconds": 233}
SWATCHES = {"wasp": "#ffd000", "amber": "#ff7a00", "rage": "#ff2a00", "tin": "#7fb8e0", "smoke": "#3f63b8", "paper": "#ffc98a"}
KNOTS = 7
# Where the wasps dive: mostly the front corners and the middles of the front edges
SPOTS = np.array([[-1.2, -1.2, 1.2], [1.2, 1.2, 1.2], [-1.2, 1.2, 1.2], [1.2, -1.2, 1.2], [0, 1.2, 1.2], [0, -1.2, 1.2],
                  [-1.2, 0, 1.2], [1.2, 0, 1.2], [1.2, 1.2, -1.0], [-1.2, -1.2, -1.0], [-1.2, 1.2, -0.2], [1.2, -1.2, -0.2]], np.float32)


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    x, y, z = xyz.T
    rng = cube.rng
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "at": at, "x": x, "y": y, "z": z,
            "u": (x + y + z + 0.6 * (at.lane - 0.5)).astype(np.float32),
            "way": np.where(at.lane > 0.5, 1.0, -1.0).astype(np.float32),
            "roof": (y > 1.02).astype(np.float32), "floor": (y < -1.02).astype(np.float32),
            "posts": at.post & (z > 0), "front": np.where(z > 0, 1.0, 0.55).astype(np.float32),
            "a": SPOTS[rng.integers(0, 4, KNOTS)].copy(), "b": SPOTS[rng.integers(0, 8, KNOTS)].copy(), "go": np.ones(KNOTS),
            "heat": np.zeros(cube.n, np.float32), "buzz": 0.0, "roll": 0.0, "clang": 0.0, "flip": 0, "out": 0.0,
            "stomp": 0.0, "hitx": 0.0, "hood": 0.0, "side": 1.0, "built": 1.0, "turn": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    x, y, z, u = st["x"], st["y"], st["z"], st["u"]
    if f.discontinuity:
        st["heat"][:] = 0
        st.update(clang=0.0, stomp=0.0, hood=0.0, out=0.0)
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    fury = float(min(1.0, max(storm, (0.6 if s.drops else 0.42) * drive)) * alive)
    twice = s.drops >= 2
    st["buzz"] += beats * (0.35 + 1.1 * fury)
    st["roll"] += beats
    hold = float(np.clip(1 - s.togo / 8, 0, 1)) if s.togo < 8 else 0.0  # the last two bars before a drop go still
    if s.drop:
        st["roll"] = 0.0
        st["go"][:] = 1.0
        st["side"] = -st["side"]  # the next nest will hang on the other side
        st["built"] = 0.0
        st["a"][:] = st["b"][:] = np.array([-1.2 * st["side"], 0.2, 1.2])  # they all start from the nest

    # --- where the wasps are going -----------------------------------------------------------
    rng = f.cube.rng
    if ear.beat:
        st["turn"] += 1
        for k in range(st["turn"] % 2, KNOTS, 2):
            st["a"][k] = st["b"][k]
            st["b"][k] = SPOTS[int(rng.integers(0, 8 if rng.random() < 0.75 else 12))]
            st["go"][k] = 0.0
    if h.note and fury < 0.7:  # each line of the song lets one out
        k = int(rng.integers(0, KNOTS))
        st["a"][k], st["go"][k] = np.array([1.15 * st["side"], 1.15, 1.15]), 0.0
        st["b"][k] = SPOTS[int(rng.integers(0, 8))]
        st["out"] = 1.0
    st["out"] *= np.exp(-beats / 6)
    st["go"] = np.minimum(1.0, st["go"] + beats / 1.5)

    swarm = np.zeros(at.n, np.float32)
    scene = (s.scene + twice) % 4 if storm > 0.5 else 0
    many = KNOTS - 1 if fury > 0.65 else 2 + int(3 * fury)
    size = (0.22 + 0.26 * fury) * (1 - 0.5 * hold)
    if scene != 1:
        for k in range(many):
            g = 1 - (1 - st["go"][k]) ** 2.5
            p = st["a"][k] + (st["b"][k] - st["a"][k]) * g
            wob = float(0.10 * np.sin(9 * st["buzz"] + 2.1 * k))
            p = [float(v) for v in p]
            d = np.sqrt((x - p[0] - wob) ** 2 + (y - p[1] + wob) ** 2 + (z - p[2]) ** 2)
            np.maximum(swarm, np.clip((size - d) / 0.12 + 0.5, 0, 1), out=swarm)
    if scene == 1:  # the whole swarm flies as one enormous wasp, back and forth over the front
        px, py = 0.95 * np.sin(st["roll"] * np.pi / 8), 0.55 * np.sin(st["roll"] * np.pi / 4)
        lean = 0.5 * np.cos(st["roll"] * np.pi / 8)
        along = (x - px) * np.cos(lean) + (y - py) * np.sin(lean)
        over = -(x - px) * np.sin(lean) + (y - py) * np.cos(lean)
        body = inside(np.hypot(along / 1.35, over / 1.25) - 1 - 0.08 * ear.thump, 0.03) * st["front"]
        bands = np.sin(along * 9 - 5 * st["roll"]) > -0.1
        rgb += c["wasp"] * (body * bands * fury * (0.62 + 0.38 * ear.rumble))[:, None]
        rgb += c["rage"] * (body * ~bands * fury * 0.16)[:, None]
        swarm = np.maximum(swarm, body * 0.35)
    if scene == 2:  # two clouds that slam into each other in the middle on every other beat
        shut = np.abs(np.cos(st["roll"] * np.pi / 4)) ** 0.7
        cloud = inside(np.abs(np.abs(x) - 0.15 - 0.95 * shut) - 0.32, 0.05) * st["front"]
        np.maximum(swarm, cloud, out=swarm)
    dots = np.clip(3 * (np.sin(u * 23 + st["way"] * float(14 * st["buzz"])) + 0.8 * np.sin(u * 14.3 - float(9 * st["buzz"]))) - 0.2, 0, 1)  # yellow bodies, black gaps
    st["heat"] *= float(np.exp(-beats / (0.6 + 0.6 * storm)))
    np.maximum(st["heat"], swarm, out=st["heat"])
    hot = c["amber"] + (c["rage"] - c["amber"]) * (0.75 if twice and storm > 0.4 else 0.15)
    air = alive * (0.35 + 0.65 * fury)
    rgb += hot * (np.clip(st["heat"] * 1.5 - 0.5, 0, 1) * (0.42 * air))[:, None]
    rgb += c["wasp"] * (swarm * dots * float(air * (0.85 + 0.3 * ear.air)))[:, None]

    # --- the tin roof: cold ridges that jump half a step when the snare hits them ---------------
    if ear.snap:
        st["clang"], st["flip"] = 1.0, st["flip"] + 1
    st["clang"] *= np.exp(-beats / 0.6)
    ridge = np.sin((x + z) * 11 + np.pi * st["flip"]) > 0
    rgb += c["tin"] * (st["roof"] * ridge * alive * (1 - 0.7 * hold) * (0.20 + (0.35 + 0.35 * drive) * st["clang"]))[:, None]

    # --- the floor: the kick runs outward from under the nest, the bass climbs the front posts ---
    if ear.kick:
        st["stomp"], st["hitx"] = 1.0, 0.0
    st["hitx"] += beats * 4.5
    st["stomp"] *= np.exp(-beats / 0.8)
    bt = st["roll"]
    # It bounces every two beats and crosses the front in eight
    bx = 1.15 * np.cos(bt * np.pi / 8) * -st["side"]
    by = -0.95 + 1.75 * abs(np.sin(bt * np.pi / 2))
    if drive > 0.3:
        gap = np.abs(x - (bx if storm > 0.5 else 1.1 * st["side"])) + 0.6 * (1.3 - z)
        rgb += hot * (st["floor"] * (np.abs(gap - st["hitx"]) < 0.42) * st["stomp"] * drive * alive * 0.8 * (1 - hold))[:, None]
        climb = (y < -1.3 + 2.3 * ear.rumble * (0.55 + 0.45 * storm)) & st["posts"]
        rgb += c["wasp"] * (climb * (np.sin(y * 13 - 5 * bt) > 0) * drive * alive * 0.6 * (1 - hold))[:, None]

    # --- smoke in the breakdown ------------------------------------------------------------------
    calm = (1 - drive) * (s.calm > 6) * alive
    st["hood"] += (calm - st["hood"]) * (1 - np.exp(-beats / 4))
    if st["hood"] > 0.02:
        rise = 0.35 * bt
        puff = np.sin(2.6 * y - rise * 2 + 1.7 * np.sin(1.9 * x + rise)) + 0.7 * np.sin(3.1 * x + 2.2 * z - rise)
        rgb += c["smoke"] * (np.clip(puff * 1.4 - 0.1, 0, 1) * st["hood"] * 0.42 * (1 - hold))[:, None]
    rgb *= s.light

    # --- the nest: layers of paper, lit from inside by the voice ----------------------------------
    st["built"] = min(1.0, st["built"] + beats / 40 * (storm < 0.4))
    lamp = 0.45 + 0.55 * h.level
    if storm > 0.5:
        balls = [(bx, by, 0.80)]
        if twice or scene == 3:
            balls = [(bx, by, 0.70), (-bx, -0.95 + 1.75 * abs(np.cos(bt * np.pi / 2)), 0.70)]
    else:
        balls = [(1.12 * st["side"], 1.12, (0.28 + 0.50 * st["built"]) * (1 + 0.10 * h.level))]
    for px, py, r in balls:
        px, py, r = float(px), float(py), float(r)
        d = np.sqrt((x - px) ** 2 + (y - py) ** 2 + (z - 1.2) ** 2)
        layer = np.sin(d * 30 - 2.0 * st["buzz"]) > -0.35
        ball = inside(d - r, 0.02)
        if storm > 0.5:
            rgb *= (1 - 0.9 * ball)[:, None]
        rgb += (c["amber"] * 0.35 + c["paper"] * 0.65) * (ball * (0.18 + 0.82 * layer) * lamp * alive * s.hero_light)[:, None]
