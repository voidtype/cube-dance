"""Firing at the mirror the astronauts left on the moon.

The gun is a floor corner on the crowd's side, the mirror a grey cratered disc hung in the opposite roof
corner. A kick stabs emerald both ways round the front face until it hits the disc; then black, a held
breath, and one faint speck limps home. The wait gets shorter with every shot of the phrase. With the drums
in, every kick is a shot, along the floor and up or up and along the roof in turn, every snare an echo. Before the drop only
the gun is left, charging. Then the beam stands solid, as wide as the bass is loud, with bright knots tearing
through it both ways. Every eight bars the gun moves to another corner.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lazerbeam", "artist": "ShockOne, Metrik, Kyza", "bpm": 175.0, "seconds": 263}
SWATCHES = {"beam": "#00e05a", "core": "#d8ffe2", "echo": "#8dff3a", "moon": "#8f93a8"}
GUNS = ((-1, -1), (1, -1), (-1, 1), (1, 1))  # left or right, floor or roof


def setup(cube):
    g = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    deep = (1 - g.z) / 2
    ways, discs, routes = [], [], []
    for x, y in GUNS:
        # Edges from the gun: 1 at the two corners between, 2 at the mirror. The back runs a little later.
        d = np.abs(g.x - x) / 2 + np.abs(g.y - y) / 2
        ways.append((d + 0.45 * deep).astype(np.float32))
        # Two ways there: along the gun's own rail first, or up its own post first
        routes.append((((np.abs(g.y - y) < 0.3) | (np.abs(g.x + x) < 0.3)).astype(np.float32),
                       ((np.abs(g.x - x) < 0.3) | (np.abs(g.y + y) < 0.3)).astype(np.float32)))
        disc = np.array([-x * 1.3, -y * 1.3, 1.3], np.float32)
        discs.append(np.linalg.norm(xyz - disc, axis=1).astype(np.float32))
    # Craters: some small balls bitten out all over the frame, so any corner can be the moon
    pits = np.full(cube.n, 9.0, np.float32)
    for _ in range(70):
        i = cube.rng.integers(cube.n)
        r = 0.05 + 0.09 * cube.rng.random()
        pits = np.minimum(pits, np.linalg.norm(xyz - xyz[i], axis=1) - r)
    flat = np.abs(np.stack((g.x, g.y, g.z), 1))
    axis = flat.argmin(axis=1)
    others = np.array([[1, 2], [0, 2], [0, 1]])[axis]
    outer = np.take_along_axis(flat, others, 1) > 0.885
    lane = outer[:, 0] * 2 + outer[:, 1]
    front = (g.z > 0.5).astype(np.float32)
    # Rails running away from the crowd carry the beam to the back
    return {"hero": Hero("lead", 360, 1300), "score": Score(), "at": g, "ways": ways, "routes": routes, "discs": discs,
            "ground": np.where(pits < 0, 0.12, np.where(pits < 0.03, 1.5, 0.72)).astype(np.float32),
            "thin": np.isin(lane, (0, 3)), "front": front, "gun": 0, "shots": [], "echoes": [], "beats": 0,
            "since": 9.0, "hit": 9.0, "stand": 0.0, "go": 0.0, "count": 0, "charge": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span * (0 if f.freeze else 1)
    if f.discontinuity:
        st["shots"].clear(), st["echoes"].clear()
        st["since"], st["hit"], st["stand"], st["go"], st["count"] = 9.0, 9.0, 0.0, 0.0, 0
    alive = min(1.0, 3 * f.energy)
    goal = max(s.storm, min(1.0, 1.2 * s.drive)) if alive > 0.3 else 0.0
    st["go"] += (goal - st["go"]) * (1 - np.exp(-beats / 1.5))
    go = max(st["go"], float(s.since < 24))
    hush = float(np.clip((12 - s.togo) / 8, 0, 1)) if s.since > 4 else 0.0
    blast = np.exp(-s.since / 12)

    # --- the gun moves every eight bars, and the wait starts long again --------------------------
    if ear.beat:
        st["beats"] += 1
    if s.drop or (ear.beat and st["beats"] % 32 == 0 and hush == 0):
        st["gun"] = (st["gun"] + 1) % (4 if s.drops else 2)  # from the roof only after the drop
        st["beats"], st["count"] = 0, 0
        st["shots"].clear(), st["echoes"].clear()
    d, moon = st["ways"][st["gun"]], st["discs"][st["gun"]]
    routes = st["routes"][st["gun"]]

    # --- shots, and what comes back -------------------------------------------------------------
    st["since"] += beats
    st["hit"] += beats
    rapid = go > 0.4
    fire = ear.kick or (rapid and ear.beat) or (h.note and not rapid)
    if s.drop or fire and alive > 0.12 and hush < 0.4 and st["since"] > (0.8 if rapid else 3.5):
        st["since"] = 0.0
        st["count"] += 1
        st["shots"].append((0.0, st["count"] % 2 if rapid else 2))
        if not rapid:  # the held breath, shorter every time
            st["echoes"].append([-max(0.3, 2.4 - 0.35 * st["count"]), 0.45])
    if rapid and hush < 0.4 and (ear.snap or h.note):
        st["echoes"].append([0.0, 1.0 if ear.snap else 0.7])
        if ear.snap:
            st["hit"] = 0.0
    pace = 2.0 if rapid else 4.0  # edges a beat
    old = st["shots"]
    st["shots"] = [(p + beats * pace, way) for p, way in old if p < 4.2][-4:]
    if any(p < 2 <= p + beats * pace for p, _ in old):
        st["hit"] = min(st["hit"], 0.15)
    st["echoes"] = [[p + beats * (1.5 if rapid else 0.8), k] for p, k in st["echoes"] if p < 2.6][-5:]

    share = st["front"] + (1 - st["front"]) * 0.4 * go  # the back only joins in with the drums
    green = np.zeros(len(d), np.float32)
    white = np.zeros(len(d), np.float32)
    tail = 0.6 if rapid else 2.2
    for p, way in st["shots"]:
        behind, on = p - d, routes[way] if way < 2 else 1.0
        green = np.maximum(green, on * (behind > 0) * np.clip(1 - behind / tail, 0, 1) ** 0.6)
        white += on * np.clip(1.5 - np.abs(behind - 0.08) / 0.09, 0, 1)
    lime = np.zeros(len(d), np.float32)
    for p, k in st["echoes"]:
        if p > 0:
            ahead = d - (2.45 - p)
            size = (0.05 + 0.06 * go) * f.size
            lime = np.maximum(lime, k * np.clip(1.5 - np.abs(ahead) / size, 0, 1))
            lime = np.maximum(lime, k * 0.5 * go * st["front"] * (ahead > 0) * np.clip(1 - ahead / 0.3, 0, 1))

    # --- the standing beam: thin until the bass opens it ------------------------------------------
    stand = go * max(blast, np.clip(1.6 * s.storm - 0.7, 0, 1)) * (1 - hush)
    st["stand"] += (stand - st["stand"]) * (1 - np.exp(-beats / 0.3))
    wide = np.where(st["thin"], 1.0, np.clip(1.6 * ear.rumble - 0.9 + blast, 0, 1))
    solid = st["stand"] * wide * (0.42 + 0.3 * ear.rumble + 0.25 * blast) * st["front"]
    green = np.maximum(green * 0.9, solid)

    # --- the moon and its mirror -------------------------------------------------------------------
    flash = np.exp(-st["hit"] / 0.6)
    size = 0.62 + 0.25 * go + 0.12 * flash
    disc = np.clip((size - moon) * 25, 0, 1) * st["ground"] * (1 - 0.85 * hush)
    ring = np.clip(1.5 - np.abs(moon - size - 0.9 * st["hit"]) / 0.09, 0, 1) * flash * go
    grey = disc * (0.38 + 0.30 * h.level + 0.25 * go)
    lime = lime + ring * 0.8 + disc * flash * 0.4
    out = 1 - 0.8 * np.clip((size - moon) * 25, 0, 1)  # the beam stops at the disc

    # --- charging: only the gun is left --------------------------------------------------------------
    st["charge"] = hush
    muzzle = np.clip(1.5 - d / (0.10 + 0.10 * hush + 0.05 * ear.thump), 0, 1) * st["front"]
    green = green * share * out * (1 - 0.9 * hush) + muzzle * (0.25 + 0.5 * hush)

    paint = np.stack((c["beam"], c["core"], c["moon"])).T.astype(np.float32)
    layers = np.stack((green * (1 - 0.6 * np.minimum(1, white)), white * share * out * (1 - hush), grey))
    rgb += (paint @ layers.astype(np.float32)).T * (alive * s.light)
    rgb += np.outer(lime * share * (1 - 0.8 * hush), c["echo"]) .astype(np.float32) * (alive * s.hero_light)
