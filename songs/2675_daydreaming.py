"""Daydreaming: flat on your back, head over the edge of the bed, until the ceiling is the floor.

The roof square is clean plaster white, with a warm light bulb in the middle of the front of it that swells
with the tune. A small lemon figure, two feet and nothing else, strolls about up there a step a beat, over
the door frame and back round the bulb, and a hairline crack slowly wanders into a coastline. The drop lets
go of the bed: the roof floods with shallow turquoise that hangs down the posts with a white line of surf,
lilac islands come up along the crack, and the figure runs through it kicking drops that fall upwards. Later
the whole room rolls over with the water still in it, and the rain falls up until the ceiling overflows.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Daydreaming", "artist": "Netsky", "bpm": 176, "seconds": 392}
SWATCHES = {"plaster": "#efe6dc", "bulb": "#ffc46a", "lemon": "#ffe800", "sea": "#00c8c0", "deep": "#0070d8",
            "lilac": "#b070ff", "surf": "#eaffff", "peach": "#ff8064"}
ISLES = (-1.75, -0.95, -0.38, 0.55, 1.35)      # along the front path, as the crack runs


def setup(cube):
    at = Place(cube)
    for name in ("x", "y", "z", "lane"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    rng = np.random.default_rng(176)
    roof = at.y > 0.84
    long = np.where(at.post, at.y, np.where(np.abs(at.x) < np.abs(at.z), at.x, at.z))
    chip = rng.random((32, 53)).astype(np.float32)[((long + 1.1) * 11).astype(int) % 32, (at.run * 5) % 53]
    # one path up the front left post, over the top and down the right: -3 to 3, the roof is -1 to 1
    path = np.where(roof & (np.abs(at.x) < 0.98), at.x, np.where(at.x < 0, -1, 1) * (2 - at.y)).astype(np.float32)
    jag = 0.5 + 0.28 * np.sin(9 * long) + 0.2 * np.sin(23 * long + 1)
    order = np.zeros(cube.n, np.float32)
    for part in (roof, at.post):                # rank the strips side by side, so the crack can wander across
        ids = np.unique(at.run[part])
        order[part] = (np.searchsorted(ids, at.run[part]) % 4) / 4
    return {"hero": Hero("voice", 330, 1100), "score": Score(), "at": at, "roof": roof, "chip": chip,
            "path": path, "front": (at.z > 0.84), "floor": (at.y < -0.84) & (at.lane < 0.6),
            "shore": np.where(at.z > 0.84, 1.0, np.where(at.z < -0.84, 0.6, 0)).astype(np.float32), "crack": np.abs(order + 0.125 - jag) < 0.17,
            "long": long.astype(np.float32), "face": np.where(at.z > 0.84, 1.0, 0.6).astype(np.float32),
            "foot": np.array([-0.55, -0.25]), "goal": np.array([-0.55, -0.25]), "next": 0, "way": 1,
            "n": 0, "kick": 0.0, "snap": 0.0, "wave": 0.0, "level": 1.3, "roll": 0.0, "rain": 0.0,
            "tide": 0.0, "bulb": 0.0, "isle": np.zeros(5), "grown": 0.0, "splash": 0.0}


def render(f, rgb):
    st, c, h, at = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, roof, front, chip, path, face = at.x, at.y, st["roof"], st["front"], st["chip"], st["path"], st["face"]
    alive = 0.45 + 0.55 * min(1.0, 3 * f.energy)
    held = 0.25 + 0.75 * np.clip((s.togo - 1) / 10, 0, 1)
    wet = s.drops > 0 and (s.storm > 0.45 or s.since < 16)
    scene = (s.scene + (2 if s.drops > 1 else 0)) % 4 if wet else -1
    if s.since < 16:
        scene = 0
    dusk = s.drops > 1 and s.scene // 4 % 2 == 1      # every other time round, the lagoon at sunset

    # --- what's heard ---
    st["kick"] *= np.exp(-beats / 0.5)
    st["snap"] *= np.exp(-beats / 0.8)
    st["splash"] *= np.exp(-beats / 0.7)
    st["isle"] *= np.exp(-beats / 1.1)
    st["bulb"] += (h.shine * (0.5 + 0.5 * h.level) - st["bulb"]) * (1 - np.exp(-beats / 0.2))
    if s.drop:
        st["n"], st["level"], st["roll"] = 0, 0.95, 0.0
    if ear.beat:
        st["n"] += 1
        st["kick"] = 1.0
        n = st["n"]
        if n % 2 == 0:
            st["snap"] = 1.0
        st["isle"][n * 2 % 5] = 1.0
        # one foot past the other, and turn round at the ends
        lead = st["goal"].max() if st["way"] > 0 else st["goal"].min()
        if abs(lead) > 1.75 and lead * st["way"] > 0:
            st["way"] = -st["way"]
            lead = st["goal"].max() if st["way"] > 0 else st["goal"].min()
        st["goal"][st["next"]] = lead + st["way"] * (0.46 if wet else 0.30)
        st["next"] = 1 - st["next"]
        st["splash"] = 1.0
    n = st["n"]
    st["foot"] += (st["goal"] - st["foot"]) * (1 - np.exp(-beats / 0.16))
    st["wave"] += beats * (0.10 + 0.22 * st["kick"])
    st["rain"] += beats * (0.32 + 0.35 * st["snap"])

    # --- the ceiling, before the water ---
    if not wet:
        st["grown"] = min(1.0, st["grown"] + beats / 128)
        breath = 0.46 + 0.06 * np.sin(np.pi * f.t / (8 * s.span))
        rgb += c["plaster"] * (roof * (front | (at.lane < 0.45)) * breath * face * alive * held)[:, None]
        if s.drive > 0.3:
            # the beat treads on the plaster, a square at a time, and lets daylight down the door frame
            tile = np.floor((st["long"] + 1) * 2).astype(int)
            tread = roof & ((tile + n) % 4 == 0)
            rgb += c["plaster"] * (tread * st["kick"] * 0.65 * s.drive * held * face)[:, None]
            drop = 1 - 2.1 * min(1.0, 1.4 * (1 - st["snap"]))
            door = at.post & (y > drop) & (chip > 0.35)
            rgb += c["bulb"] * (door * (0.10 + 0.5 * st["snap"]) * s.drive * held * face)[:, None]
            seep = np.clip((y - 0.95 + 0.75 * ear.rumble) * 12, 0, 1) * at.post * (chip > 0.5)
            rgb += c["sea"] * (seep * 0.55 * s.drive * held)[:, None]
        reach = np.clip((st["grown"] * 4 - 2 - path) * 8, 0, 1)
        line = st["crack"] & front & (np.abs(path) < 1.9)
        rgb += c["lilac"] * (line * reach * (0.55 + 0.45 * h.shine) * alive)[:, None]
        swell = 0.20 + 0.34 * st["bulb"]
        gap = np.sqrt(x * x + (1.6 * (1 - y)) ** 2)
        bulb = np.clip((swell - gap) * 14, 0, 1) * front
        rgb *= (1 - 0.9 * bulb)[:, None]
        rgb += c["bulb"] * (bulb * (0.65 + 0.5 * st["bulb"]) * alive)[:, None]
    else:
        # --- the water: everything above a line that rocks, with gravity the wrong way up ---
        if scene == 2:
            st["roll"] += beats * 2 * np.pi / 32 * (0.6 + 0.9 * st["kick"])
        else:
            st["roll"] += (np.round(st["roll"] / (2 * np.pi)) * 2 * np.pi - st["roll"]) * (1 - np.exp(-beats / 1.5))
        goal = (-0.22, 0.45, 0.0, 0.7 - 1.5 * ((n % 32) / 32))[scene] - 0.16 * ear.rumble
        st["level"] += (goal - st["level"]) * (1 - np.exp(-beats / (0.35 if s.since < 4 else 0.6)))
        st["level"] = float(st["level"])
        cr, sr = float(np.cos(st["roll"])), float(np.sin(st["roll"]))
        up, over = y * cr + x * sr, x * cr - y * sr
        rock = 0.20 * np.sin(2.4 * over + 1.2 * at.z - 6.28 * st["wave"]) + 0.09 * np.sin(6 * over + 9 * st["wave"])
        depth = up - st["level"] - rock * (0.7 + 0.5 * st["kick"])
        water = np.clip(depth * 16, 0, 1)
        net = np.sin(8 * over + 5 * st["wave"] + 6 * at.lane) * np.sin(7 * up + 5 * at.z - 7 * st["wave"] + 9 * at.lane)
        lit = np.where(net > -0.12, 0.62 + 0.5 * net, 0.06) * float(0.85 + 0.35 * ear.rumble)
        shallow = np.clip(1 - depth / 0.8, 0, 1)[:, None]
        a, b = (c["peach"], c["lilac"]) if dusk else (c["sea"], c["deep"])
        rgb += (b + (a - b) * shallow) * (water * lit * face)[:, None]
        foam = np.clip((0.11 + 0.08 * st["kick"] - np.abs(depth)) * 22, 0, 1)
        rgb += c["surf"] * (foam * face)[:, None]

        # islands along the crack, shouldering up as the drums hit them
        if scene == 1:
            land = np.zeros(f.cube.n, np.float32)
            for k, spot in enumerate(ISLES):
                hop = float(st["isle"][k])
                land = np.maximum(land, np.clip((0.17 + 0.13 * hop - np.abs(path - spot)) * 25, 0, 1) * (0.65 + 0.45 * hop))
            land *= st["shore"]
            rgb *= (land < 0.05)[:, None]
            rgb += (c["sea"] if dusk else c["lilac"]) * land[:, None]

        # the light through the water, wobbling on the floor below
        glint = st["floor"] & (np.sin(7 * over - 6 * st["wave"] + 9 * at.lane) > 0.35)
        rgb += a * (glint * (0.30 + 0.45 * st["snap"]) * face * (scene != 2))[:, None]

        # drops falling upwards
        many = {0: 0.45, 1: 0.35, 2: 0.25, 3: 0.95}[scene]
        fall = (y * 0.5 - st["rain"] * (0.8 + 0.5 * at.lane) + 7 * at.lane) % 1.0
        bead = at.post * (at.lane < many) * (fall > 0.86 - 0.08 * st["snap"]) * (depth < 0)
        rgb += c["surf"] * (bead * (0.6 + 0.4 * st["snap"]) * face)[:, None]

    rgb *= s.light

    # --- the lemon figure, always on top, brighter with the singing ---
    size = 0.115 if wet else 0.095
    one, two = float(st["foot"][0]), float(st["foot"][1])
    gap = np.minimum(np.abs(path - one), np.abs(path - two))
    foot = np.clip((size - gap) * 30, 0, 1) * front
    rgb *= (1 - foot)[:, None]
    rgb += c["lemon"] * (foot * (0.85 + 0.25 * h.shine) * max(s.hero_light, 0.25) * alive)[:, None]
    if wet:   # what it kicks up
        mid = (one + two) / 2
        fly = np.abs(np.abs(path - mid) - 0.25 - 0.65 * (1 - st["splash"]))
        spray = np.clip((0.09 - fly) * 25, 0, 1) * front * (chip > 0.45) * st["splash"]
        rgb += c["lemon"] * (spray * 0.6 * s.hero_light)[:, None] + c["surf"] * (spray * 0.4 * s.hero_light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
