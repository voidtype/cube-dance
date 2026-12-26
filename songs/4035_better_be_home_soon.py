"""A chain ferry hauling itself home at night. Slate water laps up the posts, an iron chain lies link by link
along the front of the river bed, and a flat deck with one butter-coloured lamp crawls along it, always the same
way; the lamp swells with every word that's sung and bows downstream with the waves. The chorus is the far
bank: the chain snaps up out of the water, taut and dripping pewter, and a warm doorway opens the full height
of the front. It never quite shuts again, and each chorus opens the house further."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Better Be Home Soon", "artist": "Crowded House", "bpm": 188.48, "seconds": 186}
SWATCHES = {"slate": "#1f4f78", "pewter": "#b4cad8", "iron": "#8a4a2a", "butter": "#ffc552", "home": "#ff8a2a"}

REACH = 1.5  # the ferry goes from this far left to this far right


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    lane = Place(cube).lane.astype(np.float32)
    front, river = np.flatnonzero(z > 0.93), np.flatnonzero(y < 0.4)
    posts = np.flatnonzero((z > 0) & (np.abs(x) > 0.93) & (np.abs(y) < 1.36))
    fx, fy = x[front], y[front]
    link = (fx * 5.2) % 1.0  # links of chain, every other one turned on its side
    return {"hero": Hero("voice", 220, 1300), "score": Score(fade=False),
            "front": front, "x": fx, "y": fy, "width": np.where(np.floor(fx * 5.2) % 2 > 0, 0.2, 0.13),
            "whole": (link < 0.68).astype(np.float32), "jamb": (np.abs(fx) > 0.93) & (np.abs(fx) < 1.04),
            "river": river, "water": (x[river], y[river], z[river]), "near": np.where(z[river] > 0.5, 1.0, 0.55),
            "posts": posts, "wet": (x[posts], y[posts], z[posts], lane[posts]),
            "rooms": np.flatnonzero(z <= 0.93), "room": (y[z <= 0.93], z[z <= 0.93]),
            "ferry": -0.6, "flow": 0.0, "tug": 0.0, "taut": 0.0, "door": 0.0,
            "in": False, "fall": 0.0, "glow": 0.0, "homes": 0, "lean": 0.0}


def surface(x, z, level, high, flow):
    return level + high * (np.sin(1.9 * x + 1.3 * z + 2.1 * flow) + 0.5 * np.sin(4.1 * x - 2.3 * z + 3.3 * flow))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["taut"] = st["door"] = 0.0
        st["in"], st["homes"] = False, 0
    alive = float(np.clip(f.energy * 4, 0.35, 1))

    # Home: in the chorus. It lets go only when the chorus has really gone.
    was = st["in"]
    st["in"] = bool(s.drop or s.storm > (0.6 if was else 0.78))
    if s.drop or st["in"] and not was:
        st["homes"] += 1
        st["taut"] = min(st["taut"], 0.35)
    home = 1.0 if st["in"] else 0.0
    st["taut"] += (home - st["taut"]) * (1 - np.exp(-beats / (0.45 if home else 5.0)))
    st["door"] += (home - st["door"]) * (1 - np.exp(-beats / (0.8 if home else 7.0)))
    taut, door, homes = st["taut"], st["door"], st["homes"]
    hush = float(np.clip((9 - s.togo) / 6, 0, 1)) if s.togo < 9 and not st["in"] else 0.0
    dim = (1 - 0.6 * hush) * alive

    # The river pushes sideways, higher when the band plays harder
    st["flow"] += beats * (0.16 + 0.16 * s.drive)
    flow, high = st["flow"], 0.10 + 0.20 * s.drive
    level = -0.72 + 0.32 * s.drive * (1 - taut) - 0.42 * taut - 0.2 * hush
    x, y, z = st["water"]
    swell = surface(x, z, level, high, flow)
    bands = np.sin(9 * y + 2.2 * x + 1.7 * z + 3.0 * flow) > 0.0
    crest = np.clip(1.5 - np.abs(y - swell) / 0.05, 0, 1)
    water = c["slate"] * ((y < swell) * (0.22 + 0.55 * bands) * st["near"] * ((0.7 + 0.5 * ear.rumble) * dim))[:, None]
    water += c["pewter"] * (crest * ((0.25 + 0.45 * ear.rumble) * dim * (1 - 0.5 * taut)))[:, None]
    rgb[st["river"]] += water

    # The ferry only knows one way, with a small tug on every beat
    if ear.beat or ear.kick:
        st["tug"] = 1.0
    st["tug"] *= np.exp(-beats / 0.8)
    st["ferry"] += beats * (0.035 + 0.075 * st["tug"])
    if st["ferry"] > REACH:
        st["ferry"] -= 2 * REACH
    boat = st["ferry"]
    st["lean"] += (0.16 * np.sin(2.1 * flow + 1.9 * boat) - st["lean"]) * (1 - np.exp(-beats / 2))
    height = -1.17 + 2.34 * taut

    # Drops run off the chain down the front posts
    st["fall"] += beats * 0.16
    wet = max(taut, 0.35 * s.drive)
    if wet > 0.05:
        x, y, z, lane = st["wet"]
        drop = (y * 0.55 + st["fall"] + lane) % 1.0
        drip = np.clip(1 - drop / 0.16, 0, 1) * (y > surface(x, z, level, high, flow)) * (y < height + 2.4 * (1 - taut))
        rgb[st["posts"]] += c["pewter"] * (drip * (wet * 0.55 * dim))[:, None]

    sing = 0.55 + 0.45 * h.level
    if door > 0.01:  # light spills back into the house, further each time
        y, z = st["room"]
        spill = np.clip((z - (1.2 - (1.0 + 0.8 * min(homes, 3)) * door)) / 0.05, 0, 1)
        if homes < 3:
            spill *= y < -0.93 if homes < 2 else np.abs(y) > 0.93
        rgb[st["rooms"]] += c["home"] * (spill * ((0.18 + 0.22 * sing) * door))[:, None]

    # From here on, only the front, painted from the back to what's nearest
    x, y, face = st["x"], st["y"], rgb[st["front"]]

    # The chain: slack along the bed, lifted at the bow. In the chorus it flies up to the top, taut.
    chain = np.clip((st["width"] - np.abs(y - height)) / 0.03, 0, 1) * st["whole"]
    pulled = np.exp(-np.square((x - boat - 0.55) / 0.38)) * (1 - taut)
    rust = c["iron"] * (1 - taut) + c["pewter"] * taut
    # a tug runs along it, link by link
    run = np.exp(-np.square((x + 1.5 - 3.2 * (1 - st["tug"])) / 0.35)) * st["tug"]
    face *= (1 - 0.85 * chain)[:, None]
    face += rust * (chain * (0.5 + 0.8 * pulled + 0.5 * run + 0.35 * taut) * dim)[:, None]

    # The doorway opens out from the middle of the front, then stays ajar
    if door > 0.01:
        leaf = np.clip((1.5 * door - np.abs(x)) / 0.05, 0, 1) * (y < 1.0)
        face *= (1 - 0.9 * door * leaf)[:, None]
        face += c["home"] * (leaf * ((0.45 + 0.5 * sing) * door))[:, None]
    if homes:
        face += c["home"] * (st["jamb"] * ((0.32 + 0.3 * h.level) * (1 - door) * dim))[:, None]

    # The lamp: a round pool of butter light high on the front, its deck below and its broken reflection
    st["glow"] += (h.level * h.shine - st["glow"]) * (1 - np.exp(-beats / 0.5))
    size = (0.42 + 0.62 * st["glow"] + 0.2 * s.drive) * (1 - 0.45 * hush)
    lamp = boat - st["lean"] - 0.1
    pool = np.hypot(x - lamp, 0.8 * (y - 1.1))
    core = np.clip((size * 0.62 - pool) / 0.05, 0, 1)
    halo = np.clip((size * 1.7 - pool) / (size * 1.1), 0, 1)
    bright = (0.6 + 0.4 * st["glow"]) * s.hero_light * (1 - 0.35 * hush) * alive
    deck = (np.abs(x - boat) < 0.46) & (y < -0.95) & (y > -1.14)
    glint = (np.abs(x - lamp + 0.1 * np.sin(14 * y + 5 * flow)) < 0.24) & (y < -1.14) & (np.sin(9 * y + 2.2 * x + 3 * flow) > 0)
    solid = np.maximum(core, np.maximum(0.75 * deck, 0.55 * glint))
    face *= (1 - 0.9 * np.minimum(1.4 * solid, 1))[:, None]
    face += c["butter"] * ((solid + 0.32 * halo * halo * (1 - core)) * bright)[:, None]
    rgb[st["front"]] = face
