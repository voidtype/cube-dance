"""A speed camera on an empty road. The floor of the cube is a ring road at night: petrol-blue streaks
tear round it, and on one post a column of pips shows how fast they're going. Every few bars the camera
in the corner above goes off twice, hard and white, and the car it caught brakes: the long streak pulls
in to a short fat red block, and whoever is behind it piles up, red too, until the road clears.
In a breakdown one car is left, and the cat's eyes light up amber as it goes by. At the drop everyone is
doing walking pace. Huge red blocks heave forward on each kick, the lorries among them fill a post as they turn the corner, and each
time a nose crosses a painted white line, the line blazes and the camera winks. For the second drop the
road leaves the ground: it goes up one post, over the roof and down the other side."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Slow Down", "artist": "Break, Die", "bpm": 174.0, "seconds": 398}
SWATCHES = {"petrol": "#0085b8", "brake": "#ff1408", "flash": "#f4f8ff", "amber": "#ff9a14", "road": "#04404f"}
KNOBS = {"traffic": Knob(1.0, 0.3, 1.4), "camera": Knob(1.0, 0.0, 1.3)}
PADS = {"camera": Pad("fire", "flash"), "brake": Pad("hold", "brake")}
CARS, FAST = 5, 0.62  # edges a beat


def _loop(a, b):
    """How far round a square each light is, 0 to 4."""
    a, b = a / 2.7, b / 2.7
    return np.where(np.abs(a) >= np.abs(b), np.where(a > 0, 0.5 + b, 2.5 - b), np.where(b > 0, 1.5 - a, 3.5 + a)) % 4


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    roads = []
    for on, a, b in ((y < -0.95, x, z), (y > 0.95, x, z), (z > 0.95, x, y), (z < -0.95, x, y)):
        idx = np.flatnonzero(on)
        u = _loop(a[idx], b[idx]).astype(np.float32)
        gap = np.abs((u * 2 + 0.5) % 1.0 - 0.5) / 2  # to the nearest painted line
        side = np.abs(y[idx]) if a is x and b is z else np.abs(z[idx])
        roads.append((idx, u, (np.rint(u * 2) % 8).astype(int), gap, side > 1.2))
    # Each post, and where on the road its foot is
    posts = [(np.flatnonzero((np.abs(y) < 0.95) & (x * a > 0.95) & (z * b > 0.95)), k)
             for a, b, k in ((1, 1, 1.0), (-1, 1, 2.0), (-1, -1, 3.0), (1, -1, 0.0))]
    posts = [(idx, (y[idx] + 0.95) / 1.9, k) for idx, k in posts]
    lens = np.linalg.norm(p - np.float32([1.3, 1.3, 1.3]), axis=1)
    beam = np.linalg.norm(p - np.float32([1.3, -1.3, 1.3]), axis=1)
    mast = np.flatnonzero((x > 0.95) & (z > 0.95) & (np.abs(y) < 0.95))
    pip = (y[mast] + 0.95) / 1.9 * 9
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "roads": roads, "lens": lens, "beam": beam, "mast": mast,
            "pip": pip, "bar": (pip % 1.0 < 0.55).astype(np.float32), "u": np.linspace(0, 4, CARS, endpoint=False), "v": np.full(CARS, 0.4),
            "caught": np.zeros(CARS), "shot": np.array([9.0, 9.0]), "wink": 0.0, "line": np.zeros(8), "next": 6.0, "speed": 0.5, "push": 0.0, "jam": False, "act": 0, "gone": 999.0, "heavy": 0.0, "posts": posts}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    ease = lambda n: 1 - np.exp(-beats / n)
    # Once it's jammed it stays jammed through a thin bar, until the beat has really gone
    song = f.track if f.track and f.track.phrase else None
    chorus = bool(song and song.phrase.kind == "chorus")
    if s.drop or s.since < 900 and s.storm > 0.6:
        st["jam"] = True
    elif s.calm > (40 if chorus else 8) or f.discontinuity or f.energy < 0.03:
        st["jam"] = False
    jam = st["jam"] or f.pad["brake"].active
    st["heavy"] += (jam - st["heavy"]) * (1.0 if s.drop else ease(1.5))
    storm = st["heavy"]
    calm = s.calm > 6 and not jam
    if f.discontinuity:
        st["caught"][:], st["line"][:], st["next"] = 0, 0, 6.0
        st["act"], st["gone"] = 0, 999.0
        st["shot"][:] = 9.0

    # --- the camera. It waits for a snare, then fires twice ------------------------------------
    st["next"] -= beats
    st["gone"] += beats
    if s.drop and (st["gone"] > 100 or not st["act"]):  # a fill inside a chorus isn't a second drop
        st["act"], st["gone"] = st["act"] + 1, 0.0
    st["shot"] += beats
    fire = f.pad["camera"].pressed or s.drop or st["next"] < 0 and ear.snap and not calm
    u, v = st["u"], st["v"]
    if fire:
        st["next"] = 30.0 if jam else 15.0
        st["shot"][:] = 0.0, -0.75
        st["caught"][int(np.argmin((0.5 + 0.35 - u) % 4))] = 9.0  # the one just past the corner under it
    st["caught"] = np.maximum(st["caught"] - beats, 0)

    # --- traffic: nobody can pass, so it bunches up behind whoever brakes ------------------------
    st["push"] += (ear.thump - st["push"]) * ease(0.15)
    size = np.clip(0.18 + 0.85 * v / FAST, 0, 1.0) + 0.20 * storm + 0.05 * h.level * storm
    if jam:
        v += (0.02 + 0.24 * st["push"] - v) * ease(0.15 if s.since > 2 else 0.05)
    else:
        v += (np.where(st["caught"] > 0, 0.035, FAST * (0.45 if calm else 1.0)) - v) * ease(0.55)
    ahead = (np.roll(u, -1) - u) % 4 - np.roll(size, -1) - 0.10
    v = np.minimum(v, np.clip(ahead, 0, 9) * 1.6)
    was, u = u, (u + v * beats) % 4
    st["u"], st["v"] = u, v
    crossed = np.floor(was * 2) != np.floor(u * 2)
    st["line"] *= np.exp(-beats / 0.8)
    st["line"][(np.floor(u[crossed] * 2) % 8).astype(int)] = 1.0
    if jam and crossed.any():
        st["wink"] = 1.0
    st["wink"] *= np.exp(-beats / 0.30)
    red = np.clip(1.5 - v / (0.42 * FAST), 0, 1) if not calm else np.zeros(CARS)
    if jam:
        red[:] = 1.0

    # --- which roads are open: the floor, later the roof, and the loop over the top ----------------
    if storm > 0.5 and st["act"] >= 2:
        ways = [((2, 1.0, 1),), ((2, 1.0, 1), (3, 1.0, -1)), ((0, 1.0, 1), (2, 0.8, 1))][s.scene % 3]
    elif storm > 0.5:
        ways = [((0, 1.0, 1),), ((0, 1.0, 1), (1, 0.9, -1)), ((1, 1.0, 1),)][s.scene % 3]
    else:
        ways = ((0, 1.0, 1),)
    flash = sum(np.exp(-max(0.0, a) / 0.13) * (a >= 0) for a in st["shot"])
    for road, much, way in ways:
        idx, along, line, gap, top = st["roads"][road]
        behind = (u[None, :] - (along if way > 0 else 4 - along)[:, None]) % 4  # edges behind each nose
        on = np.clip((size - behind) * 40, 0, 1) * np.clip(behind * 60, 0, 1)
        fade = np.clip(1 - behind / size, 0, 1) ** 1.6  # a streak fades out, a block doesn't
        nose = np.clip(1.4 - behind / 0.05, 0, 1)
        cars = on * (red * (0.62 + 0.38 * h.level) + (1 - red) * fade)
        k = much * f.knob["traffic"] * (0.8 if calm else 1.0)
        hot = (cars * red).max(axis=1)
        cold = cars * (1 - red)
        if calm:
            cold[:, 1:] *= 0.0
        light = c["brake"] * (hot * k)[:, None] + c["petrol"] * (cold.max(axis=1) * 1.1 * k)[:, None]
        light += c["flash"] * ((cold > 0) * nose).max(axis=1)[:, None] * 0.7 * k
        # Painted lines, and between them the cat's eyes
        paint = np.clip((0.022 - gap) * 160, 0, 1)
        lines = paint * (0.10 + storm * 0.35 + st["line"][line if way > 0 else (8 - line) % 8] * (0.9 if jam else 0.15)) * much
        light *= (1 - paint * (jam and 1.0))[:, None]
        light += c["flash"] * lines[:, None]
        if calm:
            eyes = (np.abs((along * 6) % 1.0 - 0.5) < 0.17) * top
            light += c["amber"] * (eyes * (0.22 + np.clip(1 - np.abs((u[0] - along + 0.6 + 2) % 4 - 2) / 0.8, 0, 1)))[:, None]
        rgb[idx] += light

    # The big ones are as tall as lorries: a post fills up while one turns the corner below it
    if storm > 0.05 and any(w[0] < 2 for w in ways):
        roof = ways[0][0] == 1
        for idx, up, foot in st["posts"]:
            behind = (u - foot) % 4
            load = np.where(behind < size, np.minimum(behind, size - behind) / size * 2, 0).max()
            tall = np.clip((0.72 * min(1.0, 1.7 * load) - (1 - up if roof else up)) * 24, 0, 1)
            bars = 0.75 + 0.25 * h.level
            rgb[idx] += c["brake"] * (tall * storm * bars * f.knob["traffic"])[:, None]

    # --- the speed column under the camera -------------------------------------------------
    st["speed"] += (float(v[0] if calm else v.mean()) - st["speed"]) * ease(0.6)
    if not jam:
        up = np.clip((max(1.0, 9 * min(1.0, st["speed"] / FAST)) - np.floor(st["pip"])) * 3, 0, 1)
        rgb[st["mast"]] += c["petrol"] * (up * st["bar"] * 0.65)[:, None]
    rgb *= s.light

    # --- the flash: the lens, and a hard white patch of road under it ------------------------------
    k = f.knob["camera"]
    lens = np.flatnonzero(st["lens"] < 0.62)
    rgb[lens] += c["flash"] * (np.clip((0.60 - st["lens"][lens]) * 14, 0, 1) * k * min(1.0, 0.10 * s.light + flash + 0.75 * st["wink"] * jam))[:, None]
    if flash > 0.02:
        patch = np.flatnonzero(st["beam"] < 1.75)
        rgb[patch] += c["flash"] * (np.clip((1.7 - st["beam"][patch]) * 14, 0, 1) * k * min(1.0, flash))[:, None]
    f.light("camera", c["flash"], min(1.0, 0.2 + flash))
