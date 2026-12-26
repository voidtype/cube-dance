"""Peeling the planet in one go. The cube is a turning world: dark sea, lamplit coasts. A thumbnail gets in at the
north pole and one long ribbon comes away in a slanting spiral, never breaking, and under it is a tangerine, its wedges
pumping on the kick and the snare. The synth is the thumbnail: each note is a flash of white pith running down the cut.
In the full-power sections the skin loops off up the posts, or the world is sliced in half and turned to show both.
The drop hands it over: the last skin whips round the outside and the bare fruit splits into eight blazing segments,
one thrown to each corner."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "The World Is Yours", "artist": "Delta Heavy", "bpm": 174, "seconds": 253}
SWATCHES = {"sea": "#0a4cff", "coast": "#22d8e8", "lamp": "#ffc65a", "fruit": "#ff6a00", "deep": "#ff3000", "pith": "#fff3d6"}
TURNS = 4.0
MAP = (48, 192)


def setup(cube):
    g = Place(cube)
    way = cube.xyz / np.linalg.norm(cube.xyz, axis=1, keepdims=True)
    # the world, drawn once as a map: a dozen and a half round continents that run into each other
    lat = (np.arange(MAP[0]) + 0.5) / MAP[0] * 2 - 1
    lon = np.arange(MAP[1]) / MAP[1] * TAU
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    flat = np.sqrt(1 - la**2)
    globe = np.stack((flat * np.sin(lo), la, flat * np.cos(lo)), -1)
    spots = cube.rng.standard_normal((17, 3))
    spots /= np.linalg.norm(spots, axis=1, keepdims=True)
    size = cube.rng.uniform(0.28, 0.55, 17)
    land = (size - np.arccos(np.clip(globe @ spots.T, -1, 1))).max(axis=-1)
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "at": g,
            "front": (0.15 + 0.85 * np.clip((g.z + 1) / 2, 0, 1) ** 1.8).astype(np.float32),
            "land": land.astype(np.float32), "row": np.clip((way[:, 1] + 1) / 2 * MAP[0], 0, MAP[0] - 1).astype(int),
            "lon": (np.arctan2(g.x, g.z) / TAU % 1.0).astype(np.float32),  # 0 is straight at the crowd
            "down": ((1 - g.y) / 2 * TURNS).astype(np.float32),
            "check": np.array([bin(i).count("1") % 2 for i in range(8)])[g.near],
            "cut": 0.0, "spin": 0.0, "runs": [], "hit": 0.0, "back": 0.0, "loud": 0.0, "beats": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, front = st["hero"], st["at"], st["front"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["runs"].clear()
        st["cut"] = 0.0
    alive = min(1.0, 4 * f.energy)
    st["loud"] += (max(s.drive, 1.0 if s.since < 20 else 0) - st["loud"]) * (1 - np.exp(-step / 0.8))
    loud = st["loud"]
    st["beats"] += step
    st["spin"] += step * (1 / 24 + loud / 24)
    st["hit"] = 1.0 if ear.kick else st["hit"] * np.exp(-step / 0.55)
    st["back"] = 1.0 if ear.snap and not ear.kick else st["back"] * np.exp(-step / 0.5)
    hit, back, spin = st["hit"] * loud, st["back"] * loud, st["spin"]
    hold = float(np.clip((s.togo - 0.5) / 7, 0.15, 1)) if s.togo < 8 and s.since > 19 else 1.0
    if s.drops:
        scene = ("split", "loops", "half", "split", "peel")[s.scene % 5]
    else:
        scene = ("peel", "half", "loops")[s.scene % 3] if loud > 0.45 else "peel"

    # where the cut has got to, in turns from the pole. It lurches on with each kick
    st["cut"] += step * (TURNS + 1.6) / 32 * (0.45 + 0.55 * loud) * (0.6 + 1.2 * st["hit"])
    if st["cut"] > TURNS + 1.6:
        st["cut"] = 0.0
    turn = (st["lon"] + spin) % 1.0
    along = turn + np.floor(st["down"] - turn)  # how far down the ribbon each light is
    side = (st["down"] - turn) % 1.0  # and where across it, 0 to 1

    # the skin: a lamplit coast round each land, the sea nearly dark
    col = (turn * MAP[1]).astype(int) % MAP[1]
    land = st["land"][st["row"], col]
    coast = np.clip(1.5 - np.abs(land) * 22, 0, 1)
    ground = np.clip(land * 25, 0, 1)
    skin = (c["sea"] * (0.08 + 0.10 * ear.rumble * (land < -0.16))[:, None]
            + c["coast"] * (coast * (0.65 + 0.3 * back))[:, None]
            + c["lamp"] * (ground * (0.30 + 0.3 * h.level + 0.35 * hit) * np.where(np.sin(land * 38) > -0.1, 1.0, 0.15))[:, None])

    # the fruit: eight wedges down from the pole, taking turns with the drums, dark membranes between
    wedge = turn * 8
    odd = wedge.astype(int) % 2
    flesh = np.clip((0.36 - np.abs(wedge % 1.0 - 0.5)) * 14, 0, 1)
    pump = 0.07 + (0.40 * odd + 0.06) * (1 - loud) + 0.95 * np.where(odd, hit, back)  # every other one glows when it is calm
    fruit = c["fruit"] * (flesh * pump)[:, None]

    if scene == "peel":
        bare = np.clip((st["cut"] - along) * 12, 0, 1)
        rgb += skin * (1 - bare)[:, None] + fruit * bare[:, None]
        lip = bare * np.clip((0.13 - side) * 25, 0, 1) + np.clip(1.5 - np.abs(along - st["cut"]) * 14, 0, 1)
        rgb += c["pith"] * (np.minimum(lip, 1) * (0.35 + 0.35 * h.level))[:, None]
    elif scene == "loops":  # the whole skin in the air: wide ribbons climbing the frame round a glowing core
        climb = (st["down"] * 0.55 + st["lon"] + 0.25 * st["beats"]) % 1.0
        band = np.clip((0.21 + 0.07 * hit - np.abs(climb - 0.5)) * 25, 0, 1)
        rgb += skin * (1.5 * band)[:, None] + c["sea"] * (0.30 * band)[:, None]
        rgb += c["pith"] * (np.clip(1.5 - np.abs(np.abs(climb - 0.5) - 0.23 - 0.07 * hit) * 40, 0, 1) * 0.6)[:, None]
        core = np.clip((0.22 + 0.45 * hit - np.abs(g.y)) * 14, 0, 1) * g.post + np.clip((0.22 + 0.45 * back - np.abs(g.x)) * 14, 0, 1) * (~g.post)
        rgb += c["fruit"] * (core * (1 - band) * 0.9)[:, None]
    elif scene == "half":  # sliced through and rolling: half world, half fruit, the knife's edge between
        a = st["beats"] * TAU / 16
        gap = g.x * np.cos(a) + g.y * np.sin(a) + 0.25 * g.z * np.sin(0.5 * a)
        open_ = np.clip(gap * 20, 0, 1)
        rgb += skin * (1.15 * (1 - open_))[:, None] + fruit * (1.15 * open_)[:, None]
        rgb += c["pith"] * np.clip(1.5 - np.abs(gap) * (18 - 9 * hit), 0, 1)[:, None] * 0.8
    else:  # yours: eight segments, one in each corner, and the last of the skin whipping round outside
        thrown = 1 - np.exp(-s.since / 0.35) if s.since < 20 else 1.0
        kick = np.where(st["check"], hit, back)
        reach = (0.34 + 0.34 * kick + 0.30 * np.exp(-s.since / 5)) * thrown
        piece = np.clip((reach - g.arm) * 14, 0, 1)
        rind = np.clip(1.5 - np.abs(reach - g.arm) * 22, 0, 1)
        heart = np.clip(1 - g.arm / 0.7, 0, 1)
        rgb += (c["deep"] + (c["fruit"] - c["deep"]) * heart[:, None]) * (piece * (0.75 + 0.4 * kick))[:, None]
        rgb += c["pith"] * (rind * 0.55)[:, None]
        whip = (st["down"] * 0.5 + st["lon"] - 0.5 * st["beats"]) % 1.0
        tail = np.clip((0.17 - whip) * 25, 0, 1) * (1 - piece)
        rgb += c["coast"] * (tail * 0.55)[:, None] + skin * (0.8 * tail)[:, None]
    rgb *= front[:, None]
    rgb *= (1 - 0.3 * h.shine * (1 - loud)) * alive * hold * s.light

    # the thumbnail: each note is a flash of pith that starts at the crowd and runs down the cut
    if h.note:
        level = float(np.clip(3.2 - 3 * h.pitch, 0.2, 3.2))
        st["runs"] = st["runs"][-3:] + [[0.0, np.floor(level) + spin % 1.0 - 0.15]]
    for run in st["runs"]:
        run[0] += step
        far = np.abs(along - run[1] - 0.55 * run[0])
        spark = np.clip((0.15 - far) * 30, 0, 1) * np.clip((0.75 - side) * 12, 0, 1)
        rgb += c["pith"] * (spark * np.exp(-run[0] / 0.8) * 0.95 * front * alive * hold * s.hero_light)[:, None]
    st["runs"] = [r for r in st["runs"] if r[0] < 3]
