"""One ember on the wind. A lone orange spot drifts up a post in the dark, dims to almost nothing,
and every note is a breath that blows it bright and carries it on; more join as the beat settles in.
At the drop they land in dry grass: thin white-hot rims eat outwards across the frame from exactly
where the first two embers were, straw glowing faintly ahead of it, charred black with a few red crumbs behind.
Each growl of the bass is a gust that makes the rim flare and lurch. When everything has burned, it
catches again: as one front driven by the wind, as two fires that meet and starve each other, or as spot fires.
While the drums play there's a whole bed of coals round it: the bass heats it from the floor upwards, each kick is a breath
of wind that goes right across and turns the coals white, and each snare sends streaks of sparks up all the posts."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ember (Noisia Remix)", "artist": "Camo & Krooked", "bpm": 175, "seconds": 313}
SWATCHES = {"ember": "#ff5a08", "coal": "#a81000", "heart": "#ffe2a0", "straw": "#b08a2c", "ash": "#26304a"}
BASE = (0, 5, 1, 4)          # bottom corners, each across from the last
KINDS = ((0, 1, 2, 3), (2, 3, 1, 0), (3, 2, 0, 1))


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        spot, much = lit if where is None else where[lit], much[lit].astype(np.float32)
        for k in range(3):
            rgb[spot, k] += tone[k] * much


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    rough = 0.20 * np.sin(2.3 * x + 1.1 * y) + 0.16 * np.sin(3.1 * z - 1.7 * x + 2) + 0.10 * np.sin(5 * y + 4 * z)
    paths = []
    for b in BASE:
        up, side = cube.route(b, b | 2), cube.route(b | 2, (b | 2) ^ (4 if b in (0, 5) else 1))
        paths.append((np.concatenate((up[0], side[0])), np.concatenate((up[1], side[1] + 1)).astype(np.float32)))
    lump = np.floor((x + 1.4) / 0.13) * 31 + np.floor((y + 1.4) / 0.13) * 57 + np.floor((z + 1.4) / 0.13) * 113
    at = Place(cube)
    post = np.flatnonzero(at.post)
    return {"lump": (np.sin(lump * 12.9898) * 43758.5453 % 1.0).astype(np.float32), "x": (at.x + 0.35 * at.y * at.z).astype(np.float32),
            "post": post, "rise": at.up[post].astype(np.float32), "strip": at.lane[post].astype(np.float32),
            "winds": [], "way": 1, "spray": 9.0, "bass": 0.0, "growl": Hero("bass"), "tone": Hero("lead", 300, 1000), "score": Score(), "at": Place(cube),
            "rough": rough.astype(np.float32), "paths": paths, "along": np.array([0.05, 0.5, 0.2, 0.8]),
            "breath": np.zeros(4), "turn": 0, "fires": [], "surge": 0.0, "wait": 0.0, "lit": 0.0,
            "sparks": [], "crackle": 0.0}


def ignite(f, st, kind, where=None):
    """Start fires: each is how far every light is from where it caught, and how far it has burned."""
    xyz, rng, corner = f.cube.xyz, f.cube.rng, f.cube.corner_xyz
    if kind == 1 and where is None:       # a front with the wind behind it
        a = rng.random() * 2 * np.pi
        d = np.array([np.cos(a), 0.35, np.sin(a)]) / 1.06
        far = xyz @ d
        st["fires"] = [[(far - far.min() + st["rough"]).astype(np.float32), -0.1]]
        return
    if where is not None:
        spots = where
    elif kind == 2:
        i = int(rng.integers(8))
        spots = [corner[i], corner[i ^ 7]]
    elif kind == 3:
        front = np.flatnonzero(xyz[:, 2] > 1.0)          # two where the crowd is, two anywhere
        spots = list(xyz[np.append(rng.choice(front, 2), rng.integers(0, f.cube.n, 2))])
    else:
        spots = [corner[int(rng.integers(4)) * 2 + 1]]      # a front corner
    st["fires"] = [[(np.linalg.norm(xyz - p, axis=1) + 0.8 * st["rough"]).astype(np.float32), -0.05] for p in spots]


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    growl, tone = st["growl"], st["tone"]
    s = st["score"].follow(f, growl)
    ear = s.ear
    tone.hear(f.audio, ear, f.dt, s.span)
    beats = f.dt / s.span
    if f.discontinuity:
        st["fires"], st["sparks"], st["lit"], st["winds"] = [], [], 0.0, []
    alive = min(1.0, 3 * f.energy)
    st["crackle"] += beats
    burning = s.storm > 0.45 or s.drops > 0 and s.drive > 0.6
    st["lit"] += (burning - st["lit"]) * (1 - np.exp(-beats / (0.05 if burning else 2.0)))
    flick = 0.55 + 0.45 * np.sin(6.283 * (g.grain * 7 + st["crackle"] * (0.6 + g.grain)))

    # The bed of coals, as strong as the drums
    go = s.drive * alive * (0.70 + 0.30 * s.storm)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.15)))
    if ear.kick and go > 0.3:
        st["way"] = -st["way"]
        st["winds"] = st["winds"][-1:] + [[0.0, st["way"]]]
    st["spray"] = 0.0 if ear.snap and go > 0.3 else st["spray"] + beats
    if go > 0.05:
        coals = st["lump"] < 0.42
        warm = np.clip((0.05 + 0.80 * st["bass"] - g.up) * 5, 0, 1) * coals * (0.55 + 0.45 * flick)
        add(rgb, c["coal"], warm * (0.45 + 0.55 * st["bass"]) * (1 - 0.35 * s.storm) * go)
        for one in st["winds"]:
            one[0] += beats
            behind = 2.3 * one[0] - 0.1 - (1 + one[1] * st["x"])
            gust = np.clip(behind * 9, 0, 1) * np.clip(1 - behind / 0.60, 0, 1) * coals
            add(rgb, c["ember"], gust * 0.9 * go)
            add(rgb, c["heart"], np.clip(gust * 2.5 - 1.6, 0, 1) * 0.6 * go)
        st["winds"] = [one for one in st["winds"] if one[0] < 1.4]
        if st["spray"] < 1.8:
            behind = st["spray"] * (0.55 + 0.65 * st["strip"]) - 0.05 - st["rise"]
            streak = np.clip(behind * 40, 0, 1) * np.clip(1 - behind / 0.26, 0, 1) * np.clip(1.8 - st["spray"], 0, 1)
            add(rgb, c["heart"], streak * 0.9 * go, st["post"])

    # The fire
    if growl.note:
        st["surge"] = 1.0
    if s.drop:
        ignite(f, st, 0, [f.cube.xyz[idx[np.abs(way - at).argmin()]]
                          for (idx, way), at in zip(st["paths"][:2], st["along"])])
        st["wait"], st["surge"] = 0.0, 2.2      # it lands, and the grass goes up
        for fire in st["fires"]:
            fire[1] = 0.9
    if burning and not st["fires"]:
        st["wait"] += beats
        if ear.beat or st["wait"] > 2:
            ignite(f, st, KINDS[max(0, s.drops - 1) % 3][int(s.scene) % 4])
            st["wait"], st["surge"] = 0.0, 1.5
    if st["fires"]:
        slow = 0.75 if len(st["fires"]) > 1 else 1.0
        for fire in st["fires"]:
            fire[1] += beats * slow * (0.12 + 0.42 * st["surge"])
        depth = -np.min([far - r for far, r in st["fires"]], axis=0)  # metres behind the rim
        if depth.min() > 0.25:
            st["fires"] = []
        behind = np.maximum(depth, 0)
        burnt = np.clip(depth / 0.03, 0, 1)
        hot = min(1.0, st["surge"])
        rim = burnt * np.clip((0.17 + 0.13 * hot - behind) / 0.05, 0, 1)
        flame = burnt * np.exp(-behind / (0.62 + 0.30 * hot)) * flick
        crumbs = burnt * (g.grain > 0.955) * np.exp(-behind / 1.3) * flick
        grass = (depth < 0) * np.clip(1 + depth / 0.8, 0, 1) ** 2 * (0.4 + 0.6 * flick)
        k = st["lit"] * alive
        glow = np.stack((flame * (k * (0.75 + 0.35 * ear.thump)), crumbs * (0.9 * k), grass * (k * (0.10 + 0.20 * ear.air)),
                         rim * (k * (0.8 + 0.4 * hot))), 1).astype(np.float32)
        edge = c["ember"] * (1 - 0.45 * hot) + c["heart"] * (0.22 + 0.50 * hot)
        rgb += glow @ np.stack((c["ember"], c["coal"], c["straw"], edge)).astype(np.float32)
        if ear.snap and len(st["sparks"]) < 6 and burning:   # the snare throws sparks ahead of the rim
            ahead = np.flatnonzero((depth < -0.25) & (depth > -1.3))
            if len(ahead):
                for i in f.cube.rng.choice(ahead, 3):
                    off = np.square(f.cube.xyz - f.cube.xyz[i]).sum(axis=1)
                    st["sparks"].append([np.flatnonzero(off < 0.012), 0.0])
    for spark in st["sparks"]:
        spark[1] += beats
        rgb[spark[0]] += c["heart"] * float(np.exp(-spark[1] / 0.4) * st["lit"])
    st["sparks"] = [x for x in st["sparks"] if x[1] < 1.4]
    st["surge"] *= np.exp(-beats / 0.38)

    # Between fires: cold ash with red crumbs that breathe
    cold = (1 - st["lit"]) * alive
    if s.drops and cold > 0.02:
        breathe = 0.5 + 0.5 * np.sin(0.4 * st["crackle"] + 5 * g.lane)
        rgb += c["ash"] * ((g.up < 0.07) * 0.35 * cold)[:, None]
        rgb += c["coal"] * ((g.grain > 0.93) * (g.up < 0.5) * breathe * 0.7 * cold)[:, None]
    rgb *= s.light

    # The ember, last to go out
    if cold > 0.02:
        many = min(4, 1 + s.opened // 32) if not s.drops else 1 + 2 * (s.drive > 0.6)
        if tone.note or growl.note or ear.beat and s.drive > 0.5:
            st["turn"] = (st["turn"] + 1) % many
            st["breath"][st["turn"]] = 1.0
        st["breath"] *= np.exp(-beats / 0.9)
        st["along"] += beats * (0.035 + 0.13 * st["breath"])
        for i in range(many):
            if st["along"][i] > 1.95:
                st["along"][i] = 0.0
            idx, way = st["paths"][i]
            back = st["along"][i] - way           # edges behind the ember
            b = st["breath"][i]
            ends = min(1.0, (1.95 - st["along"][i]) * 6)
            spot = np.clip((0.055 + 0.025 * b - np.abs(back)) / 0.012, 0, 1)
            tail = (back > 0) * np.exp(-back / (0.04 + 0.16 * b))
            k = cold * s.hero_light * ends
            rgb[idx] += c["coal"] * (tail * (0.15 + 0.9 * b) * k)[:, None]
            rgb[idx] += (c["ember"] * (0.22 + 0.9 * b) + c["heart"] * (0.55 * b * b)) * (spot * k)[:, None]
