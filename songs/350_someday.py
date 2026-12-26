"""A message in a bottle. A small green glass capsule, with a warm scrap of paper glowing inside, bobs round the
floor of the cube along a teal waterline, comes close to one sandy corner and is drawn off again. Each note of the
tune is the lamp in the scrap. In the breakdown the tide climbs and stands the bottle up in the corner post.
The drop pulls the cork: the scrap unrolls both ways as one thin line of lamplight right round the frame, and every
note writes a word on it. Later the sea takes over, and the second drop is an answer: a whole fleet of bottles.
As long as the drums play the sea is up: each kick sends a breaker up all four posts, each snare throws spray along
the top edges from the front, and the bass lifts the swell over the floor."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Someday", "artist": "Lurch", "bpm": 175.0, "seconds": 290}
SWATCHES = {"glass": "#12d95a", "lamp": "#ffb03a", "ink": "#fff0cc", "sea": "#0a6c86", "foam": "#7ff0e6", "sand": "#b5692a"}
SHORE = 1.0  # the ring corner that is land


def thread(cube, order, reach, out):
    """Where each light is along a closed walk of corners, in edges. -1 if it isn't on it."""
    best, u = np.full(cube.n, 9.0), np.full(cube.n, -1.0)
    c = cube.corner_xyz / 1.3 * out
    for k, a in enumerate(order):
        go = c[order[(k + 1) % len(order)]] - c[a]
        t = np.clip((cube.xyz - c[a]) @ go / (go @ go), 0, 1)
        d = np.linalg.norm(cube.xyz - c[a] - t[:, None] * go, axis=1)
        near = d < best
        best[near], u[near] = d[near], (k + t[near]) % len(order)
    return np.where(best < reach, u, -1.0).astype(np.float32)


def setup(cube):
    a, b = [5, 7, 3, 2, 6, 4, 0, 1], [1, 3, 7, 6, 2, 0, 4, 5]
    at = Place(cube)
    x, y, z = cube.xyz.T
    posts = np.flatnonzero((np.abs(x) > 0.95) & (np.abs(z) > 0.95))
    roof = np.flatnonzero(y > 0.95)
    return {"swell": np.stack([way(1.7 * x + 1.1 * z) for way in (np.sin, np.cos)] + [way(2.9 * z - 1.3 * x) for way in (np.sin, np.cos)], 1).astype(np.float32),
            "posts": posts, "tall": (y[posts] + 0.22 * at.lane[posts] + 0.10 * np.sin(2.0 * x[posts] + z[posts])).astype(np.float32),
            "roof": roof, "out": (np.abs(x[roof]) + (1.3 - z[roof]) + 0.35 * at.lane[roof]).astype(np.float32),
            "drops": at.grain[roof], "breakers": [], "spray": [], "bass": 0.0, "roll": 0.0, "xyz": np.ascontiguousarray(cube.xyz, np.float32), "hero": Hero("lead", 330, 1150), "score": Score(), 
            "line": [thread(cube, w, 0.075, 1.31) for w in (a, b)], "band": [thread(cube, w, 0.29, 1.16) for w in (a, b)],
            "ring": cube.corner_xyz[[1, 5, 4, 0]] * (1.16 / 1.3), "u": 0.2, "phase": 0.0, "wave": 0.0, "level": -1.16,
            "stand": 0.0, "spin": 0.0, "words": [], "pen": 0, "sail": 0.0, "lamps": np.zeros(6), "next": 0, "race": 0.0}


def apart(u, at, n=8.0):
    """Edges from a place on a closed walk, the short way."""
    return (u - at + n / 2) % n - n / 2


def spot(ring, u):
    k = int(np.floor(u)) % 4
    return ring[k] + (ring[(k + 1) % 4] - ring[k]) * (u % 1.0)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, x, y, z = s.ear, dt / s.span, *st["xyz"].T
    if f.discontinuity:
        st["words"].clear(), st["breakers"].clear(), st["spray"].clear()
        st["lamps"][:] = 0
    alive = min(1.0, 3 * f.energy)
    raging = s.storm > 0.4
    song = f.track
    late = bool(song and song.duration and song.elapsed > 0.55 * song.duration)  # cued into the second half
    answer = s.drops and s.drops % 2 == 0 or late and s.drops == 1
    act = ((3, 1, 0, 2) if answer else (0, 1, 2, 3))[s.scene % 4] if raging else -1
    N = f.cube.n
    calm = float(np.clip((s.calm - 4) / 12, 0, 1)) * (not raging)

    def ease(name, to, length):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / length))

    # The sea: a rolling surface seen only where it cuts the frame. Kicks heave it up.
    st["wave"] += beats * (0.28 + 0.35 * (act == 1))
    ease("level", (-1.16 + 1.25 * calm) if act != 1 else -0.62, 6.0 if act != 1 else 1.5)
    rough = 0.10 + 0.05 * s.drive + 0.30 * (act == 1)
    w = st["wave"]
    go = s.drive * alive * (1.0 if raging else 0.8)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-beats / (0.08 if ear.rumble > st["bass"] else 0.35)))
    top = st["level"] + 0.55 * st["bass"] * go + 0.10 * ear.thump * s.drive + rough * (st["swell"] @ np.array([0.65 * np.cos(2.1 * w), -0.65 * np.sin(2.1 * w), 0.35 * np.cos(1.3 * w), 0.35 * np.sin(1.3 * w)], np.float32))
    deep = top - y
    foam = np.clip(1.5 - np.abs(deep) / 0.045, 0, 1)
    wet = np.clip(deep * 20, 0, 1) * np.clip(1 - deep / 0.55, 0, 1)
    sea = alive * (0.35 + 0.45 * s.drive if act in (0, 2, 3) else 1.0)
    water = wet * ((0.42 + 0.7 * st["bass"] * go) * sea)
    crest = foam * ((0.45 + 0.45 * ear.thump * s.drive) * sea)
    if calm > 0:  # the tide that lifts the bottle fills the street below it, in slow bands of light
        band = st["swell"][:, 2] * np.cos(1.3 * w) + st["swell"][:, 3] * np.sin(1.3 * w) + 0.6 * np.sin(5.0 * y + 1.6 * w)
        water = np.maximum(water, (deep > 0) * np.clip(band * 5, 0, 1) * (0.62 * calm * alive))
    # Breakers up the posts on the kick, spray along the roof on the snare
    if go > 0.1:
        if ear.kick:
            st["breakers"] = st["breakers"][-1:] + [0.0]
        if ear.snap:
            st["spray"] = st["spray"][-1:] + [0.0]
        for a in st["breakers"]:
            behind = -1.35 + 2.5 * (1 - (1 - min(1.0, a / 1.5)) ** 2) - st["tall"]
            fade = np.clip((1.9 - a) * 1.6, 0, 1) * go
            water[st["posts"]] += np.clip(behind * 14, 0, 1) * np.clip(1 - behind / 0.8, 0, 1) * 1.3 * fade
            crest[st["posts"]] += np.clip(behind * 14, 0, 1) * np.clip(1 - behind / 0.32, 0, 1) * 0.9 * fade
        for a in st["spray"]:
            behind = 2.7 * a - st["out"]
            fly = np.clip(behind * 14, 0, 1) * np.clip(1 - behind / 0.55, 0, 1) * (0.25 + 0.75 * (st["drops"] > 0.4))
            crest[st["roof"]] += fly * (0.8 * go * np.clip(1.8 - a, 0, 1))
    st["breakers"] = [a + beats for a in st["breakers"] if a < 1.9]
    st["spray"] = [a + beats for a in st["spray"] if a < 1.8]
    # The bottle: nearly ashore, then off again. In a storm it races round.
    st["phase"] += beats / 16
    st["race"] += beats * 0.5
    st["spin"] += beats * (0.35 + 0.5 * (act == 1))
    goal = SHORE - (0.30 + 0.62 * (0.5 + 0.5 * np.cos(2 * np.pi * st["phase"])))
    goal = SHORE if calm > 0.05 or act == 0 else st["race"] if act == 1 else goal
    st["u"] = (st["u"] + apart(goal, st["u"], 4.0) * (1 - np.exp(-beats / (0.6 if act == 1 else 2.0)))) % 4.0
    ease("stand", 1.0 if calm > 0.05 else 0.0, 2.5)
    here = spot(st["ring"], st["u"])
    way = spot(st["ring"], st["u"] + 0.16) - spot(st["ring"], st["u"] - 0.16)
    way = way / (np.linalg.norm(way) + 1e-6)
    way = way * (1 - st["stand"]) + np.array([0.0, 1.0, 0.0]) * st["stand"]
    way[1] += 0.22 * np.sin(2.1 * w) * (1 - st["stand"])
    way = way / (np.linalg.norm(way) + 1e-6)
    here = here + np.array([0.0, max(0.0, st["level"] + 1.16) * st["stand"] + 0.05 * np.sin(1.7 * w), 0.0])
    lamp = max(h.level * h.on, np.exp(-h.since / (0.5 * s.span)))
    here, way = here.astype(np.float32), way.astype(np.float32)
    q = st["xyz"] - here
    along = q @ way
    off = np.einsum("ij,ij->i", q, q) - along * along < 0.09
    glass = off * np.clip((0.50 - np.abs(along)) * 40, 0, 1)
    ends = glass * (np.abs(np.abs(along) - 0.44) < 0.05)
    side = np.cross(way, np.array([0.36, 0.48, 0.80], np.float32))
    side = side / (np.linalg.norm(side) + 1e-6)
    other = np.cross(way, side)
    turn = 2 * np.pi * st["spin"] / 4
    face = (q @ side * np.cos(turn) + q @ other * np.sin(turn)) / 0.2
    scrap = glass * np.clip((0.19 - np.abs(along)) * 40, 0, 1)
    green, amber, white = (np.zeros(N, np.float32) for _ in range(3))
    # Everything makes way for the tune, then goes dark before a drop
    dim = (1 - 0.35 * h.shine) * s.light
    if act in (-1, 1):
        behind = 1 - 0.85 * glass  # the water is behind the glass
        water *= behind
        crest *= behind
        up = alive * s.hero_light
        green += (glass * 0.42 + ends * 0.5) * (1 - scrap) * up
        amber += scrap * (0.40 + 0.25 * np.clip(face, -1, 1)) * up
        white += scrap * (lamp * 0.95 * up)

    # The letter, unrolled from the corner where the bottle came ashore
    if h.note:
        st["pen"] += 1
        st["words"] = st["words"][-6:] + [[0.0, (st["pen"] * 0.625) % 8, 0.16 + 0.12 * (st["pen"] * 5 % 3)]]
        st["lamps"][st["next"]] = 1.0
        st["next"] = (st["next"] + 5) % 6
    st["lamps"] *= np.exp(-beats / 0.9)
    if act in (0, 2):
        which = 0 if act == 0 else 1
        line, band = st["line"][which], st["band"][which]
        if act == 0:
            open_ = 4.02 * (1 - (1 - min(1.0, (0.35 + s.since) / 7)) ** 2) if s.since < 7 else 4.02
            gap = np.abs(apart(line, 0.0))
            paper = (line >= 0) * (gap < open_)
            tip = (band >= 0) * (np.abs(np.abs(apart(band, 0.0)) - open_) < 0.10) * (open_ < 4)
        else:  # rolled at both ends, the letter is pulled along the frame
            mid = st["race"] * 0.9 % 8
            paper = (line >= 0) * (np.abs(apart(line, mid)) < 1.6)
            tip = (band >= 0) * (np.abs(np.abs(apart(band, mid)) - 1.6) < 0.09)
            open_ = 4.02
        amber += paper * ((0.50 + 0.22 * ear.thump) * alive) + tip * (0.95 * alive)
        cork = np.exp(-s.since / 0.8) if act == 0 else 0.0
        if cork > 0.03:
            white[f.cube.corner[5]] += cork
        for word in st["words"]:
            word[0] += beats
            d = np.abs(apart(band, word[1]))
            ink = (band >= 0) * (d < word[2]) * (np.abs(apart(band, 0.0)) < open_ if act == 0 else 1)
            white += ink * (np.exp(-word[0] / 0.7) * alive * s.hero_light)
            amber += ink * (0.45 * np.exp(-word[0] / 2.2) * alive * s.hero_light)
    elif act == 3:  # the answer: a fleet, each note lights one lamp
        st["sail"] += beats * 0.22 + 0.10 * ear.beat
        band = st["band"][1]
        k = np.floor((band - st["sail"]) / (8 / 6)).astype(int) % 6
        r = ((band - st["sail"]) % (8 / 6)) - 4 / 6
        on = band >= 0
        hull, rim, note = on * (np.abs(r) < 0.27), on * (np.abs(np.abs(r) - 0.24) < 0.035), on * (np.abs(r) < 0.11)
        pop = 1 + 0.6 * np.exp(-s.since / 1.5)
        green += (hull * 0.34 + rim * 0.55) * (1 - note) * (pop * alive)
        amber += note * (0.4 * alive)
        white += note * st["lamps"][k] * (alive * s.hero_light)
    paints = np.array([c["sea"] * dim, c["foam"] * dim, c["glass"], c["lamp"], c["ink"]], np.float32)
    rgb += np.stack((water, crest, green, amber, white), 1).astype(np.float32) @ paints
    if not raging:  # land: one corner of the floor
        rgb[f.cube.corner[5]] += c["sand"] * (0.38 * alive * dim)
