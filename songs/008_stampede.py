"""A herd crosses the plains in front of a blood sun.

Hooves: every animal is two hard dots on the ground that bunch and stretch once a beat, the way
a gallop does, with grains of dust thrown up where they land. The sun: a hard red disc that rises
through the frame, and the backs of the herd are only ever seen as black humps cut out of it.
The horns are the hero: each sung or growled note tosses a bone-white V out of one top corner,
two rails for horns and a stub of post for the skull, and it goes back in when the note ends.

Intro: a dark plain, a stray or two, a sliver of sun. Breakdown: the sun hangs huge and hollow in
violet dusk while one animal walks. First drop: the sun is a solid red ball that bursts on one
corner and is driven round the frame, a lurch a beat, with the rest of the cube black. Ranks of
animals vault the near face one way and the far face the other. Every other scene the plain tips
over a quarter turn, so they run up a wall. Second drop: the herd turns back, and it's an eclipse.
The sun is a hollow shell round the whole cube, seen only as burning beads where it cuts the
edges. They split and meet as it swells, and a black moon leaves a crescent on one corner.
"""

import numpy as np

from cube_dance.songkit import Hero, Place, Score, inside, skin, turned

API = 1
SONG = {"title": "Stampede", "artist": "Pola & Bryson/Jelani Blackman", "bpm": 174, "seconds": 228}
SWATCHES = {"blood": "#e00a08", "rim": "#ff5a00", "dust": "#c87418", "dusk": "#4a1480", "bone": "#fff0d2"}
HERD = 9
REACH = 2.3  # metres from the middle to where an animal leaves the plain


def setup(cube):
    rng = cube.rng
    horns = []
    for c in np.flatnonzero(cube.corner_xyz[:, 1] > 0):
        away = np.abs(cube.xyz - cube.corner_xyz[c])
        order = np.sort(away, axis=1)
        on_line = order[:, 1] < 0.2  # on one of the three edges that meet here
        down = away[:, 1] > np.maximum(away[:, 0], away[:, 2])
        horns.append(np.where(on_line, order[:, 2] * np.where(down, 2.6, 1.0), 9.0).astype(np.float32))
    return {
        "hero": Hero("voice", 250, 900), "score": Score(), "at": Place(cube), "horns": horns,
        "xyz": np.asarray(cube.xyz, np.float32), "far": np.square(cube.xyz).sum(axis=1).astype(np.float32),
        "x": (np.arange(HERD) / HERD + 0.05 * rng.random(HERD)) * 2 * REACH,
        "pace": 0.92 + 0.16 * rng.random(HERD), "gait": rng.random(HERD) * 0.35,
        "side": np.where(np.arange(HERD) % 2, 1.3, -1.3), "tall": 0.75 + 0.45 * rng.random(HERD),
        "roll": 0.0, "yaw": 0.0, "view": None, "seen": (0.0, 0.0), "sun": -2.6, "dust": 0.0, "clock": 0.0, "trek": 0.0, "side_up": 1, "count": 1.0,
        "horn": 0, "long": 0.0, "glow": 0.0, "since": 9.0, "vaults": [],
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["vaults"].clear()
        st.update(long=0.0, glow=0.0, dust=0.0)

    def ease(name, to, over):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / over))

    storm, alive = s.storm, min(1.0, 4 * f.energy)
    wild = storm > 0.5
    eclipse = wild and s.drops > 0 and s.drops % 2 == 0
    act = s.scene % 4
    floats = s.calm > 6

    # --- the plain, which can tip over ---
    quarter = (s.scene // 2 + s.drops // 2) if wild else 0
    if s.drop:
        st["yaw"], st["roll"] = np.pi * (s.drops % 2 == 0), quarter * np.pi / 2
    ease("roll", quarter * np.pi / 2, 1.2)
    if st["view"] is None or abs(st["roll"] - st["seen"][0]) > 1e-3 or st["yaw"] != st["seen"][1]:
        st["view"], st["seen"] = turned(st["xyz"], yaw=st["yaw"], roll=st["roll"]), (st["roll"], st["yaw"])
    p = st["view"]
    x, y = p[:, 0], p[:, 1]
    st["clock"] += beats

    def orb(spot, size):
        """A ball anywhere, in metres. Turning the plain leaves the distance to the middle alone."""
        spot = np.asarray(spot, np.float32)
        return np.sqrt(np.maximum(st["far"] - 2 * (p @ spot) + spot @ spot, 0)) - np.float32(size)

    # --- the sun, and backs in front of it ---
    # In a drop it's a ball. Otherwise it's a disc on the far side only.
    hidden = wild and act == 1
    ease("sun", -3.1 if hidden else -0.5 if wild else 0.35 if floats else -2.25 + 0.5 * min(s.opened / 64, 1), 
         0.8 if s.since < 4 else 5)
    if s.drop:
        st["sun"] = -0.5
        st["trek"] = 0.0
    st["trek"] += beats / 16  # corners passed
    if wild and not eclipse:
        # Driven from corner to corner along the frame, half a lurch on each beat
        step = st["trek"] * 16
        turn = np.pi / 4 + np.pi / 32 * (step - 0.7 * np.sin(2 * np.pi * step) / (2 * np.pi))
        spot = 1.3 * np.clip(1.5 * np.array([np.cos(turn), np.sin(turn)]), -1, 1)
        burst = 0.7 * np.exp(-s.since / 1.5)
        near_side = 1.2 if s.scene % 2 == 0 else -1.2
        disc = orb([*spot, near_side], 1.25 + burst + 0.12 * ear.thump)
        if hidden:
            disc += 9
    elif eclipse:
        # 1.84 m is the middle of an edge and 2.25 m a corner, so the beads run between the two
        swell = 2.02 - 0.17 * np.cos(np.pi * st["clock"] / 4)
        off = 0.22 * np.array([np.cos(st["trek"] * 1.6), np.sin(st["trek"] * 1.6), 0.5])
        disc = orb(off, swell)
    else:
        disc = np.maximum(np.hypot(x, y - st["sun"]) - 1.5, p[:, 2] + 1.0)

    # --- the herd ---
    speed = 0.22 if floats else 0.55 + 0.75 * storm
    st["x"] = (st["x"] + beats * speed * st["pace"]) % (2 * REACH)
    ease("count", 1 if floats else HERD if wild else 2 + min(5, s.opened // 24), 1.0)
    n = max(1, min(HERD, int(st["count"] + 0.5)))
    pick = (np.arange(n) * 4) % HERD
    at = st["x"][pick] - REACH
    stride = np.sin(2 * np.pi * (st["clock"] * (0.5 if floats else 1) + st["gait"][pick]))
    hump = -1.35 + st["tall"][pick] + 0.12 * stride
    # A back is a hump: rounded on top, straight down to the ground
    near = np.flatnonzero(y < 0.1)
    gap = np.abs(x[near, None] - at.astype(np.float32)) / 0.27
    over = y[near, None] - (-1.4 + (hump + 1.4) * np.sqrt(np.clip(1 - gap * gap, 0, 1))).astype(np.float32)
    backs = np.zeros(len(x), np.float32)
    backs[near] = (np.clip(0.5 - over / 0.05, 0, 1) * (gap < 1)).max(axis=1)

    if eclipse:
        rim = inside(np.abs(disc) - 0.05 - 0.03 * ear.thump, 0.01)
        rgb += rim[:, None] * c["rim"] * (0.75 + 0.25 * ear.thump)
        rgb += (backs * inside(disc) * (p[:, 2] < -0.9))[:, None] * c["blood"]  # one rail of them, far side
        # The moon crosses one corner of it every eight bars and leaves a crescent
        way = np.array([1.0 if s.scene % 2 == 0 else -1.0, 1.0, 1.0], np.float32)
        slide = 0.86 + 0.09 * np.cos(np.pi * st["trek"])  # thick, then gone, then thick
        crescent = np.maximum(orb(1.3 * way, 1.35), -orb((1.3 - slide) * way, 1.35))
        rgb += inside(crescent)[:, None] * c["blood"] * (0.75 + 0.25 * ear.thump) * (1 - rim[:, None])
    elif floats:
        rgb += skin(disc, 0.16)[:, None] * c["blood"] * 0.9
        rgb += (inside(disc) * (g.grain < 0.14))[:, None] * c["dusk"] * 0.7
    else:
        lit = inside(disc) * (1 - backs)
        edge = np.clip(1 + disc / 0.28, 0, 1)[:, None]
        rgb += lit[:, None] * (c["blood"] * (1 - edge) + c["rim"] * edge) * (0.45 + 0.4 * storm + 0.15 * ear.thump) * max(alive, 0.3)

    # --- hooves ---
    low = np.flatnonzero(y < -1.12)
    lx, lz = x[low, None], p[low, 2, None]
    reach = 0.17 + 0.10 * stride
    feet = np.zeros(len(low), np.float32)
    for foot in (at + reach, at - reach):
        d = np.maximum(np.abs(lx - foot), np.maximum(np.abs(lz - st["side"][pick]) - 0.35, 0))
        feet = np.maximum(feet, inside(d - 0.075).max(axis=1))
    rgb[low] *= 1 - feet[:, None]
    rgb[low] += feet[:, None] * (0.35 * c["bone"] + 0.65 * c["rim"]) * (0.45 + 0.55 * alive)

    # --- dust: grains go out one at a time ---
    st["dust"] = max(st["dust"] * np.exp(-beats / 1.1), (0.35 + 0.65 * storm) * ear.thump * alive)
    height = 0.12 + 0.75 * st["dust"]
    thick = 0.42 * st["dust"] * np.clip(1 - (y + 1.3) / height, 0, 1)
    rgb += (g.grain < thick)[:, None] * c["dust"] * 0.55 * (1 - inside(disc) * 0.8)[:, None]
    if floats:  # it hangs, and climbs
        mote = (g.grain * 37 + g.up * 1.5 - st["clock"] * 0.05) % 1
        rgb += ((mote < 0.03) & (g.grain > 0.7))[:, None] * c["dust"] * 0.8

    # --- ranks vaulting the frame: up one side, over the top, down the other ---
    if s.drop:
        st["vaults"][:] = [(0.0, 1), (0.0, -1)]
    elif ear.beat and wild and ear.beats % (2 if act == 1 else 4) == 0:
        st["side_up"] *= -1  # near face, then far face, always against each other
        st["vaults"].append((0.0, st["side_up"]))
    st["vaults"] = [(v + beats * 0.42, k) for v, k in st["vaults"] if v < 1.15][-4:]
    if st["vaults"]:
        roads = {}
        for face in {k for _, k in st["vaults"]}:
            on = np.flatnonzero(p[:, 2] * face > 0.85)
            fx, fy = x[on] * face, y[on]
            roads[face] = on, np.where(np.abs(fx) > np.abs(fy), np.where(fx < 0, fy + 1.3, 6.5 - fy),
                                       np.where(fy > 0, fx + 3.9, -9)) / 7.8
        for v, face in st["vaults"]:
            on, road = roads[face]
            go = 1 - np.cos(np.pi * np.clip(v, 0, 1))  # hangs at the ends, flies over the top
            behind = go / 2 * 1.2 - 0.1 - road
            stretch = 0.035 + 0.05 * np.sin(np.pi * min(v, 1))
            body = inside(np.abs(behind) - stretch, 0.004)
            legs = inside(np.abs(np.abs(behind) - stretch - 0.035) - 0.010, 0.004)
            shade = np.maximum(body, inside(np.abs(behind) - stretch - 0.06, 0.004))
            rgb[on] *= 1 - shade[:, None]  # black round it, so the shape is clear over the sun
            rgb[on] += body[:, None] * c["rim"] * 0.95 + legs[:, None] * c["bone"] * 0.8

    rgb *= s.light * (1 - 0.45 * h.shine)

    # --- the horns ---
    st["since"] += beats
    if h.note and st["since"] > 0.45:
        st["horn"] = (st["horn"] + (3 if st["horn"] % 2 else 1)) % 4 if st["since"] < 3 else (st["horn"] + 2) % 4
        st["since"], st["long"] = 0.0, 0.25
    ease("long", 0.45 + 0.75 * h.level if h.on else 0.0, 0.18 if h.on else 0.7)
    ease("glow", 1.0 if h.on else 0.0, 0.08 if h.on else 0.6)
    if st["glow"] > 0.02:
        d = st["horns"][st["horn"]]
        horn = inside(d - st["long"])
        shadow = inside(d - st["long"] - 0.18)
        tip = np.clip(d / max(st["long"], 0.1), 0, 1)[:, None] ** 3
        light = st["glow"] * s.hero_light
        rgb *= 1 - (shadow * light)[:, None]
        rgb += (horn * light)[:, None] * (c["bone"] * (1 - 0.6 * tip) + c["rim"] * 0.6 * tip)
    np.clip(rgb, 0, 1, out=rgb)
