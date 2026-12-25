"""A herd crosses the plains in front of a blood sun.

Hooves: every animal is two hard dots on the ground that bunch and stretch once a beat, the way
a gallop does, with grains of dust thrown up where they land. The sun: a hard red disc that rises
through the frame, and the backs of the herd are only ever seen as black humps cut out of it.
The horns are the hero: each sung or growled note tosses a bone-white V out of one top corner,
two rails for horns and a stub of post for the skull, and it goes back in when the note ends.

Intro: a dark plain, one animal running the frame alone, a sliver of sun. Breakdown: a hollow sun climbs the far side
through violet dusk while one animal walks. The dusk is a sheet of light tilting through the frame, and
it burns orange where it passes through the sun. The second time there are two sheets, white where they cross.

The drops all break out of black, each its own way. One: the sun bursts on a corner to half the
frame with a black shock ring running out through it, shrinks to a ball and is driven round the frame,
a lurch a beat. Two: an eclipse. A shell round the whole cube, seen only as burning beads where it cuts
the edges, with a bite taken out by a black moon, and two opposite posts lit solid red that swap every bar. Three: two suns, one red, one orange, run opposite ways and
go white where they pass through each other. Four: the eclipse in red, an orange sun charging through it.
Between them the sun goes out and the herd gallops alone round six edges that zigzag over the cube,
later two herds that meet head on. Ranks of animals vault the near face one way and the far face the other.
Each chorus deals these out in its own order, a new picture every eight bars.
"""

import numpy as np

from cube_dance.songkit import Hero, Place, Score, inside, skin, turned

API = 1
SONG = {"title": "Stampede", "artist": "Pola & Bryson/Jelani Blackman", "bpm": 174, "seconds": 228}
SWATCHES = {"blood": "#e00a08", "rim": "#ff5a00", "dust": "#c87418", "dusk": "#4a1480", "bone": "#fff0d2"}
HERD = 9
# What each chorus shows, eight bars at a time: Suns, the Ring of an eclipse, Herds on the zigzag
CHORUS = (("S", "H", "SS", "RH"), ("R", "SH", "RS", "SS"), ("SS", "HH", "RS", "H"), ("RS", "HH", "SS", "RHH"))
REACH = 2.3  # metres from the middle to where an animal leaves the plain


def zigzag(xyz, turn):
    """0 to 6 along six edges that touch neither of two opposite corners, -9 on the other edges."""
    q = xyz / np.abs(xyz).max(axis=0) * np.array([turn, 1, 1])
    along = np.abs(q).argmin(axis=1)
    road = np.full(len(q), -9.0, np.float32)
    corner = np.array([1.0, 1.0, -1.0])
    for k, axis in enumerate((0, 2, 1, 0, 2, 1)):
        others = [a for a in range(3) if a != axis]
        on = (along == axis) & (q[:, others] * corner[others] > 0).all(axis=1)
        road[on] = k + 0.5 - 0.5 * q[on, axis] * corner[axis]
        corner[axis] *= -1
    return road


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
        "horn": 0, "long": 0.0, "glow": 0.0, "since": 9.0, "vaults": [], "wild": False,
        "post": [((np.abs(cube.xyz[:, [0, 2]]) > 0.95).all(axis=1) & (np.abs(cube.xyz[:, 1]) < 1.02)
                  & (cube.xyz[:, 0] * cube.xyz[:, 2] * k > 0)).astype(np.float32) for k in (1, -1)],
        "roads": [zigzag(cube.xyz, 1), zigzag(cube.xyz, -1)],
        "pack": np.array([0.0, 0.8, 2.1, 3.3, 3.95, 5.1]),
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
    wild = st["wild"] = (storm > (0.3 if st["wild"] else 0.5)) and (s.calm < 6 or s.since < 8)
    act = s.scene % 4
    show = CHORUS[(max(s.drops, 1) - 1) % 4][act] if wild else ""
    suns, ring, herds = show.count("S"), "R" in show, show.count("H")
    floats = s.calm > 6 and not wild
    # The first blow of a drop: full for most of a beat, then it shrinks back over two
    blow = float(np.clip(1 - (s.since - 0.8) / 2.2, 0, 1)) ** 1.5

    # --- the plain, which can tip over ---
    quarter = (s.scene // 2 + s.drops // 2) if wild else 0
    if s.drop:
        st["clock"] = 0.0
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
    # Out in the quiet it's a disc on the far side only. In a chorus it's a ball.
    ease("sun", -3.1 if wild else min(0.75, -1.3 + s.calm / 32) if floats else -2.25 + 0.5 * min(s.opened / 64, 1),
         0.8 if s.since < 4 else 3)
    if s.drop:
        st["trek"] = 0.0
    st["trek"] += beats / 16  # corners passed
    balls = []
    if suns:
        # Driven from corner to corner along the frame, half a lurch on each beat
        step = st["trek"] * 16
        side = 1.2 if s.scene % 2 == 0 else -1.2
        lurch = step - 0.7 * np.sin(2 * np.pi * step) / (2 * np.pi)
        for start, way in ((np.pi / 4, 1), (np.pi * 1.25, -2))[:suns]:
            turn = start + way * np.pi / 32 * lurch
            spot = 1.3 * np.clip(1.5 * np.array([np.cos(turn), np.sin(turn)]), -1, 1)
            size = 1.3 + (1.55 if show == "S" else 1.1) * blow + 0.15 * ear.thump
            balls.append(orb([*spot, side], size))
    if ring:
        # 1.84 m is the middle of an edge and 2.25 m a corner, so the beads run between the two
        swell = 2.02 - 0.17 * np.cos(np.pi * st["clock"] / 4)
        off = 0.22 * np.array([np.cos(st["trek"] * 1.6), np.sin(st["trek"] * 1.6), 0.5]) * (1 - blow)
        shell = orb(off, swell)
    if not wild:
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

    last = s.drops > 0 and s.drops % 4 == 0  # the last eclipse is a red ring with an orange sun in it
    red_herd = show == "SH"  # red animals against an orange sun
    solid = np.zeros(len(x), np.float32)  # where there's sun, so the dust stays off it
    if ring:
        rim = inside(np.abs(shell) - 0.06 - 0.03 * ear.thump - (0.09 if suns == 0 else 0.03) * blow, 0.008)
        # The black moon sits on one corner, takes a bite out of the ring and leaves a crescent
        way = np.array([1.0 if s.scene % 2 == 0 else -1.0, 1.0, 1.0], np.float32)
        moon = orb(1.3 * way, 1.35 + 0.6 * blow)
        rim *= 1 - inside(moon)
        rgb += rim[:, None] * c["blood" if last else "rim"] * (0.8 + 0.2 * ear.thump)
        # Two opposite posts stand solid in the other colour, in place of the ring, and swap each bar
        post = st["post"][int(st["clock"] // 4) % 2]
        rim *= 1 - post
        rgb *= 1 - post[:, None]
        rgb += post[:, None] * c["rim" if last else "blood"] * (0.8 + 0.2 * ear.thump)
        solid = np.maximum(solid, post)
        if not balls:
            slide = 0.80 + 0.12 * np.cos(np.pi * st["trek"])  # thick, then thin, then thick
            crescent = inside(np.maximum(orb(1.3 * way, 1.35), -orb((1.3 - slide) * way, 1.35)))
            rgb += crescent[:, None] * c["blood"] * (0.8 + 0.2 * ear.thump)
            solid = np.maximum(solid, crescent)
            if blow > 0:  # the diamond: the moon's edge catches fire
                rgb += (inside(np.abs(moon) - 0.10) * blow)[:, None] * c["bone"]
    for k, d in enumerate(balls):
        fill = inside(d) * (1 - 0.92 * backs)
        edge = np.clip(1 + d / 0.28, 0, 1)[:, None]
        tone = c["rim"] if k or ring and last or red_herd else c["blood"] * (1 - edge) + c["rim"] * edge
        if blow > 0:  # white hot at the skin, and a black shock ring runs out through it
            tone = tone + (c["rim"] - tone) * blow
            tone = np.where(d[:, None] > -0.22, c["bone"], tone) * blow + tone * (1 - blow)
            depth = d + 1.3 + (1.55 if show == "S" else 1.1) * blow
            fill = fill * (1 - inside(np.abs(depth - 0.35 - 0.95 * s.since) - 0.11))
        both = np.maximum(solid, rim if ring else 0) * fill
        rgb *= 1 - fill[:, None]
        rgb += fill[:, None] * (tone * (1 - both[:, None]) + c["bone"] * both[:, None]) * (0.8 + 0.2 * ear.thump)
        solid = np.maximum(solid, fill)
    if floats:
        rgb += skin(disc, 0.16)[:, None] * c["blood"] * 0.9
        # Dusk: a hard sheet that tilts as it drifts. The second breakdown has another one against it.
        sheets = []
        for k in range(2 if s.drops > 2 else 1):
            sway = st["clock"] * np.pi / 32 * (1 - 1.6 * k) + 2 * k
            normal = np.array([0.55 * np.sin(sway), 0.8, 0.55 * np.cos(sway)])
            sheets.append(inside(np.abs(p @ (normal / np.linalg.norm(normal)).astype(np.float32)
                                        - np.float32(0.5 * np.sin(sway * 1.5))) - 0.13, 0.01))
        dusk = np.max(sheets, axis=0)
        cross = (sheets[0] * sheets[-1] if len(sheets) > 1 else np.zeros_like(dusk))[:, None]
        burn = inside(disc)[:, None]
        rgb *= 1 - dusk[:, None]
        tone = c["dusk"] * 1.5 * (1 - burn) + c["rim"] * burn
        rgb += dusk[:, None] * (tone * (1 - cross) + c["bone"] * 0.8 * cross)
    elif not wild:
        solid = inside(disc) * (1 - backs)
        edge = np.clip(1 + disc / 0.28, 0, 1)[:, None]
        rgb += solid[:, None] * (c["blood"] * (1 - edge) + c["rim"] * edge) * (0.5 + 0.15 * ear.thump) * max(alive, 0.3)

    # --- herds on the zigzag: hard bodies, bunching and stretching, a white hoof at each end ---
    lone = not wild and not floats  # one long animal, seen from every side as it goes round
    bold = max(alive, 0.3) if lone else 1.0
    for k in range(1 if lone else herds):
        road = st["roads"][k]
        on = np.flatnonzero(road >= 0)
        run = (st["clock"] / 2 - 0.05 * np.sin(2 * np.pi * st["clock"])) * (1 - 2 * k)
        pack = st["pack"][:1] if lone else st["pack"]
        reach = (0.26 if lone else 0.17) + 0.07 * np.sin(2 * np.pi * (st["clock"] + st["gait"][:len(pack)]))
        gap = np.abs((road[on, None] - (pack + run)[None] + 3) % 6 - 3).astype(np.float32)
        body = inside(gap - reach.astype(np.float32), 0.006).max(axis=1)[:, None]
        hoof = inside(np.abs(gap - (reach + 0.075).astype(np.float32)) - 0.03, 0.006).max(axis=1)[:, None]
        shade = inside(gap - (reach + 0.16).astype(np.float32), 0.006).max(axis=1)[:, None]
        rgb[on] = rgb[on] * (1 - shade) + (body * c["blood" if k or red_herd else "rim"] + hoof * c["bone"] * 0.9) * bold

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
    height = 0.12 + 0.40 * st["dust"]
    thick = (0.12 if wild else 0.36) * st["dust"] * np.clip(1 - (y + 1.3) / height, 0, 1)
    rgb += (g.grain < thick)[:, None] * c["dust"] * 0.55 * (1 - solid)[:, None]
    if floats:  # it hangs, and climbs
        mote = (g.grain * 37 + g.up * 1.5 - st["clock"] * 0.05) % 1
        rgb += ((mote < 0.03) & (g.grain > 0.7))[:, None] * c["dust"] * 0.8

    # --- ranks vaulting the frame: up one side, over the top, down the other ---
    if s.drop:
        st["vaults"][:] = [(0.0, 1), (0.0, -1)]
    elif ear.beat and wild and not herds and ear.beats % 4 == 0:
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

    rgb *= s.light * (1 - 0.35 * h.shine * (1 - blow))

    # --- the horns ---
    st["since"] += beats
    if h.note and st["since"] > 0.45:
        st["horn"] = (st["horn"] + (3 if st["horn"] % 2 else 1)) % 4 if st["since"] < 3 else (st["horn"] + 2) % 4
        st["since"], st["long"] = 0.0, 0.25
    toss = 0.35 * np.exp(-st["since"] / 0.4)  # thrown past where it settles, then held as long as the note
    ease("long", 0.45 + (0.65 + 0.35 * storm) * h.level + toss if h.on else 0.0, 0.12 if h.on else 0.6)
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
