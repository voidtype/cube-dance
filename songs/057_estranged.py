"""Two islands in far corners of the cube, one jade and one coral, drawn like contour maps with hard coasts.
They drift apart and the only thing between them is a bridge of planks three edges long: it's thrown across,
the bass sends blocks of light over it, the planks thin as the islands pull away, it snaps in the middle and
both ends whip home, then it's thrown again by another way round.

Ideas: distance (a coast shrinking to its corner), reaching (a line that has to be thrown), strain (planks
going thin) and the snap. Intro: one island alone, then its neighbour, then throws that fall short and drop
back, each a bit longer. Breakdown: two tiny shores, each with a lighthouse. Every note swings the beams a step
round the frame, opposite ways, and where they find each other the light turns white. Drops, each out of black and
each a different landing: the bridge in one solid piece, then the two shores colliding with a white rift between,
then both bridges as a loop, then two round shells driven into each other, white only where they overlap. Between
them convoys cross both ways, and in the late choruses the shells keep lunging on the kick and the snare.
"""
import numpy as np
from itertools import permutations
from cube_dance.songkit import Hero, Score, turned, slab, skin

API = 1
SONG = {"title": "Estranged - Bredren Remix", "artist": "Rockwell/LaMeduza/Bredren", "bpm": 174, "seconds": 289}
SWATCHES = {"jade": "#00d890", "coral": "#ff3048", "plank": "#ffc060", "snap": "#fff4e0", "sea": "#1428b4"}
HOMES = (4, 1, 5, 0)  # the near island's corner. The far one is always right across the cube
RIM = (4, 6, 2, 3, 1, 5)  # the six corners between them, in walking order
# What each chorus goes through: 0 a bridge, 1 a convoy, 2 the rift, 3 the loop, 4 the shells
SCENES = ((0, 1, 2, 3), (2, 1, 0, 3), (3, 4, 2, 1), (4, 1, 4, 3))


def setup(cube):
    ways, shores, reach = [], [], []
    for home in HOMES:
        shores.append([np.abs(cube.xyz - cube.corner_xyz[c]).sum(axis=1).astype(np.float32) / 2.6
                       for c in (home, home ^ 7)])
        reach.append([np.linalg.norm(cube.xyz - cube.corner_xyz[c], axis=1).astype(np.float32)
                      for c in (home, home ^ 7)])
        some = []
        for turns in permutations((4, 2, 1)):
            total, count, at = np.zeros(cube.n, np.float32), np.zeros(cube.n, np.float32), home
            for leg, turn in enumerate(turns):
                idx, along = cube.route(at, at ^ turn)
                total[idx] += leg + along
                count[idx] += 1
                at ^= turn
            some.append(np.where(count > 0, total / np.maximum(count, 1), -99).astype(np.float32))
        ways.append(some)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "ways": ways, "shores": shores, "reach": reach,
            "lead": Hero("lead", 330, 920), "aim": 0.0, "goal": 0.0, "blow": 99.0,
            "home": 0, "clock": 0.0, "way": 0, "lap": 0, "cargo": [], "side": 0, "size": 0.3,
            "ring": [9.0, 9.0], "hit": [0.0, 0.0], "calm": 0.0, "heard": 0.0}


def planks(u, width, count=5):
    """The bridge deck: hard blocks, `width` 0-1 of the pitch between them."""
    return (np.abs((u * count) % 1.0 - 0.5) < width / 2) & (u > -1)


def bridge(u, q, hot):
    """One life of a bridge, q beats after the throw, 8 long. Gives deck and white-hot ends."""
    if q < 1:                                    # thrown: it lands on the far shore a beat later
        head = 3.1 * (1 - (1 - q) ** 2)
        there, tip = (u > -1) & (u < head), np.abs(u - head) < 0.16
        return there * planks(u, 0.8), tip * 1.0
    if q < 6.5:                                  # held, then strained
        strain = np.clip((q - 3) / 3.5, 0, 1)
        return planks(u, 0.8 - 0.62 * strain) * 1.0, np.zeros_like(u)
    tear = 1.6 * min(1.0, (q - 6.5) / 1.2) ** 1.6  # torn: both ends whip home
    off = np.abs(u - 1.5)
    ends = (off > tear) & (off < tear + 0.22) & (u > -1) if tear < 1.55 else np.zeros_like(u)
    return (off > tear) * planks(u, 0.25), ends * 1.0


def shells(reach, sizes, thick):
    """A round shell about each corner, metres. Gives each one alone, and where they cut each other."""
    a, b = ((far < size) & (far > size - thick) for far, size in zip(reach, sizes))
    return a & ~b, b & ~a, a & b


def landing(kind, st, blow):
    """The first beats of a drop: jade, coral, white and gold in solid pieces, that then break up."""
    near, far = st["shores"][st["home"]]
    ways = st["ways"][st["home"]]
    u, other = ways[st["way"]], ways[5 - st["way"]]
    none = np.zeros(len(u), bool)
    if kind == 3:
        return *shells(st["reach"][st["home"]], (3.25 - 0.2 * blow, 3.25 - 0.2 * blow), 0.8), none
    if kind == 1:
        push = 0.12 * blow                       # each lands with black water either side of the rift
        return (np.abs(near - 0.75 - push) < 0.22, np.abs(far - 0.75 - push) < 0.22,
                np.abs(near - far) < 0.44 - 0.15 * blow, none)
    if kind == 2:                                # one bridge out and the other back, and no land at all
        return none, none, u > -1, (other > -1) & ~(u > -1)
    white = (u > -1) & (np.abs(u - 1.5) < 1.5 - 0.25 * blow)
    return (near < 0.62) & ~white, (far < 0.62) & ~white, white, none


def render(f, rgb):
    st, c = f.state, f.colour
    h, dt = st["hero"], f.dt
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    lead = st["lead"].hear(f.audio, ear, dt, s.span)
    if f.discontinuity:
        st["cargo"].clear()
        st.update(clock=0.0, lap=0, calm=0.0, heard=0.0, blow=99.0)
    alive = min(1.0, 8 * f.energy)

    # --- the clock: runs in beats and leans towards the beat that's heard
    st["clock"] += beats
    st["blow"] = 0.0 if s.drop else st["blow"] + beats
    if s.drop:
        st["clock"], st["home"], st["lap"] = 0.0, (s.drops - 1) % 4, 0
        st["way"] = (4, 1, 4, 4)[st["home"]]     # over the front, where the crowd is
        st["cargo"].clear()
    elif ear.beat:
        st["clock"] += 0.3 * (round(st["clock"]) - st["clock"])
    lap, q = int(st["clock"] // 8), st["clock"] % 8
    if lap != st["lap"]:
        st["lap"], st["way"] = lap, (st["way"] + 1) % 6
    raging = s.storm > 0.4
    st["heard"] += beats * (f.energy > 0.03)
    alone = s.drive < 0.4 and (s.drops > 0 or s.opened >= 40)
    st["calm"] = 0.0 if s.drop else st["calm"] + (alone - st["calm"]) * (1 - np.exp(-beats / (3 if alone else 0.7)))
    calm = st["calm"]
    turn = (max(s.drops, 1) - 1) % 4             # which of the four choruses this is
    scene = SCENES[turn][s.scene % 4] if raging else -1
    fray = raging and s.togo < 16 and s.since > 20  # the next chorus is close: everything pulls apart
    if fray:
        scene = -1
    act = min(3, int(st["heard"] // 32))
    shores = st["shores"][st["home"]]
    ways = st["ways"][st["home"]]

    # --- how far apart they are
    if scene == 2:
        goal = 1.42 - 0.75 * (q / 8) ** 2        # almost touching, and dragged away again
    elif fray:
        goal = 0.34
    elif raging:
        goal = 0.80 - 0.42 * min(1.0, q / 6.5)
    else:
        goal = 0.42 * (1 - calm) + 0.20 * calm
    st["size"] += (goal - st["size"]) * (1 - np.exp(-beats / 0.35))

    # --- the islands. The kick lands on one and the snare on the other
    for i, struck in enumerate((ear.beat or ear.kick, ear.snap)):
        st["hit"][i] = 1.0 if struck else st["hit"][i] * np.exp(-beats / 0.5)
        st["ring"][i] = 0.0 if struck and st["ring"][i] > 0.4 else st["ring"][i] + beats
        if scene == 4:
            continue                             # the shells take over
        if i == 1 and not raging and not s.drops and act < 1:
            continue                             # it doesn't know there's anyone else yet
        d, hit = shores[i], st["hit"][i] * (1 - calm)
        size = st["size"] + 0.07 * hit
        land = (d < size) & (d > size - 0.55) if scene == 2 else d < size  # only the beach near the rift
        lines = (d * 4.5 - 0.25 * st["clock"]) % 1.0 < 0.5      # contours, creeping out to the coast
        coast = np.abs(d - size) < 0.045
        swell = np.abs(d - st["ring"][i] * 1.1) < 0.06         # a ripple through the land from each hit
        glow = land * (lines * (0.30 + 0.35 * hit) + swell * 0.6 * (1 - calm)) + coast * (0.7 + 0.3 * hit)
        rgb += (glow * alive)[:, None] * c[("jade", "coral")[i]]

    # --- alone: two lighthouses looking for each other over black water
    if lead.note:
        st["goal"] += 0.5                        # each note swings them half an edge on
    st["goal"] += beats / 16
    st["aim"] += (st["goal"] - st["aim"]) * (1 - np.exp(-beats / 0.3))
    if calm > 0.03:
        corners, beams = f.cube.corner_xyz, []
        for i in (0, 1):
            where = (st["aim"] * (1 - 2 * i) + 1.5 * i) % 6
            k = int(where) % 6
            a, b = corners[HOMES[st["home"]] ^ RIM[k]], corners[HOMES[st["home"]] ^ RIM[(k + 1) % 6]]
            lamp = corners[HOMES[st["home"]] ^ (7 * i)]
            way = a + (b - a) * (where - k) - lamp
            way = way / np.linalg.norm(way)
            away = f.cube.xyz - lamp
            along = away @ way
            off = np.sqrt(np.maximum(np.square(away).sum(axis=1) - along * along, 0))
            beams.append((along > 0.5) & (off < 0.10 + 0.13 * along))
        shine = calm * alive * (0.55 + 0.45 * lead.shine)
        met = beams[0] & beams[1]
        for lit, name in ((beams[0] & ~met, "jade"), (beams[1] & ~met, "coral"), (met, "snap")):
            rgb[lit] = c[name] * shine
        t = st["clock"] * 0.10
        water = turned(f.cube.xyz, t, 0.28 * np.sin(t * 1.7), 0, (0, -0.55 + 0.25 * np.sin(t), 0))
        rgb += (skin(slab(water, 0.05), 0.06) * calm * alive * 0.55)[:, None] * c["sea"]

    # --- the rift: one sheet of cold light standing in the gap when the shores nearly meet
    if scene == 2:
        gap = np.abs(shores[0] - shores[1])
        rgb += ((gap < 0.05 + 0.10 * ear.crack) * 0.9)[:, None] * c["sea"]

    # --- the shells: the kick drives one in and the snare the other, the bass makes them thick
    if scene == 4:
        sizes = [2.35 + 0.55 * st["hit"][i] + 0.45 * h.level for i in (0, 1)]
        for lit, name in zip(shells(st["reach"][st["home"]], sizes, 0.35 + 0.35 * h.level), ("jade", "coral", "snap")):
            rgb[lit] = c[name] * alive * (1.0 if name == "snap" else 0.75)
    rgb *= s.light

    # --- the bridge, and the bass that crosses it
    u = ways[st["way"]]
    routes = [u]
    if fray:                                     # the deck wears down to threads, and then there's nothing
        st["cargo"].clear()
        deck = planks(u, 0.45 * np.clip((s.togo - 1) / 12, 0, 1))
        rgb += (deck * (0.2 + 0.5 * h.level) * alive * s.hero_light)[:, None] * c["plank"]
    elif scene == 4:
        st["cargo"].clear()
    elif raging:
        if scene == 3 or s.drops >= 2 and scene == 1:
            routes.append(ways[5 - st["way"]])  # the other way round: together they're a loop
        life = q
        if scene == 1:                           # the convoy: this one holds for the whole lap
            life = 1.5 + 0.2 * q if q > 1 else q
        for r, path in enumerate(routes):
            deck, hot = bridge(path, life, h.level)
            rgb += (deck * (0.30 + (0.50 if len(routes) == 1 else 0.35) * h.level) * alive)[:, None] * c["plank"]
            rgb += (hot * 1.2 * alive)[:, None] * c["snap"]
        whole = 0.9 < life < 6.5
        if h.note and whole and len(st["cargo"]) < 6:
            st["cargo"].append([0.0, st["side"], h.pitch])
            st["side"] ^= 1
        if not whole:
            st["cargo"].clear()                  # whatever was on it is lost
    else:
        st["cargo"].clear()
        if calm < 0.5 and act >= 1:
            # throws that fall short, and further each time
            reach = (0, 1.1, 1.75, 2.45)[act]
            out = reach * (1 - (1 - min(q / 1.5, 1)) ** 2) if q < 3 else reach * max(0.0, 1 - ((q - 3) / 2) ** 2)
            line = (u > -1) & (u < out) & planks(u, 0.5)
            tip = (np.abs(u - out) < 0.12) & (out > 0.1)
            rgb += ((line * (0.15 + 0.5 * h.level)) * alive * s.hero_light)[:, None] * c["plank"]
            rgb += (tip * alive * s.hero_light)[:, None] * c["snap"]
    for one in st["cargo"]:
        one[0] += beats * 1.9
        for r, path in enumerate(routes):
            way = one[1] ^ r
            at = 3 - one[0] if way else one[0]
            block = np.abs(path - at) < 0.17 + 0.10 * one[2]
            rgb[block] = c[("jade", "coral")[way]] * 0.85 + c["snap"] * 0.28
    st["cargo"] = [one for one in st["cargo"] if one[0] < 3.1]

    # --- the landing: one solid beat with nothing else lit, then a beat of it coming apart
    blow = st["blow"]
    if blow < 2:
        rgb *= 0.0 if blow < 1 else 0.15
        parts = landing(turn, st, blow)
        broken = blow >= 1
        for lit, name in zip(parts, ("jade", "coral", "snap", "plank")):
            if broken:
                lit = lit & ((st["shores"][st["home"]][0] * 4 + blow) % 1.0 < 1.4 - 0.55 * blow)
            rgb[lit] = c["plank" if broken and name == "snap" else name]
    np.clip(rgb, 0, 1, out=rgb)
