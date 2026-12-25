"""Two islands in far corners of the cube, one jade and one coral, drawn like contour maps with hard coasts.
They drift apart and the only thing between them is a bridge of planks three edges long: it's thrown across,
the bass sends blocks of light over it, the planks thin as the islands pull away, it snaps in the middle and
both ends whip home, then it's thrown again by another way round.

Ideas: distance (a coast shrinking to its corner), reaching (a line that has to be thrown), strain (planks
going thin) and the snap. Intro: one island alone, then its neighbour, then throws that fall short and drop
back, each a bit longer. Breakdown: two tiny shores, each with a lighthouse beam turning to look for the other.
Drop: out of black the bridge finally lands. Later scenes send convoys both ways, bring the shores almost
together with a rift between, and from the second drop two bridges at once make a loop that never closes for long.
"""
import numpy as np
from itertools import permutations
from cube_dance.songkit import Hero, Score, turned, cone, inside, slab, skin

API = 1
SONG = {"title": "Estranged - Bredren Remix", "artist": "Rockwell/LaMeduza/Bredren", "bpm": 174, "seconds": 289}
SWATCHES = {"jade": "#00d890", "coral": "#ff3048", "plank": "#ffc060", "snap": "#fff4e0", "sea": "#1428b4"}
HOMES = (4, 1, 5, 0)  # the near island's corner. The far one is always right across the cube


def setup(cube):
    ways, shores = [], []
    for home in HOMES:
        shores.append([np.abs(cube.xyz - cube.corner_xyz[c]).sum(axis=1).astype(np.float32) / 2.6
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
    return {"hero": Hero("bass", 45, 260), "score": Score(), "ways": ways, "shores": shores,
            "home": 0, "clock": 0.0, "way": 0, "lap": 0, "cargo": [], "side": 0, "size": 0.3,
            "ring": [9.0, 9.0], "hit": [0.0, 0.0], "turn": 0.0, "calm": 0.0, "heard": 0.0}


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


def render(f, rgb):
    st, c = f.state, f.colour
    h, dt = st["hero"], f.dt
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["cargo"].clear()
        st.update(clock=0.0, lap=0, calm=0.0, heard=0.0)
    alive = min(1.0, 8 * f.energy)

    # --- the clock: runs in beats and leans towards the beat that's heard
    st["clock"] += beats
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
    scene = (s.scene + max(0, s.drops - 1)) % 4 if raging else -1
    act = min(3, int(st["heard"] // 32))
    shores = st["shores"][st["home"]]
    ways = st["ways"][st["home"]]

    # --- how far apart they are
    if scene == 2:
        goal = 1.42 - 0.75 * (q / 8) ** 2        # almost touching, and dragged away again
    elif raging:
        goal = 0.80 - 0.42 * min(1.0, q / 6.5)
    else:
        goal = 0.42 * (1 - calm) + 0.20 * calm
    st["size"] += (goal - st["size"]) * (1 - np.exp(-beats / 0.35))

    # --- the islands. The kick lands on one and the snare on the other
    for i, struck in enumerate((ear.beat or ear.kick, ear.snap)):
        st["hit"][i] = 1.0 if struck else st["hit"][i] * np.exp(-beats / 0.5)
        st["ring"][i] = 0.0 if struck and st["ring"][i] > 0.4 else st["ring"][i] + beats
        if i == 1 and not raging and not s.drops and act < 1:
            continue                             # it doesn't know there's anyone else yet
        d, hit = shores[i], st["hit"][i] * (1 - calm)
        size = st["size"] + 0.07 * hit
        land = d < size
        lines = (d * 9 - 0.25 * st["clock"]) % 1.0 < 0.42      # contours, creeping out to the coast
        coast = np.abs(d - size) < 0.045
        swell = np.abs(d - st["ring"][i] * 1.1) < 0.06         # a ripple through the land from each hit
        glow = land * (lines * (0.30 + 0.35 * hit) + swell * 0.6 * (1 - calm)) + coast * (0.7 + 0.3 * hit)
        rgb += (glow * alive)[:, None] * c[("jade", "coral")[i]]

    # --- alone: two lighthouses looking for each other over black water
    if calm > 0.03:
        st["turn"] += beats / 16
        for i in (0, 1):
            corner = f.cube.corner_xyz[HOMES[st["home"]] ^ (7 * i)]
            swing = 6.283 * st["turn"] * (1 - 2 * i) + 1.6 * i
            p = turned(f.cube.xyz, swing, 1.571 + 0.5 * np.sin(swing * 0.5), 0, corner * 0.8)
            beam = inside(cone(p, 0.34), 0.02) * (0.6 + 0.4 * h.level)
            rgb += (beam * calm * alive * 0.9)[:, None] * c[("jade", "coral")[i]]
        t = st["clock"] * 0.10
        water = turned(f.cube.xyz, t, 0.28 * np.sin(t * 1.7), 0, (0, -0.55 + 0.25 * np.sin(t), 0))
        rgb += (skin(slab(water, 0.05), 0.06) * calm * alive * 0.55)[:, None] * c["sea"]

    # --- the rift: one sheet of cold light standing in the gap when the shores nearly meet
    if scene == 2:
        gap = np.abs(shores[0] - shores[1])
        rgb += ((gap < 0.05 + 0.10 * ear.crack) * 0.9)[:, None] * c["sea"]
    rgb *= s.light

    # --- the bridge, and the bass that crosses it
    u = ways[st["way"]]
    routes = [u]
    if raging:
        if scene == 3 or s.drops >= 2 and scene == 1:
            routes.append(ways[5 - st["way"]])  # the other way round: together they're a loop
        life = q
        if scene == 1:                           # the convoy: this one holds for the whole lap
            life = 1.5 + 0.2 * q if q > 1 else q
        for r, path in enumerate(routes):
            deck, hot = bridge(path, life, h.level)
            rgb += (deck * (0.35 + 0.50 * h.level) * alive)[:, None] * c["plank"]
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
    np.clip(rgb, 0, 1, out=rgb)
