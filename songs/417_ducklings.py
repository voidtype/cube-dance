"""Ducklings on a towpath. One fat yellow dot waddles along the edges with six small ones in a line behind it,
taking its every turn a step late. When the hook sounds the leader's bill flashes and the answer runs back down
the line, duck by duck. In the breakdown they float on the canal, huddled up and bobbing. At the drop the leader
doubles back through its own line: the six pile into one corner, then scramble after it, overtaking and strung out.
Later in the drop the family swims in formation, each on an edge of its own. By the second drop they've grown up."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "FOLLOW", "artist": "JEV", "bpm": 170.0, "seconds": 160}
SWATCHES = {"yolk": "#ffc800", "down": "#ffe46b", "bill": "#ff5200", "canal": "#1c7dff", "reed": "#4f9a12"}
SIX = 6
# In formation every duckling walks the leader's path in a mirror of its own
MIRRORS = np.array([[-1, 1, -1], [1, -1, 1], [-1, -1, -1], [-1, 1, 1], [1, 1, -1], [-1, -1, 1]], np.float32)


def setup(cube):
    g = Place(cube)
    return {"hero": Hero("voice", 380, 1400), "score": Score(), "at": g, "xyz": np.array(cube.xyz, np.float32),
            "square": np.square(cube.xyz).sum(axis=1).astype(np.float32),
            "path": [0, 1, 5, 4, 0, 1, 5], "first": 0, "lead": 4.0, "duck": 4.0 - 0.36 * np.arange(1, 7),
            "gap": 0.36 * np.arange(1, 7), "pile": 9.0, "turn": 4.0, "form": 0.0, "quacks": [], "splash": [],
            "bob": 0.0, "hop": np.zeros(7), "tall": 0.35 + 0.5 * g.lane, "size": 1.0}


def corner(st, i):
    return st["path"][min(max(int(i) - st["first"], 0), len(st["path"]) - 1)]


def away(st, at):
    """Metres from every light to a point."""
    at = np.asarray(at, np.float32)
    return np.sqrt(np.maximum(st["square"] - 2 * (st["xyz"] @ at) + float(at @ at), 0))


def spot(st, cube, p):
    """Where on the frame a point of the path is."""
    i = int(np.floor(p))
    a, b = cube.corner_xyz[corner(st, i)], cube.corner_xyz[corner(st, i + 1)]
    return a + (b - a) * (p - i)


def render(f, rgb):
    st, c, cube = f.state, f.colour, f.cube
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["quacks"], st["splash"], st["pile"] = [], [], 9.0
    storm = s.storm > 0.6 and s.since < 400
    grown = s.drops >= 2
    before = st.get("scene", 0)
    st["scene"] = scene = s.scene % 3 if storm else -1

    # --- the leader waddles: a push on every beat
    pace = (1.25 if grown else 1.0) if storm else 0.22 + 0.33 * s.drive
    if st["pile"] < 2:
        pace = 2.0
    st["lead"] += beats * pace * (1 + 0.75 * np.cos(2 * np.pi * f.audio.beat))
    path = st["path"]
    turn_back = s.drop or storm and scene == 0 and before != scene
    if turn_back:                              # back the way it came, right through the line
        i = int(np.floor(st["lead"])) - st["first"]
        a = path[max(0, i - 4):i + 1]
        # Turn on the spot: the rest of this edge is walked the other way
        done = st["lead"] % 1.0
        st["path"] = path = path[:i + 2] + a[::-1]
        st["lead"] = st["first"] + i + 2 - done
        st["turn"], st["pile"] = st["first"] + i + 1.0, 0.0
        st["duck"] = np.minimum(st["duck"], st["turn"])
        st["splash"] = [[0.0, spot(st, cube, st["turn"])]]
    while len(path) - 1 + st["first"] < st["lead"] + 3:
        here, was = path[-1], path[-2]
        ways = [here ^ d for d in (4, 1, 2) if here ^ d != was]
        if not storm and s.opened < 24 and s.drops == 0:   # the first walk stays on the ground
            ways = [w for w in ways if not w & 2] or ways
        path.append(int(ways[int(cube.rng.integers(len(ways)))]))
    while len(path) > 24:
        path.pop(0)
        st["first"] += 1

    # --- the six: always a step late
    st["pile"] += beats
    if st["pile"] < 3.5:
        goal, quick = np.full(SIX, st["turn"]), 6.0
    else:
        order = 0.30 + 0.05 * storm
        order = order * (0.62 if s.calm > 4 else 1.0)
        goal = st["lead"] - order * np.arange(1, 7) - 0.12
        if st["pile"] < 14:                    # scrambling: no two at the same speed
            goal = goal - 0.35 * np.sin(1.3 * st["pile"] + 2.4 * np.arange(SIX)) * (14 - st["pile"]) / 10
        quick = 2.0
    st["duck"] = np.maximum(st["duck"], st["first"] + 0.0)
    move = (goal - st["duck"]) * (1 - np.exp(-beats * quick))
    st["duck"] += np.clip(move, -0.02, 4.5 * beats + 0.001)
    st["form"] += ((scene in (1, 2)) - st["form"]) * (1 - np.exp(-beats / 0.25))
    formed = st["form"] > 0.5

    # --- the canal and the reeds, only just there
    calm = 1 - s.drive
    st["bob"] += beats
    reeds = (g.post & (g.up < st["tall"] * (0.45 + 0.12 * np.sin(0.4 * st["bob"] + 9 * g.lane)))) * (1 - 0.75 * storm)
    rgb += (reeds * 0.16 * alive)[:, None] * c["reed"]
    water = (g.up < 0.06) * np.clip(np.sin(11 * g.around * 2 * np.pi / 2 + 0.5 * st["bob"]) * 3 - 1.2, 0, 1)
    rgb += (water * alive * (0.14 + 0.32 * calm))[:, None] * c["canal"]

    lead = spot(st, cube, st["lead"]).astype(np.float32)
    if ear.beat and (s.drive > 0.4 or ear.beats % 2 == 0):
        st["splash"] = st["splash"][-2:] + [[0.0, lead.copy()]]
    for drip in st["splash"]:                  # round ripples, seen where the frame cuts them
        drip[0] += beats
        if drip[0] < 2.6:
            gap = away(st, drip[1])
            ring = np.abs(gap - 0.25 - 0.95 * drip[0]) < (0.13 if storm else 0.05)
            rgb += (ring * (1 - drip[0] / 2.6) * (0.95 if storm else 0.45) * alive)[:, None] * c["canal"]

    # --- the line it walks: long and bold in the drop, damp footprints before
    long = (2.0 if formed else 3.0) if storm else 1.1
    wet, still = np.zeros(g.n, np.float32), np.zeros(g.n, np.float32)
    copies = ([0, 2] if storm else [0]) if not formed else [0, 5, 7, 2] if scene == 2 else [0, 5]
    for leg in range(int(np.floor(st["lead"] - long)), int(np.floor(st["lead"])) + 1):
        a, b = corner(st, leg), corner(st, leg + 1)
        if a == b:
            continue
        for flip in copies:
            idx, along = cube.route(a ^ flip, b ^ flip)
            back = st["lead"] - leg - along
            on = (back > 0) & (back < long)
            step = (back * 10 % 1.0 < 0.45) if not storm else 1.0
            into = still if flip == 2 and not formed else wet     # the canal holds it upside down
            into[idx] = np.maximum(into[idx], on * step * (1 - 0.8 * back / long))
    rgb += (wet * (0.9 if storm else 0.4) * alive)[:, None] * (c["bill"] if storm else c["yolk"])
    rgb += (still * 0.5 * alive)[:, None] * c["canal"]
    rgb *= s.light

    # --- the family
    if h.note:
        st["quacks"] = st["quacks"][-3:] + [0.0]
    st["quacks"] = [q + beats for q in st["quacks"] if q < 3]
    late = np.arange(7) * 0.22                 # the answer comes down the line
    hop = np.zeros(7)
    for q in st["quacks"]:
        hop = np.maximum(hop, np.where(q >= late, np.exp(-(q - late) / 0.35), 0))
    hop[0] = max(hop[0], h.shine * 0.8)
    st["size"] += ((1.6 if grown else 1.0) - st["size"]) * (1 - np.exp(-beats / 2))
    show = alive * s.hero_light
    signs = {5: np.array([-1, 1, -1], np.float32), 7: -np.ones(3, np.float32), 2: np.array([1, -1, 1], np.float32)}
    for k in range(SIX, -1, -1):
        if k == 0:
            at, big = lead, 0.50 + 0.14 * hop[0]
        elif formed:
            at, big = lead * MIRRORS[k - 1], (0.26 + 0.12 * hop[k]) * st["size"]
        else:
            at, big = spot(st, cube, st["duck"][k - 1]).astype(np.float32), (0.17 + 0.09 * hop[k]) * st["size"]
            if st["pile"] < 3.5:               # a heap of ducklings, wriggling
                big = 0.22 + 0.17 * k * min(1.0, st["pile"]) * (0.8 + 0.2 * np.sin(9 * st["pile"] + k))
        gap = away(st, at)
        body = np.clip((big - gap) * 40, 0, 1)
        lit = np.flatnonzero(body)
        tone = c["yolk"] if k == 0 else c["down"] * (0.75 if k % 2 else 1.0)
        tone = tone * (0.75 + 0.35 * hop[k])
        if k == 0:                             # the bill
            bill = np.clip((0.20 + 0.14 * hop[0] - gap[lit]) * 40, 0, 1)[:, None] * hop[0]
            tone = tone * (1 - bill) + c["bill"] * 1.3 * bill
        cover = body[lit][:, None]
        rgb[lit] = rgb[lit] * (1 - cover) + tone * cover * show
