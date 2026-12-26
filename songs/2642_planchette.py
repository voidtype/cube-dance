"""A planchette nobody admits to pushing. The whole frame is a spirit board with bone-white letters round every edge, each cut
differently. A slab of warm wood with one poison-green eye noses round the front from letter to letter, going high or low with the
riff; it stops, thinks, slides on, and what it has touched stays lit. On the beat the board gets knocked from
underneath and the letters jump, amber for kicks and violet for snares. At the drop it leaves the table: it skids round the front and a second one
runs round the roof, each chased by four frightened fingertips and leaving burning green words behind."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ghosts n Stuff - Sub Focus Remix", "artist": "deadmau5, Rob Swire", "bpm": 174.0, "seconds": 266}
SWATCHES = {"bone": "#ffeccb", "wood": "#ff7a1c", "walnut": "#a03c06", "poison": "#2cff3a", "finger": "#ff4f78", "ghost": "#7a3cff"}
PER = 7                     # letters on an edge
FRONT, ROOF = (1, 5, 7, 3), (3, 7, 6, 2)


def _ring(cube, ring):
    """Place round a ring of four edges, 0 to 4, and which lights are on it."""
    c, far, along = cube.corner_xyz, [], []
    for k in range(4):
        a, b = c[ring[k]], c[ring[(k + 1) % 4]]
        t = np.clip((cube.xyz - a) @ (b - a) / 2.6 ** 2, 0, 1)
        far.append(np.linalg.norm(cube.xyz - a - t[:, None] * (b - a), axis=1)); along.append(k + t)
    best = np.argmin(far, axis=0), np.arange(cube.n)
    return (np.array(along)[best] % 4).astype(np.float32), np.array(far)[best] < 0.46


def setup(cube):
    c = cube.corner_xyz
    edges = [(a, a | bit) for a in range(8) for bit in (1, 2, 4) if not a & bit]
    far, along = [], []
    for a, b in edges:
        t = np.clip((cube.xyz - c[a]) @ (c[b] - c[a]) / 2.6 ** 2, 0, 1)
        far.append(np.linalg.norm(cube.xyz - c[a] - t[:, None] * (c[b] - c[a]), axis=1)); along.append(t)
    edge = np.argmin(far, axis=0)
    t = np.array(along)[edge, np.arange(cube.n)] * PER
    k = np.minimum(t.astype(int), PER - 1)
    letter = edge * PER + k
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    # each letter is cut from its own choice of strips and its own top and tail
    cut = cube.rng.random((len(cube.runs), PER))[run, k]
    tall = 0.24 + 0.14 * cube.rng.random(len(edges) * PER)[letter]
    ink = (np.abs(t - k - 0.5) < tall) & (cut > 0.22)
    mid = np.array([c[a] + (c[b] - c[a]) * (j + 0.5) / PER for a, b in edges for j in range(PER)])
    front, on_front = _ring(cube, FRONT)
    roof, on_roof = _ring(cube, ROOF)
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "at": Place(cube), "letter": letter, "ink": ink.astype(np.float32),
            "mid": mid, "odd": (np.arange(len(mid)) + np.arange(len(mid)) // PER) % 2 == 0,
            "heat": np.zeros(len(mid)), "rings": ((front, on_front), (roof, on_roof)), "ringed": c[list(FRONT)], "roofed": c[list(ROOF)],
            "q": 0.5, "to": 0.5, "from": 0.5, "go": 9.0, "rest": 0.0, "way": 1, "r": 2.0, "knock": 0.0, "rap": 0.0, "steps": 0,
            "eye": 0.0, "tail": [0.5] * 4, "tail2": [2.0] * 4}


def _where(corners, q):
    k = int(q % 4)
    return corners[k] + (corners[(k + 1) % 4] - corners[k]) * (q % 1)


def _slab(rgb, ring, q, size, eye, tips, f, bright):
    """The planchette, its eye, and any fingertips behind it."""
    along, on = ring
    gap = np.abs((along - q + 2) % 4 - 2)
    for k, tip in enumerate(tips):
        near = np.abs((along - tip + 2) % 4 - 2) < 0.055
        rgb[near & on] = f.colour["finger"] * bright
    body = on & (gap < size)
    rgb[body] = f.colour["wood"] * 0.85 * bright
    rgb[on & (gap < size) & (gap > size - 0.03)] = f.colour["bone"] * bright
    rgb[on & (gap < size * (0.32 + 0.35 * eye))] = (f.colour["poison"] * (1 - 0.5 * eye) + 0.5 * eye) * bright


def render(f, rgb):
    st, h, col = f.state, f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["heat"][:] = 0; st["go"] = 9.0; st["knock"] = st["rap"] = 0.0
    loud = s.drive > 0.45
    flying = loud and s.since < 900 and s.storm > 0.4
    hold = float(np.clip(s.togo / 10, 0.1, 1))
    if s.drop:
        st["heat"][:] = 1.0                             # every letter at once, then it's off
    st["steps"] += ear.beat

    # where the planchette goes
    st["rest"] += beats
    st["eye"] = 1.0 if h.note else st["eye"] * np.exp(-beats / 0.5)
    if flying:
        if s.drop or ear.beat and st["steps"] % 16 == 0:
            st["way"] = -st["way"]                      # skids, and goes back the other way
        st["q"] = (st["q"] + st["way"] * (0.26 + 0.34 * h.level) * beats) % 4
        st["go"] = 9.0
    else:
        wait = 0.9 if loud else 2.0
        if st["go"] > 1 and (h.note and st["rest"] > wait or st["rest"] > 3 * wait):
            # high notes up the board, low notes down it, never the letter it's on
            up = float(np.clip(h.pitch, 0, 1)) * 2 - 1
            spots = np.arange(4 * PER) / PER + 0.5 / PER
            level = np.interp(spots, [0, 1, 2, 3, 4], [-1, -1, 1, 1, -1])
            hop = np.abs((spots - st["q"] + 2) % 4 - 2)
            cost = np.abs(level - up) + 9 * (hop < 0.25) + 0.5 * np.abs(hop - 0.8) + 0.8 * f.cube.rng.random(len(spots))
            st["from"], st["go"], st["rest"] = st["q"], 0.0, 0.0
            st["to"] = st["q"] + (spots[int(cost.argmin())] - st["q"] + 2) % 4 - 2
        if st["go"] < 1:
            st["go"] = min(1.0, st["go"] + beats / (0.7 if loud else 1.8))
            e = st["go"] ** 2 * (3 - 2 * st["go"])
            st["q"] = (st["from"] + (st["to"] - st["from"]) * e) % 4
            if st["go"] >= 1:
                st["go"] = 9.0
    st["r"] = (st["r"] - st["way"] * (0.26 + 0.34 * h.level) * beats) % 4

    # letters it has touched stay lit
    st["heat"] *= np.exp(-beats / (1.6 if flying else 9.0 if loud else 16.0))
    reach = 0.45 if flying else 0.3
    here = np.linalg.norm(st["mid"] - _where(st["ringed"], st["q"]), axis=1) < reach
    if flying:
        here |= np.linalg.norm(st["mid"] - _where(st["roofed"], st["r"]), axis=1) < reach
    if flying or st["go"] > 1:                          # only where it stops, unless it's running wild
        st["heat"][here] = 1.0
    heat = np.where(st["heat"] > 0.12, 0.2 + 0.6 * st["heat"], 0.0)
    words = heat[:, None] * (col["poison"] if flying else col["bone"])

    # knocks from under the table
    st["knock"] = 1.0 if ear.kick else st["knock"] * np.exp(-beats / 0.45)
    st["rap"] = 1.0 if ear.snap else st["rap"] * np.exp(-beats / 0.45)
    power = (1.0 if loud else 0.4) * hold
    low, scene = st["mid"][:, 1], s.scene % 4
    if scene == 0:                                      # odd ones, then even ones
        kick, snare = st["odd"], ~st["odd"]
    elif scene == 1:                                    # floor and roof, then posts
        kick, snare = np.abs(low) > 1.2, np.abs(low) < 1.2
    elif scene == 2:                                    # from the middle of each edge out
        pos = np.abs(np.arange(len(low)) % PER - 3)
        kick, snare = pos < 2, pos > 1
    else:                                               # left hand, right hand
        kick, snare = st["mid"][:, 0] < 0, st["mid"][:, 0] > 0
    words += (kick * (st["knock"] > 0.4) * st["knock"] * power)[:, None] * col["wood"]
    words += (snare * (st["rap"] > 0.4) * st["rap"] * power)[:, None] * col["ghost"]
    if not loud:                                        # the table itself, barely lit
        words += (0.32 * (low < -1.2) + 0.2 * (np.abs(low) < 1.2) * (st["mid"][:, 2] > 1))[:, None] * col["walnut"]
    near = np.linalg.norm(st["mid"] - _where(st["ringed"], st["q"]), axis=1) < 1.05
    words[near] *= 0.12                                 # the board goes dark round it
    rgb += (words[st["letter"]] * st["ink"][:, None])
    rgb *= s.light

    # the planchette on top
    size = 0.27 + 0.05 * st["knock"] * loud
    q, w = st["q"], st["way"]
    ease = 1 - np.exp(-beats / 0.35)
    for name, lead, way in (("tail", q, w), ("tail2", st["r"], -w)):
        for k in range(4):
            goal = lead - way * (0.42 + 0.17 * k)
            st[name][k] = (st[name][k] + ((goal - st[name][k] + 2) % 4 - 2) * (1.0 if s.drop else ease)) % 4
    _slab(rgb, st["rings"][0], q, size, st["eye"], st["tail"] if flying else (), f, s.hero_light)
    if flying:
        _slab(rgb, st["rings"][1], st["r"], size, st["eye"], st["tail2"], f, s.hero_light)
