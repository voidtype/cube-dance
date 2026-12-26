"""A muggy night and one mosquito. A hard red dot whines round the front square in mad little loops,
stops dead, and starts again with the bass. On every snare a pale mesh swatter slaps the side it was on a
moment ago and leaves a black hole in the hot green haze, while the dot is already somewhere else.
At the drop the swatter connects: a red splat runs out round the front, and there were fifty of them.
The swarm feeds in clumps, then goes round in a column, then boils up the front posts, and the swatter
keeps tearing holes in it. Kicks are fat sodium lamps in the corners, two by two."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "32. Bensley - Vex", "artist": "", "bpm": 174.0, "seconds": 235}
SWATCHES = {"blood": "#ff0a12", "haze": "#1f7a3a", "bruise": "#3b1470", "lamp": "#ff7a12", "mesh": "#c9ffd8"}
CELLS = 48          # places along each edge
SEATS = 46          # mosquitoes


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    # Three loops of four edges: the front square, the back square, and the four rails between them.
    v = np.zeros(cube.n, np.float32)
    x, y, z = (np.clip((q + 1) / 2, 0, 0.999) for q in p.T)
    for first, near, edges in ((0, g.z > 0, (0, 10, 2, 1)), (4, g.z <= 0, (4, 5, 9, 8))):
        axis = np.abs(p).argmin(axis=1)
        post, flat = near & (axis == 1), near & (axis == 0)
        for on, u in ((post & (g.x > 0), y), (flat & (g.y > 0), 1.999 - x), (post & (g.x <= 0), 2.999 - y),
                      (flat & (g.y <= 0), 3 + x)):
            v[on] = first + u[on]
    rail = np.abs(p).argmin(axis=1) == 2
    v[rail] = 8 + (2 * (g.y[rail] > 0) + (g.x[rail] > 0)) + z[rail]
    rng = cube.rng
    ring = np.array([0] * 24 + [4] * 8 + [8] * 14)
    lamps = []
    for k in range(8):
        glow = np.clip((0.44 - g.gaps[:, k]) * 14, 0, 1).astype(np.float32)
        lamps.append((np.flatnonzero(glow), glow[glow > 0][:, None]))
    return {"hero": Hero("bass", 60, 300), "score": Score(), "at": g, "v": v, "cell": (v * CELLS).astype(int),
            "ring": ring, "home": rng.random(SEATS) * 4, "pace": rng.choice([-1, 1], SEATS) * (0.10 + 0.22 * rng.random(SEATS)),
            "mad": 0.10 + 0.22 * rng.random(SEATS), "turn": rng.random(SEATS) * 6.28, "whirr": 1.3 + 2.2 * rng.random(SEATS),
            "lamps": lamps, "front": np.where(g.z > 0.7, 1.0, 0.55).astype(np.float32),
            "swat": np.where(g.z > 0.7, 1.0, np.where(g.z < -0.7, 0.45, 0.0)).astype(np.float32), "ends": np.abs(g.z) > 0.7,
            "wave": [w.astype(np.float32) for w in (2.3 * g.x + 1.7 * g.y, 2.9 * g.y - 1.9 * g.z, 2.1 * g.z + 2.6 * g.x)],
            "u": 0.4, "goal": 0.4, "buzz": 0.0, "clock": 0.0, "surge": 0.0, "trail": [], "slaps": [], "was": [],
            "kick": 9.0, "pair": 0, "splat": 99.0, "hit": 0.4, "feast": 0.0, "fog": 0.0}


def spots(table, at, ring, size, much):
    """Put soft dots into the table of places, wrapping round each loop."""
    off = np.arange(-10, 11)
    c = at * CELLS
    near = np.floor(c).astype(int)[:, None] + off
    glow = np.clip(1.6 - 1.6 * np.abs(near + 0.5 - c[:, None]) / (size * CELLS), 0, 1) * much
    np.maximum.at(table, (near % (4 * CELLS) + ring[:, None] * CELLS).ravel(), glow.ravel())


def render(f, rgb):
    q, c = f.state, f.colour
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        q["trail"].clear(), q["slaps"].clear(), q["was"].clear()
        q.update(splat=99.0, feast=0.0, kick=9.0)
    alive = min(1.0, 3 * f.energy)
    busy = s.drive
    if s.drop:
        q["splat"], q["hit"] = 0.0, q["u"]
    q["splat"] += b
    want = float(np.clip((s.storm - 0.58) / 0.25, 0, 1))
    q["feast"] += (want - q["feast"]) * (1 - np.exp(-f.dt / (0.05 if want > q["feast"] else 0.6)))
    feast = q["feast"]
    scene = s.scene % 3 if s.drops % 2 else (s.scene + 1) % 3

    # --- the mosquito: flies while the bass is heard, sits still when it isn't
    q["buzz"] += (h.on - q["buzz"]) * (1 - np.exp(-f.dt / 0.07))
    q["clock"] += b * (0.12 + q["buzz"])
    if h.note:
        q["goal"] += (0.55 + 0.7 * h.pitch) * (1 if int(q["clock"] * 3) % 3 else -1)
        q["surge"] = 1.0
    q["surge"] *= np.exp(-b / 0.5)
    q["u"] += (q["goal"] - q["u"]) * (1 - np.exp(-b / 0.35))
    fly = q["u"] + 0.17 * np.sin(5.1 * q["clock"]) + 0.08 * np.sin(11.7 * q["clock"])
    q["trail"] = [[u, age + b] for u, age in q["trail"] if age < 0.7][-24:] + [[fly, 0.0]]
    q["was"] = [[u, age + b] for u, age in q["was"] if age < 0.8] + [[fly, 0.0]]

    # --- the swatter, always half a beat late
    q["slaps"] = [[k, age + b] for k, age in q["slaps"] if age < 1.6]
    if ear.snap and alive > 0.3 and (not q["slaps"] or q["slaps"][-1][1] > 0.55):
        q["slaps"].append([int(q["was"][0][0] % 4), 0.0])
        q["goal"] += 1.6 if len(q["was"]) % 2 else -1.6      # missed again
    flash = np.zeros(4 * CELLS, np.float32)
    hole = np.ones(4 * CELLS, np.float32)
    here = (np.arange(4 * CELLS) + 0.5) / CELLS
    weave = np.where(np.arange(4 * CELLS) % 6 < 4, 1.0, 0.12)
    for k, age in q["slaps"]:
        gap = np.abs((here - k - 0.5 + 2) % 4 - 2)
        # In the feast it's a wider swatter
        head = gap < 0.56 + 0.22 * feast
        flash = np.maximum(flash, (head * weave * np.exp(-age / 0.26)).astype(np.float32))
        hole = np.minimum(hole, np.where(head, np.float32(np.clip((age - 0.75) / 0.8, 0, 1)), np.float32(1)))
    face = np.tile(flash, 3)[q["cell"]]
    gone = np.tile(hole, 3)[q["cell"]]
    face = face * q["swat"]
    gone = np.where(q["ends"], gone, np.float32(1))

    # --- the haze: slow hot lumps of air, heaved about by the low end
    q["fog"] += b * (0.10 + 0.10 * ear.rumble)
    one, two, three = q["wave"]
    air = np.sin(one + np.float32(q["fog"])) + np.sin(two - np.float32(1.3 * q["fog"])) + np.sin(three + np.float32(0.7 * q["fog"]))
    lump = np.clip(air * 0.9 - 0.25, 0, 1) * q["front"]
    haze = lump * gone * alive * (0.24 + 0.20 * ear.rumble * busy) * (1 - 0.72 * feast)
    rgb += c["haze"] * (haze * 1.5)[:, None]
    rgb += c["bruise"] * (np.clip(-air * 0.8 - 0.5, 0, 1) * gone * q["front"] * alive * (0.34 - 0.12 * feast))[:, None]

    # --- kicks: sodium lamps in the corners, two front ones across from each other and two behind
    q["kick"] += b
    if ear.kick:
        q["kick"], q["pair"] = 0.0, q["pair"] + 1
    lamp = np.exp(-q["kick"] / 0.42) * alive * (0.35 + 0.65 * busy)
    if lamp > 0.02:
        for k in ((1, 7, 2, 4), (3, 5, 0, 6))[q["pair"] % 2]:
            idx, glow = q["lamps"][k]
            rgb[idx] += c["lamp"] * (glow * np.float32(lamp * (0.95 if k & 1 else 0.45)))

    # --- fifty of them
    if feast > 0.02:
        pull = 1 + 3.0 * q["surge"]
        q["home"] += b * q["pace"] * pull
        q["turn"] += b * q["whirr"] * (0.7 + q["surge"])
        loops = q["mad"] * (np.sin(q["turn"]) + 0.5 * np.sin(2.7 * q["turn"] + 1))
        if scene == 0:      # feeding: they gather in four clumps that wander, and burst on each bass note
            clump = np.floor(q["home"] % 4) + 0.5 + 0.05 * s.since
            at = clump + ((q["home"] % 1) - 0.5) * (0.75 + 0.45 * q["surge"]) + loops * (0.5 + q["surge"])
        elif scene == 1:    # a column: two long lines going round opposite ways
            line = np.arange(SEATS) / SEATS * 3.6
            way = np.where(np.arange(SEATS) % 2, 1, -1)
            at = way * (line + 0.55 * s.since + 0.35 * q["surge"]) + 0.3 * loops
        else:               # boiling up both front posts and falling along the top
            climb = (np.abs(q["home"] * 1.0) + 0.55 * s.since * (0.8 + np.abs(q["pace"]))) % 2.0
            at = np.where(np.arange(SEATS) % 2, climb - 0.5, 3.5 - climb) + 0.35 * loops
        table = np.zeros(12 * CELLS, np.float32)
        spots(table, at, q["ring"], 0.040 + 0.028 * q["surge"] + 0.022 * ear.thump, 1.0)
        swarm = table[q["cell"]]
        rgb += c["blood"] * (swarm * gone * feast * q["front"] * (0.75 + 0.45 * q["surge"]))[:, None]
        # The splat: thrown out both ways from where it was hit, with ragged fingers
        if q["splat"] < 6:
            gap = np.abs((q["v"] - q["hit"] + 2) % 4 - 2)
            reach = 2.3 * (1 - np.exp(-q["splat"] / 0.5)) * (0.55 + 0.6 * g.lane)
            wet = (gap < reach) * np.where(g.z > 0.7, 1.0, 0.35 * (g.lane > 0.5))
            rgb += c["blood"] * (wet * np.exp(-q["splat"] / 1.7) * 0.95)[:, None]

    # --- the slap itself is on top of the night
    slap = face * alive * (0.45 + 0.4 * busy)
    rgb *= (1 - 0.8 * np.minimum(1, face))[:, None]
    rgb += c["mesh"] * slap[:, None]
    rgb *= s.light

    # --- and the one it's after, always there
    table = np.zeros(12 * CELLS, np.float32)
    old = np.array(q["trail"])
    spots(table, old[:, 0], np.zeros(len(old), int), 0.05, 0.55 * np.exp(-old[:, 1:] / 0.25))
    red = table[q["cell"]]
    table[:] = 0
    size = 0.085 + 0.05 * q["surge"] + 0.012 * np.sin(6.28 * q["clock"])
    spots(table, np.array([fly]), np.zeros(1, int), size, 1.0)
    dot = table[q["cell"]]
    near = np.maximum(red, dot)
    rgb *= (1 - 0.85 * near * (1 - 0.6 * feast))[:, None]
    alone = (1 - 0.5 * feast) * alive * s.hero_light
    rgb += c["blood"] * (near * 1.3 * alone)[:, None]
    rgb += c["mesh"] * (np.clip(dot * 2 - 1.3, 0, 1) * 0.35 * alone)[:, None]
