"""A game of Go played on the cube. Sixty-eight points are marked along the frame. White stones are solid
bars of bone, black stones are gaps of real darkness held between two jade brackets. On each beat they click
down beside each other, most of them on the front. The voice sets down its own stones there, the brightest of all.
The kick swells the white stones, the snare snaps the jade ones shut, and the bass runs along the empty lines.
Every few bars a surrounded group on the front is captured: it's lifted off the board, and the points it leaves
flare vermilion. A drop captures every black stone at once and the board burns where they stood. The second drop
turns the game round: white is taken, and the voice's own stones turn jade.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Go", "artist": "The Chemical Brothers", "bpm": 120, "seconds": 260}
SWATCHES = {"bone": "#ffe9c4", "jade": "#00c878", "vermilion": "#ff2a08", "board": "#5a2c08"}
WHITE, BLACK = 1, 2


def setup(cube):
    c = np.asarray(cube.corner_xyz)
    side = float(c.max())
    points = [p for p in c]
    for a in range(8):
        for bit in (4, 2, 1):
            if not a & bit:
                points += [c[a] + (c[a | bit] - c[a]) * k / 6 for k in range(1, 6)]
    points = np.array(points, np.float32)
    # Measure along each edge, so all of its strips carry the same stone. The corner pieces stay round.
    flat = np.array(cube.xyz, np.float32)
    along = np.abs(flat).argmin(axis=1)
    for a in range(3):
        on = np.asarray(cube.edges) & (along != a)
        flat[on, a] = np.sign(flat[on, a]) * side
    gap = np.linalg.norm(flat[:, None] - points[None], axis=2)
    column = [np.square(flat[:, [0, 2]] - p[[0, 2]]).sum(axis=1) for p in points]
    column = [(i, v[i]) for v in column for i in [np.flatnonzero(v < 0.06)]]
    near = gap.argmin(axis=1)
    apart = np.linalg.norm(points[:, None] - points[None], axis=2)
    n = len(points)
    return {
        "hero": Hero("voice", 300, 1500), "score": Score(),
        "points": points, "near": near, "column": column, "high": flat[:, 1], "gap": gap.min(axis=1).astype(np.float32),
        "size": np.where(np.arange(n) < 8, 0.30, 0.195).astype(np.float32),
        "next": [np.flatnonzero((apart[i] > 0.01) & (apart[i] < 0.46)) for i in range(n)],
        "front": points[:, 2] > 0.95 * side, "side": side,
        "stone": np.zeros(n, int), "age": np.full(n, 99.0), "flare": np.zeros(n), "sung": np.zeros(n),
        "lifts": [], "turn": 0, "count": 0, "snare": 0.0, "kick": 0.0, "flow": 0.0,
    }


def put(m, rng, colour, front, voice=False):
    """Set a stone down on a free point, next to the other side's if there's one."""
    free = (m["stone"] == 0) & (m["front"] == front)
    spots = np.flatnonzero(free)
    down = np.count_nonzero((m["stone"] > 0) & (m["front"] == front))
    if down >= (17 if front else 13):  # the board stays readable: the oldest makes room
        old = np.flatnonzero((m["stone"] > 0) & (m["front"] == front))
        go = old[m["age"][old].argmax()]
        m["stone"][go] = 0
        spots = np.append(spots, go)
    close = [i for i in spots if (m["stone"][m["next"][i]] == 3 - colour).any()]
    i = int(rng.choice(close if close and rng.random() < 0.75 else spots))
    m["stone"][i], m["age"][i], m["flare"][i] = colour, 0.0, 0.0
    m["sung"][i] = 1.0 if voice else 0.0


def capture(m, which, heat=1.0):
    """Lift these stones off. Their points flare."""
    which = np.asarray(which, int)
    if not len(which):
        return
    m["lifts"] = m["lifts"][-3:] + [[0.0, which.copy(), m["stone"][which].copy()]]
    m["stone"][which] = 0
    m["flare"][which] = heat


def render(f, rgb):
    m, c, rng = f.state, f.colour, f.cube.rng
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        m["stone"][:], m["flare"][:], m["count"] = 0, 0, 0
        m["lifts"].clear()
    busy = s.drive > 0.5
    second = s.drops >= 2
    m["age"] += beats
    m["flare"] *= np.exp(-beats / (2.6 if s.storm > 0.6 else 1.8))
    m["sung"] *= np.exp(-beats / 3)
    m["kick"] = 1.0 if ear.kick else m["kick"] * np.exp(-beats / 0.4)
    m["snare"] = 1.0 if ear.snap else m["snare"] * np.exp(-beats / 0.3)
    m["flow"] += beats * (0.5 + 1.2 * ear.rumble)

    # --- the game -------------------------------------------------------------------
    if s.drop:
        lost = WHITE if s.drops % 2 == 0 else BLACK
        capture(m, np.flatnonzero(m["stone"] == lost), 1.0)
        m["flare"][m["front"]] = 1.0      # the whole front of the board gives way
        m["count"] = 0
    elif ear.beat and alive > 0.2:
        m["count"] += 1
        n = m["count"]
        moves = 1 + busy + (s.storm > 0.6)
        for k in range(moves):
            m["turn"] += 1
            colour = WHITE if m["turn"] % 2 else BLACK
            put(m, rng, colour, (n + k) % 3 != 2)
        if busy and n % (4 if s.storm > 0.6 else 8) == 0:
            # one side of the front square, or two in a chorus, is surrounded and taken
            p, side = m["points"], m["side"]
            way = n // 4 % 4
            axis, sign = ((0, -1), (1, 1), (0, 1), (1, -1))[way]
            near = m["front"] & (p[:, axis] * sign > 0.9 * side)
            if s.storm > 0.6:
                near |= m["front"] & (p[:, axis] * sign < -0.9 * side)
            m["flare"][near] = 1.0
            capture(m, np.flatnonzero(near & (m["stone"] > 0)))
    if h.note and h.since == 0 and m["age"][m["front"]].min() > 0.2:
        put(m, rng, BLACK if second and s.storm > 0.6 else WHITE, True, voice=True)

    # --- the board -------------------------------------------------------------------
    # Worked out for each point first, then handed to the lights around it.
    near, gap = m["near"], m["gap"]
    kinds, size = m["stone"], m["size"]
    is_white, is_black, is_free = kinds == WHITE, kinds == BLACK, kinds == 0
    hold = float(0.22 + 0.78 * np.clip((s.togo - 0.5) / 8, 0, 1)) if s.togo < 9 else 1.0
    boost = 0.8 + 0.35 * s.storm
    kick, snare = m["kick"] * s.drive, m["snare"] * s.drive
    click = np.exp(-m["age"] / 0.35)

    def spread(v):
        return v.astype(np.float32)[near]

    x, y, z = m["points"].T / m["side"]
    line = (x + y * 1.3 - z * 0.7 - m["flow"]) * 0.8 % 1.0 < 0.30
    board = spread(is_free * (0.08 + 0.35 * ear.rumble * line * m["front"] * s.drive) * alive * hold)
    # a stone lands small and settles with a click
    grown = size * np.clip(0.35 + m["age"] * 5, 0, 1) * (0.66 + 0.30 * kick + 0.2 * (1 - s.drive))
    bone = (gap < spread(is_white * grown)) * spread((0.38 + 0.8 * click + 0.42 * kick) * boost * hold * alive)
    # black: dark inside, jade each side. The snare closes the brackets inward.
    jade = ((gap > spread(size * (0.56 - 0.36 * snare))) & (gap < spread(is_black * size * 1.05))) * spread(
        (0.50 + 0.7 * click + 0.45 * snare) * boost * alive * (0.4 + 0.6 * hold))

    # --- captures ----------------------------------------------------------------------
    lick = 0.72 + 0.28 * np.sin(45 * gap - float(5 * m["flow"]))
    fire = spread(m["flare"] * (is_free + 0.25 * ~is_free) * (1.15 + 0.3 * m["kick"]) * hold)
    paint = np.stack((c["bone"], c["jade"], c["vermilion"], c["board"]))
    rgb += np.stack((bone, jade, fire * lick, board), axis=1).astype(np.float32) @ paint
    for one in m["lifts"]:
        one[0] += beats
        up = 0.9 * one[0] ** 1.6
        if up > 3:
            continue
        for p, colour in zip(one[1], one[2]):  # only the lights above and below it can meet it
            idx, wide = m["column"][p]
            d = wide + np.square(m["high"][idx] - up - m["points"][p, 1])
            if colour == WHITE:
                rgb[idx] += c["bone"] * ((d < 0.05) * 0.95)[:, None]
            else:
                rgb[idx] += c["jade"] * ((d < 0.06) & (d > 0.012))[:, None]
    m["lifts"] = [one for one in m["lifts"] if one[0] < 2.2]

    # --- the voice's stones stay on top ---------------------------------------------------
    rgb *= spread((1 - 0.35 * h.shine * (m["sung"] < 0.1)) * s.light)[:, None]
    sung = (gap < spread(size)) * spread(m["sung"] * (0.5 + 0.7 * h.level) * alive * s.hero_light * hold)
    for kind, tone in ((is_white, c["bone"]), (is_black, c["jade"])):
        if (kind & (m["sung"] > 0.02)).any():
            rgb += (sung * kind[near])[:, None] * tone
