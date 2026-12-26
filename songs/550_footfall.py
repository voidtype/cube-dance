"""Paving stones that light under a dancer who isn't there. Each step of the bass line lands on one warm white
stone at the front, held while the foot is on it, then amber, then gone; the same foot falls on the far kerb and
overhead. The kick stamps the kerb, the snare snaps a blue street lamp on one front post and then the other.
Phrases change the walk: a stroll, a lap of the front square, a long backwards slide. In the chorus the whole
pavement comes on in swapping amber squares while the steps climb both front posts, spin round the cube and
freeze on tiptoe in a top corner. Later choruses climb down again and add a rose-coloured partner.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Billie Jean", "artist": "Michael Jackson", "bpm": 117.13, "seconds": 293}
SWATCHES = {"step": "#fff0d2", "amber": "#ff8a1e", "dusk": "#2440c8", "rose": "#ff3f74"}
N = 6  # stones along an edge


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    cell = np.clip(((p + 1) / 2 * N).astype(int), 0, N - 1)  # which stone, along each axis
    size = np.abs(p)
    along = size.argmin(axis=1)
    spot = (np.take_along_axis(p, along[:, None], 1)[:, 0] + 1) / 2 * N
    joint = np.clip((0.5 - np.abs(spot % 1 - 0.5) - 0.07) * 25, 0, 1)
    joint = np.where(g.corner, 1.0, joint)  # a corner is one whole stone
    # A number for each stone: its place on a 6 x 6 x 6 grid
    stone = cell[:, 0] * N * N + cell[:, 1] * N + cell[:, 2]
    at = lambda x, y, z: x * N * N + y * N + z
    e = N - 1
    street = [(x, 0) for x in range(N)]
    lap = street + [(e, y) for y in range(1, N)] + [(x, e) for x in range(e - 1, -1, -1)] + [(0, y) for y in range(e - 1, 0, -1)]
    ring = [(x, e) for x in range(N)] + [(e, z) for z in range(e - 1, -1, -1)] + [(x, 0) for x in range(e - 1, -1, -1)] + [(0, z) for z in range(1, e)]
    walks = {
        # each step is a list of stones: the foot first, then its echoes
        "stroll": [[at(x, 0, e), at(x, 0, 0), at(e - x, e, e), at(e - x, e, 0)] for x, _ in street + street[-2:0:-1]],
        "lap": [[at(x, y, e), at(e - x, e - y, e), at(x, y, 0), at(e - x, e - y, 0)] for x, y in lap],
        "climb": [[at(0, y, e), at(e, y, e), at(0, y, 0), at(e, y, 0)] for y in range(N)],
        "spin": [[at(x, y, z) for y in (0, e)] + [at(e - x, y, e - z) for y in (0, e)] for x, z in ring],
    }
    parity = cell.sum(axis=1) % 2
    return {"hero": Hero("bass", 45, 240), "score": Score(), "at": g, "stone": stone, "joint": joint.astype(np.float32),
            "walks": walks, "parity": parity.astype(np.float32), "heat": np.zeros(N**3, np.float32),
            "pink": np.zeros(N**3, np.float32), "place": 0, "gap": 9.0, "foot": [], "swap": 0, "tile": 0.0, "side": 0,
            "lamp": np.zeros(2, np.float32), "tiptoe": 0.0, "count": 0,
            "posts": [(g.post & (g.z > 0) & (g.x < 0)).astype(np.float32), (g.post & (g.z > 0) & (g.x > 0)).astype(np.float32)],
            "kerb": ((g.up < 0.12) & (g.z > 0.7)).astype(np.float32),
            "corners": [((g.near == k) & g.corner).astype(np.float32) for k in (3, 7)],
            "near": (0.6 + 0.4 * np.clip(2 * g.z + 0.6, 0, 1)).astype(np.float32)}


def render(f, rgb):
    st, c, g, h = f.state, f.colour, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["heat"][:], st["pink"][:], st["foot"] = 0, 0, []
    alive = min(1.0, 4 * f.energy)
    dance = float(np.clip((s.storm - 0.6) / 0.3, 0, 1))
    pinch = float(np.clip(s.togo / 6, 0.12, 1)) if s.togo < 6 else 1.0
    if s.drop:
        st["count"] = st["place"] = 0
    if ear.beat:
        st["count"] += 1
        st["swap"] ^= 1
    bar = st["count"] % 16

    # What the feet are doing
    act = st["count"] // 32 % 3
    slide = False
    if dance > 0.4:
        walk = "climb" if bar < 6 else "spin" if bar < 13 else "tiptoe"
    else:
        walk, slide = (("stroll", False), ("lap", False), ("stroll", True))[act]
    st["gap"] += beats
    quick = 0.22 if walk == "spin" else 0.42
    stepping = h.note or ear.beat or walk == "spin" and s.drive > 0.4
    if stepping and st["gap"] > quick and walk != "tiptoe":
        st["gap"] = 0.0
        down = walk == "climb" and s.drops % 2 == 0 and s.drops > 0
        st["place"] += -1 if slide or down or f.reverse else 1
        path = st["walks"][walk]
        st["foot"] = path[st["place"] % len(path)]
        st["heat"][st["foot"]] = 1.0
        if s.drops >= 2 and dance > 0.4:  # the partner is half a dance away
            st["pink"][path[(st["place"] + len(path) // 2) % len(path)]] = 1.0
    linger = (2.6 if slide else 1.5) * (0.35 + 0.65 * pinch) * (1 - 0.6 * dance)  # clean squares in the chorus
    st["heat"] *= np.exp(-beats / linger)
    st["pink"] *= np.exp(-beats / 1.2)
    if st["foot"] and h.on and walk != "tiptoe":
        st["heat"][st["foot"]] = np.maximum(st["heat"][st["foot"]], 0.85)

    # The pavement of the chorus, two sets of squares taking turns
    st["tile"] += (st["swap"] - st["tile"]) * (1 - np.exp(-beats / 0.08))
    squares = st["parity"] * st["tile"] + (1 - st["parity"]) * (1 - st["tile"])
    still = 0.55 if walk == "tiptoe" else 1.0
    floor = squares * dance * (0.50 + 0.25 * ear.thump) * still * pinch
    rgb += c["amber"] * (floor * st["near"] * alive)[:, None]

    # The kick stamps the kerb, the snare snaps a lamp on
    if ear.snap:
        st["side"] ^= 1
        st["lamp"][st["side"]] = 1.0
    st["lamp"] *= np.exp(-beats / 0.45)
    rest = 1 - 0.55 * dance
    rgb += c["amber"] * (st["kerb"] * ear.thump * (0.35 + 0.5 * s.drive) * rest * alive * pinch)[:, None]
    for k in (0, 1):
        rgb += c["dusk"] * (st["posts"][k] * st["lamp"][k] * alive * rest * pinch)[:, None]
    rgb *= st["joint"][:, None]

    # The steps themselves, white under the foot and amber as they cool
    heat = st["heat"][st["stone"]] * st["joint"]
    hot = np.clip(heat * 2.2 - 1.0, 0, 1)
    body = np.clip(heat * 1.3 - 0.06, 0, 1)
    paint = c["amber"] * (0.75 * body * (1 - hot))[:, None] + c["step"] * (1.1 * hot)[:, None]
    rgb *= (1 - 0.85 * np.clip(heat * 1.6, 0, 1))[:, None]
    rgb += paint * (st["near"] * alive * (0.45 + 0.55 * pinch) * s.hero_light)[:, None]
    if s.drops >= 2:
        partner = st["pink"][st["stone"]] * st["joint"]
        rgb *= (1 - 0.9 * partner)[:, None]
        rgb += c["rose"] * (partner * st["near"] * alive * 1.1)[:, None]

    # Frozen on tiptoe: one white corner up high, the other one for the next time
    goal = 1.0 if walk == "tiptoe" else 0.0
    st["tiptoe"] += (goal - st["tiptoe"]) * (1 - np.exp(-beats / (0.05 if goal else 0.4)))
    if st["tiptoe"] > 0.01:
        rgb += c["step"] * (st["corners"][st["count"] // 16 % 2] * st["tiptoe"] * alive * 1.2)[:, None]
    rgb *= s.light
