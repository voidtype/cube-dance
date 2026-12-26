"""Mum's doing the hoovering. One square cream headlight shoves back and forth along the bottom rails, a step for each
note of the bass, with its thin red flex running back to a socket on one post. It eats neat rows of lilac crumbs while
kicks from the lads' room upstairs shake more specks down the posts. In the quiet she stops and the headlight only blinks as her foot taps.
On the drop she kicks it into reverse: every crumb blasts out over the walls and the headlight's a square club lamp,
swinging round the room. The time after that there's a second lamp facing the first, and the crumbs go both ways.
While the beat plays the front of the house joins in: each kick is a blue thud out of the two speakers upstairs, each snare
blows a row of crumbs out from under her and up the walls, and the bass whips the red flex up the posts and over the top.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, turned

API = 1
SONG = {"title": "Your Mum Loves Garage", "artist": "KURUPT FM", "bpm": 132.27, "seconds": 223}
SWATCHES = {"cream": "#ffe2a4", "flex": "#ff1420", "crumb": "#a06cff", "upstairs": "#3a4cff"}
ROWS = 13                                             # crumbs to an edge
MANY = 330
WALK = (1, 2, 1, 2, 3, 0)                             # the rails she does, in turn
RING = (0, 1, 5, 4)                                   # the floor's corners in order, the socket's by the first


def setup(cube):
    rng = cube.rng
    p = (cube.xyz / np.abs(cube.xyz).max(axis=0)).astype(np.float32)
    low = np.flatnonzero(p[:, 1] < -0.80)
    x, z = p[low, 0], p[low, 2]
    # How far round the floor each light is, 0 to 4, one for each rail
    round_ = np.select([(np.abs(x) >= np.abs(z)) & (x < 0), (np.abs(z) > np.abs(x)) & (z > 0), (np.abs(x) >= np.abs(z)) & (x > 0)],
                       [(z + 1) / 2, 1 + (x + 1) / 2, 2 + (1 - z) / 2], 3 + (1 - x) / 2) % 4
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    flex = np.zeros(len(low), bool)                   # one strip on each rail
    for a, b in zip(RING, RING[1:] + RING[:1]):
        pixels, _ = cube.route(a, b)
        pixels = pixels[~cube.corners[pixels]]
        far = {k: np.linalg.norm(cube.xyz[pixels[run[pixels] == k]], axis=1).mean() for k in np.unique(run[pixels])}
        flex |= np.isin(low, pixels[run[pixels] == max(far, key=far.get)])   # the outermost, seen from the dancefloor
    post, up = cube.route(0, 2)
    keep = ~cube.corners[post] & (up < 0.52)
    post = post[keep]
    lead = post[run[post] == run[post].min()]
    high = [r for r in cube.runs if not cube.corners[r.start] and p[r, 1].mean() > -0.8]
    pick = rng.integers(0, len(high), MANY)
    posts = [cube.route(a, a ^ 2) for a in (2, 3, 6, 7)]
    # The lads' speakers: how far each light is from the nearer front top corner, in edges
    thud = np.min([np.linalg.norm(p - np.array(q, np.float32), axis=1) for q in ((-1, 1, 1), (1, 1, 1))], axis=0) / 2
    # The blown crumbs: out along the front from its middle, then up the walls and back along the skirting
    ahead, floor = p[:, 2] > 0.74, p[:, 1] < -0.74
    blow = np.where(ahead & floor, np.abs(p[:, 0]), np.where(ahead & (np.abs(p[:, 0]) > 0.74), 2 + p[:, 1], np.where(floor & (np.abs(p[:, 0]) > 0.74), 2 - p[:, 2], 9.0)))
    gust = np.flatnonzero((blow < 3) & (blow * 7 % 1 < 0.55))
    # The whip: strips side by side, so the flex can snake across them
    whip, sideways, along = [], [], []
    for a, b in ((1, 3), (5, 7), (3, 7)):
        pixels, t = cube.route(a, b)
        plain = ~cube.corners[pixels]
        pixels, t = pixels[plain], t[plain]
        strips = np.unique(run[pixels])
        order = sorted(strips, key=lambda r: float(cube.xyz[pixels[run[pixels] == r]].mean(axis=0) @ np.array((1.0, 0.7, -0.6))))
        rank = {r: 2 * i / max(1, len(order) - 1) - 1 for i, r in enumerate(order)}
        whip.append(pixels)
        sideways.append([rank[r] for r in run[pixels]])
        along.append(t if a != 3 else 1 + np.minimum(t, 1 - t))
    return {"thud": thud.astype(np.float32), "gust": gust, "blow": blow[gust].astype(np.float32), "whip": np.concatenate(whip),
            "sideways": np.concatenate(sideways).astype(np.float32), "along": np.concatenate(along).astype(np.float32),
            "boom": 9.0, "puff": 9.0, "bass": 0.0, "clock": 0.0,
            "hero": Hero("bass", 45, 240), "score": Score(), "xyz": cube.xyz.astype(np.float32), "low": low,
            "round": round_.astype(np.float32), "cell": (round_ * ROWS).astype(int) % (4 * ROWS),
            "speck": (round_ * ROWS % 1 < 0.48), "flex": flex, "lead": lead, "rng": rng,
            "socket": post[up[keep] > 0.46], "corner": cube.corner, "posts": posts,
            "start": np.array([high[k].start for k in pick]), "length": np.array([high[k].stop - high[k].start for k in pick]),
            "spot": rng.random(MANY) * 100, "push": np.zeros(MANY), "left": np.ones(4 * ROWS), "falls": [],
            "head": 1.5, "goal": 1.5, "side": 1, "leg": 0, "idle": 0.0, "steps": 0, "tap": 0.0, "bump": 0.0, "blast": 99.0,
            "yaw": 0.0, "aim": 0.0, "lean": 0.7, "tilt": 0.7, "club": 0.0, "from": np.zeros(3, np.float32)}


def spot(u):
    """Where a point on the round of the floor is, in metres."""
    k, part = int(u % 4), u % 1 * 2.6 - 1.3
    return np.array(((-1.3, -1.25, part), (part, -1.25, 1.3), (1.3, -1.25, -part), (-part, -1.25, -1.3))[k], np.float32)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["falls"].clear()
        st["left"][:] = 1
        st["blast"] = 99.0
        st["boom"] = st["puff"] = 9.0
    b = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    song = f.track.phrase if f.track else None
    rave = s.storm > 0.5 or bool(s.drops and song and song.kind == "chorus" and f.energy > 0.4)
    wild = rave and s.scene % 4 != 3                  # in a long one she does go back to the carpet now and then
    still = s.drive < 0.4 and ear.drive < 0.4 and not wild
    low, round_ = st["low"], st["round"]
    st["blast"] += b
    if s.drop:
        st["blast"] = 0.0
        st["from"] = spot(st["head"])
        st["left"][:] = 0
        st["push"][:] = st["rng"].choice((-1, 1), MANY) * st["rng"].uniform(25, 90, MANY)
    st["club"] += (wild - st["club"]) * (1 - np.exp(-b / (0.05 if wild else 1.0)))
    st["bump"] = max(st["bump"] * np.exp(-b / 0.3), float(ear.kick))
    st["tap"] = max(st["tap"] * np.exp(-b / 0.22), float(ear.beat or h.note and still))

    # --- the whole house, as loud as the beat ---
    go = max(s.drive, 0.6) * alive * (1.0 if s.drops else 0.8)
    st["clock"] += way * b
    st["boom"] = 0.0 if ear.kick else st["boom"] + b
    st["puff"] = 0.0 if ear.snap else st["puff"] + b
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.16)))
    if go > 0.05:
        snake = np.sin(2 * np.pi * (1.4 * st["along"] - 0.5 * st["clock"]))
        on = (np.abs(st["sideways"] - snake) < 0.55) & (st["along"] < 0.40 + 1.20 * st["bass"])
        rgb[st["whip"][on]] += c["flex"] * np.float32((0.45 + 0.55 * st["bass"]) * go)
        if st["puff"] < 1.3:
            behind = 2.6 * st["puff"] - st["blow"]
            on = (behind > 0) & (behind < 1.0)
            rgb[st["gust"][on]] += c["crumb"] * np.float32(go * 1.1 * min(1.0, 1.5 - st["puff"]))
        cone = st["thud"] < 0.20 + 0.10 * st["bass"]  # the speakers themselves, always there
        rgb[cone] += c["upstairs"] * np.float32((0.35 + 0.45 * st["bass"]) * go)
        if st["boom"] < 1.0:
            on = np.flatnonzero(np.abs(st["thud"] - 0.10 - 0.62 * st["boom"]) < 0.16)
            rgb[on] = c["upstairs"] * np.float32(go * 1.2 * (1.1 - st["boom"]))

    # --- crumbs in their rows, and more of them from upstairs ---
    if ear.kick and not wild and len(st["falls"]) < 7:
        st["falls"].append([int(st["rng"].integers(4)), 0.0])
    floor = np.zeros((len(low), 3), np.float32)
    crumbs = st["speck"] * st["left"][st["cell"]]
    floor += np.outer(crumbs * (0.55 + 0.2 * ear.air) * (1 - st["club"]), c["crumb"]).astype(np.float32)
    for fall in st["falls"]:
        fall[1] += b
        pixels, along = st["posts"][fall[0]]
        for late in (0.0, 0.16, 0.38):
            deep = 0.55 * max(0.0, fall[1] - late) ** 2
            if 0 < deep < 1:
                rgb[pixels] += np.outer(np.abs(along - deep) < 0.018, c["crumb"] * 1.1).astype(np.float32)
        if fall[1] > 1.7:                             # they land, and make a mess again
            st["left"][st["rng"].integers(0, 4 * ROWS, 9)] = 1
    st["falls"] = [x for x in st["falls"] if x[1] <= 1.7]
    if not wild:
        for top in (2, 3, 6, 7):
            rgb[st["corner"][top]] += c["upstairs"] * np.float32(0.38 * st["bump"] * alive)

    # --- the hoover ---
    st["idle"] += b
    if still:                                         # she stops where she can be seen
        st["goal"] = 1.72 + 4 * round((st["head"] - 1.72) / 4)
    elif h.note or ear.snap and st["idle"] > 1.4:
        st["idle"] = 0.0
        st["steps"] += 1
        st["side"] = -st["side"]
        if st["steps"] % 10 == 0:                     # that rail's done, on to the next
            st["leg"] += way
        reach = 0.20 + 0.20 * h.pitch
        st["goal"] = WALK[st["leg"] % len(WALK)] + 0.5 + st["side"] * reach
        st["goal"] += 4 * round((st["head"] - st["goal"]) / 4)          # the short way round
    was = st["head"]
    st["head"] += (st["goal"] - st["head"]) * (1 - np.exp(-b / 0.16))
    gap = (round_ - st["head"] + 2) % 4 - 2
    if not wild:
        cells = (np.arange(4 * ROWS) + 0.2) / ROWS
        a, z = sorted((was, st["head"]))
        st["left"][(cells - a + 0.12) % 4 < z - a + 0.24] = 0
    here = 1 - st["club"]
    # The flex goes the way she came: from the socket's corner round to the head
    u = st["head"] % 4
    line = (round_ < u) if u <= 2 else (round_ > u)
    floor += np.outer(st["flex"] & line, c["flex"] * (1.0 * here)).astype(np.float32)
    rgb[st["lead"]] += c["flex"] * np.float32(0.75 * here * alive)
    rgb[st["socket"]] += c["flex"] * np.float32(0.6 * here * alive)
    lamp = np.abs(gap) < 0.17
    power = here * (0.12 + 0.60 * st["tap"] if still else 0.95 + 0.35 * h.level)
    floor[lamp] *= 0
    rgb[low] += floor * np.float32(alive)
    rgb *= np.float32(s.light)
    rgb[low] += np.outer(lamp, c["cream"] * power * alive * s.hero_light).astype(np.float32)

    # --- reverse ---
    if st["club"] < 0.02:
        return
    club = st["club"] * alive
    twice = s.drops % 2 == 0 and s.drops > 0
    if ear.snap or ear.kick:
        n = MANY // 3
        some = st["rng"].integers(0, MANY, n)
        st["push"][some] += st["rng"].choice((-1, 1), n) * st["rng"].uniform(10, 34, n)
    st["push"] *= np.exp(-b / 0.35)
    st["spot"] += st["push"] * b
    place = st["start"] + (st["spot"] % st["length"]).astype(int)
    end = st["start"] + st["length"] - 1
    reached = np.linalg.norm(st["xyz"][place] - st["from"], axis=1) < 3.2 * st["blast"]
    for k in range(5):
        rgb[np.minimum(place + k, end)[reached]] = c["crumb"] * np.float32((0.55 + 0.45 * ear.crack) * club * s.light)
    if h.note:                                        # each note throws the lamp round to somewhere new
        st["aim"] += way * (0.55 + 0.5 * h.pitch)
        st["tilt"] = 0.55 + 0.75 * ((s.scene + st["steps"]) % 3) / 2
    st["aim"] += way * 0.22 * b
    st["yaw"] += (st["aim"] - st["yaw"]) * (1 - np.exp(-b / 0.15))
    st["lean"] += (st["tilt"] - st["lean"]) * (1 - np.exp(-b / 0.25))
    for k in range(2 if twice else 1):
        q = turned(st["xyz"], st["yaw"] + k * np.pi, st["lean"] if k == 0 else 1.5 - st["lean"] * 0.4, 0.0, (0, -1.2, 0))
        wide = 0.10 + 0.27 * q[:, 1]
        off = wide - np.maximum(np.abs(q[:, 0]), np.abs(q[:, 2]))
        beam = np.clip(off / 0.025, 0, 1) * (q[:, 1] > 0)
        on = np.flatnonzero(beam > 0)
        full = (beam[on] * np.float32((0.85 + 0.35 * h.level) * club * s.hero_light))[:, None]
        rgb[on] = rgb[on] * (1 - beam[on])[:, None] + full * (c["cream"] if k == 0 else c["flex"])
