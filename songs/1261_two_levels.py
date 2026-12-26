"""A smooth curve learns to count. One sea-blue line glides round the cube along a single path that goes
under one side, up a post, over the next side and down again. Then it gets sampled: the glide turns into
treads, thirty-two to a lap, then sixteen, then eight, and it jumps from tread to tread.
The drop leaves two levels. Each side of the cube is one bit, top rail or bottom rail, and posts light only
where neighbours disagree, so the line never breaks. The bass slams it between top and bottom in ice white, then
counts in binary, then passes a bit round. After the breakdown, where it's smooth again, a mirror line answers it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Digital World VIP", "artist": "Dimension", "bpm": 174, "seconds": 314}
SWATCHES = {"sea": "#0077ff", "deep": "#0a18c8", "foam": "#19e0d0", "ice": "#e4f6ff"}
RING = (0, 1, 5, 4)  # the bottom corners in order, add 2 for the top


def setup(cube):
    at = Place(cube)
    path = np.full((2, cube.n), -1.0, np.float32)  # edges along the castle-shaped path, and along its mirror
    for m in range(2):
        for i in range(4):
            here, there, up = RING[i], RING[(i + 1) % 4], (i + m) % 2
            idx, along = cube.route(here | 2 * (1 - up), here | 2 * up)
            path[m, idx] = 2 * i + along * 0.999
            idx, along = cube.route(here | 2 * up, there | 2 * up)
            keep = ~at.corner[idx]
            path[m, idx[keep]] = 2 * i + 1 + along[keep] * 0.999
    rails, posts = [], []
    for i in range(4):
        rails.append([cube.route(RING[i] | 2 * u, RING[(i + 1) % 4] | 2 * u) for u in range(2)])
        posts.append(cube.route(RING[i], RING[i] | 2))
    return {"hero": Hero("bass", 60, 320), "tune": Hero("lead", 300, 900), "score": Score(), "at": at,
            "path": path, "rails": rails, "posts": posts, "age": 0.0, "head": 0.0, "side": 0, "acts": 0,
            "level": np.zeros(4), "goal": np.zeros(4), "count": 0, "flip": 9.0, "hit": 0.0, "tick": 0.0,
            "tock": 0, "print": 0.0, "scene": -1}


def word(line, rails, posts, v, chop, phase, width):
    """Draw four levels as one unbroken line of treads."""
    for i in range(4):
        for u in range(2):
            on = np.clip(1 - 12 * abs(v[i] - u), 0, 1)
            if on > 0:
                idx, p = rails[i][u]
                line[idx] = np.maximum(line[idx], on * ((p * chop + phase) % 1.0 < width))
        idx, p = posts[i]
        a, b = sorted((v[i - 1], v[i]))
        if b - a > 0.05 or 0.02 < a < 0.98:  # a riser, or the whole level on its way past
            lit = (p > a - 0.10) & (p < b + 0.10)
            line[idx] = np.maximum(line[idx], lit * ((p * chop + phase) % 1.0 < width if b - a > 0.5 else 1.0))


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    tune = st["tune"].hear(f.audio, s.ear, dt, s.span)
    beats = dt / s.span
    if f.discontinuity:
        st.update(age=0.0, count=0, scene=-1)
    alive = min(1.0, 4 * f.energy)
    st["hit"] *= np.exp(-beats / 0.7)
    st["tick"] *= np.exp(-beats / 0.22)
    if s.ear.beat:
        st["tick"], st["tock"] = 1.0, st["tock"] + 1
    if s.ear.snap:
        st["print"] += 0.5  # a snare shifts the treads half a step
    st["flip"] += beats
    storm = s.storm if s.drops or s.storm > 0.6 else 0.0
    raging = storm > 0.5

    if not raging:
        # One line on its way round, sampled more and more coarsely
        st["age"] += beats
        st["scene"] = -1
        act = min(3, int(st["age"] // 38))
        if s.togo < 33:
            act = 3
        elif s.calm > 6 and s.drops:
            act = min(act, 1)
        steps = (0, 32, 16, 8)[act]
        st["head"] = (st["head"] + beats * (0.42 + 0.25 * s.drive)) % 8
        p, head = st["path"][s.drops % 2], st["head"]
        if steps:
            cell = p * steps / 8
            behind = (np.floor(head * steps / 8) - np.floor(cell)) % steps * 8 / steps
            behind = behind % 4  # by now a second one follows, half a lap behind
            shape = (cell % 1.0 > 0.10) & (cell % 1.0 < 0.90)
        else:
            behind, shape = (head - p) % 8, 1.0
        tail = (4.0, 2.0, 2.2, 3.0)[act]
        body = np.clip(1 - behind / tail, 0, 1) ** 1.5 * shape * (p >= 0)
        tip = (behind < max(0.16, 8 / steps * 0.99 if steps else 0)) * shape * (p >= 0)
        glow = 0.60 + 0.45 * tune.shine + 0.3 * h.level
        rgb += (c["deep"] + (c["sea"] - c["deep"]) * np.clip(1.6 - behind / 1.6, 0, 1)[:, None]) * (body * glow * alive)[:, None]
        rgb += c["foam"] * (tip * (0.75 + 0.5 * tune.shine) * alive * s.hero_light)[:, None]
        if act and s.drive > 0.4:  # the sampling clock: one corner a beat, at the far side from the line
            k = f.cube.corner[RING[st["tock"] % 4] | 2 * (st["tock"] // 4 % 2)]
            rgb[k] += c["deep"] * (0.8 * st["tick"])
        rgb *= s.light
        return

    # --- two levels ----------------------------------------------------------------
    second = s.drops >= 2
    scene = (s.scene + 2 * second) % 4
    v, goal = st["level"], st["goal"]
    if s.drop:
        v[:], goal[:] = 0.0, 1.0
        st["flip"], st["hit"] = 0.0, 1.0
    if scene != st["scene"]:
        st["scene"], st["count"] = scene, 0
    # The bass flips it, at most once a beat. If it only holds, the snare does.
    go = (h.note or s.ear.snap) and st["flip"] > 0.95
    if go:
        st["flip"], st["hit"] = 0.0, 1.0
        st["count"] += 1
        n = st["count"]
        if scene == 0:
            goal[:] = 1 - goal[0]                                   # the lot, top or bottom
        elif scene == 1:
            goal[:] = [n >> b & 1 for b in range(4)]                # counting
        elif scene == 2:
            goal[:] = [(i - n) % 4 == 0 for i in range(4)]          # one bit handed round
        else:
            goal[:] = [(i + n) % 2 for i in range(4)]               # the castle, inside out
    # A hard, straight fall between the levels, over in a third of a beat
    v += np.clip(goal - v, -3.2 * beats, 3.2 * beats)
    line = np.zeros(f.cube.n, np.float32)
    chop = (4, 3, 4, 2)[scene]
    word(line, st["rails"], st["posts"], v, chop, st["print"], 0.78)
    hot = 0.62 + 0.25 * h.level + 0.6 * st["hit"]
    ice = np.clip(1.6 * st["hit"] - 0.15, 0, 1)
    if second:  # what the line isn't, as small dots in the gaps
        ghost = np.zeros(f.cube.n, np.float32)
        word(ghost, st["rails"], st["posts"], 1 - v, 2 * chop, st["print"] + 0.5, 0.22)
        rgb += c["foam"] * (ghost * (0.45 + 0.4 * tune.shine))[:, None]
    k = f.cube.corner[RING[st["tock"] % 4] | 2 * int(goal[st["tock"] % 4] < 0.5)]
    rgb[k] += c["deep"] * (0.9 * st["tick"])
    rgb *= s.light * (1 - 0.5 * line[:, None])
    rgb += (c["sea"] + (c["ice"] - c["sea"]) * ice) * (line * hot * storm * s.hero_light)[:, None]
