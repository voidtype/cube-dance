"""How far away something is, told by two missing lines. A star's light lies along one top edge as a smooth
band of dusky gold with a close pair of thin black gaps in it. Every phrase the gaps creep a finger further
towards the dull red end, and a little further apart. Each bass note pushes them open and piles the light up
white at their sides. Kicks send light down the front posts, longer and redder the further it falls, and the
other side-to-side edges hold a copy that gets fainter as we go. Each snare throws
two lights apart from the middle of the floor and up both front posts, a red one leaving and a blue one arriving. At the drop the gaps slide off the end of the
edge and the band goes after them, round the corner and away round the frame. Later the same band is seen
four times, each one later and redder, then as double shells stretching apart. Every other drop is coming
towards us: blue, backwards, with the shells closing in. From the third there are two stars, one leaving and
one arriving.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Distantia", "artist": "Mefjus", "bpm": 172.0, "seconds": 317}
SWATCHES = {"pale": "#fff0c4", "gold": "#e29a35", "rust": "#cf3d18", "dull": "#80100c",
            "near": "#f2fbff", "sky": "#8ec4ff", "blue": "#2f62ff", "indigo": "#2416a8"}
WAY = (3, 7, 6, 4, 5, 1, 0, 2, 3)  # the way out: eight edges, starting with the front one at the top


def setup(cube):
    g = Place(cube)
    q = np.full(cube.n, -50.0, np.float32)  # how far along that way each light is, in edges
    edge = np.asarray(cube.edges)
    into, out = np.zeros(cube.n, np.float32), np.zeros(cube.n, np.float32)
    for k in range(8):
        idx, along = cube.route(WAY[k], WAY[k + 1])
        straight = edge[idx]
        q[idx[straight]] = k + along[straight]
        first, last = np.isin(idx, cube.corner[WAY[k]]), np.isin(idx, cube.corner[WAY[k + 1]])
        out[idx[first]] = along[first]
        into[idx[last]] = 1 - along[last]
    for k in range(8):
        here = np.asarray(cube.corner[WAY[k]])
        q[here] = k + out[here] - into[here]
    p = cube.xyz01.astype(np.float32)
    level = np.abs(np.stack((g.x, g.y, g.z), 1)).argmin(axis=1) == 0  # the four edges that run side to side
    front, top = p[:, 2] > 0.5, p[:, 1] > 0.5
    late = np.where(level, np.where(front, np.where(top, 0, 1), np.where(top, 3, 2)), -1)
    posts = np.asarray(cube.posts) & front
    ball = np.linalg.norm(cube.xyz - cube.corner_xyz[3], axis=1).astype(np.float32)
    # From the middle of the front floor edge out to both sides, then up the posts, in metres
    x, y, z = cube.xyz.T
    fore = np.flatnonzero((z > 0.94) & ((y < -0.94) | (np.abs(x) > 0.94)) & (y < 1.31))
    apart = np.where(y[fore] < -0.94, np.minimum(np.abs(x[fore]), 1.12), 1.12) + np.maximum(0, y[fore] + 0.94)
    return {
        "fore": fore, "apart": apart.astype(np.float32), "left": x[fore] < 0, "splits": [],
        "hero": Hero("bass", 55, 240), "score": Score(), "at": g, "q": q,
        "sides": [np.flatnonzero(late == k) for k in range(4)], "x": p[:, 0],
        "posts": (np.flatnonzero(posts & (p[:, 0] < 0.5)), np.flatnonzero(posts & (p[:, 0] > 0.5))),
        "fall": 1 - p[:, 1], "ball": ball,
        "ramps": None, "slip": 0.0, "push": 0.0, "went": 0.0, "went2": 0.0, "falls": [], "shells": [], "beat": 0.0,
        "hit": 0.0, "sweep": 0.0,
    }


def ramp(c, names):
    stops = np.array([c[n] for n in names])
    at = np.linspace(0, len(names) - 1, 64)
    return np.stack([np.interp(at, np.arange(len(names)), stops[:, k]) for k in range(3)], 1).astype(np.float32)


def band(w, length, pair, apart, thin, pile):
    """Light from w = 0 to 1 with two black gaps in it, brightest beside them. Lengths in edges."""
    u = w * length
    gap = np.minimum(np.abs(u - pair + apart / 2), np.abs(u - pair - apart / 2))
    ends = np.clip(np.minimum(u, length - u) / 0.02, 0, 1)
    hole = np.clip((gap - thin) / 0.012, 0, 1)
    bank = np.clip(1 - (gap - thin) / 0.10, 0, 1) * pile
    return ends * hole, bank


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if st["ramps"] is None:
        st["ramps"] = (ramp(c, ("pale", "gold", "rust", "dull")), ramp(c, ("near", "sky", "blue", "indigo")))
    if f.discontinuity:
        st["falls"].clear(), st["shells"].clear(), st["splits"].clear()
        st["slip"] = st["beat"] = 0.0
    step = dt / s.span
    st["beat"] += step
    st["hit"] = 1.0 if ear.beat else st["hit"] * np.exp(-step / 0.5)
    alive = min(1.0, 4 * f.energy)
    raging = s.drops > 0 and s.storm > 0.3
    coming = raging and s.drops % 2 == 0
    twins = raging and s.drops >= 3
    red, blue = st["ramps"]
    mine, theirs = (blue, red) if coming else (red, blue)

    # A bass note shoves the gaps apart, and they stay there while it's held
    push = min(1.0, h.level) if h.on else 0.0
    if h.note:
        st["push"] = 1.0
    st["push"] += (push * 0.6 - st["push"]) * (1 - np.exp(-step / 0.35))
    push = st["push"]

    # The creep: a finger's width each phrase, and off towards the end before a drop
    act = min(5, max(s.opened, st["beat"]) // 32)
    goal = 0.13 + 0.09 * act if not s.drops else 0.30
    goal += 0.035 * np.sin(st["beat"] * np.pi / 8)
    if s.togo < 32:
        goal += (0.86 - goal) * (1 - s.togo / 32) ** 1.5
    st["slip"] += (goal - st["slip"]) * (1 - np.exp(-step / 3.0))
    slip = st["slip"]
    away = np.clip(slip / 0.86, 0, 1)  # how distant everything is

    q, scene = st["q"], s.scene % 3 if raging else -1
    show = 0.85 + 0.15 * st["hit"]

    def glints(w, late):
        """Slow swells of light on their way along the band, one every four beats."""
        run = (w * 1.6 - (st["beat"] - late) / 4) % 1.0
        return 0.42 + 0.85 * np.clip(1 - run / 0.55, 0, 1) * (run > 0.02)

    def draw(idx, w, light, pile, table, shift, gain):
        """The band's colour runs from its near end to its red end. shift moves all of it along."""
        tone = table[np.clip((w * (0.75 - 0.4 * shift) + 0.6 * shift) * 63, 0, 63).astype(np.int32)]
        glow = light * gain
        add = tone * glow[:, None] + table[0] * (light * pile * gain)[:, None]
        if idx is None:
            rgb[:] += add
        else:
            rgb[idx] += add

    if scene <= 0:
        # --- the band, lying on its edge or on its way round ------------------------------
        st["sweep"] = 0.0
        if scene < 0:
            st["went"] = st["went2"] = 0.0
            tail, length, pair = 0.0, 1.0, 0.12 + slip
        else:
            t = max(0.0, s.since % 96 - 1.0)
            st["went"] += step * 0.55 * min(1.0, t / 2.5) * (0.7 + 0.6 * ear.rumble)
            tail = st["went"]
            length = 1.0 + min(1.5, 0.35 * s.since) + 0.15 * push
            pair = min(length - 0.35, 0.86 + 0.5 * s.since)
        turn = (tail if not coming else -tail - length + 1.0) % 8
        w = q - turn
        w = np.where(w < -0.11, w + 8, w) / length
        if coming:
            w = 1 - w  # what comes towards us leads with its bright end
        light, bank = band(w, length, pair, 0.13 + 0.12 * away + 0.12 * push, 0.030, 0.35 + 0.9 * push)
        if scene < 0:
            light = light * glints(w, 0)
        draw(None, w, light, bank, mine, 0.35 * away if scene < 0 else 0.25, alive * (0.62 if scene < 0 else 0.95) * show)
        if twins:
            other = (4.0 - tail if not coming else 4.0 + tail) % 8
            w = q - other
            w = np.where(w < -0.11, w + 8, w) / length
            light, bank = band(w, length, pair, 0.16 + 0.12 * push, 0.030, 0.35 + 0.9 * push)
            draw(None, w, light, bank, theirs, 0.2, alive * 0.85 * show)
        if scene < 0:
            # The same star from the far side, fainter every phrase
            for k, dim in ((1, 0.62), (2, 0.40), (3, 0.24)):
                idx = st["sides"][k]
                w = st["x"][idx]
                light, bank = band(w, 1.0, 0.12 + 0.8 * slip, 0.13 + 0.12 * away, 0.030, 0.2)
                light = light * glints(w, k)
                draw(idx, w, light, bank, red, 0.6 + 0.4 * away, alive * dim * (1 - 0.7 * away))
    elif scene == 1:
        # --- the same light four times over, each one later and redder ---------------------
        st["sweep"] += step
        for k, idx in enumerate(st["sides"]):
            then = st["sweep"] - 1.0 * k
            if then < 0:
                continue
            w = st["x"][idx] if not coming else 1 - st["x"][idx]
            pair = -0.15 + 1.3 * (then / 4 % 1.0)
            kick = np.exp(-(then % 1.0) / 0.35)
            light, bank = band(w, 1.0, pair, 0.15 + 0.05 * k + 0.1 * push, 0.035, 0.5 + 0.8 * push)
            far = 0.32 * k
            draw(idx, w, light, bank, theirs if twins and k % 2 else mine, far, alive * (0.55 + 0.45 * kick) * (1 - 0.12 * k))
    elif ear.beat and ear.drive > 0.3:
        st["shells"] = st["shells"][-6:] + [0.0]

    # --- double shells from one corner, stretching as they go ------------------------------
    st["shells"] = [v for v in (v + step for v in st["shells"]) if v < 7.5]
    for v in st["shells"]:
        grow = min(1.0, max(0.0, v / 7.5))
        r = 4.6 * (grow**1.4 if not coming else (1 - grow) ** 1.4)
        gone = min(1.0, r / 4.6)
        wide, apart = 0.05 + 0.09 * gone, 0.10 + 0.28 * gone + 0.10 * push
        d = np.abs(np.abs(st["ball"] - r) - apart / 2)
        lit = np.clip((wide - d) * 30, 0, 1) * (1.1 - 0.5 * gone)
        tone = (theirs if twins and int(v * 1.01 + s.since) % 2 else mine)[int(63 * gone)]
        rgb += tone * (lit * alive * min(1.0, 4 * (1 - grow)))[:, None]

    # --- kicks fall down the front posts, longer and redder with the distance ----------------
    if ear.beat and s.drive > 0.4 and scene < 2:
        st["falls"] = st["falls"][-7:] + [[0.0, ear.beats % 2]]
    for fall in st["falls"]:
        fall[0] += step / (2.2 + 1.6 * away)
        idx = st["posts"][fall[1]]
        at = fall[0]
        lit = np.clip((0.055 + 0.13 * at - np.abs(st["fall"][idx] - at)) * 40, 0, 1)
        rgb[idx] += mine[int(63 * min(1.0, at))] * (lit * alive * 0.9)[:, None]
    st["falls"] = [v for v in st["falls"] if v[0] < 1.15]

    # --- each snare: one light leaves and one arrives, out along the floor and up the front posts -
    if ear.snap and s.drive > 0.4:
        st["splits"] = st["splits"][-2:] + [0.0]
    st["splits"] = [v + step for v in st["splits"] if v < 2.1]
    if st["splits"]:
        lit = np.zeros(len(st["fore"]), np.float32)
        for v in st["splits"]:
            reach = 3.4 * (v / 2.1) ** 0.8
            size = 0.16 + 0.14 * v
            lit = np.maximum(lit, np.clip((size - np.abs(st["apart"] - reach)) * 30, 0, 1) * (1 - 0.3 * v))
        lit = (lit * alive * 0.95)[:, None]
        rgb[st["fore"]] = rgb[st["fore"]] * (1 - lit) + lit * np.where(st["left"][:, None], red[34], blue[30])

    # Before a drop it all recedes
    if s.togo < 6:
        rgb *= 0.25 + 0.75 * s.togo / 6

    # The first beat of a drop: a white crack where the band tears off the edge
    if raging and s.since < 1.5:
        tear = np.clip(1.5 - np.abs(q - (1.0 if not coming else 0.0)) / 0.25, 0, 1)
        rgb += mine[0] * (tear * np.exp(-s.since / 0.5))[:, None]
    rgb *= s.light if scene >= 0 else max(s.light, 0.55 * s.hero_light)
