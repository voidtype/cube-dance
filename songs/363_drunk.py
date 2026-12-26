"""A spirit level that has had a few. In the build only the floor is out: each floor rail is a glass tube with one
fat lime bubble that slides for a pair of white marks, overshoots and drifts back, and no two agree which way is
down. The growling bass squashes and swells the bubbles.

The drop tips the whole cube over. All the drink rushes to one bottom corner, fills that post and the edges next
to it solid lime, and every bar it lurches across to the other corner and breaks against it in pale foam. Eight
bars later the posts are tubes as well, with bubbles shooting up and down them, then the cube goes right over and
the drink rolls round all four corners, roof and all. The breakdown is a flat calm surface and one bubble. The second
drop sees double: every rail has an amber twin next to it, late on every lurch and drifting further away.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "Drunk", "artist": "Emperor", "bpm": 175.0, "seconds": 164}
SWATCHES = {"lime": "#7dff10", "rim": "#efffb8", "mark": "#ffffff", "amber": "#ff7a00", "glass": "#125a1c"}
FLOOR = [(1, 5), (4, 5), (0, 1), (0, 4)]  # in the order they wake, the front one first
TALL = [(5, 7), (1, 3), (4, 6), (0, 2), (3, 7), (1, 5)]  # the posts, then the front of the roof and floor


def setup(cube):
    rng = cube.rng
    pair = np.zeros(cube.n, np.int8)  # neighbouring strips take turns: the drink, and its double
    for i, run in enumerate(cube.runs):
        pair[run] = i % 2
    tubes = [cube.route(a, b) for a, b in FLOOR + TALL]
    many = len(tubes)
    return {
        "hero": Hero("bass", 45, 260), "score": Score(), "xyz": (np.asarray(cube.xyz) / 1.3).astype(np.float32),
        "pair": pair, "tube": [(i, u.astype(np.float32), pair[i]) for i, u in tubes],
        "p": 0.5 + 0.3 * rng.uniform(-1, 1, many), "v": np.zeros(many), "end": np.ones(many), "on": np.zeros(many),
        "pace": rng.uniform(0.55, 1.0, many), "phase": rng.uniform(0, 1, many), "age": 0.0, "side": -1, "bar": 0,
        "tilt": np.zeros(2), "tv": np.zeros(2), "late": np.zeros(2), "lv": np.zeros(2), "roll": 0.0, "goal": 0.0,
        "late_roll": 0.0, "foam": 0.0, "level": 0.0, "double": 0.0, "scene": -1,
        "splash": [], "away": [((np.abs(cube.xyz[:, 0]) > 0.95) & (cube.xyz[:, 0] * w > 0) & (cube.xyz[:, 2] > 0.95)).nonzero()[0]
                               for w in (-1, 1)], "roof": np.flatnonzero((cube.xyz[:, 1] > 0.95) & (cube.xyz[:, 2] > 0.95)),
    }


def drink(rgb, st, tilt, roll, colour, rim, light, foam, only, level=-0.6):
    """The lights under a surface tipped this much. ``only`` picks one of each pair of strips."""
    x, y, z = st["xyz"].T
    co, si = np.float32(np.cos(roll)), np.float32(np.sin(roll))
    up = y * co + x * si if roll else y
    along = x * co - y * si if roll else x
    deep = np.float32(level) + np.float32(tilt[0]) * along + np.float32(tilt[1]) * z - up
    under = deep > 0
    if only is not None:
        under &= st["pair"] == only
    i = np.flatnonzero(under)
    d = deep[i]
    top = d < 0.10 + 0.55 * foam
    fizz = ((d * 5 + st["age"] * 1.5 + 0.37 * np.floor(z[i] * 9)) % 1) < 0.14
    rgb[i] = np.where(top[:, None], rim, colour * np.where(fizz, 1.0, 0.82)[:, None].astype(np.float32)) * light


def bubble(rgb, st, k, at, half, on, colour, rim, light, marks, only):
    idx, u, pair = st["tube"][k]
    if only is not None:
        keep = pair == only
        idx, u = idx[keep], u[keep]
    inside = (u > 0.05) & (u < 0.95)
    d = np.abs(u - at) - half
    rgb[idx] += marks[1] * (inside * 0.45 * on)[:, None]
    body = np.flatnonzero(d < 0)
    rgb[idx[body]] = np.where((d[body] > -0.03)[:, None], rim, colour) * (light * on)
    tick = np.abs(np.abs(u - marks[0]) - 0.24) < 0.014
    rgb[idx[tick]] = marks[2] * (0.85 * on * light)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, rng = s.ear, f.cube.rng
    beats = min(f.dt / s.span, 0.25)
    if f.discontinuity:
        st["v"][:] = 0
        st.update(foam=0.0, bar=0, scene=-1, splash=[])
    twice = s.drops >= 2 or bool(f.track and f.track.duration and s.drops and f.track.elapsed > 0.55 * f.track.duration)
    alive = min(1.0, 0.25 + 3 * f.energy)
    st["age"] += beats
    storm = s.storm > 0.6 and s.drops > 0
    calm = s.drive < 0.4 and s.calm > 4 and not storm
    scene = (0, 1, 2)[s.scene % 3] if storm else -1

    # --- which way is down ---
    lurch = s.drop
    if s.drop:
        st["bar"], st["side"] = 0, 1
        st["tv"][:] = 2.5
    elif storm and ear.beat:
        st["bar"] += 1
        if st["bar"] % 4 == 0:
            st["side"] *= -1
            lurch = True
    if scene != st["scene"]:
        st["scene"] = scene
        st["goal"] = st["roll"] = st["late_roll"] = 0.0
    if lurch:
        st["foam"] = 1.0
        st["end"] = rng.choice([-1.0, 1.0], len(st["end"]))
        st["v"] += st["end"] * 1.8
        if scene == 2:
            st["goal"] += TAU / 4
    st["foam"] = max(st["foam"] * np.exp(-beats / 0.7), 0.35 * ear.crack)
    if storm:
        want = np.array([0.95 * st["side"], 0.62]) if scene != 2 else np.array([0.80, 0.35])
    else:
        want = 0.10 * np.array([np.sin(TAU * st["age"] / 13), np.cos(TAU * st["age"] / 17)])
    for a, v, stiff, drag in (("tilt", "tv", 9.0, 2.6), ("late", "lv", 3.0, 1.3)):
        for _ in range(2):
            st[v] += (stiff * (want - st[a]) - drag * st[v]) * beats / 2
            st[a] = np.clip(st[a] + st[v] * beats / 2, -1.5, 1.5)
    st["roll"] += (st["goal"] - st["roll"]) * (1 - np.exp(-beats / 0.45))
    st["late_roll"] += (st["goal"] - st["late_roll"]) * (1 - np.exp(-beats / 1.6))
    st["double"] = st["double"] + beats if twice and storm else 0.0
    seeing = st["double"] > 0
    drift = min(0.5, 0.12 + 0.006 * st["double"])  # further apart as it goes on

    # --- the bubbles ---
    p, v = st["p"], st["v"]
    if storm:
        goal, pull, drag = 0.5 + 0.36 * st["end"], 7.0, 1.0
    else:
        goal = 0.5 + 0.24 * np.sin(TAU * (st["age"] * st["pace"] / 16 + st["phase"]))
        pull, drag = 0.5 if calm else 1.5, 0.22
        if ear.beat and s.drive > 0.4 and ear.beats % 4 == 0:  # someone bumps the table
            v += rng.choice([-1.0, 1.0], len(v)) * 0.20
    v += (pull * (goal - p) - drag * v) * beats
    p += v * beats
    hit = (p < 0.14) | (p > 0.86)
    v[hit] *= -0.42
    np.clip(p, 0.14, 0.86, out=p)

    # --- how many tubes are out ---
    count = np.zeros(len(p))
    if scene == 1:
        count[4:] = 1
    elif not storm:
        count[: 1 if calm else 4 if s.drops else (1, 2, 3, 4)[min(3, s.opened // 12)]] = 1
    st["on"] += (count - st["on"]) * (1 - np.exp(-beats / (0.1 if storm else 0.6)))
    level = 1.0 if scene in (0, 2) else 0.0
    st["level"] += (level - st["level"]) * (1 - np.exp(-beats / 0.12))

    # --- draw the drink ---
    glow = min(1.0, 0.72 + 0.35 * h.level) * alive
    if st["level"] > 0.05:
        if seeing:
            off = st["late"] + np.array([0.0, -0.3 * drift])
            drink(rgb, st, off, st["late_roll"] - drift * (scene == 2), c["amber"], c["rim"] * np.array([1, 0.8, 0.5], np.float32), glow * st["level"], st["foam"] * 0.5, 1)
        drink(rgb, st, st["tilt"], st["roll"], c["lime"], c["rim"], glow * st["level"], st["foam"], 0 if seeing else None, -0.62 + 0.22 * ear.thump)
        # Each snare throws drops off the top: up the empty post, and across the roof
        if ear.snap:
            st["splash"] = st["splash"][-2:] + [0.0]
        st["splash"] = [a + beats for a in st["splash"] if a < 1.6]
        for a in st["splash"]:
            i = st["away"][0 if st["side"] > 0 else 1]
            i = i[np.abs(st["xyz"][i, 1] + 0.9 - 1.5 * a) < 0.20]
            rgb[i] = c["rim"] * (st["level"] * glow)
            i = st["roof"]
            i = i[np.abs(st["xyz"][i, 0] * st["side"] - 0.9 + 1.4 * a) < 0.20]
            rgb[i] = (c["amber"] if seeing else c["lime"]) * (st["level"] * glow)
    elif calm:  # a flat surface, right round the posts, not sure of itself
        x, y, z = st["xyz"].T
        i = np.flatnonzero(np.abs(y + 0.15 - st["tilt"][0] * 2 * x - st["tilt"][1] * 2 * z) < 0.06)
        rgb[i] += c["lime"] * (0.7 * alive)
    rgb *= s.light

    # --- draw the glass, the marks, and the bubbles on top ---
    half = 0.085 + 0.05 * h.level * (0.7 + 0.3 * np.sin(TAU * st["age"] * 2))
    light = min(1.0, 0.45 + 0.55 * h.level + 0.2 * storm) * alive * s.hero_light
    for k in range(len(p)):
        on = st["on"][k]
        if on < 0.03:
            continue
        fat = half * (1.6 if storm else 1.0) + min(0.12, abs(v[k]) * 0.06)
        both = 0 if seeing else None
        if seeing:
            at = float(np.clip(p[k] + drift * np.sin(TAU * (st["age"] / 16 + st["phase"][k])), 0.1, 0.9))
            bubble(rgb, st, k, at, fat, on, c["amber"], c["rim"] * np.array([1, 0.8, 0.5], np.float32), light, (0.5 + 0.4 * (at - 0.5), c["glass"] * 0, c["amber"]), 1)
        want = 0.5 + 0.5 * (p[k] - 0.5) * storm
        bubble(rgb, st, k, p[k], fat, on, c["lime"], c["rim"], light, (want, c["glass"], c["mark"]), both)
    np.clip(rgb, 0, 1, out=rgb)
