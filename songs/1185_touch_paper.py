"""Dobereiner's lamp, 1823: fire with no flint and no spark.

One lower corner is a glass jar of still green water with a lump of zinc fizzing in it. A thin
thread of unlit gas blows along the floor on to a grey sponge of platinum in the next corner. Every
kick sends a puff down the thread, and every note of the song wakes a hot grain in the sponge. Over a
phrase it blushes brick, coral, straw, the water sinks as the gas is spent, and then it cools again.
Once the drums are in, the bass pumps the jar, whole clouds of gas roll over the sponge and on round the
front, and every snare makes it spit a shell of embers. It still will not light. On the drop the gas
catches from that touch alone and a clean blue lance fires back the full length of the edge, with a
sheet of cold flame running out through the frame on every beat. It is aimed somewhere else each scene. In the second half four candles stand on the top
corners, and the lances light them one at a time.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball

API = 1
SONG = {"title": "Light It Up", "artist": "Hugh Hardie", "bpm": 175.0, "seconds": 285}
SWATCHES = {"water": "#0c8f5a", "mint": "#9dffd0", "gas": "#8c86b8", "lance": "#1238ff", "core": "#a9d4ff",
            "straw": "#ffdc8a", "wax": "#b59a78"}
HEAT = np.array([0, 0.22, 0.45, 0.72, 1.0])
TINT = np.array([[.10, .11, .14], [.42, .07, .04], [1.0, .20, .11], [1.0, .55, .20], [1.0, .90, .62]], np.float32)
JAR, SPONGE = 1, 5
AIMS = {1: ([(5, 1), (5, 7)], [(5, 1, 3), (5, 7)], [(5, 7, 3), (5, 1)], [(5, 1), (5, 7), (5, 4)]),
        2: ([(5, 1, 3), (5, 7, 3)], [(5, 7, 3, 1), (5, 4)], [(5, 1, 3), (5, 7), (5, 4, 6)], [(5, 7, 6), (5, 1, 3)])}
WICKS = (7, 3, 6, 2)


def trail(cube, stops):
    """The lights of several edges in a row, and how many edges along each one is."""
    idx, far = [], []
    for k, (a, b) in enumerate(zip(stops, stops[1:])):
        i, p = cube.route(a, b)
        keep = np.ones(len(i), bool) if k == 0 else p > 0.11
        idx.append(i[keep]), far.append(p[keep] + k)
    return np.concatenate(idx), np.concatenate(far).astype(np.float32)


def setup(cube):
    g, p, c = Place(cube), cube.xyz, cube.corner_xyz
    glass = np.flatnonzero((p[:, 0] < -0.72) & (p[:, 2] > 0.72) & (p[:, 1] < 1.0))
    d = ball(p - c[SPONGE], 0.0)
    sponge = np.flatnonzero(d < 1.25)
    q = p[sponge] * 17
    holes = np.sin(q[:, 0] + 2 * np.sin(q[:, 1] * .6)) + np.sin(q[:, 1] * 1.2 + q[:, 2]) + np.sin(q[:, 2] * 1.1 - q[:, 0] * .5)
    idx, far = trail(cube, (JAR, SPONGE))
    strip = g.run[idx]
    thin = np.isin(strip, np.unique(strip)[::3]) & (far > 0.2) & (far < 0.76)
    clouds = [trail(cube, w) for w in ((1, 5, 7, 3), (0, 4, 6, 2))]
    candles = []
    for k in WICKS:
        i = np.flatnonzero((np.abs(p[:, 0] - c[k, 0]) < 0.34) & (np.abs(p[:, 2] - c[k, 2]) < 0.34) & (p[:, 1] > 0.35))
        candles.append((i, p[i, 1], np.abs(p[i][:, [0, 2]] - c[k][[0, 2]]).sum(axis=1)))
    top = np.flatnonzero(p[:, 1] > 1.2)
    return {"hero": Hero("lead", 420, 1250), "score": Score(), "at": g,
            "glass": glass, "gy": p[glass, 1], "glane": g.lane[glass], "zinc": ball(p[glass] - c[JAR], 0.0) < 0.33,
            "sponge": sponge, "sp": p[sponge], "sd": d[sponge], "solid": 0.18 + 0.82 * (holes > -0.45),
            "gas": idx[thin], "gfar": far[thin], "candles": candles, "top": top, "tx": g.x[top], "tz": g.z[top],
            "aims": {a: (*trail(cube, a), trail(cube, [k ^ 2 for k in a])[0]) for one in AIMS.values() for way in one for a in way},
            "cloud": np.concatenate([w[0] for w in clouds]), "cfar": np.concatenate([w[1] for w in clouds]),
            "cdim": np.concatenate([np.full(len(w[0]), v, np.float32) for w, v in zip(clouds, (1.0, 0.45))]),
            "reach": d.astype(np.float32), "rolls": [], "spits": [], "sheets": [],
            "puffs": [], "grains": [], "phase": 0.0, "heat": 0.0, "burn": False, "jet": 0.0, "kickback": 0.0,
            "level": 0.3, "fizz": 0.0, "clock": 0.0, "shot": 0, "wick": np.zeros(4), "calm": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        [st[k].clear() for k in ("puffs", "grains", "rolls", "spits", "sheets")]
        st.update(burn=False, jet=0.0, phase=0.0, heat=0.0, wick=np.zeros(4))
    alive = min(1.0, 4 * f.energy)
    st["clock"] += beats

    # Is it alight? Only a drop does it, and only a breakdown puts it out.
    if s.drop:
        st.update(burn=True, jet=0.0, kickback=1.0, shot=0)
    if st["burn"] and s.since > 24 and s.drive < 0.35:
        st.update(burn=False, phase=0.0)
    burn = st["burn"]
    st["calm"] += ((s.drive < 0.4) - st["calm"]) * (1 - np.exp(-beats / 3))

    # The sponge warms over eight bars, never quite enough, and cools
    st["phase"] = (st["phase"] + beats) % 32
    warm = 0.12 + 0.62 * np.clip(st["phase"] / 27, 0, 1) ** 1.4 * (st["phase"] < 28.5)
    warm *= 0.45 + 0.55 * s.drive
    if s.togo < 16:
        warm = max(warm, 1 - s.togo / 20)
    warm = 1.0 if burn else warm
    st["heat"] += (warm - st["heat"]) * (1 - np.exp(-beats / (0.1 if s.since < 1 else 1.2)))
    heat = st["heat"]

    # --- the jar: water, a hard bright surface, zinc and its bubbles
    st["level"] += ((-0.45 if burn else 0.42 - 0.85 * heat) - st["level"]) * (1 - np.exp(-beats / 3))
    y, water = st["gy"], st["level"] + 0.42 * s.drive * ear.rumble + 0.012 * np.sin(st["clock"] * 0.7)
    st["fizz"] += beats * (0.35 + 0.5 * s.drive)
    under = y < water
    bubble = ((y * 3.2 - st["fizz"] * (0.7 + 0.6 * st["glane"]) + 7 * st["glane"]) % 1.0 < 0.13) & under
    lit = alive * (0.8 + 0.2 * ear.rumble)
    jar = c["water"] * (under * (0.58 + 0.30 * ear.rumble + 0.35 * burn * st["kickback"]) * lit)[:, None]
    jar += c["mint"] * (((np.abs(y - water) < 0.035) * 0.85 + bubble * (0.55 + 0.4 * ear.crack) + (np.abs(y - 0.92) < 0.03) * 0.5) * lit)[:, None]
    jar[st["zinc"]] = np.array([.42, .47, .50], np.float32) * lit * (0.55 + 0.45 * ear.thump)
    rgb[st["glass"]] += jar

    # --- the gas: a thread, with a puff for every kick
    if ear.kick and not burn:
        st["puffs"] = st["puffs"][-5:] + [0.12]
    st["puffs"] = [x + beats * 0.55 for x in st["puffs"] if x < 0.8]
    if not burn:
        far = st["gfar"]
        thread = 0.12 * ((far * 14 - st["clock"] * 1.5) % 1.0 < 0.55)
        for x in st["puffs"]:
            thread = np.maximum(thread, 0.75 * (np.abs(far - x) < 0.045))
        rgb[st["gas"]] += c["gas"] * (thread * alive)[:, None]

    # --- with the drums in: clouds of gas on the kicks, a shell of embers on the snares
    hush = np.clip((s.togo - 1) / 6, 0.15, 1)
    if s.drive > 0.4 and not burn:
        if ear.beat:
            st["rolls"] = st["rolls"][-4:] + [-0.1]
        if ear.snap:
            st["spits"] = st["spits"][-2:] + [0.0]
    st["rolls"] = [x + beats * 0.8 for x in st["rolls"] if x < 3.3]
    if st["rolls"]:
        far, puff = st["cfar"], 0.0
        for x in st["rolls"]:
            puff = np.maximum(puff, np.clip((0.15 - np.abs(far - x)) * 25, 0, 1) * (1.0 - 0.12 * max(x, 0)))
        curl = 0.45 + 0.55 * (np.sin(far * 34 - st["clock"] * 3) > -0.2)
        rgb[st["cloud"]] += c["gas"] * (0.85 * puff * curl * st["cdim"] * alive * hush)[:, None]
    st["spits"] = [x + beats for x in st["spits"] if x < 1.7]
    for x in st["spits"]:
        r = 0.5 + 1.5 * x ** 0.7
        shell = (np.abs(st["reach"] - r) < 0.13) * (1 - x / 1.7)
        rgb += (TINT[2] * (1 - x / 1.7) + TINT[1] * (x / 1.7)) * (0.9 * shell * alive * hush)[:, None]

    # --- alight: a sheet of cold flame runs out through the whole frame on every beat
    if burn and ear.beat and s.drive > 0.35:
        st["sheets"] = st["sheets"][-3:] + [0.0]
    st["sheets"] = [x + beats for x in st["sheets"] if x < 2.4]
    for x in st["sheets"]:
        behind = 0.3 + 1.95 * x - st["reach"]  # metres behind the front of it
        fade = 1 - x / 2.6
        flame = np.clip(behind * 30, 0, 1) * np.clip(1 - behind / 0.75, 0, 1) * fade
        rgb += c["lance"] * flame[:, None] + c["core"] * (0.7 * fade * ((behind > 0) & (behind < 0.09)))[:, None]

    # --- a breakdown: light off the water wanders over the top square
    if st["calm"] > 0.03:
        t = st["clock"] * 0.22
        web = np.abs(np.sin(3.1 * st["tx"] + t + 1.3 * np.sin(2.3 * st["tz"] - 0.7 * t)) + np.sin(3.7 * st["tz"] - 1.2 * t))
        rgb[st["top"]] += c["water"] * (np.clip(1 - web / 0.28, 0, 1) * 0.75 * st["calm"] * alive)[:, None]

    # --- candles, waiting from the second breakdown on
    if s.drops >= 1 and (s.drops > 1 or not burn):
        for n, (i, cy, off) in enumerate(st["candles"]):
            if s.drops > 1 and burn and s.since > 8 * n + 4:
                st["wick"][n] = min(1.0, st["wick"][n] + beats * 2)
            w = st["wick"][n]
            stub = c["wax"] * ((cy < 0.98) * (0.10 + 0.30 * w * np.clip((cy - 0.35) / 0.6, 0, 1)) * alive)[:, None]
            if w > 0:
                lean = 0.03 * np.sin(st["clock"] * 2.1 + 2 * n)
                fire = off < (0.40 + lean) * np.clip((1.40 - cy) / 0.36, 0, 1)
                stub += c["straw"] * ((cy >= 0.98) * fire * w * (0.72 + 0.2 * np.sin(st["clock"] * 1.3 + n) + 0.15 * h.level))[:, None]
            rgb[i] += stub

    # --- the lance
    st["kickback"] *= np.exp(-beats / 0.9)
    if burn and ear.snap:
        st["kickback"] = 1.0
        st["shot"] += 1
    reach = 1.0 if burn else 0.0
    st["jet"] += (reach - st["jet"]) * (1 - np.exp(-beats / (0.22 if reach else 1.0)))
    if st["jet"] > 0.02:
        ways = AIMS[2 if s.drops > 1 else 1][s.scene % 4]
        power = st["jet"] * (0.55 + 0.45 * s.storm)
        for n, way in enumerate(ways):
            i, far, above = st["aims"][way]
            mine = 1.0 if len(ways) == 1 or st["shot"] % len(ways) == n else 0.25
            whole = len(way) - 1
            length = whole * power * (0.70 + 0.30 * max(st["kickback"] * mine, 0.5 * ear.rumble))
            if s.since < 1:
                length = whole * min(1.0, s.since * 2.2)
            on = far < length
            knots = 0.62 + 0.38 * (np.abs((far * 7 - st["clock"] * 0.5) % 1.0 - 0.5) < 0.23)
            v = on * knots * (0.75 + 0.40 * mine)
            rgb[i] += c["lance"] * v[:, None]
            rgb[i] += c["core"] * (on * (far < 0.55 * length) * (0.45 + 0.55 * st["kickback"]) * mine * 0.8)[:, None]
            rgb[i] += c["straw"] * (on * (far > length - 0.09) * 1.0)[:, None]
            if len(above) == len(i) and whole == 1:  # and its cold reflection overhead
                rgb[above] += c["lance"] * (on * (knots > 0.9) * 0.55 * mine)[:, None]

    rgb *= s.light * (1 - 0.25 * h.shine)

    # --- the sponge, last and brightest: a hot grain for every note
    if h.note:
        pick = st["sp"][int(f.cube.rng.integers(len(st["sp"])))]
        st["grains"] = st["grains"][-5:] + [[0.0, ball(st["sp"] - pick, 0.0)]]
    hot = heat * (1.05 - 0.75 * st["sd"] / 1.25) + 0.10 * h.level
    for one in st["grains"]:
        one[0] += beats
        hot = hot + 0.65 * np.exp(-one[0] / 1.3) * (one[1] < 0.28)
    st["grains"] = [x for x in st["grains"] if x[0] < 6]
    hot = np.clip(hot, 0, 1)
    tint = np.stack([np.interp(hot, HEAT, TINT[:, k]) for k in range(3)], 1)
    size = st["sd"] < 0.62 + 0.60 * heat
    rgb[st["sponge"]] *= (1 - 0.8 * size)[:, None]
    rgb[st["sponge"]] += tint * (st["solid"] * size * alive * s.hero_light * (0.75 + 0.45 * h.level))[:, None]
