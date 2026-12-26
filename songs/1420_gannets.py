"""Gannets over a shoal. Hard white crosses wheel round the roof, and each note folds one into a
spear that drops straight down a post, bursts through the waterline at the waist and leaves a
chalk column of bubbles in the jade below. At the drop the whole flock folds at once, a volley down
all four posts into a silver ball of fish that splits in two, runs round the floor and closes again.
The second time you are under the water: it's at the roof, and the ball turns round you.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "07. Noisia;Bensley;The Upbeats - Halcyon (Bensley Remix)", "artist": "", "bpm": 172.0,
        "seconds": 248}
SWATCHES = {"white": "#f6fbff", "jade": "#008a66", "deep": "#003f4a", "chalk": "#b9e6dc", "silver": "#86aee8",
            "beak": "#ffc873"}
POSTS = (1, 5, 4, 0)  # corners at the whole numbers of the way round
BIRDS = 6


def setup(cube):
    g = Place(cube)
    x, z = g.x, g.z
    front = np.abs(z) >= np.abs(x)
    u = np.where(front, np.where(z > 0, (x + 1) / 2, 2 + (1 - x) / 2),
                 np.where(x > 0, 1 + (1 - z) / 2, 3 + (z + 1) / 2)) % 4
    columns = []
    for c in POSTS:
        there = cube.corner_xyz[c]
        off = np.hypot(cube.xyz[:, 0] - there[0], cube.xyz[:, 2] - there[2])
        idx = np.flatnonzero((off < 0.34) & (g.post | g.corner))
        columns.append((idx, g.up[idx].astype(np.float32), off[idx].astype(np.float32),
                        g.grain[idx].astype(np.float32)))
    roof = np.flatnonzero(g.y > 0.72)
    low = np.flatnonzero(~g.post & (g.y < 0))
    return {"hero": Hero("lead", 300, 1300), "score": Score(), "xyz": tuple(cube.xyz.T.astype(np.float32).copy()), "from": 0.0,
            "grain": g.grain, "columns": columns, "trail": [np.zeros(len(c[0]), np.float32) for c in columns],
            "roof": (roof, u[roof].astype(np.float32), g.up[roof].astype(np.float32)),
            "low": (low, u[low].astype(np.float32)),
            "bird": np.arange(BIRDS) * 4 / BIRDS, "away": np.zeros(BIRDS), "darts": [], "splash": [9.0] * 4,
            "sea": 0.5, "swim": 0.0, "home": 1.0, "apart": 0.0, "bubble": 0.0, "shoal": 0.0, "flap": 0.0,
            "wait": 0.0}


def way(at):
    """A place on the square, 0-4 going round, as x and z from -1 to 1."""
    at = float(at) % 4
    side, k = int(at), at % 1 * 2 - 1
    return ((k, 1), (1, -k), (-k, -1), (-1, k))[side]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, float(f.dt / s.span)
    if f.discontinuity:
        st["darts"].clear()
        st["away"][:] = 0
        for t in st["trail"]:
            t[:] = 0
        st.update(shoal=0.0, sea=0.5)
    alive = min(1.0, 3 * f.energy)
    thump, drive = float(ear.thump), float(s.drive)

    def ease(name, to, over):
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / over)))
        return st[name]

    song = f.track if f.track and f.track.phrase else None
    storm = s.storm > 0.6 or s.since < 24 or bool(song and song.phrase.kind == "chorus" and s.drops and f.energy > 0.3)
    below = s.drops >= 2 and storm
    scene = (((0, 2, 1, 3) if s.drops >= 2 else (0, 1, 2, 3))[s.scene % 4]) if storm else -1
    sea = ease("sea", 0.93 if below else 0.5, 1.2)
    ease("shoal", 1.0 if storm else 0.0, 0.15 if storm else 3.0)
    ease("flap", 1.0 if h.on else 0.0, 0.08 if h.on else 0.5)
    st["wait"] += beats

    # --- who folds, and when ---------------------------------------------------------
    def dive(post):
        there = np.flatnonzero(st["away"] <= 0)
        if len(there):
            gap = np.abs((st["bird"][there] - post + 2) % 4 - 2)
            st["away"][there[int(gap.argmin())]] = 5.0
        st["darts"] = st["darts"][-9:] + [[post, 0.0, 1.1]]
        st["wait"] = 0.0

    if s.drop:
        st["darts"].clear()
        for k in range(4):
            dive(k)
        for dart in st["darts"]:
            dart[1] = 0.35  # already falling as the beat lands
        st["from"] = st["swim"]
    elif scene == 0:  # the volley: all four, then across and across
        if ear.beat and s.since > 0.6:
            if s.since < 3.5:
                for k in range(4):
                    dive(k)
            else:
                k = ear.beats % 2
                dive(k), dive(k + 2)
    elif scene == 1:  # one after another round the frame, running the shoal down
        if ear.beat:
            dive(ear.beats % 4)
    elif scene == 2:  # they wait. Only the notes send them
        if h.note and st["wait"] > 0.9 or ear.beat and ear.beats % 4 == 0:
            dive(int(f.cube.rng.integers(4)))
    elif scene == 3:
        if ear.beat and ear.beats % 4 == 0:
            k = ear.beats // 4 % 2
            dive(k), dive(k + 2)
    elif h.note and st["wait"] > 1.8 or ear.beat and st["wait"] > 7.5:
        there = np.flatnonzero(st["away"] <= 0)
        dive(int(round(float(st["bird"][there[0]]))) % 4 if len(there) else 0)

    # --- the sea -----------------------------------------------------------------------
    st["bubble"] += beats * 0.20
    st["swim"] += beats * (0.10 if scene != 1 else 0.25)
    low, lu = st["low"]
    net = (np.sin(lu * 9.42 + st["swim"] * 5) + np.sin(lu * 15.7 - st["swim"] * 7) > 1.05).astype(np.float32)
    rgb[low] += c["deep"] * (net * alive * (0.55 + 0.35 * thump * drive))[:, None]
    fade = float(np.exp(-beats / 2.6))
    for k, (idx, y, off, grain) in enumerate(st["columns"]):
        trail = st["trail"][k]
        trail *= fade
        depth = sea - y
        lines = (np.sin(y * 50 + 2.2 * np.sin(st["swim"] * 4 + k) + st["swim"] * 6) > 0.72) * (depth > 0)
        rgb[idx] += c["jade"] * (lines * alive * (0.45 + 0.35 * thump * drive))[:, None]
        st["splash"][k] += beats
        age = st["splash"][k]
        # The waterline, and the crown each bird throws up from it
        crown = 0.17 * float(np.sin(np.pi * min(age / 1.4, 1.0))) * (0.3 + 0.7 * grain) if age < 1.4 else 0.0
        skin = (depth > -0.012 - crown) & (depth < 0.012)
        rgb[idx] += c["chalk"] * (skin * alive * (0.95 if age < 1.4 else 0.6))[:, None]
        for dart in st["darts"]:
            if dart[0] == k:
                nose = 1.0 - 1.05 * (dart[1] / 1.1) ** 1.7
                tip = nose + off * 0.45
                body = (y > tip) & (y < tip + 0.24)
                wake = (y > tip + 0.1) & (y < tip + 0.5) & (depth > 0)
                trail[wake] = 1.0
                if nose < sea <= dart[2]:
                    st["splash"][k] = 0.0
                dart[2] = nose
                rgb[idx[body]] = 0
                rgb[idx[body]] += c["white"] * 1.1
        rise = y * 13 - st["bubble"] * 6 + grain * 0.7
        beads = (rise - np.floor(rise) < 0.42) * trail * (depth > 0)
        rgb[idx] += c["chalk"] * (beads * 0.75)[:, None]
    for dart in st["darts"]:
        dart[1] += beats
    st["darts"] = [d for d in st["darts"] if d[1] < 1.5]

    # --- the shoal: a ball that splits, runs and closes --------------------------------
    if st["shoal"] > 0.03:
        turn = s.since % 16 / 16 if s.since < 900 else 0.0
        apart = 1.0 - float(np.cos(2 * np.pi * turn))          # 0 together, 2 on the far side
        if scene == 1:
            apart = 0.35 * thump
        home = 1.0 + (st["swim"] - st["from"]) * (1.0 if scene == 1 else 0.6)
        if scene == 2:                                         # the ball becomes a turning wheel
            centres = [home + j * 4 / 3 for j in range(3)]
            size = 0.55
        else:
            centres = [home - apart, home + apart]
            size = 0.78 + 0.10 * thump
        for j, at in enumerate(centres):
            x, z = way(at)
            height = -1.05 + (1.15 + 0.95 * np.sin(st["swim"] * 3 + 2.1 * j) if below else 0.12)
            px, py, pz = st["xyz"]
            px, py, pz = px - x * 1.2, py - float(height), pz - z * 1.2
            d = px * px + 1.3 * py * py + pz * pz
            fish = np.flatnonzero(d < size * size)
            g = (st["grain"][fish] * 7 + 4.5 * st["swim"]) % 1.0
            rgb[fish] *= 0.3
            rgb[fish] += c["silver"] * (((g < 0.60) * 0.60 + (g < 0.14) * 0.7) * st["shoal"])[:, None]

    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the birds, last and brightest ----------------------------------------------------
    st["away"] = np.maximum(0, st["away"] - beats)
    st["bird"] = (st["bird"] + beats * (0.085 + 0.07 * drive + 0.05 * (scene == 3))) % 4
    count = BIRDS if storm or s.drops else min(BIRDS, 2 + s.opened // 24)
    roof, u, up = st["roof"]
    glow = np.zeros(len(roof), np.float32)
    beat_wing = 0.16 + 0.07 * st["flap"] + (0.05 * float(np.sin(f.t * 5)) if scene == 3 else 0.0)
    for b in range(count):
        if st["away"][b] > 0:
            continue
        d = np.abs(u - float(st["bird"][b]))
        d = np.minimum(d, 4 - d)
        wings = (d < beat_wing) & (up > 0.90)
        body = (d < 0.035) | (d < 0.11) & (up < 0.96) & (up > 0.80)
        glow = np.maximum(glow, np.maximum(wings * (0.60 + 0.5 * st["flap"]), body * 1.1))
    on = np.flatnonzero(glow)
    rgb[roof[on]] = c["white"] * (glow[on] * alive * float(s.hero_light) * (0.75 if below else 1.0))[:, None]
