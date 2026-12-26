"""A plumber in the cellar. A red dot hops along dim blue brickwork round the floor, and at every post it
jumps the whole height of the cube to knock its head on a block, so gold coins spin out along the ceiling.
The famous tune is coins too: one for every note.

At the drop fat green pipes slam down all four posts and swallow it, and it comes out upside down: the
bricks are on the ceiling, it runs along them twice as fast and jumps down at the floor, and the tune's
coins fall up. Every eight bars is another level: the ceiling, a maze of pipes it shoots through, fireballs
bouncing round after it, and the brick staircase with the pole at the end. The breakdown is the plumber
alone with a small light. In the second drop its brother runs the other way.
"""
import numpy as np

from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ed Solo - Mario Underground DnB (Extended Mix)", "artist": "", "bpm": 175.04, "seconds": 182}
SWATCHES = {"red": "#ff1408", "face": "#ffc890", "brick": "#1450d8", "gold": "#ffb400", "shine": "#fff2b0",
            "pipe": "#00b83a", "lip": "#7dff90", "fire": "#ff5a00", "brother": "#e8ffe8"}
RING = [5, 4, 0, 1]  # corners on the floor, in walking order; + 2 is the one above


def setup(cube):
    x, y, z = cube.xyz.T
    ring = np.zeros(cube.n)
    side = np.full(cube.n, -1)
    for i in range(4):
        for up in (0, 2):
            idx, u = cube.route(RING[i] + up, RING[(i + 1) % 4] + up)
            ring[idx], side[idx] = i + u, i
    rail = np.asarray(cube.rails) & (side >= 0)
    row = (np.abs(y) > 1.18).astype(int)
    mortar = (ring * 7 + 0.5 * row) % 1.0
    post = [cube.route(c, c + 2) for c in RING]
    return {
        "hero": Hero("lead", 300, 1400), "score": Score(), "xyz": cube.xyz.astype(np.float32), "y": y,
        "ring": ring, "brick": (rail * (np.abs(mortar - 0.5) < 0.38)).astype(np.float32), "low": y < 0, "post": post,
        "corner": np.asarray(cube.corner_xyz), "block": np.zeros(8), "coins": [], "walk": 0.0, "slot": 0,
        "hit": -1, "flow": 0.0, "trail": [], "bump": 0.0, "torch": 0.0,
    }


def hopping(st, clock, speed, flip, way=1):
    """Where the plumber is: three running hops along a side, then one great leap at the post."""
    k = clock * speed + 0.5
    leg, k = int(k // 4), k % 4
    here, there = (st["corner"][RING[(way * (leg + j)) % 4]] for j in (0, 1))
    if k < 3:
        at = here + (there - here) * (k / 3)
        lift, top = 0.26 * abs(np.sin(np.pi * k)), None
    else:
        j = k - 3
        at, lift = there.copy(), 2.6 * 4 * j * (1 - j)
        top = (RING[(way * (leg + 1)) % 4] + (0 if flip else 2), leg) if j >= 0.5 else None
    at = at.copy()
    at[1] = (1.3 - lift) if flip else (-1.3 + lift)
    return at, top


def through(st, clock):
    """Up one pipe, along the ceiling, down the next, along the floor. A side a beat."""
    leg, k = int(clock // 1), clock % 1
    c = [RING[((leg + j) // 2) % 4] for j in (0, 1)]
    up = [2 if (leg + j) % 4 in (1, 2) else 0 for j in (0, 1)]
    a, b = st["corner"][c[0] + up[0]], st["corner"][c[1] + up[1]]
    return a + (b - a) * k, (leg // 2) % 4 if c[0] == c[1] else -1


def figure(st, rgb, at, size, skin, core, much):
    d = np.sqrt(np.square(st["xyz"] - at.astype(np.float32)).sum(axis=1))
    rgb += np.outer(np.clip((size - d) / 0.03, 0, 1) * much, skin)
    rgb += np.outer(np.clip((size * 0.45 - d) / 0.03, 0, 1) * much * 0.8, core)
    return d


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = min(f.dt / s.span, 0.5)
    if f.discontinuity:
        st["coins"].clear(), st["trail"].clear()
    alive = min(1.0, 0.3 + 3 * f.energy)
    storm = s.storm > 0.6
    late = s.drops >= 2 or bool(f.track and f.track.duration and s.drops and f.track.elapsed > 0.55 * f.track.duration)
    calm = s.drive < 0.4 and s.calm > 4 and not storm
    scene = s.scene % 4 if storm else -1
    st["walk"] += beats
    if ear.beat:  # keep his feet on the beat
        st["walk"] += 0.6 * (round(st["walk"]) - st["walk"])
        st["bump"] = 1.0
    if s.drop:
        st["walk"], st["hit"] = 0.0, -1
        st["trail"].clear(), st["coins"].clear()
    st["bump"] *= np.exp(-beats / 0.35)
    st["block"] *= np.exp(-beats / 0.7)
    st["flow"] += beats * (0.6 + 1.2 * ear.rumble)
    st["torch"] += (calm - st["torch"]) * (1 - np.exp(-beats / 1.0))
    y, walk = st["y"], st["walk"]

    # --- where he is ---
    inside = -1
    top = None
    speed = 0.5 if calm else 2.0 if storm else 1.0
    if scene == 1:
        him, inside = through(st, walk * (2 if late else 1))
    elif scene == 3:  # up the stairs, then down the pole
        k = walk % 8
        step = min(3, int(k // 1.5))
        him = st["corner"][RING[step]].copy()
        him[1] = -1.3 + 0.62 * (step + 1) + 0.35 * abs(np.sin(np.pi * k / 1.5)) if k < 6 else 1.25 - 2.5 * (k - 6) / 2
    else:
        him, top = hopping(st, walk, speed, storm)
    if top and top[1] != st["hit"]:  # knocked his head on a block
        st["hit"] = top[1]
        st["block"][top[0]] = 1.0
        i = RING.index(top[0] & 5)
        level = top[0] & 2
        for other in (RING[(i + 1) % 4], RING[(i - 1) % 4]):
            st["coins"].append([0.0, (top[0], other + level), 0.5, 1.7])
    if h.note:  # the tune: one coin a note
        st["slot"] += 1
        n = st["slot"]
        if storm:
            a = RING[(n * 3) % 4]
            st["coins"].append([0.0, (a, a + 2), 0.55, 1.8])
        else:
            i = (n // 4) % 4
            st["coins"].append([0.0, (RING[i] + 2, RING[(i + 1) % 4] + 2), (n % 4 + 0.5) / 4, 0.0])
    st["coins"] = st["coins"][-10:]

    # --- the bricks: under his feet, brightest where he lands ---
    ground = ~st["low"] if storm else st["low"]
    if scene == 3:
        k = walk % 8
        for i, (idx, u) in enumerate(st["post"]):
            up = np.clip(k * 1.0 - 1.5 * i + 0.6, 0, 1) * (i + 1) * 0.238
            stone = (u < up) & ((u * 12.6) % 1.0 > 0.18)
            rgb[idx] += c["brick"] * (stone * (0.42 + 0.35 * st["bump"]))[:, None]
        idx, u = st["post"][3]
        rgb[idx] += c["shine"] * ((u > 0.952) * 0.8 * (k > 5.5))[:, None]
    base = 0.13 * (1 - st["torch"]) + 0.05 * st["bump"]
    near = np.clip(1 - np.sqrt(np.square(st["xyz"] - him.astype(np.float32)).sum(axis=1)) / 0.95, 0, 1)
    if scene != 1:
        rgb += np.outer(st["brick"] * ground * alive * (base + near * (0.55 + 0.45 * st["bump"])), c["brick"])

    # --- the pipes ---
    if storm:
        if s.since < 4:  # all four slam down, and stay for a bar
            tall = np.clip((s.since + 0.15) / 0.5, 0, 1)
            pipes = [(i, 1.0, tall) for i in range(4)]
        elif scene == 1:
            pipes = [(i, 1.0 if i == inside else 0.22, 1.0) for i in range(4)]
        elif scene == 3:
            pipes = []
        else:
            pipes = [((int(walk // 8) + 2 * j) % 4, 0.8, 1.0) for j in range(1 + (late and scene == 0))]
        for i, much, tall in pipes:
            idx, u = st["post"][i]
            shown = u > 1 - tall
            gulp = ((u * 2 - st["flow"]) % 1.0 < 0.38) * ear.rumble  # the bass goes down it in lumps
            lip = (u > 0.885) | (np.abs(u - (1 - tall)) < 0.05)
            rgb[idx] += c["pipe"] * (shown * much * (0.42 + 0.60 * gulp))[:, None] + c["lip"] * (shown * lip * much * 0.45)[:, None]

    # --- fireballs ---
    if scene == 2:
        for i in range(4 if late else 3):
            r = (walk * 0.4 + i * 1.33) % 4
            a, b = st["corner"][RING[int(r)]], st["corner"][RING[(int(r) + 1) % 4]]
            ball = a + (b - a) * (r % 1)
            ball[1] = -1.3 + 1.1 * abs(np.sin(np.pi * (walk / 2 + 0.25 * i)))
            figure(st, rgb, ball, 0.34, c["fire"], c["shine"], 0.95)

    # --- blocks and coins ---
    for i in np.flatnonzero(st["block"] > 0.03):
        rgb[f.cube.corner[i]] += c["gold"] * st["block"][i] + c["shine"] * 0.6 * st["block"][i] ** 3
    if not storm and not calm and s.drive > 0.4:  # the next block waits up there
        ahead = RING[(int((walk + 0.5) // 4) + 1) % 4] + 2
        rgb[f.cube.corner[ahead]] += c["gold"] * (0.16 + 0.10 * st["bump"])
    rgb *= s.light
    left = []
    for coin in st["coins"]:
        coin[0] += beats
        age, (a, b), start, pace = coin
        life = 1.5 if not pace else 2.0
        if age >= life:
            continue
        left.append(coin)
        idx, u = f.cube.route(a, b)
        at = start + pace * age * 0.36 if pace and start < 0.5 else (age / 1.8 if pace and start > 0.5 else start + 0.0)
        if pace and start == 0.5:
            at = 0.10 + age * 0.5
        turn = abs(np.cos(np.pi * age * 1.5))  # spinning: wide, then edge on
        d = np.abs(u - at)
        fade = min(1.0, (life - age) / 0.5) * alive * s.hero_light
        rgb[idx] += c["gold"] * (np.clip((0.018 + 0.062 * turn - d) / 0.008, 0, 1) * fade * 1.0)[:, None]
        rgb[idx] += c["shine"] * (np.clip((0.022 - d) / 0.008, 0, 1) * fade * 0.8)[:, None]
    st["coins"] = left

    # --- him, and his brother ---
    hidden = s.drop or s.since < 1.0  # swallowed
    if not hidden:
        st["trail"] = (st["trail"] + [him])[-5:]
        for j, was in enumerate(st["trail"][:-1:2]):
            figure(st, rgb, was, 0.17, c["red"], c["red"], (0.18 + 0.15 * j) * s.hero_light)
        figure(st, rgb, him, 0.27, c["red"], c["face"], 1.15 * alive * s.hero_light)
        if late and storm and scene in (0, 2):
            bro, _ = hopping(st, walk + 2, 2.0, scene == 0, -1)
            figure(st, rgb, bro, 0.27, c["brother"], c["pipe"], 0.9 * alive * s.hero_light)
