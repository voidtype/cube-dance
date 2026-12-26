"""Rock candy on a string. Four threads hang down the posts into a jar of warm syrup. For a long time
there is only a grain, then a square-shouldered crust of peach and clear sugar that climbs the threads
and gets fatter with every trumpet note, its lumps clicking together on the snare. The trumpet itself is
one lump lit hot from inside. A breakdown takes it back to a single stick in the dark.

The drop heaves all four sticks out of the jar, enormous and dripping, and they dunk in pairs. Halfway
through every scene somebody bites a corner off, and the crumbs fall. In the second drop the sticks are
held sideways, like corn on the cob: the crust jumps from the posts to the rails and slides along them.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Life Is Good (Technimatic Remix)", "artist": "Ephemerals/Wolfgang Valbrun/Technimatic", "bpm": 174, "seconds": 263}
SWATCHES = {"peach": "#ff7a45", "sugar": "#ffe9dc", "apricot": "#ff4a12", "syrup": "#c04a00", "blush": "#ff8f86"}
PITCH = 0.47   # metres of stick for each lump
SLOTS = 10


def setup(cube):
    at, rng = Place(cube), cube.rng
    xyz = cube.xyz.astype(np.float32)
    ways = []
    for axis in (1, 0, 2):  # the sticks can stand up, or lie along x or z
        b, c = [k for k in range(3) if k != axis]
        l1, l2 = np.abs(xyz[:, b]) - 1.175, np.abs(xyz[:, c]) - 1.175
        stick = (xyz[:, b] > 0) * 2 + (xyz[:, c] > 0)
        lean = np.array([0.30, -0.24, -0.34, 0.27], np.float32)[stick]
        ways.append({"along": xyz[:, axis] + lean * (l1 - 0.6 * l2), "stick": stick,
                     "wide": np.maximum(np.abs(l1), np.abs(l2)).astype(np.float32),
                     "facet": ((l1 > 0) * 2 + ((l1 > 0) ^ (l2 > 0))).astype(np.float32)})
    ax, az = np.abs(xyz[:, 0]), np.abs(xyz[:, 2])
    return {
        "hero": Hero("voice", 330, 1400), "score": Score(), "at": at, "ways": ways, "xyz": xyz,
        "thread": at.post & (ax > 1.31) & (az > 1.2),
        "kind": rng.integers(0, 3, (4, SLOTS)), "half": rng.uniform(0.38, 0.47, (4, SLOTS)).astype(np.float32),
        "fat": rng.uniform(0.8, 1.35, (4, SLOTS)).astype(np.float32), "turn": rng.uniform(0, 6.28, (4, SLOTS)).astype(np.float32),
        "grown": 0.0, "lift": np.zeros(4, np.float32), "roll": 0.0, "slow": 0.0, "place": 0, "hot": np.zeros((4, SLOTS), np.float32),
        "bite": 0.0, "bitten": False, "crumbs": 9.0, "who": 7, "calm": 0.0,
    }


def render(f, rgb):
    st, c, xyz = f.state, f.colour, f.state["xyz"]
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(grown=0.0, bite=0.0, bitten=False, crumbs=9.0, calm=0.0)
        st["lift"][:] = 0
        st["hot"][:] = 0
    alive = min(1.0, 3 * f.energy)
    big = min(1.0, max(0.0, s.storm * 1.4 - 0.4)) if s.drops else 0.0
    out = big > 0.3
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))
    st["calm"] = ease(st["calm"], float(s.calm > 6), 4)
    st["slow"] += beats
    st["roll"] += beats * (0.20 + 0.25 * big)

    # Sugar only grows while there is music. A breakdown melts most of it
    if out:
        st["grown"] = 1.0
    elif s.drops and s.calm > 6 and s.togo > 40:
        st["grown"] = ease(st["grown"], 0.16, 8)
    else:
        st["grown"] = min(1.0, st["grown"] + alive * (0.0055 * beats + 0.009 * h.note))
    grown = st["grown"]
    lay = 0 if not out else (0, 0, 2, 0)[s.scene % 4] if s.drops % 2 else (1, 2, 1, 0)[s.scene % 4]
    way = st["ways"][lay]
    stick = way["stick"]

    # --- where the sticks are: down in the jar, or heaved out and dunked in pairs
    turn = int(s.since // 4) % 2 if s.since < 900 else 0
    pair = np.array([0, 1, 1, 0]) == turn
    goal = np.where(pair, 0.95, 0.30) if out else np.zeros(4)
    if out and s.since < 8:
        goal = np.full(4, 0.72)
    if lay and out:
        goal = np.where(pair, 0.34, -0.34)
    st["lift"] += ((goal - st["lift"]) * (1 - np.exp(-beats / 0.55))).astype(np.float32)

    # --- which lump each light is in, and where in it
    u = (way["along"] - st["lift"][stick] + 1.42) / PITCH
    if lay:
        u += 2
    slot = np.floor(u).astype(int)
    v = u - slot - 0.5
    ok = (slot >= 0) & (slot < SLOTS)
    slot = np.clip(slot, 0, SLOTS - 1)
    click = 0.13 * ear.crack * (0.4 + 0.6 * s.drive)  # neighbours knock together on the snare
    v -= np.where(slot % 2, -click, click)
    top = 1.0 + 4.6 * grown if not out else 99.0  # how far up the thread it has got
    fat = (0.07 + 0.30 * grown) if not out else 0.42 + 0.30 * np.exp(-s.since / 3) + 0.05 * ear.thump
    wide = way["wide"] / (fat * st["fat"][stick, slot])
    young = np.clip(top - slot, 0, 1)
    size = st["half"][stick, slot] * (0.25 + 0.75 * min(1.0, grown * 1.6)) * young
    if not out:  # in the jar the lone front stick is always ahead of the others
        size = size * np.where(stick == 3, 1.0, np.clip(grown * 5 - 0.5 - 0.35 * stick, 0, 1)) * np.where(stick == 3, 1, 1 - st["calm"] * (s.drops > 0))
    body = np.clip((size - np.abs(v)) * 14, 0, 1) * np.clip((1 - wide) * 9, 0, 1) * ok
    rim = body * (size - np.abs(v) < 0.07)  # the square shoulder

    # --- the bite: a corner goes, and stays gone until the next scene
    half = s.since % 32 if s.since < 900 else 0
    want = out and half > 15.8
    if want and not st["bitten"]:
        st["who"], st["crumbs"] = (7, 2, 5, 3)[s.scene % 4], 0.0
    st["bitten"] = want
    st["bite"] = ease(st["bite"], float(want), 0.12)
    st["crumbs"] += beats
    teeth = 0
    if st["bite"] > 0.02:
        mouth = f.cube.corner_xyz[st["who"]]
        gap = np.sqrt(np.square(xyz - mouth).sum(1))
        edge = 1.12 * st["bite"] + 0.07 * np.abs(np.sin(9 * (xyz[:, 0] - xyz[:, 2] + 0.6 * xyz[:, 1])))
        left = gap > edge
        teeth = left * np.clip(1 - (gap - edge) / 0.13, 0, 1) * (body + 0.3 * at.post)
        body, rim = body * left, rim * left

    white, warm = np.zeros(at.n, np.float32), np.zeros(at.n, np.float32)

    # --- light through sugar: each lump has facets that turn in and out of the light
    kind = st["kind"][stick, slot]
    shine = np.cos(way["facet"] * np.pi / 2 + st["turn"][stick, slot] + 2.0 * st["roll"])
    facet = np.clip(0.62 + 0.8 * shine, 0.10, 1.0)
    glow = body * facet * (0.55 + 0.30 * big + 0.22 * big * ear.thump)
    glow = glow * (alive * (1 - 0.35 * h.shine))
    warm += glow * (kind == 0)
    white += glow * 0.62 * (kind == 1)
    white += rim * (kind != 2) * facet * alive * (0.28 + 0.30 * big)
    if st["bite"] > 0.02:
        white += teeth * (0.35 + 0.9 * np.exp(-st["crumbs"] / 2))

    # --- the jar: thread, syrup skin, drips
    y = xyz[:, 1]
    if lay == 0:
        thread = st["thread"] * (0.13 + 0.10 * (1 - big)) * (1 - 0.6 * st["calm"] * (at.quarter != 0))
        white += thread * alive * (body < 0.1)
    level = -1.12 + 0.10 * st["calm"] + 0.05 * np.sin(1.4 * xyz[:, 0] + 0.35 * st["slow"]) + 0.05 * np.sin(1.7 * xyz[:, 2] - 0.27 * st["slow"])
    under = y < level
    lap = np.clip(np.sin(1.5 * at.x - 1.1 * at.z + 0.19 * st["slow"]) * 3 - 1.7, 0, 1)  # one slow gleam on the syrup
    rgb += (glow * (kind == 2))[:, None] * c["apricot"] + (under * alive * (0.09 + 0.45 * lap * (1 - 0.5 * big)))[:, None] * c["syrup"]
    warm += (np.abs(y - level) < 0.03) * alive * 0.5
    if out and lay == 0:
        for k in range(3):
            fall = (s.since * 0.5 + k / 3) % 1.0
            foot = st["lift"][stick] - 1.40
            drop_y = foot - 2.2 * fall * fall
            near = (np.abs(y - drop_y) < 0.05 + 0.06 * fall) & (way["wide"] < 0.2)
            warm += near * 0.95 * (y < foot)
    if st["crumbs"] < 5:  # crumbs of the bite, tumbling down that corner's post
        mouth = f.cube.corner_xyz[st["who"]]
        beside = np.hypot(xyz[:, 0] - mouth[0], xyz[:, 2] - mouth[2]) < 0.35
        for k in range(5):
            t = max(0.0, st["crumbs"] - 0.25 * k)
            white += beside * (np.abs(y - (1.1 - 0.35 * t * t)) < 0.055) * (at.lane > 0.18 * k) * (t > 0) * 1.0
    rgb += white[:, None] * c["sugar"] + warm[:, None] * c["peach"]
    rgb *= s.light

    # --- the trumpet: one lump at a time, lit from inside
    st["hot"] *= np.exp(-beats / (2.2 if h.on else 0.6))
    if h.note:
        st["place"] += 1
        reach = 8 if out else max(1, int(top))
        n = st["place"] * 3 % (reach + (reach % 3 == 0))
        if out:
            st["hot"][:] *= 0.35
            for k in range(4):
                st["hot"][k, (n + (2 if lay else 0) + 2 * (k % 2)) % SLOTS] = 1.0
        else:
            st["hot"][:] *= 0.35
            st["hot"][3 if st["calm"] > 0.5 or grown < 0.3 else (3, 1, 2, 0)[st["place"] // 3 % 4], n % SLOTS] = 1.0
    hot = st["hot"][stick, slot] * ok
    reach = np.clip((1.25 - wide) * 7, 0, 1) if out or grown > 0.4 else (way["wide"] < 0.2)
    lump = hot * reach * (np.abs(v) < np.maximum(size, 0.2) + 0.05)
    if st["bite"] > 0.02:
        lump = lump * left
    rgb += (c["sugar"] * 1.0 + c["peach"] * 0.25) * (lump * alive * s.hero_light)[:, None]
