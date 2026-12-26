"""A cloud chamber on a school bench. A cold black box with patches of mist along its floor, and out of nowhere fine
white threads scratch across the front, some straight along an edge, some curling up a post, each one gone to fluff
in a beat or two. The drop sets a speck of radium in one front corner and it blooms like a dandelion in pale lilac:
hard filaments with white seeds at their tips, blown off by every kick. It moves corner as the song goes on, and
later there are two of them, burning white wherever one grows through the other."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "8946538_Hello Clouds_(Ardalan Remix)", "artist": "", "bpm": 124, "seconds": 345}
SWATCHES = {"mist": "#1f5f86", "thread": "#e6f3ff", "lilac": "#a06cff", "deep": "#5a22d0", "radium": "#e4ff9a"}
CORNERS = (1, 7, 5, 3)  # the four at the front: low left, high right, low right, high left
FRONT = ((1, 5), (7, 3), (5, 7), (3, 1), (3, 7), (5, 1), (1, 3), (7, 5))
SIDES = ((5, 4), (1, 0), (7, 6), (3, 2), (2, 6), (6, 4), (0, 2))


def setup(cube):
    g = Place(cube)
    flowers = {}
    for k in CORNERS:
        way = cube.xyz - cube.corner_xyz[k]
        far = np.linalg.norm(way, axis=1) + 1e-6
        a = np.arctan2(way[:, 0], way[:, 2])
        b = np.arcsin(np.clip(way[:, 1] / far, -1, 1))
        cell = (np.floor(a * 11).astype(int) * 131 + np.floor(b * 11).astype(int) * 57) % 997
        luck = cube.rng.random(997)[cell].astype(np.float32)
        gap = g.gaps[:, k].astype(np.float32)
        luck[gap < 0.17] = 0.2  # the heart is whole
        flowers[k] = gap, luck
    curls = {}
    for k in CORNERS[:]:  # how far round each front post, for the spirals
        x, _, z = cube.corner_xyz[k]
        near = np.flatnonzero((np.abs(g.x - np.sign(x)) < 0.32) & (g.z > 0.68))
        turn = np.arctan2(cube.xyz[near, 0] - x * 0.88, cube.xyz[near, 2] - z * 0.88) / (2 * np.pi)
        curls[k] = near, g.up[near].astype(np.float32), turn.astype(np.float32)
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "at": g, "flowers": flowers, "curls": curls,
            "grain": g.grain, "fine": g.lane, "low": np.flatnonzero(g.up < 0.20), "threads": [], "seeds": [], "size": 0.0, "puff": 0.0,
            "drift": 0.0, "count": 0, "place": 0, "was": 0, "bloom": 0.0, "wait": 0.0}


def hard(d, half, soft=0.03):
    return np.clip((half - np.abs(d)) / soft + 0.5, 0, 1)


def render(f, rgb):
    st, g, h, c = f.state, f.state["at"], f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    if f.discontinuity:
        st["threads"].clear(), st["seeds"].clear()
    alive = min(1.0, 4 * f.energy)
    # The speck is only put in once the song has dropped, or has been going for a good while
    ready = s.drops > 0 or s.opened >= 64
    goal = float(ready and (s.storm > 0.5 or s.since < 16 or s.drive > 0.7))
    st["bloom"] = float(st["bloom"] + (goal - st["bloom"]) * (1 - np.exp(-beats / (0.25 if goal else 1.5))))
    bloom = st["bloom"]
    hush = 1.0 if goal else 1 / (1 + max(0.0, s.calm - 4) / 14)  # the box goes darker the longer it waits

    # Mist: slow patches along the floor, stirred by the bass
    st["drift"] += beats * (0.10 + 0.25 * ear.rumble)
    low, d = st["low"], st["drift"]
    wave = np.sin(3.1 * g.x[low] + 2.3 * g.z[low] + d) + np.sin(5.3 * g.z[low] - 4.1 * g.x[low] - 1.7 * d)
    patch = np.clip((wave - 0.35 + 0.5 * ear.rumble) * 5, 0, 1) * (g.up[low] < 0.09 + 0.05 * np.sin(4 * g.x[low] + 2 * d))
    rgb[low] += c["mist"] * (patch * (0.42 + 0.4 * ear.rumble) * alive * (0.35 + 0.65 * hush) * (1 - 0.4 * bloom))[:, None]

    # The dandelion
    if ear.kick or ear.beat:
        st["puff"] = 1.0
    st["puff"] *= float(np.exp(-beats / 0.4))
    place = (int(ear.beats) // 16) % 4 if ready else 0
    if s.drop or place != st["place"]:
        st["place"], st["size"] = place, 0.0
    st["size"] = float(st["size"] + (1 - st["size"]) * (1 - np.exp(-beats / 0.8)))
    if bloom > 0.02:
        twins = s.drops >= 2 or s.scene >= 4
        first = CORNERS[st["place"]]
        homes = (first, 8 - first) if twins else (first,)  # the second sits diagonally across the front
        reach = (0.20 + (0.80 if twins else 1.12) * st["size"] + 0.13 * st["puff"]) * bloom
        if (ear.beat or ear.kick) and st["wait"] <= 0 and st["size"] > 0.4:
            st["seeds"] = st["seeds"][-2:] + [[reach, float(rng.random()), homes]]
            st["wait"] = 0.6
        cover = 0
        for home in homes:
            gap, luck = st["flowers"][home]
            tip = reach * (0.72 + 0.56 * luck)
            hair = (gap < tip) * (luck < 0.74)
            fade = 1.05 - 0.45 * np.clip(gap / max(reach, 0.1), 0, 1)
            rgb += (c["lilac"] * (0.75 + 0.35 * st["puff"])) * (hair * fade * bloom)[:, None]
            seed = hard(gap - tip, 0.045) * (luck < 0.74)
            rgb += c["thread"] * (seed * bloom * (0.75 + 0.4 * st["puff"]))[:, None]
            speck = gap < 0.17 + 0.07 * st["puff"] + 0.05 * h.level
            rgb[speck] = c["radium"] * (bloom * (0.75 + 0.35 * st["puff"]))
            cover = cover + hair
        if twins:
            rgb[cover > 1] = c["thread"] * bloom
    st["wait"] -= beats
    for one in st["seeds"]:  # blown off by the kick, thinning as they go
        one[0] += beats * 0.95
        for home in one[2]:
            gap, luck = st["flowers"][home]
            off = (luck * 7 + one[1]) % 1.0
            fly = hard(gap - one[0] - 0.14 * off, 0.075) * (off < 0.55)
            rgb += c["lilac"] * (fly * max(0.0, 1.25 - 0.6 * one[0]) * max(bloom, 0.3))[:, None]
    st["seeds"] = [one for one in st["seeds"] if one[0] < 1.75]

    rgb *= s.light * (1 - 0.30 * h.shine)
    # The threads: out of nowhere, then fluff
    def scratch(kind, where, power):
        st["threads"] = st["threads"][-8:] + [[0.0, kind, where, power, float(rng.random())]]

    if h.note or (ear.snap and h.since > 0.2):
        st["count"] += 1
        n = st["count"]
        if h.note and n % 3 == 0:
            scratch("curl", CORNERS[int(rng.integers(4))], 1.0)
        else:
            scratch("line", FRONT[int(rng.integers(8))], 1.0)
        if n % 2:
            scratch("line", SIDES[int(rng.integers(7))], 0.7)
    elif ear.beat and s.drive > 0.4 and not goal:
        scratch("line", FRONT[(3 * int(ear.beats)) % 8], 0.8)
    for one in st["threads"]:
        one[0] += beats
        age, kind, where, power, dice = one
        gone = max(0.0, age - 0.35) / 1.5
        if kind == "line":
            idx, along = f.cube.route(*where)
            head = age * 3.2
            drawn = (along < head) * (along > 0.25 * dice) * ((st["fine"][idx] + dice) % 1.0 < 0.5)
        else:
            idx, up, turn = st["curls"][where]
            head = age * 2.0
            y = up if where in (1, 5) else 1 - up
            drawn = (y < head) * ((y * 4.5 - turn + dice) % 1.0 < 0.36)
            along = y
        fluff = st["grain"][idx] > 1.15 * gone  # it breaks into specks and is gone
        hot = np.clip(1 - np.abs(head - along) * 6, 0, 1)
        level = drawn * fluff * (0.95 * np.exp(-1.3 * gone) + 0.3 * hot) * power * alive * s.hero_light * (0.45 + 0.55 * hush)
        level = level * (1 - 0.45 * bloom)  # the flower outshines them
        rgb[idx] = np.maximum(rgb[idx], c["thread"] * level[:, None])
    st["threads"] = [one for one in st["threads"] if one[0] < 1.85]
