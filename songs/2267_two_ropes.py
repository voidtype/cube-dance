"""The riddle of the two ropes. One rope lies round the floor and a lone ember creeps along it. As the
filter closes both ends are alight and crawl towards each other, coughing up a puff of smoke for every
squelch. Where they meet there's a flash, and it lights the second rope overhead from its middle: pairs of
fire heads race apart along the top and down the posts, leaving red-hot rope that goes to char behind them.
Every time the weight comes back a different rope catches, and they always burn from the middle outwards."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Burnin'", "artist": "Daft Punk", "bpm": 124.52, "seconds": 413}
SWATCHES = {"char": "#3a0a02", "red": "#c81400", "flame": "#ff4a00", "gold": "#ffae30", "hot": "#fff0c4",
            "hemp": "#6b3a14"}
IN = 1.15  # the middle of the truss, in metres
EDGE = 2.3


def lay(xyz, points):
    """A rope through these points: how many edges along it every light is, 99 if it's not on it."""
    points = np.array(points, float) * IN
    near, along, gone = np.full(len(xyz), 0.33), np.full(len(xyz), 99.0), 0.0
    for a, b in zip(points[:-1], points[1:]):
        long = np.linalg.norm(b - a)
        t = np.clip((xyz - a) @ (b - a) / long**2, -0.12, 1.12)
        gap = np.linalg.norm(xyz - a - np.clip(t, 0, 1)[:, None] * (b - a), axis=1)
        closer = gap < near
        near[closer], along[closer] = gap[closer], (gone + t[closer] * long) / EDGE
        gone += long
    return along


def both(xyz, *ways):
    """A rope lit in the middle: the distance from there, whichever way it burns."""
    return np.min([lay(xyz, w) for w in ways], axis=0).astype(np.float32)


def setup(cube):
    p = cube.xyz
    fuse = lay(p, [(-1, -1, -1), (-1, -1, 1), (1, -1, 1), (1, -1, -1)]) - 1.5
    fuse[fuse > 50] = 99
    ropes = [
        # over the top of the front and down both posts
        both(p, [(0, 1, 1), (1, 1, 1), (1, -1, 1)], [(0, 1, 1), (-1, 1, 1), (-1, -1, 1)]),
        # two posts across from each other, from the waist up and down and then along the sides
        both(p, *[[(x, 0, x), (x, y, x), (x, y, -x)] for x in (-1, 1) for y in (-1, 1)]),
        # the crown, from the back to the front
        both(p, [(0, 1, -1), (1, 1, -1), (1, 1, 1), (0, 1, 1)], [(0, 1, -1), (-1, 1, -1), (-1, 1, 1), (0, 1, 1)]),
        # from the middle of both side rails overhead, down all four posts
        both(p, *[[(x, 1, 0), (x, 1, z), (x, -1, z)] for x in (-1, 1) for z in (-1, 1)]),
    ]
    ropes = [(np.flatnonzero(u < 3), u[u < 3]) for u in ropes]
    return {"hero": Hero("stab", 350, 1900), "score": Score(), "at": Place(cube), "xyz": p.T.astype(np.float32).copy(),
            "fuse": fuse.astype(np.float32), "on": np.abs(fuse) < 2, "ropes": ropes,
            "braid": np.where((fuse * 15 + 0.35 * p[:, 1]) % 1 < 0.45, 1.0, 0.12).astype(np.float32),
            "burn": False, "rest": False, "gap": 1.0, "crawl": 0.0, "met": 99.0, "meets": 0, "fires": [], "puffs": [],
            "flare": 0.0, "beat": 0}


def away(st, at):
    """Metres from every light to a point."""
    x, y, z = st["xyz"]
    dx, dy, dz = x - np.float32(at[0]), y - np.float32(at[1]), z - np.float32(at[2])
    return np.sqrt(dx * dx + dy * dy + dz * dz)


def fuse_at(v):
    """Where on the floor the fuse is, in metres."""
    v = float(np.clip(v, -1.5, 1.5))
    if abs(v) <= 0.5:
        return np.array([v * EDGE, -IN, IN], np.float32)
    return np.array([np.sign(v) * IN, -IN, IN - (abs(v) - 0.5) * EDGE], np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["fires"].clear(), st["puffs"].clear()
        st.update(burn=False, rest=False, gap=1.0, crawl=0.0, met=99.0, meets=0)

    # --- when the two embers meet ---
    st["met"] += beats
    st["rest"] = st["rest"] or s.calm > 10
    back = st["rest"] and ear.beat and ear.drive > 0.6 and s.togo > 9
    late = not st["burn"] and s.opened >= 224 and s.drive > 0.8 and ear.beat  # mixed in halfway
    if s.drop or (back or late) and st["met"] > 12:
        st.update(burn=True, rest=False, met=0.0, beat=0)
        st["meets"] += 1
        st["fires"] = []
    if st["burn"] and s.calm > 5 and st["met"] > 8:
        st.update(burn=False, gap=1.0, crawl=0.0)
    burn = st["burn"]
    st["flare"] = 1.0 if h.note else st["flare"] * np.exp(-beats / 0.35)

    # --- the first rope ---
    v, on = st["fuse"], st["on"]
    if burn:
        # it's used up: it only glows where it met, and goes out
        left = float(np.exp(-st["met"] / 2.5))
        heads = []
        if left > 0.02:
            rgb += c["red"] * (on * np.clip(1.4 - np.abs(v), 0, 1) * left * 0.8)[:, None]
    else:
        calm = s.drive < 0.5 and s.calm > 3
        pair = calm or s.opened >= 64
        st["crawl"] += beats / (96 if pair else 150)
        if calm:
            goal = max(0.12, 1 - st["crawl"])
            goal = min(goal, max(0.0, s.togo / 32)) if s.togo < 32 else goal
            st["gap"] += (goal - st["gap"]) * (1 - np.exp(-beats / 1.5))
        else:
            st["gap"] = 0.97 - st["crawl"] % 0.97  # used up, and another is laid
        g = st["gap"]
        heads = [-1.5 * g, 1.5 * g] if pair else [1.5 - 3 * (1 - g)]
        burnt = np.abs(v) - 1.5 * g if pair else v - heads[0]  # how far behind an ember
        behind = burnt > 0
        rgb += c["hemp"] * (on * ~behind * st["braid"] * 0.5 * alive)[:, None]
        # what's burnt glows at the ember, and again along its whole length on each kick
        hot = np.exp(-np.maximum(burnt, 0) / (0.22 + 0.16 * h.level))
        rgb += c["red"] * (on * behind * (0.85 * hot + 0.75 * ear.thump * s.drive * np.exp(-np.maximum(burnt, 0) / 0.9)) * alive)[:, None]

    # --- the ropes that burn from the middle ---
    if burn:
        turn = st["meets"] - 1 + s.scene if s.drops else st["meets"] - 1 + int(st["met"] // 32)
        which = [turn % 4] + ([(turn + 1) % 4] if st["meets"] > 1 and turn % 2 else [])
        if ear.beat and s.drive > 0.3 or s.drop or st["met"] == 0:
            if st["beat"] % 2 == 0:
                st["fires"] = st["fires"][-5:] + [[0.0, w, st["beat"] % 8 == 0] for w in which]
            st["beat"] += 1
        for fire in st["fires"]:
            fire[0] += beats
        st["fires"] = [x for x in st["fires"] if x[0] < 6]
        for w in {x[1] for x in st["fires"]}:
            idx, u = st["ropes"][w]
            body = np.zeros(len(idx), np.float32)
            tip = np.zeros(len(idx), np.float32)
            for age, one, big in st["fires"]:
                if one != w:
                    continue
                gone = np.float32(0.46 * age + 0.10 * (1 - np.exp(-3 * age))) - u
                long = np.float32((0.80 if big else 0.50) * (0.8 + 0.35 * ear.rumble))
                body = np.maximum(body, (gone > 0) * np.clip(1 - gone / long, 0, 1))
                tip = np.maximum(tip, np.clip(1.8 - np.abs(gone - 0.04) / 0.06, 0, 1))
            lick = 0.8 + 0.2 * np.sin(st["at"].grain[idx] * 40 + f.t * 5)
            rgb[idx] += ((c["red"] + (c["flame"] - c["red"]) * body[:, None]) * (np.sqrt(body) * lick * 1.25 * alive)[:, None]
                         + c["gold"] * (tip * (0.9 + 0.5 * h.level) * alive)[:, None])
        # the middle itself is struck by each kick
        for w in which:
            idx, u = st["ropes"][w]
            mid = np.clip(1.3 - u / (0.06 + 0.09 * ear.thump), 0, 1)
            rgb[idx] += c["flame"] * (mid * (0.25 + 0.75 * ear.thump) * alive)[:, None]

    # --- the flash where they met ---
    if st["met"] < 3:
        m = st["met"]
        far = away(st, fuse_at(0))
        ring = np.clip(1.5 - np.abs(far - 0.25 - 2.6 * m) / 0.16, 0, 1) * np.exp(-m / 1.0)
        rgb += c["gold"] * (ring + np.clip(1.5 - far / 0.8, 0, 1) * np.exp(-m / 0.5))[:, None]
    rgb *= s.light

    # --- the hero: embers flare, and cough up smoke that glows on whatever is above ---
    if h.note and heads:
        st["puffs"] = st["puffs"][-3:] + [[0.0, x, h.pitch] for x in heads]
    for puff in st["puffs"]:
        puff[0] += beats
    st["puffs"] = [x for x in st["puffs"] if x[0] < 2.6 and not burn]
    for age, x, pitch in st["puffs"]:
        at = fuse_at(x)
        at[1] += 0.2 + 1.05 * age
        size = 0.24 + 0.13 * age
        gap = away(st, at)
        puffed = np.clip((size - gap) / 0.05, 0, 1) * np.exp(-age / 1.7)
        rgb += (c["red"] + (c["gold"] - c["red"]) * pitch) * (puffed * 0.9 * alive * s.hero_light)[:, None]
    for x in heads:
        size = 0.07 + 0.07 * st["flare"]
        ember = on * np.clip(1.7 - np.abs(v - x) / size, 0, 1)
        rgb += (c["gold"] + (c["hot"] - c["gold"]) * st["flare"]) * (ember * (0.75 + 0.6 * st["flare"]) * alive * s.hero_light)[:, None]
