"""A bloodhound on a scent. A rust-coloured trail winds round and round the truss tubes along a closed walk over
eight edges, but only in cold, broken patches. One pale nose works along it, snuffling forward and back, warming
what it finds; at each corner it loses the line, casts about down an edge that isn't on the trail, and comes back.
In a breakdown the trail goes cold blue and the hound sits on a corner, calling out thin slow rings of sound.
The drop is the bay: a hard shell of sound bursts from the hound's mouth, the trail lights end to end, and it
tears along it. Then the pack joins, then only paw prints, then the quarry is treed on one post."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "Bass Tracker", "artist": "Isaac Maya", "bpm": 175, "seconds": 207}
SWATCHES = {"rust": "#c23a06", "hot": "#ff7a10", "nose": "#ffe6c0", "cold": "#16407a", "fox": "#ff0a1e"}
WALK = (0, 1, 3, 2, 6, 7, 5, 4)  # corners in trail order, and round again
OFF = (0, 2, 4, 6)               # the four edges not on it join these places in the walk to others


def setup(cube):
    n = cube.n
    u, twist, on = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, bool)
    xyz = cube.xyz.astype(np.float32)
    for k in range(8):
        a, b = WALK[k], WALK[(k + 1) % 8]
        idx, along = cube.route(a, b)
        u[idx], on[idx] = k + along, True
        axis = {4: 0, 2: 1, 1: 2}[a ^ b]
        side = [j for j in range(3) if j != axis]
        p = xyz[idx][:, side]
        mid = (p.max(axis=0) + p.min(axis=0)) / 2
        twist[idx] = np.arctan2(p[:, 1] - mid[1], p[:, 0] - mid[0]) / (2 * np.pi)
    spot = cube.rng.random(8 * 12)  # where the scent has held, in twelfths of an edge
    return {"hero": Hero("bass", 50, 280), "score": Score(), "at": Place(cube), "xyz": xyz,
            "u": u, "twist": twist, "on": on, "spot": (spot < 0.42)[(u * 12).astype(int) % 96] & on,
            "half": np.asarray(cube.corner_xyz, np.float32) * 0.9, "warm": np.zeros(n, np.float32),
            "leg": 0, "gone": 0.0, "cast": False, "head": 0.0, "run": 0.0, "bays": [], "hush": 9.0,
            "wind": 0.0, "cold": 0.0, "paws": [], "shown": 0.0, "sit": 0.0, "up": False}


def place(st, u):
    """Metres, for a place along the walk."""
    k = int(np.floor(u)) % 8
    a, b = st["half"][WALK[k]], st["half"][WALK[(k + 1) % 8]]
    return a + (b - a) * (u - np.floor(u))


def dot(st, at, size):
    d = np.sqrt(np.square(st["xyz"] - at).sum(axis=1))
    return np.clip((size - d) * 14, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, span = s.ear, f.dt, s.span
    beats = dt / span
    u, on = st["u"], st["on"]
    alive = min(1.0, 3 * f.energy)
    was = st["up"]
    storm = st["up"] = s.storm > (0.35 if was else 0.6)
    go = s.drop or storm and not was  # the drop, or the weight coming back after a hush
    if f.discontinuity:
        st["warm"][:] = 0
        st["bays"].clear(), st["paws"].clear()
    st["hush"] += beats
    st["wind"] += beats * (0.55 if storm else 0.06)
    calm = s.drive < 0.4 and not storm
    st["cold"] += (float(calm) - st["cold"]) * (1 - np.exp(-beats / 3))
    wave = np.cos(2 * np.pi * (st["twist"] + 1.5 * u - st["wind"]))  # the line winds round the tube
    line = np.clip((wave - (-0.25 if storm else 0.35)) * 6, 0, 1) * on

    if not storm:
        # --- nose down: along an edge, then lost at the corner, casting about, then on again
        old = st["head"]
        st["gone"] += beats * (0.35 if calm else 1.0)
        g = st["gone"]
        if not st["cast"]:
            snuffle = 0.055 * np.sin(2 * np.pi * g / 2)
            st["head"] = st["leg"] + min(1.0, g / 8) + snuffle * np.clip((8 - g) / 2, 0, 1) * min(1, g)
            nose = place(st, st["head"])
            if g >= 8:
                st["cast"], st["gone"] = True, 0.0
        else:
            corner = WALK[(st["leg"] + 1) % 8]
            here = st["half"][corner]
            ways = {corner ^ WALK[st["leg"] % 8], corner ^ WALK[(st["leg"] + 2) % 8]}
            away = st["half"][corner ^ ({1, 2, 4} - ways).pop()]
            out = 0.32 * np.sin(np.pi * min(g / 3, 1)) + 0.62 * np.sin(np.pi * np.clip((g - 3) / 5, 0, 1))
            nose = here + (away - here) * out
            if g >= 8:
                st["cast"], st["gone"], st["leg"] = False, 0.0, (st["leg"] + 1) % 8
        lost = st["cast"]
        # what it has found stays warm for a while
        near = dot(st, nose, 0.34)
        if not lost:
            st["warm"] = np.maximum(st["warm"], near * on)
        st["warm"] *= np.exp(-beats / 14)
        cold = st["cold"]
        old_scent = st["spot"] * line * (0.24 + 0.16 * ear.air)
        tint = c["rust"] * (1 - cold) + c["cold"] * 1.5 * cold
        rgb += tint * (old_scent * alive)[:, None]
        rgb += c["hot"] * (st["warm"] * line * (0.5 + 0.35 * ear.thump * s.drive) * alive)[:, None]
        rgb *= s.light
        # the hound: a pale nose, breathing in with the hats
        sniff = 0.17 + 0.05 * np.sin(np.pi * g * 2) + 0.05 * h.level
        rgb += c["nose"] * (dot(st, nose, sniff + 0.05) * alive * s.hero_light)[:, None]
        if calm and h.note and st["hush"] > 4:  # a far-off call
            st["bays"].append([0.0, nose.copy(), 0.45])
            st["hush"] = 0.0
        st["run"] = st["head"]
    else:
        # --- the bay
        if go:
            st["bays"] = [[0.0, place(st, st["run"]).copy(), 1.3]]
            st["shown"], st["hush"] = 0.0, 0.0
        scene = s.scene % 4 if s.drops < 2 else (1, 3, 0, 2)[s.scene % 4]
        st["shown"] += beats
        quick = (0.75, 0.6, 0.5, 0.5)[scene] * (1 if s.drops < 2 else -1)
        st["run"] = (st["run"] + beats * quick * (0.7 + 0.6 * h.level)) % 8
        way = np.sign(quick)
        behind = ((st["run"] - u) * way) % 8  # how far back along the trail
        rgb *= 0
        lit = np.clip((st["shown"] * 4 - np.minimum(behind, 8 - behind)) * 6, 0, 1)  # races out both ways
        throb = 0.45 + 0.55 * h.level
        if scene == 0:  # the whole line alight, waves of scent streaming to the hound
            flow = 0.35 + 0.65 * ((behind * 1.5 + 2 * st["wind"]) % 1.0 < 0.5)
            rgb += c["rust"] * (line * lit * flow * throb * 1.35 * alive)[:, None]
            tail = np.clip(1 - behind / 1.6, 0, 1) ** 1.5 * on
            rgb += c["hot"] * (tail * line * 1.3 * alive)[:, None]
            heads = [st["run"]]
        elif scene == 1:  # the pack: four abreast in line, only the ground under them alight
            gap = behind % 2.0
            rgb += c["hot"] * (np.clip(1 - gap / 0.95, 0, 1) * on * np.maximum(line, gap < 0.12) * 1.1 * alive)[:, None]
            rgb += c["rust"] * (line * st["spot"] * 0.3 * alive)[:, None]
            heads = [st["run"] - way * 2 * k for k in range(4)]
        elif scene == 2:  # paw prints: left, right, left, landing ahead of two hounds you can't see
            if ear.beat or ear.snap:
                st["leg"] = (st["leg"] + 1) % 8
                st["paws"] = st["paws"][-9:] + [[0.0, (st["paws"][-1][1] + 0.42 * way) % 8 if st["paws"] else st["run"], st["leg"] % 2]]
            for paw in st["paws"]:
                paw[0] += beats
                off = np.abs((u - paw[1] + 2) % 4 - 2)
                half = (st["twist"] > 0) == bool(paw[2])
                print_ = (off < 0.17) & half & on
                glow = np.exp(-paw[0] / 3.5)
                rgb[print_] += (c["nose"] * np.exp(-paw[0] / 0.3) + c["hot"] * glow) * alive
            heads = []
        else:  # treed: the trail drains up to one post, the pack circles its foot
            post = st["half"][2]
            flat = np.hypot(st["xyz"][:, 0] - post[0], st["xyz"][:, 2] - post[2])
            rings = ((flat + st["wind"] * 0.9) % 0.65 < 0.3) & (st["xyz"][:, 1] < -1.0) & (flat > 0.3)
            rgb += c["rust"] * (rings * throb * 1.4 * alive)[:, None]
            drain = line * ((flat * 1.1 + st["wind"] * 1.6) % 1.0 < 0.45) * (st["xyz"][:, 1] > -1.0)  # the scent runs to it
            rgb += c["rust"] * (drain * 0.8 * alive)[:, None]
            tree = flat < 0.42
            climb = -1.2 + 2.4 * (0.5 + 0.5 * np.sin(np.pi * ear.beats / 4 + 0.6 * h.level))
            st["sit"] += (climb - st["sit"]) * (1 - np.exp(-beats / 0.35))
            bark = np.abs((st["xyz"][:, 1] * 3 - st["wind"] * 3) % 1.0 - 0.5) < 0.18
            rgb += c["hot"] * (tree * bark * (st["xyz"][:, 1] < st["sit"] - 0.3) * throb * alive)[:, None]
            rgb += c["fox"] * (tree * (np.abs(st["xyz"][:, 1] - st["sit"]) < 0.17) * 1.5 * alive)[:, None]
            heads = []
        if s.drops >= 2 and scene == 1:  # the quarry, just ahead and slipping away on every bass note
            fox = st["run"] + way * (0.75 + 0.5 * h.level)
            rgb += c["fox"] * (dot(st, place(st, fox % 8), 0.3) * 1.5 * alive)[:, None]
        for k, q in enumerate(heads):
            rgb += c["nose"] * (dot(st, place(st, q % 8), 0.36) * 1.4 * alive)[:, None]
        if h.note and st["hush"] > (3.6 if scene in (0, 3) else 7.6):  # and it bays again
            mouth = st["half"][2] if scene == 3 else place(st, st["run"])
            st["bays"] = st["bays"][-2:] + [[0.0, mouth.copy(), 0.8]]
            st["hush"] = 0.0

    # --- sound leaving the hound's mouth: two hard shells, one close behind the other
    for bay in st["bays"]:
        bay[0] += beats
        far = np.sqrt(np.square(st["xyz"] - bay[1]).sum(axis=1))
        front = 0.25 + bay[0] * (1.7 if storm else 0.55)
        fade = np.clip(1.2 - front / 4.4, 0, 1) * bay[2]
        gap = front - far
        shell = (np.abs(gap) < (0.17 if storm else 0.08)) * 1.0 + 0.6 * (np.abs(gap - 0.5) < 0.07) * storm
        if bay[2] > 1:  # on the drop, black between the shell and the mouth until it has passed
            rgb *= np.where((far > front) & (front < 4.4), 0.0, 1.0)[:, None]
        rgb += (c["nose"] if storm else c["cold"] * 1.8) * (shell * fade * alive * s.hero_light)[:, None]
    st["bays"] = [b for b in st["bays"] if b[0] < (3.2 if storm else 8)]
