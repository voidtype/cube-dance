"""A tea break on a building site. The bass is the crew: when it plays, work gets done.

Knocking on: a spirit level lies along one rail in a dark cube, its bubble shoved about by the bass.
Break: two blue hammocks swing out of step from opposite top rails, a tea bag dunks on one post, and on
the post across from it a kettle heats from the bottom, blue to red to white, bubbles racing up it until
steam jets along the top. The switch clicks, it goes dark, and it's back to work in hi-vis.
Work: every bass note swings a steel girder into one more edge, landing hot yellow and cooling to rust.
Then a wrecking ball swings through the frame, a crane slews with its load, and hazard tape is wound
round the lot. The next shift hangs the roof first and lets its legs down, brings the ball or the crane
in early, and welds in cold arc blue.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score, ball, box, inside, skin, turned

API = 1
SONG = {"title": "Take A Break", "artist": "Loboski", "bpm": 174, "seconds": 201}
SWATCHES = {"hivis": "#ffd800", "cone": "#ff4a00", "rust": "#d62400", "arc": "#8fd0ff",
            "hammock": "#1238ff", "dusk": "#0a1470", "level": "#a8ff1e", "tea": "#ff8a24", "steam": "#e8f2ff"}
# The order the girders go up: never two neighbours in a row, so the frame seems to be thrown together
BUILD = [0, 8, 5, 11, 3, 7, 10, 1, 4, 9, 2, 6]
SHIFTS = [("girders", "ball", "crane", "tape"), ("ball", "tape", "girders", "crane"),
          ("crane", "girders", "tape", "ball")]


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    along = p[np.arange(cube.n), np.abs(p).argmin(axis=1)]  # -1 to 1 down whichever edge this is
    edges = [np.flatnonzero(at.edge == e) for e in range(12)]
    mid = [cube.xyz[e].mean(axis=0) for e in edges]
    high = [i for i, m in enumerate(mid) if m[1] > 0.8]
    slung = [i for i in high if abs(mid[i][2]) > 0.8]          # two top rails facing each other
    rails = [i for i, m in enumerate(mid) if abs(m[1]) > 0.8]
    posts = [i for i, m in enumerate(mid) if abs(m[1]) < 0.5]
    kettle = posts[0]
    tea = max(posts, key=lambda i: np.linalg.norm(mid[i] - mid[kettle]))
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": at, "xyz": np.array(cube.xyz, np.float32),
            "along": along, "edges": edges, "slung": slung, "rails": rails, "kettle": kettle, "tea": tea,
            "posts": posts, "tops": high, "last": 99.0,
            "spout": np.linalg.norm(cube.xyz - (mid[kettle] * [1, 0, 1] + [0, 1.3, 0]), axis=1),
            "beats": 0.0, "count": 0, "age": np.full(12, 99.0), "way": np.ones(12), "bubble": 0.0, "push": 0.0,
            "heat": 0.0, "boil": 0.0, "dunk": 0.0, "wound": 0.0, "wind": 0.0, "slew": 0.0, "weld": 0.0, "spot": 0,
            "hit": 0.0, "side": 1}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, xyz, along = s.ear, st["xyz"], st["along"]
    db = f.dt / s.span
    if f.discontinuity:
        st["age"][:] = 99.0
        st["heat"] = st["weld"] = st["hit"] = 0.0
    st["beats"] += db
    beat = st["beats"]
    work = float(np.clip((s.storm - 0.25) / 0.25, 0, 1)) if s.drops else 0.0
    rest = 1 - work
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)

    def add(where, colour, amount):
        rgb[where] += np.multiply.outer(amount, colour) if np.ndim(amount) else amount * colour

    st["age"] += db
    st["last"] += db
    if s.drop:  # the whole gang at once: four posts stood up, then the roof two beats later.
        # The next time the roof is craned in first and the legs are let down from it
        st["age"][:] = 99.0
        up = s.drops % 2
        st["age"][st["posts"]], st["age"][st["tops"]] = (0.0, -2.0) if up else (-2.0, 0.0)
        st["way"][st["posts"]], st["last"] = 1 if up else -1, 0.0
    if h.note or ear.beat and st["last"] > 0.9:
        st["last"] = 0.0
        st["count"] += 1
        if s.since > 3.5:
            for k in (0, 6):
                e = BUILD[(st["count"] + k) % 12]
                st["age"][e], st["way"][e] = 0.0, 1 if (st["count"] + k // 6) % 2 else -1
        st["push"] = 1.0 if st["count"] % 2 else -1.0
        st["dunk"], st["wind"] = 1.0, st["wind"] + 0.125
    st["push"] *= np.exp(-db / 1.5)
    st["dunk"] *= np.exp(-db / 0.7)
    if ear.snap:
        st["weld"], st["spot"] = 1.0, (st["spot"] + 3) % 8
    st["weld"] *= np.exp(-db / 0.35)

    # --- before the first shift: the spirit level ------------------------------
    if rest > 0.02 and not s.drops and s.calm < 6:
        rail = st["edges"][st["rails"][(s.opened // 16 * 3) % 8]]
        a = along[rail]
        st["bubble"] += (0.62 * st["push"] - st["bubble"]) * (1 - np.exp(-db / 0.3))
        glass = np.abs(a) < 0.8
        marks = np.abs(np.abs(a) - 0.24) < 0.025
        spot = np.abs(a - st["bubble"]) < 0.15
        add(rail, c["level"], rest * alive * (0.13 * glass * ~marks + 0.9 * spot))
        add(rail, c["steam"], rest * alive * 0.5 * marks)

    # --- the tea break ------------------------------------------------------------
    away = rest * (1.0 if s.drops else np.clip((s.calm - 4) / 4, 0, 1))
    if away > 0.02 or f.energy < 0.03:
        away = max(away, 0.4 * (f.energy < 0.03))
        for k, e in enumerate(st["slung"]):
            swing = 0.42 * np.sin(TAU * (beat / 16 + k / 2))
            i = st["edges"][e]
            off = np.abs(along[i] - swing)
            add(i, c["hammock"], away * (0.9 * np.clip((0.5 - off) / 0.06, 0, 1) * (1 - 0.7 * off)))
            # the ropes it hangs by, tight on the side it swings to
            add(i, c["dusk"], away * 0.5 * (np.abs(along[i]) > 0.8) * (1 + np.sign(along[i]) * swing))
        i = st["edges"][st["tea"]]
        bag = 0.25 - 0.75 * st["dunk"]
        add(i, c["tea"], away * (0.95 * (np.abs(along[i] - bag) < 0.12) + 0.16 * (along[i] > bag)
                                * (along[i] < 0.95) + 0.45 * (along[i] < -0.72)))
        near = np.clip(1 - s.togo / 32, 0, 1) if s.togo < 90 else np.clip(s.calm / 72, 0, 0.8)
        st["heat"] += (near - st["heat"]) * (1 - np.exp(-db / 2))
        heat = st["heat"]
        st["boil"] += db * (0.15 + 1.6 * heat * heat)
        i = st["edges"][st["kettle"]]
        up = (along[i] + 1) / 2
        hot = c["hammock"] + (c["cone"] - c["hammock"]) * min(1, 2 * heat)
        hot = hot + (c["steam"] - hot) * max(0, 2 * heat - 1)
        full = up < 0.12 + 0.88 * heat
        bubbles = (up * 5 - st["boil"] * 2) % 1 < 0.28
        add(i, hot, away * full * (0.18 + 0.8 * bubbles))
        jet = st["spout"]
        if heat > 0.6:  # steam, in puffs, along the rails away from the spout
            reach = (heat - 0.6) * 6.5
            puff = (jet * 1.6 - st["boil"] * 2) % 1 < 0.45
            rgb += np.multiply.outer(away * 0.75 * (g.y > 0.9) * (jet < reach) * puff, c["steam"])
    else:
        st["heat"] = 0.0

    # --- back to work -----------------------------------------------------------
    if work > 0.02:
        shift = SHIFTS[(max(1, s.drops) - 1) % 3]
        job = shift[s.scene % 4]
        late = s.drops > 1
        punch = work * (0.45 + 0.55 * h.level)
        if job == "ball":
            # A two-bar pendulum. It's quickest through the middle and hangs at each side.
            sw = np.sin(TAU * s.since / 8)
            reach = 1.45 * sw
            across = s.scene // 4 % 2
            where = np.array([reach, -0.95 + 0.5 * sw * sw, 0.0])
            where[2] = 0.75 * np.cos(TAU * s.since / 16)
            if across:
                where = where[[2, 1, 0]]
            d = ball(xyz - where.astype(np.float32), 1.12 + 0.12 * h.level)
            rgb += np.multiply.outer(punch * inside(d), c["cone"] * 0.8)
            rgb += np.multiply.outer(work * skin(d, 0.13), c["hivis"])
            side = 1 if sw > 0 else -1
            if abs(sw) > 0.93 and side != st["side"]:
                st["side"], st["hit"] = side, 1.0
            st["hit"] *= np.exp(-db / 0.8)
            wall = xyz[:, 2 if across else 0] * st["side"]
            crack = (wall > 1.1) & (g.y > 0) & ((g.lane * 7 + along * 3) % 1 < 0.4)
            rgb += np.multiply.outer(work * st["hit"] * crack, c["arc"] if late else c["steam"])
        elif job == "crane":
            goal = np.floor(s.since / 4) + np.clip((s.since % 4) / 1.2, 0, 1) ** 0.6
            yaw = goal * TAU * 3 / 16
            q = turned(xyz, yaw)
            jib = (np.abs(q[:, 2]) < 0.17) & (q[:, 0] > 0) & (g.y > 0.8)
            mast = (np.abs(q[:, 2]) < 0.17) & (q[:, 0] < 0) & (g.y > -0.2)
            rgb += np.multiply.outer(work * jib, c["hivis"])
            rgb += np.multiply.outer(work * 0.4 * mast, c["cone"])
            drop = 0.45 - 1.1 * h.level
            load = box(turned(xyz, yaw, at=(0, 0, 0)) - np.array([1.35, drop, 0], np.float32), 0.65, 0.33, 0.65)
            rgb += np.multiply.outer(punch * inside(load), c["arc"] if late else c["cone"])
        elif job == "tape":
            st["wound"] += (st["wind"] - st["wound"]) * (1 - np.exp(-db / 0.12))
            turn = (g.around + 0.32 * g.y - st["wound"]) % 1
            strip = turn < 0.3
            bars = (g.around * 12 + g.y * 3) % 1 < 0.55
            rgb += np.multiply.outer(punch * strip * bars, c["hivis"])
            rgb += np.multiply.outer(work * (turn < 0.035), c["arc"] if late else c["cone"])
        # Every shift starts by putting the frame up
        if job == "girders" or s.since < 6:
            for e in np.flatnonzero((st["age"] >= 0) & (st["age"] < 5)):
                i, age = st["edges"][e], st["age"][e]
                a = along[i] * st["way"][e]
                there = a < -1 + 2.1 * min(1, age / 0.3)
                web = (a * 4) % 1 < 0.72 if age > 1.2 else True     # the lattice shows as it cools
                heat = np.exp(-max(0, age - 0.5) / 1.1)
                first = c["arc"] if late and e % 3 == 0 else c["hivis"]
                tint = c["rust"] + (first - c["rust"]) * heat
                add(i, tint, work * there * web * (0.55 + 0.45 * heat) * min(1, 5 - age))
        # One corner welded on each snare
        rgb += np.multiply.outer(work * 0.9 * st["weld"] * (g.gaps[:, st["spot"]] < 0.05 + 0.13 * st["weld"]), c["arc"])
    rgb *= s.light
    np.clip(rgb, 0, 1, out=rgb)
