"""A tea break on a building site. The bass is the crew: when it plays, work gets done.

Knocking on: a spirit level lies along one rail in a dark cube, its bubble shoved about by the bass.
Break: two blue hammocks swing out of step from opposite top rails, a tea bag dunks on one post, and on
the post across from it a kettle heats from the bottom, blue to red to white, bubbles racing up it until
steam jets along the top. The switch clicks, it goes dark, and it's back to work in hi-vis.
Work: every bass note swings a steel girder into one more edge, landing hot yellow and cooling to rust.
Then a wrecking ball swings through the frame, a crane slews from corner to corner and the bass runs its
load up and down the post, and hazard tape is wound round the lot. No two shifts start alike: four posts,
then a roof, then one whole side with its twin slammed up opposite, then a roof on two legs. Later shifts
weld in arc blue, and the ball smashes a standing frame. If work runs on into a chorus the site is cleared
first: one load creeps up one post while its counterweight comes down another.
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
    hoist = max(posts, key=lambda i: mid[i][2] + 0.5 * mid[i][0])
    counter = max(posts, key=lambda i: np.linalg.norm(mid[i] - mid[hoist]))
    left = [i for i, m in enumerate(mid) if m[0] < -0.8]
    right = [i for i, m in enumerate(mid) if m[0] > 0.8]
    # What each shift stands up on the beat of the drop. The rest follows two beats later.
    first = [posts, high, right, high + [hoist, counter]]
    then = [high, posts, left, [i for i in posts if i not in (hoist, counter)]]
    # The post at one end of each rail, for the plumb line
    plumb = {i: min(posts, key=lambda q: np.linalg.norm((mid[q] - mid[i])[[0, 2]]) + 0.01 * q) for i in rails}
    return {"first": first, "then": then, "hoist": hoist, "counter": counter, "plumb": plumb, "hero": Hero("bass", 60, 260), "score": Score(), "at": at, "xyz": np.array(cube.xyz, np.float32),
            "along": along, "edges": edges, "slung": slung, "rails": rails, "kettle": kettle, "tea": tea,
            "posts": posts, "last": 99.0,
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

    def glow(amount, colour):  # the same for the whole cube, touching only what's lit
        lit = np.flatnonzero(amount)
        rgb[lit] += np.multiply.outer(amount[lit], colour)

    st["age"] += db
    st["last"] += db
    clearing = work > 0 and s.togo < 26 and s.since > 20  # a chorus is coming with no break before it
    if s.drop:  # the whole gang at once, and never the same lift twice running
        st["age"][:] = 99.0
        lift = (s.drops - 1) % 4
        st["age"][st["then"][lift]] = -2.0
        st["age"][st["first"][lift]] = 0.15
        st["way"][st["posts"]], st["last"] = -1 if lift % 2 else 1, 0.0
    if h.note or ear.beat and st["last"] > 0.9:
        st["last"] = 0.0
        st["count"] += 1
        if s.since > 3.5 and not clearing:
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
        which = st["rails"][(s.opened // 16 * 3) % 8]
        rail = st["edges"][which]
        a = along[rail]
        st["bubble"] += (0.62 * st["push"] - st["bubble"]) * (1 - np.exp(-db / 0.3))
        glass = np.abs(a) < 0.8
        marks = np.abs(np.abs(a) - 0.24) < 0.025
        spot = np.abs(a - st["bubble"]) < 0.15
        add(rail, c["level"], rest * alive * (0.1 * glass * ~marks + spot))
        add(rail, c["steam"], rest * alive * 0.6 * marks)
        if s.opened >= 16:  # then the plumb line comes out: every bass note lets the bob drop and it's reeled in
            post = st["edges"][st["plumb"][which]]
            bob = 0.7 - 1.45 * abs(st["push"])
            add(post, c["cone"], rest * alive * (np.abs(along[post] - bob) < 0.1))
            add(post, c["level"], rest * alive * 0.1 * (along[post] > bob + 0.1))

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
            glow(away * 0.75 * (g.y > 0.9) * (jet < reach) * puff, c["steam"])
    else:
        st["heat"] = 0.0

    # --- back to work -----------------------------------------------------------
    if work > 0.02:
        shift = SHIFTS[(max(1, s.drops) - 1) % 3]
        job = shift[s.scene % 4]
        late = s.drops > 1
        punch = work * (0.45 + 0.55 * h.level)
        if clearing:
            # The site is cleared. The load goes up a notch on every beat, and the counterweight comes down.
            gone = np.clip(1 - (s.togo - 1) / 25, 0, 1)
            notch = (np.floor(gone * 25) + min(1.0, (gone * 25 % 1) * 3)) / 25
            for e, y, tint in ((st["hoist"], -0.8 + 1.6 * notch, c["hivis"]),
                               (st["counter"], 0.8 - 1.6 * notch, c["arc"])):
                i = st["edges"][e]
                add(i, tint, work * (0.7 + 0.3 * h.level) * (np.abs(along[i] - y) < 0.17))
                add(i, c["rust"], work * 0.3 * (along[i] > y + 0.2))
        elif job == "ball":
            # A two-bar pendulum. It's quickest through the middle and hangs at each side.
            sw = np.sin(TAU * s.since / 8)
            reach = 1.45 * sw
            across = s.scene // 4 % 2
            where = np.array([reach, -0.95 + 0.5 * sw * sw, 0.0])
            where[2] = 0.75 * np.cos(TAU * s.since / 16)
            if across:
                where = where[[2, 1, 0]]
            d = ball(xyz - where.astype(np.float32), 1.3 + 0.2 * h.level)
            within = inside(d)
            if late:  # legs and floor left standing. The ball goes through it, and turns what it hits to arc blue
                lattice = ((along * 4) % 1 < 0.6) & (np.abs(along) < 0.92) & (g.y < 0.86)
                glow(work * 0.3 * lattice * (1 - within), c["rust"])
                glow(punch * within * lattice, c["arc"])
            else:
                glow(punch * within, c["cone"] * 0.8)
            glow(work * skin(d, 0.16), c["hivis"])
            # the pulley it hangs from, running along the top
            glow(work * (g.y > 0.8) * (np.abs(xyz[:, 2 if across else 0] - reach * 0.8) < 0.1),
                                     c["hivis"])
            side = 1 if sw > 0 else -1
            if abs(sw) > 0.93 and side != st["side"]:
                st["side"], st["hit"] = side, 1.0
            st["hit"] *= np.exp(-db / 0.8)
            wall = xyz[:, 2 if across else 0] * st["side"]
            crack = (wall > 1.1) & (g.y > 0) & ((g.lane * 7 + along * 3) % 1 < 0.4)
            glow(work * st["hit"] * crack, c["arc"] if late else c["steam"])
        elif job == "crane":
            # It stops over a corner every bar, and the bass runs the load up and down that post
            goal = np.floor(s.since / 4) + np.clip((s.since % 4) / 1.2, 0, 1) ** 0.6
            q = turned(xyz, (goal * (-1 if s.scene // 4 % 2 else 1) + 0.5) * TAU / 4)
            arm = np.abs(q[:, 2]) < 0.5
            jib = arm & (q[:, 0] > 0) & (g.y > 0.86)
            mast = (np.abs(q[:, 2]) < 0.3) & (q[:, 0] < 0) & (g.y < 0.86)
            y = 0.7 - 1.5 * h.level
            hook = arm & (q[:, 0] > 1.2)
            glow(work * jib, c["hivis"])
            glow(work * 0.35 * (mast & ((g.y * 4) % 1 < 0.6)), c["rust"])
            load = box(q - np.array([1.8, y, 0], np.float32), 0.6, 0.36, 0.6)
            glow(work * inside(load), c["arc"] if late else c["cone"])
            glow(work * 0.22 * (hook & (xyz[:, 1] > y + 0.4) & (g.y < 0.86)), c["hivis"])
        elif job == "tape":
            st["wound"] += (st["wind"] - st["wound"]) * (1 - np.exp(-db / 0.12))
            slope = -0.55 if s.scene // 4 % 2 else 0.32  # the next time round it's wound steeper, the other way
            turn = (g.around + slope * g.y - st["wound"]) % 1
            strip = turn < 0.3
            bars = (g.around * 12 + g.y * 3) % 1 < 0.55
            glow(punch * strip * bars, c["hivis"])
            glow(work * (turn < 0.035), c["arc"] if late else c["cone"])
            if late:  # a second roll goes round the other way, and burns white-blue where the two cross
                back = (g.around - slope * g.y + st["wound"]) % 1 < 0.14
                glow(work * back * np.where(strip, 1.0, 0.75), c["cone"])
                rgb[back & strip] = work * c["arc"]
        # Every shift starts by putting the frame up
        if (job == "girders" or s.since < 6) and not clearing:
            for e in np.flatnonzero((st["age"] >= 0) & (st["age"] < 3.6)):
                i, age = st["edges"][e], st["age"][e]
                a = along[i] * st["way"][e]
                there = a < -1 + 2.1 * min(1, age / 0.3)
                web = (a * 4) % 1 < 0.72 if age > 1.2 else True     # the lattice shows as it cools
                heat = np.exp(-max(0, age - 0.5) / 1.1)
                # The lift on the beat is all hi-vis; from the second shift its answer comes in arc blue
                cold = e in st["then"][(s.drops - 1) % 4] if s.since < 3.5 + age else e % 3 == 0
                first = c["arc"] if late and cold else c["hivis"]
                tint = c["rust"] + (first - c["rust"]) * heat
                add(i, tint, work * there * web * (0.55 + 0.45 * heat) * min(1, 2 * (3.6 - age)))
        # One corner welded on each snare
        glow(work * (0.0 if clearing else 0.9) * st["weld"] * (g.gaps[:, st["spot"]] < 0.05 + 0.13 * st["weld"]), c["arc"])
    rgb *= s.light
    np.clip(rgb, 0, 1, out=rgb)
