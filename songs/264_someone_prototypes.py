"""A flat-pack prototype. Parts are hard blocks of light with dark dowel holes that slide in from
outside along an edge, speed up, and stop dead with a click on the next beat.

Intro: a white dowel runs along an edge, drawing a dotted line, and a part follows it in. Before a
drop the floor is cleared: one part hurries from edge to edge, then nothing.
Drop one is built WRONG: a plywood table with a side missing, and a big red board jammed through it at
an angle, then a red lid that won't sit straight. Drop two is wrong another way: the table's upside down and a red crate drops on one corner
after another. Wood caught inside something red burns white. Breakdown: the drawing in blue, only
visible inside a sheet that slowly turns through the dark.
Then the rebuild, mint and square. Drop three clicks together, stands on a new side every bar, and two
halves close on the middle. Drop four slots two panels together, mint upright and plywood flat, white
where they cross, and ends with the table and both panels as one.
The lead is the hex key: each note tightens one corner joint, white, and a held note drives its bolts
out along the three edges that meet there.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, slab, turned

API = 1
SONG = {"title": "The Prototypes Remix", "artist": "Friction/McLean", "bpm": 174.0, "seconds": 258}
SWATCHES = {"ply": "#ff8a1e", "wrong": "#ff1236", "right": "#12ffa0", "ink": "#1c4bff", "bolt": "#f4f7ff"}
KNOBS = {"parts": Knob(1.0, 0.2, 1.5), "bolts": Knob(1.0, 0, 1.4)}
PADS = {"click": Pad("fire", "right"), "jam": Pad("fire", "wrong")}
PLY, WRONG, RIGHT, INK = range(4)
CORNERS = np.array([[1 if i & 4 else -1, 1 if i & 2 else -1, 1 if i & 1 else -1] for i in range(8)], float)


def setup(cube):
    edges = [(a, bit) for bit in (4, 2, 1) for a in range(8) if not a & bit]
    n = len(edges)
    return {
        "hero": Hero("lead", 300, 1100), "score": Score(),
        "xyz": np.asarray(cube.xyz, np.float32), "edges": edges,
        "routes": [cube.route(a, a ^ bit) for a, bit in edges],
        "start": np.full(n, -0.6), "goal": np.full(n, -0.6), "half": np.full(n, 0.3),
        "age": np.full(n, 9.0), "hue": np.zeros(n, int), "click": np.zeros(n), "queue": [],
        "n": 0, "torn": False, "tilt": np.zeros(3), "want": np.zeros(3), "drift": 0.0,
        "joint": 0, "hush": 0.0, "bolts": [], "shut": 9.0, "side": 0, "thump": 0.0,
        "lead": 0.0, "wait": 4, "spot": np.zeros(3), "corner": 0, "yaw": 0.785, "yaw_to": 0.785, "level": 0.0, "level_to": 0.0,
        "held": 0.0, "jam": False,  # a pad's table stays put for a bar, whatever the song is doing
        "bolt_routes": [[cube.route(c, c ^ bit) for bit in (4, 2, 1)] for c in range(8)],
    }


def where(st):
    """Each part speeds up as it slides, then stops dead."""
    return st["goal"] + (st["start"] - st["goal"]) * (1 - np.minimum(st["age"], 1) ** 2)


def send(st, e, goal, half, hue, side=None, landed=False):
    """Slide a part in from outside, or knock it along if it's already there."""
    now = where(st)[e]
    if side is not None and not -0.2 < now < 1.2:
        now = -half - 0.05 if side < 0 else 1.05 + half
    st["start"][e], st["goal"][e], st["half"][e], st["hue"][e] = now, goal, half, hue
    st["age"][e] = 1.0 if landed else 0.0
    st["click"][e] = 1.0 if landed else st["click"][e]


def pull(st, e):
    if -0.4 < st["goal"][e] < 1.4:
        now = where(st)[e]
        st["start"][e], st["age"][e] = now, 0.0
        st["goal"][e] = -0.6 if now < 0.5 else 1.6
    if e in st["queue"]:
        st["queue"].remove(e)


def table(st, rng, bit, top, good, landed):
    """Four legs and a top. Built badly, the legs slip, a side is missing and one lies on the floor."""
    lost = -1 if good else int(rng.integers(4))
    k = 0
    for e, (a, b) in enumerate(st["edges"]):
        leg = b == bit
        lid = not leg and bool(a & bit) == top
        side = -1 if e % 2 else 1
        if leg:
            slip = 0.0 if good else rng.choice([-0.3, -0.15, 0.0, 0.3])
            send(st, e, 0.5 + slip, 0.33 if good else 0.24, RIGHT if good else WRONG if abs(slip) > 0.2 else PLY, side, landed)
        elif lid:
            if k == lost:
                pull(st, e)
            else:
                send(st, e, 0.5 if good else 0.5 + rng.choice([-0.12, 0.12]), 0.33 if good else 0.27,
                     RIGHT if good else PLY, side, landed)
            k += 1
        elif not good and e % 4 == lost:
            send(st, e, 0.3, 0.14, WRONG, side, landed)
        else:
            pull(st, e)
    st["queue"] = []


def lit_up(rgb):
    return np.maximum(np.maximum(rgb[:, 0], rgb[:, 1]), rgb[:, 2]) > 0.2


def paint_on(rgb, mask, colour):
    rgb[np.flatnonzero(mask)] = colour


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h, xyz = st["hero"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["goal"][:] = st["start"][:] = -0.6
        st["age"][:] = 9.0
        st["click"][:] = 0
        st["queue"], st["bolts"], st["torn"], st["shut"] = [], [], False, 9.0
        st["held"] = 0.0
    alive = min(1.0, 4 * f.energy)
    playing = s.drive > 0.4
    if s.calm > 16 and s.drops:
        st["torn"] = True  # taken apart, so what comes next is the better one
    good, storm = st["torn"] or s.drops >= 3, s.storm > 0.45 and playing
    was = st["age"].copy()
    st["age"] += beats
    st["click"] *= np.exp(-beats / 0.45)
    st["click"][(was < 1) & (st["age"] >= 1)] = 1.0
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.4)
    st["shut"] += beats
    st["held"] = max(0.0, st["held"] - beats)
    st["drift"] += beats * (-1 if f.reverse else 1)
    st["lead"] += beats
    scene = s.scene % 4
    late = s.drops % 2 == 0  # every other drop goes wrong, or right, in its own way
    rush = playing and s.togo < 16
    hit = float(np.exp(-s.since / 1.5))

    # --- the builder ----------------------------------------------------------------
    pressed = f.pad["click"].pressed or f.pad["jam"].pressed
    if s.drop or pressed:
        st["held"], st["jam"] = 4.0 * pressed, f.pad["jam"].pressed
        fine = good and s.drop or f.pad["click"].pressed
        table(st, rng, 2, fine or not late, fine, True)
        st["side"], st["n"], st["shut"] = 0, 0, 2.0 if fine else 9.0  # a good one lands already shut
        st["want"] = np.array([rng.uniform(-0.5, 0.5), 0.5, 0.4]) * rng.choice([-1, 1], 3)
        st["tilt"], st["corner"] = st["want"].copy(), 6
        st["spot"] = 0.8 * CORNERS[6]
        st["yaw"] = st["yaw_to"] = 0.785
        st["level"] = st["level_to"] = 0.0
    elif st["held"] > 0:
        pass
    elif rush:  # clear the floor: one part hurries round, then nothing
        if ear.beat:
            st["n"] += 1
            e = (st["queue"][-1] + 5) % 12 if st["queue"] else 5
            for q in range(12):
                if q != e:
                    pull(st, q)
            st["queue"] = [e]
            if s.togo > 3:
                send(st, e, 0.5, 0.26, RIGHT if good else PLY if st["n"] % 2 or not s.drops else WRONG, -1 if st["n"] % 4 < 2 else 1)
            else:
                pull(st, e)
    elif ear.beat and storm:
        st["n"] += 1
        n = st["n"]
        if good:
            if n % 2 == 0:
                st["yaw_to"] += np.pi / 4
                st["level_to"] = (1.15, -1.15)[n // 4 % 2]  # a whole top or a whole floor
            if scene in (0, 3):  # the finished table, stood on another side each bar
                if n % 4 == 3:
                    st["side"] += 1
                    bit, top = ((2, True), (4, True), (2, False), (1, True), (4, False), (1, False))[st["side"] % 6]
                    table(st, rng, bit, top, True, False)
            else:  # matching fours, one way and then the next
                if n % 2 == 1:
                    bit = (4, 2, 1)[n // 2 % 3]
                    for e, (a, b) in enumerate(st["edges"]):
                        if b == bit:
                            send(st, e, 0.5, 0.34 if scene == 1 else 0.2, RIGHT, -1 if bin(a).count("1") % 2 else 1)
                        else:
                            pull(st, e)
            if n % 4 == 1 and scene >= 1 and not late:
                st["shut"] = 0.0
        else:
            if n % 2 == 0:  # kick the board, it only gets worse
                st["want"] = np.clip(st["want"] + rng.choice([-0.4, 0.4], 3), (-9, -0.8, -0.8), (9, 0.8, 0.8))
            if n % 4 == 0:
                st["corner"] = (st["corner"] ^ int(rng.choice([1, 2, 4])))
            if scene in (0, 3) and n % 4 == 3:
                table(st, rng, 2, not late, False, False)
            elif scene in (0, 3):  # hit it until it fits. It doesn't
                there = np.flatnonzero((st["goal"] > 0) & (st["goal"] < 1))
                for e in rng.permutation(there)[:2]:
                    send(st, e, 0.5 + rng.choice([-0.3, -0.18, 0.18, 0.3]), st["half"][e], WRONG if rng.random() < 0.5 else PLY)
            else:
                for e in rng.permutation(12)[:2]:
                    e = int(e)
                    pull(st, e)
                    st["queue"].append(e)
                    send(st, e, rng.choice([0.35, 0.5, 0.65]), 0.32, WRONG if len(st["queue"]) % 2 else PLY, rng.choice([-1, 1]))
                for e in range(12):
                    if e not in st["queue"][-5:]:
                        pull(st, e)
                st["queue"] = st["queue"][-5:]
    elif ear.beat and playing:
        st["n"] += 1
        st["wait"] = 4 if s.opened < 32 or s.drops >= 4 else 2
        if st["n"] % st["wait"] == 1:
            st["lead"] = 0.0
            e = (st["queue"][-1] + 5) % 12 if st["queue"] else 5
            st["queue"] = [q for q in st["queue"] if q != e] + [e]
            send(st, e, 0.5 if good else (0.38, 0.62, 0.5)[len(st["queue"]) % 3], 0.24, RIGHT if good else PLY, -1 if st["n"] % 8 < 4 else 1)
            keep = st["queue"][-(1 + min(3, s.opened // 32)):]
            for q in range(12):
                if q not in keep:
                    pull(st, q)
            st["queue"] = keep
    float_ = (1 - min(1.0, s.drive / 0.4)) * float(np.clip((s.calm - 3) / 3, 0, 1))
    alive = max(alive, min(1.0, st["held"]))
    if s.calm > 2 and float_ > 0 and not st["held"]:
        for e in range(12):
            pull(st, e)

    # --- the parts --------------------------------------------------------------------
    paint = (c["ply"], c["wrong"], c["right"], c["ink"])
    pos = where(st)
    swell = 0.16 * hit
    for e, (idx, along) in enumerate(st["routes"]):
        off, half = np.abs(along - pos[e]), st["half"][e] + swell
        if pos[e] + half < 0 or pos[e] - half > 1:
            pass
        else:
            body = (off < half) & (np.abs(off - half + 0.09) > 0.022)  # with a dowel hole near each end
            end = (off < half) & (off > half - 0.05)
            slide = 0.35 * (st["age"][e] < 1)
            glow = ((0.64 if storm else 0.36) + slide + 0.6 * st["click"][e] + 0.16 * st["thump"] + 0.6 * hit) * alive * f.knob["parts"]
            rgb[idx] += paint[st["hue"][e]] * (body * glow)[:, None]
            rgb[idx] += c["bolt"] * (end * 0.8 * st["click"][e] * alive)[:, None]
        # The blueprint: a dowel runs ahead, and the line it leaves shows where the next part goes
        if playing and not storm and not rush and st["queue"] and e == (st["queue"][-1] + 5) % 12:
            ahead = min(1.0, st["lead"] / st["wait"])
            way = along if (st["n"] - 1) % 8 < 4 else 1 - along
            dots = (along * 12) % 1.0 < 0.3
            rgb[idx] += c["ink"] * (dots * (way < ahead) * 0.7 * alive)[:, None]
            rgb[idx] += c["bolt"] * ((np.abs(way - ahead) < 0.035) * alive)[:, None]

    # --- the drawing, only where a turning sheet cuts it ------------------------------------
    if float_ > 0.01:
        p = turned(xyz, st["drift"] * 0.045, 1.15, 0.0)
        d = slab(p, 0.6)
        for e, (idx, along) in enumerate(st["routes"]):
            seen = d[idx] < 0
            dots = (along * 12) % 1.0 < 0.3  # the whole plan, faint, and solid ink where the sheet lies on it
            gap = np.abs(along - 0.5 - 0.33 * np.sin(st["drift"] * 0.10 + 1.7 * e))
            part = (gap < 0.3) & (np.abs(gap - 0.21) > 0.02)
            rgb[idx] += c["ink"] * (np.where(seen & part, 1.0, np.where(seen, 0.6, 0.28) * dots) * float_ * alive)[:, None]
        rim = (np.abs(d) < 0.03) & (p[:, 1] > 0)  # its leading side is a hard thin line
        rgb += c["bolt"] * (rim * 0.9 * float_ * alive)[:, None]

    # --- big solids. Wood inside one turns white ------------------------------------------------
    ease = 1 - np.exp(-beats / 0.12)
    st["tilt"] += (st["want"] - st["tilt"]) * ease
    st["spot"] += (0.8 * CORNERS[st["corner"]] - st["spot"]) * ease
    st["yaw"] += (st["yaw_to"] - st["yaw"]) * ease
    st["level"] += (st["level_to"] - st["level"]) * ease
    punch = min(1.0, 0.62 + 0.3 * st["thump"] + hit) * alive
    jam = st["held"] > 0 and st["jam"]
    if storm and not rush and not good or jam:
        if scene in (1, 2) and not jam and hit < 0.2:  # the lid, or the floor, that won't sit straight
            q = turned(xyz, 0.0, *(0.4 * np.clip(st["tilt"][1:], -0.8, 0.8)))
            red = np.abs(q[:, 1] - (1.05 if st["n"] // 8 % 2 else -1.05)) < 0.3
        elif late and not jam:  # the crate, dropped on a corner
            wide = 0.72 + 0.75 * hit
            q = np.abs(turned(xyz, *(0.5 * st["tilt"]), at=st["spot"])) < wide
            red = q[:, 0] & q[:, 1] & q[:, 2]
        else:  # the board, jammed through at an angle
            red = slab(turned(xyz, *st["tilt"]), 0.21 + 0.3 * hit) < 0
        wood = lit_up(rgb)
        paint_on(rgb, red, c["wrong"] * punch)
        paint_on(rgb, red & wood, c["bolt"] * punch)
    elif storm and not rush and good and late:  # two panels slotted together
        bold = 0.13 * (scene == 2)
        flat = np.abs(xyz[:, 1] - st["level"]) < 0.18 + bold + 0.25 * hit
        up = np.abs(xyz[:, 0] * np.cos(st["yaw"]) + xyz[:, 2] * np.sin(st["yaw"])) < 0.24 + bold + 0.25 * hit
        if scene == 1:
            up[:] = False
        elif scene == 2:
            rgb[:] = 0  # the two panels alone
        wood = up | lit_up(rgb)
        paint_on(rgb, up, c["right"] * punch)
        paint_on(rgb, flat, c["ply"] * punch)
        paint_on(rgb, flat & wood, c["bolt"] * punch)
    # --- two halves that close on the middle -------------------------------------------------
    if storm and not rush and good and not late and st["shut"] < 4 or st["held"] > 0 and not st["jam"]:
        gone = min(1.0, st["shut"] / 2)
        gap = 1.3 * (1 - gone**2)
        axis = st["n"] // 4 % 3
        off = np.abs(xyz[:, axis]) - gap
        lit = (off > 0) & (off < 0.2)
        paint_on(rgb, lit, (c["bolt"] if gone >= 1 else c["ply"]) * alive * float(np.clip((4 - st["shut"]) / 1.5, 0, 1)))

    # One black beat, whatever came before. s.light stays up if the DJ is looping, and so does this
    st["hush"] = float(s.togo < 1 and s.light < 0.6)
    rgb *= (1 - 0.45 * h.shine * (1 - hit)) * max(s.light * (1 - st["hush"]), min(1.0, st["held"]))

    # --- the hex key -------------------------------------------------------------------------
    if h.note:
        st["joint"] = (st["joint"] + (3 if f.reverse else 1)) % 4
        corner = (0, 4, 5, 1)[st["joint"]] | (2 if h.pitch > 0.45 else 0)
        st["bolts"] = st["bolts"][-3:] + [[corner, 0.0, 0.05]]
    for i, bolt in enumerate(st["bolts"]):
        held = h.on and i == len(st["bolts"]) - 1
        bolt[1] += 0 if held else beats
        bolt[2] = min(0.40, bolt[2] + beats * 0.16) if held else bolt[2]
        glow = np.exp(-bolt[1] / 0.4) * s.hero_light * (1 - 0.8 * st["hush"]) * alive * f.knob["bolts"]
        if glow < 0.02:
            continue
        for idx, along in st["bolt_routes"][bolt[0]]:
            thread = (along < 0.12 + bolt[2]) & ((along < 0.13) | ((along * 22 - st["drift"] * 2) % 1.0 < 0.6))
            rgb[idx] = np.maximum(rgb[idx], c["bolt"] * (thread * glow)[:, None])
    f.light("click", c["right"], 0.2 + 0.8 * st["click"].max())
