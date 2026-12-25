"""A flat-pack prototype. Parts are hard blocks of light with dark dowel holes that slide in from
outside along an edge, speed up, and stop dead with a click on the next beat.

Intro: one part at a time, along a dotted blueprint line. First drops: it's built WRONG, a table in
plywood and warning red with a leg slipped, a side missing and a crooked box jammed through the frame,
knocked about on every beat. Breakdown: the exploded drawing, small blue parts floating off their lines.
After it, the rebuild: the same table, mint and square. It clicks together, stands on a new side every
bar, parts slide in as matching fours, and two halves close on the middle.
The lead is the hex key: each note tightens one corner joint, white, and a held note drives its bolts
out along the three edges that meet there.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, skin, turned

API = 1
SONG = {"title": "The Prototypes Remix", "artist": "Friction/McLean", "bpm": 174.0, "seconds": 258}
SWATCHES = {"ply": "#ff8a1e", "wrong": "#ff1236", "right": "#12ffa0", "ink": "#1c4bff", "bolt": "#f4f7ff"}
KNOBS = {"parts": Knob(1.0, 0.2, 1.5), "bolts": Knob(1.0, 0, 1.4)}
PADS = {"click": Pad("fire", "right"), "jam": Pad("fire", "wrong")}
PLY, WRONG, RIGHT, INK = range(4)


def setup(cube):
    edges = [(a, bit) for bit in (4, 2, 1) for a in range(8) if not a & bit]
    n = len(edges)
    return {
        "hero": Hero("lead", 300, 1100), "score": Score(), "at": Place(cube),
        "xyz": np.asarray(cube.xyz, np.float32), "edges": edges,
        "routes": [cube.route(a, a ^ bit) for a, bit in edges],
        "start": np.full(n, -0.6), "goal": np.full(n, -0.6), "half": np.full(n, 0.3),
        "age": np.full(n, 9.0), "hue": np.zeros(n, int), "click": np.zeros(n), "queue": [],
        "n": 0, "torn": False, "tilt": np.zeros(3), "want": np.zeros(3), "drift": 0.0,
        "joint": 0, "bolts": [], "shut": 9.0, "side": 0, "thump": 0.0,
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


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["goal"][:] = st["start"][:] = -0.6
        st["age"][:] = 9.0
        st["click"][:] = 0
        st["queue"], st["bolts"], st["torn"], st["shut"] = [], [], False, 9.0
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
    st["drift"] += beats * (-1 if f.reverse else 1)
    scene = s.scene % 4

    # --- the builder ----------------------------------------------------------------
    if s.drop or f.pad["click"].pressed or f.pad["jam"].pressed:
        fine = good and s.drop or f.pad["click"].pressed
        table(st, rng, 2, True, fine, True)
        st["side"], st["n"], st["shut"] = 0, 0, 9.0
        st["want"] = rng.uniform(-0.6, 0.6, 3)
    elif ear.beat and storm:
        st["n"] += 1
        n = st["n"]
        if good:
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
            if n % 4 == 1 and scene >= 2:
                st["shut"] = 0.0
        else:
            st["want"] = st["want"] + rng.choice([-0.35, 0.35], 3) * (rng.random(3) < 0.6)
            if scene in (0, 3) and n % 4 == 3:
                table(st, rng, 2, s.drops % 2 == 1, False, False)
            elif scene in (0, 3):  # hit it until it fits. It doesn't
                there = np.flatnonzero((st["goal"] > 0) & (st["goal"] < 1))
                for e in rng.permutation(there)[:2]:
                    send(st, e, 0.5 + rng.choice([-0.3, -0.18, 0.18, 0.3]), st["half"][e], WRONG if rng.random() < 0.5 else PLY)
            else:
                for e in rng.permutation(12)[:2]:
                    e = int(e)
                    pull(st, e)
                    st["queue"].append(e)
                    send(st, e, rng.choice([0.25, 0.4, 0.6, 0.75]), 0.22, WRONG if len(st["queue"]) % 2 else PLY, rng.choice([-1, 1]))
                for e in range(12):
                    if e not in st["queue"][-5:]:
                        pull(st, e)
                st["queue"] = st["queue"][-5:]
    elif ear.beat and playing:
        st["n"] += 1
        if st["n"] % (4 if s.opened < 32 else 2) == 1:
            e = (st["queue"][-1] + 5) % 12 if st["queue"] else 5
            st["queue"] = [q for q in st["queue"] if q != e] + [e]
            send(st, e, 0.5 if good else (0.38, 0.62, 0.5)[len(st["queue"]) % 3], 0.24, RIGHT if good else PLY, -1 if st["n"] % 8 < 4 else 1)
            keep = st["queue"][-(1 + min(3, s.opened // 32)):]
            for q in range(12):
                if q not in keep:
                    pull(st, q)
            st["queue"] = keep
    float_ = (1 - min(1.0, s.drive / 0.4)) * float(np.clip((s.calm - 3) / 3, 0, 1))
    if s.calm > 2 and float_ > 0:
        for e in range(12):
            pull(st, e)

    # --- the parts --------------------------------------------------------------------
    paint = (c["ply"], c["wrong"], c["right"], c["ink"])
    pos = where(st)
    for e, (idx, along) in enumerate(st["routes"]):
        off, half = np.abs(along - pos[e]), st["half"][e]
        if pos[e] + half < 0 or pos[e] - half > 1:
            pass
        else:
            body = (off < half) & (np.abs(off - half + 0.09) > 0.022)  # with a dowel hole near each end
            end = (off < half) & (off > half - 0.05)
            slide = 0.35 * (st["age"][e] < 1)
            glow = (0.34 + slide + 0.75 * st["click"][e] + 0.18 * st["thump"]) * alive * f.knob["parts"]
            rgb[idx] += paint[st["hue"][e]] * (body * glow)[:, None]
            rgb[idx] += c["bolt"] * (end * 0.8 * st["click"][e] * alive)[:, None]
        # The blueprint: a dotted line where the next part goes
        dots = (along * 12 - st["drift"] * 0.5) % 1.0 < 0.22
        if float_ > 0.01 and e in (0, 3, 5, 6, 9, 10):
            rgb[idx] += c["ink"] * (dots * 0.30 * float_ * alive)[:, None]
            swim = 0.5 + 0.36 * np.sin(st["drift"] * 0.10 + 1.7 * e)
            gap = np.abs(along - swim)
            part = (gap < 0.13) & (np.abs(gap - 0.07) > 0.016)
            rgb[idx] += c["ink"] * (part * 0.95 * float_ * alive)[:, None]
        elif playing and not storm and st["queue"] and e == (st["queue"][-1] + 5) % 12:
            rgb[idx] += c["ink"] * (dots * 0.55 * alive)[:, None]

    # --- the crooked box, jammed through the frame ----------------------------------------
    st["tilt"] += (st["want"] - st["tilt"]) * (1 - np.exp(-beats / 0.12))
    if storm and not good:
        p = turned(st["xyz"], *st["tilt"], at=(0.25 * np.sin(st["want"][0] * 3), 0, 0))
        crook = skin(box(p, 1.12, 1.12, 1.12), 0.07)
        rgb += c["wrong"] * (crook * (0.45 + 0.55 * st["thump"]) * (1.0 if scene >= 2 else 0.6) * alive)[:, None]
    # --- two halves that close on the middle -------------------------------------------------
    if storm and good and st["shut"] < 4:
        gone = min(1.0, st["shut"] / 2)
        gap = 1.3 * (1 - gone**2)
        axis = st["n"] // 4 % 3
        off = np.abs(st["xyz"][:, axis]) - gap
        lit = (off > 0) & (off < 0.13)
        rgb += (c["ply"] + (c["bolt"] - c["ply"]) * (gone >= 1)) * (lit * alive * min(1.0, (4 - st["shut"]) / 1.5))[:, None]

    rgb *= (1 - 0.45 * h.shine) * s.light

    # --- the hex key -------------------------------------------------------------------------
    if h.note:
        st["joint"] = (st["joint"] + (3 if f.reverse else 1)) % 4
        corner = (0, 4, 5, 1)[st["joint"]] | (2 if h.pitch > 0.45 else 0)
        st["bolts"] = st["bolts"][-3:] + [[corner, 0.0, 0.05]]
    for i, bolt in enumerate(st["bolts"]):
        held = h.on and i == len(st["bolts"]) - 1
        bolt[1] += 0 if held else beats
        bolt[2] = min(0.40, bolt[2] + beats * 0.16) if held else bolt[2]
        glow = np.exp(-bolt[1] / 0.4) * s.hero_light * alive * f.knob["bolts"]
        if glow < 0.02:
            continue
        for idx, along in st["bolt_routes"][bolt[0]]:
            thread = (along < 0.12 + bolt[2]) & ((along < 0.13) | ((along * 22 - st["drift"] * 2) % 1.0 < 0.6))
            rgb[idx] = np.maximum(rgb[idx], c["bolt"] * (thread * glow)[:, None])
    f.light("click", c["right"], 0.2 + 0.8 * st["click"].max())
