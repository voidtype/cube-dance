"""Gravity has gone sideways: everything in the cube is falling left.

A cold heap of grains lies against one wall. It empties a grain at a time, leaving black holes, and
each grain falls sideways along the rails and packs into a red heap on the wall to its left. One
half fills by exactly what the other half loses. When the heap is full, left is a new wall, so the
whole song is a string of left turns.

The hero is the growling synth. Each note throws one lemon handful across a single rail and its
corner lights as it lands. A snare knocks a spray off the heap, which falls back. In a breakdown the
heaps go out and one grain is left behind, alone, looking for the way.

A verse is two solid posts, corner to corner: a red one filling while a blue one loses its grains.

Every drop is a wall of the cube coming loose, in lemon, falling at a wall that stands solid red. The first time the right
wall leans, falls and smashes red against the left one, and four throws follow it. Through each chorus a black quarter walks round to the left. The second time
the cube disagrees with itself: the top half falls left while the bottom half falls to ITS left. The
third time the wall swings round like a door, a left turn on each of four beats. After the second
drop a cold blue block topples left round the frame, a step on each beat, white where it rolls over
the red heap. After the third there are two, and the heaps come and go beneath them.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, Walkers, inside, skin

API = 1
SONG = {"title": "Left", "artist": "Maysev", "bpm": 172.0, "seconds": 192}
SWATCHES = {"stay": "#6fa8ff", "heap": "#ff1e08", "throw": "#f2ff2e", "bone": "#fff1dc"}

CELLS = 160      # steps along a rail
LANDS = 1.1      # beats a loose wall takes to fall across the cube
DEEP = 0.34      # how far a full heap reaches from its wall


def setup(cube):
    at = Place(cube)
    ways = ((-1, 0), (0, 1), (1, 0), (0, -1))  # left, and left of that...
    fall = np.stack([0.5 + 0.5 * (a * at.x + b * at.z) for a, b in ways]).astype(np.float32)
    low = at.y < 0
    # For each way of falling, which of the four rails a light belongs to
    rail = np.stack([2 * low + ((at.z if a else at.x) > 0) for a, _ in ways]).astype(int)
    # How far each light is from the line of its rail, 1 is one edge
    miss = np.stack([np.hypot(1 - np.abs(at.y), 1 - np.abs(at.z if a else at.x)) / 2 for a, _ in ways])
    # Neighbouring lights clump into grains big enough to see
    cell = np.floor(cube.xyz / 0.15).astype(int) + 40
    _, which = np.unique(cell @ np.array([1, 100, 10000]), return_inverse=True)
    which = which.ravel()
    return {"hero": Hero("stab", 280, 1000), "score": Score(), "at": at, "fall": fall, "low": low, "rail": rail,
            "miss": miss.astype(np.float32),
            "go": cube.rng.random(which.max() + 1).astype(np.float32)[which],
            "pack": cube.rng.random(which.max() + 1).astype(np.float32)[which],
            "rng": np.random.default_rng(287), "lost": Walkers(cube, 1),
            "xyz": cube.xyz.T.astype(np.float32), "step": 0, "roll": 0.0, "act": 0, "blocks": np.zeros(2), "bare": 0.0,
            "to": 0, "src": 2, "full": 0.0, "flights": [], "land": np.zeros(4), "slosh": np.zeros(4),
            "push": np.zeros(4), "next": 0, "due": 0.0, "kick": 0.0, "alone": 0.0, "slam": 9.0}


def toppling(xyz, roll, top):
    """Metres to a block on the frame that has toppled left ``roll`` times, two to an edge."""
    side, along = int(roll // 2) % 4, roll % 2 - 1
    x, z = ((-1, along), (along, 1), (1, -along), (-along, -1))[side]
    turn = (roll % 1) * np.pi / 2 * (1 if side in (0, 3) else -1)
    a, b = float(np.cos(turn)), float(np.sin(turn))
    dx, dy, dz = xyz[0] - x, xyz[1] - (1.0 if top else -1.0), xyz[2] - z
    go, still = (dz, dx) if side % 2 == 0 else (dx, dz)
    return np.maximum(np.maximum(np.abs(a * go - b * dy), np.abs(b * go + a * dy)), np.abs(still)) - 0.62


def render(f, rgb):
    st, c = f.state, f.colour
    h, rng = st["hero"], st["rng"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(flights=[], full=0.0, slam=9.0, alone=0.0, act=0, bare=0.0, step=0, roll=0.0)
        st["blocks"][:] = 0
        st["land"][:] = st["slosh"][:] = st["push"][:] = 0
    # A chorus whose kick drops out for a bar is still a chorus
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus" and f.energy > 0.4)
    drive, storm = (max(s.drive, 0.8), max(s.storm, 0.8)) if chorus else (s.drive, s.storm)
    alive = min(1.0, 4 * f.energy)
    split = s.drops >= 2 and storm > 0.3

    # --- the turns ---------------------------------------------------------------
    if s.drop:
        st["src"], st["to"], st["full"], st["slam"] = (st["to"] + 2) % 4, st["to"], 0.0, 0.0
        st["act"] = (s.drops - 1) % 3
        st["flights"] = [] if st["act"] == 2 else [[0.0, r, 1.0, 1.2 + 0.5 * i, 2] for i, r in enumerate((0, 3, 1, 2))]
        st["land"][:] = st["slosh"][:] = st["push"][:] = 0
    before = st["slam"]
    st["slam"] += beats
    slam, door = st["slam"], st["act"] == 2
    slamming = slam < 4
    hit = 3.0 if door else LANDS  # when the loose wall comes to rest
    if slamming:
        st["full"] = 0.0 if slam < hit else 0.8 if door else 0.45 + 0.09 * np.clip(np.floor((slam - 1.3) / 0.5), 0, 4)
        if before < hit <= slam:
            st["land"][:] = 1.0
            st["push"][:] = 1.2
    else:
        st["full"] += beats * alive * (0.25 + 0.75 * drive) / (15 if split else 30)
        if st["full"] >= 1.06:
            st["src"], st["to"], st["full"] = st["to"], (st["to"] + 1) % 4, 0.0
    full = min(1.0, st["full"])
    A, S, rail = st["fall"][st["to"]], st["fall"][st["src"]], st["rail"][st["to"]]
    if split:  # the bottom half has its own idea of left
        A, S = np.where(st["low"], 1 - A, A), np.where(st["low"], 1 - S, S)

    # --- things that fly ------------------------------------------------------------
    # [place, rail, length, wait, kind]   kind 0 a loose grain, 1 the hero, 2 the drop
    fly = st["flights"]
    if h.note and len(fly) < 60 and not slamming:
        st["next"] = (st["next"] + (1 if h.pitch < 0.5 else 3)) % 4
        for way in (st["next"], 3 - st["next"])[:2 if door and storm > 0.3 else 1]:  # late on, two hands
            fly.append([0.0, way, 0.24 + 0.2 * h.pitch, 0.0, 1])
    st["due"] += beats * alive * (0.6 + 3.0 * drive)
    if st["due"] > 1 and not slamming:
        st["due"] = 0.0
        if full < 1 and len(fly) < 60:
            fly.append([0.12 * rng.random(), int(rng.integers(4)), 0.035, 0.0, 0])
    lines = np.zeros((3, 4, CELLS), np.float32)
    grid = (np.arange(CELLS) + 0.5) / CELLS
    keep = []
    for p in fly:
        if p[3] > 0:
            p[3] -= beats
            keep.append(p)
            continue
        p[0] += beats * (0.35 + 2.4 * p[0]) * (1.0, 0.95, 1.4)[p[4]]  # falling: slow, then fast
        if p[0] >= 1:
            power = (0.12, 0.8, 1.0)[p[4]]
            st["land"][p[1]] = max(st["land"][p[1]], power)
            st["push"][p[1]] += 0.6 * power
            continue
        gap = p[0] - grid
        body = (gap > 0) & (gap < p[2] * (0.35 + p[0]))
        lines[p[4], p[1]] = np.maximum(lines[p[4], p[1]], body)
        keep.append(p)
    st["flights"] = keep
    st["land"] *= np.exp(-beats / 0.55)

    # --- the heap: a loose surface that jolts and settles -----------------------------
    if ear.beat:
        st["kick"] = 1.0
        st["push"] -= 0.5
    if ear.snap and drive > 0.4:
        st["push"][rng.integers(4)] += 1.7
    st["kick"] *= np.exp(-beats / 0.35)
    step = min(beats, 0.2)
    st["push"] += step * (-14 * st["slosh"] * 2 - 2.6 * st["push"])
    st["slosh"] = np.clip(st["slosh"] + step * st["push"], -0.12, 0.3)
    top = 1 - DEEP * full ** 0.6 - (st["slosh"] * min(1, 3 * full))[rail]
    deep = A - top
    here = deep > 0
    st["alone"] += ((s.calm > 4 and not chorus) - st["alone"]) * (1 - np.exp(-beats / 3))
    alone = st["alone"]
    dim = (1 - 0.35 * h.shine) * alive * (1 - 0.85 * alone)
    solid = float(np.clip((14 - st["slam"]) / 8, 0, 1))  # thrown hard, it lands packed tight
    packed = here & (st["pack"] < (0.47 + 0.36 * storm + solid) * (1 - 0.75 * alone))
    heap = packed * (0.36 + 0.24 * storm + 0.44 * st["kick"] * drive + 0.3 * solid)
    crust = here & (deep < 0.055) & (full > 0.03)
    heap = np.maximum(heap, crust * (0.75 + 0.25 * st["kick"]))
    # Loose spray thrown out past the surface by a snare
    spray = (deep < 0) & (deep > -1.1 * np.maximum(st["slosh"], 0)[rail]) & (st["go"] < 0.3)
    # In a chorus a black quarter goes round to the left, a place each bar. Late on it's two, corner to corner
    if storm > 0.5 and slam > 8:
        gone = (0, 1, 3, 2)[int(ear.beats // 4) % 4]
        there = (rail != gone) & ((rail != 3 - gone) | (st["act"] != 2))
        heap = heap * there
    elif storm < 0.5 and not slamming:
        # A verse is two solid posts, corner to corner: red filling, blue emptying. They change sides every two bars
        there = rail % 2 == int(ear.beats // 8) % 2
        heap = np.maximum(heap, here * (0.62 + 0.38 * st["kick"] * drive) * (1 - alone)) * there
    else:
        there = True
    # Late in the song the heap goes dark by turns, all but its surface, and the blocks have the frame
    acts = min(s.drops, 3) if storm > 0.3 and not slamming else 0
    ease = 1 - np.exp(-beats / 0.8)
    st["bare"] += ((acts == 3 and s.scene % 3 == 1) - st["bare"]) * ease
    heap = np.where(crust, heap, heap * (1 - st["bare"]))
    # The wall it's falling at stands solid red in the dark, waiting to be hit
    if slam < hit:
        heap = np.maximum(heap, (A > 0.88) * 0.85)
    rgb += (heap * dim)[:, None] * c["heap"]
    rgb += (spray * 0.6 * dim * drive)[:, None] * c["bone"]

    # --- the half being emptied, and the grains just letting go ------------------------
    # Where a block walks, only the grains letting go are left of the old heap: its blue is the block's
    cold = 1 - st["blocks"].max()
    verse = storm < 0.5 and alone < 0.5
    lying = (not slamming) & (S > 1 - DEEP) & ((st["pack"] > 0.58 - 0.24 * storm) | verse)
    if verse:  # the blue post is the one across from the red
        there = rail % 2 != int(ear.beats // 8) % 2
        lying = lying & there
    left = lying & (st["go"] > full)
    going = lying & (np.abs(st["go"] - full - 0.02) < 0.02)
    rgb += (left * there * (0.55 + 0.2 * verse + 0.2 * st["kick"]) * dim * cold)[:, None] * c["stay"]
    rgb += (going * 0.9 * dim)[:, None] * c["bone"]
    where = np.minimum((A * CELLS).astype(int), CELLS - 1)
    rgb += (lines[0][rail, where] * (st["miss"][st["to"]] < 0.13) * alive * (1 - alone))[:, None] * c["bone"]

    # --- the blocks: they topple left, one step on each beat ------------------------------
    if ear.beat and drive > 0.4:
        st["step"] += 1
    st["roll"] += (st["step"] - st["roll"]) * (1 - np.exp(-beats / 0.14))
    want = (acts == 2 and s.scene % 2 == 1 or acts == 3, acts == 3 and s.scene % 3 != 0)
    for i in range(2):
        st["blocks"][i] += (want[i] - st["blocks"][i]) * ease
        if st["blocks"][i] > 0.02:  # the second is on the floor, on the other side
            d = toppling(st["xyz"], (st["roll"] + 4 * i) % 8, i == 0)
            body = inside(d)
            solidly = np.maximum(body * (0.6 + 0.4 * st["kick"]), skin(d, 0.09)) * st["blocks"][i] * dim
            both = (heap > 0.2)[:, None]
            rgb *= 1 - (body * st["blocks"][i])[:, None]
            rgb += solidly[:, None] * np.where(both, c["bone"], c["stay"])

    # --- the one that's left behind --------------------------------------------------
    st["lost"].move(beats * (0.07 + 0.10 * h.level))
    if alone > 0.02:
        dot = st["lost"].light(0.20 + 0.22 * h.level)[:, 0]
        rgb += (dot * alone * alive * (0.55 + 0.45 * h.level))[:, None] * c["bone"]
    rgb *= s.light

    # --- the throws, on top of everything ------------------------------------------------
    thrown = np.maximum(lines[1], lines[2])[rail, where] * (st["miss"][st["to"]] < 0.13) * max(s.hero_light, float(slamming))
    burst = st["land"][rail]
    # A bite of light round the corner it hit, closing as it cools
    size = (0.42 if slamming else 0.24) * burst
    away = np.sqrt((1 - A) ** 2 + st["miss"][st["to"]] ** 2)
    mark = (away < size) & (burst > 0.15)
    shine = np.maximum(thrown, mark * burst * s.hero_light)
    if slam < hit + 0.8:
        if door:  # the wall swings left on each beat, and each place it leaves glows red
            turns = np.floor(slam)
            goes = turns + max(0.0, (slam - turns - 0.6) / 0.4) ** 2 if turns < 3 else 3.0
            angle = (st["to"] + 1 + goes) * np.pi / 2
            wall = st["at"].z * np.sin(angle) - st["at"].x * np.cos(angle) > 0.70
            for j in range(int(min(turns, 3))):
                was = (st["fall"][(st["to"] + 1 + j) % 4] > 0.88) & (st["pack"] < 0.7)
                rgb += (was * 0.8 * np.exp(-(slam - j - 1) / 0.7))[:, None] * c["heap"]
        else:  # it hangs for a moment, leans, and falls
            fell = np.clip((slam - 0.35) / (LANDS - 0.35), 0, 1) ** 2
            lean = 0.45 * np.sin(np.pi * fell) * st["at"].y
            wall = np.abs(2 * A - 1 + 0.85 - 1.7 * fell + lean) < 0.32
        shine = np.maximum(shine, wall * (1.0 if slam < hit else np.exp(-(slam - hit) / 0.25)))
    shine = shine[:, None]
    rgb *= 1 - np.minimum(1, shine * 1.5)
    rgb += shine * c["throw"]
