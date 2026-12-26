"""A pocket calculator with its nerve gone. The front of the cube is one enormous bar-segment figure: rails and half
posts are its strokes, chunky, hard-ended and slow to fade like old liquid crystal. Each note of the arp adds one to
the sum and the strokes change over one at a time, tens at the back, carries shooting down the sides, a decimal point
on the snare. Before a drop the figure loses its strokes until nothing is left to divide by. Then every stroke comes
loose in pressed-screen magenta and green and flies round the frame, lurching on the kicks, and each snare forces them
into a figure for half a beat before it falls apart. Later eight bars race the count, flash E, or add up in columns."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "Numbers - Camo & Krooked Remix", "artist": "John B", "bpm": 174.0, "seconds": 363}
SWATCHES = {"khaki": "#cfae3e", "bruise": "#ff1f9e", "oil": "#00d873", "violet": "#7a2bff"}
#        top, right up, right low, foot, left low, left up, middle
FIGURES = np.array([[1, 1, 1, 1, 1, 1, 0], [0, 1, 1, 0, 0, 0, 0], [1, 1, 0, 1, 1, 0, 1], [1, 1, 1, 1, 0, 0, 1],
                    [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 1, 0, 1, 1], [1, 0, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0, 0],
                    [1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 1, 1], [1, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0]], float)
ERROR, BLANK = 10, 11
LOOSE = 5        # strokes that stay on the front when it all comes apart


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    block = (np.abs(x) > 0.72) & (np.abs(y) > 0.72) & (np.abs(z) > 0.72)     # the corners aren't strokes
    slot = np.full(cube.n, 18)                                               # 18 is nothing at all
    for first, face in ((0, z > 0.7), (7, z < -0.7)):
        post = face & (np.abs(x) > 0.7) & ~block
        rail = face & ~post & ~block
        slot[rail & (y > 0)] = first
        slot[post & (x > 0) & (y > 0.15)] = first + 1
        slot[post & (x > 0) & (y < -0.15)] = first + 2
        slot[rail & (y < 0)] = first + 3
        slot[post & (x < 0) & (y < -0.15)] = first + 4
        slot[post & (x < 0) & (y > 0.15)] = first + 5
        slot[post & (np.abs(y) < 0.10)] = first + 6
    side = (np.abs(z) <= 0.7) & ~block
    slot[side] = 14 + 2 * (y[side] < 0) + (x[side] > 0)
    # Once round the front square, 0 to 4, clockwise from the top left as the crowd sees it
    top, right = np.abs(y) >= np.abs(x), x > 0
    loop = np.where(top, np.where(y > 0, (x + 1) / 2, 2 + (1 - x) / 2), np.where(right, 1 + (1 - y) / 2, 3 + (y + 1) / 2))
    return {"score": Score(), "hero": Hero("lead", 330, 1100), "at": g, "slot": slot, "block": block, "loop": loop % 4,
            "front": z > 0.7, "point": block & (x > 0) & (y < 0) & (z > 0), "want": np.zeros(18), "show": np.zeros(18),
            "level": np.zeros(19), "sum": 0, "owed": 0.0, "carry": 0.0, "burst": 9.0, "kick": 0.0, "snap": 0.0,
            "fig": 8, "broken": False, "fix": 0.0, "where": np.arange(LOOSE) * 4 / LOOSE + 0.5, "aim": np.arange(LOOSE) * 4 / LOOSE + 0.5,
            "ways": np.array([1, -1, 1, 1, -1]), "walk": Walkers(cube, 4), "heap": np.zeros(4), "note": 0.0,
            "step": np.floor((y + 1) * 3.0).clip(0, 5), "gap": ((y + 1) * 3.0) % 1.0 < 0.80,
            "column": (x > 0) * 1 + (z < 0) * 2}


def render(f, rgb):
    st, c = f.state, f.colour
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["show"][:], st["level"][:], st["heap"][:] = 0, 0, 0
        st["burst"] = 9.0
    alive = min(1.0, 3 * f.energy)
    power = max(s.storm, 0.9 * s.drive)
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.4)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.45)
    st["note"] = 1.0 if h.note else st["note"] * np.exp(-beats / 0.5)
    st["fix"] -= beats
    st["burst"] = 0.0 if s.drop else st["burst"] + beats
    kick, snap, slot, front = st["kick"], st["snap"], st["slot"], st["front"]
    st["broken"] = s.storm > (0.58 if st["broken"] else 0.68)
    broken = st["broken"]
    mode = (s.scene + (s.drops > 1)) % 4 if s.drops else s.scene % 4      # loose, race, error, columns
    if not broken:
        mode = -1

    # --- the sum. One for every note, and it still ticks over when the drums carry the tune
    add = int(h.note) + int(ear.beat and power > 0.5)
    if mode == 1:
        add += int(ear.beat) + int(ear.kick) + int(ear.snap)
    if add:
        if st["sum"] % 10 + add > 9:
            st["carry"] = 1.0
        st["sum"] = (st["sum"] + add) % 100
    st["carry"] *= np.exp(-beats / 0.8)
    if ear.snap:                                   # the loose strokes are forced into some figure
        st["fig"], st["fix"] = int(f.cube.rng.integers(2, 10)), 0.5
    ones, tens = FIGURES[st["sum"] % 10], FIGURES[st["sum"] // 10]
    st["want"][:7], st["want"][7:14] = ones, tens if power > 0.4 or s.opened > 16 else 0
    st["want"][14:] = st["carry"] > 0.35
    if s.togo < 12:                                # it forgets a stroke every beat and a half
        left = int(np.ceil(max(0.0, s.togo - 2) / 1.6))
        st["want"][:] = 0
        st["want"][[1, 2, 4, 5, 0, 3][:left]] = 1
    # Strokes change over one at a time
    st["owed"] = min(4.0, st["owed"] + beats * (10 if power > 0.5 else 7))
    for k in np.flatnonzero(st["want"] != st["show"]):
        if st["owed"] < 1:
            break
        st["show"][k] = st["want"][k]
        st["owed"] -= 1
    lag = np.where(st["show"] > st["level"][:18], 0.06, 0.28)
    st["level"][:18] += (st["show"] - st["level"][:18]) * (1 - np.exp(-beats / lag))
    figure = st["level"][slot]
    figure = figure * (figure > 0.14)
    hush = float(np.clip((s.togo - 10) / 8, 0.45, 1))    # the screen fades as the drop comes

    if mode in (-1, 1):
        hot = 1.0 if mode == 1 else 0.0
        near = np.where(front, 1.0, 0.55)
        lift = 0.42 + 0.25 * kick * power + 0.45 * st["note"] * front
        rgb += c["khaki"] * (figure * near * lift * (1 - hot) * hush)[:, None]
        if hot:                                    # racing: the front in magenta, the tens in green
            rgb += np.where(front[:, None], c["bruise"], c["oil"]) * (figure * near * (0.6 + 0.4 * kick))[:, None]
            rgb += c["khaki"] * (figure * front * st["note"] * 0.5)[:, None]
        # The decimal point, and in a hurry all four feet of the screen
        rgb += c["khaki"] * (st["point"] * snap * (0.9 if s.togo > 12 else 0))[:, None]
        rgb += c["oil"] * (st["block"] * (g.y > 0) * front * kick * power * (0.5 + 0.4 * hot) * (s.togo > 12))[:, None]
        # Dead cells: a stroke somewhere shows green when the screen is pressed
        if power > 0.5 and s.togo > 12:
            rgb += c["oil"] * ((slot == (ear.beats // 2 * 5) % 14) * (0.35 + 0.35 * snap))[:, None]
    elif mode == 3:                                # long addition, up the four posts
        if ear.beat:
            st["heap"] += np.array([1.0, 0.0, 0.0, 1.0]) if ear.beats % 2 else np.array([0.0, 1.0, 1.0, 0.0])
        if ear.snap:
            st["heap"][ear.beats % 2] += 1
        full = st["heap"] > 6
        if full.any():
            st["heap"][full] = 0
            st["carry"] = 1.0
        rows = st["heap"][st["column"]]
        stack = (np.abs(g.x) > 0.7) & (np.abs(g.z) > 0.7) & st["gap"] & (st["step"] < rows)
        newest = stack & (st["step"] >= rows - 1)
        near = np.where(front, 0.75, 0.40)
        rgb += np.where((st["column"] % 2 == 0)[:, None], c["bruise"], c["oil"]) * (stack * near)[:, None]
        rgb += c["khaki"] * (newest * near * (0.5 + 0.8 * kick))[:, None]
        rail = (np.abs(g.y) > 0.7) & (np.abs(g.x) < 0.72) & front
        rgb += c["khaki"] * (rail * (g.y > 0) * np.maximum(st["carry"], 0.8 * snap))[:, None]
        rgb += c["violet"] * (rail * (g.y < 0) * (np.abs(g.x) < 0.72 * ear.rumble) * 0.9)[:, None]
    else:
        # --- loose. Five strokes tear round the front, four more anywhere else, all lurching on the kick
        rush = 0.25 + 1.1 * kick
        if ear.beat:
            st["aim"] += st["ways"] * np.array([1.0, 0.8, 0.6, 1.3, 1.1])
            if ear.beats % 8 == 0:
                st["ways"] = -st["ways"]
        st["where"] += (st["aim"] - st["where"]) * (1 - np.exp(-beats / 0.22)) + 0.12 * beats * st["ways"]
        st["walk"].move(beats * rush * 0.9)
        fixed = st["fix"] > 0
        # One goes by along the sides on each kick, and in the error the far figure still counts
        a_side = slot == 14 + ear.beats % 4
        rgb += (c["oil"] if ear.beats % 2 else c["bruise"]) * (a_side * (0.25 + 0.75 * kick))[:, None]
        if mode == 2:
            rgb += c["violet"] * (figure * ~front * (slot < 14) * 0.6)[:, None]
        size = 0.22 + 0.10 * ear.rumble
        dim = 0.25 if fixed else 1.0
        gap = np.abs((st["loop"][front][:, None] - st["where"] + 2) % 4 - 2)
        tones = np.array([c["bruise"], c["oil"], c["bruise"], c["khaki"], c["violet"]])
        rgb[front] += (gap < size) @ tones * (dim * (0.95 + 0.25 * kick))
        far = st["walk"].light(0.46) > 0.5
        rgb += c["bruise"] * (far[:, ::2].any(axis=1) * ~front * (0.8 + 0.3 * kick))[:, None]
        rgb += c["oil"] * (far[:, 1::2].any(axis=1) * ~front * (0.8 + 0.3 * kick))[:, None]
        if fixed:                                  # a sum? No.
            shape = np.zeros(19)
            shape[:7] = FIGURES[ERROR if mode == 2 else st["fig"]]
            tone = c["khaki"] if mode == 2 else (c["bruise"], c["oil"], c["violet"])[st["fig"] % 3]
            rgb += tone * (shape[slot] * min(1.0, 3 * st["fix"]) * 1.1)[:, None]
        rgb += c["khaki"] * (st["block"] * front * st["note"] * 0.45)[:, None]

    # --- divided by zero: every stroke there is, for one beat, then they're gone from their places
    if st["burst"] < 2.5:
        torn = np.clip(1.3 - st["burst"] / 1.6 - 0.35 * g.lane, 0, 1)
        slip = ((g.y + g.x + g.z) * 1.7 + 2.5 * st["burst"]) % 1.0 < 1 - 0.35 * st["burst"]
        rgb += np.where((slot % 2 == 0)[:, None], c["bruise"], c["khaki"]) * ((slot < 18) * torn * slip * 0.9)[:, None]
    rgb *= alive * max(s.light, 0.9 * s.hero_light * (s.togo > 2))
