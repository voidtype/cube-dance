"""A house getting whitewashed. The boards are soot black, which is to say dark, and once a bar a broad brush
drags chalk white along one of them: ragged at the front, streaky behind, drying out until it's hardly there.
Paint runs down the posts in drips, and each stab is the brush slapping on another load.

The drop is a downpour. For a moment the whole house stands white, then the water takes it off from the roof
down, first to black boards and rain, then to the red brick courses under them. The stabs light one course of
hot bricks right round the house, high or low as they're pitched. In the second drop the rain blows sideways
and the brush comes back to fight it.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "White House", "artist": "Funkin Matt", "bpm": 127, "seconds": 177}
SWATCHES = {"chalk": "#eef0e4", "brick": "#d8240c", "hot": "#ff7a2a", "rain": "#6fa8d8", "clay": "#7a1606"}
KNOBS = {"rain": Knob(1.0, 0.0, 1.5), "paint": Knob(1.0, 0.3, 1.5)}
PADS = {"wash": Pad("fire", "rain")}
# Boards in the order they get painted: never two next to each other, and the near ones often
BOARDS = ((3, 7), (5, 4), (7, 5), (2, 3), (1, 5), (6, 4), (6, 7), (3, 1), (0, 4), (7, 6), (5, 1), (2, 0), (2, 6), (5, 7), (1, 0))
COURSES = 13


def setup(cube):
    rng = cube.rng
    n = cube.n
    run, step = np.zeros(n, int), np.zeros(n, np.float32)
    for i, part in enumerate(cube.runs):
        run[part] = i
        step[part] = np.arange(part.stop - part.start)
    # Spread evenly, so no board is left without paint: three strips in four take it
    even = np.concatenate([rng.permutation(4) for _ in range(len(cube.runs) // 4 + 1)])[:len(cube.runs)]
    lane = ((even + rng.random(len(cube.runs))) / 4).astype(np.float32)[run]
    x, y, z = cube.xyz.T.astype(np.float32)
    up = cube.xyz01[:, 1].astype(np.float32)
    course = np.clip((up * COURSES).astype(int), 0, COURSES - 1)
    level = up * COURSES % 1.0
    # Bricks are laid half over the ones below, so the joints in the rails step from course to course
    side = np.where(np.abs(x) > np.abs(z), z, x)
    brick = (side + 1.35) / 0.46 + 0.5 * (course % 2)
    post = np.zeros(n, bool)
    post[np.flatnonzero(cube.posts)] = True
    laid = np.where(post, (level > 0.13) & (level < 0.87), np.abs(brick % 1.0 - 0.5) < 0.42)
    tone = 0.65 + 0.35 * rng.random((COURSES, 40)).astype(np.float32)[course, brick.astype(int) + 8 * (x > 0) + 16 * (z > 0)]
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "coat": np.zeros(n, np.float32), "lane": lane, "up": up,
            "bristle": lane < 0.72, "ragged": (0.16 * rng.random(len(cube.runs))).astype(np.float32)[run],
            "course": course, "laid": laid, "tone": tone, "post": post, "along": (side / 2.7 + 0.5).astype(np.float32),
            "stroke": 9.0, "board": -1, "drips": [], "rain": 0.0, "wash": 99.0, "hit": np.zeros(COURSES, np.float32),
            "posts": [i for i, r in enumerate(cube.runs) if post[r.start]], "bar": 0}


def render(f, rgb):
    st, c, k, cube = f.state, f.colour, f.knob, f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0 if f.freeze else 1
    alive = min(1.0, 3 * f.energy)
    chalk, brick, hot, rain = c["chalk"], c["brick"], c["hot"], c["rain"]
    coat, up = st["coat"], st["up"]
    if f.discontinuity:
        coat[:] = 0
        st["drips"].clear()
        st["wash"], st["stroke"] = 99.0, 9.0

    def put(amount, colour):
        some = np.flatnonzero(amount > 0.004)
        rgb[some] += np.outer(amount[some], colour).astype(np.float32)

    late = s.drops > 0 and s.drops % 2 == 0
    pouring = s.storm > 0.6 or s.since < 8
    st["wash"] += beats
    if s.drop or f.pad["wash"].pressed:
        st["wash"] = 0.0
        coat[st["lane"] < 0.5] = 1.0              # the whole house stands white, for a moment
        st["drips"].clear()
    wash = st["wash"]

    # --- the brush, one board a bar -------------------------------------------------
    painting = not pouring or late and s.since > 8 and s.scene % 2 == 1
    st["bar"] += ear.beat
    if painting and (ear.beat and st["bar"] % 4 == 0 or st["stroke"] > 5):
        st["stroke"] = 0.0
        st["board"] = (st["board"] + 1) % len(BOARDS)
        a, b = BOARDS[st["board"]]
        # what was put on the last board starts to run
        for corner in (a, b):
            for _ in range(2):
                near = [r for r in st["posts"] if (cube.xyz[cube.runs[r]].mean(0)[[0, 2]] * cube.corner_xyz[corner][[0, 2]] > 0).all()]
                st["drips"].append([int(near[int(cube.rng.integers(len(near)))]), 0.98, 0.10 + 0.16 * float(cube.rng.random())])
        st["drips"] = st["drips"][-14:]
    st["stroke"] += way * beats
    coat *= np.exp(-beats / (3.0 if pouring else 4.5 + 8.0 * (1 - s.drive)))
    # The rain takes the paint off from the roof down, each strip at its own pace
    if wash < 12:
        line = 1.12 - 0.30 * max(0.0, wash - 0.4)
        coat[up > line + st["ragged"]] = 0.0
    load = 0.55 + 0.45 * ear.thump * s.drive
    put(coat * np.sqrt(coat) * (0.50 + 0.35 * np.exp(-wash / 1.2)) * k["paint"] * alive, chalk)
    slap = h.level * h.shine
    if painting and st["stroke"] < 4 and st["board"] >= 0:
        a, b = BOARDS[st["board"]]
        idx, along = cube.route(a, b)
        # it's dragged: a quick start, a slow finish
        front = 1.2 * (1 - (1 - min(1.0, st["stroke"] / 3.2)) ** 1.7)
        behind = front - along - st["ragged"][idx]
        wet = (behind > 0) & st["bristle"][idx]
        coat[idx[wet]] = np.maximum(coat[idx[wet]], np.exp(-1.2 * behind[wet]))
        head = (behind > 0) & (behind < 0.13 + 0.20 * slap)
        glow = head * (0.55 + 0.6 * slap) * load / 0.8 * (st["stroke"] < 3.4)
        rgb[idx] += np.outer(glow * alive * k["paint"] * s.hero_light, chalk).astype(np.float32)

    # --- drips -----------------------------------------------------------------------
    if h.note and painting and len(st["drips"]) < 14:
        st["drips"].append([int(st["posts"][int(cube.rng.integers(len(st["posts"])))]), 0.98, 0.22])
    for drip in st["drips"]:
        drip[1] -= way * beats * drip[2] * (0.35 + 1.3 * (drip[1] * 7 % 1.0))     # it hangs, then runs
        part = cube.runs[drip[0]]
        y = up[part]
        bead = np.abs(y - drip[1]) < 0.028
        tail = (y > drip[1]) & (y < drip[1] + 0.30)
        rgb[part] += np.outer((bead * 0.95 + tail * 0.22) * alive, chalk).astype(np.float32)
    st["drips"] = [d for d in st["drips"] if d[1] > 0.02]

    # --- the downpour ------------------------------------------------------------------
    st["hit"] *= np.exp(-dt / (0.45 * s.span))
    if h.note:
        at = int(np.clip(1 + h.pitch * (COURSES - 2), 0, COURSES - 1))
        st["hit"][[at, max(0, at - 1)]] = 1.0
    if s.storm > 0.05 and (s.drops or f.track is None or wash < 40):
        wet = min(1.0, s.storm * 1.3) if pouring else s.storm * 0.5
        st["rain"] += way * beats * 0.85
        blown = late and s.scene % 2 == 0
        fall = up * 1.5 + st["rain"] * (0.8 + 0.5 * st["lane"]) + st["lane"] * 7
        gust = st["along"] * 1.5 + st["rain"] * (0.9 + 0.5 * st["lane"]) + st["lane"] * 7
        phase = (np.where(st["post"], fall, gust) if blown else fall) % 1.0
        some = st["lane"] > (0.30 if s.scene % 3 == 0 else 0.5)
        falls = some & (phase < 0.13) & (~st["post"] if blown else st["post"])
        put(falls * 0.80 * wet * alive * k["rain"], rain)
        # the sludge at the waterline
        if wash < 5:
            line = 1.12 - 0.30 * max(0.0, wash - 0.4) + st["ragged"]
            put((np.abs(up - line + 0.05) < 0.06) * alive, chalk)
        # a second line follows it down, and leaves the bricks bare
        bare = up > 1.12 - 0.30 * max(0.0, wash - (1.0 if late else 2.6))
        odd = (st["course"] + ear.beats) % 2 == 0          # every other course steps on the beat
        rows = st["course"] % (2 if s.scene % 2 else 4) != 3     # some courses are still under the boards
        shown = bare & st["laid"] & rows
        put(shown * st["tone"] * (0.13 + odd * (0.29 + 0.45 * ear.thump)) * wet * alive, brick)
        rgb *= s.light
        blaze = st["hit"][st["course"]] * st["laid"] * bare
        put(blaze * 1.05 * wet * alive * s.hero_light, hot)
    else:
        rgb *= s.light
    f.light("wash", rain, 0.3 + 0.7 * s.storm)
