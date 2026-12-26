"""An electrode cap on a skull. Eight cold contacts, one in each corner, twitch in eight rhythms that have
nothing to do with each other, and a green pen scratches what it hears along the top of the frame, dropping
down a post when it hits something hard. Before a drop they start to agree. The drop is the seizure: all eight
throw one needle along the edges on the beat, so for an instant they meet and the skull is a single outline,
and the trace goes flat. After that the fit moves: one half against the other, then a wave from one bad corner.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Cerebral", "artist": "Boys Noize/Pilo", "bpm": 130.0, "seconds": 256}
SWATCHES = {"contact": "#d4ecff", "trace": "#12ff3a", "wave": "#6a00ff"}
PERIODS = np.array([7, 11, 5, 13, 9, 17, 6, 15])  # in sixteenths: no two contacts share one
PAPER = 512


def setup(cube):
    at = Place(cube)
    p = np.abs(cube.xyz)
    # Needles run on the one rod at the very outside of each edge, contacts fill their corner
    outer = (p > 1.27).sum(axis=1) >= 2
    top = np.flatnonzero((cube.xyz[:, 1] > 0.95) & (np.sort(p, axis=1)[:, 0] < 1.0))
    posts = np.flatnonzero(cube.posts & outer & (cube.xyz[:, 1] > -1.0))
    x, z = cube.xyz[:, 0], cube.xyz[:, 2]
    big = np.maximum(np.abs(x), np.abs(z)) + 1e-6  # distance round a square, so the pen's speed is even
    a, b = x / big, z / big
    round_ = np.where(b >= np.abs(a), 1 + a, np.where(a >= np.abs(b), 3 - b, np.where(b <= -np.abs(a), 5 - a, 7 + b))) / 8
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "near": at.near, "arm": at.gaps.min(axis=1) * 2.6,
            "gap": [np.linalg.norm(cube.xyz - c, axis=1).astype(np.float32) for c in cube.corner_xyz],
            "outer": outer, "piece": at.corner.copy(), "cross": np.flatnonzero(cube.diagonals),
            "top": top, "high": cube.xyz[top, 1] > 1.15, "posts": posts, "drop": 1.0 - cube.xyz[posts, 1],
            "cell": (round_[top] * PAPER).astype(int) % PAPER, "pcell": (np.round(round_[posts] * 4 - 0.0) / 4 * PAPER).astype(int) % PAPER,
            "paper": np.zeros(PAPER, np.float32), "ink": np.zeros(PAPER, np.float32), "pen": 0.0,
            "reach": np.zeros(8), "hot": np.zeros(8), "tick": -1, "clock": 0.0, "waves": [], "fit": 0.0,
            "flat": 0.0, "bad": 5, "wait": 0.0, "side": cube.corner_xyz[:, 0] > 0}


def render(f, rgb):
    v, c, h = f.state, f.colour, f.state["hero"]
    s = v["score"].follow(f, h)
    ear, b, rng = s.ear, f.dt / s.span, f.cube.rng
    if f.discontinuity:
        v["waves"].clear()
        v["ink"][:] = 0
        v.update(fit=0.0, flat=0.0)
    alive = min(1.0, 4 * f.energy)
    goal = s.storm * (s.drive > 0.4 or s.since < 12)
    v["fit"] += (goal - v["fit"]) * (1 - np.exp(-b / (0.4 if goal > v["fit"] else 1.5)))
    if s.drop:
        v["fit"] = v["flat"] = 1.0
        v["waves"].clear()
        v["reach"][:], v["hot"][:] = 1.5, 1.35
    fit = v["fit"] > 0.6
    # Every fit starts with all eight. How it goes on is different each time
    scene = 0 if s.since < 7.5 else (s.scene + max(0, s.drops - 1)) % 3
    v["flat"] += ((1.0 if fit else 0.0) - v["flat"]) * (1 - np.exp(-b / 0.7))

    # --- when each contact fires ------------------------------------------------------------------------
    v["clock"] = np.round(v["clock"]) if ear.beat else v["clock"] + b
    tick = int(v["clock"] * 4)
    new = tick != v["tick"]
    v["tick"] = tick
    v["reach"] *= np.exp(-b / (0.30 if fit else 0.45))
    v["hot"] *= np.exp(-b / (0.42 if fit else 0.30))
    v["wait"] += b

    def fire(which, reach, hot=1.0):
        v["reach"][which] = np.maximum(v["reach"][which], reach)
        v["hot"][which] = np.maximum(v["hot"][which], hot)

    if not fit:
        awake = alive * min(1.0, 0.35 + ear.air + 0.5 * ear.rumble)
        if new and awake > 0.3:
            agree = max(ear.lift, 0.0)  # near a drop they fall into step, one after the other
            own = (tick + 3 * np.arange(8)) % PERIODS == 0
            step = tick % 4 == 0
            own = np.where(np.arange(8) < 8.5 * agree, step, own)
            for k in np.flatnonzero(own):
                fire(k, (0.25 + 0.55 * PERIODS[k] / 17) * (1 - 0.3 * agree), 0.9 * awake)
        if h.note and v["wait"] > 1.5:  # something really hits one: it sends a wave through the rest
            k = int(rng.integers(8))
            fire(k, 1.1, 1.2)
            v["waves"] = v["waves"][-1:] + [[0.0, k, 0.8]]
            v["wait"] = 0.0
    elif ear.beat:
        if scene == 0:
            fire(slice(None), 1.38, 1.25)
        elif scene == 1:  # one half against the other
            fire(np.flatnonzero(v["side"] == (ear.beats % 2 == 0)), 1.7, 1.25)
        elif ear.beats % 2 == 0:  # out of one bad corner, reaching the others late
            if ear.beats % 16 == 0:
                v["bad"] = int(rng.integers(8))
            fire(v["bad"], 1.9, 1.3)
            v["waves"] = v["waves"][-1:] + [[0.0, v["bad"], 1.0]]

    # --- waves under the bone ---------------------------------------------------------------------------------
    for one in v["waves"]:
        was = one[0]
        one[0] += b * 2.6
        gap = v["gap"][one[1]]
        if fit:  # each contact it gets to goes off too
            far = np.linalg.norm(f.cube.corner_xyz - f.cube.corner_xyz[one[1]], axis=1)
            hit = np.flatnonzero((far > was) & (far <= one[0]) & (far > 0.1))
            if len(hit):
                fire(hit, 0.75, 1.0)
        ring = np.abs(gap - one[0]) < (0.19 if fit else 0.07)
        rgb += c["wave"] * (ring * one[2] * alive * np.clip((4.6 - one[0]) / 1.5, 0, 1))[:, None]
    v["waves"] = [one for one in v["waves"] if one[0] < 4.6]

    # --- the pen ------------------------------------------------------------------------------------------------
    move = b / 8  # once round in two bars
    first = int(v["pen"] * PAPER)
    v["pen"] = v["pen"] + move
    cells = np.arange(first, int(v["pen"] * PAPER) + 1) % PAPER
    v["pen"] %= 1.0
    jolt = max(1.1 * h.level * h.on, 0.9 * ear.thump, 0.7 * ear.crack)
    v["paper"][cells] = jolt * (1 - v["flat"])
    v["ink"] *= np.exp(-b / 6)
    v["ink"][cells] = 1.0
    ink, paper = v["ink"][v["cell"]], v["paper"][v["cell"]]
    scratch = np.where(v["high"], paper > 0.45, paper <= 0.45)
    line = scratch * (0.12 + 0.75 * ink ** 2) * (ink > 0.3)
    # In the fit it isn't a trace any more, just one steady line the whole way round
    line = line * (1 - v["flat"]) + ~v["high"] * 0.5 * v["flat"]
    head = np.abs((v["cell"] - v["pen"] * PAPER + PAPER / 2) % PAPER - PAPER / 2) < 9
    line = np.maximum(line, head * scratch * 1.2 * (1 - v["flat"]))
    rgb[v["top"]] += c["trace"] * (line * alive * s.hero_light)[:, None]
    down = v["paper"][v["pcell"]] * 1.7
    spike = (v["drop"] < down) * v["ink"][v["pcell"]] ** 2 * (down > 0.7)
    rgb[v["posts"]] += c["trace"] * (spike * 0.8 * alive * (1 - v["flat"]))[:, None]
    rgb *= s.light

    # --- the contacts and their needles, over everything ------------------------------------------------------------
    rgb[v["cross"]] = np.maximum(rgb[v["cross"]], c["contact"] * (0.075 * alive * s.hero_light))
    hot = v["hot"][v["near"]]
    reach = v["reach"][v["near"]]
    needle = v["outer"] & (v["arm"] < reach + 0.05)
    lit = np.where(needle | v["piece"], hot, 0) * (hot > 0.20) * alive * s.hero_light
    on = lit > 0
    rgb[on] = np.maximum(rgb[on] * 0.3, c["contact"] * lit[on][:, None])
