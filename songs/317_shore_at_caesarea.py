"""A walk along the shore at Caesarea, after the prayer: sand, water, the light of the sky, a breath.

Four level lines lie across the cube, ochre at the foot, then teal, deep blue, and a pale one along the
very top. Each stirs in its own slow time and none keeps the others' count. Somebody walks round the
sand, one warm footprint to each step, and the water takes the prints behind them. The voice is the top
line: it opens from the near corner as far as the breath reaches. The posts stay black the whole way.
At the drop lightning runs down them and joins all four lines, and where it lands it races along the
sand. The second time it climbs out of the sea instead and stands there, with the sky and the water
changed places. When the music stops the four lines go on, much lower, because the prayer asks that they never end.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01 Eli Eli (Maduk Remix)", "artist": "", "bpm": 170.0, "seconds": 276}
SWATCHES = {"sand": "#e8820e", "water": "#00a8a0", "sky": "#1026e0", "breath": "#fff3dc",
            "bolt": "#c9c4ff", "ember": "#ff5a10"}

LINES = (-1.28, -0.98, 0.98, 1.33)  # where each line lies along the rails, in metres
POSTS = ((5, 7), (0, 2), (1, 3), (4, 6))  # near, far, left, right
KINDS = 5  # different bolts for each post


def _bolt(cube, low, high, rng):
    """One jagged way down a post: along one bar, a jump to the next bar, and on. A short fork too."""
    pix, t = cube.route(low, high)
    p = cube.xyz[pix]
    mid = np.sign(cube.corner_xyz[low]) * 1.17
    bar = (np.arctan2(p[:, 2] - mid[2], p[:, 0] - mid[0]) / (np.pi / 2) % 4).astype(int)
    breaks = np.sort(rng.uniform(0.06, 0.96, 8))
    at, on = int(rng.integers(4)), np.zeros(len(pix), bool)
    for a, b in zip(np.r_[0.0, breaks], np.r_[breaks, 1.0]):
        on |= (bar == at) & (t >= a - 0.03) & (t <= b + 0.03)
        at = (at + rng.choice((1, 3))) % 4
    fork = rng.uniform(0.35, 0.7)
    on |= (bar == (at + 2) % 4) & (t < fork) & (t > fork - 0.2)
    return pix[on], t[on].astype(np.float32)


def setup(cube):
    g = Place(cube)
    x, z = g.x, g.z
    # Once round the cube is 4, starting at the front left and passing the near corner at 1
    lap = np.where((np.abs(z) >= np.abs(x)) & (z > 0), 0.5 + x / 2, np.where((np.abs(x) > np.abs(z)) & (x > 0), 1.5 - z / 2,
                   np.where(np.abs(z) >= np.abs(x), 2.5 - x / 2, 3.5 + z / 2))).astype(np.float32) % 4
    y = cube.xyz[:, 1]
    rows = []
    for k, level in enumerate(LINES):
        pix = np.flatnonzero((np.abs(y - level) < 0.065) & ~g.post)
        rows.append((pix, lap[pix]))
    sand, near = rows[0]
    inner = np.maximum(np.abs(cube.xyz[sand, 0]), np.abs(cube.xyz[sand, 2])) < 1.2
    posts = np.flatnonzero(g.post)
    rng = cube.rng
    return {
        "hero": Hero("voice", 260, 1200), "score": Score(), "rows": rows, "inner": inner,
        "posts": posts, "py": y[posts], "px": g.x[posts], "pz": g.z[posts],
        "bolts": [[_bolt(cube, a, b, rng) for _ in range(KINDS)] for a, b in POSTS],
        "foot": [float(lap[cube.corner[a]].mean()) if a != 1 else 0.0 for a, _ in POSTS],
        "time": np.array([0.0, 1.7, 4.1, 0.6]), "steps": [], "walk": 0.2, "side": 0,
        "strikes": [], "turn": 0, "kind": 0, "reach": 0.0, "low": 0.0, "far": 0.0, "far_at": 2.0, "tide": 0.0,
    }


def _round(a, b):
    """How far apart two places on the lap are."""
    d = np.abs(a - b) % 4
    return np.minimum(d, 4 - d)


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["steps"].clear(), m["strikes"].clear()
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    going = 0.30 + 0.70 * alive  # never quite out
    storm = float(np.clip((s.storm - 0.6) / 0.3, 0, 1))
    second = s.drops >= 2 and s.drops % 2 == 0
    # Sand turns over once in a long while, water every few bars, the sky slower than that
    m["time"] += way * beats * np.array([1 / 90, 1 / 9, 1 / 26, 1 / 40]) * (1 + 0.8 * storm)
    tm = m["time"]
    m["tide"] += ((0.75 if s.drive < 0.5 else 0.25) - m["tide"]) * (1 - np.exp(-beats / 16))

    hues = [c["sand"], c["water"], c["sky"], c["breath"]]
    if second:
        hues[1], hues[2] = hues[2], hues[1]

    # --- the lines along the rails ----------------------------------------------------
    pix, lap = m["rows"][0]
    tau = np.pi / 2  # one lap
    dune = np.sin(tau * (3 * lap) + 2 * np.pi * tm[0]) + 0.7 * np.sin(tau * (5 * lap) - 5 * tm[0])
    sand = (dune > 0.55) * 0.42
    for step in m["steps"]:
        step[2] += beats
    m["steps"] = [k for k in m["steps"] if k[2] < 16]
    if ear.beat and ear.beats % 2 == 0 and alive > 0.3 and not f.freeze:
        m["walk"], m["side"] = (m["walk"] + 0.19) % 4, 1 - m["side"]
        m["steps"].append([m["walk"], m["side"], 0.0])
    prints = np.zeros(len(pix), np.float32)
    for at, side, age in m["steps"]:
        here = (_round(lap, at) < 0.07) & (m["inner"] == bool(side))
        prints[here] = np.maximum(prints[here], 1.0 if age < 1 else 0.8 * (1 - age / 16))
    around = np.zeros(len(pix), bool)
    for at, _, age in m["steps"][-1:]:
        around = _round(lap, at) < 0.22  # the sand is dark where they stand, so the step shows
    sand = np.where(around, 0, sand) * (1 - 0.5 * storm)
    rgb[pix] += hues[0] * (np.maximum(sand, prints) * going)[:, None]

    pix, lap = m["rows"][1]
    swell = np.sin(tau * 2 * lap - 2 * np.pi * tm[1]) + 0.6 * np.sin(tau * 3 * lap + 2 * np.pi * 0.62 * tm[1])
    edge = (swell > 0.62) & (swell < 0.85)
    wet = (swell > 0.62) * (0.38 + 0.22 * ear.rumble) + edge * 0.35
    rgb[pix] += hues[1] * (wet * going)[:, None]

    pix, lap = m["rows"][2]
    haze = np.sin(tau * lap - 2 * np.pi * tm[2]) + 0.45 * np.sin(tau * 3 * lap + 2 * np.pi * 0.4 * tm[2])
    sky = (haze > 0.35) * 0.72
    # Far-off lightning lights one piece of the sky while the beat is there but the storm isn't
    m["far"] *= np.exp(-beats / 0.8)
    if ear.snap and s.drive > 0.5 and storm < 0.2 and m["far"] < 0.12:
        m["far"], m["far_at"] = 1.0, (m["far_at"] + 1.37) % 4
    rgb[pix] += hues[2] * (sky * going)[:, None]
    flicker = (_round(lap, m["far_at"]) < 0.26) * m["far"]
    rgb[pix] += c["bolt"] * (flicker * 0.8 * (1 - storm))[:, None]

    # --- the same four lines where they cross the posts: short marks, rocking like boats --------
    pix, y, px, pz = m["posts"], m["py"], m["px"], m["pz"]
    tilt = 0.10 + 0.34 * storm
    sea = -0.92 + 0.75 * m["tide"] + tilt * (px * np.sin(2 * np.pi * tm[1] * 0.7) + pz * np.cos(2 * np.pi * tm[1] * 0.5))
    air = 0.80 - 0.35 * m["tide"] + tilt * (px * np.cos(2 * np.pi * tm[2]) - pz * np.sin(2 * np.pi * tm[2] * 1.3))
    for level, hue, bright in ((sea, hues[1], 0.75), (air, hues[2], 0.95)):
        rgb[pix] += hue * ((np.abs(y - level) < 0.05) * bright * going)[:, None]

    # --- lightning ------------------------------------------------------------------------
    if s.drop:
        m["strikes"] = [[p, (m["kind"] + p) % KINDS, 0.0, 5.0] for p in range(4)]  # all four, held
        m["kind"] += 1
    elif storm > 0.5 and s.since > 4 and (ear.snap or ear.beat and ear.beats % 4 == 0) and \
            (not m["strikes"] or m["strikes"][-1][2] > 1.4):
        both = s.scene % 2 == 1
        for p in ((m["turn"] % 2 * 2, m["turn"] % 2 * 2 + 1) if both else (m["turn"] % 4,)):
            m["strikes"] = [k for k in m["strikes"] if k[0] != p]
            m["strikes"].append([p, m["kind"] % KINDS, 0.0, 6.0 if second else 1.0])
            m["kind"] += 1
        m["turn"] += 1
    spill = np.zeros(len(m["rows"][0][0]), np.float32)
    lap = m["rows"][0][1]
    for k in m["strikes"]:
        k[2] += beats
        post, kind, age, hold = k
        pix, t = m["bolts"][post][kind]
        front = age / 0.45
        lit = t < front if second else t > 1 - front
        left = 1.0 if age < hold else np.exp(-(age - hold) / 0.55)
        # A standing bolt is brightest at a knot that keeps running along it
        knot = np.abs((t - (age * 0.5 if second else -age * 0.5)) % 1 - 0.5) < 0.12
        power = lit * left * (np.where(knot, 1.0, 0.55) if age > 1 else 1.0)
        hue = c["bolt"] if age < 1 else c["water"] * 0.5 + c["bolt"] * 0.5 if second else c["bolt"]
        rgb[pix] = np.maximum(rgb[pix], hue * power[:, None])
        # and it runs out along the sand both ways from the foot
        run = max(0.0, age - (0.0 if second else 0.45)) * 0.55
        away = _round(lap, m["foot"][post])
        if 0 < run < 1.3:
            spill = np.maximum(spill, ((away < run) & (away > run - 0.35)) * (1 - run / 1.3))
    m["strikes"] = [k for k in m["strikes"] if k[2] < k[3] + 2.5 and (storm > 0.05 or k[2] < 5)]
    pix = m["rows"][0][0]
    rgb[pix] += (c["ember"] * 0.6 + c["bolt"] * 0.4) * spill[:, None]

    rgb *= s.light

    # --- the breath: opens both ways from the near top corner as the voice does -------------------
    want = 0.10 + 1.45 * h.level**2 * (0.3 + 0.7 * h.shine) if alive > 0.1 else 0.16
    m["reach"] += (want - m["reach"]) * (1 - np.exp(-beats / (0.35 if want > m["reach"] else 0.9)))
    m["low"] += (h.shine - m["low"]) * (1 - np.exp(-beats / 0.8))
    pix, lap = m["rows"][3]
    away = _round(lap, 1.0)
    line = (away < m["reach"]) * (0.45 + 0.55 * m["low"])
    lip = np.abs(away - m["reach"]) < 0.05
    rgb[pix] += hues[3] * (np.maximum(line, lip * 1.0) * going * s.hero_light)[:, None]
