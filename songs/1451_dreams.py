"""A mobile over a cot at night. Two crossed bars turn slowly under the roof, and from their ends hang
a felt moon, a star, a cloud and a sleepy fish, each on its own thread and turning at its own lazy
speed. Each note of the tune warms one of them. At the drop the threads are let go: the four swim off
round the room and their big soft shadows pass over a slate-blue floor. The second time the fish leads
the others round in a line, and the lamp is on: the floor is butter and the shadows are deep blue."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "Dreams", "artist": "Command Strange", "bpm": 174, "seconds": 310}
SWATCHES = {"butter": "#ffc23c", "milk": "#fff0c4", "slate": "#3358a0", "night": "#10205c", "felt": "#ff8f5a"}
TAU = 2 * np.pi
HANG = np.array([-0.95, 0.42, -0.30, 0.90], np.float32)     # how low the moon, star, cloud and fish hang


def ring(a, r=1.18):
    """A point on the square path under the rails, for an angle in turns."""
    x, z = np.cos(TAU * a), np.sin(TAU * a)
    k = r / np.maximum(np.abs(x), np.abs(z))
    return x * k, z * k


def setup(cube):
    at = Place(cube)
    return {
        "hero": Hero("lead", 380, 1300), "score": Score(fade=False), "xyz": cube.xyz.astype(np.float32),
        "around": at.around.astype(np.float32), "up": at.up.astype(np.float32),
        "roof": (at.up > 0.955).astype(np.float32),
        "rug": np.flatnonzero((at.up < 0.30) & ~at.post & (~at.corner | (at.up < 0.05))),
        "middle": np.abs(at.lane - 0.5) < 0.3,
        "bar": 0.0, "own": np.zeros(4), "warm": np.zeros(4), "next": 0, "loose": 0.0,
        "swim": 0.0, "where": np.zeros((4, 3), np.float32), "sway": 0.0,
    }


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f, h)
    if f.discontinuity:
        v["loose"], v["warm"][:] = 0.0, 0.0
    way = 0.0 if f.freeze else -1.0 if f.reverse else 1.0
    beats = f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    storm = s.storm > 0.6 and s.drops > 0
    lamp = s.drops > 1
    v["loose"] += (float(storm) - v["loose"]) * (1 - np.exp(-beats / (0.35 if storm else 5.0)))
    loose = v["loose"]

    # --- time passes: the bars, and each figure on its own thread ---------------------
    v["bar"] = (v["bar"] + way * beats / 64) % 1.0
    v["own"] = (v["own"] + way * beats * np.array([1 / 24, 1 / 9, 1 / 40, 1 / 15])) % 1.0
    v["swim"] += way * beats / 32
    v["sway"] = (v["sway"] + way * beats / 8) % 1.0
    if h.note:
        v["next"] = (v["next"] + 1) % 4
        v["warm"][v["next"]] = 1.0
    if s.drop:
        v["warm"][:] = 1.6                                 # all four let go together
    v["warm"] *= np.exp(-beats / 1.6)

    hung = v["bar"] + np.arange(4) / 4
    hx, hz = ring(hung)
    w = v["swim"]
    if lamp:                                               # nose to tail behind the fish
        way_ = w * 1.5 + np.array([-0.16, -0.32, -0.48, 0.0])
        lx, lz = ring(way_, 1.2)
        ly = 1.12 * np.clip(2.4 * np.sin(TAU * (w * 0.5 + way_ * 0.5)), -1, 1)
    else:                                                  # each its own way
        way_ = np.array([0.1, 0.35, 0.6, 0.85]) + w * np.array([1.0, -1.5, 0.75, -1.25])
        lx, lz = ring(way_, 1.2)
        ly = 1.12 * np.clip(2.4 * np.sin(TAU * (w * np.array([0.5, 0.75, 0.4, 0.9]) + np.array([0.9, 0.3, 0.6, 0.2]))), -1, 1)
    bob = 0.05 * np.sin(TAU * (v["sway"] + np.arange(4) / 4))
    here = np.stack((hx + (lx - hx) * loose, HANG + bob + (ly - HANG) * loose, hz + (lz - hz) * loose), 1).astype(np.float32)
    hush = 0.30 + 0.70 * float(np.clip((s.togo - 1) / 5, 0, 1)) if not storm else 1.0   # a held breath first

    # --- floor: a lit rug that the shadows cross, only once they're loose -------------
    if loose > 0.03:
        e = v["rug"]
        rug = np.full(len(e), 0.78 + 0.22 * s.ear.thump, np.float32)
        for k in range(4):
            hx_, hy_, hz_ = (float(q) for q in here[k])
            gap = np.hypot(v["xyz"][e, 0] - hx_, v["xyz"][e, 2] - hz_)
            size = 0.62 + 0.18 * (hy_ + 1.2)                 # higher up, a bigger shadow
            rug *= np.clip((gap - size) / 0.12, 0, 1)
        rgb[e] += (rug * loose * alive)[:, None] * (c["butter"] * 0.62 if lamp else c["slate"])
        if lamp:
            rgb[e] += ((rug < 0.02) * 0.45 * loose * alive)[:, None] * c["night"]

    # --- the cut threads drop down all four posts ------------------------------------
    if s.since < 5:
        top = 1.02 - 0.05 * s.since - 0.07 * s.since**2
        falling = v["middle"] * (v["up"] < top) * (v["up"] > top - 0.42) * (v["up"] > 0.05) * (v["around"] * 4 % 1.0 > 0.3) * (v["around"] * 4 % 1.0 < 0.7)
        rgb += (falling * 0.85)[:, None] * c["butter"]

    # --- the two bars: four knots riding round the roof, and the threads below them ----
    if loose < 0.97:
        held = (1 - loose) * alive * hush
        for k in range(4):
            near = np.flatnonzero(np.abs((v["around"] - float(hung[k]) + 0.5) % 1.0 - 0.5) < 0.030)
            tight = np.abs((v["around"][near] - float(hung[k]) + 0.5) % 1.0 - 0.5) < 0.022
            up = v["up"][near]
            thread = (up < 0.955) * (v["xyz"][near, 1] > here[k, 1] + 0.35) * v["middle"][near]
            rgb[near] += ((v["roof"][near] * tight * 0.75 + thread * 0.30) * held)[:, None] * c["slate"]
        across = v["roof"] * (np.abs((v["around"] * 4 - v["bar"] * 4 + 0.5) % 1.0 - 0.5) < 0.26)
        rgb += (across * 0.20 * held)[:, None] * c["slate"]

    # --- the figures, always the brightest ---------------------------------------------------
    for k in range(4):
        grown = (1.15 + 0.40 * loose)
        d = v["xyz"] - here[k]
        close = np.flatnonzero(np.abs(d).max(axis=1) < 0.95 * grown)
        if not len(close):
            continue
        p = d[close] / np.float32(grown)
        turn = float(TAU * v["own"][k])
        ca, sa = float(np.cos(turn)), float(np.sin(turn))
        a, b, y = p[:, 0] * ca + p[:, 2] * sa, p[:, 2] * ca - p[:, 0] * sa, p[:, 1]
        r = np.sqrt(a * a + b * b + y * y)
        if k == 0:                                         # a crescent: a ball with a ball bitten out
            bite = np.sqrt(np.square(a - 0.34) + b * b + np.square(y - 0.14))
            shape = inside(np.maximum(r - 0.62, 0.46 - bite))
            tone = c["milk"]
        elif k == 1:                                       # five points, turning like a wheel
            angle = np.arctan2(y, np.where(np.abs(a) > np.abs(b), a, b)) + turn
            point = np.abs((angle * 5 / TAU) % 1.0 - 0.5) * 2
            shape = inside(r - (0.30 + 0.52 * point * point))
            tone = c["butter"]
        elif k == 2:                                       # lumps on a flat base
            lump = 0.52 + 0.13 * np.cos(9 * a + turn) * np.cos(9 * b)
            shape = inside(np.maximum(np.sqrt(a * a + b * b + 2.2 * y * y) - lump, -0.16 - y)) * 0.8
            tone = c["slate"] * 0.45 + c["milk"] * 0.45
        else:                                              # a long body, scales and a tail that wags
            wag = 0.16 * float(np.sin(TAU * v["sway"] * 2)) * np.clip(-a, 0, 1)
            body = np.sqrt(a * a * 0.42 + b * b + 2.6 * np.square(y - wag)) - 0.44
            scales = 0.45 + 0.55 * ((a / 0.16 + v["sway"] * 4) % 1.0 < 0.6)
            shape = inside(body) * scales
            tone = c["felt"]
        warm = v["warm"][k]
        glow = shape * min(1.0, 0.42 + 0.33 * loose + 0.58 * warm) * alive * hush
        rgb[close] *= (1 - np.clip(shape, 0, 1))[:, None]
        rgb[close] += glow[:, None] * (tone + (c["milk"] - tone) * 0.35 * min(1.0, warm))
