"""One big coin, standing on its edge inside the cube, that can't decide to fall.

You never see the coin, only where the frame cuts it: brass on the heads side, verdigris on the
tails side, a dark slit between. Four ideas:
- Hesitation. Nothing here moves evenly. Every turn creeps, hangs, leans back a touch, then goes at once.
- Balance. The intro is a hair-thin coin on its edge, a few hard cuts of light teetering. In the
  breakdown it leans further and further, stops, and holds its breath.
- Toppling. The first drop is the fall: it keels over, hits the floor and rattles round on its rim,
  lower and faster, like a real spun coin, until it's flat. At the second drop it's tossed instead,
  flipping up to the roof to be caught there. After that it flips, tips its weight from side to
  side, knocks over a row of coins, meets a second coin, or spins on its edge.
- The glint. The stab this tune hangs on is a white-hot spark struck off the rim. Each one lands on
  another place where the coin meets the frame and rides along with it, while the coin dims for it.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hesitation", "artist": "Colombo", "bpm": 125, "seconds": 310}
SWATCHES = {"heads": "#ffa012", "tails": "#00c79a", "copper": "#ff3f0a", "glint": "#fff3da"}
KNOBS = {"thick": Knob(1.0, 0.5, 2.0), "trail": Knob(1.0, 0.0, 2.0), "glint": Knob(1.0, 0.0, 1.5)}
PADS = {"topple": Pad("fire", "copper"), "hold breath": Pad("hold", "tails")}
FLOOR, RIM, PI = -1.28, 1.5, np.pi


def setup(cube):
    half = float(np.abs(cube.corner_xyz).max())
    ends = [(a, a ^ bit) for a in range(8) for bit in (1, 2, 4) if a < a ^ bit]
    return {"hero": Hero("stab", 300, 1500), "score": Score(), "at": Place(cube), "half": half,
            "xyz": np.array(cube.xyz, np.float32), "from": cube.corner_xyz[[a for a, _ in ends]],
            "to": cube.corner_xyz[[b for _, b in ends]],
            "heat": np.zeros((cube.n, 2), np.float32), "clock": 0.0, "fell": 99.0, "falls": 0,
            "sparks": [], "count": 0, "lean": 0.0, "act": 0.0}


def dither(p):
    """0 to 1 the way this coin moves: creep, hang, lean back, then all at once. Repeats each turn."""
    n, p = np.floor(p), p % 1.0
    creep = 0.13 * np.sin(PI * min(p / 0.62, 1.0))
    go = np.clip((p - 0.62) / 0.38, 0, 1)
    return n + creep + go * go * (3 - 2 * go)


def coin(yaw, tilt, at=(0, 0, 0)):
    """A coin's plane. Tilt 0 lies flat, a quarter turn stands on its edge."""
    n = np.array([np.sin(tilt) * np.cos(yaw), np.cos(tilt), np.sin(tilt) * np.sin(yaw)], np.float32)
    return n, float(n @ np.asarray(at, np.float32))


def rattle(q):
    """A fallen coin going round on its rim. q 0 to 1, flat at 1."""
    tilt = 0.75 * (1 - q) ** 0.75
    yaw = 2 * PI * (6.5 * (1 - (1 - q) ** 0.55))
    return coin(yaw, tilt, (0, FLOOR + RIM * np.sin(tilt), 0)), yaw, tilt


def crossings(s, plane):
    """Where the coin meets the twelve edges."""
    n, d = plane
    a, b = s["from"] @ n - d, s["to"] @ n - d
    hit = np.flatnonzero(a * b < 0)
    if not len(hit):
        return np.zeros((0, 3), np.float32)
    k = a[hit] / (a[hit] - b[hit])
    pts = s["from"][hit] + (s["to"][hit] - s["from"][hit]) * k[:, None]
    return pts[np.argsort(np.arctan2(pts[:, 2], pts[:, 0]) + 0.01 * pts[:, 1])]


def hard(d, half):
    return np.clip((half - np.abs(d)) / 0.025 + 0.5, 0, 1)


def render(f, rgb):
    m, col, k = f.state, f.colour, f.knob
    h, g, xyz = m["hero"], m["at"], m["xyz"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["heat"][:] = 0
        m["sparks"].clear()
        m["fell"] = 99.0
    held = f.pad["hold breath"].held or f.freeze
    # A clock in beats, pulled gently on to the beat
    if not held:
        m["clock"] += beats
        if ear.drive > 0.4:
            m["clock"] += (((f.audio.beat - m["clock"] + 0.5) % 1) - 0.5) * min(1.0, 3 * f.dt)
    m["fell"] += beats
    if s.drop or f.pad["topple"].pressed:
        m["fell"], m["clock"] = 0.0, 0.0
        m["falls"] += 1
        m["heat"][:] = 0
    c, fell = m["clock"], m["fell"]
    alive = min(1.0, 0.25 + 3 * f.energy)
    storm = s.storm > 0.45
    kick = ear.thump * s.drive
    copper = np.zeros(g.n, np.float32)
    others, white = [], None
    half, shine, trail = 0.24 + 0.20 * kick, 0.95, 0.9
    quarter = PI / 2

    if fell < 8 and m["falls"] % 2:  # the fall
        if fell < 1:
            tilt = quarter + (0.75 - quarter) * fell**1.6
            main = coin(0.0, tilt, (0, FLOOR + RIM * np.sin(tilt), 0))
            half, trail = 0.5, 1.3
        else:
            main, yaw, tilt = rattle((fell - 1) / 7)
            half, trail = 0.32, 0.8
            # Where the rim touches the floor
            toward = (xyz[:, 0] * np.cos(yaw) + xyz[:, 2] * np.sin(yaw)) / 1.3
            copper = (xyz[:, 1] < FLOOR + 0.3) * (toward > 0.45).astype(np.float32)
            if fell > 7:  # flat at last
                copper = (xyz[:, 1] < FLOOR + 0.3) * 1.0
        shine = 1.0
    elif fell < 8:  # the toss
        up = fell / 8
        main = coin(0.6 + 0.25 * fell, PI * 5 * up * (1.3 - 0.3 * up), (0, FLOOR + 2.56 * (1 - (1 - up) ** 2), 0))
        half, shine, trail = 0.36, 1.0, 0.8
        copper = (xyz[:, 1] < FLOOR + 0.3) * float(max(0, 1 - fell / 1.5))
        if fell > 7.2:
            copper = copper + (xyz[:, 1] > 1.0)
    elif storm:
        order = (3, 4, 1, 0, 2) if m["falls"] and m["falls"] % 2 == 0 else (2, 1, 0, 3, 4)
        scene = order[int(s.scene) % 5]
        if scene == 0:  # flips, hanging between each
            main = coin(quarter * (c // 8) + 0.35, quarter + PI * dither(c / 2))
            half += 0.06
        elif scene == 1:  # the weight goes from side to side
            swing = dither(c / 4)
            side = np.cos(PI * swing)
            axis = 0 if c % 32 < 16 else quarter
            main = coin(axis, quarter - 0.38 * np.cos(PI * dither(c / 4 + 0.12)), (1.12 * side * np.cos(axis), 0, 1.12 * side * np.sin(axis)))
            half, trail = 0.34 + 0.14 * kick, 1.2
        elif scene == 2:  # a row of coins knocks itself over, then stands up the other way
            turn, p = divmod(c / 8, 1.0)
            axis = quarter * (turn % 2)
            for i in range(5):
                go = np.clip((p * 8 - 1.5 - 0.75 * i) / 1.1, 0, 1)
                pos = -1.05 + 0.5 * i
                plane = coin(axis, quarter - 0.62 * go**2, (pos * np.cos(axis), -0.4, pos * np.sin(axis)))
                others.append((plane, 0.10 + 0.06 * (0 < go < 1) + 0.03 * kick, 0.55 + 0.45 * (0 < go < 1)))
            main = others[int(np.clip((p * 8 - 1.5) / 0.75, 0, 4))][0]
            half, trail = 0.14, 0.7
        elif scene == 3:  # two coins, white where they meet
            main = coin(quarter / 2 + quarter * dither(c / 4), 1.15)
            second = coin(-quarter * dither(c / 4 + 0.5), quarter + 0.45)
            others.append((second, 0.36, 0.7))
            half, shine, trail = 0.36, 0.7, 0.4
            white = second
        else:  # spinning on its edge, stopping to change its mind
            turn = dither(c / 8)
            main = coin(2 * PI * turn * (1 if m["falls"] % 2 else -1) + 0.3, quarter + 0.22 * np.sin(PI * c / 2))
            half, trail = 0.24 + 0.18 * kick, 1.2
    elif s.drive > 0.4:  # the intro: a hair-thin coin on its edge
        act = min(3, s.opened // 16)
        main = coin(quarter / 2 * dither(c / 4) + 0.2, quarter + (0.10 + 0.07 * act) * np.sin(PI * dither(c / 2)))
        half, shine, trail = 0.09 + 0.025 * act + 0.14 * kick, 0.9, 0.2 * act
    else:  # the breakdown: leaning, leaning
        want = 0.25 + 0.85 * min(1.0, s.calm / 28)
        m["lean"] += (want - m["lean"]) * min(1.0, beats / 4)
        breath = np.sin(PI * c / 8)
        hush = np.clip(s.togo / 8, 0, 1)
        main = coin(0.3 + PI * c / 48, quarter - m["lean"] * (0.65 + 0.35 * breath * hush))
        half, shine, trail = 0.2 + 0.08 * breath, (0.8 + 0.2 * breath) * alive, 1.2
        # a ghost of the coin, a little behind: the fall it's thinking about
        ghost = coin(0.3 + PI * c / 48, quarter + m["lean"] * (0.65 + 0.35 * breath * hush))
        others.append((ghost, 0.11, 0.5 * alive))
    if s.drive > 0.4 or fell < 8:
        m["lean"] = 0.0
    half *= k["thick"] * f.size

    # --- the coin: heads on one side of a dark slit, tails on the other ---
    dim = 1 - 0.45 * h.shine * h.level
    d = xyz @ main[0] - main[1]
    body = hard(d, half)
    slit = np.clip((np.abs(d) - 0.018) / 0.012, 0, 1) if half > 0.12 else 1.0
    heads = d > 0
    heat = m["heat"]
    if f.dt:
        heat *= np.exp(-beats / 0.45)
    heat[:, 0] = np.maximum(heat[:, 0], body * heads)
    heat[:, 1] = np.maximum(heat[:, 1], body * ~heads)
    old = np.where(heat > 0.12, heat, 0) ** 1.6 * (0.42 * trail * k["trail"])
    now = np.stack((body * heads * slit, body * ~heads * slit), 1) * shine
    paint = np.maximum(old * (1 - body[:, None]), now) * dim
    for plane, thick, bright in others:
        e = xyz @ plane[0] - plane[1]
        lit = hard(e, thick) * bright * dim
        paint[:, 0] = np.maximum(paint[:, 0], lit * (e > 0))
        paint[:, 1] = np.maximum(paint[:, 1], lit * (e <= 0))
    rgb += paint[:, :1] * col["heads"] + paint[:, 1:] * col["tails"]
    if white is not None:
        both = body * hard(xyz @ white[0] - white[1], 0.36)
        rgb += both[:, None] * col["glint"]
    rgb += (copper * dim)[:, None].astype(np.float32) * col["copper"]
    rgb *= s.light * (0.35 + 0.65 * alive)

    # --- the glint: a spark on the rim for each stab ---
    pts = crossings(m, main)
    if h.note and len(pts):
        m["count"] += 1
        # Go across the coin each time, further round for a brighter stab
        m["sparks"] = m["sparks"][-2:] + [[0.0, m["count"] * 0.38 + 0.25 * h.pitch, h.level]]
    glow = np.zeros(g.n, np.float32)
    for i, spark in enumerate(m["sparks"]):
        spark[0] += beats
        if not len(pts):
            continue
        last = i == len(m["sparks"]) - 1
        p = pts[int(spark[1] % 1 * len(pts))]
        bright = max(np.exp(-spark[0] / 0.4), 0.7 * h.level * h.on * last)
        size = 0.30 + 0.28 * np.exp(-spark[0] / 0.25)
        gap = np.abs(xyz - p).sum(axis=1)  # a diamond, as a glint is
        glow = np.maximum(glow, np.clip((size - gap) / 0.05, 0, 1) * bright)
    m["sparks"] = [v for v in m["sparks"] if v[0] < 2.5]
    glow *= k["glint"] * s.hero_light * min(1.0, 4 * f.energy)
    rgb *= (1 - 0.8 * np.minimum(glow, 1))[:, None]
    rgb += glow[:, None] * col["glint"]
