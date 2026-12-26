"""An animal too big for the frame. Its neck is a dusty olive arch that lifts from the floor on the
crowd's left, goes over the top and down the right, thin at the head and as deep as the whole cube by
the shoulders, so it takes a long time to pass. Footfalls land under it, one floor corner at a time, and
throw a ring of dust along the ground. The growling bass is the hero: it swells the neck and makes the
head lunge. The tail comes last: at the drop a white whip runs round the front and cracks in a corner.
From then on every snare is that tail, while the herd passes, swings its necks, then rears up."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Diplodocus (Noisia's 'Outer Edges' Remix)", "artist": "Noisia", "bpm": 172, "seconds": 186}
SWATCHES = {"hide": "#76900e", "belly": "#4a5a08", "dust": "#d9700f", "bone": "#fff4dc"}
FEET = ((1, 4), (5, 0))  # corner numbers: a front foot and the back one across from it


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    side = np.stack((1 + x, 1 - y, 1 - x)).argmin(axis=0)
    # How far along the arch: up the left 0-1, over the top 1-2, down the right 2-3
    u = np.choose(side, ((y + 1) / 2, 1 + (x + 1) / 2, 2 + (1 - y) / 2)).astype(np.float32)
    ground = (y < -0.75) & (np.abs(x) < 0.78)
    u[ground] = -50
    foot = np.stack([np.hypot(cube.xyz[:, 0] - c[0], cube.xyz[:, 2] - c[2]) for c in cube.corner_xyz], 1).astype(np.float32)
    near = np.flatnonzero(y < 0.0)  # all a foot can reach
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": g, "u": u, "arch": ~ground,
            "back": ((1 - z) / 2).astype(np.float32), "near": near, "foot": foot[near], "low": (y < -0.75)[near], "shin": np.clip((y[near] + 1) / 2, 0, 1).astype(np.float32),
            "leg": np.clip((y + 1) / 2, 0, 1).astype(np.float32), "shut": (np.abs(x) + 0.0).astype(np.float32),
            "roof": y > 0.78, "steps": [], "whips": [], "walk": 0.0, "lunge": 0.0, "n": 0, "w": 0,
            "swing": 0.0, "rear": np.zeros(2)}


def neck(u, back, head, long, wide=1.0):
    """A tapering neck. ``head`` is how far along the arch it has got."""
    gone = head - u
    on = np.clip(gone * 22, 0, 1) * np.clip((long - gone) * 9, 0, 1)
    deep = 0.10 + 1.15 * wide * np.clip(gone / long, 0, 1)
    on *= np.clip((deep - back) * 14, 0, 1)
    folds = np.where((gone * 6.5) % 1.0 < 0.74, 1.0, 0.16)
    return on * folds, np.clip(1 - gone / 0.16, 0, 1) * on


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        m["steps"].clear(), m["whips"].clear()
    alive = min(1.0, 3 * f.energy)
    full = s.drive if s.drops else 0.0
    scene = (s.scene + s.drops - 1) % 3 if full > 0.4 else 0
    m["walk"] += beats * (0.62 if full > 0.4 else 0.17)
    m["lunge"] = 1.0 if h.note else m["lunge"] * np.exp(-dt / (0.5 * s.span))
    grow = 0.45 + 0.55 * h.level
    hide = np.zeros(f.cube.n, np.float32)
    white = np.zeros_like(hide)
    dust = np.zeros(len(m["near"]), np.float32)

    # --- the neck, always passing ------------------------------------------------
    if full > 0.4 and scene == 1:  # necks swing from the ground like cranes, against each other
        m["swing"] += beats / 8
        for way in (1, -1):
            lean = way * (0.95 * np.sin(2 * np.pi * m["swing"]) + 0.12 * m["lunge"])
            off = np.abs(g.x * np.cos(lean) - (g.y + 1) * np.sin(lean))
            on = np.clip((0.20 + 0.16 * h.level - off) * 16, 0, 1) * (g.y > -0.9)
            hide += on * (g.z * way > -0.3) * (0.55 + 0.45 * grow)
    elif full > 0.4 and scene == 2:  # they rear up: the two sides take turns, all the way to the roof
        for i, x in enumerate((-1, 1)):
            tall = m["rear"][i]
            on = (g.x * x > 0.72) * np.clip((tall - m["leg"]) * 18, 0, 1)
            hide += on * np.where((m["leg"] * 7 - 2 * tall) % 1.0 < 0.74, 1.0, 0.2) * (0.5 + 0.5 * grow)
            white += on * np.clip(1 - np.abs(tall - 0.05 - m["leg"]) / 0.06, 0, 1) * 0.6
    else:
        trip = 3.0 + (1.7 if full > 0.4 else 2.1)
        long = 1.6 if full > 0.4 else 2.0
        on, face = neck(m["u"], m["back"], m["walk"] % trip + 0.12 * m["lunge"], long)
        hide += on * grow
        white += face * (0.35 + 0.5 * m["lunge"])
        if full > 0.4:  # the herd: another comes the other way, farther back, then crosses in front
            on, face = neck(3 - m["u"], m["back"], (m["walk"] + trip / 2) % trip, 1.1, 0.7)
            hide += on * grow
            white += face * 0.6
    np.clip(hide, 0, 1.2, out=hide)

    # --- the bass is its spine, along the roof from the middle out ------------------
    if full > 0.2:
        spine = m["roof"] * np.clip((0.05 + 0.85 * h.level - m["shut"]) * 14, 0, 1)
        hide += spine * full * (0.25 + 0.6 * h.level) * (hide < 0.3)

    # --- footfalls ------------------------------------------------------------------
    step = ear.beat if s.drive > 0.5 else ear.beat and ear.beats % 4 == 0
    if step or ear.kick and s.drive > 0.5 and (not m["steps"] or m["steps"][-1][0] > 0.45):
        m["n"] += 1
        m["steps"] = m["steps"][-2:] + [[0.0, m["n"] % 2]]
        m["rear"][m["n"] % 2] = 1.08
    m["rear"] = np.maximum(m["rear"] - beats * 0.30, 0.22)
    for one in m["steps"]:
        one[0] += beats * (1.0 if s.drive > 0.5 else 0.5)
        for j, corner in enumerate(FEET[one[1]]):
            far, fade = m["foot"][:, corner], np.exp(-one[0] / 1.1)
            leg = (far < 0.42) * np.clip((0.40 - m["shin"]) * 14, 0, 1)
            ring = m["low"] * np.clip(1 - np.abs(far - 1.9 * one[0]) / (0.16 + 0.15 * one[0]), 0, 1)
            dust += (leg * np.exp(-one[0] / 0.7) + 0.9 * ring * fade) * (1.0 if j == 0 else 0.7)

    # --- the tail ---------------------------------------------------------------------
    if s.drop:
        m["whips"] = [[0.0, (s.drops + 1) % 2, 1.0]]  # from the other side the second time
    elif ear.snap and full > 0.5 and s.since > 1.5 and (not m["whips"] or m["whips"][-1][0] > 1.2):
        m["w"] += 1
        m["whips"] = m["whips"][-1:] + [[0.0, m["w"] % 2, 0.0]]
    m["whips"] = [w for w in m["whips"] if w[0] < 4.5]
    for w in m["whips"]:
        w[0] += beats
        big = w[2]
        path = 3 - m["u"] if w[1] else m["u"]
        gone = 3.4 * (w[0] / 0.85) ** 1.4 - path
        reach = 1.0 if big else 0.16  # the first one takes the whole depth of the cube
        lash = np.clip(gone * 14, 0, 1) * np.exp(-np.maximum(gone, 0) / 0.42) * m["arch"] * (m["back"] < reach) * (gone < 4)
        white += lash * (1.25 if big else 0.95) * np.exp(-max(0.0, w[0] - 0.85) / 0.4)
        if w[0] > 0.85:  # and cracks where it ends
            after = w[0] - 0.85
            gap = g.gaps[:, 1 if w[1] else 5]
            star = np.clip((0.16 + 0.42 * min(1.0, after * 5) - gap) * 14, 0, 1)
            white += star * np.exp(-after / (0.7 if big else 0.32)) * 1.2
        if big:  # the whole hide shows behind it for a moment
            hide += np.clip(gone * 8, 0, 1) * m["arch"] * 0.75 * np.exp(-w[0] / 2.2)

    make_way = 1 - 0.55 * np.clip(white, 0, 1)
    tone = c["belly"] + (c["hide"] - c["belly"]) * float(np.clip(0.35 + 0.65 * h.level, 0, 1))
    rgb[m["near"]] += c["dust"] * (dust * alive * s.light)[:, None]
    rgb += tone * (hide * make_way * alive * 1.15 * s.hero_light)[:, None]
    rgb += c["bone"] * (white * alive * s.hero_light)[:, None]
