"""The moon always shows us the same face. A small white ball circles a huge dark blue planet, never
turning: a thin fan of moonlight ties its white side to the planet, and its back is only a black gap.
Each kick is a tide, the planet swelling towards the moon. Each lead note throws a ring off the moon.
At the drop it finally looks round. Its hidden side is burning gold, and a hard gold beam swings through
the whole frame. Later the two trade places, a golden moon filling the sky with a tiny planet going
round it, and then the moon covers the sun and only the spikes of the corona are left.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, turned

API = 1
SONG = {"title": "Toi - Boris Brejcha Remix", "artist": "Worakls/Boris Brejcha", "bpm": 125, "seconds": 468}
SWATCHES = {"sea": "#0a2cff", "deep": "#06107a", "moon": "#e6ecff", "gold": "#ff9a08", "fire": "#ff3c00"}
KNOBS = {"beam": Knob(1.0, 0.3, 1.6), "orbit": Knob(1.0, 0.2, 2.5)}
TAU = 2 * np.pi


def setup(cube):
    return {"hero": Hero("lead", 280, 700), "score": Score(), "at": Place(cube), "xyz": np.asarray(cube.xyz, np.float32),
            "orbit": 0.9, "roll": 0.0, "look": 0.0, "goal": 0.0, "rings": [], "tide": 0.0, "crack": 0.0, "calm": 0.0,
            "spin": 0.0, "hang": 0.0}


def stripes(q, count, roll):
    """Hard bars running round a planet, seen as it turns: 0 or 1."""
    return (np.sin(count * np.arctan2(q[:, 2], q[:, 0]) + float(roll) + 2.2 * q[:, 1]) > 0).astype(np.float32)


def fan(x, y, at, angle, half):
    """A flat, hard-sided beam from a point, seen from the front. Fades a little with distance."""
    dx, dy = x - float(at[0]), y - float(at[1])
    far = np.sqrt(dx * dx + dy * dy)
    lean = float(np.cos(angle)) * dx + float(np.sin(angle)) * dy
    return np.clip((lean - float(np.cos(half)) * far) * 40, 0, 1) * np.clip(1.15 - 0.2 * far, 0, 1)


def render(f, rgb):
    m, c, h, at = f.state, f.colour, f.state["hero"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, xyz, dt = s.ear, m["xyz"], f.dt
    beats = dt / s.span * (0 if f.freeze else -1 if f.reverse else 1)
    x, y = xyz[:, 0], xyz[:, 1]
    if f.discontinuity:
        m["rings"].clear()
        m["look"] = m["goal"] = 0.0
    alive = min(1.0, 4 * f.energy)
    full = s.storm > 0.5
    scene = (s.scene + s.drops - 1) % 4 if full else -1
    up = s.drive
    m["calm"] += ((1 - up) - m["calm"]) * (1 - np.exp(-dt / 0.8))
    calm = m["calm"]
    m["tide"] = 1.0 if ear.beat and up > 0.4 else m["tide"] * np.exp(-dt / (0.42 * s.span))
    m["crack"] = 1.0 if ear.snap and up > 0.4 else m["crack"] * np.exp(-dt / (0.4 * s.span))
    # The build before a drop: everything narrows
    squeeze = float(np.clip(s.togo / 8, 0.25, 1)) if s.togo < 8 else 1.0

    m["orbit"] = (m["orbit"] - beats * f.knob["orbit"] * (0.07 + 0.17 * up + 0.16 * full)) % TAU
    if h.note:
        m["orbit"] = (m["orbit"] - 0.10) % TAU
    m["roll"] += beats * (0.25 + 1.1 * up * (0.4 + ear.rumble))
    # The head: it only ever turns once a drop has come
    if s.drop:
        m["goal"] = np.pi
        m["look"] = 0.0
    elif full and ear.snap and s.since > 7:
        m["goal"] += np.pi / 2
    elif not full:
        m["goal"] = TAU * np.round(m["goal"] / TAU)
    m["look"] += (m["goal"] - m["look"]) * (1 - np.exp(-dt / (0.35 * s.span)))
    m["spin"] = m["spin"] + beats * 0.10 if full else m["spin"] * np.exp(-dt)

    a = m["orbit"]
    ca, sa = float(np.cos(a)), float(np.sin(a))
    wide = 1.28 / max(abs(ca), abs(sa)) ** 0.8  # an orbit that hugs the front of the frame
    moon = np.array([ca * wide, sa * wide, 1.0])
    hang = 1.0 if s.drops % 2 == 0 and s.drops else -1.0  # after the second drop it hangs overhead
    m["hang"] += ((hang if s.drops else -1.0) - m["hang"]) * (1 - np.exp(-dt / 0.6)) if m["hang"] else hang
    home = np.array([0.0, 1.38 * m["hang"], 0.85])
    to = np.arctan2(home[1] - moon[1], home[0] - moon[0])  # which way the known face looks
    face = to + m["look"] + m["spin"]
    small = (0.62 + 0.24 * calm + 0.10 * full + 0.06 * m["tide"]) * f.size
    p = xyz - moon.astype(np.float32)
    d = ball(p, small)
    known = float(np.cos(face)) * p[:, 0] + float(np.sin(face)) * p[:, 1] > -0.02  # which half each light is on

    if scene == 3:
        # Totality: spikes of the corona, and a black moon that rolls across them
        ang = np.arctan2(y - 0.25 * sa, x - 0.25 * ca)
        teeth = np.abs(((ang / TAU * 9 + m["roll"] * 0.09) % 1.0) - 0.5) * 2
        rows = np.hypot(x, y)
        reach = 0.30 + 0.16 * m["tide"] + 0.14 * m["crack"]
        spike = np.clip((reach + 0.25 * (at.z > 0.6) - teeth) * 9, 0, 1) * np.where(at.z > 0.6, 1.0, 0.45)
        rgb += c["gold"] * (spike * (0.55 + 0.35 * m["tide"]))[:, None]
        rgb += c["fire"] * (np.clip((reach + 0.40 - teeth) * 9, 0, 1) * (1 - spike) * 0.30 * (rows > 1.2))[:, None]
        rgb *= (d > 0.05)[:, None]
        rgb += c["moon"] * (skin(d - 0.03, 0.09) * 1.0 * alive)[:, None]
    else:
        swap = scene == 2
        # The big one. The tide pulls it towards the small one.
        q = turned(xyz, roll=0.45, at=home)
        big = np.sqrt(np.square(q).sum(1))
        w = moon - home
        lean = np.clip(((xyz - home.astype(np.float32)) @ (w / np.linalg.norm(w)).astype(np.float32)) / (big + 1e-3), 0, 1)
        e = big - (1.62 - 0.12 * calm + (0.30 * m["tide"] + 0.10 * ear.rumble) * up * lean**2)
        body, bars = inside(e), stripes(q, 5, m["roll"])
        glow = (0.42 + 0.30 * ear.rumble + 0.22 * m["tide"] * up) * (1 - 0.35 * calm) * alive * (0.45 + 0.55 * squeeze)
        one, two = (c["gold"], c["fire"] * 0.55) if swap else (c["sea"], c["deep"])
        rgb += one * (body * bars * glow)[:, None] + two * (body * (1 - bars) * glow * 1.1)[:, None]
        rgb += (c["moon"] if swap else c["sea"] * 0.75 + c["moon"] * 0.25) * (skin(e, 0.06) * (0.6 + 0.4 * m["tide"]) * alive)[:, None]
        if swap:
            rgb += c["gold"] * (fan(x, y, home, np.arctan2(w[1], w[0]), 0.24 + 0.10 * m["tide"]) * (1 - body) * 0.8)[:, None]
        # Moonlight from the known face, sunlight from the hidden one
        light = fan(x, y, moon, face, (0.16 + 0.16 * m["crack"] + 0.05 * calm) * squeeze * f.knob["beam"])
        rgb += c["moon"] * (light * (0.20 + 0.45 * m["crack"]) * (1 - 0.6 * body) * alive * (0.35 if swap else 1))[:, None]
        if full:
            half = (0.50 + 0.14 * m["tide"] + 0.9 * np.exp(-s.since / 5)) * f.knob["beam"]
            burn = fan(x, y, moon, face + np.pi, half)
            rgb *= (1 - 0.85 * burn * (not swap))[:, None]
            if not swap:
                rgb += c["gold"] * (burn * (0.75 + 0.35 * m["tide"]))[:, None]
                if scene == 1:  # the beam has a twin at a right angle, on the off side
                    twin = fan(x, y, moon, face + np.pi / 2, half * 0.6) * (1 - burn)
                    rgb += c["fire"] * (twin * (0.6 + 0.4 * m["crack"]))[:, None]
    rgb *= s.light

    # The moon itself, on top of everything, and the rings its notes throw off
    show = s.hero_light * alive
    disc = inside(d)
    if scene != 3:
        rgb *= (1 - disc * (0.3 + 0.7 * show))[:, None]
        craters = (np.sin(9 * p[:, 0] + 1.0) * np.sin(8 * p[:, 1] + 6 * p[:, 2]) > -0.35) * 0.6 + 0.4
        rgb += c["moon"] * (disc * known * craters * (0.8 + 0.4 * h.shine) * show)[:, None]
        dark = (c["gold"] * 1.15 + c["fire"] * 0.25) if full else c["sea"] * 0.10
        rgb += (c["sea"] if scene == 2 else dark) * (disc * ~known * show)[:, None]
    if h.note:
        m["rings"] = m["rings"][-2:] + [[0.0, h.pitch, moon.copy()]]
    for r in m["rings"]:
        r[0] += dt / s.span
        if r[0] < 1.6:
            ring = skin(ball(xyz - r[2].astype(np.float32), 0.7 + 1.25 * r[0]), 0.10)
            rgb += (c["gold"] if full else c["moon"]) * (ring * (1 - r[0] / 1.6) * (0.7 + 0.5 * r[1]) * show)[:, None]
