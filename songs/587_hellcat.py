"""A stunt rider's wall of death. One blistering orange headlamp laps the inside of the frame, throwing a
beam ahead and leaving a groove behind that cools from orange to a dying ember. It starts flat on the
floor and leans higher every lap; the growl of the bass is the throttle, so each note lurches it forward
and backfires. On the drop the machine is spat off the rim in a rising ring of fire, and it comes back as
twin lamps, orange and sulphur, looping opposite ways and missing each other by a hand's width in a
shower of white sparks. Then the loops stand upright, one on each side of the cage. The second drop starts
upright and rides the loops across each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Hellcat - Habstrakt Remix", "artist": "MUST DIE!, Habstrakt", "bpm": 128, "seconds": 226}
SWATCHES = {"lamp": "#ff6a00", "sulphur": "#d2ff1e", "ember": "#b01000", "spark": "#fff2d8"}
KNOBS = {"throttle": Knob(1.0, 0.3, 1.8), "beam": Knob(1.0, 0.0, 1.5)}
PADS = {"backfire": Pad("fire", "spark"), "twin": Pad("hold", "sulphur")}
R = 1.28


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    x, z = xyz[:, 0], xyz[:, 2]
    gap = np.linalg.norm(xyz[:, None] - cube.corner_xyz[None], axis=2)
    return {"hero": Hero("bass", 50, 260), "score": Score(), "cols": np.ascontiguousarray(xyz.T), "y": xyz[:, 1], "bolts": np.flatnonzero(gap.min(axis=1) < 0.16),
            "lean": (np.arctan2(z, x)).astype(np.float32), "grain": cube.rng.random(cube.n).astype(np.float32),
            "heat": np.zeros((2, cube.n), np.float32), "ride": 0.5, "rev": 0.0, "steep": 0.0, "fire": 0.0,
            "sparks": 9.0, "where": np.zeros(3), "side": 0, "rim": 9.0, "act": 0}


def _square(w):
    """A place on a square track, 0 to 4 round, corners at whole numbers."""
    w = w % 4
    k, u = int(w), 2 * (w % 1) - 1
    return ((-u, 1.0), (-1.0, -u), (u, -1.0), (1.0, u))[k]


def _track(kind, w, lean, turn):
    """Where the wheel is. 0 leans round the walls, 1 and 2 stand upright on a pair of sides."""
    a, b = _square(w)
    if kind == 0:
        # Leaning hard it runs along the top on one side and along the floor on the other
        return np.array([a * R, np.clip(lean[0] + lean[1] * 1.7 * np.cos((w - turn) * np.pi / 2), -1.27, 1.27), b * R])
    return np.array([a * R, b * R, lean[1] * R] if kind == 1 else [lean[1] * R, b * R, a * R])


def _far(m, place):
    x, y, z = m["cols"]
    a, b, c = (np.float32(v) for v in place)
    return np.sqrt((x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2) + 1e-3


def render(f, rgb):
    m, c, k = f.state, f.colour, f.knob
    h = m["hero"]
    s = m["score"].follow(f, h)
    beats, y = f.dt / s.span, m["y"]
    if f.discontinuity:
        m["heat"][:] = 0
        m["sparks"] = m["rim"] = 9.0
    alive = min(1.0, 4 * f.energy)
    twin = s.storm > 0.5 or f.pad["twin"].active
    second = s.drops > 0 and s.drops % 2 == 0
    m["sparks"] += beats
    m["rim"] += beats
    if h.note or f.pad["backfire"].pressed:
        m["fire"] = 1.0
    m["fire"] *= np.exp(-beats / 0.4)
    m["rev"] += (h.level - m["rev"]) * (1 - np.exp(-beats / 0.25))
    if s.drop:
        m["rim"], m["ride"] = 0.0, 0.0
        m["heat"][:] = 0

    # How steep he's riding: from flat on the floor to all the way over
    goal = min(0.8, s.opened / 150) if not s.drops else 0.25
    if s.togo < 32:
        goal = max(goal, 1.0 - s.togo / 40)
    m["steep"] += (goal - m["steep"]) * (1 - np.exp(-beats / 4))
    idle = 0.35 if s.drive < 0.4 else 0.6
    speed = (idle + 0.5 * m["steep"] + 0.9 * m["fire"]) if not twin else 0.75 + 0.7 * m["fire"]
    old = m["ride"]
    m["ride"] += beats * k["throttle"] * speed

    act = 0
    if twin:
        act = (0, 1, 0, 2)[s.scene % 4] if not second else (1, 3, 2, 0)[s.scene % 4]
    if act != m["act"]:
        m["act"] = act
        m["heat"] *= 0.3
    ride, turn = m["ride"], s.scene % 4 if twin else 1 + (s.ear.beats // 32) % 4
    size = 0.27 + 0.10 * m["fire"]
    heat = m["heat"] * np.exp(-beats / (2.6 if twin else 3.2)) if beats else m["heat"]
    away = twin and m["rim"] < 0.9  # he's in the air

    lamps = []
    for j in range(2 if twin else 1):
        way = -1 if j else 1
        def at(r, j=j, way=way):
            if not twin:
                return _track(0, r, (-1.27 * (1 - m["steep"]), 1.27 * m["steep"]), turn)
            if act == 0:  # they always meet half way up the same two posts
                return _track(0, turn + 1 + way * (r - 1), (0.05 * way, 0.95 * way), turn)
            if act == 3:  # one loop on the front, the other across it on the side
                return _track(1 + j, 0.5 + way * r, (0, 1), 0)
            return _track(act, 0.5 + way * r, (0, way), 0)
        here, was = at(ride), at(ride - 0.06)
        ahead = here - was
        ahead = ahead / max(1e-4, np.linalg.norm(ahead))
        lamps.append((here, ahead))
        if away:
            continue
        # A long frame mustn't leave holes in the groove
        for r in ((ride, 0.5 * (ride + old)) if ride - old > 0.09 else (ride,)):
            far = _far(m, at(r))
            np.maximum(heat[j], np.minimum(1.5 - 1.5 * far / size, 1), out=heat[j])
    m["heat"] = heat

    # The cage: bolts on its corners, shaken by the kick
    if twin:
        rgb[m["bolts"]] += 0.30 * alive * s.ear.thump * c["ember"]

    glow = max(0.35, alive)
    tints = (c["lamp"], c["sulphur"])
    for j in range(len(lamps)):
        # The groove: orange while it's fresh, then a red that breaks up as it dies
        t = heat[j]
        hot = t * t * t * (0.55 + 0.45 * m["rev"])
        old_ = np.clip(t * 1.6, 0, 1) * (t < 0.6) * (t > 0.12 + 0.35 * m["grain"])
        rgb += (glow * hot)[:, None] * tints[j] + (0.55 * glow * old_)[:, None] * c["ember"]

    # Thrown off the rim: a ring of fire goes up the walls and out, embers falling after it
    if m["rim"] < 5:
        a = m["rim"]
        lift = -1.5 + 3.4 * min(a, 1.4) ** 0.8 + 0.28 * np.cos(m["lean"] - 0.8)
        ring = np.clip(1.4 - np.abs(y - lift) / 0.17, 0, 1)
        below = (y < lift) * (m["grain"] > 0.45 + 0.11 * a) * np.exp(-a / 1.5)
        rgb += ring[:, None] * c["lamp"] + (0.35 * ring ** 2)[:, None] * c["spark"]
        rgb += (0.8 * below)[:, None] * c["ember"]
    rgb *= s.light

    show = glow * s.hero_light
    if away:
        return
    for j, (here, ahead) in enumerate(lamps):
        far = _far(m, here)
        x, up, z = m["cols"]
        a, b, g = (np.float32(v) for v in ahead)
        fore = ((x - np.float32(here[0])) * a + (up - np.float32(here[1])) * b + (z - np.float32(here[2])) * g) / far
        width = 0.05 + 0.05 * h.pitch
        lit = np.flatnonzero((fore > 1 - width) & (far < 2.7))  # few lights are in the beam, so only touch those
        beam = np.minimum((fore[lit] - (1 - width)) / 0.012, 1) * (1 - far[lit] / 2.7) * (0.4 + 0.6 * m["rev"])
        rgb[lit] += (k["beam"] * show * beam)[:, None] * tints[j]
        # A backfire: licks of flame out behind him
        if m["fire"] > 0.1:
            lit = np.flatnonzero((fore < -0.92) & (far < 0.3 + 1.1 * m["fire"]) & (m["grain"] > 0.4))
            rgb[lit] += 0.9 * show * m["fire"] * c["lamp"]
        lit = np.flatnonzero(far < size)
        lamp = np.minimum(1.6 - 1.6 * far[lit] / size, 1)
        core = np.clip(1.5 - 1.5 * far[lit] / (0.6 * size), 0, 1)
        rgb[lit] = rgb[lit] * (1 - 0.8 * lamp[:, None]) + (show * lamp)[:, None] * tints[j] + (0.7 * show * core)[:, None] * c["spark"]

    # A near miss
    if len(lamps) == 2:
        gap = float(np.linalg.norm(lamps[0][0] - lamps[1][0]))
        if gap < 0.45 and m["sparks"] > 0.8:
            m["sparks"], m["where"] = 0.0, 0.5 * (lamps[0][0] + lamps[1][0])
    if m["sparks"] < 1.2:
        a = m["sparks"]
        far = _far(m, m["where"])
        shower = (np.abs(far - 0.1 - 1.3 * a) < 0.22) * (m["grain"] > 0.5) * (1 - a / 1.2)
        rgb += (show * shower)[:, None] * c["spark"]
