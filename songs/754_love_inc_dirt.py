"""A mud wrestle. Two heavy lumps, one umber and one dull rose, clinch low in the cube and slide round each other.
Every bass note is a shove, and where they press into each other the frame glows hot. They smear the floor as they go
and the mud takes its time to dry. In a breakdown they let go and stand in opposite corners, breathing.

Before a drop one gets the other in a hold and the grip closes to a single hot knot in one corner. At the drop it is
thrown clean over, and thick clods hit the ceiling, stick, then peel off one by one and slap back on the floor. Later
drops turn the ring upside down, so the fight is on the ceiling and the clods are thrown at the ground.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Love Inc - Booka's Dirt Mix", "artist": "Booka Shade", "bpm": 125.0, "seconds": 443}
SWATCHES = {"umber": "#b04a08", "rose": "#c93a58", "hot": "#ffb36b", "mud": "#6e2c06", "wet": "#8a1f3c"}
KNOBS = {"weight": Knob(1.0, 0.7, 1.35), "mud": Knob(1.0, 0, 2.0)}
PADS = {"throw": Pad("fire", "hot"), "hold": Pad("hold", "umber")}
CLODS = 10


def setup(cube):
    at, rng = Place(cube), cube.rng
    # Lumpy skins: a few slow bumps over the frame, a different set for each of them
    bumps = [sum(np.sin(cube.xyz @ rng.normal(0, 4.5, 3) + rng.random() * TAU) for _ in range(4)).astype(np.float32) * 0.035
             for _ in range(2)]
    return {"hero": Hero("bass", 55, 260), "score": Score(), "at": at, "bumps": bumps,
            "slow": np.exp(-1.6 * at.lane - 0.8 * at.grain).astype(np.float32), "xyz": cube.xyz.T.astype(np.float32).copy(),
            "mud": np.zeros((2, cube.n), np.float32), "yaw": 0.6, "spin": 0.0, "way": 1, "walk": 0.0, "apart": 1.2,
            "shove": 0.0, "up": 1.0, "side": 1.0, "flip": 9.0, "who": 0, "from": None, "splat": 0.0,
            "clods": np.zeros((CLODS, 7), np.float32), "next": 0, "at2": np.array([[1.0, -1, 1], [-1, -1, -1]], float)}


def throw(st, rng, many, spread=0.0):
    """Clods stuck on the far side: x, y, z, size, age, how long it sticks, falling speed."""
    for _ in range(many):
        a, b = 1.2 * rng.choice((-1, 1)), rng.uniform(-1.2, 1.2)
        x, z = (a, b) if rng.random() < 0.5 else (b, a)
        st["clods"][st["next"] % CLODS] = x, 1.2, z, rng.uniform(0.32, 0.58), -rng.random() * spread, rng.uniform(2.5, 9), 0
        st["next"] += 1


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    beats = 0.0 if f.freeze else f.dt / s.span
    rng, (x, y, z) = f.cube.rng, st["xyz"]
    if f.discontinuity:
        st["mud"][:] = 0
        st["clods"][:, 3] = 0
        st["flip"] = 9.0
    party = s.drops > 0 and s.storm > 0.5
    calm = s.drive < 0.5
    grip = max(np.clip(1 - (s.togo - 1) / 14, 0, 1) if s.togo < 15 else 0.0, float(f.pad["hold"].held))

    # --- who shoves whom
    if h.note or s.ear.kick and h.since > 0.8 * s.span:
        st["shove"] = 1.0
        if rng.random() < 0.18:
            st["way"] *= -1
    st["shove"] *= np.exp(-beats / 0.45)
    push = (0.10 + 0.75 * st["shove"] * s.drive) * (1 + 0.6 * party) * (1 - 0.7 * grip)
    st["spin"] += (st["way"] * push - st["spin"]) * (1 - np.exp(-beats / 0.25))
    st["yaw"] += st["spin"] * beats
    st["walk"] += beats * TAU / (40 if party else 72) * (1 - grip)
    goal = 2.7 if calm and grip == 0 else 1.05 - 0.35 * st["shove"] - 0.65 * grip
    st["apart"] += (goal - st["apart"]) * (1 - np.exp(-beats / (3 if goal > st["apart"] + 0.5 else 0.7)))
    if s.drop or f.pad["throw"].pressed:
        st["side"] = -1.0 if s.drops % 2 == 0 else 1.0
        st["flip"], st["who"] = 0.0, s.drops % 2
        st["clods"][:, 3] = 0
        throw(st, rng, 9)
        st["mud"] *= 0.3
    elif party and s.ear.beat and s.since > 6 and round(s.since) % 8 == 0 and st["flip"] > 3:
        st["flip"], st["who"] = 0.0, 1 - st["who"]
        throw(st, rng, 4, 0.8)
    st["up"] += (st["side"] - st["up"]) * (1 - np.exp(-beats / 0.6)) if s.since > 0.5 else 0
    ground = st["up"]
    st["flip"] += beats

    # --- where the two lumps are. The clinch drifts round the ring, and goes to a corner to finish it.
    ring = 1.0 * (1 - 0.6 * calm)
    cx, cz = ring * np.cos(st["walk"]), ring * np.sin(st["walk"])
    if grip > 0:
        cx, cz = cx + (1.15 - cx) * min(1, 1.6 * grip), cz + (1.15 - cz) * min(1, 1.6 * grip)
    half = 0.5 * st["apart"] * np.array([np.cos(st["yaw"]), 0, np.sin(st["yaw"])])
    breath = 0.10 * np.sin(s.calm * TAU / 6) if calm else 0.0
    spots = np.array([cx, -1.12, cz]) + np.stack((half, -half))
    big = (0.80 + 0.16 * party - 0.16 * grip + 0.09 * st["shove"] * s.drive) * f.knob["weight"] * f.size
    alone = 0 if s.opened >= 24 or s.drops or s.togo < 40 else 1  # the first one waits for a rival
    late = st["flip"]
    if late < 1.8:  # one goes over the top of the other and lands across the ring
        w = late / 1.8
        there = spots[st["who"]].copy()
        spots[st["who"]] = (there * (1 - 2 * w) * [1, 0, 1] + [0, -1.1 + 2.5 * np.sin(np.pi * min(1, 0.18 + 0.82 * w)), 0])
    spots[:, [0, 2]] = np.clip(spots[:, [0, 2]], -1.4, 1.4)
    spots[:, 1] *= ground
    st["at2"] += (spots - st["at2"]) * (1 - np.exp(-beats / 0.16))

    bodies = []
    for k in range(2 - alone):
        px, py, pz = (float(v) for v in st["at2"][k])
        squash = 1.0 + 0.55 * st["shove"] * (late > 1.8)  # flat and wide when it's shoved
        r = big * (1 + breath * (1 if k else -1))
        d = np.sqrt((x - px) ** 2 + squash * (y - py) ** 2 + (z - pz) ** 2) + st["bumps"][k] - r
        bodies.append(d)
        body = np.clip(0.5 - d * 25, 0, 1)
        # what it touches stays dirty
        st["mud"][k] = np.maximum(st["mud"][k] * np.exp(-beats / (3 + 16 * st["slow"])), body)
        streak = st["mud"][k] * (1 - body) * f.knob["mud"]
        rgb += (c["wet"] if k else c["mud"]) * (streak * (0.75 + 0.35 * s.ear.thump * s.drive) * (g.lane > 0.25))[:, None]
        rim = np.clip(1 - np.abs(d + 0.05) * 16, 0, 1)
        rgb += (c["rose"] if k else c["umber"]) * (body * (0.72 + 0.35 * h.level * s.drive) + 0.6 * rim)[:, None]
    if alone:
        st["mud"][1] *= np.exp(-beats / 4)

    # --- the clods: splat, stick, peel, fall, slap
    clods = st["clods"]
    clods[:, 4] += beats
    loose = clods[:, 4] > clods[:, 5]
    clods[loose, 6] += 0.55 * beats
    clods[loose, 1] -= clods[loose, 6] * beats
    landed = clods[:, 1] < -1.2
    clods[landed, 1] = -1.2
    clods[landed, 3] *= np.exp(-beats / 1.2)
    for i in np.flatnonzero((clods[:, 3] > 0.06) & (clods[:, 4] > 0)):
        px, py, pz, size, age, hold, _ = (float(v) for v in clods[i])
        hit = min(1.0, 0.45 + age * 4)
        sag = 1 / (1 + 0.9 * np.clip((age - 0.5 * hold) / hold, 0, 1.2))  # it stretches before it lets go
        d = np.sqrt((x - px) ** 2 + (sag * (y - py * ground)) ** 2 + (z - pz) ** 2) + st["bumps"][i % 2] - size * hit
        spot = np.clip(0.5 - d * 30, 0, 1)
        fresh = np.exp(-age / 0.7)
        tone = c["rose"] if i % 2 else c["umber"]
        rgb += (tone * (1.0 + 0.4 * s.ear.thump) + (c["hot"] - tone) * fresh) * spot[:, None]

    rgb *= (1 - 0.35 * h.level * s.drive) * s.light
    # --- the hold: hot wherever both of them are
    if not alone:
        both = np.maximum(bodies[0], bodies[1])
        press = np.clip(0.5 - (both - 0.02 - 0.06 * st["shove"]) * 22, 0, 1) * (0.35 + 0.9 * max(h.level, grip) + 0.4 * st["shove"])
        rgb *= (1 - 0.7 * np.minimum(1, press))[:, None]
        rgb += c["hot"] * (press * s.hero_light)[:, None]
        if s.ear.snap:
            st["splat"] = 1.0
        st["splat"] *= np.exp(-beats / 0.3)
        fleck = (g.grain > 0.90) * np.clip(1 - np.abs(both - 0.55 * (1 - st["splat"]) - 0.1) * 7, 0, 1) * st["splat"]
        rgb += c["hot"] * (fleck * 0.8 * s.light)[:, None]
    f.light("throw", c["hot"], 0.3 + 0.7 * grip)
