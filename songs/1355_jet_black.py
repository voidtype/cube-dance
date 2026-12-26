"""Black ice at night. The cube itself is never lit: it only shows as thin, broken, wet glints when
a pale sodium lamp goes past outside. While the road holds, lamps drift by one at a time and the
glints slide along the front from side to side and are gone, quicker once the drums start.

At the drop something loses its grip. The lamp goes into a full spin, facing the crowd, and the glints
whirl round the front in amber with petrol blue sliding after them, each kick a shove and each
snare a white skid across one whole edge, while the bass floods the floor with petrol. The streaks stay wet
behind it for a beat. The spin tips over, splits into two cars turning against each other, and in the
second drop goes the other way with a second pair of headlights.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Jet Black", "artist": "Dimension", "bpm": 174.0, "seconds": 325}
SWATCHES = {"sodium": "#ffc070", "amber": "#ff7a00", "petrol": "#0078b4", "teal": "#00c8b0", "glare": "#fff2dc"}


def wet(cube, reach):
    """Patches of water along every strip, evenly spread from 0 to 1."""
    noise = cube.rng.standard_normal(cube.n)
    kernel = np.hanning(2 * reach + 1)[1:-1]
    out = np.empty(cube.n)
    for part in cube.runs:
        bit = noise[part]
        out[part] = np.convolve(np.pad(bit, reach, mode="wrap"), kernel, "same")[reach:-reach] if len(bit) > 2 * reach else bit
    return (np.argsort(np.argsort(out)) / cube.n).astype(np.float32)


def setup(cube):
    at = Place(cube)
    front = at.z > 0.6
    edges = [front & (at.y > 0.72), front & (at.x > 0.72), front & (at.y < -0.72), front & (at.x < -0.72)]
    return {"hero": Hero("lead", 320, 1100), "score": Score(), "at": at,
            "wetA": wet(cube, 7), "wetB": wet(cube, 5), "edges": [np.flatnonzero(e) for e in edges],
            "near": (0.55 + 0.45 * front).astype(np.float32),
            "trailA": np.zeros(cube.n, np.float32), "trailB": np.zeros(cube.n, np.float32),
            "turn": 0.0, "speed": 0.0, "tip": 0.0, "pass": 0.0, "cars": 0, "shove": 0.0,
            "skids": [], "corner": 0, "way": 1.0, "slip": 0.0}


def lobe(angle, centre, wide):
    """A bright patch with a hard nose, on a circle of length 1."""
    off = (angle - centre + 0.5) % 1.0 - 0.5
    return np.clip((wide - np.abs(off)) * 22, 0, 1)


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["trailA"][:] = 0
        st["trailB"][:] = 0
        st["skids"].clear()
    alive = min(1.0, 3 * f.energy)
    lost = 1.0 if s.since < 20 or s.storm > 0.6 or s.drops and s.drive > 0.6 else 0.0
    st["slip"] += (lost - st["slip"]) * (1 - np.exp(-beats / (0.1 if lost else 1.5)))
    slip, scene = st["slip"], s.scene % 3
    second = s.drops >= 2
    if s.drop:
        st["speed"] = 1.0
        st["way"] = -1.0 if s.drops % 2 == 0 else 1.0
        st["turn"] = 0.25
        st["trailA"][:] = 0
        st["trailB"][:] = 0
    if ear.beat:
        st["shove"] = 1.0
        if s.since > 4:
            st["speed"] = max(st["speed"], 0.42)
    st["shove"] *= np.exp(-beats / 0.45)
    st["speed"] += (0.16 - st["speed"]) * (1 - np.exp(-beats / 1.6))
    st["turn"] = (st["turn"] + st["way"] * st["speed"] * beats) % 1.0
    st["tip"] += beats / 32

    keep = np.exp(-beats / 0.55)
    st["trailA"] *= keep
    st["trailB"] *= keep

    # --- the road holds: lamps go by outside, one at a time
    if slip < 0.99:
        moving = s.drive > 0.5
        st["pass"] += beats / (4.0 if moving else 12.0)
        if h.note and not moving:
            st["shove"] = 0.8
        if st["pass"] >= 1:
            st["pass"] -= 1
            st["cars"] += 1
        way = 1 if st["cars"] % 2 == 0 else -1
        # The lamp is out in front of the cube, so what it catches slides the whole way across
        lane = at.x * way - 0.35 * (1 - at.z) - 0.15 * at.y * way
        here = -1.9 + 3.9 * st["pass"]
        size = (0.42 if moving else 0.34) * (0.6 if s.togo < 16 else 1.0)
        lamp = np.clip((size - np.abs(lane - here)) * 5, 0, 1)
        follow = np.clip((size * 0.8 - np.abs(lane - here + 1.7)) * 5, 0, 1)
        thin = 0.50 - 0.12 * st["shove"]
        glint = np.clip((st["wetA"] - thin) * 12, 0, 1) * lamp
        blue = np.clip((st["wetB"] - 0.55) * 12, 0, 1) * follow
        hold = (1 - slip) * alive * (0.55 + 0.45 * max(h.level, st["shove"])) * (0.8 if s.togo < 16 else 1.0)
        rgb += (glint * st["near"] * hold)[:, None] * c["sodium"]
        rgb += (blue * st["near"] * hold * 0.7)[:, None] * c["petrol"]
        # a little water always catches the sky, so the front edge is never quite gone
        sky = np.clip((st["wetB"] - 0.86) * 20, 0, 1) * (st["near"] > 0.9)
        rgb += (sky * (1 - slip) * alive * (0.22 + 0.3 * h.level))[:, None] * c["petrol"]

    # --- no grip
    if slip > 0.01:
        tip = 0.0 if scene == 0 else 0.7 * np.sin(TAU * st["tip"])
        ca, sa = np.cos(tip), np.sin(tip)
        x, y = at.x * ca + at.z * sa, at.y
        angle = np.arctan2(y, x).astype(np.float32) / TAU + 0.10 * (1 - at.z)
        wide = 0.10 + 0.035 * st["shove"] + 0.07 * max(0.0, 1 - s.since / 14)
        turn = st["turn"]
        other = -turn + 0.5 if scene == 2 else turn + 0.5 - 0.06 * st["way"]
        amber = lobe(angle, turn, wide)
        blue = lobe(angle, other, wide)
        if second:  # another pair of headlights
            amber = np.maximum(amber, lobe(angle, turn + 0.25, wide * 0.5))
            blue = np.maximum(blue, lobe(angle, other + 0.25, wide * 0.5))
        np.maximum(st["trailA"], amber, out=st["trailA"])
        np.maximum(st["trailB"], blue, out=st["trailB"])
        # The water breaks it up. As a streak dries, only the deepest water still shines.
        gA = np.clip((st["wetA"] - 0.95 + 0.67 * st["trailA"]) * 12, 0, 1) * st["trailA"]
        gB = np.clip((st["wetB"] - 0.95 + 0.67 * st["trailB"]) * 12, 0, 1) * st["trailB"]
        push = slip * st["near"] * (0.70 + 0.30 * st["shove"])
        rgb += (gA * push)[:, None] * c["amber"]
        rgb += (gB * push * 1.1)[:, None] * (c["petrol"] * 0.8 + c["teal"] * 0.2)
        nose = lobe(angle, turn, 0.035) * (st["wetA"] > 0.2)
        rgb += (nose * push)[:, None] * c["glare"]
        # the bass floods the floor
        pool = np.clip((-0.98 + 0.30 * ear.rumble - at.y) * 14, 0, 1) * (st["wetB"] > 0.35)
        rgb += (pool * slip * 0.6 * ear.rumble)[:, None] * c["petrol"]

    # --- each snare skids across one whole edge of the front
    if ear.snap and slip > 0.5 and (not st["skids"] or st["skids"][-1][0] > 0.7):
        st["corner"] = (st["corner"] + (1 if st["way"] > 0 else 3)) % 4
        st["skids"] = st["skids"][-2:] + [[0.0, st["corner"]]]
    for skid in st["skids"]:
        skid[0] += beats
        idx = st["edges"][skid[1]]
        run = (at.x if skid[1] % 2 == 0 else at.y)[idx]
        run = (run if skid[1] in (0, 3) else -run) * 0.5 + 0.5
        there = np.clip((skid[0] * 4 - run) * 10, 0, 1) * np.exp(-np.maximum(skid[0] - 0.25, 0) / 0.35)
        streak = there * np.clip((st["wetA"][idx] - 0.25) * 12, 0, 1) * slip
        rgb[idx] *= (1 - 0.7 * there * slip)[:, None]
        rgb[idx] += (streak * 0.95)[:, None] * c["glare"]
    st["skids"] = [k for k in st["skids"] if k[0] < 2]
    rgb *= max(s.light, 0.0)
    # The song's clear notes glare off the wettest spots, on top of it all
    if h.level > 0.05:
        spark = (st["wetB"] > 0.93) * (st["near"] > 0.9) * h.level * h.shine * alive * s.hero_light
        rgb += spark[:, None] * c["glare"]
