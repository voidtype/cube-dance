"""Whispers about a couple. Two warm copper dots sit side by side on one floor rail and never move
from it. Thin sour-green threads creep in along the frame from every other corner, a little further
each beat, trying to get between them. They flinch back whenever the voice sings.

The voice is the warmth: with each word the copper swells along the rail. In the breakdown the threads
hang a hand's width away, trembling. At the drop the two slide together, a copper ring goes out through
the frame, and every thread it touches curls back to where it came from as an ember and falls as ash.
After that they strike one at a time, on the beat, and burn one at a time. In later drops the warmth
climbs the two posts beside the couple until it has built them a doorway.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Just Be Good To Me", "artist": "Earth n Days", "bpm": 124.0, "seconds": 326}
SWATCHES = {"copper": "#ff6a24", "glow": "#ffc890", "sour": "#a8d800", "ember": "#ff2a08", "ash": "#8a8680"}
WAYS = ((0, 1), (4, 5), (2, 3, 1), (6, 7, 5), (6, 2, 0, 1), (2, 6, 4, 5), (3, 7, 5), (7, 3, 1))
HOME = np.array([0.0, -1.3, 1.3], np.float32)


def setup(cube):
    size = np.abs(np.asarray(cube.xyz))
    threads = []
    for i, way in enumerate(WAYS):
        lights, far = [], []
        for k, (a, b) in enumerate(zip(way, way[1:] + (way[-1] ^ 4,))):
            idx, along = cube.route(a, b)
            axis = (4, 2, 1).index(a ^ b)
            p, q = (size[idx, j] for j in range(3) if j != axis)
            thin = (p > 1.25) & (q > 1.25) if i % 2 == 0 else (p > 1.25) & (q < 1.08)
            if k == len(way) - 1:
                thin = thin & (along < 0.5)
            lights.append(idx[thin])
            far.append(along[thin] + k)
        threads.append((np.concatenate(lights), np.concatenate(far).astype(np.float32), len(way) - 0.5))
    xyz = np.asarray(cube.xyz, np.float32)
    front = np.flatnonzero(xyz[:, 2] > 1.0)
    x, y = xyz[front, 0], xyz[front, 1]
    # how far each light of the near side is from the couple, walking round the square, in edges
    square = np.maximum(np.abs(x), np.abs(y))
    arc = np.where((y < -1.0) & (np.abs(x) < 1.02), np.abs(x), np.where(np.abs(x) > 1.0, 1.3 + (y + 1.3), 3.9 + 1.3 - np.abs(x)))
    return {"hero": Hero("voice", 280, 1200), "score": Score(), "at": Place(cube), "xyz": xyz, "threads": threads,
            "reach": np.zeros(8), "fire": np.full(8, -1.0), "burnt": np.zeros(8), "next": 0, "gap": 0.42, "ring": 9.0,
            "front": front, "arc": arc / 2.6, "off": np.abs(x), "clock": 0.0, "thump": 0.0, "ash": [], "door": 0.0,
            "rail": np.flatnonzero((xyz[:, 1] < -1.0) & (xyz[:, 2] > 1.0)), "strike": np.zeros(8, bool),
            "pace": 0.7 + 0.6 * cube.rng.random(8), "home": np.linalg.norm(xyz - HOME, axis=1), "square": square}


def add(rgb, tint, amount, where=None):
    """Add light only where there is some: most of the cube is dark."""
    lit = np.flatnonzero(amount > 0.004)
    at = lit if where is None else where[lit]
    rgb[at] += tint * amount[lit].astype(np.float32)[:, None]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, xyz = st["hero"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["reach"][:], st["fire"][:] = 0.0, -1.0
        st["ash"].clear()
        st["ring"] = 9.0
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.4)
    calm = s.drive < 0.5
    close = s.storm > 0.72 and not calm
    doorway = close and (s.drops % 2 == 0 or s.scene % 2 == 1)
    st["gap"] += ((0.10 if close else 0.42) - st["gap"]) * (1 - np.exp(-beats / (0.12 if close else 2.0)))
    st["door"] += ((2.05 if doorway else 1.12 if close else 0.0) - st["door"]) * (1 - np.exp(-beats / (2.0 if close else 1.0)))

    # --- the threads ------------------------------------------------------------------------------
    reach, fire = st["reach"], st["fire"]
    if s.drop:
        st["ring"] = 0.0
        st["strike"][:] = False
        for i in range(8):
            if fire[i] < 0 and reach[i] > 0.1:
                fire[i], st["burnt"][i] = 0.0, reach[i]
    st["ring"] += beats
    if close and ear.beat and s.since > 1.5:
        for _ in range(8):
            st["next"] = (st["next"] + 3) % 8
            if fire[st["next"]] < 0 and not st["strike"][st["next"]]:
                st["strike"][st["next"]] = True
                break
    skin = 0.13 + 0.45 * min(1.0, st["door"]) if close else 0.13
    for i, (idx, far, total) in enumerate(st["threads"]):
        if fire[i] >= 0:
            fire[i] += beats
            left = st["burnt"][i] * (1 - fire[i] / 1.8)
            if left <= 0:
                fire[i], st["strike"][i] = -1.0, False
                reach[i] = 0.3 * total if close else 0.0
                continue
            body = far < left
            hot = np.clip((0.16 - np.abs(far - left)) * 30, 0, 1)
            add(rgb, c["sour"], (body * 0.45 * alive), idx)
            add(rgb, c["ember"], (hot * 1.2 * alive), idx)
            if len(st["ash"]) < 12 and int(fire[i] * 5) != int((fire[i] - beats) * 5):
                st["ash"].append(np.append(xyz[idx[np.abs(far - left).argmin()]], 0.0))
            continue
        stop = total - skin - st["gap"] / 2.6
        if close:
            if st["strike"][i]:
                reach[i] += beats * total / 2.5
                if reach[i] >= stop:
                    fire[i], st["burnt"][i], reach[i] = 0.0, stop, stop
        else:
            st["strike"][i] = False
            goal = stop - 0.12 - 0.10 * (i % 3) if calm else stop * min(0.95, 0.35 + 0.5 * s.opened / 64 * st["pace"][i])
            step = beats * (0.05 + 0.22 * st["thump"]) * st["pace"][i] * (1 + calm)
            reach[i] += np.clip(goal - reach[i], -step, step)
        curl = -0.09 * h.shine + 0.035 * np.sin(st["clock"] * (2.3 if calm else 1.1) * st["pace"][i] + i)
        tip = reach[i] + (0 if st["strike"][i] else curl)
        dash = 0.42 + 0.58 * ((far * 9 - st["clock"] * 0.5) % 1.0 < 0.55)
        line = (far < tip) * np.clip(1.15 - 0.42 * (tip - far), 0.10, 1) * dash
        add(rgb, c["sour"], ((line * (0.75 if close else 0.42) + np.clip((0.05 - np.abs(far - tip)) * 60, 0, 1) * 0.6) * alive * (reach[i] > 0.02)), idx)

    # --- ash ---------------------------------------------------------------------------------------------
    for flake in st["ash"]:
        flake[1] -= beats * (0.5 + 0.4 * flake[3])
        flake[3] += beats
    st["ash"] = [a for a in st["ash"] if a[3] < 3.2]
    for x, y, z, age in st["ash"]:
        near = np.maximum(np.maximum(np.abs(xyz[:, 0] - x), np.abs(xyz[:, 2] - z)) * 0.5, np.abs(xyz[:, 1] - max(y, -1.3)))
        add(rgb, c["ash"], (np.clip((0.09 - near) * 40, 0, 1) * (1 - age / 3.2) * 0.8 * alive))

    # --- the ring that goes out when they touch ----------------------------------------------------------------
    if st["ring"] < 2.4:
        d = np.abs(st["home"] - 1.75 * st["ring"])
        add(rgb, c["copper"], (np.clip((0.24 - d) * 14, 0, 1) * (1.2 - 0.4 * st["ring"])))
    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- their warmth --------------------------------------------------------------------------------------------------
    front, arc = st["front"], st["arc"]
    if st["door"] > 0.02:
        wall = np.clip((st["door"] * (0.88 + 0.12 * st["thump"]) - arc) * 14, 0, 1)
        beads = (arc * 6 - st["clock"] * 1.0) % 1.0 < 0.42
        add(rgb, c["copper"], (wall * (0.20 + 0.80 * beads * (0.65 + 0.35 * st["thump"])) * alive * s.hero_light), front)
    rail = st["rail"]
    x = xyz[rail, 0]
    swell = 0.5 * h.level * h.shine + (0.22 + 0.25 * st["thump"] if close else 0.0)
    apart = np.minimum(np.abs(x - st["gap"]), np.abs(x + st["gap"]))
    warm = np.clip((0.17 + swell - apart) * 16, 0, 1) * np.clip(1.05 - apart / (0.4 + 1.6 * swell), 0.25, 1)
    core = np.clip((0.15 - apart) * 30, 0, 1)
    rgb[rail] *= (1 - warm)[:, None]
    level = alive * s.hero_light * (0.75 + 0.25 * np.sin(st["clock"] * np.pi / 2) if calm else 1.0)
    rgb[rail] += (c["copper"] * (warm * (1 - 0.8 * core))[:, None] + c["glow"] * (core * (0.8 + 0.2 * h.shine))[:, None]) * level
