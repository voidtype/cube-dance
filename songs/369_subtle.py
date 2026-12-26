"""A flounder in the sand. At first there is only a dim beige speckle over the floor and halfway up the front,
and a patch of it that shivers a hair out of time: the fish, matched to the grains. A kick makes it slip away in
a puff and vanish again. The drop is when it lifts off, huge, fins rippling, its white belly showing. Kicks dart it
from rail to post, snares flip it from belly to spots and throw sand up the posts, and every eight bars it crosses
to another seabed and wears that one's colours. When the beat goes, the grains settle over it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Subtle", "artist": "Rueben", "bpm": 172, "seconds": 207}
SWATCHES = {"sand": "#c98f4a", "belly": "#fff4ea", "gravel": "#8a78c8", "kelp": "#1f9c78", "fin": "#ff6f61"}
BEDS = ("sand", "kelp", "gravel")
# Where it darts to: each spot has a good part of the front frame inside the fish
SPOTS = np.array([[-0.75, -1.1], [1.15, -0.5], [0.35, 1.12], [-1.15, 0.35], [0.7, -1.1], [1.15, 0.75],
                  [-0.5, 1.12], [-1.15, -0.6]])


def setup(cube):
    rng = cube.rng
    g = Place(cube)
    x, y, z = np.asarray(cube.xyz, np.float32).T
    # Grains the size of a hand, so the speckle can be seen from the dance floor
    cell = np.floor((np.asarray(cube.xyz) + 1.4) / 0.075).astype(int)
    key = cell[:, 0] * 10000 + cell[:, 1] * 100 + cell[:, 2]
    _, back = np.unique(key, return_inverse=True)
    back = back.reshape(-1)
    grain = rng.random(back.max() + 1).astype(np.float32)[back]
    phase = rng.random(back.max() + 1).astype(np.float32)[back]
    front = np.where(z > 0.95, 1.0, np.where(z > 0, 0.42, 0.22)).astype(np.float32)
    return {"hero": Hero("bass", 50, 260), "score": Score(), "x": x, "y": y, "z": z, "front": front, "near": np.flatnonzero(z > 0.95),
            "grain": grain, "phase": phase, "post": g.post | g.corner, "t": 0.0, "ripple": 0.0,
            "spot": 0, "was": SPOTS[0].copy(), "to": SPOTS[0].copy(), "go": 1.0, "puffs": [], "jets": [],
            "flip": 0.0, "side": 0, "kicks": 0, "wait": 0.0, "up": 0.0, "turn": 0.0}


def fish(x, y, at, tilt, ripple, size):
    """Below 0 inside a flat fish with rippling fins, 0 on its outline."""
    a, b = float(np.cos(tilt)), float(np.sin(tilt))
    px, py = x - float(at[0]), y - float(at[1])
    u, v = (px * a + py * b) / (1.12 * size), (py * a - px * b) / (0.72 * size)
    r = np.sqrt(u * u + v * v)
    body = r - 1 - 0.13 * np.sin(9 * np.arctan2(v, u) - ripple)
    tail = np.maximum(np.abs(v) - 0.25 - 0.9 * (-u - 1), np.maximum(-u - 1.55, u + 0.9))
    return np.minimum(body, tail)


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y, front, grain = st["hero"], st["x"], st["y"], st["front"], st["grain"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    b = dt / s.span
    alive = min(1.0, 3 * float(f.energy))
    drive = float(s.drive)
    level = float(h.level)
    if f.discontinuity:
        st["puffs"].clear()
        st["jets"].clear()
        st["up"] = 0.0
    want = 1.0 if s.since < 20 else float(np.clip((s.storm * min(1.0, 1.5 * drive) - 0.5) / 0.3, 0, 1))
    st["up"] += (want - st["up"]) * (1 - float(np.exp(-b / (0.08 if want > st["up"] else 1.5))))
    up = st["up"]
    st["t"] += b
    st["ripple"] += b * (1.5 + 5.0 * level)
    st["wait"] += b

    # --- what the drums do to the fish ---
    dart = s.drop or ear.kick and st["wait"] > (0.9 if up > 0.5 else 3.5) and drive > 0.3
    if dart:
        here = st["was"] + (st["to"] - st["was"]) * min(1.0, st["go"])
        st["puffs"] = st["puffs"][-2:] + [[0.0, np.sqrt(np.square(x - float(here[0])) + np.square(y - float(here[1]))
                                                       + np.square(st["z"] - 1.3)).astype(np.float32)]]
        st["wait"], st["go"], st["was"] = 0.0, 0.0, here
        st["spot"] = 2 if s.drop else (st["spot"] + 1) % len(SPOTS)
        st["to"] = SPOTS[st["spot"]].copy()
        st["kicks"] += 1
    st["go"] = min(1.0, st["go"] + b / (0.8 if up > 0.5 else 1.6))
    if ear.snap and drive > 0.3 and (not st["jets"] or st["jets"][-1][0] > 0.45):
        st["jets"] = st["jets"][-2:] + [[0.0, st["side"] % 2]]
        st["side"] += 1
    if s.drop:
        st["side"], st["flip"], st["go"], st["was"], st["up"] = 0, 0.0, 1.0, st["to"].copy(), 1.0
    ease = st["go"] * st["go"] * (3 - 2 * st["go"])
    at = st["was"] + (st["to"] - st["was"]) * ease
    at[1] = at[1] * (0.25 + 0.75 * up) - 1.0 * (1 - up)  # lying low until it lifts off
    goal = 0.35 * float(np.sin(1.7 * st["spot"])) * (0.3 + 0.7 * up)
    st["turn"] += (goal - st["turn"]) * (1 - float(np.exp(-b / 0.4)))
    st["flip"] += ((st["side"] % 2) - st["flip"]) * (1 - float(np.exp(-b / 0.10)))

    bed = s.scene % 3 if s.drops else 0
    ground = c[BEDS[(bed + 1) % 3 if s.drops > 1 else bed]]

    # --- the seabed ---
    drift = 0.5 + 0.5 * np.sin(6.283 * (0.09 * st["t"] + 0.35 * x + 0.5 * st["phase"]))
    deep = np.clip((0.05 + 0.16 * np.sin(2.3 * x + 0.25 * st["t"]) - y) / 0.25, 0, 1)
    sand = (grain > 0.52) * deep * front * (0.26 + 0.24 * drift + 0.22 * float(ear.thump) * drive)
    k = st["near"]  # the fish swims along the front
    fx, fy, spotted = x[k], y[k], grain[k]
    d = fish(fx, fy, at, st["turn"], st["ripple"], 0.8 + 0.25 * up)
    inside = np.clip(-d / 0.03, 0, 1)
    sand[k] *= 1 - inside
    rgb += ground * (sand * (1 + 0.5 * up) * alive)[:, None]

    # --- lying still: the same grains, only out of time, and an outline that shivers ---
    if up < 0.99:
        shiver = 0.5 + 0.5 * np.sin(6.283 * (1.0 * st["t"] - 1.4 * fx + st["phase"][k]))
        same = (spotted > 0.45) * inside * (0.20 + 0.42 * shiver * (0.5 + 0.5 * level))
        line = np.clip(1.4 - np.abs(d) / 0.09, 0, 1) * (0.45 + 0.45 * float(ear.crack) + 0.35 * float(ear.lift))
        rgb[k] += ground * (same * (1 - up) * alive)[:, None]
        rgb[k] += c["belly"] * (line * (0.4 + 0.6 * shiver) * (1 - up) * alive)[:, None]

    # --- sand: a puff where it was, and a jet up the posts on the snare ---
    loud = 0.55 + 0.45 * up
    for puff in st["puffs"]:
        puff[0] += b
        age = puff[0]
        ring = np.clip(1.5 - np.abs(puff[1] - 0.45 - 1.5 * age) / (0.25 + 0.2 * age), 0, 1)
        fade = max(0.0, 1 - age / 2.2)
        rgb += ground * (ring * (grain > 0.25 + 0.25 * age) * fade * loud * (0.35 + 0.65 * front) * 1.15)[:, None]
    for jet in st["jets"]:
        jet[0] += b
        p = min(1.0, jet[0] / 1.7)
        top = -1.35 + 2.75 * (4 * p * (1 - p)) * (0.55 + 0.45 * up)
        lit = np.clip((top - y) / 0.05, 0, 1) * np.clip(1 - (top - y) / 1.7, 0.12, 1)
        rgb += c["belly"] * (lit * st["post"] * (grain > 0.35 + 0.4 * p) * front * (1 - p) ** 0.5 * loud * 0.75)[:, None]
    st["puffs"] = [q for q in st["puffs"] if q[0] < 2.2]
    st["jets"] = [q for q in st["jets"] if q[0] < 1.7]

    # --- lifted off: belly on one side, the seabed's spots on the other ---
    if up > 0.01:
        two = s.scene % 4 >= 2 or s.drops > 1  # its mate swims opposite
        shapes = [(d, st["flip"])]
        if two:
            shapes.append((fish(fx, fy, -at, st["turn"] + np.pi, st["ripple"] + 2.0, 0.9), 1 - st["flip"]))
        part = rgb[k]
        for gap, flip in shapes:
            cover = np.clip(-gap / 0.03, 0, 1) * up
            part *= (1 - cover)[:, None]
            part += c["belly"] * (cover * (1 - flip) * (0.75 + 0.25 * float(ear.thump)))[:, None]
            part += ground * (cover * flip * np.where(spotted > 0.40, 1.3, 0.10))[:, None]
            fringe = np.clip(1.5 - np.abs(gap - 0.12) / 0.12, 0, 1)
            part += c["fin"] * (fringe * (0.55 + 0.45 * level) * up)[:, None]
        rgb[k] = part
    rgb *= max(float(s.light), 0.0)
