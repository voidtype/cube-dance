"""A terrace of narrow brick house fronts with white marble steps, all pleated out of one strip of paper.

- The street: brick-red fronts side by side along the rails, a shadow between each two, and a white step at every
  door along the bottom. On the posts the pleats show from the side, as zigzags.
- It works like a concertina. It's squeezed into a tight stack, then opens out along the front and round the
  sides, and each kick gives it a squeeze. The snare whitens the steps and runs up the front posts.
- Hero: a lamp in a window. Each note lights one whole house front, top to bottom, further along the street.
- Drop: the pleat is pulled flat. The zigzags snap straight, the kerb goes white-hot, and the street runs out
  from the middle of the front and away down both sides.
- Next drop: the street can't settle. It folds up and is pulled flat again every two bars, the other way about.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Baltimore (Instrumental Mix)", "artist": "Sigma", "bpm": 174.0, "seconds": 318}
SWATCHES = {"brick": "#d8260a", "shade": "#5a0618", "marble": "#fff4e6", "lamp": "#ffb52e"}

HOUSES = (-0.80, 0.27, -0.27, 0.80)  # where a window can light up, across the front


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    # Along the street, unrolled: 0 in the middle of the front, 1 at its posts, 3 at the back ones, 4 behind
    ahead = np.abs(z) >= np.abs(x)
    far = np.where(ahead & (z > 0), np.abs(x), np.where(ahead, 4 - np.abs(x), 2 - z))
    lamps = [np.flatnonzero((np.abs(x - a) < 0.21) & (z > 0.75)) for a in HOUSES]
    return {"hero": Hero("lead", 320, 950), "score": Score(), "at": g, "y": y, "lamps": lamps,
            "street": (far * np.where(x >= 0, 1, -1)).astype(np.float32),
            "zig": (np.abs((1.5 * y + 0.5) % 2.0 - 1.0) * 2 - 1).astype(np.float32),
            "low": y < -0.78, "high": y > 0.78, "front": z > 0.75,
            "width": 0.12, "fold": 1.0, "way": 0.0, "clock": 0.0, "run": 0.0, "kick": 0.0, "snap": 0.0,
            "place": 0, "glow": np.zeros(4), "beats": 0}


def render(f, rgb):
    st, c, h, y = f.state, f.colour, f.state["hero"], f.state["y"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    power = s.drive
    storm = max(s.storm, 1.0 if s.since < 16 else 0.0) * (1.0 if s.since < 4 else min(1.0, 1.4 * power))
    second = s.drops >= 2
    st["clock"] += step
    st["kick"] = 1.0 if ear.beat and power > 0.25 else st["kick"] * np.exp(-step / 0.40)
    st["snap"] = 1.0 if ear.snap and power > 0.25 else st["snap"] * np.exp(-step / 0.45)
    st["beats"] += int(ear.beat)

    # --- how far the concertina is open ---
    turn = st["beats"] % 16
    opened = turn >= 4 if storm < 0.5 else True
    if storm >= 0.5 and second:
        opened = s.since % 8 >= 1.5 or s.since < 6  # folds and is pulled flat again
    wide = 0.36 if opened else 0.13
    if storm >= 0.5:
        wide = 0.52 if opened else 0.16
    flat = storm >= 0.5 and opened
    snap = 0.12 if flat else 0.9
    if s.drop:
        st["width"], st["fold"] = 0.10, 1.0
    st["width"] += (wide - st["width"]) * (1 - np.exp(-step / snap))
    st["fold"] += ((0.0 if flat else 1.0) - st["fold"]) * (1 - np.exp(-step / snap))
    # Away from a kick it slides a little to one side or the other
    aim = 0.0 if storm > 0.5 else (0.45, -0.45)[st["beats"] // 16 % 2]
    st["way"] += (aim - st["way"]) * (1 - np.exp(-step / 3.0))
    outward = -1.0 if second else 1.0
    st["run"] += step * storm * outward * (1.0 + 0.4 * (s.scene % 2))

    # --- the street ---
    w = st["width"] * (1 - 0.22 * st["kick"] * st["fold"])
    here = st["street"] - st["way"]
    here = (here + 4) % 8 - 4
    run = np.where(st["high"] & (s.scene % 4 >= 2), -st["run"], st["run"]) if storm > 0.01 else 0.0
    pleat = here / w + st["fold"] * (0.9 + 0.5 * ear.rumble) * st["zig"]
    if storm > 0.01:
        pleat = np.where(np.abs(st["street"]) > 0, np.abs(pleat), pleat) if flat else pleat
        pleat = pleat - run
    there = np.clip((5.2 - np.abs(here) / w) * 4, 0, 1) if not flat else 1.0
    part = pleat % 2.0  # 0-1 a house in the light, 1-2 the one turned away
    house = (part > 0.10) & (part < 0.92 + 0.12 * power)
    door = np.abs(part - 0.5) < 0.27
    calm = 0.45 + 0.55 * power
    front = 0.45 + 0.55 * st["front"]
    bricks = np.where(house, 0.50 + 0.30 * st["kick"] + 0.15 * ear.rumble, 0.0) * calm * front * there
    side = np.where((part > 1.06) & (part < 1.50), 0.40 * st["fold"] * ear.rumble, 0.0) * calm * front * there
    rgb += c["brick"] * bricks[:, None]
    rgb += c["shade"] * side[:, None]

    # --- marble steps, white-hot when the street's flat ---
    hot = storm * (1 - st["fold"])
    kerb = st["low"] & (door | (hot > 0.5) & house)
    steps = kerb * there * (0.30 + 0.25 * power + 0.35 * st["snap"] + 0.30 * hot) * front
    rgb *= (1 - 0.9 * np.minimum(1, 1.6 * steps))[:, None]
    rgb += c["marble"] * steps[:, None]
    if st["snap"] > 0.03 and power > 0.25:  # the snare climbs the posts
        climb = -1.05 + (1.1 + 1.0 * hot) * min(1.0, 2.5 * (1 - st["snap"]) + 0.3)
        up = st["at"].post & (y < climb) & ((y * 4) % 1.0 > 0.22)
        rgb += c["marble"] * (up * st["snap"] * front * (0.55 + 0.4 * hot))[:, None]

    rgb *= alive * s.light * (1 - 0.65 * ear.lift**2 * (1 - s.storm))

    # --- the lamp in the window ---
    if h.note:
        st["place"] = (st["place"] + 1) % 4
        st["glow"][st["place"]] = 1.0
    keep = np.exp(-step / (0.30 + 0.5 * (1 - power)))
    for i, idx in enumerate(st["lamps"]):
        if not (h.on and i == st["place"] and h.since < 0.8 * s.span):
            st["glow"][i] *= keep
        v = st["glow"][i]
        if v > 0.03:
            rgb[idx] *= 1 - 0.9 * v
            rgb[idx] += c["lamp"] * (1.05 * v * alive * s.hero_light)
