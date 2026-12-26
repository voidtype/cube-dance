"""The boat that hits the edge of the sky. A cream sail crosses flat, calm, painted blue, and each clear
note takes a warm light one tread further up a flight of steps. At the drop the sky rips open from a door in the frame:
raw white shafts pour out of it and turn, every kick pushes a shell of light down them, each snare tears
the hanging blue canvas into new strips, and the sea has gone dead grey. Each drop has its door elsewhere.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Stepped Outside - Original Mix", "artist": "Loadstar", "bpm": 174, "seconds": 300}
SWATCHES = {"sky": "#1f7dff", "deep": "#0a3fd0", "sail": "#ffe6b0", "raw": "#f4f8ff", "dead": "#6c7c8c"}
DOORS = ((1.0, -0.1), (-1.0, -0.1), (0.0, -1.0))


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    axis = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)
    flat = np.where(axis == 2, z, x)
    rng = cube.rng
    strip = np.floor((flat + 1) * 4.99).astype(int) + 10 * at.quarter
    # Every door sees each light at an angle and a distance
    views = []
    for dx, dy in DOORS:
        views.append((np.arctan2(y - dy, x - dx).astype(np.float32),
                      np.sqrt((x - dx) ** 2 + (y - dy) ** 2 + 0.25 * (z - 1) ** 2).astype(np.float32)))
    # Steps from the middle of the street out to both front posts and up them
    tread = np.where(axis == 1, 4 + (y + 1) * 4, np.abs(x) * 4)
    steps = (z > 0.75) & ((axis == 1) | (axis == 0) & (y < 0))
    return {"hero": Hero("lead", 300, 900), "score": Score(), "near": z > -0.7, "x": x, "y": y, "z": z, "flat": flat,
            "post": axis == 1, "views": views, "strip": strip, "strips": int(strip.max()) + 1,
            "hang": rng.random(int(strip.max()) + 1).astype(np.float32),
            "jag": (rng.random(48)[np.floor((y + z + 2.1) * 8).astype(int) % 48] * 0.5).astype(np.float32),
            "tread": np.where(steps, np.floor(tread), 99).astype(int), "edge": (tread % 1.0 > 0.14),
            "sail": -1.6, "thud": 0.0, "swell": 0.0, "spin": 0.0, "climb": 0, "bow": 0.0, "noted": 9.0,
            "shells": [], "kick": 0.0, "snap": 0.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, x, y = s.ear, q["x"], q["y"]
    beats = f.dt / s.span
    if f.discontinuity:
        q["shells"], q["climb"] = [], 0
    alive = min(1.0, 3 * f.energy)
    hold = float(np.clip(s.togo / 8, 0.1, 1)) if s.togo < 8 else 1.0
    out = float(np.clip(1.6 * s.storm - 0.45, 0, 1)) * hold  # outside, past the painted sky
    calm = 1 - out
    if ear.kick:
        q["kick"] = 1.0
        if s.drive > 0.3:
            q["shells"] = q["shells"][-1:] + [0.0]
    if ear.snap and q["snap"] < 0.3:
        q["snap"] = 1.0
        if s.drive > 0.3:                # a new rip in a third of the strips
            some = f.cube.rng.random(q["strips"]) < 0.35
            q["hang"][some] = f.cube.rng.random(int(some.sum()))
    q["kick"] *= np.exp(-beats / 0.55)
    q["snap"] *= np.exp(-beats / 0.55)
    q["swell"] += beats * (0.10 + 0.25 * s.drive)

    # --- inside: flat water and one sail ---------------------------------------
    if calm > 0.01:
        lift = 0.85 * q["kick"] * s.drive
        dash = (q["flat"] * 2.5 + q["swell"]) % 1.0 < 0.50
        water = q["near"] & ((y < -0.8) & dash | q["post"] & (y < -0.85 + lift))
        rgb += c["deep"] * (water * (0.5 + 0.4 * ear.rumble) * alive * calm * hold)[:, None]
        # The painted sky, in two still bars that the snare knocks on
        painted = (y > 0.8) & (np.abs(q["flat"]) < 0.30 + 0.55 * q["snap"] * s.drive)
        rgb += c["sky"] * (painted * (0.4 + 0.5 * q["snap"] * s.drive) * alive * calm * hold)[:, None]
        q["sail"] += beats * (0.16 + 0.24 * s.drive)
        if q["sail"] > 1.0:              # thud
            q["sail"], q["thud"] = -1.35, 1.0
        q["thud"] *= np.exp(-beats / 1.2)
        high = (1.15 - y) * 0.33         # a triangle, upright at the bow
        ahead = q["sail"] + 0.35 - x
        boat = q["near"] & (ahead > 0) & (ahead < np.maximum(high, 0.05) * 1.5)
        rgb *= (1 - 0.9 * calm * boat)[:, None]
        rgb += c["sail"] * (boat * alive * calm * 0.95)[:, None]
        wall = (x > 0.8) & (np.abs(y + 0.4) < 1.2 * (1 - q["thud"]) + 0.1)
        rgb += c["sky"] * (wall * q["thud"] * calm * alive * hold)[:, None]

    # --- outside: white light from the door ------------------------------------
    angle, far = q["views"][(max(1, s.drops) - 1) % 3]
    scene = s.scene % 4
    if out > 0.01:
        turn = -1 if scene % 2 else 1
        q["spin"] += turn * beats * (0.045 + 0.03 * ear.rumble)
        rays = (5, 7, 4, 9)[scene]
        ray = (angle * rays / (2 * np.pi) + q["spin"] * rays / 4) % 1.0 < 0.34 + 0.12 * ear.rumble
        ray &= q["near"]                 # it pours towards the crowd, so the back stays dark
        push = np.full(len(x), 0.34, np.float32)
        for age in q["shells"]:
            behind = age * 1.9 - far
            push += (behind > 0) * np.exp(-np.maximum(behind, 0) * 1.0) * np.exp(-age / 2.5)
        rgb += c["raw"] * (ray * np.minimum(push, 1.0) * out * alive)[:, None]
        # Dead grey sea, heaved by the bass
        slab = (y < -0.8) & ((q["flat"] * 1.5 - 2 * q["swell"]) % 1.0 < 0.25 + 0.4 * ear.rumble)
        rgb += c["dead"] * (slab * ~ray * out * 0.55 * alive)[:, None]
        # What's left of the sky hangs in strips from the top
        long = q["hang"][q["strip"]]
        torn = (y > 1.0 - 1.5 * long * long) & (long > 0.55) & ~ray
        rgb += c["sky"] * (torn * out * alive * (0.42 + 0.58 * q["snap"]))[:, None]
        # and the doorway itself
        door = far < 0.46 + 0.22 * q["kick"]
        rgb += c["raw"] * (door * out)[:, None]
    q["shells"] = [a + beats for a in q["shells"] if a < 5]
    if s.since < 2.2:                    # the rip: blue shrinks back from a bright ragged hole
        front = 1.7 * s.since - q["jag"]
        rgb *= (far < front)[:, None]
        rgb += c["sky"] * ((far >= front) * 0.55)[:, None]
        rgb += c["raw"] * (np.abs(far - front) < 0.16)[:, None]
    rgb *= s.light

    # --- the steps --------------------------------------------------------------
    q["noted"] += beats
    if h.note and q["noted"] > 0.4:
        q["noted"] = 0.0
        q["climb"] += 1
        if q["climb"] > 12:              # the top: a bow, and down again
            q["climb"], q["bow"] = 1, 1.0
    q["bow"] *= np.exp(-beats / 1.0)
    new = q["tread"] == q["climb"] - 1
    below = q["climb"] - 1 - q["tread"]
    old = (below > 0) & (below < (2 if out > 0.5 else 4))      # the last few treads stay warm behind the climber
    glow = new * (0.55 + 0.45 * np.exp(-q["noted"] / 1.5)) + old * (0.62 - 0.14 * below) * (0.7 + 0.3 * h.level)
    glow = np.maximum(glow, (q["tread"] < 12) * q["bow"]) * q["edge"]
    if out > 0.5:                        # the door outshines the steps next to it
        beside = far > 0.46 + 0.22 * q["kick"]
        new, old, glow = new & beside, old & beside, glow * beside
    rgb *= (1 - 0.9 * (new | old))[:, None]
    rgb += c["sail"] * (glow * alive * s.hero_light * hold**0.5)[:, None]
