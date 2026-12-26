"""Puffballs and a boot. Fat cream mushrooms sit in a row along the front floor. Every note of the bassline
brings a steel toecap down on the next one: it goes flat, leaves a torn star and coughs a shell of olive-brown
dust that climbs the posts and rolls over the roof. The sole of the boot goes up and down the front posts with the beat.
In the breakdown one swollen puffball is left and the boot hangs over it, creeping lower. The drop stamps, the frame
fills with spore, and where it settles new white heads push up: on the roof first, on the posts too from the second chorus."""
import numpy as np
from cube_dance.program import colour
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Another One Bites The Dust - Remastered 2011", "artist": "Queen", "bpm": 109.93, "seconds": 215}
SWATCHES = {"cream": "#ffdc9a", "dust": "#8a4c0a", "olive": "#5c560a", "torn": "#d43a08", "steel": "#a9c8ff"}

FLOOR = [(-1.0, -1.22, 1.2), (-0.5, -1.22, 1.2), (0.0, -1.22, 1.2), (0.5, -1.22, 1.2), (1.0, -1.22, 1.2),
         (-1.2, -1.22, 0.45), (1.2, -1.22, 0.45), (-1.2, -1.22, -0.4), (1.2, -1.22, -0.4)]
ROOF = [(-0.95, 1.2, 1.2), (-0.32, 1.2, 1.2), (0.32, 1.2, 1.2), (0.95, 1.2, 1.2), (-1.2, 1.2, 0.1), (1.2, 1.2, 0.1)]
POSTS = [(-1.2, -0.45, 1.2), (1.2, -0.45, 1.2), (-1.2, 0.35, 1.2), (1.2, 0.35, 1.2)]


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    spots = np.array(FLOOR + ROOF + POSTS, np.float32)
    far = np.linalg.norm(xyz[:, None] - spots[None], axis=2).astype(np.float32)
    turn = np.arctan2(xyz[:, 1, None] - spots[None, :, 1], (xyz[:, 0, None] - spots[None, :, 0])
                      + (xyz[:, 2, None] - spots[None, :, 2]))
    x, y, z = xyz.T
    g = Place(cube)
    own, every = far.argmin(axis=1), np.arange(cube.n)
    dust, olive = (colour(SWATCHES[k]) for k in ("dust", "olive"))
    n = len(spots)
    return {"hero": Hero("bass", 45, 230), "score": Score(), "x": x, "y": y, "z": z, "far": far.T.copy(),
            "own": own, "near": far[every, own], "star": (0.13 + 0.20 * np.abs(np.cos(2.5 * turn[every, own])) ** 3).astype(np.float32),
            "wave": [w.astype(np.float32) for w in (2.6 * x + 1.1 * z, 3.4 * y + 1.3 * x, 2.9 * z - 2.2 * x + 2.3 * y)],
            "mud": (dust + (olive - dust) * (0.5 + 0.5 * np.sin(1.7 * x + 2 * y))[:, None]).astype(np.float32), "post": g.post,
            "front": z > 0.95, "side": np.where(z > 0.95, 1.0, np.where(z > -0.95, 0.75, 0.45)).astype(np.float32),
            "size": np.where(np.arange(n) < 9, 1.0, 0.0), "flat": np.zeros(n), "gone": np.full(n, 99.0),
            "puffs": [], "at": -1, "bx": 0.0, "stamp": 0.0, "dust": 0.0, "rise": 0.0, "jump": 0.0, "creep": 0.0,
            "big": 1.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z, far, front = st["x"], st["y"], st["z"], st["far"], st["front"]
    if f.discontinuity:
        st["puffs"].clear()
        st["gone"][:] = 99.0
        st["flat"][:] = 0
    alive = min(1.0, 4 * f.energy)
    alone = s.calm > 3 and s.since > 6          # the breakdown: one puffball left
    hold = float(np.clip(s.togo / 7, 0.0, 1)) if s.togo < 7 else 1.0
    storm = s.storm if s.since < 999 else 0.0
    size, gone = st["size"], st["gone"]

    # --- who gets the boot
    gone += beats
    st["stamp"] *= np.exp(-beats / 0.45)
    st["jump"] *= np.exp(-beats / 0.3)
    st["flat"] *= np.exp(-beats / 1.8)
    if ear.snap:
        st["jump"] = 1.0

    def crush(j):
        gone[j], size[j], st["flat"][j] = 0.0, 0.0, 1.0
        st["puffs"] = st["puffs"][-3:] + [[0.0, j]]
        st["dust"] = min(1.0, st["dust"] + 0.12)

    if s.drop:
        for j in (2, 5, 6):
            crush(j)
        gone[:9], size[:9], st["flat"][:9] = 0.0, 0.0, 1.0
        st["stamp"], st["dust"], st["bx"] = 1.0, 1.0, 0.0
    elif h.note and not alone and alive > 0.3:
        st["at"] = (st["at"] + 1) % 5
        st["bx"], st["stamp"] = FLOOR[st["at"]][0], 1.0
        crush(st["at"])
        if st["at"] in (0, 4):                    # the ends take the one round the corner with them
            j = 5 if st["at"] == 0 else 6
            gone[j], size[j], st["flat"][j] = 0.0, 0.0, 1.0
        if storm > 0.5:                           # in a chorus the roof gets it as well
            j = 9 + st["at"] % 4
            gone[j], size[j], st["flat"][j] = 0.0, 0.0, 1.0
    st["dust"] *= np.exp(-beats / 9)

    # --- new heads push up where it settled
    want = np.zeros(len(size))
    want[:9] = 1.0
    want[9:15] = storm > 0.4 and s.since > 1.5
    want[15:] = storm > 0.4 and s.since > 2.5 and s.drops >= 2
    if alone:
        want[:] = 0.0
        want[2] = 1.0
    want *= gone > 1.0
    size += (want - size) * (1 - np.exp(-beats / np.where(want > size, 0.22, 0.5)))
    st["big"] += ((2.3 if alone else 1.0) - st["big"]) * (1 - np.exp(-beats / 3))

    # --- spore: shells from each stamp, and lumps of it drifting upward everywhere
    st["rise"] += beats * (0.35 + 0.35 * s.drive)
    r = float(st["rise"] % (20 * np.pi))
    a, b, d = st["wave"]
    lump = np.sin(a + 0.7 * r) * np.sin(b - 1.9 * r) + 0.6 * np.sin(d - 1.3 * r)
    thick = float((0.17 + 0.27 * st["dust"] + 0.35 * storm * s.drive) * (0.25 if alone else 1.0) * hold)
    cloud = np.clip((lump - 0.95 + 1.15 * thick) * 3.5, 0, 1) * (0.30 + 0.40 * thick)
    shell = np.zeros_like(x)
    for p in st["puffs"]:
        p[0] += beats
        d = np.abs(far[p[1]] - float(0.15 + 1.15 * p[0]))
        shell += np.clip(1.6 - d / float(0.15 + 0.07 * p[0]), 0, 1) * float(max(0.0, 1 - p[0] / 3.0))
    st["puffs"] = [p for p in st["puffs"] if p[0] < 3.0]
    shell = np.minimum(shell, 1.2) * (0.75 + 0.25 * np.sign(lump)) * float((0.75 + 0.25 * storm) * hold)
    light = (cloud + 1.05 * shell) * st["side"] * alive

    # --- the boot. Black leather over a steel sole, down on every beat
    phase = float(getattr(f.audio, "beat", 0.0) or 0.0) % 1.0
    if alone:
        st["creep"] = min(1.0, st["creep"] + beats / 28)
        sole = 1.12 - 1.3 * st["creep"] + 0.03 * np.sin(9 * f.t)
    else:
        st["creep"] = 0.0
        sole = -1.16 + (0.9 + 1.2 * storm) * 4 * phase * (1 - phase) * s.drive
    leather = (y > sole) & (y < sole + 0.55) & st["post"] & front
    shaft = front & (np.abs(x - st["bx"]) < 0.27) & (st["stamp"] > 0.12) & ~st["post"]
    light = np.where(leather | shaft, 0.0, light)
    rgb += st["mud"] * light[:, None]

    # --- torn stars, then the heads
    own, near = st["own"], st["near"]
    flat = np.where(st["flat"] > 0.05, st["flat"], 0).astype(np.float32)
    rgb += c["torn"] * (np.clip((st["star"] - near) * 20, 0, 1) * flat[own] * float(0.9 * alive))[:, None]
    swell = 1 + 0.05 * np.sin(2.1 * f.t + np.arange(len(size))) + 0.18 * st["jump"]
    depth = (0.225 * size * swell).astype(np.float32)[own] - near
    if alone or st["big"] > 1.05:                # the last one is far bigger than its place in the row
        depth = np.maximum(depth, float(0.225 * size[2] * st["big"] * (1 + 0.15 * h.level)) - far[2])
    heads = np.clip(depth * 25, 0, 1) * (depth > -0.02)
    round_ = np.clip(0.6 + 3 * depth, 0, 1)
    rgb *= (1 - heads)[:, None]
    rgb += c["cream"] * (heads * round_ * st["side"] * float((0.85 + 0.15 * st["jump"]) * alive * (0.5 + 0.5 * hold)))[:, None]
    rgb *= s.light

    # --- the hero: steel on the note
    band = (np.abs(y - sole) < 0.085) & st["post"] & (front | (storm > 0.5))
    rgb += c["steel"] * (band * (0.35 + 0.6 * max(ear.thump, 0.6 * alone)) * alive * s.hero_light)[:, None]
    if alone:
        rgb += c["steel"] * ((front & (y > 1.0) & ~st["post"]) * (0.30 + 0.35 * h.level) * alive * s.hero_light)[:, None]
    toe = front & (y < -0.95) & (np.abs(x - st["bx"]) < (1.4 if s.since < 1.2 else 0.24))
    rgb[toe] = rgb[toe] * (1 - min(1.0, st["stamp"] * 1.5)) + c["steel"] * (1.15 * st["stamp"] * alive * s.hero_light)
