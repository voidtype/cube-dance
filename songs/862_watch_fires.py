"""Village watch-fires passing a warning. Eight beacons, one on each corner of the frame. An ember lands, that beacon
flares scarlet, and it throws the next ember across open air, always to a corner that no edge joins it to. An ember lights
only the bits of frame it passes closest to, so one throw splits into sparks that slide apart and meet again.
The singer fans whatever is burning. At the drop all eight throw at once: sixteen sparks cross at the middles of the edges
and eight fires go up together. In the second drop the embers collide, and the blast rolls out to the corners as a shell.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Red Alert - Jaxx Radio Mix", "artist": "Basement Jaxx", "bpm": 126.85, "seconds": 218}
SWATCHES = {"scarlet": "#ff0a08", "flame": "#ff5a00", "ember": "#ffd9a0", "coal": "#6a0010"}
KNOBS = {"fire": Knob(1.0, 0.3, 1.5), "embers": Knob(1.0, 0.3, 1.4)}
PADS = {"alarm": Pad("fire", "scarlet")}


def setup(cube):
    at = Place(cube)
    home = np.asarray(cube.corner_xyz, np.float32)
    rise = np.where((at.y > -0.9) & (np.abs(at.x) > 0.9) & (np.abs(at.z) > 0.9) & (at.near & 2 == 0), 0.52, 1.0)
    # each light moved onto the middle line of its edge, so all the strips along an edge catch an ember together
    line = np.array(cube.xyz, np.float32)
    along = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    for axis in range(3):
        off = along != axis
        line[off, axis] = np.sign(line[off, axis]) * np.abs(home).max()
    return {"hero": Hero("voice", 280, 1500), "score": Score(), "at": at, "home": home, "xyz": np.asarray(cube.xyz, np.float32), "line": line,
            "gap": (at.gaps[np.arange(cube.n), at.near] * rise).astype(np.float32),  # fire climbs, so it's shorter going up
            "fire": np.zeros(8), "embers": [], "chain": [0, 7], "beat": 0, "blast": 9.0, "fan": 0.0, "wind": 0.0}


def throw(st, start, end, beats, high):
    st["embers"].append([start, end, 0.0, beats, high])
    st["fire"][start] = max(st["fire"][start], 0.55)


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    at, h, rng = st["at"], st["hero"], f.cube.rng
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["embers"].clear()
        st["fire"][:] = 0
        st["blast"] = 9.0
    alive = min(1.0, 4 * f.energy)
    st["fan"] = 1.0 if h.note else max(st["fan"] * np.exp(-beats / 0.5), 0.6 * h.level * h.shine)
    st["wind"] += beats * 0.45
    st["blast"] += beats
    storm = s.storm > 0.5
    fire = st["fire"]
    fire *= np.exp(-beats / (1.1 if storm else 3.0))

    everyone = s.drop or f.pad["alarm"].pressed
    if everyone:
        st["embers"].clear()
        st["beat"] = -1
        fire[:] = 1.0
    if ear.beat:
        st["beat"] += 1
    if (ear.beat or everyone) and alive > 0.2:
        n = max(0, st["beat"])
        if storm or everyone:
            if n % 2 == 0:  # a volley every two beats, on another diagonal each time
                turn = (7, 6, 5, 3)[n // 2 % 4] if s.scene % 2 == 0 else (7, 3)[n // 2 % 2]
                who = range(8) if s.scene % 2 == 0 or everyone else [v for v in range(8) if (v >> 1 & 1) == n // 2 % 2]
                for v in who:
                    throw(st, v, v ^ turn, 1.5, 0.0 if turn == 7 else 0.12)
        elif s.drive > 0.4:
            if n % 2 == 0:
                for i in range(1 + (s.opened >= 48 or s.drops > 0)):
                    here = st["chain"][i]
                    st["chain"][i] = there = here ^ int(rng.choice((3, 5, 6, 7)))
                    throw(st, here, there, 1.6, 0.35)
        elif n % 4 == 0:
            here = st["chain"][0]
            st["chain"][0] = there = here ^ int(rng.choice((3, 6, 7)))
            throw(st, here, there, 3.4, 0.5)

    # --- the embers, nearest bits of frame only
    sparks = np.zeros(at.n, np.float32)
    crossing = False
    for one in st["embers"]:
        before = one[2] / one[3]
        one[2] += beats
        go = one[2] / one[3]
        if go >= 1:
            fire[one[1]] = 1.0
            continue
        crossing |= before < 0.5 <= go
        for back, bright in ((0.0, 1.0),) if storm else ((0.0, 1.0), (0.07, 0.35)):
            u = go - back
            if u < 0:
                continue
            spot = st["home"][one[0]] * (1 - u) + st["home"][one[1]] * u
            spot = spot + np.array([0, one[4] * np.sin(np.pi * u), 0], np.float32)
            spot[1] = min(spot[1], 1.25)
            off = st["line"] - spot
            far = np.einsum("ij,ij->i", off, off)
            far -= far.min()  # squared metres along the edge from the nearest point, however far off the ember is
            np.maximum(sparks, np.clip(1.5 - far / 0.022, 0, 1) * bright, out=sparks)
    st["embers"] = [one for one in st["embers"] if one[2] < one[3]]
    if storm and crossing and s.drops >= 2 and st["blast"] > 1:
        st["blast"] = 0.0

    # --- the beacons: a white heart, orange, then scarlet with torn hard ends
    level = fire[at.near] * (0.80 + 0.45 * st["fan"])
    lick = 0.5 + 0.5 * np.sin(6.283 * (st["wind"] + at.lane)) * np.sin(6.283 * (0.61 * st["wind"] + 3.7 * at.lane))
    tall = (0.05 + 0.40 * level * (0.62 + 0.38 * lick)) * (0.85 if storm else 1.0)
    depth = 1 - st["gap"] / tall
    burn = np.clip(depth * 14, 0, 1) * np.clip(level * 2.4, 0, 1) * k["fire"] * alive * s.light
    heart = np.clip(depth * 1.8 - 0.55, 0, 1) * np.clip(1.6 * level - 0.5, 0, 1)
    rgb += c["scarlet"] * (burn * (0.55 + 0.45 * np.clip(level, 0, 1)))[:, None]
    rgb += c["flame"] * (burn * np.clip(depth * 1.6 - 0.2, 0, 1) * 0.55)[:, None] + c["ember"] * (burn * heart * 0.8)[:, None]
    # cold beacons are only a dull coal, brighter when somebody sings
    rgb += c["coal"] * ((st["gap"] < 0.045) * (0.25 + 0.75 * st["fan"]) * alive * s.hero_light)[:, None]

    if st["blast"] < 1.6:  # the shell of the collision: starts at the middles of the edges, ends in the corners
        size = 1.78 + 0.50 * st["blast"] / 0.8
        far = np.linalg.norm(st["xyz"], axis=1)
        shell = np.clip(1.8 - np.abs(far - size) / 0.045, 0, 1)
        rgb += (c["scarlet"] + c["flame"] * 0.4) * (shell * min(1.0, 1.6 - st["blast"]))[:, None]
    rgb += c["ember"] * (sparks * k["embers"] * alive * max(s.light, 0.3 * s.hero_light))[:, None]
    f.light("alarm", c["scarlet"], 0.25 + 0.75 * float(fire.max()))
