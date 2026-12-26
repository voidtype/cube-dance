"""A gold panner's dish. Brown river grit swirls round the floor of the cube and slops up the front posts as the dish
tilts at the crowd; every pass leaves a few more bright specks stuck to the frame, and the singer makes them glitter.
The drop is the last swirl: the mud is flung up and out, and one hard nugget sits in a front corner, too bright to look
at. Kicks shoot its gleam down the three edges it touches, snares answer from the corner across, and it is panned again every eight bars.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Gold Dust (Shy FX Edit)", "artist": "DJ Fresh", "bpm": 177, "seconds": 182}
SWATCHES = {"mud": "#8a3404", "silt": "#3a1402", "foam": "#3fb7a8", "gold": "#ffb000", "blaze": "#fff2c0"}
SEATS = np.array([[-1, -1, 1], [1, 1, 1], [1, -1, 1], [-1, 1, 1]], np.float32)  # the front corners, in the order it's found


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    p = np.stack((x, y, z), 1)
    rng = cube.rng
    # Specks are flakes a hand wide, not single lights, so they carry to the back of the crowd
    flake = np.zeros(cube.n, np.float32)
    for part in cube.runs:
        k = part.stop - part.start
        flake[part] = np.repeat(rng.random(k // 5 + 1), 5)[:k]
    flake = np.where(z > 0.6, flake, 0.35 + 0.65 * flake)  # most of them end up at the front
    rays, near = [], []
    for seat in SEATS:
        gap = np.abs(p - seat)
        order = np.sort(gap, axis=1)
        rays.append(np.where(order[:, 1] < 0.30, order[:, 2], 9.0).astype(np.float32))  # how far down one of its three edges
        near.append(gap.sum(axis=1).astype(np.float32))
    return {
        "hero": Hero("voice", 300, 1300), "score": Score(), "x": x, "y": y, "z": z, "flake": flake,
        "angle": np.arctan2(z, x).astype(np.float32), "lump": rng.random(cube.n).astype(np.float32),
        "coarse": (0.65 + 0.35 * at.grain).astype(np.float32),
        "rays": [(i, v[i]) for v in rays for i in [np.flatnonzero(v < 9)]], "near": near, "facet": np.sign(np.sin(9 * x + 4 * y) * np.sin(8 * y - 5 * z + 1)).astype(np.float32),
        "turn": 0.0, "pan": 0.08, "jolt": 0.0, "kick": 9.0, "snare": 9.0, "sing": 0.0, "fling": 9.0, "nug": 0.0, "seat": 0,
    }


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m.update(turn=0.0, pan=0.08, jolt=0.0, kick=9.0, snare=9.0, sing=0.0, fling=9.0, nug=0.0)
    alive = min(1.0, 3 * f.energy)
    busy = s.drive * alive
    build = float(np.clip(s.togo / 8, 0, 1)) if s.togo < 8 else 1.0

    m["kick"] = 0.0 if ear.kick or ear.beat and m["kick"] > 0.9 else m["kick"] + beats
    m["snare"] = 0.0 if ear.snap and m["snare"] > 0.6 else m["snare"] + beats
    m["fling"] = 0.0 if s.drop else m["fling"] + beats
    m["jolt"] = 1.0 if m["kick"] == 0 else m["jolt"] * np.exp(-beats / 0.5)
    m["sing"] += (h.level - m["sing"]) * (1 - np.exp(-f.dt / 0.06))
    found = 1.0 if s.drops and s.storm > 0.7 else 0.0
    m["nug"] = 1.0 if s.drop else m["nug"] + (found - m["nug"]) * (1 - np.exp(-beats / 2))
    nug = m["nug"]
    m["seat"] = (s.drops + int(s.scene)) % 4 if s.drops else 0
    y, z = m["y"], m["z"]

    # --- the dish: a tilting plane of muddy water going round, always worst on the crowd's side
    speed = 0.22 + 0.16 * busy
    before = m["turn"]
    m["turn"] = (before + beats * speed) % 1.0
    if m["turn"] < before:  # one more time round, a little more gold left behind
        m["pan"] = 0.14 if m["pan"] > 0.36 else m["pan"] + 0.04
    a = 2 * np.pi * m["turn"]
    tilt = 0.20 + 0.30 * busy + 0.12 * nug
    slope = (m["x"] * np.cos(a) + z * (0.55 * np.sin(a) + 0.35)) * tilt
    jump = 0.32 * m["jolt"] * busy * np.clip(z + 0.3, 0, 1)
    top = -0.86 + 0.34 * busy * (1 - 0.6 * nug) + slope + jump - 0.5 * (1 - build)
    under = top - y
    wet = np.flatnonzero(under > -0.07)
    if len(wet):
        deep = under[wet]
        swirl = np.sin(3 * (m["angle"][wet] - a) + 7 * y[wet]) > -0.35  # thick arms of grit in it
        grit = np.clip(deep * 14, 0, 1) * swirl * m["coarse"][wet]
        crest = np.clip(1.4 - np.abs(deep) / 0.05, 0, 1) * (0.4 + 0.6 * (z[wet] > 0))
        rgb[wet] += (c["mud"] * (grit * (0.6 + 0.4 * ear.rumble))[:, None]
                     + c["foam"] * (crest * (0.45 + 0.4 * m["jolt"]))[:, None]) * (alive * build)

    # --- the mud flung off: a brown shell bursting up and back from the front
    if m["fling"] < 4:
        far = m["near"][m["seat"]]
        out = 1.7 * m["fling"]
        shell = (far > out - 0.9) & (far < out) & (m["lump"] > 0.25)
        rgb += (c["mud"] * 1.1) * (shell * (1 - m["fling"] / 4))[:, None]

    # --- the specks: stuck above the water, blinking slowly, bright when she sings
    clean = (m["flake"] < m["pan"] * (0.75 + 0.5 * m["sing"])) & (under < 0)
    if clean.any():
        wink = 0.55 + 0.45 * np.sin(2 * np.pi * (m["flake"][clean] * 97 + s.ear.beats / 4 + 0.25 * m["turn"]))
        hit = np.exp(-m["snare"] / 0.4) * busy * (1 - nug)  # the snare taps the dish and they all flash
        rgb[clean] += c["gold"] * (wink * (0.35 + 0.55 * m["sing"]) + 0.7 * hit)[:, None] * (alive * build)

    rgb *= s.light

    # --- the nugget and its gleam
    if nug > 0.02:
        here = m["seat"]
        there = here ^ 1  # the front corner diagonally across
        power = nug * max(busy, 0.5 * alive) * s.hero_light
        size = 0.62 + 0.22 * m["jolt"]

        def gleam(which, age, reach, strength):
            at, t = m["rays"][which]
            head = reach * (1 - np.exp(-age / 0.28))
            on = (t < head) & (t > head - 1.0 - 0.3 * nug)
            tip = np.clip(1 - np.abs(t - head) / 0.16, 0, 1)
            fade = strength * np.exp(-age / 0.7) * power
            rgb[at] += c["gold"] * (on * 0.85 * fade)[:, None] + c["blaze"] * (tip * fade)[:, None]

        if m["kick"] < 3:
            gleam(here, m["kick"], 2.0, 1.0)
        if m["snare"] < 3:
            gleam(there, m["snare"], 1.6, 0.9)
            answer = (m["near"][there] < 0.55) * np.exp(-m["snare"] / 0.5) * power
            rgb += c["blaze"] * answer[:, None]
        solid = (m["near"][here] < size)
        cut = 0.8 + 0.2 * m["facet"] * np.cos(a)
        rgb *= (1 - solid * nug)[:, None]
        rgb += c["blaze"] * (solid * cut * power * 1.3)[:, None]
