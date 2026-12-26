"""A porch at dusk. One honey lamp sits at the top of one post, and each stab of the tune makes it throw longer
bars of light along the three edges that meet there. Two rocking chairs, one painted red and one sage green,
tip on the floor either side: a curved runner whose middle rolls to and fro along the floor while its two ends
see-saw up the posts. They're never quite in step. Moths come to the lamp; in the breakdown it's fireflies.
Before the drop the lamp clicks off. It clicks on again with both chairs in time, and their long shadows swing
right over the lit boards of the roof. Later they rock so hard that they go all the way over the top."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "Porchlight And Rocking Chairs (KiNK Remix)", "artist": "Jimpster", "bpm": 120.01, "seconds": 420}
SWATCHES = {"honey": "#ff9a14", "amber": "#a83c00", "moth": "#fff0d0", "red": "#e02a12", "sage": "#1fa06a",
            "plum": "#48128c", "fly": "#b6e020"}
TAU = 2 * np.pi


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    lamp = np.array([1.24, 1.24, 1.24], np.float32)
    away = np.abs(cube.xyz - lamp)
    far = away.max(axis=1)                          # along the lamp's own edges, this is how far down
    own = np.sort(away, axis=1)[:, 1] < 0.36        # on one of those three edges
    lamp2 = np.abs(cube.xyz + np.array([1.24, -1.24, 1.24], np.float32))
    return {"hero": Hero("stab", 300, 1900), "score": Score(), "at": Place(cube), "xyz": cube.xyz.astype(np.float32),
            "x": x, "y": y, "z": z, "h": y - y.min(), "far": far.astype(np.float32), "own": own,
            "far2": lamp2.max(axis=1).astype(np.float32), "own2": np.sort(lamp2, axis=1)[:, 1] < 0.36,
            "sideA": np.flatnonzero(x < -0.95), "sideB": np.flatnonzero(x > 0.95), "ring": np.arctan2(z, -y) / TAU, "roof": y > 0.95,
            "fan": np.arctan2(z - 1.9, x - 1.9), "moths": Walkers(cube, 5), "flies": cube.rng.random((9, 3)),
            "spot": (cube.rng.random((9, 3)) * 2 - 1) * 1.25, "edge": cube.rng.integers(0, 3, (9, 2)),
            "a": 0.0, "b": 0.37, "bar": 0.0, "over": 0.0, "warm": 0.0, "clock": 0.0, "amp": 0.3, "up": False,
            "calm": 0.0, "step": 0.0}


def runner(st, side, middle, thick=0.10):
    """A curved rocker on one side of the porch, touching the floor at ``middle``."""
    s = st["z"][side] - middle
    d = np.abs(st["h"][side] - 0.10 - 0.33 * s * s)
    return np.clip((thick - d) * 30, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)
    ease = lambda b: 1 - np.exp(-beats / b)
    y, z = st["y"], st["z"]
    was = st["up"]
    storm = st["up"] = s.storm > (0.35 if was else 0.6)
    calm = s.drive < 0.4 and not storm
    st["calm"] += (float(calm) - st["calm"]) * ease(2)
    scene = (0, 1, 3, 2)[s.scene % 4] if s.drops < 2 else (3, 0, 2, 1)[s.scene % 4]
    st["clock"] += beats

    # --- the chairs. Left alone they drift apart; in the drop they fall into time.
    st["a"] += beats / 4
    if storm:
        want = 0.5 if s.scene % 2 else 0.0  # together, or one going as the other comes
        slip = (st["a"] + want - st["b"] + 0.5) % 1.0 - 0.5
        st["b"] += beats / 4 + slip * ease(0.7)
    else:
        st["b"] += beats / 4.7
    st["amp"] += ((0.62 if storm else 0.2 if calm else 0.42) - st["amp"]) * ease(1.5)
    ca, cb = (st["amp"] * np.sin(TAU * st[k]) for k in ("a", "b"))
    tap = 0.62 + 0.45 * ear.thump * s.drive
    act = 9 if s.drops else s.opened // 32
    if not (storm and scene == 3):
        for side, middle, tone, on in (("sideA", ca, c["red"], 1.0), ("sideB", cb, c["sage"], float(act >= 1 or calm))):
            m = st[side]
            glow = runner(st, m, middle) * tap * on * (1 - 0.45 * st["calm"]) * (0.45 if storm and scene == 2 else 1)
            rgb[m] += tone * (glow * alive)[:, None]
    else:  # right over the top: the runners roll all the way round their own side, opposite ways
        st["over"] += beats / 8 * (0.7 + 0.6 * ear.thump)
        for side, at, tone in (("sideA", st["over"], c["red"]), ("sideB", -st["over"], c["sage"])):
            m = st[side]
            for half in (0.0, 0.5):  # the runner, and the headrest opposite
                gap = np.abs((st["ring"][m] - at + half + 0.5) % 1.0 - 0.5)
                wide = 0.15 if half == 0 else 0.035
                rgb[m] += tone * (np.clip((wide - gap) * 60, 0, 1) * (tap + 0.2) * alive)[:, None]

    if storm and scene == 0:  # boards of the roof in lamplight, with two shadows swinging across
        board = (np.abs(st["x"] - z) * 2.6 % 1.0 < 0.55) & st["roof"]
        light = board * (0.42 + 0.35 * h.level)
        for c0, sway in ((-0.65, ca), (0.65, cb)):
            line = st["x"] - c0 - 2.1 * sway - 0.35 * z * np.sign(c0)
            light = light * (np.abs(line) > 0.36)
            rim = (np.abs(np.abs(line) - 0.36) < 0.05) & (y > -0.9)
            rgb += c["plum"] * (rim * 1.5 * alive)[:, None]
        rgb += c["honey"] * (light * alive)[:, None]
    elif storm and scene == 1:  # the slats of the chair backs, fanned out from the lamp over roof and floor
        turn = 0.30 * np.sin(TAU * st["a"])
        slat = ((st["fan"] + turn * np.where(y > 0, 1, -1)) * 3.6 % 1.0) < 0.42
        flat = (np.abs(y) > 0.95) & (st["far"] > 0.5)
        rgb += (c["amber"] * 1.3) * (slat * flat * (0.45 + 0.75 * h.level) * alive)[:, None]

    # --- moths, and fireflies when it goes quiet
    crowd = 1.0 if storm and scene == 2 else 0.5 * (act >= 2) * (1 - st["calm"]) * (not storm)
    if crowd > 0.02:
        rate = 0.28 + 0.5 * ear.air
        st["moths"].move(beats * rate * (1.6 if h.note else 1.0))
        dots = st["moths"].light(0.16)
        many = 5 if storm else 2
        rgb += c["moth"] * (np.minimum(1, dots[:, :many].sum(axis=1)) * crowd * 1.1 * alive)[:, None]
        if storm:  # each leaves its dusty shadow on the far side
            other = np.full(len(y), 9.0, np.float32)
            for px, py, _ in -st["moths"].at[:3].astype(np.float32):
                np.minimum(other, (st["x"] - px) ** 2 + (y - py) ** 2, out=other)
            rgb += c["plum"] * (np.clip((0.2 - other) * 12, 0, 1) * 1.3 * alive)[:, None]
    if st["calm"] > 0.05:
        for k in range(9):
            wink = np.sin(TAU * (st["clock"] / (9 + 5 * st["flies"][k, 0]) + st["flies"][k, 1]))
            if wink > 0.5:
                at = st["spot"][k].copy()
                keep = st["edge"][k, 0]
                for j in range(3):
                    if j != keep:
                        at[j] = 1.25 if st["flies"][k, j] > 0.5 else -1.25
                at[keep] += 0.12 * np.sin(st["clock"] * 0.8 + k)
                near = np.abs(st["xyz"] - at).max(axis=1) < 0.17
                rgb[near] += c["fly"] * ((wink - 0.5) * 2 * st["calm"] * alive)
        sky = (np.abs(y - 0.55 + 0.35 * np.sin(st["clock"] / 20)) < 0.05) * st["calm"]
        rgb += c["plum"] * (sky * 0.9 * alive)[:, None]

    rgb *= (1 - 0.3 * h.level) * s.light if not storm else s.light

    # --- the lamp. Each stab throws its bars further down the three edges, and higher notes go furthest.
    if h.note:
        st["bar"] = max(st["bar"], 0.55 + (1.35 if storm else 1.0) * (0.45 + 0.55 * np.clip(h.pitch, 0, 1)))
    room = 0.55 if storm and scene == 3 else 1.0  # shorter while the chairs go over
    st["bar"] *= np.exp(-beats / (0.75 if h.on else 0.4))
    pads = [("far", "own")] + ([("far2", "own2")] if storm and s.drops >= 2 else [])
    for far, own in pads:
        d = st[far]
        bulb = d < 0.34
        reach = 0.34 + st["bar"] * room
        beam = (d >= 0.42) & (d < reach) & st[own]
        lamp = (0.75 + 0.45 * h.level) * alive * s.hero_light
        rgb[bulb] = c["honey"] * lamp + c["moth"] * (0.35 * h.level * lamp)
        rgb[beam] = rgb[beam] * 0.2 + c["honey"] * (0.95 * lamp)
        end = st[own] & (np.abs(d - reach) < 0.05) & (reach > 0.5)
        rgb[end] = c["moth"] * lamp
