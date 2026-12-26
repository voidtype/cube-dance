"""Two particles sit at opposite corners of the cube with only black between them, and share one spin. Each growl
of the bass flips it: the one that was up, a sour white arm reaching along its post, is down in the same instant, two
indigo arms lying flat, and the other has turned up. They never agree. In a breakdown the length is shared out
instead: every inch one gains, the other loses. As the beat builds, a ruler's ticks appear on the six edges that touch neither.
The drop measures them. A thin caliper blade shoots along the diagonal and snaps shut on one corner, and both
freeze. Then false pairs break out all over the frame, always exactly opposite each other, and get the answer wrong:
both white, both indigo, or neither. Later the true pair goes for a walk, each a perfect mirror of the other through the
middle of the cube, or all eight corners split into two teams. The second drop closes two upright jaws from the sides instead.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Entangled", "artist": "Noisia", "bpm": 140, "seconds": 195}
SWATCHES = {"indigo": "#3510ff", "sour": "#efffa8", "acid": "#c8ff2a"}
BITS = (4, 2, 1)  # along x, up, along z
TEAM = [bin(c).count("1") % 2 for c in range(8)]


def setup(cube):
    xyz, rng = np.asarray(cube.xyz), cube.rng
    # False pairs: a short length of truss, and the one exactly opposite through the middle
    pairs = []
    for k in range(48):
        axis, along = k % 3, rng.uniform(-1.05, 1.05)
        spot = np.where(rng.random(3) < 0.5, -1.15, 1.15)
        spot[axis] = along
        half = np.full(3, 0.24)
        half[axis] = 0.17
        pairs.append([np.flatnonzero((np.abs(xyz - way * spot) < half).all(axis=1)) for way in (1, -1)])
    hexagon = [(5, 7), (7, 6), (6, 2), (2, 0), (0, 1), (1, 5)]
    ticks = []
    for a, b in hexagon:
        idx, p = cube.route(a, b)
        for j in range(5):
            ticks.append(idx[np.abs(p - (0.2 + 0.15 * j)) < 0.011])
    return {"hero": Hero("bass", 55, 300), "score": Score(), "diag": (xyz @ np.array([-1, 1, 1]) / np.sqrt(3)).astype(np.float32),
            "x": xyz[:, 0].astype(np.float32), "pairs": pairs, "ticks": ticks, "spin": 1, "since": 9.0, "roll": 0.0,
            "share": 0.5, "phase": 0.0, "says": np.zeros((48, 2), int), "turn": 0, "hot": 0.0,
            "legs": [(4, 0)], "gone": 0.0}


def render(f, rgb):
    s, c, cube, h = f.state, f.colour, f.cube, f.state["hero"]
    o = s["score"].follow(f, h)
    beats, rng = f.dt / o.span, cube.rng
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        s.update(legs=[(4, 0)], gone=0.0, says=np.zeros((48, 2), int), since=9.0)
    storm, calm = o.storm, 1 - o.drive
    scene = (o.scene + (2 if o.drops % 2 == 0 and o.drops else 0)) % 4 if storm > 0.45 else -1
    frozen = o.since < 4
    s["since"] += beats
    s["hot"] *= np.exp(-beats / 0.5)
    flip = h.note and s["since"] > 0.72 and not frozen
    if flip:
        s["spin"], s["since"], s["hot"] = -s["spin"], 0.0, 1.0
        s["turn"] += 1
        fresh = rng.choice(48, 14, replace=False)  # some change their story
        s["says"][fresh] = rng.integers(0, 3, (14, 2)) * (rng.random((14, 1)) < 0.62)
        same = fresh[:6]
        s["says"][same, 1] = s["says"][same, 0]  # wrong: they agree
    s["roll"] = (s["roll"] + beats * (0.35 + 0.9 * h.level) * (not frozen)) % 1
    s["phase"] += beats / 16

    def arm(corner, axis, reach, tone, up, level):
        """A length of truss from a corner, with a notch that runs out when it's up and in when it's down."""
        idx, p = cube.route(corner, corner ^ BITS[axis])
        notch = (p * 5 - (s["roll"] if up else -s["roll"])) % 1 > 0.22
        rgb[idx] += np.multiply.outer((p < reach) * (notch | (p < 0.14)) * level, tone)

    def particle(corner, up, level=1.0, reach=None):
        full = (0.34 + 0.34 * h.level + 0.10 * s["hot"]) if reach is None else reach
        if up:
            arm(corner, 1, full, c["sour"], True, level)
        else:
            arm(corner, 0, full * 0.8, c["indigo"], False, level * 0.95)
            arm(corner, 2, full * 0.8, c["indigo"], False, level * 0.95)

    # The ruler, a tick more on each beat as the song fills up
    if o.drive > 0.5 and storm < 0.5 and o.opened >= 16:
        shown = o.opened % 32
        for j, idx in enumerate(s["ticks"]):
            if j * 32 / 30 <= shown:
                rgb[idx] += c["acid"] * ((1.0 if j * 32 // 30 == shown else 0.38) * alive * (1 - storm))

    if scene in (0, 3):
        for (one, two), says in zip(s["pairs"][:34 if scene == 0 else 40], s["says"]):
            if frozen:
                break
            for idx, say in ((one, says[0]), (two, says[1])):
                if say:
                    rgb[idx] += c["sour" if say == 1 else "indigo"] * (0.85 * storm * (0.75 + 0.45 * s["hot"]))
    rgb *= o.light

    # --- the pair ---------------------------------------------------------------------------------
    glow = alive * o.hero_light
    up = s["spin"] > 0
    if scene == 1 and not frozen:
        # Off for a walk, one the mirror of the other through the middle
        s["gone"] += beats * 0.75
        if s["gone"] >= 1:
            s["gone"] -= 1
            a, b = s["legs"][-1]
            ways = [b ^ d for d in BITS if b ^ d != a]
            s["legs"] = s["legs"][-2:] + [(b, ways[int(rng.integers(2))])]
        for back, (a, b) in enumerate(reversed(s["legs"])):
            for flipx, on in ((0, up), (7, not up)):
                idx, p = cube.route(a ^ flipx, b ^ flipx)
                behind = s["gone"] + back - p
                body = (behind > 0) & (behind < (1.35 if on else 0.6)) & ((behind * 5) % 1 > 0.18)
                rgb[idx] += np.multiply.outer(body * glow, c["sour"] if on else c["indigo"])
    elif scene == 2 and not frozen:
        for corner in range(8):  # two teams, never the same
            particle(corner, up == bool(TEAM[corner]), glow, 0.24 + 0.20 * h.level + 0.06 * s["hot"])
    elif calm > 0.6 and storm < 0.4 and o.opened >= 8:
        # What one gains the other loses
        want = 0.5 + 0.46 * np.sin(2 * np.pi * s["phase"]) + 0.12 * s["spin"] * h.level
        s["share"] += (want - s["share"]) * (1 - np.exp(-beats / 0.6))
        for corner, part in ((4, s["share"]), (3, 1 - s["share"])):
            for axis in range(3):
                arm(corner, axis, 0.06 + 0.92 * np.clip(part, 0, 1), c["sour"] if part > 0.5 else c["indigo"],
                    part > 0.5, glow * (0.8 if part > 0.5 else 0.95))
    else:
        still = 0.62 if frozen else None
        dim = 0.0 if scene in (0, 3) and not frozen else 1.0
        if dim:
            particle(4, up, glow, still)
            particle(3, not up, glow, still)

    # --- the caliper ---------------------------------------------------------------------------------
    if o.drop:
        s["spin"] = -1  # measured: the far corner is up
    if o.since < 8:
        shut = np.clip(o.since / 0.35, 0, 1) ** 2
        open_ = np.clip((o.since - 4) / 4, 0, 1) ** 2
        fade = np.clip((8 - o.since) / 2, 0, 1)
        if o.drops % 2:
            place = -2.2 + 3.35 * shut - 3.4 * open_
            blade = np.abs(s["diag"] - place) < 0.055
            stop = (np.abs(s["diag"] - 2.12) < 0.09) & (o.since < 5)
            rgb += np.multiply.outer((blade | stop) * fade, c["acid"])
            if o.since < 4:  # and its jaws hold the far corner
                rgb += np.multiply.outer((s["diag"] > max(place, 1.0)) * 0.75 * np.exp(-o.since / 2.5), c["sour"])
        else:
            place = 1.32 - 1.0 * shut + 1.0 * open_
            blade = np.abs(np.abs(s["x"]) - place) < 0.05
            rgb += np.multiply.outer(blade * fade, c["acid"])
            if o.since < 4:
                rgb += np.multiply.outer((np.abs(s["x"]) > 1.27) * (s["x"] < 0) * 0.8 * np.exp(-o.since / 2.5), c["sour"])
                rgb += np.multiply.outer((np.abs(s["x"]) > 1.27) * (s["x"] > 0) * 0.9 * np.exp(-o.since / 2.5), c["indigo"])
