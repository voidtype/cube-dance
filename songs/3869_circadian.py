"""A mimosa shut in a wine cellar to see whether it still knows when morning is. Pairs of sage-green leaflets
line every edge, folding and opening in the dark on a clock of their own. The bass brushes one twig at a time
and it flinches shut. The drop throws the cellar door open: a hard wedge of raw noon yellow cuts in from one side
and swings on the bass, and with every kick the leaves flare and clap shut pair by pair, running away from the light, until
the snare opens the far ones again. After the second drop there are two doors, and the wedges cross.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Circadian", "artist": "Alix Perez", "bpm": 139.97, "seconds": 285}
SWATCHES = {"sage": "#4fb060", "deep": "#0a5a3c", "noon": "#ffc800", "white": "#fff3b0", "touch": "#b8ff5a"}
PAIRS = 5   # to an edge


def setup(cube):
    at = Place(cube)
    flat = np.stack((at.x, at.y, at.z), 1)
    along = np.take_along_axis(flat, np.abs(flat).argmin(axis=1)[:, None], 1)[:, 0]
    u = np.clip((along + 1) / 2, 0, 0.9999) * PAIRS
    pair = at.edge * PAIRS + u.astype(int)
    many = np.maximum(np.bincount(pair, minlength=12 * PAIRS), 1)
    mid = np.stack([np.bincount(pair, flat[:, k], 12 * PAIRS) / many for k in range(3)], 1)
    twigs = [e for e in range(12) if mid[e * PAIRS:(e + 1) * PAIRS, 2].mean() > 0.6]   # the four at the front
    sides = [e for e in range(12) if e not in twigs and abs(mid[e * PAIRS:(e + 1) * PAIRS, 2].mean()) < 0.5]
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "pair": pair, "mid": mid,
            "leaf": np.abs((u % 1.0) - 0.5).astype(np.float32) * 2, "twigs": twigs, "sides": sides,
            "depth": np.where(at.z > 0.72, 1.0, np.where(at.z < -0.72, 0.10, 0.26)).astype(np.float32),
            "open": np.full(12 * PAIRS, 0.5, np.float32), "glow": np.zeros(12 * PAIRS, np.float32),
            "warm": np.zeros(12 * PAIRS, np.float32),
            "clock": 0.0, "waves": [], "door": 0.0, "swing": 0.0, "blow": 0.0, "touch": 0, "at_twig": 0,
            "lit": 0.0, "clap": 0.0}


def wedge(at, side, aim, half):
    """A door's worth of daylight from beyond one side of the front, 0 or 1 with a hard edge."""
    turn = np.arctan2(at.y - 0.55, at.x * side + 1.9)
    return np.clip((half - np.abs(turn - aim)) * 30, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    at, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = float(min(1.0, 3 * f.energy))
    busy = float(np.clip(s.drive * 1.2, 0, 1))
    if f.discontinuity:
        st["waves"].clear()
        st["glow"][:] = st["warm"][:] = 0
        st["door"] = st["blow"] = st["lit"] = 0.0
    mid, opened, glow, warm = st["mid"], st["open"], st["glow"], st["warm"]
    side = 1 if s.scene % 2 == 0 else -1          # the door changes sides every eight bars
    two = s.drops >= 2 and s.storm > 0.4

    # --- the plant's own clock: a slow fold that climbs the cube ---
    st["clock"] += beats / (16 - 8 * busy)
    want = 0.5 + 0.5 * np.sin(2 * np.pi * (st["clock"] - 0.22 * mid[:, 1] - 0.13 * mid[:, 0] * side))
    want = 0.10 + 0.62 * np.clip(want * 1.5 - 0.25, 0, 1)
    opened += (want - opened) * (1 - np.exp(-beats / 0.9))
    glow *= np.exp(-beats / 0.8)
    warm *= np.exp(-beats / 0.45)

    # --- each kick is daylight arriving: the leaves clap shut in turn, away from the door ---
    if (ear.kick and busy > 0.25) or s.drop:
        st["waves"] = st["waves"][-2:] + [[-1.4, side]]
        st["blow"] = 1.0
    st["blow"] *= np.exp(-beats / 0.6)
    for wave in st["waves"]:
        was = wave[0]
        wave[0] += beats * 3.2
        place = mid[:, 0] * wave[1] - 0.15 * mid[:, 1]
        passed = (place > was) & (place <= wave[0])
        opened[passed] = 0.95
        warm[passed] = 1.0
    st["waves"] = [w for w in st["waves"] if w[0] < 1.5]
    # the snare opens the far half, all at once
    if ear.snap and busy > 0.25:
        far = mid[:, 0] * side > -0.1
        opened[far] = 0.95
        glow[far] = 1.0

    # --- the leaves ---
    pair, leaf = st["pair"], st["leaf"]
    wide = opened[pair]
    shape = np.clip((wide * 0.86 - leaf) * 9, 0, 1) * (leaf > 0.14) * st["depth"]
    dim = (0.34 + 0.25 * ear.rumble * busy) * alive
    tone = c["deep"] + (c["sage"] - c["deep"]) * np.clip(wide * 1.3 - 0.2, 0, 1)[:, None]
    rgb += tone * (shape * (dim + 0.6 * glow[pair] * busy * alive))[:, None]
    rgb += (shape * warm[pair] * float((0.30 + 0.45 * s.storm) * alive))[:, None] * (c["touch"] + (c["noon"] - c["touch"]) * float(s.storm))

    # --- the door: a crack while the beat plays, thrown wide by the drop ---
    half = 0.03 + 0.03 * busy + 0.13 * s.storm + (0.03 + 0.09 * s.storm) * st["blow"] * busy
    st["door"] += (half * busy - st["door"]) * (1 - np.exp(-beats / (0.12 if half * busy > st["door"] else 0.8)))
    st["swing"] += beats / 8
    if st["door"] > 0.012:
        aim = -0.22 + 0.30 * np.sin(2 * np.pi * st["swing"]) - 0.12 * h.level
        sun = wedge(at, side, aim, st["door"])
        if two:
            sun = np.abs(sun - wedge(at, -side, aim * -1 - 0.45, st["door"] * 0.8))   # dark where they cross
        shadow = 1 - 0.85 * shape * (leaf < 0.6)      # the shut leaves stand out black against it
        sun = sun * shadow * np.maximum(st["depth"] - 0.1, 0) * 1.1 * alive
        rgb *= (1 - 0.8 * np.clip(sun, 0, 1))[:, None]
        rgb += (sun * (0.50 + 0.45 * s.storm + 0.10 * st["blow"]))[:, None] * c["noon"]
        rgb += (sun * st["blow"] ** 3 * 0.35 * s.storm)[:, None] * c["white"]
    rgb *= s.light

    # --- the bass brushes a twig, and it flinches ---
    if h.note:
        st["touch"] += 1
        step = (0, 2, 1, 3)[st["touch"] % 4]
        st["at_twig"] = st["twigs"][step % len(st["twigs"])]
        st["lit"] = 1.0
        span = slice(st["at_twig"] * PAIRS, (st["at_twig"] + 1) * PAIRS)
        opened[span] = 1.0
    st["lit"] *= np.exp(-beats / (0.8 if h.on else 0.3))
    if st["lit"] > 0.02:
        on = at.edge == st["at_twig"]
        # It shuts from the middle of the twig out to its ends
        far = np.abs(mid[pair[on]]).min(axis=1)
        shut = np.clip((far - 1.1 + 1.6 * st["lit"]) * 5, 0, 1)
        body = np.clip((0.25 + 0.65 * h.level - leaf[on]) * 9, 0, 1) * shut
        rgb[on] *= 0.3
        rgb[on] += (body * (0.4 + 0.8 * st["lit"]) * alive * s.hero_light)[:, None] * c["touch"]
