"""A white carnation standing in dyed water. The front left post is the cut stem, pale green, with a pool
of poison violet at its foot, and the flower is a clean ruffle at the top corner. On each knock the dye
jumps one hard notch higher up the inside and a ripple runs out over the water, then the petals turn,
tips first. In the chorus the stem tears itself out of the glass and thrashes round the front from edge
to edge, trying to shake it out: drops fall off it and splash below, and every corner it brushes is
marked for good. In the next chorus it's split down the middle, two halves running opposite ways.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tainted Love", "artist": "Soft Cell", "bpm": 144.66, "seconds": 153}
SWATCHES = {"stem": "#58d23c", "petal": "#fff0dc", "dye": "#7a10ff", "tip": "#d020ff"}

NOTCHES = 26
LOOP = (1, 3, 7, 5)  # the front square, from the foot of the stem
DROPS = 20


def _clear(s):
    s.update(low=0.0, mid=0.0, torn=False, times=0, since=99.0, rest=99.0, heard=0.0, dye=0, stain=0.0,
             level=0.0, knock=9.0, ripples=[], run=0.0, out=0.0, sway=0.0, next=0)
    s["marks"][:] = 0.0
    s["drops"][:] = (0.0, 0.0, 99.0, 0.0)


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    s = {"score": Score(fade=False), "hero": Hero("voice"), "marks": np.zeros(8), "drops": np.zeros((DROPS, 4))}
    foot = cube.route(1, 3)
    s["stem"] = foot
    # The dye climbs the strips on the inside of the post first
    s["inner"] = ((x[foot[0]] > -0.85) | (z[foot[0]] < 0.85)).astype(np.float32)
    s["pool"] = cube.route(1, 5)
    s["side"] = cube.route(1, 0)
    # The flower: three arms out of the top corner, its edge cut into petals
    away = np.sqrt((x + 1) ** 2 + (y - 1) ** 2 + (z - 1) ** 2) / 2
    s["bloom"] = np.flatnonzero(away < 0.62)
    p = s["bloom"]
    turn = np.arctan2(y[p] - 0.86, x[p] + 0.86)
    s["reach"] = away[p] * (1 + 0.16 * np.sin(5 * turn + 9 * z[p]))
    s["vein"] = np.abs(np.sin(26 * away[p] + 3 * turn)) > 0.45
    s["loop"] = [cube.route(LOOP[i], LOOP[(i + 1) % 4]) for i in range(4)]
    s["back"] = [cube.route(LOOP[i] ^ 1, LOOP[(i + 1) % 4] ^ 1) for i in range(4)]
    s["floor"], s["posts"] = cube.route(1, 5), (cube.route(1, 3), cube.route(5, 7))
    _clear(s)
    return s


def _ears(s, f):
    """How far the middle stands over the bass. It doubles when the chorus chords come in."""
    if f.audio.wave is None or len(f.audio.wave) < 64 or f.energy < 0.05:
        return 0.0
    mono = np.asarray(f.audio.wave).mean(axis=1)
    spec = np.square(np.abs(np.fft.rfft(mono * np.hanning(len(mono)))))
    k = 1 - np.exp(-f.dt / min(1.2, 0.2 + 0.1 * s["heard"]))
    s["low"] += (np.sqrt(spec[1:8].sum()) - s["low"]) * k
    s["mid"] += (np.sqrt(spec[10:53].sum()) - s["mid"]) * k
    return float(s["mid"] / (s["low"] + 1e-4))


def _add(rgb, leg, a, b, tone, much=1.0, soft=0.012):
    """Light a hard piece of an edge, from a to b."""
    idx, along = leg
    i, j = np.searchsorted(along, (a - soft, b + soft))
    if j > i:
        q = along[i:j]
        rgb[idx[i:j]] += tone * (np.clip(np.minimum(q - a, b - q) / soft + 1, 0, 1) * much)[:, None]


def _shake(s, place, seed):
    """Throw a drop off the stem at this place on the front loop."""
    leg, along = int(place) % 4, place % 1.0
    across, up = ((0.05, along), (along, 0.95), (0.95, 1 - along), (1 - along, 0.05))[leg]
    s["drops"][s["next"] % DROPS] = (across, up, 0.0, seed)
    s["next"] += 1


def _tear(rgb, s, f, head, way, tone, knock, alive):
    """The stem on the run: a flower at the head, bare stem behind it, dye beating inside."""
    c, long = f.colour, 1.55
    for leg in range(int(np.floor(head - long)), int(np.floor(head)) + 1):
        which = leg % 4 if way > 0 else 3 - leg % 4
        for legs, much in ((s["loop"], 1.0), (s["back"], 0.30)):
            idx, along = legs[which]
            behind = head - (leg + (along if way > 0 else 1 - along))
            on = (behind > 0) & (behind < long)
            if not on.any():
                continue
            idx, q = idx[on], behind[on]
            flower = q < 0.26
            frill = np.where(np.sin(75 * q + 9 * s["sway"]) > -0.2, 1.0, 0.12) * flower
            ink = (np.sin(2 * np.pi * (2.2 * q + s["sway"])) > 0.25) & ~flower
            thin = np.clip((long - q) * 4, 0, 1)
            rgb[idx] += (c["petal"] * (frill * (q < 0.10))[:, None] + c["tip"] * (frill * (q >= 0.10))[:, None]
                         + tone * ((~flower & ~ink) * 0.85 * thin)[:, None]
                         + c["dye"] * (ink * (0.95 + 0.4 * knock) * thin)[:, None]) * (much * alive)


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    voice = s["hero"]
    score = s["score"].follow(f, voice)
    ear = score.ear
    if f.discontinuity:
        _clear(s)
    beats = dt / (score.span if 0.3 < score.span < 0.56 else 60 / 144.66)
    alive = 0.15 + 0.85 * min(1.0, 3 * f.energy)
    over = _ears(s, f)
    for name in ("since", "rest", "heard", "knock"):
        s[name] = min(999.0, s[name] + beats)
    s["sway"] = (s["sway"] + beats / 2) % 1000

    # --- where we are: standing in the glass, or torn out of it
    if not s["torn"]:
        if over > (2.05 if s["rest"] < 80 and s["times"] else 1.85) and s["heard"] > 16 and (ear.beat or ear.kick):
            s.update(torn=True, since=0.0, run=0.0)
            s["times"] += 1
            for i in range(6):
                _shake(s, 0.15 * i, i)
    elif s["since"] > 24 and over < 1.62:
        s.update(torn=False, rest=0.0, dye=4, stain=0.35)  # back in the glass, but never white again
    s["out"] += (s["torn"] - s["out"]) * (1 - np.exp(-beats / (0.10 if s["torn"] else 1.0)))
    out, glass = s["out"], 1 - s["out"]

    # --- the knocks
    if ear.snap and f.energy > 0.05:
        s["knock"] = 0.0
        s["ripples"] = s["ripples"][-4:] + [0.0]
        if not s["torn"]:
            if s["dye"] < NOTCHES:
                s["dye"] += 1
            else:
                s["stain"] = min(1.0, s["stain"] + 0.04)
        else:
            for i in range(2):
                _shake(s, s["run"] - 0.25 - 0.4 * i, s["next"])
    knock = float(np.exp(-s["knock"] / 0.45))
    s["level"] += (s["dye"] / NOTCHES - s["level"]) * (1 - np.exp(-beats / 0.06))

    # --- the water, and what the knocks do to it
    pool = 0.30 + 0.10 * ear.thump
    _add(rgb, s["pool"], 0.15, pool, c["dye"], 0.75 * alive)
    _add(rgb, s["side"], 0.15, pool * 0.8, c["dye"], 0.4 * alive)
    s["ripples"] = [r + beats for r in s["ripples"] if r < 2.4]
    for r in s["ripples"]:
        front = pool + 0.36 * r  # out over the water
        _add(rgb, s["pool"], front, front + 0.055, c["tip"], alive * (1 - r / 2.6))
        if front > 0.94:  # it climbs a little up the far side
            _add(rgb, s["posts"][1], front - 0.94, front - 0.88, c["tip"], alive * (1 - r / 2.6))

    # --- the stem in the glass
    if glass > 0.02:
        idx, along = s["stem"]
        step = np.floor(along * NOTCHES * 1.08) / NOTCHES
        full = step < s["level"] - 0.001
        late = step < s["level"] - 0.18
        inked = np.where(s["inner"] > 0, full, late)
        rgb[idx] += c["stem"] * ((~inked) * 0.42 * glass * alive)[:, None]
        rgb[idx] += c["dye"] * (inked * (0.75 + 0.25 * knock) * glass * alive)[:, None]
        top = max(0.0, s["level"] / 1.08)
        _add(rgb, s["stem"], top - 0.07, top, c["tip"], (0.35 + 1.0 * knock) * glass * alive)
        # The flower opens with the voice. Dye takes the tips first and then the veins
        p, reach = s["bloom"], s["reach"]
        size = 0.27 + 0.22 * voice.shine * voice.level + 0.03 * ear.thump
        petal = np.clip((size - reach) / 0.012, 0, 1) * np.where(reach > size - 0.05, 1.0, 0.62)
        tip = reach > size - 0.05 - 0.10 * s["stain"]
        dyed = (tip & (s["stain"] > 0.02)) | (s["vein"] & (reach > size * (1.05 - 1.1 * s["stain"])))
        petal = (petal * glass * alive)[:, None]
        rgb[p] = rgb[p] * (1 - petal) + np.where(dyed[:, None], c["tip"], c["petal"]) * petal

    # --- torn out: a lurch every beat, an edge every two
    if out > 0.02:
        before = s["run"]
        beat = s["since"] % 1.0
        goal = 0.9 + 0.5 * (np.floor(s["since"]) + min(1.0, beat / 0.55) ** 0.6)
        s["run"] = max(before, goal)
        if int(s["run"]) != int(before):  # a corner brushed
            s["marks"][LOOP[int(s["run"]) % 4]] = 1.0
            _shake(s, s["run"], s["next"])
        _tear(rgb, s, f, s["run"], 1, c["stem"], knock, out * alive)
        if s["times"] > 1:  # split down the middle, the other half goes the other way
            _tear(rgb, s, f, s["run"] + 0.5, -1, c["petal"], knock, out * alive)

    # The marks stay
    for k in LOOP:
        if s["marks"][k] > 0:
            idx = f.cube.corner[k]
            here = rgb[idx].max(axis=1, keepdims=True)
            rgb[idx] += c["dye"] * (0.55 * s["marks"][k] * alive * np.clip(1 - 2 * here, 0, 1))

    # --- drops: down the posts, or through the air on to the bottom edge, where they splash
    d = s["drops"]
    d[:, 2] += beats
    for across, up, age, seed in d[d[:, 2] < 7]:
        fall = up - 0.28 * age - 0.42 * age * age
        if fall > 0.06:
            post = 0 if across < 0.12 else 1 if across > 0.88 else None
            if post is not None:
                _add(rgb, s["posts"][post], fall - 0.05, fall + 0.02, c["tip"], 1.1 * alive)
            continue
        land = (np.sqrt(0.0784 + 1.68 * max(up - 0.06, 0)) - 0.28) / 0.84
        wet = max(0.0, age - land)
        wide = 0.025 + 0.05 * (1 - np.exp(-wet / 0.35))
        _add(rgb, s["floor"], across - wide, across + wide, c["tip"] if wet < 0.4 else c["dye"],
             alive * 0.9 * np.clip(1 - wet / 5, 0, 1))
