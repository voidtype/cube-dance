"""Magnetic domains in a lump of iron. The front is split into a few big patches with dark walls between them, each
filled with its own long slanted strokes, cobalt leaning one way and rust the other. A field leans on them and patches
flip, a white edge wiping across each one, while the snare lights the walls. In a breakdown they turn blue one by one
until a single rust patch at the front holds out. At the drop the iron is one magnet at once: the left side solid
cobalt, the right side solid rust, with a white bar thrown across, and the poles swap on the kicks. The next time the
weight lands the magnet stands on end, top against bottom, and the time after that it turns by quarters.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ferromagnetic", "artist": "Current Value", "bpm": 174, "seconds": 290}
SWATCHES = {"cobalt": "#1238ff", "rust": "#ff3a06", "spark": "#eaf2ff"}
PINS = (22.12, 88.32, 198.62)  # where the weight lands, in the song's own seconds, for a deck that says where it is
SEEDS = ((-0.95, 0.9, 1), (0.9, 0.95, 1), (0.95, -0.75, 1), (-0.35, -1, 1), (-1, 0.3, -0.6), (1, 0.2, -0.6))
PATCHES = len(SEEDS)


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    p = np.stack((x, y, z), 1)
    seeds = np.array(SEEDS, np.float32)  # the first one, front top left, is the one that holds out
    far = np.linalg.norm(p[:, None] - seeds[None], axis=2)
    order = np.sort(far, axis=1)
    patch = far.argmin(axis=1)
    near = far[np.arange(cube.n), patch]
    sweep = near / np.array([near[patch == i].max() for i in range(PATCHES)])[patch]  # how a flip wipes across it
    a = x + z
    shift = rng.random(PATCHES).astype(np.float32)[patch]
    return {"hero": Hero("bass", 45, 260), "score": Score(), "seeds": seeds, "patch": patch, "x": x, "y": y, "a": a,
            "rise": (a + y) * 0.85 + shift, "fall": (a - y) * 0.85 + shift, "border": np.flatnonzero(order[:, 1] - order[:, 0] < 0.16),
            "grain": sweep.astype(np.float32), "since": 99.0, "was": None, "count": 0, "z": z, "far": far[:, 0].astype(np.float32),
            "weight": np.where(z > 0.7, 1.0, np.where(z > -0.7, 0.5, 0.0)).astype(np.float32),
            "sign": np.array([-1.0, 1.0, -1.0, 1.0, 1.0, -1.0]), "flip": np.full(PATCHES, 9.0),
            "level": np.ones(PATCHES), "aligned": False, "ring": 9.0, "act": 0, "acted": 0.0, "pole": 1.0, "turn": 0,
            "kick": 9.0, "snap": 9.0, "jolt": 0.0, "crack": 0.0, "drift": 0.0, "clock": 0.0,
            "fast": 0.0, "slow": 0.0, "most": 1e-3, "field": 0.0}


def turn_over(st, which):
    which = np.atleast_1d(which)
    st["sign"][which] *= -1
    st["flip"][which] = 0.0


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(aligned=False, ring=9.0, fast=0.0, slow=0.0, clock=0.0, since=99.0, was=None)
        st["flip"][:] = 9.0
    for name in ("clock", "acted", "ring", "kick", "snap", "since"):
        st[name] += beats
    st["flip"] += beats
    st["jolt"] *= np.exp(-beats / 0.45)
    st["crack"] *= np.exp(-beats / 0.40)
    st["drift"] += beats * (0.10 + 0.55 * h.level * s.drive)
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.3 * f.energy
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-beats / 1.5))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-beats / 14))
    st["most"] = max(st["most"] * np.exp(-beats / 2000), st["fast"])
    calm = s.drive < 0.45
    signs, seeds = st["sign"], st["seeds"]

    # --- when the iron becomes a magnet ----------------------------------------------
    here = getattr(f.track, "elapsed", None) if f.track else None
    was, st["was"] = st["was"], here
    togo = 99.0
    if here is not None:
        togo = min([q - here for q in PINS if q > here], default=99.0) / s.span
        drop = was is not None and any(was < q <= here < was + 0.5 for q in PINS)
    else:
        drop = s.drop
    if drop:
        st["count"] = st["count"] + 1 if here is None else sum(q <= here for q in PINS)
        st["act"], st["acted"], st["since"] = (0, 1, 3)[(st["count"] - 1) % 3], 0.0, 0.0
        st["aligned"], st["ring"], st["pole"], st["turn"] = True, 99.0, -1.0, 2
        st["kick"], st["jolt"] = 0.0, 1.0
        calm = False
    fresh = st["since"] < 8
    calm = calm and not fresh
    bigger = st["fast"] > 1.35 * st["slow"] and st["fast"] > 0.75 * st["most"] and st["clock"] > 24
    if bigger and ear.beat and st["acted"] > 16 and not calm:
        st["act"] = 0 if not st["aligned"] else st["act"] + 1
        st["acted"] = 0.0
        st["aligned"], st["ring"] = True, 0.0
        turn_over(st, 0)
    elif calm:
        if st["aligned"] and s.calm > 2:
            st["aligned"] = False
            st["ring"] = 9.0
    elif st["acted"] > 32 and ear.beat and (s.drops or st["aligned"] or st["clock"] > 200):
        st["acted"] = 0.0
        st["act"] += 1
        was, st["aligned"] = st["aligned"], st["act"] % 4 != 2
        if st["aligned"] and not was:
            st["ring"] = 0.0

    # --- what the drums do -------------------------------------------------------------
    if calm:
        step = 1.0 if s.togo < 17 else 2.0
        if st["kick"] > step and alive > 0.1:
            st["kick"] = 0.0
            left = np.flatnonzero(signs[1:] < 0) + 1
            if len(left):
                turn_over(st, rng.choice(left))
            if signs[0] > 0:
                turn_over(st, 0)  # the one that won't
            else:
                st["jolt"] = 0.6
    elif ear.kick and st["kick"] > (0.9 if fresh else 0.45):
        st["kick"], st["jolt"] = 0.0, 1.0
        st["pole"] = -st["pole"]
        st["turn"] += 1
        st["field"] += 0.9
        # The field leans in from a new side and takes the patches nearest to it
        lean = np.array([np.cos(st["field"]), np.sin(st["field"]), 0.5])
        turn_over(st, np.argsort(-(seeds @ lean) + 0.5 * rng.random(PATCHES))[:2])
    if ear.snap and st["snap"] > 0.85 and not calm:
        st["snap"], st["crack"] = 0.0, 1.0
    jolt, crack = st["jolt"], st["crack"]

    # --- the patches --------------------------------------------------------------------
    patch, grain = st["patch"], st["grain"]
    ringed = st["ring"] * 0.9 if st["aligned"] else -1.0
    whole = ringed > 3.2
    glow = np.zeros(f.cube.n, np.float32)
    blue = np.zeros(f.cube.n, bool)
    white = np.zeros(f.cube.n, np.float32)
    duty = 0.42 + 0.14 * h.level * s.drive + 0.08 * jolt
    if not whole:
        done = (st["flip"] / 0.55)[patch]
        now = signs[patch] > 0
        blue = np.where(grain < done, now, ~now)
        phase = np.where(blue, st["rise"] + st["drift"], st["fall"] - st["drift"])
        stroke = phase % 1.0 < duty
        # In a breakdown the blue ones go cold and dim, the hold-out burns
        lit = np.full(PATCHES, 0.45 + 0.35 * jolt)
        if calm:
            lit = np.where(signs > 0, 0.22 + 0.5 * np.exp(-st["flip"] / 1.5), 0.6)
            lit[0] = 0.75 + 0.25 * jolt
        glow = stroke * lit[patch].astype(np.float32)
        glow[st["border"]] = 0.0  # the walls are dark
        white = ((np.abs(done - grain) < 0.12) & (done < 1.1)).astype(np.float32) * 0.9
        if crack > 0.03:
            white[st["border"]] = np.maximum(white[st["border"]], crack)

    # --- one magnet -----------------------------------------------------------------------
    if ringed >= 0:
        kind = st["act"] % 4
        # which way the poles lie: across, upright, or a quarter further every other kick
        angle = 0.0 if kind == 0 else np.pi / 2 if kind == 1 else (st["turn"] // 2) * np.pi / 4
        ca, sa = float(np.cos(angle)), float(np.sin(angle))
        reach = st["x"] * ca + st["y"] * sa
        stripes = (st["a"] * float(np.cos(angle + 0.8)) + st["y"] * float(np.sin(angle + 0.8))) * 1.2
        # a kick knocks every stroke along by half a step
        stripes = stripes + st["pole"] * st["drift"] + 0.5 * (st["turn"] % 2) * (1 - jolt)
        strong = np.clip(0.45 + 0.75 * np.abs(reach), 0, 1)
        body = (stripes % 1.0 < duty + (0.06 + 0.20 * jolt) * (np.abs(reach) > 0.7)) * (np.abs(reach) > 0.10) * strong * (0.75 + 0.25 * jolt)
        side = reach * st["pole"] > 0
        # The snare throws filings out from the middle line to the poles
        flung = np.abs(np.abs(reach) - 1.5 * st["snap"]) < 0.06
        spark = flung * (crack if crack > 0.03 else 0.0)
        if fresh:  # the first two bars: two solid halves on the front, and a white bar thrown across them
            body = np.where(st["z"] > 0.7, (np.abs(reach) > 0.10) * (0.82 + 0.18 * jolt), body * (np.abs(reach) > 0.7))
            spark = (np.abs(reach + 1.15 - 2.3 * st["since"] / 0.45) < 0.17) * 1.0 if st["since"] < 0.45 else spark
        if whole:
            glow, blue, white = body, side, spark
        else:
            inside = st["far"] < ringed
            glow, blue = np.where(inside, body, glow * 0.4), np.where(inside, side, blue)
            white = np.where(inside, spark, white * 0.3)
            white = np.maximum(white, np.abs(st["far"] - ringed) < 0.13)

    level = alive * (1.0 if fresh else 0.06 if togo < 2 else float(s.light))
    glow = glow * (st["weight"] * level)
    white = white * (st["weight"] * level)
    tint = np.where(blue[:, None], c["cobalt"], c["rust"])
    rgb += tint * (glow * (1 - white))[:, None] + c["spark"] * white[:, None]
    if calm and s.hero_light > s.light:  # the hold-out is the last thing to go
        mine = np.flatnonzero(patch == 0)
        on = mine[(st["fall"][mine] - st["drift"]) % 1.0 < 0.5]
        rgb[on] = np.maximum(rgb[on], c["rust"] * (s.hero_light * alive))
