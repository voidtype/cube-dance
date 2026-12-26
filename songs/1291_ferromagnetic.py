"""Magnetic domains in a lump of iron. The frame is split into patches, each filled with its own slanted strokes,
cobalt leaning one way and rust the other. A field leans on them: patches flip with a crackle of white, and the
snare lights the borders between them. In a breakdown they turn blue one by one until a single rust patch at the
front holds out. At the drop it turns too: a ring runs out from it, every stroke snaps parallel, and the frame is
one magnet whose two poles swap on each kick. Then the magnet stands up, falls back into a war of patches, and
turns by quarters.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ferromagnetic", "artist": "Current Value", "bpm": 174, "seconds": 290}
SWATCHES = {"cobalt": "#1238ff", "rust": "#ff3a06", "spark": "#eaf2ff"}
PATCHES = 26


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    p = np.stack((x, y, z), 1)
    # Seeds as far from each other as they'll go, the first one in the front's top left corner
    seeds = [np.array([-0.9, 0.9, 0.95], np.float32)]
    some = p[rng.choice(cube.n, 1500, replace=False)]
    gap = np.full(len(some), 9.0)
    for _ in range(PATCHES - 1):
        gap = np.minimum(gap, np.linalg.norm(some - seeds[-1], axis=1) * np.where(some[:, 2] > 0.7, 1.35, 1.0))
        seeds.append(some[int((gap * (0.75 + 0.25 * rng.random(len(some)))).argmax())])
    seeds = np.array(seeds)
    far = np.linalg.norm(p[:, None] - seeds[None], axis=2)
    order = np.sort(far, axis=1)
    patch = far.argmin(axis=1)
    a = x + z
    shift = rng.random(PATCHES).astype(np.float32)[patch]
    return {"hero": Hero("bass", 45, 260), "score": Score(), "seeds": seeds, "patch": patch, "x": x, "y": y, "a": a,
            "rise": (a + y) * 2.6 + shift, "fall": (a - y) * 2.6 + shift, "border": np.flatnonzero(order[:, 1] - order[:, 0] < 0.055),
            "grain": at.grain, "far": far[:, 0].astype(np.float32),
            "weight": np.where(z > 0.7, 1.0, 0.42).astype(np.float32),
            "sign": np.where(rng.random(PATCHES) < 0.5, 1.0, -1.0), "flip": np.full(PATCHES, 9.0),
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
        st.update(aligned=False, ring=9.0, fast=0.0, slow=0.0, clock=0.0)
        st["flip"][:] = 9.0
    for name in ("clock", "acted", "ring", "kick", "snap"):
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
    bigger = st["fast"] > 1.35 * st["slow"] and st["fast"] > 0.75 * st["most"] and st["clock"] > 24
    if s.drop or bigger and ear.beat and st["acted"] > 16 and not calm:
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
    elif ear.kick and st["kick"] > 0.45:
        st["kick"], st["jolt"] = 0.0, 1.0
        st["pole"] = -st["pole"]
        st["turn"] += 1
        st["field"] += 0.9
        # The field leans in from a new side and takes the patches nearest to it
        lean = np.array([np.cos(st["field"]), np.sin(st["field"]), 0.5])
        turn_over(st, np.argsort(-(seeds @ lean) + 0.5 * rng.random(PATCHES))[:9])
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
    duty = 0.17 + 0.13 * h.level * s.drive + 0.08 * jolt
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
        white = ((np.abs(done - grain) < 0.10) & (done < 1.1)).astype(np.float32) * 0.9
        if crack > 0.03:
            white[st["border"]] = np.maximum(white[st["border"]], crack)

    # --- one magnet -----------------------------------------------------------------------
    if ringed >= 0:
        kind = st["act"] % 4
        # which way the poles lie: across, upright, or a quarter further every other kick
        angle = 0.0 if kind == 0 else np.pi / 2 if kind == 1 else (st["turn"] // 2) * np.pi / 4
        ca, sa = float(np.cos(angle)), float(np.sin(angle))
        reach = st["x"] * ca + st["y"] * sa
        stripes = (st["a"] * float(np.cos(angle + 0.8)) + st["y"] * float(np.sin(angle + 0.8))) * 1.7
        # a kick knocks every stroke along by half a step
        stripes = stripes + st["pole"] * st["drift"] + 0.5 * (st["turn"] % 2) * (1 - jolt)
        strong = np.clip(0.45 + 0.75 * np.abs(reach), 0, 1)
        body = (stripes % 1.0 < duty + 0.08 + (0.06 + 0.20 * jolt) * (np.abs(reach) > 0.7)) * (np.abs(reach) > 0.10) * strong * (0.75 + 0.25 * jolt)
        side = reach * st["pole"] > 0
        # The snare throws filings out from the middle line to the poles
        flung = np.abs(np.abs(reach) - 1.5 * st["snap"]) < 0.06
        spark = flung * (crack if crack > 0.03 else 0.0)
        if whole:
            glow, blue, white = body, side, spark
        else:
            inside = st["far"] < ringed
            glow, blue = np.where(inside, body, glow * 0.4), np.where(inside, side, blue)
            white = np.where(inside, spark, white * 0.3)
            white = np.maximum(white, np.abs(st["far"] - ringed) < 0.13)

    glow = glow * (st["weight"] * (alive * float(s.light)))
    white = white * (st["weight"] * (alive * float(s.light)))
    tint = np.where(blue[:, None], c["cobalt"], c["rust"])
    rgb += tint * (glow * (1 - white))[:, None] + c["spark"] * white[:, None]
    if calm and s.hero_light > s.light:  # the hold-out is the last thing to go
        mine = np.flatnonzero(patch == 0)
        on = mine[(st["fall"][mine] - st["drift"]) % 1.0 < 0.3]
        rgb[on] = np.maximum(rgb[on], c["rust"] * (s.hero_light * alive))
