"""One thread of scent and a hundred fools. A pale silk moth sits on the top right corner at the front, her wings
lying along the three edges that meet there, and rose scent drifts from her round the frame, wider when he sings.
Low in the opposite corner a feathered comb of cream light quivers, tastes it and sets off, a step on every bass
note and now and then one back, and more combs follow from every side. In the chorus every male in the county
arrives: brown wings with rose eyes flutter open on all the corners, and she closes hers. The last time she doesn't."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Love Is The Drug", "artist": "Roxy Music", "bpm": 124.68, "seconds": 251}
SWATCHES = {"silk": "#e9f2d8", "cream": "#ffd9a0", "brown": "#a8480f", "rose": "#ff2f78", "dusk": "#5a1240"}
WAYS = ((1, 3, 7), (1, 5, 7), (0, 4, 5, 7), (2, 3, 7), (4, 6, 7), (0, 1, 3, 7), (2, 6, 7), (0, 1, 5, 7))


def setup(cube):
    at = Place(cube)
    ways = []
    for way in WAYS:
        far = np.full(cube.n, 99.0, np.float32)
        for i in reversed(range(len(way) - 1)):
            idx, part = cube.route(way[i], way[i + 1])
            far[idx] = i + part
        idx = np.flatnonzero(far < 90)
        ways.append((idx, far[idx]))
    front = np.where(at.z > 0.72, 1.0, 0.55).astype(np.float32)
    return {"hero": Hero("voice", 250, 1300), "bass": Hero("bass", 50, 240), "score": Score(),
            "ways": ways, "long": np.array([len(w) - 1.0 for w in WAYS]),
            "far": ((3 - at.x - at.y - at.z) / 2).astype(np.float32),  # from her, along the frame, in edges
            "near": at.near, "arm": np.clip(at.arm, 0, 1.2).astype(np.float32), "front": front,
            "ahead": np.asarray(cube.corner_xyz)[:, 2] > 0,
            "pos": np.array([0.12, 0.3, 0.0, 0.2, 0.1, 0.0, 0.3, 0.2]), "goal": np.array([0.12, 0.3, 0.0, 0.2, 0.1, 0.0, 0.3, 0.2]),
            "steps": 0, "drift": 0.0, "clock": 0.0, "wide": 0.0, "wing": np.full(8, 0.05), "came": 0.0,
            "beat": 0.0, "snare": 0.0, "party": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, bass = st["hero"], st["bass"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    bass.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["pos"][:] = st["goal"][:] = (0.12, 0.3, 0.0, 0.2, 0.1, 0.0, 0.3, 0.2)
        st.update(steps=0, party=0.0, came=0.0)
        st["wing"][:] = 0.05
    alive = min(1.0, 5 * f.energy)
    fall = lambda n: float(np.exp(-beats / n))
    st["clock"] += beats
    chorus = s.drops > 0 and (s.since < 28 or s.storm > 0.7)
    st["party"] += (chorus - st["party"]) * (1 - fall(0.1 if chorus else 2.5))
    party = st["party"]
    st["beat"] = 1.0 if ear.beat or ear.kick else st["beat"] * fall(0.40)
    st["snare"] = 1.0 if ear.snap else st["snare"] * fall(0.35)
    st["came"] *= fall(0.8)
    st["wide"] += (h.level - st["wide"]) * (1 - fall(0.25))
    # hold the breath just before he arrives
    hush = 0.35 + 0.65 * float(np.clip((s.togo - 1) / 5, 0, 1)) if s.togo < 8 and not chorus else 1.0
    front = st["front"] * alive

    # Scent: long rose drifts sliding away from her, bending as the air does
    st["drift"] += beats * (0.16 + 0.14 * party)
    far = st["far"]
    air = (far * 0.9 - st["drift"] + 0.10 * np.sin(0.8 * st["clock"] + 2.6 * far)) % 1.0
    width = (0.15 + 0.22 * st["wide"]) * (1 - 0.5 * party)
    scent = (air < width) * (1 - 0.18 * far)
    edge = (np.abs(air - width) < 0.025) * 1.0
    rgb += c["rose"] * (scent * front * (0.30 + 0.45 * st["wide"]))[:, None]
    rgb += c["dusk"] * ((air > width) * (air < width + 0.22) * front * 0.45 * (1 - party))[:, None]
    rgb += c["silk"] * (edge * front * 0.35 * (0.4 + st["wide"]))[:, None]

    # The males: feathered combs, one step on each bass note
    crowd = 8 if chorus or s.drops else min(8, 1 + s.opened // 24)
    if bass.note or ear.kick and bass.since > 0.3:
        st["steps"] += 1
        n = st["steps"]
        back = (n + 3 * np.arange(8)) % 5 == 4  # lost it for a moment
        st["goal"] += np.where(back, -0.14, 0.24 + 0.08 * party) * (np.arange(8) < crowd)
        there = st["goal"] > st["long"] - 0.15
        if there.any():
            st["came"] = 1.0
            st["goal"][there] = st["pos"][there] = 0.05
        st["goal"] = np.maximum(st["goal"], 0.0)
    st["pos"] += (st["goal"] - st["pos"]) * (1 - fall(0.12))
    size = 0.26 + 0.12 * st["snare"] + 0.02 * np.sin(9 * st["clock"])
    comb = np.zeros(len(far), np.float32)
    shade = np.zeros(len(far), np.float32)
    # in the chorus most have landed, so only two are still on their way
    for m in range(2 if party > 0.5 else crowd):
        idx, way = st["ways"][m]
        q = way - st["pos"][m]
        body = np.abs(q) < size
        teeth = (q * 13) % 1.0 < 0.55
        comb[idx] = np.maximum(comb[idx], body * teeth * (1.0 if m < 2 else 0.8))
        shade[idx] = np.maximum(shade[idx], (q < -size) & (q > -size - 0.35))
    dim = 1 - 0.45 * party
    rgb *= (1 - 0.8 * comb)[:, None]
    rgb += c["brown"] * (shade * front * 0.45 * dim)[:, None]
    rgb += c["cream"] * (comb * front * 0.85 * dim)[:, None]

    # Wings along the edges from each corner. Hers is corner 7.
    goal = np.zeros(8)
    if party > 0.05:
        flap = np.where(np.arange(8) % 3 == ear.beats % 3, 0.35, 1.0)
        goal[:] = party * (0.30 + 0.62 * st["beat"] * flap) * np.where(st["ahead"], 1.0, 0.7)
    elif s.drops:  # some stay behind and wait
        goal[[1, 3]] = 0.16 + 0.28 * st["beat"] * np.array([ear.beats % 2, 1 - ear.beats % 2])
    last = s.drops > 1
    still = 0.22 + 0.05 * np.sin(0.4 * st["clock"])
    hers = still + (0.30 * st["beat"] * ear.drive if s.opened > 16 else 0) + 0.2 * st["came"]
    if chorus and not last:
        hers = max(0.10, 0.75 - 0.028 * s.since)
    elif chorus:
        hers = 0.80 + 0.25 * st["beat"]
    goal[7] = hers
    st["wing"] += (goal - st["wing"]) * (1 - np.exp(-beats / np.where(goal > st["wing"], 0.07, 0.28)))
    near = st["near"]
    span = st["wing"][near]
    u = st["arm"] / np.maximum(span, 1e-3)
    on = (u < 1) & (span > 0.07)
    she = near == 7
    rgb *= (1 - 0.92 * on)[:, None]
    margin, eye, pupil = on & (u > 0.80), on & (u > 0.42) & (u < 0.66), on & (u > 0.50) & (u < 0.58)
    cloth = on & ~margin & ~eye
    rgb += c["brown"] * (cloth * ~she * front * (0.55 + 0.45 * st["beat"]))[:, None]
    rgb += c["cream"] * ((margin | pupil) * ~she * front * (0.6 + 0.4 * st["snare"]))[:, None]
    rgb += c["rose"] * ((eye & ~pupil) * front * 0.95)[:, None]
    rgb += c["silk"] * ((cloth * 0.42 + (margin | pupil) * 1.0) * she * alive * (0.8 + 0.2 * st["snare"]))[:, None]
    rgb *= s.light * hush
