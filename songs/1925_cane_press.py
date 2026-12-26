"""A sugar cane press. Fat lime poles with dark joints jerk down the posts a crunch at a time, two at once, into
iron rollers across the middle, and come out below as thin flat straw. Each sung note is a squeeze: the nip
glows and a squirt of pale juice runs to the floor and spreads into a puddle. The drop jams the whole lot in at
once: the rollers are forced apart, juddering, and juice sheets down. Every eight bars the press is turned on
another side, or feeds two poles each way. In a breakdown it runs down, and one pole just drips.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Crush", "artist": "Hutcher/DRIIA/Naike", "bpm": 130.0, "seconds": 180}
SWATCHES = {"lime": "#6ce600", "straw": "#ffb42e", "iron": "#4a6480", "juice": "#6dffa6", "hot": "#dcffc8"}
ROLL = 0.24  # metres of roller either side of the nip
AGAIN = 5.6  # metres from one pole to the next on the same post


def setup(cube):
    xyz, press = cube.xyz.astype(np.float32), []
    for a in range(3):
        side = [j for j in range(3) if j != a]
        o = np.abs(xyz[:, side])
        pole = np.flatnonzero(o.min(axis=1) > 0.94)
        which = (xyz[pole, side[0]] > 0) * 2 + (xyz[pole, side[1]] > 0)
        # pressed flat: only the outermost strip or two of the edge
        flat = (o[pole].max(axis=1) > 1.3) & (o[pole].min(axis=1) < 1.1)
        end = np.flatnonzero(np.abs(xyz[:, a]) > 1.24)
        spread = (1.33 - np.abs(xyz[end][:, side])).clip(0).sum(axis=1)  # from the nearest corner, along the square
        corner = (xyz[end, side[0]] > 0) * 2 + (xyz[end, side[1]] > 0)
        press.append({"pole": pole, "v": xyz[pole, a], "which": which, "flat": flat,
                      "end": end, "far": np.sign(xyz[end, a]), "spread": spread, "corner": corner})
    return {"hero": Hero("voice", 300, 900), "score": Score(), "press": press,
            "want": 0.0, "feed": 0.0, "roll": 0.0, "split": 0.0, "squirts": [], "pool": np.zeros(4), "turn": 0, "crunch": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    db = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st.update(squirts=[], split=0.0, crunch=0.0)
        st["pool"][:] = 0
    alive = min(1.0, 0.3 + 3 * f.energy)
    calm = s.drive < 0.5
    storm = s.storm > 0.42 and not calm
    # which side the press lies on: 0 down the posts, 1 along x, 2 two each way, 3 along z
    act = ((0, 1, 2, 3), (2, 3, 0, 1), (3, 0, 1, 2))[(max(1, s.drops) - 1) % 3][s.scene % 4] if storm and s.drops else 0
    p = st["press"][(1, 0, 1, 2)[act]]
    sign = np.array([1, -1, -1, 1] if act == 2 else [1, 1, 1, 1], np.float32)
    if act in (1, 3) and s.scene % 2:
        sign = -sign

    # --- the machine turns -------------------------------------------------------------
    if ear.beat and not calm:
        st["want"] += 0.62 if storm else 0.44
        st["crunch"] = 1.0
    st["crunch"] *= np.exp(-db / 0.35)
    st["want"] += db * (0.10 if calm else 0.05)
    step = (st["want"] - st["feed"]) * (1 - np.exp(-db / 0.14))
    st["feed"] += step
    st["roll"] += step * 1.0
    if s.drop:
        st["split"] = 1.0
        st["squirts"] = [[0.0, k, 1.5] for k in range(4)]
    st["split"] += ((0.30 if storm else 0.0) - st["split"]) * (1 - np.exp(-db / 3.0))
    judder = 0.0
    if storm:
        judder = (0.10 + 0.12 * st["split"]) * st["crunch"] * np.cos(np.pi * 4 * s.since)
    nip = 0.035 + 0.22 * st["split"] + judder + 0.05 * h.level
    nip = float(np.clip(nip, 0.03, 0.50))

    # --- poles: fat going in, flat coming out ----------------------------------------------
    idx, v, k = p["pole"], p["v"] * sign[p["which"]], p["which"]
    offset = np.array([0.0, 0.5, 0.5, 0.0]) if not storm else np.array([0.0, 0.05, 0.10, 0.15])
    long = 2.5 if not storm else AGAIN - 0.95
    w = (v + st["feed"] - (offset * AGAIN)[k]) % AGAIN
    there = w < long
    joint = (w % 0.43) < 0.075
    outer = nip + ROLL
    above, below = v > outer, v < -outer
    fat = there & above & ~joint
    rgb[idx[fat]] = c["lime"] * (alive * (0.68 + 0.32 * st["crunch"]) * (0.55 if calm else 1.0))
    ring = there & above & joint
    rgb[idx[ring]] = c["lime"] * (0.05 * alive)
    straw = there & below & p["flat"] & ((w % 0.215) > 0.03)
    rgb[idx[straw]] = c["straw"] * (0.85 * alive)
    # the rollers, iron with grooves, turning with the feed
    iron = (np.abs(v) >= nip) & (np.abs(v) < outer)
    groove = ((v + st["roll"]) % 0.18) < 0.08
    rgb[idx[iron]] = c["iron"] * (alive * (0.60 + 0.40 * st["crunch"]))
    rgb[idx[iron & groove]] = 0.0

    # --- juice ----------------------------------------------------------------------------
    if h.note:
        st["turn"] += 1
        # out of whichever pole is being pressed just now
        full = [q for q in range(4) if (st["feed"] - offset[q] * AGAIN) % AGAIN < long] or [0, 3]
        st["squirts"] = st["squirts"][-6:] + [[0.0, full[st["turn"] % len(full)], 0.55 + 0.3 * h.pitch]]
        if storm:
            st["squirts"].append([0.0, 3 - st["squirts"][-1][1], 0.55])
    elif storm and ear.beat and ear.beats % 4 == 1:
        st["squirts"] = st["squirts"][-6:] + [[0.0, q, 0.7] for q in range(4)]
    st["pool"] *= np.exp(-db / (3.0 if storm else 5.0))
    if st["squirts"]:
        wet = np.zeros(len(idx), bool)
        for one in st["squirts"]:
            was = one[0]
            one[0] += db
            head = -nip - 1.1 * one[0] - 0.9 * one[0] ** 2
            tail = head + one[2] * (0.35 + 0.65 * min(1.0, one[0] * 2))
            wet |= (k == one[1]) & (v > head) & (v < min(tail, -nip))
            if was < 0.72 <= one[0]:
                st["pool"][one[1]] = min(1.45, st["pool"][one[1]] + 0.65 * one[2])
        rgb[idx[wet]] = c["juice"] * (alive * s.hero_light)
        st["squirts"] = [one for one in st["squirts"] if one[0] < 1.7]
    if st["pool"].max() > 0.05:
        q = p["corner"]
        puddle = (p["far"] == -sign[q]) & (p["spread"] < st["pool"][q])
        rgb[p["end"][puddle]] = c["juice"] * (alive * 0.62)

    rgb *= s.light

    # --- the squeeze: the nip itself, brightest thing there is --------------------------------
    gap = (np.abs(v) < nip) & (there | (h.shine > 0.3))
    glow = (0.25 + 0.75 * max(h.shine, st["split"], 0.8 * st["crunch"] * storm)) * alive * s.hero_light
    rgb[idx[gap]] = (c["juice"] + (c["hot"] - c["juice"]) * h.level) * glow
    np.clip(rgb, 0, 1, out=rgb)
