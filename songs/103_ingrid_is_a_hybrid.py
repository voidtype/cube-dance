"""Ingrid: half plant, half circuit, one flower standing on a corner of the cube.

She is rooted in a bottom corner and faces the opposite top one, so the three edges at the root
are her stems, the zigzag of six round the middle is her three V-shaped petals, and the far corner
is her stamen. An invisible seam turns through her: on one side she's flesh, winding green
tendrils and magenta petals, and on the other she's a board, square gold dashes that move in ticks.

Every note solders a vein: a white-hot bead runs root to stamen along the edges, turning only at
right angles, with gold cooling behind it. The intro is a seed and one shoot that grows with every
beat. In the breakdown she shuts to violet buds while pollen wanders. At the first drop a ring of
sap climbs out of the root and the petals snap open, one a beat. At the second she's grafted: a
circuit flower grows down from the far corner and the two push against each other petal to petal.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Walkers

API = 1
SONG = {"title": "Ingrid Is A Hybrid", "artist": "Dusky", "bpm": 125, "seconds": 280}
SWATCHES = {"petal": "#ff0a78", "tip": "#ff7a9c", "leaf": "#12d84a", "solder": "#ffa310",
            "hot": "#fff0c8", "board": "#00a88c", "dusk": "#5a22ff"}
BITS = (4, 2, 1)  # the way to a neighbouring corner along x, y and z
ROOTS = (5, 0, 4, 1)  # bottom corners, across and back
ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0))


def setup(cube):
    p, corner = cube.xyz, np.asarray(cube.corner_xyz)
    far = np.stack([np.abs(p - c).sum(axis=1) for c in corner]).astype(np.float32) / 2.6
    axis = np.abs(p).argmin(axis=1)
    sign = np.where(p >= 0, 1, 0)
    # An edge is known by its direction and the corner bits of the other two
    low = (sign * np.array(BITS)).sum(axis=1) & ~np.array(BITS)[axis]
    edge = axis * 8 + low
    rest = p - np.where(sign, 1, -1) * np.abs(p).max(axis=0) * 0.94
    u = np.take_along_axis(rest, ((axis + 1) % 3)[:, None], 1)[:, 0]
    v = np.take_along_axis(rest, ((axis + 2) % 3)[:, None], 1)[:, 0]
    flowers = {}
    for root in (*ROOTS, *(7 - r for r in ROOTS)):
        near = np.stack([far[root ^ b] for b in BITS])
        veins = []
        for order in ORDERS:
            on, at = np.zeros(cube.n, bool), root
            for a in order:
                on |= edge == a * 8 + (at & ~BITS[a])
                at ^= BITS[a]
            pick = np.flatnonzero(on)
            veins.append((pick, np.clip(far[root][pick], 0, 3)))
        flowers[root] = {"d": far[root], "petal": near.argmin(axis=0), "e": near.min(axis=0), "veins": veins}
    return {"hero": Hero("lead", 350, 1100), "score": Score(), "flowers": flowers, "xyz": p.astype(np.float32),
            "wind": (np.arctan2(v, u) / (2 * np.pi) % 1).astype(np.float32), "pollen": Walkers(cube, 5),
            "clock": 0.0, "open": np.zeros(3), "graft": np.zeros(3), "turn": 0, "notes": [], "count": 0,
            "tick": 0.0,
            "grown": 0.0, "calm": 0.0, "full": 0.0, "rested": 0.0, "since": 999.0, "blooms": 0, "gap": 0.0}


def petals(rgb, w, opened, plant, c, light, board):
    """Three V-shaped petals, each opening from its own corner to ``opened`` of an edge."""
    o = opened[w["petal"]].astype(np.float32)
    e = w["e"]
    on = (w["d"] > 0.93) & (w["d"] < 2.05) & (e < o)
    rim = on & (e > o - 0.10)
    flesh = np.flatnonzero(on & plant & ~rim)
    k = (e[flesh] / np.maximum(o[flesh], 0.1))[:, None]
    rgb[flesh] += (c["petal"] * (1 - k) + c["tip"] * k) * (0.65 + 0.35 * k) * light
    pads = np.flatnonzero(on & ~plant & ~rim & ((e * 11) % 1 < 0.5))
    rgb[pads] += board * 0.75 * light
    rgb[np.flatnonzero(rim)] += c["hot"] * 0.3 * light + c["solder"] * 0.7 * light


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["notes"].clear()
        st["open"][:] = st["graft"][:] = 0
        st.update(grown=0.0, calm=0.0, full=0.0, rested=0.0, since=999.0, blooms=0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["clock"] += beats * way
    clock, alive = st["clock"], min(1.0, 3 * f.energy)
    st["gap"] += beats
    pulse = ear.beat or st["gap"] > 2  # she keeps turning where the kick drops out
    st["tick"] = 1.0 if ear.beat else st["tick"] * np.exp(-beats / 0.35)
    if pulse:
        st["turn"], st["gap"] = st["turn"] + 1, 0.0
    # This song's kick comes and goes, so she only sleeps when the weight has really left
    st["grown"] += beats * alive
    st["full"] = st["full"] + beats if ear.drive > 0.5 else 0.0
    st["calm"] = 0.0 if st["full"] > 2 else st["calm"] + beats * (ear.drive < 0.5)
    resting = st["calm"] > 8
    st["rested"] = max(st["rested"], st["calm"])
    st["since"] = min(999.0, st["since"] + beats)
    # ...and only blooms anew after a sleep, or once a whole chorus has gone by
    if s.drop and (not st["blooms"] or st["rested"] > 24 or st["since"] > 140):
        st["blooms"] += 1
        st["since"] = st["calm"] = st["rested"] = 0.0
        resting = False
    since, blooms = st["since"], st["blooms"]
    act = int((since if blooms else st["grown"]) // 32)
    root = ROOTS[(act if blooms else act // 2) % 4]
    w = st["flowers"][root]
    grafted = blooms >= 2 and not resting
    raging = blooms > 0 and not resting

    # The seam between plant and board turns about her own axis
    a = clock * 2 * np.pi / 64
    plant = st["xyz"] @ np.array([np.cos(a), 0.35 * np.sin(2 * a), np.sin(a)], np.float32) > 0

    # --- how far each petal is open -------------------------------------------
    now = np.arange(3) == st["turn"] % 3
    if resting:
        goal = 0.24 + 0.09 * np.sin(clock * np.pi / 4 + np.arange(3) * 2.1)
        goal = goal + np.clip(st["calm"] / 32 - 0.6 - np.arange(3) * 0.5, 0, 0.35)
        speed = 2.5
    elif raging:
        if since < 4:
            goal, speed = np.where(np.arange(3) < since, 0.92, 0.0), 0.10
        elif act % 2:  # two shut as one opens
            goal, speed = np.where(now, 0.9, 0.16), 0.22
        else:  # all three breathe with the kick
            goal, speed = 0.30 + 0.45 * st["tick"] + 0.15 * now, 0.12
    else:
        ready = min(act, 4) / 4
        goal, speed = ready * np.where(now, 0.25 + 0.45 * ready, 0.10), 0.2
    st["open"] += (goal * alive - st["open"]) * (1 - np.exp(-beats / speed))
    other = np.where(np.roll(now, 1), 0.7 if act % 2 else 0.55, 0.14) if grafted and since > 4 else np.zeros(3)
    st["graft"] += (other - st["graft"]) * (1 - np.exp(-beats / 0.2))

    dim = (1 - 0.45 * h.shine) * alive
    # --- stems: a winding tendril, or dashes that move in ticks ---------------
    d, wind = w["d"], st["wind"]
    if not resting:
        reach = 1.0 if blooms else min(1.0, 0.1 + st["grown"] / 40)
        shoots = 3 if blooms else min(3, 1 + act // 2)
        stem = (d < reach) & (w["petal"] < shoots)
        coil = stem & plant & ((wind + d * 2.5 - clock / 8) % 1 < 0.34)
        rgb[np.flatnonzero(coil)] += c["leaf"] * (0.55 + 0.45 * st["tick"]) * dim
        dash = stem & ~plant & ((d * 6 - np.floor(clock * 2) / 4) % 1 < 0.4)
        rgb[np.flatnonzero(dash)] += c["board"] * (0.45 + 0.55 * st["tick"]) * dim
    # The seed, or the solder joint she grows from
    rgb[np.flatnonzero(d < 0.10 + 0.07 * st["tick"])] += c["leaf"] * 0.7 * dim

    # --- petals ----------------------------------------------------------------
    if resting:
        o = st["open"][w["petal"]]
        bud = (d > 0.9) & (d < 2.05) & (w["e"] < o)
        lip = bud & (w["e"] > o - 0.07)
        rgb[np.flatnonzero(bud)] += c["dusk"] * 0.6 * alive
        rgb[np.flatnonzero(lip)] += c["petal"] * alive
        st["pollen"].move(beats / 5)
        grains = st["pollen"].light(0.24).max(axis=1)[:, None]
        rgb += grains * c["tip"] * alive
    else:
        petals(rgb, w, st["open"], plant, c, dim, c["solder"])
        if grafted:
            petals(rgb, st["flowers"][7 - root], st["graft"], ~plant if act % 2 else np.zeros_like(plant), c, dim, c["board"])
    # Stamen, at the far corner: opens on the snares
    if blooms or act > 3:
        rgb[np.flatnonzero(d > 2.97 - 0.27 * ear.crack)] += c["solder"] * 0.8 * dim

    # --- the drop: sap climbs out of the root and she stands in the dark ------
    if since < 3:
        front = 0.35 + since * 1.4
        rgb *= np.clip((front - d) * 6, 0, 1)[:, None]
        rgb[np.flatnonzero((d < front) & (d > front - 0.38))] += c["hot"] * 0.35 + c["petal"] * 0.65
    rgb *= s.light

    # --- the hero: each note solders one vein ----------------------------------
    if h.note:
        st["count"] += 1
        st["notes"].append([root, (int(h.pitch * 3) + st["count"]) % 6, 0.0])
        del st["notes"][:-4]
    for n in st["notes"]:
        n[2] += beats
    st["notes"] = [n for n in st["notes"] if n[2] < 3]
    for start, which, age in st["notes"]:
        pick, along = st["flowers"][start]["veins"][which]
        head = np.floor(age * 16) / 16 * 1.9  # current moves in ticks
        gap = head - along
        wire = (gap > 0) & (gap < 1.1) & (wind[pick] < 0.55)
        glow = pick[wire]
        rgb[glow] = np.maximum(rgb[glow], c["solder"] * (np.clip(1.1 - gap[wire], 0, 1) * s.hero_light)[:, None])
        bead = pick[(gap > -0.08) & (gap < 0.12)]
        rgb[bead] = np.maximum(rgb[bead], c["hot"] * s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
