"""Life under a fluorescence microscope: rose membranes, blue nuclei, green spindle threads, black glass.

One cell creeps alone along the frame. It stretches, pinches and becomes two, then four. Every bass
note goes to one cell in turn, whose nucleus burns white while its membrane bulges. At the drop
everything has shrunk back to a single cell which divides on each beat, two, four, eight, one direction
of the cube at a time, with threads hauling the daughters apart. Later the eight take turns to swell,
fuse and split along another axis; two huge cells roll through each other, lit where they overlap; and
the eight grow until their walls crush together in the middle of the edges. The breakdown is one cell
again. The second drop starts crowded: twenty cells, a tissue whose walls shift as they jostle.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, inside, skin, turned

API = 1
SONG = {"title": "Genesis", "artist": "Subsonic", "bpm": 174.0, "seconds": 223}
SWATCHES = {"membrane": "#ff1f5a", "nucleus": "#1c3cff", "thread": "#2dff6e", "living": "#fff0dc"}
ORDER = (1, 0, 2)  # the first division is up a post, then across, then through


def setup(cube):
    signs = np.sign(cube.corner_xyz).astype(np.float32)
    first = signs[5]
    creep = Walkers(cube, 1)
    creep.start[:], creep.axis[:], creep.along[:] = 5, 1, 0.0  # up the post it will divide along
    # Which of the three divisions put each cell where it is
    born = np.stack([signs[:, a] != first[a] for a in range(3)], 1)
    mids = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
                     if (a == 0) + (b == 0) + (c == 0) == 1], np.float32)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": Place(cube), "signs": signs, "first": first,
            "born": born, "mids": mids * 1.3, "creep": creep, "rows": np.arange(cube.n), "xyz": cube.xyz.astype(np.float32),
            "pos": np.repeat(first[None] * 1.3, 8, 0), "r": np.full(8, 0.6, np.float32), "burn": np.zeros(8),
            "turn": 0, "age": 0.0, "gen": 0, "axis": 1, "pull": 0.0, "roll": 0.0, "flow": 0.0, "kick": 0.0,
            "big": 0.0, "crowd": 0.0, "jostle": np.zeros(12), "snap": 0.0, "chapter": 0, "start": 0, "within": 999.0}


def divided(st, gen):
    """Where the eight cells are after this many divisions. Undivided ones sit on top of each other."""
    p = np.repeat(st["first"][None], 8, 0).copy()
    for a in ORDER[:gen]:
        p[st["born"][:, a], a] *= -1
    return p * 1.3


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, st["xyz"]
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(age=0.0, gen=0, chapter=0, start=0, within=999.0, pull=0.0, big=0.0, crowd=0.0)
        st["burn"][:] = 0
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))

    # --- which stage of life --------------------------------------------------------------
    raging = s.since < 20 or s.storm > 0.6
    st["within"] += beats
    # A gap in the drums isn't a birth. Only a drop after a long rest is.
    birth = s.drop and (st["age"] > 24 or not st["chapter"])
    if birth:
        st["chapter"] += 1
        st["start"], st["within"] = ear.beats, 0.0
    st["age"] = 0.0 if raging or alive < 0.2 else st["age"] + beats
    scene, axis, gen, beat = -1, st["axis"], 0, 0
    creeping = False
    size = 0.62
    if raging:
        since, beat = st["within"], ear.beats - st["start"]
        scene = beat // 32 % 5 if since > 4 else 0
        if st["chapter"] >= 2:
            scene = (4, 1, 2, 3, 0)[scene]
        gen = 3
        if since < 3 and st["chapter"] < 2:
            gen = 1 + int(since)  # two, four, eight, a beat for each
        target = divided(st, gen)
        if since < 4 and st["chapter"] < 2:
            size = 1.35 - 0.2 * int(since)
        if scene == 1:  # fuse in pairs, then split, along another axis each bar
            axis = ORDER[beat // 4 % 3]
            if beat % 4 < 2:
                target[:, axis] = 0
        elif scene == 3:  # they grow until the frame can hardly hold them
            size = 0.45 + 0.85 * min(1.0, (beat % 32) / 26)
    else:
        gen = 0 if st["age"] < 48 or s.togo < 9 else 1 if st["age"] < 96 else 2
        target = divided(st, gen)
        creeping = gen == 0 and s.togo > 9
        size = (0.95, 0.80, 0.66)[gen]
        if gen == 0:
            size += 0.12 * np.sin(f.t * 1.1)
            st["creep"].move(beats * 0.07 * abs(way))
            if creeping:
                target = np.repeat(st["creep"].at, 8, 0)
    if birth:
        st["pos"] = divided(st, 0) if st["chapter"] < 2 else st["pos"]
        st["r"][:] = 1.0
    if gen > st["gen"]:
        axis = ORDER[gen - 1]
        st["pull"] = 1.0
    elif axis != st["axis"] or scene == 1 and ear.beat and beat % 4 == 2:
        st["pull"] = 1.0
    st["gen"], st["axis"] = gen, axis
    st["pull"] *= np.exp(-beats / (1.3 if raging else 5))
    st["pos"] = ease(st["pos"], target, 0.28 if raging else 0.6 if creeping else 2.2).astype(np.float32)

    # --- the bass wakes one cell at a time, or one half of them -----------------------------
    st["burn"] *= np.exp(-beats / 0.55)
    if h.note:
        st["turn"] += 1
        n = st["turn"]
        if raging and scene in (0, 3):
            half = np.prod(st["signs"], 1) > 0  # no two of these are neighbours
            st["burn"][half if n % 2 else ~half] = 1
        elif raging:
            st["burn"][[n * 3 % 8, 7 - n * 3 % 8]] = 1
        else:
            at = st["pos"][n * 3 % 8]
            st["burn"][np.linalg.norm(st["pos"] - at, axis=1) < 0.3] = 1
    burn = st["burn"]
    st["r"] = ease(st["r"], size + 0.30 * burn * (0.5 + h.pitch) - 0.10 * raging * (1 - burn), 0.18).astype(np.float32)
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.35)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.4)
    st["big"] = float(ease(st["big"], scene == 2, 0.5))
    st["crowd"] = float(ease(st["crowd"], scene == 4, 0.3))
    small = (1 - st["big"]) * (1 - st["crowd"])

    # --- cells: one skin round all of them, so a dividing pair stretches and pinches -----------
    if small > 0.02:
        apart = np.linalg.norm(st["pos"][:, None] - st["pos"][None], axis=2)
        alone = np.flatnonzero(~np.tril(apart < 0.06, -1).any(1))  # undivided twins count once
        gap = gaps(st, st["pos"][alone])
        d = gap - st["r"][alone]
        pick = d.argmin(1)
        near, core = d[st["rows"], pick], gap[st["rows"], pick]
        who, joined = alone[pick], near
        if 1 < len(alone):  # touching cells pull a neck between them
            joined = near - 0.09 * np.log(np.exp(np.maximum((near[:, None] - d) / 0.09, -30)).sum(1))
        wall = skin(joined, 0.13)
        hot = burn[who]
        # The body glows faintly, so it reads as a solid thing with a bright skin
        body = inside(joined, 0.03) * (0.16 + 0.20 * hot + 0.12 * st["kick"] * raging)
        rgb += c["membrane"] * (np.maximum(wall * (0.75 + 0.4 * hot), body) * small * alive)[:, None]
        kernel = inside(core - (0.26 + 0.16 * hot + 0.05 * st["kick"]), 0.03)
        rgb += c["nucleus"] * (kernel * small * alive * (1.0 - 0.4 * hot))[:, None]
        if scene == 3:  # walls that meet crush white
            two = np.partition(d, 1, axis=1)
            crush = inside(two[:, 1] - two[:, 0] - 0.16, 0.05) * inside(two[:, 0], 0.05)
            rgb += c["thread"] * (crush * (0.35 + 0.9 * st["kick"]) * small)[:, None]

    # --- threads hauling the daughters apart ---------------------------------------------------
    st["flow"] += way * beats
    haul = max(st["pull"], 0.8 * st["snap"] * (scene == 0)) * small
    if haul > 0.03:
        a = axis
        other = [i for i in range(3) if i != a]
        lines = np.unique(np.round(st["pos"][:, other], 2), axis=0)
        off = np.min([np.abs(xyz[:, other] - q).max(1) for q in lines], axis=0)
        u = np.abs(xyz[:, a])
        reach = np.abs(st["pos"][:, a]).max()
        dash = ((u * 3.0 - st["flow"] * 1.5) % 1.0 < 0.55)
        rgb += c["thread"] * (inside(off - 0.24, 0.03) * (u < reach) * dash * haul * 0.9 * alive)[:, None]

    # --- two giants rolling through each other, bright only where they share space ----------------
    if st["big"] > 0.02:
        st["roll"] += way * beats * 0.13
        q = turned(xyz, st["roll"], 0.5 * np.sin(st["roll"] * 0.7), st["roll"] * 0.6)
        away = np.array([0, 1.05 - 0.18 * h.level, 0], np.float32)
        one, two = ball(q - away, 2.12), ball(q + away, 2.12)
        both = np.maximum(one, two)
        edge = np.maximum(skin(one, 0.09), skin(two, 0.09))
        rgb += c["membrane"] * (edge * 0.8 * st["big"])[:, None]
        rgb += c["nucleus"] * (inside(both, 0.03) * (0.35 + 0.65 * h.level) * st["big"])[:, None]
        heart = skin(q[:, 1], 0.07 + 0.08 * burn.max()) * inside(both, 0.03)
        rgb += c["living"] * (heart * (0.3 + 0.9 * burn.max()) * st["big"])[:, None]

    # --- tissue: eight at the corners and twelve wedged between them -------------------------------
    if st["crowd"] > 0.02:
        st["jostle"] *= np.exp(-beats / 0.6)
        if h.note:
            st["jostle"][(np.arange(4) * 3 + st["turn"]) % 12] = 1
        # A swelling cell shoves its neighbours along their edge
        seat = np.abs(xyz).argmin(1)
        mid = gaps(st, st["mids"])
        m = mid.argmin(1)
        push = st["jostle"][m]
        u = np.abs(xyz[st["rows"], seat])
        wall_at = 0.42 + 0.34 * push
        rgb += c["membrane"] * (skin(u - wall_at, 0.08) * st["crowd"])[:, None]
        rgb += c["thread"] * (inside(u - wall_at * 0.55, 0.02) * push * st["crowd"] * 0.9)[:, None]
        rgb += c["living"] * (inside(u - 0.10, 0.02) * push * st["crowd"])[:, None]
        far = g.gaps.min(1) * 2.6
        rgb += c["nucleus"] * (inside(far - 0.20 - 0.18 * st["kick"], 0.03) * st["crowd"] * 0.9)[:, None]

    rgb *= s.light
    # --- the woken nucleus, on top of everything ------------------------------------------------------
    if small > 0.02:
        flare = inside(core - 0.14 - 0.24 * hot, 0.03) * hot
        ring = skin(core - 0.25 - 0.9 * (1 - hot), 0.07) * hot * (core < st["r"][who])
        rgb += c["living"] * ((flare + 0.7 * ring) * small * alive * s.hero_light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)


def gaps(st, points):
    """Metres from every light to every point."""
    points = np.asarray(points, np.float32)
    if "square" not in st:
        st["square"] = np.square(st["xyz"]).sum(1)[:, None]
    return np.sqrt(np.maximum(st["square"] - 2 * st["xyz"] @ points.T + np.square(points).sum(1), 0))
