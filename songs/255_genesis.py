"""Life under a fluorescence microscope: rose membranes, blue nuclei, green spindle threads, black glass.

One cell creeps alone along the frame. It stretches, pinches and becomes two, then four. Every bass
note goes to one cell in turn, whose nucleus burns white while its membrane bulges. Before the drop it
withers to a speck. Then a single enormous solid cell stands on one corner and divides on each beat, two,
four, eight, green threads hauling the daughters apart. Later the eight take turns to swell, fuse and
split along another axis; two giants press together, blue where they overlap; and the eight grow until
their walls crush in the middle of the edges. In the breakdown the lamp goes down: a thin sheet of focus
glides through a sleeping culture, blue on empty glass, rose where it slices a cell. Something green
swims in, and huge solid cells swell on the roof until their walls run down the posts. The second drop starts crowded, corners bursting four against four, then twenty cells jostle,
and the green swimmers hunt through everything after, white whenever they are inside a cell.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, inside, skin, turned

API = 1
SONG = {"title": "Genesis", "artist": "Subsonic", "bpm": 174.0, "seconds": 223}
SWATCHES = {"membrane": "#ff1f5a", "nucleus": "#1c3cff", "thread": "#2dff6e", "living": "#fff0dc"}
ORDER = (1, 0, 2)  # the first division is up a post, then across, then through
REBORN = (0, 2, 1)  # after the breakdown life spreads over the roof first


def setup(cube):
    signs = np.sign(cube.corner_xyz).astype(np.float32)
    first = signs[5]
    creep = Walkers(cube, 1)
    creep.start[:], creep.axis[:], creep.along[:] = 5, 1, 0.0  # up the post it will divide along
    # Which of the three divisions put each cell where it is
    born = np.stack([signs[:, a] != first[a] for a in range(3)], 1)
    mids = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
                     if (a == 0) + (b == 0) + (c == 0) == 1], np.float32)
    corners = cube.corner_xyz.astype(np.float32)
    far = np.linalg.norm(cube.xyz[:, None] - corners[None], axis=2).astype(np.float32)
    germs = Walkers(cube, 8)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": Place(cube),
            "far": far.min(1), "near": far.argmin(1), "half": np.prod(signs, 1) > 0, "germs": germs,
            "home": first.copy(), "order": ORDER, "slide": 0.0, "focus": 0.0, "corners": corners, "signs": signs, "first": first,
            "born": born, "mids": mids * 1.3, "creep": creep, "rows": np.arange(cube.n), "xyz": cube.xyz.astype(np.float32),
            "pos": np.repeat(first[None] * 1.3, 8, 0), "r": np.full(8, 0.6, np.float32), "burn": np.zeros(8),
            "turn": 0, "age": 0.0, "gen": 0, "axis": 1, "pull": 0.0, "roll": 0.0, "flow": 0.0, "kick": 0.0,
            "big": 0.0, "crowd": 0.0, "jostle": np.zeros(12), "solid": np.zeros(8), "slabs": np.zeros(3), "snap": 0.0, "chapter": 0, "start": 0, "within": 999.0}


def divided(st, gen):
    """Where the eight cells are after this many divisions. Undivided ones sit on top of each other."""
    p = np.repeat(st["home"][None], 8, 0).copy()
    for a in st["order"][:gen]:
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
        st.update(age=0.0, gen=0, chapter=0, start=0, within=999.0, pull=0.0, big=0.0, crowd=0.0, slide=0.0,
                  home=st["first"], order=ORDER)
        st["burn"][:] = st["solid"][:] = 0
        st["slabs"][:] = 0
        st["creep"].start[:], st["creep"].axis[:], st["creep"].along[:] = 5, 1, 0.0
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))

    # --- which stage of life --------------------------------------------------------------
    now = f.track.phrase if f.track else None
    chorus = now is None or now.kind == "chorus"
    # When the drums come back after a short gap, so does everything, at once
    raging = s.since < 20 or s.storm > 0.6 or bool(st["chapter"]) and chorus and st["age"] < 24 and ear.drive > 0.8
    st["within"] += beats
    # A gap in the drums isn't a birth. Only a drop after a long rest is.
    birth = s.drop and (st["age"] > 24 or not st["chapter"])
    if birth:
        st["chapter"] += 1
        st["start"], st["within"] = ear.beats, 0.0
    st["age"] = 0.0 if raging or alive < 0.2 else st["age"] + beats
    scene, axis, gen, beat = -1, st["axis"], 0, 0
    asleep = not raging and st["chapter"] > 0 and 6 < st["age"] < (30 if now and now.kind == "up" else 56)  # the breakdown
    if asleep:  # the next life begins on the roof
        st["home"], st["order"] = st["first"] * np.array([1, -1, 1], np.float32), REBORN
        st["creep"].start[:], st["creep"].axis[:], st["creep"].along[:] = 7, 0, 0.0
    creeping = again = False
    size = 0.62
    if raging:
        since, beat = st["within"], ear.beats - st["start"]
        scene = beat // 32 % 5 if since > 4 else 0
        if st["chapter"] >= 2:
            scene = (4, 1, 2, 3, 0)[scene]
        gen = 3
        first_life = since < 4 and st["chapter"] < 2
        if first_life:  # one, two, four, eight, a beat for each
            gen = min(3, int(since))
        target = divided(st, gen)
        if first_life:
            size = (2.45, 1.65, 1.10, 0.75)[gen]
        if scene == 1:  # fuse in pairs, then split, along another axis each bar
            axis = ORDER[beat // 4 % 3]
            if beat % 4 < 2:
                target[:, axis] = 0
                size = 0.80
        elif scene == 3:  # they grow until the frame can hardly hold them
            size = 0.45 + 0.68 * min(1.0, (beat % 32) / 24)
    else:
        again = st["chapter"] > 0 and not asleep and st["age"] > 6  # the second build: big solid cells
        if again:
            gen = 1 if st["age"] < 72 and s.togo > 9 else 2
        else:
            gen = 0 if st["age"] < 48 or s.togo < 9 else 1 if st["age"] < 96 else 2
        if st["chapter"] and st["age"] <= 6:
            gen = 3  # a gap in the drums: the eight hold their breath
        target = divided(st, gen)
        creeping = gen == 0 and s.togo > 9
        size = (0.95, 0.80, 0.66, 0.50)[gen]
        if again:  # they swell, and just before the drop their walls run down the posts to the floor
            size = (1.25, 1.25, 1.0)[gen] + 0.9 * float(np.clip((9 - s.togo) / 8, 0, 1))
        if gen == 0:
            size += 0.12 * np.sin(f.t * 1.1)
            if s.togo < 9:  # it withers before it's born again
                size *= 0.35 + 0.65 * max(0.0, (s.togo - 1) / 8)
            st["creep"].move(beats * 0.07 * abs(way))
            if creeping:
                target = np.repeat(st["creep"].at, 8, 0)
    if birth:
        st["pos"] = divided(st, 0) if st["chapter"] < 2 else st["pos"]
        st["r"][:] = size
    if gen > st["gen"]:
        axis = st["order"][gen - 1]
        st["pull"] = 1.0
    elif axis != st["axis"] or scene == 1 and ear.beat and beat % 4 == 2:
        st["pull"] = 1.0
    st["gen"], st["axis"] = gen, axis
    st["pull"] *= np.exp(-beats / (1.3 if raging else 5))
    st["pos"] = ease(st["pos"], target, 0.16 if raging and st["within"] < 4 else 0.28 if raging else 0.6 if creeping else 2.2).astype(np.float32)

    # --- the bass wakes one cell at a time, or one half of them -----------------------------
    st["burn"] *= np.exp(-beats / (0.75 if raging else 0.55))
    if h.note:
        st["turn"] += 1
        n = st["turn"]
        if raging and scene in (0, 3):
            half = st["half"]  # no two of these are neighbours
            st["burn"][half if n % 2 else ~half] = 1
        elif asleep:  # whichever two sleepers the focus is closest to
            st["burn"][np.argsort(np.abs(st["corners"] @ sheet(st) - depth(st)))[:2]] = 1
        elif raging:
            st["burn"][[n * 3 % 8, 7 - n * 3 % 8]] = 1
        else:
            at = st["pos"][n * 3 % 8]
            st["burn"][np.linalg.norm(st["pos"] - at, axis=1) < 0.3] = 1
    burn = st["burn"]
    # Some cells are solid, the rest only skin. Which ones changes over every bar or two.
    if raging and scene in (0, 1) and st["within"] > 4:
        full = 0.75 * (st["half"] == (beat // 4 % 2 == 0))
    elif again:
        full = 0.75 * ((st["pos"][:, 0] * st["pos"][:, 2] > 0) == (ear.beats // 8 % 2 == 0))
        if s.togo < 9:
            full = np.full(8, 0.35)
    else:
        full = np.zeros(8)
    st["solid"] = ease(st["solid"], full, 0.3)
    st["slabs"] = ease(st["slabs"], (np.arange(3) == (1, 0, 2)[ear.beats // 4 % 3]) * float(scene == 4), 0.3)
    st["r"] = ease(st["r"], size + 0.65 * raging * st["solid"] + 0.30 * burn * (0.5 + h.pitch) - 0.10 * raging * (1 - burn), 0.18).astype(np.float32)
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.35)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.4)
    st["big"] = float(ease(st["big"], scene == 2, 0.5))
    st["crowd"] = float(ease(st["crowd"], scene == 4, 0.3))
    st["slide"] = float(ease(st["slide"], asleep, 1.5))
    st["focus"] += way * beats / 32
    small = (1 - st["big"]) * (1 - st["crowd"]) * (1 - st["slide"])
    young = float(np.clip(4.5 - st["within"], 0, 1)) if raging and st["chapter"] < 2 else 0.0
    within = np.zeros(len(rgb), bool)  # inside any cell, for the swimmers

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
        wall = skin(joined, 0.18 if raging else 0.13)
        within = joined < 0
        hot = burn[who]
        # A woken cell is solid, then hollows out from its middle until only the bright skin is left
        thick = 0.8 * hot * st["r"][who]
        flesh = inside(np.abs(joined + thick / 2) - thick / 2, 0.03) * (hot > 0.12) * (0.8 if raging else 0.45)
        body = np.maximum(inside(joined, 0.03) * max(0.05, young), flesh)
        if st["solid"].max() > 0.02:
            body = np.maximum(body, inside(joined, 0.03) * st["solid"][who] * (core > 0.32))
        rgb += c["membrane"] * (np.maximum(wall * (0.75 + 0.4 * hot), body) * small * alive)[:, None]
        kernel = inside(core - (0.26 + 0.16 * hot + 0.05 * st["kick"]), 0.03)
        rgb += c["nucleus"] * (kernel * small * alive * (1.0 - 0.4 * hot))[:, None]
        if young:  # a newborn is solid: white heart, blue rim, rose flesh
            part = core / st["r"][who]
            rim, heart = inside(part - 0.62, 0.02) * young, inside(part - 0.48, 0.02) * young
            rgb *= (1 - rim)[:, None]
            rgb += c["nucleus"] * (rim * (1 - heart))[:, None] + c["living"] * heart[:, None]
        if scene == 3:  # walls that meet crush green
            two = np.partition(d, 1, axis=1)
            crush = inside(two[:, 1] - two[:, 0] - 0.55 * size, 0.05) * inside(two[:, 1], 0.05)
            rgb *= (1 - crush * small)[:, None]
            rgb += c["thread"] * (crush * (0.45 + 0.7 * st["kick"]) * small)[:, None]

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
        thread = inside(off - 0.24, 0.03) * (u < reach) * dash * haul * alive
        rgb *= (1 - thread)[:, None]
        rgb += c["thread"] * thread[:, None]

    # --- two giants with thick rinds, pressed together every other bar, another colour where they share space --
    if st["big"] > 0.02:
        st["roll"] += way * beats * 0.13
        q = turned(xyz, st["roll"], 0.5 * np.sin(st["roll"] * 0.7), st["roll"] * 0.6)
        press = (0.5 - 0.5 * np.cos(st["flow"] * np.pi / 4)) ** 0.7
        away = np.array([0, 1.95 - 1.15 * press - 0.12 * burn.max(), 0], np.float32)
        wide = 2.02 + 0.22 * press
        one, two = ball(q - away, wide), ball(q + away, wide)
        rind = 0.36 + 0.25 * burn.max()
        peel = [inside(np.abs(d + rind / 2) - rind / 2, 0.025) for d in (one, two)]
        both = inside(np.maximum(one, two), 0.025)
        rgb += c["membrane"] * (np.maximum(*peel) * (1 - both) * st["big"])[:, None]
        rgb += c["nucleus"] * (both * (0.55 + 0.45 * h.level) * st["big"])[:, None]
        rgb += c["living"] * (skin(q[:, 1], 0.10 + 0.16 * burn.max()) * both * burn.max() * st["big"])[:, None]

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
        # The four that lie the same way are solid and long, and each bar another four take over
        slab = st["slabs"][seat_way(st)]
        wall_at = 0.42 + 0.34 * np.maximum(push, slab)
        rgb += c["membrane"] * (np.maximum(skin(u - wall_at, 0.15), 0.8 * slab * inside(u - wall_at, 0.02) * (u > 0.12))
                                * st["crowd"])[:, None]
        rgb += c["thread"] * (inside(u - wall_at * 0.55, 0.02) * push * st["crowd"] * 0.9)[:, None]
        rgb += c["living"] * (inside(u - 0.10, 0.02) * push * st["crowd"])[:, None]
        # Its first beats: four corners burst against the other four, taking turns
        burst = raging and st["chapter"] >= 2 and st["within"] < 4
        far, mine = st["far"], st["half"][st["near"]] == (int(st["within"]) % 2 == 0)
        if burst:
            reach = 1.24 - 0.18 * (st["within"] % 1)
            flesh = inside(far - reach, 0.02) * mine
            rim, heart = inside(far - 0.80, 0.02) * mine, inside(far - 0.62, 0.02) * mine
            rgb *= (1 - flesh)[:, None]
            rgb += (c["membrane"] * (flesh * (1 - rim))[:, None] + c["nucleus"] * (rim * (1 - heart))[:, None]
                    + c["living"] * heart[:, None])
            rgb += c["nucleus"] * (inside(far - 0.24, 0.03) * ~mine)[:, None]
        else:
            woken = burn[st["near"]]
            rgb += c["nucleus"] * (inside(far - 0.24 - 0.34 * woken, 0.03) * st["crowd"])[:, None]
            rgb += c["living"] * (inside(far - 0.36 * woken, 0.03) * woken * st["crowd"])[:, None]

    # --- the breakdown: one thin sheet of focus gliding through eight sleepers ----------------------
    if st["slide"] > 0.02:
        cut = inside(np.abs(xyz @ sheet(st) - depth(st)) - 0.15, 0.03) * st["slide"] * alive
        cell = inside(st["far"] - 0.85, 0.02)
        rgb += c["nucleus"] * (cut * (1 - cell) * 0.75)[:, None]
        rgb += c["membrane"] * (cut * cell)[:, None]

    # --- the green swimmers: they come after the breakdown and stay --------------------------------
    if st["chapter"] and not asleep and (st["chapter"] > 1 or not raging) and s.togo > 4:
        germs = st["germs"]
        germs.move(beats * (0.34 if raging else 0.20) * abs(way))
        count = 5 if raging else min(8, 1 + int(max(0.0, st["age"] - 56) // 10))
        if not (raging and st["within"] < 4):
            swim = inside(gaps(st, germs.at[:count]).min(1) - 0.20, 0.03) * alive
            rgb *= (1 - swim)[:, None]
            rgb += (c["thread"] * (swim * ~within)[:, None] + c["living"] * (swim * within)[:, None])

    rgb *= s.light
    # --- the woken nucleus, on top of everything ------------------------------------------------------
    if small > 0.02:
        flare = inside(core - 0.14 - 0.24 * hot, 0.03) * hot
        ring = skin(core - 0.25 - 0.9 * (1 - hot), 0.07) * hot * (core < st["r"][who])
        rgb += c["living"] * ((flare + 0.7 * ring) * small * alive * s.hero_light)[:, None]
    if st["slide"] > 0.02:  # a sleeper stirs
        stir = burn[st["near"]]
        rgb += c["living"] * (inside(st["far"] - 0.12 - 0.26 * stir, 0.03) * stir * st["slide"] * s.hero_light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)


def seat_way(st):
    """Which way the edge under each light runs: the one direction in which it is nearest the middle."""
    if "way" not in st:
        st["way"] = np.abs(st["xyz"]).argmin(1)
    return st["way"]


def sheet(st):
    """Which way the sheet of focus faces. It tips slowly as it glides."""
    a = st["focus"] * 2.1
    v = np.array([0.45 * np.sin(a), 1.0, 0.45 * np.cos(a)], np.float32)
    return v / np.linalg.norm(v)


def depth(st):
    """How deep the focus is, in metres from the middle."""
    return 1.45 * np.cos(st["focus"] * 2 * np.pi)


def gaps(st, points):
    """Metres from every light to every point."""
    points = np.asarray(points, np.float32)
    if "square" not in st:
        st["square"] = np.square(st["xyz"]).sum(1)[:, None]
    return np.sqrt(np.maximum(st["square"] - 2 * st["xyz"] @ points.T + np.square(points).sum(1), 0))
