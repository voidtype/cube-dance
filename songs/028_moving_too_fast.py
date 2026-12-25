"""A champagne tower at a garage night: poured too fast, so it always runs over.

1. The bubbles are the singer. Every syllable lets a fat pearl go at the foot of a post. It speeds
   up as it climbs, spills over the top corner and pops along the rail. High notes rise faster.
2. The pour. Gold runs both ways round the top square from one corner, meets at the far one, falls
   down that single post and pools across the floor. The tower fills from the top, never the bottom.
3. The clink. Two huge round glasses, gold and rose, swing in from either side and touch on the bar.
   White light only where they overlap. The snare chinks two facing corners.
4. The swirl. The cube is one glass being rolled in the hand: a tilted waterline circles the posts.

Whatever is poured stays, as wine in a tipped glass: a solid wedge fills one floor corner, up its post and out
along both rails, cut off by one steep slanted surface. It slops from rail to rail with the two-step until the
next corner takes the wine. The chorus hangs a second wedge, of the other wine, from the rim corner opposite.
The rose button pours two solid rose posts at any moment, and turns the breakdown's glass rose.

The verse is one thin pour in a dark room. The breakdown is a still glass: one waterline that lifts
and sinks with her voice over a little bottle green. Each drop is its own party trick. First a cork: a
solid jet from one top corner. Then a toast: a gold glass and a rose one crash together, white where
they overlap, wine jumping up the sides. Then two bottles across each other, and after that every scene
comes back doubled, with her pearls raining down from the rim. The room goes dark for a beat before each new round.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, turned

API = 1
SONG = {"title": "Moving Too Fast - Radio Edit", "artist": "Artful Dodger/Romina Johnson", "bpm": 127.09, "seconds": 238}
SWATCHES = {"gold": "#ff9c12", "amber": "#c94a00", "pearl": "#fff1cf", "rose": "#ff2f62", "bottle": "#00713a"}
KNOBS = {"bubbles": Knob(1.0, 0, 1.5), "pour": Knob(1.0, 0, 1.5)}
PADS = {"cork": Pad("fire", "pearl"), "rose": Pad("toggle", "rose")}
FEET = (0, 1, 5, 4)  # the floor corners, going round


def half_of(x, z):
    """True on the two sides round one post, cut on the diagonal."""
    return (x + z > 0).astype(np.float32)


def setup(cube):
    at = Place(cube)
    x, z, up = at.x, at.z, at.up
    top, floor = up > 0.93, up < 0.07
    # How far wine has run to reach each light, in edges, if it's poured at each top corner
    flows = []
    for foot in FEET:
        cx, _, cz = np.sign(cube.corner_xyz[foot])
        gone = (np.abs(x - cx) + np.abs(z - cz)) / 2
        far = (x * cx < -0.75) & (z * cz < -0.75)
        d = np.full(cube.n, 99.0)
        d[far] = 3 - up[far]
        d[top] = gone[top]
        d[floor] = 5 - gone[floor]
        flows.append(d.astype(np.float32))
    posts = [np.where((d > 2.04) & (d < 2.96), d - 2, 99).astype(np.float32) for d in flows]  # 0 at the lip, 1 at the foot
    # Each corner as a tipped glass: how far a light is up (or down) its post, and out along either rail, 0 to 1
    tips = [[np.float32([abs(up - rim), (1 - x * np.sign(cube.corner_xyz[foot][0])) / 2, (1 - z * np.sign(cube.corner_xyz[foot][2])) / 2])
             for foot in FEET] for rim in (0, 1)]
    # Running over: from the middle of each top rail to the corners, down, and in along the floor
    arm = np.minimum(np.abs(x), np.abs(z))
    over = np.where(top, arm, np.where(floor, 3 - arm, 2 - up))
    over[~top & ~floor & (arm < 0.75)] = 99
    paths = []
    for start, end in ((0, 2), (2, 0)):  # four ways up and over the top, then four down and over the floor
        for i, foot in enumerate(FEET):
            post = cube.route(foot | start, foot | end)
            rails = [cube.route(foot | end, FEET[(i + j) % 4] | end) for j in (1, -1)]
            paths.append((post, rails))
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "flows": flows, "posts": posts, "tips": tips, "rosy": 0.0, "over": over.astype(np.float32),
            "paths": paths, "pearls": [], "count": 0, "again": 0.0, "clock": 0.0, "chink": 0.0, "pair": 0, "pop": 99.0,
            "sway": 0.0, "corks": 0, "party": 0.0, "still": 0.0, "lull": 0.0, "surface": 0.0, "half": half_of(x, z), "xyz": cube.xyz.astype(np.float32), "beads": cube.rng.random(cube.n).astype(np.float32)}


def liquid(d, head, length):
    """Wine between its head and its tail: hard front, thin tail."""
    behind = head - d
    return np.clip(behind * 22, 0, 1) * np.clip(1 - behind / length, 0, 1) ** 0.7


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, st["xyz"]
    if f.discontinuity:
        st["pearls"].clear()
        st["pop"] = 99.0
    beats = 0.0 if f.freeze else f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    # A two-step kick skips beats, so a thin bar mustn't end the party. The deck or the drop says it's on.
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    # The decks call the middle of this song a chorus, but the beat is gone: that's the breakdown.
    st["lull"] = 0.0 if ear.drive > 0.4 or s.drop else st["lull"] + beats
    gone = st["lull"] > 7
    fresh = s.drop and st["party"] < 0.7  # out of a verse or a breakdown, not a lift inside a chorus
    for name, goal in (("party", (chorus or s.storm > 0.6) and not gone), ("still", gone or s.calm > 8)):
        st[name] += (float(goal) - st[name]) * (1 - np.exp(-beats / (0.6 if goal else 2.0)))
    party, still = (float(np.clip(1.4 * st[name] - 0.2, 0, 1)) for name in ("party", "still"))
    st["corks"] += fresh
    # The first cork is the opening hook, then the toast, and after that it's rose
    second = st["corks"] >= 3 or f.pad["rose"].active
    toast = st["corks"] % 2 == 0 and st["corks"] > 0
    st["clock"] += beats
    st["sway"] += beats * (0.05 + 0.20 * s.drive)
    st["pop"] += beats
    if fresh or s.drop and st["clock"] > 60 or f.pad["cork"].pressed:
        st["pop"], st["clock"] = 0.0, 0.0
        st["pearls"].clear()
    clock, pop = st["clock"], st["pop"]
    wine, other = (c["rose"], c["gold"]) if second else (c["gold"], c["rose"])

    def add(light, tone):
        rgb[:] += light[:, None] * tone

    popping = float(np.clip((7.5 - pop) / 1.5, 0, 1))
    busy = party * (1 - popping) * alive
    quiet = (1 - party) * still * (1 - popping) * alive
    verse = (1 - party) * (1 - still) * (1 - popping) * alive
    order = (2, 3, 1, 0) if second else (3, 2, 0, 1) if toast else (0, 1, 2, 3)
    scene = order[int(clock // 32) % 4]
    rich = second or clock >= 128  # the second round is doubled
    # One dark beat, then the next scene opens with a jolt
    fill = clock % 32
    if busy > 0.5 and fill > 31:
        busy *= 0.06
    jolt = float(np.exp(-fill / 0.7)) if clock > 16 else 0.0

    # --- the tipped glasses: what has been poured slops in one corner until the next takes it ----
    if verse > 0.02 or busy > 0.02:
        turn, head = int(clock // 8), clock % 8 / 8 * 7.5
        poured = float(np.clip((head - 2.4) / 1.3, 0, 1))  # it changes hands as the pour lands
        slop = 0.18 * np.sin(np.pi * clock / 2)
        for rim, tone, much in ((0, wine, 0.85 * busy + 0.6 * verse), (1, other, 0.85 * busy)):
            if much < 0.02:
                continue
            # the pour comes down opposite the corner it starts from; the second wedge hangs across from the first
            for n, amount in ((0, poured), (3, 1 - poured)):
                if amount < 0.05:
                    continue
                fall, left, right = st["tips"][rim][(turn + n + (0 if rim else 2)) % 4]
                size = amount * (1 + 0.1 * ear.thump) * (0.72 if rim else 1)  # the hanging one is the smaller glass
                way = slop if rim == 0 else -slop
                surface = fall / (0.68 * size) + left / ((0.38 + way) * size) + right / ((0.38 - way) * size)
                add((surface < 1) * much, tone)
                add((np.abs(surface - 0.91) < 0.09) * much, c["pearl"])
    # --- the pour: one ribbon in the verse, a fat one in the chorus ----------------------
    if verse > 0.02 or busy > 0.02 and scene == 0:
        for lag in ((0, 4) if busy > 0.3 else (0,)):
            now = clock + lag
            turn = int(now // 8)
            head = (now % 8) / 8 * 7.5
            d = st["flows"][(turn * (3 if lag else 1) + lag // 2) % 4]
            wet = liquid(d, head, 1.8 if busy > 0.3 else 1.1)
            lip = np.clip(1 - np.abs(head - 0.06 - d) / 0.07, 0, 1)
            tone = wine if not lag else other if rich else c["amber"] * 1.1
            add(wet * k["pour"] * (0.85 * busy + 0.5 * verse) * (0.65 + 0.35 * ear.thump), tone)
            add(lip * (0.7 * busy + 0.45 * verse), c["pearl"])
    # --- the clink: two round glasses meet once a bar ------------------------------------
    if busy > 0.02 and scene == 1:
        bar = clock * (2 if rich else 1) % 4
        apart = 0.45 + 1.75 * abs(np.cos(np.pi * (bar / 4 + 0.5))) ** 0.8
        yaw = (int(clock // 16) % 2) * np.pi / 2 + (np.pi / 4 if rich else 0)
        p = turned(xyz, yaw, 0.0, 0.25 * np.sin(clock * np.pi / 8))
        a, b = ball(p - np.float32([apart, 0, 0]), 2.0), ball(p + np.float32([apart, 0, 0]), 2.0)
        for one, tone in ((a, c["gold"]), (b, c["rose"])):
            glass = inside(np.abs(one + 0.12) - 0.12)  # as thick as a hand, hard on both sides
            add(glass * 0.9 * busy, tone)
        both = inside(np.maximum(a, b))
        rgb *= 1 - 0.8 * both[:, None] * busy
        add(both * busy * (0.45 + 0.6 * ear.thump), c["pearl"])
    # --- the swirl: a tilted waterline rolling round the glass ----------------------------
    if quiet > 0.02 or busy > 0.02 and scene == 2:
        roll = 2 * np.pi * st["sway"]
        lean = 0.55 * busy + 0.22 * quiet
        tilt = xyz[:, 0] * np.cos(roll) + xyz[:, 2] * np.sin(roll)
        # In the breakdown the surface goes where she sings, high or low
        goal = 1.7 * (h.pitch - 0.45) if h.on else -0.5
        st["surface"] += (goal - st["surface"]) * (1 - np.exp(-beats / (0.5 if h.on else 3.0)))
        level = xyz[:, 1] - lean * tilt - quiet * float(np.clip(st["surface"], -0.95, 0.95))
        level -= 0.12 * ear.thump * busy
        rim = inside(np.abs(level) - (0.13 * busy + 0.045 + 0.04 * h.shine * quiet))
        add(rim * (0.95 * busy + (0.5 + 0.5 * h.shine) * quiet), wine * busy + c["rose" if f.pad["rose"].active else "gold"] * (1 - busy))
        if rich and busy > 0.3:  # a second glass rolls the other way: white where the two surfaces cross
            against = xyz[:, 1] + lean * (xyz[:, 0] * np.cos(roll) - xyz[:, 2] * np.sin(roll))
            rim2 = inside(np.abs(against) - 0.17)
            add(rim2 * 0.95 * busy, other)
            both = np.minimum(rim, rim2)
            rgb *= 1 - both[:, None] * busy
            add(both * 1.2 * busy, c["pearl"])
        else:
            deep = inside(level + 0.16) * (level > (-0.6 if busy > 0.3 else -0.5))
            add(deep * (0.55 * busy + 0.3 * quiet) * (1 if busy > 0.3 else st["half"]), c["rose" if f.pad["rose"].active and busy < 0.3 else "bottle"])
        # beads hang in the wine and drift to the surface
        bead = (st["beads"] > 0.975) * np.square(np.sin(np.pi * (st["beads"] * 90 + clock * 0.12 + g.lane)))
        add(bead * inside(level) * 0.8 * (quiet + 0.7 * busy), c["pearl"])
    # --- running over: one half of the tower, then the other; every side once it's doubled ----
    if busy > 0.02 and scene == 3:
        for lag, tone in ((0, wine), (2, other)):
            head = ((clock + lag) % 4) / 4 * 3.8
            side = 1.0 if rich else st["half"] if lag else 1 - st["half"]
            add(liquid(st["over"], head, 0.7 if rich else 1.1) * side * 0.95 * busy, tone)
            add(np.clip(1 - np.abs(head - 0.05 - st["over"]) / 0.05, 0, 1) * side * 0.7 * busy, c["pearl"])
    if jolt > 0.02:
        rgb *= 1 + 0.5 * jolt * busy

    # --- the snare chinks two facing corners, high then low ---------------------------------
    st["chink"] *= np.exp(-beats / 0.22)
    if ear.snap and st["chink"] < 0.2:
        st["chink"], st["pair"] = 1.0, st["pair"] + 1
    if st["chink"] > 0.03:
        i = st["pair"] % 4
        for foot in (FEET[i], FEET[(i + 2) % 4] | 2):
            spark = inside(g.gaps[:, foot] - 0.05 - 0.13 * (1 - st["chink"]))
            add(spark * st["chink"] * 0.8 * max(s.drive, party) * alive * (1 - popping), c["pearl"])

    # --- the cork ---------------------------------------------------------------------------
    if popping > 0 and toast:
        # The toast: they crash on the beat, rock apart and crash again. Each crash the wine tips over
        # to the other glass, so one stands high and one low.
        swing = abs(np.sin(np.pi * pop / 2)) ** 0.8
        crash = int((pop + 1) // 2)
        hit = float(np.exp(-((pop + 1) % 2 - 1) / 0.6)) if (pop + 1) % 2 >= 1 else 0.0
        lens = 9.0
        for way, tone in ((1, c["gold"]), (-1, c["rose"])):
            glass = ball(xyz - np.float32([way * (1.3 + 0.95 * swing), 0, 0]), 2.42)
            lens = np.maximum(lens, glass) if way < 0 else glass
            high = 0.75 if (crash % 2 == 0) == (way > 0) else -0.15
            slope = 0.45 * np.cos(np.pi * pop) * (1 - pop / 9)
            wine_top = xyz[:, 1] - high - slope * (0.65 - np.abs(xyz[:, 0])) - 0.15 * way * xyz[:, 2]
            full = inside(glass)
            add(full * inside(wine_top) * popping * (0.8 + 0.4 * hit), tone)
            add(full * inside(np.abs(wine_top) - 0.05) * popping, c["pearl"])
        both = inside(lens)
        rgb *= 1 - both[:, None] * popping
        add(both * popping * (0.7 + 0.6 * hit), c["pearl"])
    elif popping > 0:
        shots = ((6, wine), (3, other)) if second else ((6, wine),)
        for n, (mouth, tone) in enumerate(shots):
            away = g.gaps[:, mouth] * 2.6
            whip = 0.42 * np.sin(np.pi * pop / 2 + n * 2) * min(1.0, pop)
            aim = -np.asarray(f.cube.corner_xyz[mouth], float)
            aim = aim / np.linalg.norm(aim) + whip * np.array([-aim[2], 0.3, aim[0]]) / 1.8
            aim /= np.linalg.norm(aim)
            q = xyz - f.cube.corner_xyz[mouth]
            along = q @ aim.astype(np.float32)
            side = np.sqrt(np.maximum(away * away - along * along, 0))
            reach = 2.0 + 6 * pop
            spray = inside(side - 0.5 * along) * (along > 0) * (along < reach)
            foam = 1.0 if pop < 1 else 0.3 + 0.7 * (np.sin(9 * away - 9 * clock * np.pi / 2) > 0)
            add(spray * foam * popping * 0.95, tone)
            # the neck foams over: three thick arms, fatter on every kick
            froth = 1.05 + (0.1 if second else 0.7) * np.exp(-pop / 0.8) + 0.25 * ear.thump - 0.08 * pop
            froth *= 0.8 if n else 1.0
            add(inside(away - froth) * popping * 1.1, tone)
            add(inside(np.abs(away - froth) - 0.05) * popping, c["pearl"])
            for late in (0, 1, 2):  # the bang, and two smaller ones
                if pop > late and (n == 0 or late):
                    ring = inside(np.abs(away - 1.75 * (late == 0) - 3.0 * (pop - late)) - (0.22 - 0.05 * late))
                    add(ring * (1.2 - 0.3 * late), c["pearl"] if late == 0 else tone)

    # --- the rose button: two facing posts fill from the lip within half a beat, in any section ---
    pad = f.pad["rose"].active
    st["rosy"] = min(1.0, st["rosy"] + 2 * beats) if pad else max(0.0, st["rosy"] - 2 * beats)
    if st["rosy"] > 0:
        for i in (1, 3):
            deep = st["posts"][i]
            on = (deep < st["rosy"])[:, None]
            rgb[:] = np.where(on, c["rose"] * 0.95, rgb)
            add((np.abs(deep - st["rosy"]) < 0.04) * float(st["rosy"] < 1), c["pearl"])

    # --- the singer's bubbles -----------------------------------------------------------------
    # The room holds its breath for the last beat and a half, unless the DJ is looping it
    hush = 0.0 if s.togo < 1.6 and s.since > 19 and not getattr(s, "_looped", False) else 1.0
    rgb *= s.light * hush * (1 - 0.45 * h.shine * (1 - popping) * (1 - 0.8 * quiet))
    pearls = st["pearls"]
    st["again"] += beats
    if (h.note or h.on and st["again"] > 1.0) and alive > 0.2:
        st["count"] += h.note
        if st["again"] > (0.22 + 1.3 * quiet):  # in the breakdown only a few, and slow
            n = st["count"]
            # Once the wine is doubled her pearls rain down from the rim instead, trailing rose
            down = 4 if rich and party > 0.5 and not popping else 0
            pearls.append([0.0, (n + n // 4) % 4 + down, h.pitch, 1.0 if h.note else 0.6, n % 2])
            st["again"] = 0.0
            if party > 0.5 and h.note and not popping and scene > 1:  # in the wild scenes a twin takes the post across
                pearls.append([-0.12, (n + n // 4 + 2) % 4 + down, h.pitch, 0.85, n % 2])
    for one in pearls:
        one[0] += beats * (0.35 + 0.9 * max(one[0], 0)) * (0.8 + 0.6 * one[2]) * (0.75 + 0.35 * s.drive) * (1 - 0.55 * quiet)
    st["pearls"] = pearls = [one for one in pearls if one[0] < 1.75][-14:]
    glow = k["bubbles"] * alive * s.hero_light * (0.4 + 0.6 * hush)
    for where, post, _, size, way in pearls:
        (idx, along), rails = st["paths"][post]
        r = (0.035 + 0.02 * size + 0.045 * size * party) * f.size  # a small pearl in the verse, a fat one in the chorus
        if where < 1 + r:
            gap = where - along
            pearl = np.clip((r - np.abs(gap)) * 40, 0, 1)
            wake = np.clip(gap * 30, 0, 1) * np.clip(1 - gap / 0.32, 0, 1) * (np.sin(along * 95) > 0.2)
            rgb[idx] *= (1 - 0.85 * pearl)[:, None]
            rgb[idx] += ((pearl * 1.35 * glow)[:, None] * c["pearl"] + (wake * 0.7 * size * glow)[:, None] * c["rose" if post > 3 else "gold"])
        if where > 1 - r:
            idx, along = rails[way]
            fade = np.clip((1.75 - where) / 0.35, 0, 1)
            pearl = np.clip((r - np.abs(where - 1 - along)) * 40, 0, 1) * fade
            rgb[idx] += (pearl * 1.35 * glow)[:, None] * c["pearl"]
    f.light("cork", c["pearl"], 0.2 + 0.8 * popping)
