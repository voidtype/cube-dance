"""One long arm lives on this frame. It has a thin tip that feels its way, wet red flesh, and a row
of suckers on its inner side. The growling bass is its nerve: every note sends a white-hot bead from
the tip back down the arm, and the wider the growl opens, the wider the suckers do.

Intro: only a tip in the dark, reaching a little further along the frame with each note. It grows and
reddens as the song does. Breakdown: the flesh goes out, the suckers drift, and a sheet of deep water
tilts through, turning the arm violet where it cuts it.
Before a drop it curls up small in one corner. The drop is the grab: a whole side of the cube is
seized at once, with four claws shooting out of its corners. Then a new side every bar; then it hunts,
cracking like a whip; then it winds round all four posts and tightens; then it squirts ink, black
balls that burst open in lit water. From there a second, violet arm fights it on the opposite side:
as one lets go the other seizes, and where they cross they burn. Then one arm is left alone.
Second drop: the skin is a warning, yellow with electric blue rings, and it strangles the cube, until
the old red arm winds back the other way. At the end the arm slips off as the water drains.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, slab, turned

API = 1
SONG = {"title": "Tentacle", "artist": "Culprate", "bpm": 140, "seconds": 236}
SWATCHES = {"flesh": "#b00828", "sucker": "#ffc890", "water": "#009c86", "warning": "#ffb000", "ring": "#0a48ff",
            "raw": "#ff1c40", "ink": "#7818ff"}
KNOBS = {"length": Knob(1.0, 0.5, 1.5), "suckers": Knob(1.0, 0.3, 1.4)}
PADS = {"grab": Pad("fire", "flesh"), "ink": Pad("hold", "water"), "warn": Pad("toggle", "warning")}
SPACING = 3  # suckers on each edge
# What it does, eight bars each. From FIGHT to ALONE there are two arms.
GRAB, HUNT, WIND, INK = range(4)
FIRST = (GRAB, HUNT, WIND, INK, GRAB, HUNT, WIND, INK, HUNT)
SECOND = (WIND, GRAB, INK, HUNT)
FIGHT, ALONE = 4, 8


def setup(cube):
    at = Place(cube)
    # The suckers sit on the strips of each edge that face the middle of the cube
    size = np.sort(np.abs(cube.xyz), axis=1)
    depth = size[:, 1] + size[:, 2]
    inner = np.zeros(cube.n, bool)
    for e in range(12):
        on = at.edge == e
        inner[on] = depth[on] <= np.median(depth[on]) + 1e-4
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": at, "inner": inner,
            "legs": [(0, 2, 0)], "axes": [2], "head": 0.3, "goal": 0.4, "long": 0.8,
            "past": np.zeros(96, np.float32), "clock": 0.0, "crack": 0.0, "squeeze": 0.0,
            "wind": 0.0, "tight": 1.0, "skin": 0.0, "tilt": 0.0, "beats": 0.0, "from": 0,
            "beads": [], "slam": 0.0, "grip": 9.0, "span2": 0.0, "grown": 0.0, "drive": 0.0,
            "rage": False, "heavy": 0.0, "tip": 0.16, "deep": 0.0, "ink": 9.0, "spot": np.zeros(3)}


def grow(st, curl):
    """Add the next edge. Curling closes a square round one upright side, then round the one beside it."""
    a, b, k = st["legs"][-1]
    ax = st["axes"]
    place = (k + 1) % 4
    if curl and place > 1 and len(ax) > 1 and ax[-2] != ax[-1]:
        turn = ax[-2]
    elif curl and ax[-1] != 2:  # one of its two directions is always up, so it holds two whole posts
        turn = 2
    elif curl:
        turn = 1 if ax[-2:-1] == [4] else 4
    else:  # leave the plane it was in
        turn = next(d for d in (4, 2, 1) if d != ax[-1] and (len(ax) < 2 or d != ax[-2]))
    st["axes"] = ax[-3:] + [turn]
    st["legs"].append((b, b ^ turn, k + 1))


def nerve(st, far):
    """How hard the bass was playing when the pulse that's now this far from the tip set off."""
    return np.interp(far * 6.0, np.arange(96), st["past"])


def lay(f, st, head, length, flip=0):
    """Put an arm on the frame: edges from its tip for every light, 99 where it isn't."""
    far = np.full(f.cube.n, 99.0)
    for a, b, i in st["legs"]:
        if i < head and i + 1 > head - length:
            idx, along = f.cube.route(a ^ flip, b ^ flip)
            d = head - (i + along)
            far[idx] = np.minimum(far[idx], np.where((d >= 0) & (d < length), d, 99.0))
    return far


def skinned(st, far, open_):
    """The parts of an arm: all of it, its suckers, the rings round them, and its tip."""
    body = (far < 90).astype(float)
    body *= np.where(st["inner"], 1.0, np.clip((far - 0.12) * 12, 0, 1))  # a thin tip
    dot = np.abs((far * SPACING) % 1.0 - 0.5) * 2
    # They shrink towards the tip, as they do on a real one
    core = body * st["inner"] * (dot < open_ * (0.5 + 0.5 * np.clip(far, 0, 1)))
    ring = body * (dot > 0.30) * (dot < 0.80)
    thin = body * np.clip((st["tip"] + 0.3 * st["crack"] - far) * 25, 0, 1)
    return body, core, ring, thin


def side(st, g):
    """How far each light is from the side the arm is closing on, 0 to 1."""
    k = int(round(st["goal"]))
    two = [leg for leg in st["legs"] if leg[2] in (k - 1, k - 2)]
    if len(two) < 2:
        return np.ones(g.n)
    (a, b, _), (c, d, _) = two
    normal = 7 ^ (a ^ b) ^ (c ^ d)
    u = {4: g.x, 2: g.y, 1: g.z}.get(normal, g.y)
    return (1 - u) / 2 if a & normal else (1 + u) / 2


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else 1
    if f.discontinuity:
        st["past"][:] = 0
        st["beads"] = []
        st["goal"], st["grip"], st["ink"], st["slam"] = st["head"], 9.0, 9.0, 0.0
    st["beats"] += beats
    st["crack"] *= np.exp(-beats / 0.35)
    st["squeeze"] = 1.0 if ear.beat else st["squeeze"] * np.exp(-beats / 0.6)
    st["slam"] = max(0.0, st["slam"] - 0.6 * beats)
    st["grip"] += beats
    st["ink"] += beats
    st["clock"] += beats * 16
    steps = int(st["clock"])
    st["clock"] -= steps
    if steps:
        past = np.roll(st["past"], min(steps, 95))
        past[:min(steps, 95)] = h.level * (1.0 if h.on else 0.35)
        st["past"] = past
    st["past"][0] = max(st["past"][0], h.level if h.note else 0)
    st["beads"] = [b + beats * 16 / 6 for b in st["beads"] if b < 6]
    if h.note:
        st["beads"] = [0.0] + st["beads"][:5]

    # --- where the song is ------------------------------------------------------
    # Its beat is broken and half empty, so a chorus is told by the deck, or by some weight staying
    kind = f.track.phrase.kind if f.track and f.track.phrase else None
    st["drive"] += (ear.drive - st["drive"]) * (1 - np.exp(-beats / 8))
    st["rage"] = st["drive"] > (0.16 if st["rage"] else 0.24)
    st["heavy"] = st["heavy"] + beats if st["rage"] else 0.0
    if kind is None:  # no deck: joining halfway through a chorus counts too, once it has lasted
        storm = st["rage"] and (s.drops > 0 or st["heavy"] > 32) or s.since < 24
    else:
        storm = s.drops > 0 and (s.since < 24 or kind == "chorus")
    if s.drop:
        st["from"] = ear.beats
    count = ear.beats - st["from"]
    warned = s.drops >= 2
    if storm:
        act = SECOND[s.scene % 4] if warned else FIRST[min(s.scene, len(FIRST) - 1)]
    else:
        act = -1
    if f.pad["ink"].held:
        act = INK
    fight = storm and (warned and count >= 8 or not warned and FIGHT <= s.scene < ALONE)
    alone = storm and not warned and s.scene >= ALONE
    waiting = not storm and (s.togo < 8 or s.light < 0.9)
    deep = not storm and not waiting and (s.drops > 0 if kind is None else kind in ("down", "outro"))
    st["deep"] = st["deep"] + beats if deep else 0.0
    st["grown"] += (np.clip((f.energy - 0.35) / 0.55, 0, 1) - st["grown"]) * (1 - np.exp(-beats / 6))
    if warned and s.drop:
        st["skin"] = 1.0
    st["skin"] += (float(warned) - st["skin"]) * (1 - np.exp(-beats / 0.5))
    # The pad swaps skins, so it still does something once the song has turned yellow
    warn = 1.0 - st["skin"] if f.pad["warn"].active else st["skin"]

    # --- what the arm wants to do ---------------------------------------------
    curl = act in (GRAB, INK)
    bang = s.drop or f.pad["grab"].pressed
    if bang or curl and ear.beat and s.since > 2 and count % 4 == 0:
        # to the end of the next square, so that it closes on a whole side
        st["goal"] = 4.0 * (np.floor(st["goal"] / 4 + 0.01) + (2 if bang else 1))
        st["crack"], st["grip"] = 1.0, 0.0
        if bang:  # no travelling: it has you
            st["slam"] = 1.6
            st["head"], st["long"] = st["goal"] - 0.8, 3.98
        if act == INK:
            a = st["legs"][-1][1]
            st["ink"], st["spot"] = 0.0, np.array(f.cube.corner_xyz[a], float)
    elif act == HUNT and ear.beat:
        st["goal"] += 2.0 if count % 4 == 2 else 0.5 if alone else 1.0
        st["crack"] = 1.0 if count % 4 == 2 else 0.4
    elif act < 0:
        if h.note and not waiting:
            st["goal"] += 0.22
            st["crack"] = max(st["crack"], 0.6)
        st["goal"] += beats * (0.05 if waiting else 0.07)
    st["goal"] = min(st["goal"], st["head"] + 9)
    st["head"] += (st["goal"] - st["head"]) * (1 - np.exp(-beats / (0.28 if act >= 0 else 0.45))) * way
    # In a fight one arm lets go as the other seizes, bar by bar
    other = fight and count // 4 % 2 == 1
    if act < 0:
        want = (0.45 if waiting else 2.2 + 0.6 * st["grown"] if not deep
                else 2.6 if not warned else max(0.6, 2.8 - st["deep"] / 28))
    else:
        want = (1.2 if other else 3.98) if curl else 3.2 if alone else 1.1 if other else 2.4
    want2 = 0.0 if not fight else (3.98 if other else 1.2) if curl else 2.4 if other else 1.1
    quick = 1 - np.exp(-beats / (0.3 if act >= 0 else 2.0))
    st["long"] += (want * k["length"] - st["long"]) * quick
    st["span2"] += (want2 * k["length"] - st["span2"]) * quick
    # Feeling about: the tip never quite keeps still
    twitch = 0.05 * np.sin(st["beats"] * 1.9) + 0.03 * np.sin(st["beats"] * 4.3)
    head, length = st["head"] + twitch * (0.3 if curl else 1.0), st["long"]
    while st["legs"][-1][2] < max(head + 1, st["goal"] - 1):
        grow(st, curl)
    st["legs"] = [leg for leg in st["legs"] if leg[2] + 1 > head - max(length, st["span2"]) - 0.5]

    st["tip"] = 0.16 if act >= 0 or waiting else 0.30  # alone in the dark, the tip is the show

    # --- lay it along the frame -------------------------------------------------
    n, slam = f.cube.n, min(1.0, st["slam"])
    open_ = max(0.22 + 0.36 * h.pitch, 0.82 * slam)  # never so wide that they run together
    body2 = marks2 = np.zeros(n)
    far2 = None
    if act == WIND:  # wound round all four posts, tighter each beat of the bar
        st["wind"] += way * beats * 0.10
        st["tight"] += (1.25 + 0.3 * (count % 4) - st["tight"]) * (1 - np.exp(-beats / 0.15))
        coil = g.up * st["tight"] - g.around + st["wind"]
        off = np.abs(coil % 1.0 - 0.5)
        wide = (0.17 + 0.13 * slam) * (1 + 0.15 * st["squeeze"])
        body = (off < wide).astype(float)
        far = np.maximum(0, (g.around - st["wind"] * 0.5) % 1.0 * 4 + 1.0)
        dot = np.where(g.post, off / wide, np.abs((g.around * 20 + np.floor(coil) * 0.5) % 1.0 - 0.5) * 2)
        core, ring = body * (dot < max(0.3, open_)), body * (dot > 0.30) * (dot < 0.72)
        thin = np.zeros(n)
        if fight:
            back = np.abs((g.up * st["tight"] + g.around + st["wind"] * 1.7) % 1.0 - 0.5)
            body2 = (back < 0.10).astype(float)
            far2 = np.maximum(0, (-g.around - st["wind"]) % 1.0 * 4 + 1.0)
    else:
        far = lay(f, st, head, length)
        # The grab: claws shoot out of the corners of the side it's closing on, then pull back
        size, hold = (0.62, 1.6) if slam or bang else (0.34, 0.7)
        claw = max(0.16, size * np.clip(1 - (st["grip"] - hold) * 1.5, 0, 1)) if act == GRAB else 0.0
        if claw > 0.1 and not other:
            gone = side(st, g)
            held = (gone < claw) & (far > 90)  # the arm keeps its own suckers where it lies
            far = np.where(held, claw - gone + (0.2 if slam else 0.0), far)
        body, core, ring, thin = skinned(st, far, open_)
        if fight or st["span2"] > 0.1:
            far2 = lay(f, st, head, st["span2"], 7)
            body2, marks2, _, thin2 = skinned(st, far2, open_)
            marks2 = np.maximum(marks2, thin2)

    pulse = np.where(body > 0, nerve(st, np.minimum(far, 15)), 0)
    bead = np.zeros(n)
    for b in st["beads"]:
        bead = np.maximum(bead, np.abs(far - b) < 0.10)
    bead *= body
    alive = 0.35 + 0.65 * min(1.0, 3 * f.energy)
    # --- the water ---------------------------------------------------------------
    st["tilt"] += way * beats * (0.10 if act == INK else 0.035)
    if act == INK or deep:
        sink = min(1.0, st["deep"] / 64) if warned and deep else 0.0  # the water drains at the end
        sheet = turned(f.cube.xyz, 0.6 + st["tilt"], (0.75 * np.sin(st["tilt"] * 1.3) + 0.4) * (1 - sink),
                       at=(0, 0.35 * np.sin(st["tilt"] * 2.1) * (1 - sink) - 1.2 * sink, 0))
        lit = inside(slab(sheet, 0.62 if act == INK else 0.17), 0.015)
        both = np.maximum(body, body2)
        if act == INK:
            lit *= 0.45 + 0.25 * st["squeeze"]
            if st["ink"] < 4:  # a black ball bursts open in it, with a violet rim
                size = 0.35 + 1.5 * (1 - np.exp(-st["ink"] / 1.1))
                burst = ball(f.cube.xyz - st["spot"], size)
                if fight:
                    burst = np.minimum(burst, ball(f.cube.xyz + st["spot"], size))
                lit *= burst > 0
                rim = (np.abs(burst) < 0.09) * (1 - both) * (1 - st["ink"] / 4)
                rgb += c["ink"] * (rim * alive)[:, None]
        else:
            lit *= 0.6
            rgb += c["ink"] * (lit * body * alive * 1.5)[:, None]
        rgb += c["water"] * (lit * (1 - both) * alive)[:, None]

    # --- flesh and suckers, all of it driven by the bass running down the arm ------------
    red = c["flesh"] + (c["raw"] - c["flesh"]) * slam
    red = red + (c["warning"] - red) * warn
    much = 0.0 if act == INK or deep else 0.95 if act >= 0 else 0.55 + 0.30 * st["grown"]
    # What it holds stays held, and an arm on its own is never a few loose dots
    least = 0.62 if act == GRAB else 0.55 if alone or act < 0 else 0.25
    flesh = np.maximum((least + 0.85 * pulse + 0.25 * st["squeeze"] * (act >= 0)) * much, slam * (act != INK))
    marks = core * (1 - warn) + ring * warn
    hot = body * body2
    rgb += red * (body * (1 - marks) * (1 - hot) * flesh * alive)[:, None]
    if far2 is not None:
        run2 = nerve(st, np.minimum(far2, 15)) * body2
        second = c["ink"] + (c["raw"] - c["ink"]) * warn
        rgb += second * (body2 * (1 - marks2) * (1 - hot) * (0.25 + 0.75 * run2) * (act != INK) * alive)[:, None]
    glow = c["sucker"] * (1 - warn) + c["ring"] * warn
    rgb *= s.light
    show = s.hero_light * alive * k["suckers"]
    rgb += glow * (marks * np.maximum((0.16 if act >= 0 else 0.32) + 1.1 * pulse, slam) * show)[:, None]
    extra = np.maximum(np.maximum(thin * ((0.6 if act >= 0 else 1.0) + 0.9 * max(st["crack"], h.level)), bead * 0.9), hot)
    if far2 is not None:
        extra = np.maximum(extra, marks2 * (0.16 + run2))
    rgb += c["sucker"] * (extra * show)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
    f.light("grab", red, 0.3 + 0.7 * st["squeeze"])
