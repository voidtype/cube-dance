"""One long arm lives on this frame. It has a thin tip that feels its way, wet red flesh, and a row
of suckers on its inner side. The growling bass is its nerve: every note leaves the tip and runs
back down the arm, sucker by sucker.

Intro: only a tip in the dark, reaching a little further along a post with each note, then recoiling.
Breakdown: the flesh goes dark and the suckers drift, while a thin sheet of deep water tilts past.
Before a drop it curls up small in one corner. The drop is the grab: it lashes out and shuts round a
whole side of the cube, squeezes, lets go and seizes another side every bar. Then it hunts, cracking
like a whip; then it winds round all four posts and tightens; then it squirts ink, and is only a
black shape and its suckers against lit water.
Second drop: the skin changes to a warning, yellow with electric blue rings, and it starts by
strangling the cube.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin, slab, turned

API = 1
SONG = {"title": "Tentacle", "artist": "Culprate", "bpm": 140, "seconds": 236}
SWATCHES = {"flesh": "#b00828", "sucker": "#ffc890", "water": "#009c86", "warning": "#ffb000", "ring": "#0a48ff"}
KNOBS = {"length": Knob(1.0, 0.5, 1.5), "suckers": Knob(1.0, 0.3, 1.4)}
PADS = {"grab": Pad("fire", "flesh"), "ink": Pad("hold", "water"), "warn": Pad("toggle", "warning")}
SPACING = 3  # suckers on each edge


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
            "legs": [(0, 2, 0)], "axes": [2], "head": 0.3, "goal": 0.4, "long": 0.8, "notes": 0,
            "past": np.zeros(96, np.float32), "clock": 0.0, "crack": 0.0, "squeeze": 0.0,
            "wind": 0.0, "tight": 1.0, "skin": 0.0, "tilt": 0.0, "grabs": 0, "beats": 0.0}


def grow(st, curl):
    """Add the next edge. Curling keeps to two directions, which closes a square round one side."""
    a, b, k = st["legs"][-1]
    ax = st["axes"]
    if curl and k % 4 != 3 and len(ax) > 1 and ax[-2] != ax[-1]:
        turn = ax[-2]
    else:  # leave the plane it was in
        turn = next(d for d in (4, 2, 1) if d != ax[-1] and (len(ax) < 2 or d != ax[-2]))
    st["axes"] = ax[-3:] + [turn]
    st["legs"].append((b, b ^ turn, k + 1))


def nerve(st, far):
    """How hard the bass was playing when the pulse that's now this far from the tip set off."""
    return np.interp(far * 6.0, np.arange(96), st["past"])


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else 1
    if f.discontinuity:
        st["past"][:] = 0
        st["goal"] = st["head"]
    st["beats"] += beats
    fall = np.exp(-beats / 0.35)
    st["crack"] *= fall
    st["squeeze"] = 1.0 if ear.beat else st["squeeze"] * np.exp(-beats / 0.6)
    st["clock"] += beats * 16
    steps = int(st["clock"])
    st["clock"] -= steps
    if steps:
        past = np.roll(st["past"], min(steps, 95))
        past[:min(steps, 95)] = h.level * (1.0 if h.on else 0.35)
        st["past"] = past
    st["past"][0] = max(st["past"][0], h.level if h.note else 0)

    storm = s.storm > 0.5 and s.drops > 0
    act = ((0, 1, 2, 3) if s.drops < 2 else (2, 0, 3, 1))[s.scene % 4] if storm else -1
    if f.pad["ink"].held:
        act = 3
    waiting = not storm and (s.togo < 8 or s.light < 0.9)
    floating = not storm and s.drive < 0.5
    st["skin"] += (float(s.drops >= 2) - st["skin"]) * (1 - np.exp(-beats / 0.5))
    warn = 1.0 if f.pad["warn"].active else st["skin"]

    # --- what the arm wants to do ---------------------------------------------
    curl = act in (0, 3)
    grab = s.drop or f.pad["grab"].pressed or act in (0, 3) and ear.beat and s.since > 2 and ear.beats % 4 == 0
    if grab:  # to the end of the next square, so that it closes on a whole side
        st["goal"] = 4.0 * (np.floor(st["goal"] / 4 + 0.01) + (2 if s.drop else 1))
        st["crack"] = 1.0
        st["grabs"] += 1
    elif act == 1 and ear.beat:
        st["goal"] += 2.0 if ear.beats % 4 == 2 else 1.0
        st["crack"] = 1.0 if ear.beats % 4 == 2 else 0.5
    elif act < 0:
        if h.note and not waiting:
            st["goal"] += 0.22
            st["crack"] = max(st["crack"], 0.6)
        st["goal"] += beats * (0.05 if waiting else 0.09)
    st["goal"] = min(st["goal"], st["head"] + 9)
    reach = 1 - np.exp(-beats / (0.28 if act >= 0 else 0.45))
    st["head"] += (st["goal"] - st["head"]) * reach * way
    want = (3.98 if curl else 2.4 if act == 1 else 0.45 if waiting else 2.6 if floating and s.opened > 8
            else min(1.7, 0.7 + s.opened / 64))
    st["long"] += (want * k["length"] - st["long"]) * (1 - np.exp(-beats / (0.3 if act >= 0 else 2.0)))
    # Feeling about: the tip never quite keeps still
    twitch = 0.05 * np.sin(st["beats"] * 1.9) + 0.03 * np.sin(st["beats"] * 4.3)
    head, length = st["head"] + twitch * (0.3 if curl else 1.0), st["long"]
    while st["legs"][-1][2] < head + 1:
        grow(st, curl)
    st["legs"] = [leg for leg in st["legs"] if leg[2] + 1 > head - length - 0.5]

    # --- lay it along the frame -------------------------------------------------
    n = f.cube.n
    if act == 2:  # wound round all four posts, tighter each beat of the bar
        st["wind"] += way * beats * 0.10
        tight = 1.25 + 0.3 * (ear.beats % 4)
        st["tight"] += (tight - st["tight"]) * (1 - np.exp(-beats / 0.15))
        coil = g.up * st["tight"] - g.around + st["wind"]
        off = np.abs(coil % 1.0 - 0.5)
        wide = 0.17 * st["tight"] / 1.6 * (1 + 0.15 * st["squeeze"])
        body = np.clip((wide - off) * 40, 0, 1)
        turn = np.floor(coil)
        far = np.maximum(0, (g.around - st["wind"] * 0.5) % 1.0 * 4 + 1.0)
        dot = np.abs(coil % 1.0 - 0.5) / wide
        dot = np.where(g.post, dot, np.abs((g.around * 20 + turn * 0.5) % 1.0 - 0.5) * 2)
        core, ring = body * (dot < 0.42), body * (dot > 0.30) * (dot < 0.72)
        thin = np.zeros(n)
    else:
        far = np.full(n, 99.0)
        for a, b, i in st["legs"]:
            idx, along = f.cube.route(a, b)
            d = head - (i + along)
            d = np.where((d >= 0) & (d < length), d, 99.0)
            far[idx] = np.minimum(far[idx], d)
        body = (far < 90).astype(float)
        body *= np.where(st["inner"], 1.0, np.clip((far - 0.12) * 12, 0, 1))  # a thin tip
        dot = np.abs((far * SPACING) % 1.0 - 0.5) * 2
        # They shrink towards the tip, as they do on a real one
        big = 0.30 + 0.28 * np.clip(far, 0, 1)
        core = body * st["inner"] * (dot < big)
        ring = body * (dot > 0.30) * (dot < 0.80)
        thin = body * np.clip((0.16 - far) * 25, 0, 1)

    pulse = np.where(body > 0, nerve(st, np.minimum(far, 15)), 0)
    alive = 0.35 + 0.65 * min(1.0, 3 * f.energy)
    # --- the water ---------------------------------------------------------------
    st["tilt"] += way * beats * (0.10 if act == 3 else 0.035)
    if act == 3 or floating and s.opened > 8:
        sheet = turned(f.cube.xyz, 0.6 + st["tilt"], 0.75 * np.sin(st["tilt"] * 1.3) + 0.4,
                       at=(0, 0.35 * np.sin(st["tilt"] * 2.1), 0))
        if act == 3:
            lit = inside(slab(sheet, 0.62), 0.03) * (0.45 + 0.25 * st["squeeze"])
        else:
            lit = skin(slab(sheet, 0.0), 0.11) * 0.55
        rgb += c["water"] * (lit * (1 - body) * alive)[:, None]

    # --- flesh and suckers, all of it driven by the bass running down the arm ------------
    red = c["flesh"] + (c["warning"] - c["flesh"]) * warn
    flesh = (0.30 + 0.75 * pulse + 0.25 * st["squeeze"] * (act >= 0)) * (0.0 if act == 3 else 0.25 if floating else 0.85)
    marks = core * (1 - warn) + ring * warn
    rgb += red * (body * (1 - marks) * flesh * alive)[:, None]
    glow = c["sucker"] * (1 - warn) + c["ring"] * warn
    rgb *= s.light
    show = s.hero_light * alive * k["suckers"]
    rgb += glow * (marks * (0.28 + 1.0 * pulse) * show)[:, None]
    rgb += c["sucker"] * (thin * (0.45 + 0.9 * max(st["crack"], h.level)) * show)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
    f.light("grab", red, 0.3 + 0.7 * st["squeeze"])
