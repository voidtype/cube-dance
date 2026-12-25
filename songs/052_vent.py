"""A person pacing a cell. He is the hero: an upright block of warm light who takes one hard step along the
floor for each drum, turns at the wall and paces back. He only ever walks part of the floor and never closes the lap.

The cold light is one lamp outside. It throws the shadows of the bars over the far side of the cell, so the
frame breaks into hard dashes that slide and stretch as the lamp moves, and he cuts his own shadow in them.
Intro: him, one edge, then a thin strip of barred light. Breakdown: he sits in a corner and breathes while the
window's light creeps round. As the next drop nears he gets up and his steps halve and halve again.
Drop: the cell door, a rack of white bars, slides through the cube and clangs shut. He runs, and every snare
throws the lamp to another wall. Every eight bars the door slides again and the cell has tipped over, so his floor
is a wall or the ceiling, or he is only a hole in the light, or the walls close in on him.
Second drop: rust, and there are two of him who never meet. If a drop runs past
thirty-two bars a second lamp comes on, and only the places both sets of bars let through are bright.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rockwell - Isolation Ritual - 01 - Vent", "artist": "", "bpm": 175, "seconds": 268}
SWATCHES = {"lamp": "#bfe6ff", "steel": "#1c5f8c", "skin": "#ff8a2e", "rust": "#ff2a0a"}
ROOM = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)], np.float32) * 0.95


def setup(cube):
    g = Place(cube)
    # The cell four ways up: (along, height over the floor 0-2, across)
    ways = [(g.x, g.y + 1, g.z), (g.y, g.x + 1, g.z), (g.z, 1 - g.y, g.x), (g.x, 1 - g.z, g.y)]
    return {"hero": Hero("drums"), "score": Score(), "ways": [tuple(v.astype(np.float32) for v in w) for w in ways],
            "way": 0, "walk": 0.0, "goal": 0.0, "dir": 1, "prints": [], "lamp": 0.6, "lamp_to": 0.6,
            "door": 99.0, "scene": 0, "gap": 9.0, "half": 0, "wall": 0.0, "crouch": 0.0, "flare": 0.0, "clock": 0.0}


def floor_spot(t):
    """A place on the walk round the floor, where 1 is one wall."""
    t = (t + 1) % 4
    i = int(t)
    return ROOM[i] + (ROOM[i + 1] - ROOM[i]) * (t - i)


def bars(u, h, v, lamp, wide, count, low, high):
    """Light through a barred window: hard dashes on the far side from a lamp at this angle."""
    a, b = np.cos(lamp), np.sin(lamp)
    deep, side = 2.3 - (u * a + v * b), v * a - u * b
    fan = side / deep
    rise = h / np.maximum(deep, 0.2)
    lit = (deep > 2.0) & (np.abs(fan) < wide) & (rise > low) & (rise < high)
    return lit & ((fan * count) % 1.0 < 0.56), fan, deep


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    s = st["score"].follow(f, st["hero"])
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["prints"].clear()
        st.update(door=99.0, scene=0, way=0, half=0, goal=0.3, walk=0.3, dir=1, wall=0.0)
    alive = min(1.0, 9 * f.energy)
    storm, act = s.storm, max(1, s.drops)
    raging = storm > 0.45
    scene = s.scene % 4 if raging else 0

    # --- the door, and the cell tipping over behind it
    if s.drop or raging and s.scene != st["scene"]:
        st["door"] = 0.0
        if not s.drop:
            st["way"] = (st["way"] + 1) % 4
            st["prints"].clear()
    st["scene"] = s.scene
    if not raging and s.calm > 4:
        st["way"] = 0
    st["door"] += beats
    u, h, v = st["ways"][st["way"]]

    # --- his steps: one a drum, two a beat when he runs, more and more of them before a drop
    st["gap"] += beats
    st["clock"] += beats
    rate = 0
    if s.calm > 4 and (s.togo < 32 or ear.lift > 0):
        rate = 1 if s.togo > 16 else 2 if s.togo > 8 else 4
    elif raging:
        rate = 2
    half = int(st["clock"] * rate) if rate else 0
    heard = ear.kick or ear.snap or ear.beat
    step = alive > 0.2 and ((heard and st["gap"] > 0.4 and (s.calm < 4 or rate)) or rate and half != st["half"] and st["gap"] > 0.2)
    st["half"] = half
    reach = 3.0 if raging else 1.0 if s.opened < 64 and not s.drops else 2.0
    if step:
        st["gap"] = 0.0
        st["prints"] = st["prints"][-7:] + [[0.0, st["goal"]]]
        st["goal"] += st["dir"] * (0.25 if raging else 1 / 6)
        if not 0.02 < st["goal"] < reach - 0.02:  # the wall. Turn round.
            st["goal"] = float(np.clip(st["goal"], 0, reach))
            st["dir"] = 1 if st["goal"] < 0.5 else -1
            st["wall"] = 1.0
    st["walk"] += (st["goal"] - st["walk"]) * (1 - np.exp(-beats / 0.09))
    st["wall"] *= np.exp(-beats / 0.5)
    sitting = s.calm > 8 and not rate
    st["crouch"] += (sitting - st["crouch"]) * (1 - np.exp(-beats / 1.5))
    if sitting:
        st["goal"] = float(round(st["goal"]))

    # --- the lamp
    if ear.snap and raging and st["gap"] < 9:
        turn = np.pi / 2 if act % 2 else -np.pi / 2
        if abs(st["lamp_to"] - st["lamp"]) < 0.4:
            st["lamp_to"] += turn
    st["lamp_to"] += beats * (0.035 if raging else 0.05)
    st["lamp"] += (st["lamp_to"] - st["lamp"]) * (1 - np.exp(-beats / 0.16))
    st["flare"] = max(ear.thump, st["flare"] * np.exp(-beats / 0.6))
    lamp = st["lamp"]
    warm = c["rust"] if act == 2 and raging else c["lamp"]
    cold = c["steel"] if not (act == 2 and raging) else c["rust"] * 0.8

    me = floor_spot(st["walk"])
    calm = s.drive < 0.5
    wide = (0.95 if act == 2 else 0.62) if raging else 0.20 if calm else 0.13 + 0.17 * min(1, s.opened / 96)
    count = 7.0 if raging else 13.0
    lit, fan, deep = bars(u, h, v, lamp, wide, count, -1.0, 0.45 if raging else 0.8)
    crossed = raging and s.scene // 4 % 2 == 1 or act >= 3 and raging
    if crossed:  # a second lamp going the other way. Only what both reach is bright.
        other, _, _ = bars(u, h, v, 2.2 - lamp, 0.8, 6.0, -1.0, 0.9)
        both = lit & other
        glow = both + 0.12 * (lit ^ other)
    else:
        glow = lit.astype(np.float32)
    # He stands in the light, and his shadow falls on the wall behind him
    a, b = np.cos(lamp), np.sin(lamp)
    my_deep = 2.3 - (me[0] * a + me[1] * b)
    shade = (np.abs(fan - (me[1] * a - me[0] * b) / my_deep) < 0.11) & (deep > my_deep - 0.1)
    glow = glow * ~shade
    level = ((0.65 if act == 2 else 0.35) + 0.65 * st["flare"]) if raging else 0.75 if calm else 0.25 + 0.3 * st["flare"]
    if not calm and not raging and s.opened < 32 and not s.drops:
        level *= 0.0  # at first there is only him

    floor = h < 0.2
    hole = raging and scene == 2
    if hole:  # he's only the gap in a lit floor
        near = np.maximum(np.abs(u - me[0]), np.abs(v - me[1]))
        rgb += warm * (floor * (near > 0.42) * (0.55 + 0.35 * st["flare"]))[:, None]
        rgb += cold * (glow * ~floor * level * 0.6)[:, None]
    else:
        tone = cold + (warm - cold) * (0.25 + 0.75 * level)
        rgb += (glow * level * alive)[:, None] * tone
    if raging and scene == 3:  # ceiling and floor close in, a notch a beat, then spring back
        notch = (ear.beats % 8 + 1) / 8
        shut = 0.08 + 0.80 * notch
        jaw = np.abs(np.abs(h - 1) - (1 - shut)) < 0.075
        rgb *= (np.abs(h - 1) < 1 - shut)[:, None] * 0.75 + 0.05
        rgb += warm * (jaw * 1.0)[:, None]

    # --- the door: seven bars slide across, overshoot, clang, and are gone
    d = st["door"]
    if d < 6:
        slide = min(d / 1.0, 1.0)
        at = -1.5 * (1 - slide) ** 2 + 0.10 * np.exp(-max(0, d - 1) * 2) * np.sin(max(0, d - 1) * 14)
        rack = (np.abs((u - at) * 3.0 % 1.0 - 0.5) < 0.2) & (u < at + 1.1)
        hold = 1.0 if d < 2 else np.exp(-(d - 2) / 0.9)
        rgb *= 1 - 0.92 * hold
        rgb += (c["rust"] if act == 2 else c["lamp"]) * (rack * hold * (1.0 if d < 1.3 else 0.75))[:, None]
    rgb *= s.light

    # --- him, on top of it all
    who = [(st["walk"], c["skin"])]
    if raging and act >= 2:
        who.append((st["walk"] + 2.0, c["skin"] if act > 2 else c["lamp"]))
    breath = 0.55 + 0.45 * np.sin(st["clock"] * np.pi / 8) ** 2
    tall = (1.25 - 0.75 * st["crouch"]) * (0.9 + 0.1 * breath)
    power = alive * s.hero_light * (1 - st["crouch"] * (1 - 0.7 * breath))
    # Footprints cool behind him
    if not hole:
        for one in st["prints"]:
            one[0] += beats
            spot, fade = floor_spot(one[1]), np.exp(-one[0] / 1.1)
            if fade > 0.04:
                foot = (np.abs(u - spot[0]) < 0.10) & (np.abs(v - spot[1]) < 0.10) & (h < 0.14)
                rgb[foot] = np.maximum(rgb[foot], c["rust"] * (0.7 * fade * power))
    for t, tint in who:
        spot = floor_spot(t)
        body = (np.abs(u - spot[0]) < 0.16) & (np.abs(v - spot[1]) < 0.16) & (h < tall)
        if hole:
            rgb[body] *= 0.0
            continue
        land = 0.75 + 0.5 * np.exp(-st["gap"] / 0.25)
        rgb[body] = tint * (land * power)
    if st["wall"] > 0.03 and not hole and not calm:  # the wall he turned at rings for a moment
        spot = floor_spot(round(st["goal"]))
        post = (np.abs(u - spot[0]) < 0.2) & (np.abs(v - spot[1]) < 0.2) & (h >= tall)
        rgb[post] += c["lamp"] * (0.7 * st["wall"] * power)
    np.clip(rgb, 0, 1, out=rgb)
