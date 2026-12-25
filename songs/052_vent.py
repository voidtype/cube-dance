"""A person pacing a cell. He is the hero: an upright block of warm light who takes one hard step along the
floor for each drum, turns at the wall and paces back. He only ever walks part of the floor and never closes the lap.

The cold light is one lamp outside. It throws the shadows of the bars over the far side of the cell, so the
frame breaks into hard dashes that slide and stretch as the lamp moves, and he cuts his own shadow in them.
Intro: him, one edge, then a thin strip of barred light. A kick is a step, and on a snare he throws himself at the
ceiling. Breakdown: he sits in a corner and breathes while a slot of blue light climbs the walls and sinks again.
As the next drop nears he gets up, his steps halve and halve again, and the window narrows to nothing.
First drop: the cell door, a rack of white bars, slams across the cube, holds, and is dragged back in jerks. He runs,
and every snare throws the lamp to another wall. Every eight bars half a door passes through and the cell has tipped
over, so his floor is a wall or the ceiling, or he is only a hole in the light, or the walls close in on him.
Two solid bars stay standing at opposite corners, and swap for the other two every eight beats.
Second drop: a rust door from the side and a white portcullis from above, gold where they cross. Two of him now,
who never meet, and the window has crossbars.
Third drop: the door is off its hinges. It tumbles through the cube a notch a drum, and burns amber wherever it
passes close to him. A splinter of it goes on tumbling through the chorus.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Rockwell - Isolation Ritual - 01 - Vent", "artist": "", "bpm": 175, "seconds": 268}
SWATCHES = {"lamp": "#bfe6ff", "steel": "#1c5f8c", "skin": "#ff8a2e", "rust": "#ff2a0a", "gold": "#ffc02e"}
ROOM = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)], np.float32) * 0.95


def setup(cube):
    g = Place(cube)
    # The cell four ways up: (along, height over the floor 0-2, across)
    ways = [(g.x, g.y + 1, g.z), (g.y, g.x + 1, g.z), (g.z, 1 - g.y, g.x), (g.x, 1 - g.z, g.y)]
    return {"hero": Hero("drums"), "score": Score(), "ways": [tuple(v.astype(np.float32) for v in w) for w in ways],
            "room": np.stack((g.x, g.y, g.z), 1).astype(np.float32), "raging": False, "slam": 0, "leap": 0.0,
            "tumble": 0.0, "still": 9.0, "tumble_to": 0.0, "way": 0, "walk": 0.0, "goal": 0.0, "dir": 1, "prints": [], "lamp": 0.6, "lamp_to": 0.6,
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


def rack(v, wide=0.2):
    """Seven bars, the outer two on the posts."""
    return np.abs(((v - 0.93) * 3.226 + 0.5) % 1.0 - 0.5) < wide


def jerk(beats):
    """0 to 1 in three beats, in six hard pulls."""
    n = np.floor(max(0.0, beats) * 2)
    return min(1.0, (n + min(1.0, (max(0.0, beats) * 2 - n) * 4)) / 6)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    s = st["score"].follow(f, st["hero"])
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["prints"].clear()
        st.update(door=99.0, scene=0, way=0, half=0, goal=0.3, walk=0.3, dir=1, wall=0.0, raging=False, slam=0, leap=0.0)
    alive = min(1.0, 9 * f.energy)
    storm, act = s.storm, max(1, s.drops)
    raging = st["raging"] = storm > (0.62 if st["raging"] else 0.72)
    scene = s.scene % 4 if raging else 0

    # --- the door, and the cell tipping over behind it
    if s.drop or raging and s.scene != st["scene"]:
        st["door"], st["slam"] = 0.0, min(act, 3) if s.drop else 0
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

    # A snare: he throws himself at the ceiling
    st["leap"] = 1.0 if ear.snap and alive > 0.2 and s.calm < 4 else st["leap"] - beats / 0.7
    st["still"] += beats
    if (ear.kick or ear.snap) and st["still"] > 0.9:
        st["still"] = 0.0
        st["tumble_to"] += 0.30
    st["tumble"] += (st["tumble_to"] - st["tumble"]) * (1 - np.exp(-beats / 0.12))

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
    wide = (0.95 if act == 2 else 0.75) if raging else 0.20 if calm else 0.13 + 0.17 * min(1, s.opened / 96)
    count = 7.0 if raging else 13.0
    low, high = -1.0, 0.8
    if calm:  # a slot of light climbs the walls and sinks again
        low = 0.62 * (0.5 - 0.5 * np.cos(st["clock"] * np.pi / 32)) - 0.02
        high, wide = low + 0.26, 0.5
    closing = s.togo < 16 and not raging
    if closing:  # the window narrows to nothing before a drop
        wide *= np.clip((s.togo - 1.5) / 12, 0, 1)
    lit, fan, deep = bars(u, h, v, lamp, wide, count, low, high)
    if raging and act == 2:  # crossbars
        lit &= (h * 2.5 + 0.2) % 1.0 < 0.7
    splinter = raging and act >= 3 and scene % 2 == 0
    crossed = raging and not splinter and (s.scene // 4 % 2 == 1 or act >= 3)
    if crossed:  # a second lamp going the other way. Only what both reach is bright.
        other, _, _ = bars(u, h, v, 2.2 - lamp, 0.8, 6.0, -1.0, 0.9)
        lit, other = lit & (np.abs(fan) < 0.5), other & (h < 1.4)  # keep some of the cell dark
        both = lit & other
        glow = both + 0.35 * (lit ^ other)
    else:
        glow = lit.astype(np.float32)
    # He stands in the light, and his shadow falls on the wall behind him
    a, b = np.cos(lamp), np.sin(lamp)
    my_deep = 2.3 - (me[0] * a + me[1] * b)
    shade = (np.abs(fan - (me[1] * a - me[0] * b) / my_deep) < 0.11) & (deep > my_deep - 0.1)
    glow = glow * ~shade
    level = (0.70 + 0.30 * st["flare"]) if raging else 0.85 if calm else 0.25 + 0.3 * st["flare"]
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
        if calm:
            tone = c["steel"] * 1.3
        if crossed:  # one lamp alone is plain blue or rust, both together are white
            tone = np.where(both[:, None], warm, cold * 1.7)
        if not splinter:
            rgb += (glow * level * alive)[:, None] * tone
    if raging and not splinter:  # two solid bars stay standing, corner to corner. Every eight beats the other two
        pair = 1 if ear.beats // 8 % 2 else -1
        stand = (np.abs(u) > 0.76) & (np.abs(v) > 0.76) & (u * v * pair > 0) & (h > 0.2)
        rgb[stand] = (c["rust"] if act == 2 else c["lamp"]) * ((0.75 + 0.25 * st["flare"]) * alive)
    if raging and scene == 3:  # ceiling and floor close in, a notch a beat, then spring back
        notch = (ear.beats % 8 + 1) / 8
        shut = 0.08 + 0.80 * notch
        jaw = np.abs(np.abs(h - 1) - (1 - shut)) < 0.075
        rgb *= (np.abs(h - 1) < 1 - shut)[:, None] * 0.75 + 0.05
        rgb += warm * (jaw * 1.0)[:, None]

    # --- the doors
    d, slam = st["door"], st["slam"]
    if slam == 0 and d < 2.5:  # between scenes half a door goes straight through and out
        at = -1.6 + 1.5 * d
        leaf = np.abs(u - at) < 0.5
        rgb[leaf] = 0.0
        rgb[leaf & rack(u)] = warm  # its bars stay put, so nothing flickers as it passes
    elif slam == 1 and d < 6:  # it slams, holds, and is dragged back in jerks
        edge = 0.1 + 1.1 * min(1.0, d / 0.35) - 2.4 * jerk(d - 2.5)
        rgb[u < edge] = 0.0
        rgb[rack(u) & (u < edge)] = c["lamp"]
    elif slam == 2 and d < 6:  # one from the side, one from above, gold where they cross
        edge = 0.1 + 1.1 * min(1.0, d / 0.35) - 2.4 * jerk(d - 2.5)
        side, top = u < edge, h - 1 > -edge
        rgb[side | top] = 0.0
        one, two = rack(u, 0.17) & side, rack(h - 1, 0.17) & top
        rgb[one] = c["rust"]
        rgb[two] = c["lamp"]
        rgb[one & two] = c["gold"]
    if splinter or slam == 3 and d < 6:  # off its hinges
        turn = st["tumble"]
        p = turned(st["room"], turn, 0.5 + 0.37 * turn, 0.8)
        whole = 1.8 - 1.2 * jerk(d - 2.5) if slam == 3 else 0.6
        plank = (np.abs((p[:, 1] * 2.2) % 1.0 - 0.5) < 0.22) & (np.abs(p[:, 0]) < whole)
        close = (u - me[0]) ** 2 + (v - me[1]) ** 2 + (h - 0.5) ** 2 < (1.1 + 0.15 * st["flare"]) ** 2
        power = 1.0 if d < 2.5 and slam == 3 else 0.75 + 0.25 * st["flare"]
        rgb[plank & ~close] = c["lamp"] * power
        rgb[plank & close] = c["skin"]
    if closing:
        rgb *= np.clip((s.togo - 1.0) / 2, 0, 1)
    rgb *= s.light

    # --- him, on top of it all
    who = [(st["walk"], c["skin"])]
    if raging and act >= 2:
        who.append((st["walk"] + 2.0, c["skin"] if act > 2 else c["lamp"]))
    breath = 0.55 + 0.45 * np.sin(st["clock"] * np.pi / 8) ** 2
    tall = (1.25 - 0.75 * st["crouch"]) * (0.9 + 0.1 * breath)
    if st["leap"] > 0:
        tall = 2.2
    if closing and s.togo < 1:  # gone, for one beat
        alive = 0.0
    power = alive * s.hero_light * (1 - st["crouch"] * (1 - 0.95 * breath))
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
        body = (np.abs(u - spot[0]) < 0.21) & (np.abs(v - spot[1]) < 0.21) & (h < tall)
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
