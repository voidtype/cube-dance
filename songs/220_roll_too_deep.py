"""An ocean trench where huge black swells turn over and over with purple light caught underneath.

The bass is the hero: every bass note heaves the water round by part of a turn, and the light jumps
from one roller to the other. The water itself is never lit, only the crescent trapped inside.
Intro and verses: one blue thread of surface on half the cube while a single solid swell full of
caught light walks round the frame, then violet under the whole surface, then two swells
that burn white where they cross. Breakdown: the deep. One cold green lantern swims alone in the
dark and glows with the voice, then others come to meet it. Between choruses the sea is sucked out
to the floor, and if it's long enough it climbs back up, tilting.
Each drop is a different disaster, foam-white on its first beat: a breaker over the top, two walls
that collide, the trench splitting open, a maelstrom, the surface falling in, a depth charge in one
corner. The rollers that follow go on from it: barrels, a corkscrew, two that cross, a fall, a
whirlpool against another, a bubble ring climbing through a barrel. From the third drop on, spray
is thrown along the frame with each bass note.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score, Walkers, donut, inside

API = 1
SONG = {"title": "Roll Too Deep (feat. Subsonic)", "artist": "Sub Focus, Subsonic", "bpm": 174, "seconds": 226}
SWATCHES = {"abyss": "#1238ff", "violet": "#6a10ff", "caught": "#c226ff", "foam": "#f0d4ff", "lantern": "#1effb4"}
R = 1.55       # radius of a barrel, metres
REACH = 3.1    # how far out a barrel goes before it comes round again


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    return {"hero": Hero("bass"), "voice": Hero("voice", 350, 1200), "score": Score(), "at": Place(cube),
            "x": x, "y": y, "z": z, "round": np.arctan2(z, x), "xyz": cube.xyz.astype(np.float32),
            "blast": np.sqrt(np.square(cube.xyz - np.array([1.3, -1.3, 1.3])).sum(axis=1)).astype(np.float32),
            "spray": Walkers(cube, 3), "throw": 0.0, "side": 0.0, "lean": 0.0, "held": 9.0, "ebb": 0.0,
            "raging": False, "turn": 0.0, "goal": 0.0, "swim": 0.0, "heat": 0.0, "deep": 0.0}


def roller(across, y, along, turn, twist=0.0):
    """A roller seen end on. Gives its caught light, the foam lip, and the whole dark barrel."""
    where = (turn / 2.0 + 0.5) % 1.0 * 2 * REACH - REACH      # two turns to cross
    u = across - where
    spin = -TAU * turn - np.pi / 2 + twist * along
    away = np.hypot(u, y)
    body = away - R
    # The hollow is a smaller barrel pushed off centre. What's left of the big one is a crescent.
    hollow = np.hypot(u + 0.95 * np.cos(spin), y + 0.95 * np.sin(spin)) - R * 0.98
    moon = np.maximum(body, -hollow)
    tip = (np.arctan2(y, u) - spin + 0.95 + np.pi) % TAU - np.pi
    return inside(moon), inside(moon) * (np.abs(tip) < 0.2), body


def ease(v):
    v = min(max(v, 0.0), 1.0)
    return v * v * (3 - 2 * v)


def disaster(kind, p, st, x, z):
    """The drop. ``p`` is beats since it landed. Gives the foam and the coloured water behind it."""
    y = st["y"]
    go, thin = ease((p - 0.6) / 3.4), 1 - ease((p - 0.8) / 3.4)
    if kind == 0:      # a breaker comes over the top and down the far side
        angle = (np.arctan2(y + 0.9, z) + 0.6 * np.pi) % TAU - 0.6 * np.pi
        gone = angle - (0.62 - 1.9 * go)
        return inside(np.abs(gone - 0.6) - 0.15 - 0.27 * thin), inside(np.abs(gone - 1.45) - 0.35 * thin)
    if kind == 1:      # two walls with a slanting crest run at each other and burn where they pass
        a = np.maximum(np.abs(x - 1.15 + 2.3 * go) - 0.12 - 0.2 * thin, y - 0.75 - 0.5 * z)
        b = np.maximum(np.abs(z + 1.15 - 2.3 * go) - 0.12 - 0.2 * thin, y - 0.75 + 0.5 * x)
        return inside(a), inside(b)
    if kind == 2:      # the trench splits along the diagonal and the two sides are pushed apart
        d = np.abs(x + z) / 1.414
        gap, wall = 1.7 * go, 0.55 * thin + 0.12
        return inside(np.abs(d - gap) - wall * 0.75), inside(np.maximum(gap + wall * 0.75 - d, d - gap - wall * 1.3))
    if kind == 3:      # a maelstrom: two arms wound up the frame, half a turn round
        arm = (st["round"] - 0.9 * y - 3.4 * go) % np.pi
        wide = 0.3 + 0.8 * thin
        return inside(np.maximum(-arm, arm - wide)), inside(np.maximum(wide + 0.12 - arm, arm - wide - 0.42 * thin))
    if kind == 4:      # the surface falls in, one side first
        h = y + 0.45 * x + 0.25 * z - 0.25 + 2.3 * go
        return inside(np.maximum(-h, h - 0.3 - 0.75 * thin)), inside(np.maximum(h + 0.12, -h - 0.5 * thin))
    d = st["blast"] - 2.6 * go     # a depth charge in one corner
    return inside(np.maximum(d - 2.35, 2.35 - 2.35 * thin * thin - d)), inside(np.maximum(2.47 - d, d - 3.0))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    v = st["voice"].hear(f.audio, s.ear, f.dt, s.span)
    x, y, z = st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["goal"], st["heat"], st["throw"], st["ebb"] = st["turn"], 0.0, 0.0, 0.0
        st["raging"] = False

    # Each bass note heaves the water on, and it never quite stops
    st["goal"] += beats * (0.03 + 0.07 * s.storm)
    st["held"] += beats
    if h.note:
        st["goal"] += 0.07 + 0.09 * s.storm
        st["heat"] = 1.0
        st["throw"] = min(st["throw"] + 0.4, 0.8)
        if st["held"] > 0.9:       # the light jumps to the other roller
            st["side"], st["held"] = 1.0 - st["side"], 0.0
    st["goal"] = min(st["goal"], st["turn"] + 0.45)
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-beats / 0.45))
    st["lean"] += (st["side"] - st["lean"]) * (1 - np.exp(-beats / 0.12))
    st["heat"] *= np.exp(-beats / 0.7)
    st["swim"] += beats * (0.05 + 0.08 * v.level)
    st["deep"] += (float(s.calm > 4) - st["deep"]) * (1 - np.exp(-beats / 3))
    if st["turn"] > 400:
        st["turn"], st["goal"] = st["turn"] - 400, st["goal"] - 400
    # A chorus starts as soon as it's clear and lets go as soon as the weight does
    st["raging"] = s.since < 20 or s.storm > (0.75 if st["raging"] else 0.85)
    if st["raging"]:
        st["ebb"], st["deep"] = 0.0, st["deep"] * np.exp(-beats / 0.3)
    else:
        st["ebb"] += beats
    turn, heat, deep, ebb = st["turn"], st["heat"], st["deep"], st["ebb"]
    alive = min(1.0, 0.25 + 3 * f.energy)

    if not st["raging"]:
        bright, glow, foam = alive * (1 - 0.8 * deep), alive * (0.45 + 0.2 * h.level + 0.35 * heat) * (1 - 0.88 * deep), None
        if s.drops:
            # Sucked out to the floor, then climbing back with the whole sheet leaning over
            back = ease((ebb - 20) / 34)
            way = TAU * (turn * 0.25)
            top = 0.4 - 1.5 * ease(ebb / 7) + 1.75 * back + (0.12 + 0.5 * back) * (x * np.cos(way) + z * np.sin(way))
            line = inside(np.abs(top - y) - 0.13)
            hang = inside(np.abs(top - y - 0.45) - 0.11 - 0.2 * back - 0.12 * heat)
        else:
            act = min(s.opened // 32, 4)
            if act == 0:       # one thread of surface, on one side of the cube only
                top = 0.75 * np.sin(TAU * turn + z * 0.9)
                near = x + 0.4 * z > 0.1
                line = inside(np.abs(top - y) - 0.07) * near
                hang = inside(np.abs(top - y - 0.4) - 0.16 * heat) * near
                # and one solid swell walking round: a whole post of caught light, or a stretch of floor
                gone = np.abs((st["round"] - TAU * 0.6 * turn + np.pi) % TAU - np.pi)
                swell = inside(np.maximum(gone - 0.42, y - 0.75 - 0.25 * heat))
                line, hang = line * (1 - swell), hang * (1 - swell)
                rgb += (swell * max(alive, 0.7) * (0.75 + 0.25 * heat) * (1 - deep))[:, None] * c["caught"]
            else:
                ahead = (x, z, (x + z) * 0.75, z, x * 1.7)[act]
                top = 0.95 * np.sin(TAU * turn + ahead * 1.15) + 0.35 * np.sin(np.pi * turn + (x + z) * 0.6)
                line = inside(np.abs(top - y) - 0.07)
                hang = inside(np.abs(top - y - 0.55) - 0.1 - 0.05 * act - 0.16 * heat)
                if act >= 3:   # a second swell runs the other way, and they burn where they cross
                    other = 0.9 * np.sin(np.pi * turn - x * 1.3 + 1.0)
                    sheet = inside(np.abs(other - y) - 0.16)
                    foam = sheet * np.maximum(hang, line)
                    line = np.maximum(line, sheet * 0.8)
        rgb += (line * bright)[:, None] * c["abyss"]
        rgb += (hang * glow)[:, None] * c["violet"]
        if foam is not None:
            rgb += (foam * glow)[:, None] * c["foam"]
        rgb *= s.light
    else:
        nth = max(0, s.drops - 1)
        act = (nth * 2 + s.scene) % 6
        if nth % 6 > 2:            # the second time round the sea runs the other way
            x, z = z, -x
        cross = 0.0
        if act == 0:
            (a, la, _), (b, lb, _) = roller(z, y, x, turn), roller(z, y, x, turn + 1.0)
        elif act == 1:
            (a, la, _), (b, lb, _) = (roller(x, y, z, turn + k, 0.75) for k in (0.0, 1.0))
        elif act == 2:             # two barrels cross, white where one is inside the other
            (a, la, one), (b, lb, two) = roller(z, y, x, turn), roller(x, y, z, turn + 1.0)
            cross = inside(np.maximum(one, two)) * np.maximum(a, b)
        elif act == 3:             # rollers falling down the trench, two sides out of step
            half = np.where(x > 0, 0.0, 1.0)
            (a, la, _), (b, lb, _) = roller(-y, z, x, turn + half), roller(-y, z, x, turn + half + 1.0)
        elif act == 4:             # a whirlpool against another
            wide = 0.45 + 0.3 * heat
            one = (st["round"] - 0.9 * y - np.pi * turn) % np.pi - wide
            two = (st["round"] + 0.9 * y + np.pi * 0.5 * turn) % TAU - 0.9
            a, b = inside(one), inside(two)
            la, lb, cross = a * (one > -0.1), 0.0, a * b
        else:                      # a bubble ring climbs through a barrel
            a, la, one = roller(z, y, x, turn)
            lift = (turn * 0.5 % 1.0) * 3.8 - 1.9
            ring = donut(st["xyz"] - np.array([0, lift, 0], np.float32), 1.55, 0.42)
            b, lb = inside(ring), 0.0
            cross = b * inside(one)
        lean = st["lean"]
        glow = alive * (0.42 + 0.13 * h.level + 0.35 * heat)
        show = 1.0
        if s.drops and s.since < 4.5:
            show = ease((s.since - 2.2) / 2)
            foam, water = disaster(nth % 6, s.since, st, x, z)
            left = 1 - ease((s.since - 3) / 1.5)
            rgb += (foam * left)[:, None] * (c["foam"] + (c["caught"] - c["foam"]) * ease((s.since - 0.9) / 1.2))
            rgb += (water * (1 - foam) * left)[:, None] * c["caught" if s.since < 1.2 else "violet"]
        if show > 0:
            white = np.maximum(np.maximum(la, lb) * (0.4 + 0.5 * s.ear.thump), cross * (0.4 + 0.5 * heat))
            inks = [(c["abyss"] * (1 - lead) * 0.85 + c["caught"] * lead) * glow * show for lead in (1 - lean, lean)]
            inks.append(c["foam"] * alive * show)
            rgb += np.stack((a, b, white), axis=1).astype(np.float32) @ np.array(inks, np.float32)
        # Spray thrown along the frame by each bass note
        if s.drops > 2:
            step = st["throw"] * (1 - np.exp(-beats / 0.5))
            st["throw"] -= step
            st["spray"].move(step + 0.03 * beats)
            drops = st["spray"].light(0.13).max(axis=1)
            rgb *= (1 - drops * show)[:, None]
            rgb += (drops * alive * show * (0.5 + 0.5 * heat))[:, None] * c["foam"]
        rgb *= s.light

    # The lantern: alone over the sea floor, climbing a little when the voice does. The longer
    # it's deep, the more come to meet it, each one swimming higher and the other way
    if deep > 0.02:
        x, z = st["x"], st["z"]
        for i in range(3):
            here = float(np.clip((s.calm - 20 * i) / 6, 0, 1)) if i else 1.0
            if here <= 0:
                break
            way = TAU * (st["swim"] * (1, -1.5, 2)[i] + i / 3)
            fish = np.array([1.75 * np.cos(way), -1.3 + 1.0 * i + 0.9 * v.pitch * v.shine, 1.75 * np.sin(way)])
            fish = np.clip(fish, -1.3, 1.3)
            gap = np.sqrt((x - fish[0]) ** 2 + (y - fish[1]) ** 2 + (z - fish[2]) ** 2)
            lamp = np.clip(4 * (1 - gap / (0.62 + 0.35 * v.level)), 0, 1) * (0.7 + 0.3 * v.level)
            rgb += (lamp * here * deep * max(alive, 0.75) * s.hero_light)[:, None] * c["lantern"]
    np.clip(rgb, 0, 1, out=rgb)
