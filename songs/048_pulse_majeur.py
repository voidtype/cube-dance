"""Pulse Majeur: one huge ring, a slice through the whole cube, that breathes and passes through itself.

The ring lies across the cube's long diagonal, so on the frame it's a zigzag through six edges, with the
two far corners left black. It has two halves: majeur (vermilion) and mineur (sea green). Breathing in
pulls them apart towards opposite corners. Breathing out sends them back through each other, and only
where they overlap is there pale light. They come out on the other side with their places swapped.
  Heartbeat: a kick swells majeur (lub), and half a beat later mineur answers, smaller (dub).
  Hero: each stab is a thin white hoop, placed along the diagonal by its pitch, and its echo is a green
  hoop at the mirrored spot three quarters of a beat later. That's the second heartbeat.
  Intro: one short dash of the shut ring, alone. Every 8 beats the next of its six dashes wakes.
  Between the choruses it goes minor: half a green ring, and one red bead that runs round it.
  Breakdown: two long lines, one of each colour, run opposite ways round the ring and pass through each
  other, and every 32 beats the whole ring tips over onto another diagonal.
  Each drop is one pale solid with hard sides that tears open from its middle, and leads its own chorus:
    1  the shut ring, whose halves then collide every bar. One whole red edge and the green one opposite
       beat where they've left, and step round the ring every two beats
    2  two linked donuts
    3  twelve hearts, one on each edge, splitting towards the corners. A black ring now cuts the light
    4  two crossed rings that turn against each other, and every 16 beats they're one
"""
import numpy as np
from cube_dance.songkit import Hero, Score, donut, inside, turned

API = 1
SONG = {"title": "Pulse Majeur (Original Mix) www.electronicfresh.com", "artist": "Calabasa", "bpm": 128, "seconds": 412}
SWATCHES = {"majeur": "#ff2a12", "mineur": "#00b887", "both": "#ffe2b8", "vein": "#5a0626"}
POLE = 2.25  # metres from the middle to a corner
WAKING = np.array([1, 4, 0, 3, 5, 2])  # when each dash of the ring wakes up in the intro
ACTS = (0, 1, 0, 2), (1, 0, 2, 1), (2, 3, 0, 1), (3, 2, 0, 3, 1)  # the scenes of each chorus
DIAGONALS = np.array([[1, 1, 1], [1, 1, -1], [-1, 1, -1], [-1, 1, 1]], np.float32) / np.sqrt(3)


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    return {"hero": Hero("stab", 330, 1200), "score": Score(), "xyz": xyz,
            "mid": np.abs(xyz).min(axis=1),  # metres from the middle of its edge
            "breath": 0.0, "lub": 0.0, "dub": 0.0, "due": 9.0, "tip": 0.0, "axis": DIAGONALS[0].copy(),
            "hoops": [], "side": 1, "wild": False, "past": 0, "drops": 0}


def band(d, half):
    return inside(np.abs(d) - half, 0.02)


def chorus_number(track):
    """Which chorus of the song this is, if the deck knows the whole song. Otherwise None."""
    if not track or track.elapsed is None or len(track.phrases) < 4:
        return None
    count, was = 0, False
    for part in track.phrases:
        if part.time > track.elapsed + 0.3:
            break
        now = part.kind == "chorus"
        count, was = count + (now and not was), now
    return count


def swung(yaw):
    """The first diagonal, turned about the upright."""
    a, b = np.cos(yaw), np.sin(yaw)
    x, y, z = DIAGONALS[0]
    return np.array([a * x + b * z, y, a * z - b * x], np.float32)


def round_it(xyz, axis):
    """How far round the ring each light is, 0 to 6: a dash for each of the edges it crosses."""
    u = np.array([1, -1, 0], np.float32) / np.sqrt(2)
    u = u - axis * (u @ axis)
    u = u / max(1e-3, float(np.linalg.norm(u)))
    return np.arctan2(xyz @ np.cross(axis, u).astype(np.float32), xyz @ u.astype(np.float32)) * (3 / np.pi) % 6


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, xyz = s.ear, q["xyz"]
    beats = f.dt / s.span
    if f.discontinuity:
        q["hoops"].clear()
        q.update(breath=0.0, lub=0.0, dub=0.0, due=9.0)
        # With no list of the song's phrases, a jump keeps the choruses played, unless it's to the start
        first = f.track and f.track.phrase and f.track.phrase.kind == "intro"
        q["past"] = 0 if first else q["drops"]
    if f.discontinuity or s.drop:
        number = chorus_number(f.track)
        if number is not None:
            q["past"] = max(number, int(s.drop)) - s.drops
    drops = q["drops"] = q["past"] + s.drops
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1

    # --- the heart: lub on the kick, dub half a beat after
    q["lub"] *= np.exp(-beats / 0.30)
    q["dub"] *= np.exp(-beats / 0.22)
    was, q["due"] = q["due"], q["due"] + beats
    if ear.beat:
        q["lub"], q["due"], was = s.drive, 0.0, 0.0
    if was < 0.5 <= q["due"]:
        q["dub"] = 0.8 * s.drive
    lub, dub = q["lub"], q["dub"]

    # --- the breath, in beats. It leans towards the heard beat so the halves meet on one.
    playing = s.drive > 0.5
    q["breath"] += way * beats * (1.0 if playing else 0.25 + 0.5 * ear.lift)
    if s.drop:
        q["breath"] = 0.0
    elif ear.beat and playing:
        q["breath"] += 0.25 * (round(q["breath"]) - q["breath"])
    t = q["breath"]
    # A chorus, once there has been a drop. With no deck, a long steady beat counts as one too.
    q["wild"] = s.storm > (0.62 if q["wild"] else 0.75) and (drops or s.opened > 64)
    act = ACTS[(max(1, drops) - 1) % 4]
    scene = act[int(s.scene if s.since > 32 else 0) % len(act)] if q["wild"] else -1
    age = s.since if s.drops else 99.0

    # The diagonal it lies across. In the storm it swings to the next one each time the halves are shut.
    if scene >= 0:
        goal, quick = DIAGONALS[int((t + 1) // 8) % 4], 0.35
    elif playing:
        goal, quick = DIAGONALS[(s.opened // 32) % 4 if drops else 0], 1.0
    else:
        q["tip"] += way * beats / 32
        goal, quick = DIAGONALS[int(q["tip"] // 1) % 4], 1.5
    axis = q["axis"] + (goal - q["axis"]) * (1 - np.exp(-beats / quick))
    q["axis"] = axis = axis / max(1e-3, float(np.linalg.norm(axis)))
    along = xyz @ axis.astype(np.float32)

    if scene == 0:      # the halves fly out to opposite corners and back through each other, a bar a pass
        apart = 1.75 * np.sin(np.pi * t / 4)
        one = band(along - apart, 0.36 + 0.24 * lub)
        two = band(along + apart, 0.30 + 0.22 * dub)
        glow = 0.75 + 0.25 * lub, 0.55 + 0.45 * dub
    elif scene == 1:    # two linked donuts, each fattened by its own beat
        yaw = np.pi * t / 16
        one = inside(donut(turned(xyz, yaw, 0.6, 0.0, (0.55, 0, 0)), 1.55, 0.42 + 0.22 * lub))
        two = inside(donut(turned(xyz, yaw, 0.6 + np.pi / 2, 0.0, (-0.55, 0, 0)), 1.55, 0.38 + 0.22 * dub))
        glow = 0.60 + 0.40 * lub, 0.55 + 0.45 * dub
    elif scene == 2:    # every edge has a heart in the middle, which splits and runs to both corners
        run, late = 1.15 * ((t % 2) / 2) ** 1.4, 1.15 * (((t + 1) % 2) / 2) ** 1.4
        one = band(q["mid"] - run, 0.19 + 0.12 * lub) * (along > 0)
        two = band(q["mid"] - late, 0.17 + 0.12 * dub) * (along <= 0)
        glow = 0.7 + 0.3 * lub, 0.6 + 0.4 * dub
    elif scene == 3:    # two rings turn against each other. Every 16 beats they're one, all pale
        yaw = np.pi * (t / 16 + 0.25)
        one = band(xyz @ swung(yaw), 0.22 + 0.24 * lub)
        two = band(xyz @ swung(-yaw), 0.20 + 0.24 * dub)
        glow = 0.65 + 0.35 * lub, 0.55 + 0.45 * dub
    elif playing and not drops:   # intro: the shut ring wakes up a dash at a time
        awake = WAKING[np.rint(round_it(xyz, axis)).astype(int) % 6] <= s.opened // 8
        grown = min(1.0, s.opened / 64)
        one = band(along, 0.10 + 0.08 * grown + 0.26 * lub) * awake
        two = band(np.abs(along) - 0.62 - 0.3 * grown, 0.03 + 0.09 * dub) * awake * min(1.0, s.opened / 24)
        glow = 0.35 + 0.65 * lub, 0.9 * dub
    elif playing:       # between choruses it's minor: half a green ring, and a red bead running round
        place = round_it(xyz, axis)
        gap = np.abs((place - 0.75 * t + 3) % 6 - 3)
        one = band(along, 0.30 + 0.25 * lub) * inside(gap - 0.42, 0.02)
        two = band(along, 0.24 + 0.22 * dub) * (place < 3)
        glow = 1.0, 0.45 + 0.55 * dub
    else:               # breakdown: two long lines run opposite ways round the ring, through each other
        place, long = round_it(xyz, axis), 0.55 + 0.25 * ear.lift
        ring = band(along, 0.78)
        one = ring * inside(np.abs((place - 0.9 * t + 3) % 6 - 3) - long, 0.02)
        two = ring * inside(np.abs((place + 0.9 * t) % 6 - 3) - long, 0.02)
        glow = 0.8, 0.9

    both = one * two
    pale, vein = both * 1.1, 0 * both
    # A dark red vein trails what majeur has just left, along the ring's own zigzag
    if scene == 0:
        vein = band(along, 0.75) * (1 - one) * (1 - two) * 0.30 * lub
        # and one whole edge of each colour, facing each other, beats where the halves aren't
        place, step = round_it(xyz, axis), (t + 0.25) // 2
        left = band(along, 0.78) * (1 - one) * (1 - two)
        red_edge = left * (np.abs((place - step + 3) % 6 - 3) < 0.5) * (0.35 + 0.65 * lub)
        green_edge = left * (np.abs((place - step) % 6 - 3) < 0.5) * (0.35 + 0.65 * dub)
    cut = 1.0
    if drops >= 3 and scene in (0, 1, 2):  # the missing beat
        over = DIAGONALS[(int((t + 1) // 8) + 2) % 4]
        cut = 1 - band(xyz @ over - 1.5 * np.sin(np.pi * t / 8 + 0.8), 0.26)
    # The drop: this chorus's own solid, all pale, tears open from its middle
    burst = 0.0
    if age < 2.0:
        torn = (age / 2) ** 1.5
        if act[0] == 0:
            d, size = np.abs(along), 0.75
        elif act[0] == 1:
            d, size = np.minimum(donut(turned(xyz, 0.0, 0.6, 0.0, (0.55, 0, 0)), 1.55, 0.0),
                                 donut(turned(xyz, 0.0, 0.6 + np.pi / 2, 0.0, (-0.55, 0, 0)), 1.55, 0.0)), 0.62
        elif act[0] == 2:
            d, size = q["mid"], 0.62
        else:
            d, size = np.minimum(np.abs(xyz @ swung(np.pi / 4)), np.abs(xyz @ swung(-np.pi / 4))), 0.46
        burst = inside(d - size) * (1 - inside(d - size * torn) * (torn > 0.02)) * min(1.0, 2.2 - 1.1 * age)
    dark = max(0.0, (s.light - 0.12) / 0.88)  # the last beat before a drop is really black
    dim = alive * (1 - 0.5 * h.shine * min(1.0, h.level)) * dark * cut * (1 - burst)
    red, green = (one - both) * glow[0] * dim, (two - both) * glow[1] * dim
    if scene == 0:
        red, green, vein = red + red_edge * dim, green + green_edge * dim, vein * (1 - red_edge) * (1 - green_edge)
    pale, vein = pale * dim + burst * alive, vein * dim

    # --- the hero: a white hoop where the pitch puts it, and a green one mirrored, later
    if h.note:
        q["side"] = -q["side"]
        q["hoops"] = q["hoops"][-4:] + [[0.0, q["side"] * (0.35 + 1.35 * h.pitch), axis.copy(), 0.5 + 0.5 * h.level]]
    if s.drop:
        q["hoops"].clear()
    for hoop in q["hoops"]:
        hoop[0] += beats
        age, place, lean, loud = hoop
        if age > 2.5:
            continue
        d = xyz @ lean.astype(np.float32)
        first = np.exp(-max(0.0, age - 0.2) / 0.22) * loud
        if first > 0.03:
            pale += band(d - place, 0.085 * f.size) * (1.5 * first * alive * s.hero_light)
        if age > 0.75:
            echo = np.exp(-(age - 0.75) / 0.35) * loud
            green += band(d + place, 0.06 * f.size) * (1.2 * echo * alive * s.hero_light)
    q["hoops"] = [one for one in q["hoops"] if one[0] < 2.5]
    light = np.stack((red, green, pale, vein), axis=1).astype(np.float32)
    rgb += light @ np.stack((c["majeur"], c["mineur"], c["both"], c["vein"]))
    np.clip(rgb, 0, 1, out=rgb)
