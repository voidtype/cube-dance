"""Pulse Majeur: one huge ring, a slice through the whole cube, that breathes and passes through itself.

The ring lies across the cube's long diagonal, so on the frame it's a zigzag through six edges, with the
two far corners left black. It has two halves: majeur (vermilion) and mineur (sea green). Breathing in
pulls them apart towards opposite corners. Breathing out sends them back through each other, and only
where they overlap is there pale light. They come out on the other side with their places swapped.
  Heartbeat: a kick swells majeur (lub), and half a beat later mineur answers, smaller (dub).
  Hero: each stab is a thin white hoop, placed along the diagonal by its pitch, and its echo is a green
  hoop at the mirrored spot three quarters of a beat later. That's the second heartbeat.
  Intro: just the closed ring, six short dashes that swell. A breakdown is one breath over 16 beats while
  the whole ring tips over. The drop: the shut ring bursts in two, and the halves collide every bar.
  Later: two linked donuts, then twelve hearts splitting along the edges. From the second drop a black
  ring goes through it all, a missing beat that cuts the light in pieces.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, donut, inside, turned

API = 1
SONG = {"title": "Pulse Majeur (Original Mix) www.electronicfresh.com", "artist": "Calabasa", "bpm": 128, "seconds": 412}
SWATCHES = {"majeur": "#ff2a12", "mineur": "#00b887", "both": "#ffe2b8", "vein": "#5a0626"}
POLE = 2.25  # metres from the middle to a corner
DIAGONALS = np.array([[1, 1, 1], [1, 1, -1], [-1, 1, -1], [-1, 1, 1]], np.float32) / np.sqrt(3)


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    return {"hero": Hero("stab", 330, 1200), "score": Score(), "xyz": xyz,
            "radius": np.sqrt(np.square(xyz).sum(axis=1)),
            "breath": 0.0, "lub": 0.0, "dub": 0.0, "due": 9.0, "tip": 0.0, "axis": DIAGONALS[0].copy(),
            "hoops": [], "side": 1}


def band(d, half):
    return inside(np.abs(d) - half, 0.02)


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, xyz = s.ear, q["xyz"]
    beats = f.dt / s.span
    if f.discontinuity:
        q["hoops"].clear()
        q.update(breath=0.0, lub=0.0, dub=0.0, due=9.0)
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
    q["breath"] += way * beats * (1.0 if playing else 0.25)
    if s.drop:
        q["breath"] = 0.0
    elif ear.beat and playing:
        q["breath"] += 0.25 * (round(q["breath"]) - q["breath"])
    t = q["breath"]
    second = s.drops >= 2
    if s.storm > 0.4:
        scene = ((0, 2, 1, 0) if second else (0, 1, 0, 2))[int(s.scene) % 4] if s.since > 32 else 0
    else:
        scene = -1

    # The diagonal it lies across. In the storm it swings to the next one each time the halves are shut.
    if scene >= 0:
        goal, quick = DIAGONALS[int((t + 1) // 8) % 4], 0.35
    elif playing:
        goal, quick = DIAGONALS[(s.opened // 32) % 4], 1.0
    else:
        q["tip"] += way * beats * 2 * np.pi / 48
        a = q["tip"]
        goal, quick = np.array([np.cos(a) * 0.8, np.sin(a * 0.7), np.sin(a) * 0.8]), 6.0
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
        gone = (t % 2) / 2
        shell = 1.84 + 0.42 * gone ** 1.6
        one = band(q["radius"] - shell, 0.065 + 0.03 * lub) * (along > 0)
        gone = ((t + 1) % 2) / 2
        two = band(q["radius"] - (1.84 + 0.42 * gone ** 1.6), 0.065 + 0.03 * dub) * (along <= 0)
        glow = 1.0, 0.9
    elif playing:       # intro and verses: the ring stays shut. Majeur swells, mineur edges it.
        grown = min(1.0, s.opened / 64)
        one = band(along, 0.06 + 0.08 * grown + 0.24 * lub)
        open_ = 0.45 + 0.75 * grown * (0.5 - 0.5 * np.cos(np.pi * t / 8))
        two = band(np.abs(along) - open_, 0.05 + 0.09 * dub) * min(1.0, s.opened / 16)
        glow = 0.30 + 0.6 * lub, 0.08 + 0.8 * dub
    else:               # breakdown: one long breath, and the ring tips right over
        apart = 1.5 * np.sin(np.pi * t / 4)
        width = 0.16 + 0.10 * np.cos(np.pi * t / 4) ** 2
        one, two = band(along - apart, width), band(along + apart, width * 0.8)
        glow = 0.55, 0.45

    both = one * two
    pale, vein = both * 1.1, 0 * both
    # A dark red vein trails what majeur has just left, along the ring's own zigzag
    if scene == 0:
        vein = band(along, 0.75) * (1 - one) * (1 - two) * 0.30 * lub
    cut = 1.0
    if second and scene >= 0:  # the missing beat
        over = DIAGONALS[(int((t + 1) // 8) + 2) % 4]
        cut = 1 - band(xyz @ over - 1.5 * np.sin(np.pi * t / 8 + 0.8), 0.26)
    # The drop: the shut ring is all pale and tears open from its middle
    if s.since < 1.0:
        pale = pale + band(along, 0.75) * (1 - band(along, 0.75 * s.since)) * (1 - s.since)
    dim = alive * (1 - 0.45 * h.shine * min(1.0, h.level)) * s.light * cut
    red, green = (one - both) * glow[0] * dim, (two - both) * glow[1] * dim
    pale, vein = pale * dim, vein * dim

    # --- the hero: a white hoop where the pitch puts it, and a green one mirrored, later
    if h.note:
        q["side"] = -q["side"]
        q["hoops"] = q["hoops"][-4:] + [[0.0, q["side"] * (0.35 + 1.35 * h.pitch), axis.copy(), 0.5 + 0.5 * h.level]]
    for hoop in q["hoops"]:
        hoop[0] += beats
        age, place, lean, loud = hoop
        if age > 2.5:
            continue
        d = xyz @ lean.astype(np.float32)
        first = np.exp(-age / 0.32) * loud
        if first > 0.03:
            pale += band(d - place, 0.085 * f.size) * (1.5 * first * alive * s.hero_light)
        if age > 0.75:
            echo = np.exp(-(age - 0.75) / 0.35) * loud
            green += band(d + place, 0.06 * f.size) * (1.2 * echo * alive * s.hero_light)
    q["hoops"] = [one for one in q["hoops"] if one[0] < 2.5]
    light = np.stack((red, green, pale, vein), axis=1).astype(np.float32)
    rgb += light @ np.stack((c["majeur"], c["mineur"], c["both"], c["vein"]))
    np.clip(rgb, 0, 1, out=rgb)
