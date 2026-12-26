"""The tank at the bottom of the mine. The frame is lined with dull copper eyes watching perfectly still liquid
for something that goes through everybody and touches nothing. Nearly black at first: the kick rolls by far above
like a lorry on a road, and now and then one violet prick shows and every eye near it opens and swings to look.
The drop is the thing noticing the tank. The bass is a hard violet ring cut through the frame that opens and
clenches with the growl, each kick blows the copper eyes out ring by ring from where it hit, and each snare
stitches a dead straight violet line from corner to corner. Every eight bars, and in each new drop, it takes
another shape: the ring, then two closing walls, then the tank itself filled with violet and the eyes gone black.
"""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Dark Matter", "artist": "Spor", "bpm": 172, "seconds": 274}
SWATCHES = {"copper": "#c4561a", "blaze": "#ff8a2e", "violet": "#7a1cff", "prick": "#d9b8ff", "deep": "#2a0a9c", "rock": "#4a6a8c"}
STEPS = 6                             # eyes along an edge, less one
FACE = ((1, 5), (5, 7), (7, 3), (3, 1))  # the four front edges, corner to corner
DEEP = ((0, 1), (4, 5), (6, 7), (2, 3))  # and the four that run away from the crowd


def setup(cube):
    at, rng = Place(cube), cube.rng
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    axis = np.abs(p).argmin(axis=1)
    rows = np.arange(cube.n)
    along = p[rows, axis]
    slot = np.round((along + 1) / 2 * STEPS).astype(int)
    eye = at.edge * (STEPS + 1) + slot
    off = (along + 1) / 2 * STEPS - slot  # -0.5 to 0.5 across each eye
    many = 12 * (STEPS + 1)
    where, line = np.zeros((many, 3), np.float32), np.zeros(many, int)
    for e in range(12):
        mine = np.flatnonzero(at.edge == e)
        a = int(axis[mine[0]])
        base = np.sign(p[mine].mean(axis=0))
        for j in range(STEPS + 1):
            where[e * (STEPS + 1) + j] = base
            where[e * (STEPS + 1) + j, a] = 2 * j / STEPS - 1
            line[e * (STEPS + 1) + j] = a
    return {
        "hero": Hero("bass", 60, 420), "score": Score(), "p": p, "eye": eye, "off": off.astype(np.float32),
        "where": where, "line": line, "hit": np.full(many, 99.0), "open": np.zeros(many), "look": np.zeros(many),
        "sleepy": rng.random(many), "ahead": where[:, 2] > 0.5, "blow": [], "tracks": [], "turn": 0, "lorry": [],
        "prick": np.array([0.4, -1.0, 1.0]), "glint": 0.0, "wait": 0.0, "gape": 0.0, "spin": 0.0, "mode": 0,
        "flat": np.hypot(p[:, 0], p[:, 1]).astype(np.float32),
        "fore": np.clip(0.7 + 0.35 * p[:, 2], 0.4, 1).astype(np.float32),
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, rng = st["hero"], f.cube.rng
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["blow"].clear(), st["tracks"].clear(), st["lorry"].clear()
        st["hit"][:] = 99.0
    alive = float(min(1.0, 3 * f.energy))
    storm, drive, level = float(s.storm), float(s.drive), float(h.level)
    p, where, eye = st["p"], st["where"], st["eye"]
    loud = storm > 0.45
    mode = (s.drops - 1 + s.scene) % 3 if s.drops else 0

    # --- something goes through --------------------------------------------------
    st["glint"] *= math.exp(-beats / 1.4)
    st["wait"] -= beats
    if not loud and (ear.snap or h.note) and st["wait"] < 0 and alive > 0.3:
        st["wait"] = 1.8 if drive > 0.5 else 3.5
        ahead = np.flatnonzero(st["ahead"])
        st["prick"], st["glint"] = where[ahead[rng.integers(len(ahead))]].astype(float), 1.0
    if ear.beat and drive > 0.3:
        if loud:
            a = TAU * (st["turn"] * 0.382)
            st["blow"] = st["blow"][-2:] + [[0.0, np.array([0.8 * math.cos(a), 0.8 * math.sin(a), 1.0])]]
            st["prick"] = st["blow"][-1][1]
        else:
            st["lorry"] = st["lorry"][-2:] + [[0.0, 1 if st["turn"] % 2 else -1]]
        st["turn"] += 1
    if s.drop:
        st["tracks"] = [[-0.2 * i, *edge] for i, edge in enumerate(FACE)]
    elif ear.snap and loud:
        n = st["turn"] // 2
        st["tracks"] = st["tracks"][-2:] + [[0.0, *FACE[n % 4]], [-0.25, *DEEP[(n + 1) % 4]]]
        if mode == 1:
            st["tracks"].append([-0.12, *FACE[(n + 2) % 4]])

    # --- the eyes ------------------------------------------------------------------
    hit, gap = st["hit"], np.linalg.norm(where - st["prick"], axis=1)
    hit += beats
    for one in st["blow"]:
        was, one[0] = one[0], one[0] + beats
        far = np.linalg.norm(where - one[1], axis=1)
        hit[(far >= was * 2.4) & (far < one[0] * 2.4)] = 0.0
    st["blow"] = [one for one in st["blow"] if one[0] < 1.5]
    awake = 0.42 + 0.16 * drive + 0.42 * storm
    if s.togo < 12 and not loud:
        awake *= max(0.12, float(s.togo) / 12)  # they shut, one after another, before it comes
    goal = (st["sleepy"] < awake) * (0.75 + 0.25 * st["ahead"])
    goal = np.maximum(goal, 1.3 * st["glint"] * (gap < 1.1))
    goal = np.where((hit > 0.45) & (hit < 1.0) & loud, 0.15, goal)  # burnt out for a moment
    st["open"] += (goal - st["open"]) * (1 - math.exp(-beats / 0.25))
    aim = np.clip((st["prick"][st["line"]] - where[np.arange(len(where)), st["line"]]) * 1.4, -1, 1) * 0.12
    st["look"] += (aim - st["look"]) * (1 - math.exp(-beats / 0.35))
    blaze = np.exp(-hit / 0.30)
    lid = (0.27 * st["open"] + 0.14 * blaze).astype(np.float32)[eye]
    off = st["off"]
    iris = np.clip((lid - np.abs(off)) * 28, 0, 1)
    pupil = np.clip((0.065 - np.abs(off - st["look"].astype(np.float32)[eye])) * 40, 0, 1)
    ball = iris * (1 - pupil)
    see = (0.20 + 0.16 * drive + 0.20 * storm) * (0.45 + 0.55 * st["ahead"]) + 0.5 * st["glint"] * (gap < 1.1)
    black = loud and mode == 2
    if black:
        # The tank has filled up. The eyes are holes in it.
        swirl = np.sin(3.1 * p[:, 0] - 2.3 * p[:, 1] + TAU * st["spin"]) + np.sin(2.7 * p[:, 1] + 1.9 * p[:, 2] - TAU * 1.3 * st["spin"])
        fill = np.clip((swirl + 0.9 * level - 0.55) * 5, 0, 1) * (1 - iris)
        rgb += (c["deep"] * 0.6 + c["violet"] * 0.5) * (fill * alive * (0.40 + 0.5 * level) * storm * st["fore"])[:, None]
        see = see * 0.15
    rgb += c["copper"] * (ball * (see * alive).astype(np.float32)[eye])[:, None]
    rgb += c["blaze"] * (ball * (blaze * alive * (0.35 + 0.85 * storm)).astype(np.float32)[eye])[:, None]

    # --- the lorry, far above -----------------------------------------------------------
    for one in st["lorry"]:
        one[0] += beats
        if one[0] < 1.6:
            road = np.clip(1.5 - np.abs(p[:, 0] - one[1] * (1.7 * one[0] - 1.2)) / 0.22, 0, 1) * (p[:, 1] > 0.8)
            rgb += c["rock"] * (road * alive * (1 - storm) * (0.4 + 0.45 * drive))[:, None]

    rgb *= float(s.light) * (1 - 0.3 * level * storm)
    # --- the lines, dead straight, stitched prick by prick -------------------------------------
    dark = float(s.light)
    for one in st["tracks"]:
        one[0] += beats
        if one[0] > 0:
            idx, along = f.cube.route(one[1], one[2])
            head = one[0] * 3.2
            stitch = np.where(np.abs(along * 9 % 1.0 - 0.5) < 0.27, 1.0, 0.0)
            tail = np.clip((head - along) * 14, 0, 1) * math.exp(-max(0.0, one[0] - 0.35) / 0.28)
            tip = np.clip(1.4 - np.abs(along - head) / 0.07, 0, 1)
            rgb[idx] += c["violet"] * (tail * stitch * alive * dark * 1.0)[:, None] + c["prick"] * ((tip + 0.10 * tail * stitch) * alive * dark)[:, None]
    st["tracks"] = [one for one in st["tracks"] if one[0] < 1.7]

    # --- the growl --------------------------------------------------------------------------------
    st["spin"] += beats * (0.06 + 0.12 * storm + 0.10 * level * storm)
    st["gape"] += (0.35 * float(h.pitch) + 0.65 * level - st["gape"]) * (1 - math.exp(-beats / 0.12))
    gape = float(st["gape"])
    hero = alive * float(s.hero_light)
    if storm > 0.05:
        thick = 0.05 + 0.08 * level
        if mode == 1:  # two walls that shut and open, leaning over as they go
            a = math.pi * float(st["spin"]) * 0.5
            d = np.abs(np.abs(p[:, 0] * math.cos(a) + p[:, 1] * math.sin(a)) - 0.15 - 0.85 * gape)
        else:  # a ring that opens from the middle of each front edge out to the corners
            a = TAU * float(st["spin"]) * 0.5
            d = np.abs(np.hypot(p[:, 0] - 0.22 * math.cos(a), p[:, 1] - 0.22 * math.sin(a)) - 1.03 - 0.36 * gape)
        cut = np.clip((thick - d) * 22, 0, 1) * st["fore"]
        core = np.clip((thick * 0.3 - d) * 30, 0, 1) * st["fore"]
        rgb *= (1 - 0.85 * cut * storm)[:, None]
        rgb += c["violet"] * (cut * hero * storm * (0.35 + 0.75 * level))[:, None]
        rgb += c["prick"] * (core * hero * storm * level * 0.6)[:, None]
    if st["glint"] > 0.03:  # the single prick, in the quiet
        away = np.sqrt(np.square(p - st["prick"].astype(np.float32)).sum(axis=1))
        size = 0.10 + 0.10 * st["glint"] + 0.08 * level
        rgb += c["prick"] * (np.clip((size - away) * 25, 0, 1) * hero * (1 - storm) * min(1.0, 1.6 * st["glint"]))[:, None]
        ring = np.clip(1.5 - np.abs(away - 1.5 * (1 - st["glint"]) - 0.2) / 0.06, 0, 1)
        rgb += c["violet"] * (ring * hero * (1 - storm) * st["glint"] * 0.9)[:, None]
