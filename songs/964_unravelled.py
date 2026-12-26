"""A jumper being unravelled. One post is a plum knitted sleeve in the dark, and a loose end runs from its hem down
to the floor and away: every sung note yanks it taut and pulls out another row, then it slackens into the crimps the
knitting left in it. When a sleeve is gone the next one starts. In a breakdown only slack, crimped wool is left.
At the drop all that wool turns sea green and casts itself on again, a course a beat, needles crossing in the corners
on the snare. Then it's pulled back out, twisted into cables, banded with mustard, and knitted from another side.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Moving On (Break Remix)", "artist": "Alix Perez Liam Bailey", "bpm": 172.0, "seconds": 316}
SWATCHES = {"plum": "#8a0f4e", "wool": "#ff4f86", "sea": "#00a884", "foam": "#b4ffe6", "mustard": "#ffa400",
            "needle": "#fff1d6"}
KNOBS = {"yarn": Knob(1.0, 0.2, 1.4), "knit": Knob(1.0, 0, 1.4)}
PADS = {"tug": Pad("fire", "wool"), "needles": Pad("fire", "needle")}
SLEEVES = ((7, 5, 1), (3, 1, 0), (2, 0, 4), (6, 4, 5))  # shoulder, cuff, and where the loose end goes
COURSE = 0.13  # metres from one row of stitches to the next


def setup(cube):
    xyz = cube.xyz
    off = np.abs(xyz) - 1.15  # from the middle of the beam, out is positive
    axis = np.ones(cube.n, int)
    for e, path in enumerate(cube.paths):
        axis[path] = e // 4
    each = np.arange(cube.n)
    along = xyz[each, axis].astype(np.float32)
    a, b = np.array([1, 0, 0])[axis], np.array([2, 2, 1])[axis]
    side = np.clip((off[each, a] - off[each, b]) / 0.3, -1, 1).astype(np.float32)  # across the beam
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    stitch = (along / COURSE + 0.5 * (run % 2)) % 1 < 0.60  # neighbouring rows are half a stitch apart
    threads, posts = [], np.full(cube.n, -1)
    for n, (top, foot, away) in enumerate(SLEEVES):
        i, u = cube.route(top, foot)
        j, v = cube.route(foot, away)
        far = v > 0.12
        threads.append((np.concatenate((i, j[far])), np.concatenate((u, v[far] + 1)).astype(np.float32)))
        posts[i] = n
    return {"hero": Hero("voice", 250, 1300), "score": Score(), "at": Place(cube), "along": along, "side": side,
            "stitch": stitch, "threads": threads, "posts": posts, "level": cube.xyz01.T.astype(np.float32),
            "wave": along * 17 + 1.3 * axis, "who": 0, "hem": 0.12, "taut": 0.0, "tugs": [], "slack": 0.0,
            "front": 0.0, "click": 0.0, "pair": 0, "twist": 0.0, "began": 0}


def render(f, rgb):
    st, k, c, dt = f.state, f.knob, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["tugs"].clear()
        st["hem"] = 0.12
    alive = min(1.0, 5 * f.energy)
    storm = s.storm * (s.drops > 0)
    scene = s.scene % 4
    knitting = storm > 0.45
    side, stitch = st["side"], st["stitch"]

    # --- the voice pulls ---
    tug = h.note or f.pad["tug"].pressed
    if tug:
        st["tugs"] = st["tugs"][-3:] + [0.0]
        st["taut"] = 1.0
        st["hem"] += 0.022
    st["taut"] += (0.75 * h.level - st["taut"]) * (1 - np.exp(-beats / 0.7))
    st["hem"] += beats * 0.004
    if st["hem"] > 0.93:
        st["hem"], st["who"] = 0.10, (st["who"] + 1) % 4
    if s.drop:
        st["who"] = (st["who"] + 1) % 4
        st["began"] = ear.beats
    st["slack"] += beats * (0.35 + 1.2 * storm)
    crimp = np.abs(side - 0.8 * np.sin(st["wave"] - st["slack"])) < 0.36

    if knitting:
        # --- casting on: the finished cloth grows behind a hard, bright front ---
        done = min(1.0, (ear.beats - st["began"]) % 32 / 30)
        goal = {0: 0.16 + 0.84 * done, 1: 1 - 0.9 * done}.get(scene, 1.0)
        st["front"] = goal if s.drop else st["front"] + (goal - st["front"]) * (1 - np.exp(-beats / 0.25))
        way = (1, 0, 2)[(s.scene // 4 + s.drops - 1) % 3]  # up the cube, then across it, then through it
        level = st["level"][way]
        front = st["front"]
        cloth = stitch & (level < front)
        body = 0.46 + 0.24 * ear.thump
        if scene < 2:
            rgb += c["sea"] * (cloth * body * storm * k["knit"])[:, None]
            edge = np.abs(level - front) < 0.035
            rgb[edge] += c["foam"] * (0.95 * storm)
            if scene == 1:  # what's been pulled out hangs there, crimped
                rgb += c["wool"] * (crimp * (level > front + 0.035) * 0.30 * storm)[:, None]
        elif scene == 2:  # cables: two fat strands crossing over and under on the posts
            st["twist"] += beats * 0.5
            turn = st["along"] * 3.4 - st["twist"]
            one = np.abs(side - 0.75 * np.sin(turn)) < 0.42
            two = np.abs(side + 0.75 * np.sin(turn)) < 0.42
            over = np.cos(turn) > 0
            post = st["posts"] >= 0
            rgb += c["sea"] * (post * stitch * one * np.where(over, 0.95, 0.35) * storm)[:, None]
            rgb += c["mustard"] * (post * stitch * two * np.where(over, 0.30, 0.90) * storm)[:, None]
        else:  # stripes of mustard climb through the green, two courses to a beat
            st["twist"] += beats * 0.5
            band = np.floor(level * 20 - np.floor(st["twist"] * 2)).astype(int) % 8
            rgb += c["mustard"] * (stitch * (band < 2) * (0.70 + 0.30 * ear.thump) * storm)[:, None]
            rgb += c["sea"] * (stitch * (band == 4) * 0.60 * storm)[:, None]
        if s.since < 6:  # the old wool all changes colour at once, and is used up
            left = max(0.0, 1 - s.since / 6)
            rgb += c["sea"] * (crimp * (level > front) * min(1.0, 1.6 * left))[:, None]
        # Needles cross in opposite corners
        st["click"] *= np.exp(-beats / 0.5)
        if (ear.snap or f.pad["needles"].pressed) and st["click"] < 0.4:
            st["click"], st["pair"] = 1.0, (st["pair"] + 1) % 4
        if st["click"] > 0.05:
            for corner in (st["pair"], 7 - st["pair"]):
                rgb[f.cube.corner[corner]] = c["needle"] * (st["click"] * storm)
    else:
        # --- the sleeve that's still knitted, above its hem ---
        up = st["level"][1]
        there = 1.0 if s.drive > 0.5 or not s.drops else 0.45
        sleeve = (st["posts"] == st["who"]) & (up > st["hem"])
        rgb += c["plum"] * (sleeve * stitch * (0.55 + 0.35 * ear.thump) * there * alive * k["knit"])[:, None]
        row = (st["posts"] == st["who"]) & (np.abs(up - st["hem"]) < 0.022)
        rgb[row] += c["wool"] * (0.8 * alive)
        # Wool from the sleeves already gone lies along the floor, or everywhere once it's all undone
        if s.drops and s.drive < 0.5:
            rgb += c["plum"] * (crimp * (up < 0.13 + 0.5 * np.clip(s.calm / 32, 0, 1)) * 0.55 * alive)[:, None]
        elif s.opened >= 32:
            rgb += c["plum"] * (crimp * (up < 0.13) * (0.35 + 0.35 * ear.thump) * alive)[:, None]

    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the loose end, with every tug running down it ---
    st["tugs"] = [t + beats * 1.5 for t in st["tugs"] if t < 2.4]
    tone = c["foam"] if knitting else c["wool"]
    glow = (0.30 + 0.80 * min(1.0, h.level * 1.2)) * alive * k["yarn"] * s.hero_light
    ends = (st["who"], (st["who"] + 2) % 4) if knitting else (st["who"],)
    bend = 0.8 * (1 - 0.95 * min(1.0, st["taut"]))  # pulled tight it's a straight line
    for n in ends:
        idx, u = st["threads"][n]
        from_ = 0.0 if knitting else 1 - st["hem"]
        yarn = (np.abs(side[idx] - 0.14 - bend * np.sin(u * 44 - st["slack"])) < 0.30) & (u > from_)
        rgb[idx[yarn]] = tone * glow
        for tug in st["tugs"]:
            pulse = (np.abs(u - from_ - tug) < 0.07) & (u > from_)
            rgb[idx[pulse]] = c["needle"] * (alive * s.hero_light * k["yarn"])
    f.light("tug", c["wool"], 0.2 + 0.8 * h.shine)
