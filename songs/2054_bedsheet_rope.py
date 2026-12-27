"""Knotted bedsheets out of a cell window. A lumpy off-white rope is let down one post, a knot at a
time, and stops dead whenever the cold tower beam crosses the yard. It ends a metre short of the floor.
Then someone in prison orange climbs out and comes down it hand over hand, a grip for every note.
The drop is letting go: the orange dot falls the last metre, hits the yard and is gone along the floor,
with two searchlights snapping to where it was a beat ago. After that a new rope comes out of the next
window, and at the second drop there's one from all four, with a runner off each.
Until then it's one rope on one front post: half the top rail is strung with knotted sheets from the same window, hauled a knot
along on each kick, one pool of blue light jumps from corner to corner, and each clap bangs cell windows on and off up the
other post. The drop strings the whole rail and both posts and floods the floor blue. When it's over there's one rope again,
on the other post. For the last run all four come down at once, a runner falling the full height of each.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Escape", "artist": "Eli Brown", "bpm": 127, "seconds": 190}
SWATCHES = {"sheet": "#ffd8cc", "beam": "#ff3a24", "orange": "#ff0c00", "cell": "#8a0a04", "night": "#4a0410"}
KNOBS = {"beam": Knob(1.0, 0.2, 1.4), "sway": Knob(1.0, 0, 2)}
PADS = {"beam": Pad("hold", "beam"), "let go": Pad("fire", "orange")}
KNOTS, STEP, TOP = 9, 0.2, 1.18          # the last knot hangs at about -0.4
POSTS = (4, 5, 1, 0)                     # the bottom corner under each window, the two front ones first


def setup(cube):
    at, c = Place(cube), np.asarray(cube.corner_xyz, np.float32)
    ropes = []
    for foot in POSTS:
        x, z = c[foot][[0, 2]]
        idx = np.flatnonzero(np.hypot(cube.xyz[:, 0] - x, cube.xyz[:, 2] - z) < 0.32)
        p = cube.xyz[idx]
        ropes.append({"idx": idx, "y": p[:, 1], "turn": np.arctan2(p[:, 2] - z * 0.94, p[:, 0] - x * 0.94)})
    q = np.clip(cube.xyz / 1.3, -1, 1).astype(np.float32)
    line = np.flatnonzero((q[:, 0] > 0.74) & (q[:, 1] > 0.74))  # x faces the crowd, after the turn
    cells = np.flatnonzero((np.abs(q[:, 1]) > 0.74) & ((np.abs(q[:, 2]) > 0.74) | (q[:, 0] > 0.74)))
    dark = [np.flatnonzero((q[:, 2] * -z > 0.74) & (np.abs(q[:, 1]) < 0.8) | (q[:, 1] > 0.74) & (q[:, 0] < 0.74) & (np.abs(q[:, 2]) > 0.74))
            for z in (np.sign(c[foot][2]) for foot in POSTS[:2])]  # the posts without the rope, and the rails behind
    return {"dark": dark, "panes": [np.where(np.abs(q[d, 1]) < 0.8, q[d, 1], q[d, 0]) * 1.6 + 0.25 for d in dark],
            "along": q[line, 2], "over": False, "line": line, "tied": np.abs(q[line, 2]), "strand": at.lane[line] < 0.45,
            "cells": cells, "bar": np.where(q[cells, 0] > 0.74, q[cells, 2], q[cells, 0]) * 2.5 + 0.25,
            "haul": 0.0, "hauled": 0.0, "bass": 0.0, "bang": 9.0, "bangs": 0, "pool": 0, "spot": np.array([1.2, -1.2, 1.2], np.float32),
            "hero": Hero("lead", 280, 1100), "score": Score(), "at": at, "xyz": np.asarray(cube.xyz, np.float32),
            "c": c, "ropes": ropes, "rng": cube.rng, "clock": 0.0, "paid": 0.0, "goal": 0, "wait": 0.0,
            "grip": 0.0, "hold": 0, "rested": 0.0, "used": 0, "ran": False, "glow": 0.0,
            "runs": [[4, 0, 1.0], [1, 5, 1.0], [7, 5, 1.0], [2, 0, 1.0]], "seen": c[0].copy(), "was": c[0].copy(), "flip": 0,
            "since": 999.0, "outs": 0, "quiet": 0.0, "part": None, "armed": 0.0}


def rope(r, paid, lean, sway):
    """Brightness on one post: every knot fills it, the twisted sheet between them only takes a side."""
    down = (TOP - r["y"]) / STEP
    knot = np.abs(down - np.round(down)) < 0.24
    side = np.cos(r["turn"] - 0.75 * down - lean - sway * down * 0.12) > 0.35
    return np.where(knot, 1.0, 0.34 * side) * (down < paid + 0.24) * (down > -0.5)


def capsule(p, a, b, size):
    """Hard-sided light along the line from a to b, brighter at b."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    d = b - a
    t = np.clip((p - a) @ d / (d @ d + 1e-6), 0, 1)
    q = p - a - t[:, None] * d
    gap = np.sqrt(np.einsum("ij,ij->i", q, q))
    return (gap < size) * (0.12 + 0.88 * t * t * t)


def cone(p, src, to, spread):
    src, to = np.asarray(src, np.float32), np.asarray(to, np.float32)
    d = (to - src) / (np.linalg.norm(to - src) + 1e-6)
    q = p - src
    along = q @ d
    off = np.sqrt(np.maximum(np.einsum("ij,ij->i", q, q) - along * along, 0))
    return np.clip((spread * along + 0.03 - off) / 0.03, 0, 1) * (along > 0.25)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, p, corner = st["hero"], st["xyz"], st["c"]
    s = st["score"].follow(f, h)
    beats, beat, alive = f.dt / s.span, s.ear.beat, min(1.0, 4 * f.energy)
    st["clock"] += beats
    if f.discontinuity:
        st.update(paid=0.0, goal=0, wait=0.0, grip=0.0, hold=0, ran=False, since=999.0, outs=0, quiet=0.0, part=None, armed=0.0, over=False)
    # A second drop the deck doesn't call a chorus still counts: a long quiet stretch, then the weight is back
    drive = s.ear.drive
    again = st["since"] > 48 and st["quiet"] > 12 and beat and (s.ear.drop or drive > 0.8)
    st["quiet"] = st["quiet"] + beats * (f.energy > 0.1) if drive < 0.5 else st["quiet"] if drive < 0.8 else 0.0
    # and so does the last stretch, when the deck says it starts and the beat is there: the great escape
    song = f.track if f.track and f.track.phrase else None
    part = song.phrase.kind if song else None
    st["armed"] = max(0.0, st["armed"] - beats)
    if part == "outro" and st["part"] not in (None, "outro") and st["since"] > 48:
        st["armed"] = 1.5
    st["part"] = part
    again = again and not song              # the deck knows better
    last = st["armed"] > 0 and max(s.ear.thump, s.ear.rumble, drive) > 0.4
    if last:
        st["armed"], st["outs"], again = 0.0, max(1, st["outs"]), True
    hush = bool(song and part != "outro" and st["since"] > 48 and song.next_phrase and song.next_phrase.kind == "outro"
                and song.next_phrase_in is not None and song.next_phrase_in < 1.1 * s.span)
    st["since"] = min(999.0, st["since"] + beats)
    out = s.drop or bool(again)
    if out:
        st["since"], st["outs"], st["over"] = 0.0, st["outs"] + 1, False
    since = st["since"]
    if since > 34 and (s.calm > 4 or part not in (None, "chorus", "outro")):
        st["over"] = True                   # they got away: back to one rope
    chase = since < 34 or (since < 130 and drive > 0.5 and not st["over"])
    st["glow"] = max(st["glow"] * np.exp(-beats / 0.5), 1.0 if h.note else 0.0)

    # --- the beam: across the yard for three beats in every eight, and nothing moves while it does
    turn = st["clock"] % 8
    crossing = (turn > 5 and not chase) or f.pad["beam"].active
    foot = POSTS[st["used"] % 2]
    if not chase:
        if st["ran"]:                       # back to an empty yard, and the next window
            st.update(paid=0.0, goal=0, grip=0.0, hold=0, ran=False, used=st["used"] + 1)
        st["wait"] += beats
        if not crossing:
            if st["goal"] < KNOTS and st["wait"] > 2 and (beat or st["wait"] > 4):
                st["goal"] += 1
                st["wait"] = 0.0
            elif st["goal"] >= KNOTS and st["wait"] > 1.4 and h.note or st["goal"] >= KNOTS and st["wait"] > 6 and beat:
                # out he comes, a grip a note. At the end he goes back up for another look
                st["hold"], st["wait"] = (st["hold"] + 1 if st["hold"] < KNOTS else 5), 0.0
        st["paid"] += (st["goal"] - st["paid"]) * (1 - np.exp(-beats / 0.12))
        st["grip"] += (st["hold"] - st["grip"]) * (1 - np.exp(-beats / 0.15))
    sway = 0.0 if crossing else k["sway"] * np.sin(st["clock"] * np.pi / 4)

    if crossing:
        src = corner[(foot ^ 5) | 2]        # the tower across the yard
        go = (turn - 5) / 3 if turn > 5 else 0.5
        side = corner[foot ^ 4] * (1 - go) + corner[foot ^ 1] * go
        mid = 4 * go * (1 - go)
        aim = side * (1 - mid) + corner[foot] * mid
        aim = np.array([aim[0], -0.5, aim[2]], np.float32)
        rgb += (cone(p, src, aim, 0.2) * 0.75 * k["beam"] * alive)[:, None] * c["beam"]
        rgb += ((np.sqrt(np.square(p - src).sum(axis=1)) < 0.3) * 0.5 * alive)[:, None] * c["beam"]

    # --- the front, as busy as the beat is strong
    slow = s.drive < 0.4                    # no drums: still hauled, but only every other beat
    go = max(s.drive, 0.55) * alive * (1.0 if chase else 0.72)
    dt = f.dt
    st["bass"] += (s.ear.rumble - st["bass"]) * (1 - np.exp(-dt / (0.03 if s.ear.rumble > st["bass"] else 0.18)))
    st["bang"] += beats
    if s.ear.kick or slow and beat and int(st["clock"]) % 2 == 0:
        st["haul"] += 1.0
        st["pool"] = (st["pool"] + 1) % 4
    if s.ear.snap:
        st["bang"], st["bangs"] = 0.0, st["bangs"] + 1
    st["hauled"] += (st["haul"] - st["hauled"]) * (1 - np.exp(-beats / 0.14))
    if st["haul"] > 500:
        st["haul"], st["hauled"] = st["haul"] - 500, st["hauled"] - 500
    aim = corner[(5, 7, 6, 4)[st["pool"]]] * 0.92
    st["spot"] += (aim - st["spot"]) * (1 - np.exp(-beats / 0.13))
    if go > 0.05:
        if not chase and st["bang"] < 1.8:  # cell windows up the other post
            u = st["used"] % 2
            on = (st["panes"][u] + 0.5 * (st["bangs"] % 2)) % 1 < 0.5
            rgb[st["dark"][u][on]] += c["orange"] * np.float32(0.75 * go * np.exp(-st["bang"] / 0.9))
        if chase and st["bang"] < 0.9:  # cell windows, every other one
            on = (st["bar"] + 0.5 * (st["bangs"] % 2)) % 1 < 0.5
            rgb[st["cells"][on]] += c["orange"] * np.float32(0.75 * go * np.exp(-st["bang"] / 0.45))
        reach = 0.22 + 0.85 * max(st["bass"], 0.5 * slow)
        knots = (st["tied"] * 6 + st["hauled"]) % 1 < 0.46
        if chase:
            on = st["tied"] > 1 - max(reach, 0.7)
        else:                               # only the half beside the rope
            on = st["along"] * np.sign(corner[foot][2]) > 1 - min(reach, 1.0)
        rgb[st["line"][on & knots]] = c["sheet"] * np.float32(0.85 * go)
        rgb[st["line"][on & ~knots & st["strand"]]] += c["sheet"] * np.float32(0.28 * go)
        for r in st["ropes"][:2] if chase else ():  # and down both front posts
            lit = rope(r, 13 * min(1.0, max(reach, 0.7)), 1.6 * st["hauled"], 0.0)
            rgb[r["idx"]] += (lit * 0.75 * go)[:, None].astype(np.float32) * c["sheet"]
        size = 0.55 + 0.20 * s.ear.thump
        for side in (1, -1) if chase else () if crossing else (1,):  # the lights: one each side, or just one
            q = p - (st["spot"] * np.array([1, 1, side], np.float32)).astype(np.float32)
            on = np.flatnonzero(np.einsum("ij,ij->i", q, q) < size * size)
            rgb[on] = rgb[on] * 0.25 + c["beam"] * np.float32((0.55 + 0.45 * s.ear.thump) * go * k["beam"])

    # --- the ropes
    if out or f.pad["let go"].pressed:
        st["ran"] = True
        st["was"] = corner[foot].copy()
        for i, run in enumerate(st["runs"]):
            a = POSTS[(st["used"] % 2 + i) % 4]
            run[:] = [a, a ^ (4 if i % 2 else 1), 0.0]
    all_out = st["outs"] >= 2 and chase
    if chase:
        st["ran"] = True
    for i in range(4 if all_out else 1):
        r = st["ropes"][(st["used"] % 2 + i) % 4]
        whip = 1.6 * np.sin(st["clock"] * np.pi + i * 1.6) * k["sway"] if chase else sway
        lit = rope(r, KNOTS if chase else st["paid"], 2.5 * st["clock"] / 4 if chase else 0.0, whip)
        if chase:                           # let go of, it cracks like a whip: a bright knot runs down it on each beat
            lit = lit if since < 1 else lit * (0.45 + 0.55 * (np.abs((TOP - r["y"]) / STEP - (st["clock"] % 1) * (KNOTS + 1)) < 1.3))
        level = 1.0 if chase or not crossing else 0.35
        rgb[r["idx"]] += (lit * level * alive)[:, None] * (c["sheet"] if level == 1 else c["beam"])
        window = r["y"] > 1.0
        rgb[r["idx"][window]] += c["cell"] * 0.3 * alive

    if chase:                               # the alarm: cell windows bang on and off round the top, one a beat
        for i in range(4):
            on = i == st["flip"] % 4 or since < 1
            r = st["ropes"][i]
            rgb[r["idx"][r["y"] > 1.0]] += c["orange"] * (0.55 if on else 0.05) * alive

    # --- running for it, with the lights always a beat behind
    if chase and since > 0.9:
        for run in st["runs"]:
            run[2] = min(1.0, run[2] + beats)
        if beat or st["runs"][0][2] >= 1.0:
            st["was"] = corner[st["runs"][0][1]].copy()
            for run in st["runs"]:
                back, now = run[0], run[1]
                ways = [now ^ b for b in ((4, 1) if s.scene % 2 == 0 else (4, 2, 1)) if now ^ b != back]
                run[:] = [now, int(ways[st["rng"].integers(len(ways))]), 0.0]
            st["flip"] += 1
    if chase:
        st["seen"] += (st["was"] - st["seen"]) * (1 - np.exp(-beats / 0.1))
        towers = (3, 6) if s.scene % 4 < 2 else (2, 7)
        for j, tower in enumerate(towers):
            goal = st["seen"] if j == st["flip"] % 2 or since < 2 else -st["seen"] * np.array([1, -1, 1], np.float32)
            if np.abs(goal - corner[tower]).max() < 0.5:
                goal = corner[tower ^ 7]
            ray = cone(p, corner[tower], goal, 0.23)
            on = np.flatnonzero(ray > 0)
            rgb[on] += (ray[on] * (0.5 + 0.5 * s.ear.thump) * k["beam"] * alive)[:, None] * c["beam"]
    rgb *= s.light * (0.12 if hush else 1.0)  # lights out for a beat before the last run

    # --- the one in orange, last and brightest
    hot = c["orange"] * s.hero_light * alive
    home = corner[foot]
    if not chase:
        if st["hold"] > 0:
            y = TOP - STEP * st["grip"]
            r = st["ropes"][st["used"] % 2]
            body = np.abs(r["y"] - y) < 0.13
            rgb[r["idx"][body]] = hot * (0.75 if crossing else 0.8 + 0.2 * st["glow"])
    elif since < 0.9:                     # falling
        fall = (since / 0.9) ** 2           # the last metre, or the whole height on the last run
        y = 1.2 - 2.55 * fall if all_out else TOP - STEP * KNOTS - 0.95 * fall
        tail = 0.13 + (1.3 if all_out else 0.5) * since
        for i in range(4 if all_out else 1):
            r = st["ropes"][(st["used"] % 2 + i) % 4]
            body = (r["y"] > y - 0.13) & (r["y"] < y + tail)
            rgb[r["idx"][body]] = hot
    else:
        if since < 4:                     # the thud goes out along the floor
            out = np.hypot(p[:, 0] - home[0], p[:, 2] - home[2])
            ring = (np.abs(out - (since - 0.9) * 1.7) < 0.26) & (p[:, 1] < -1.0)
            rgb[ring] = hot
        for run in st["runs"][:4 if all_out else 2]:
            a, b = corner[run[0]], corner[run[1]]
            t = run[2] ** 0.6
            lit = capsule(p, a + (b - a) * max(0, t - 0.45), a + (b - a) * t, 0.25)
            m = np.flatnonzero(lit > 0)
            rgb[m] = rgb[m] * 0.15 + lit[m, None] * hot * (0.8 + 0.2 * st["glow"])
