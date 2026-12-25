"""The Overture. A song called Intro is the moment before a show, so the cube is a theatre with its house
curtain shut. Crimson velvet hangs in hard folds from a rail right round the frame, in two halves that meet
at the front and back; its hem always trails behind its top, like heavy cloth.

Intro: only footlights along the floor, one more lamp each bar, then a gold crack where the halves meet and
spots warming up behind it, seen only between the folds. Breakdown: the curtain is shut, the velvet turns to
moonlit blue, and the crack gets hotter as it builds. Drop: the halves are flung open, gold fringes tear
round the posts and bunch up on the sides, and hard limelight beams cross on the bare stage. Eight bars at
a time the curtain then swishes from side to side, is hoisted like a blind, or opens again. At the second
drop, or after the blind, it isn't opened at all: it's let go from the top and falls to the floor.
Hero: the lead. Every note is a followspot snapping to a new mark, pale green-white like real limelight,
higher for higher notes, and everything round it goes dark.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, cone, turned

API = 1
SONG = {"title": "Intro - XX Booty Mix", "artist": "Sander van Doorn", "bpm": 128, "seconds": 359}
SWATCHES = {"velvet": "#C00018", "moon": "#1A2CB8", "gold": "#FF9410", "lime": "#E6FFB4", "lamp": "#FF5A08"}
NODES = 10  # the cloth, from its rail down to its hem
# The followspot's marks on stage: posts and the middles between them
MARKS = np.array([(-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0)], np.float32) * 1.22


def setup(cube):
    at = Place(cube)
    ax, az = np.abs(at.x), np.abs(at.z)
    front = az >= ax
    # Along the rail: 0 where the halves meet, 1 at a post, 2 in the middle of a side
    rail = np.where(front, ax, 2 - az).astype(np.float32)
    side = np.where(at.x >= 0, 1, 0)
    lamp = np.floor(rail * 4).astype(int)
    bulb = (at.up < 0.07) & (np.abs(rail * 4 % 1 - 0.5) < 0.23)
    hang = (1 - at.up) * (NODES - 1)
    low = np.clip(hang.astype(int), 0, NODES - 2)
    return {"hero": Hero("lead", 300, 700), "score": Score(), "at": at, "rail": rail, "side": side,
            "lamp": lamp, "bulb": bulb, "low": low, "part": np.clip(hang - low, 0, 1).astype(np.float32),
            "order": cube.rng.permutation(8), "cloth": np.zeros((NODES, 2)), "speed": np.zeros(2),
            "folded": (cube.xyz * [1, 1, 0] + np.abs(cube.xyz) * [0, 0, 1]).astype(np.float32),
            "hoist": 0.0, "fell": 99.0, "act": 0, "sway": 0.0, "turn": 0.0, "blue": 0.0, "heat": 0.0, "thump": 0.0,
            "mark": 0, "spots": [], "kicks": 0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["spots"].clear()
        st["cloth"][:] = st["speed"][:] = 0
        st.update(hoist=0.0, fell=99.0, act=0, blue=0.0, heat=0.0)
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, pace):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / pace))

    if ear.beat:
        st["kicks"] += 1
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.35)
    thump = st["thump"] * s.drive
    n = st["kicks"]
    act = min(3, s.opened // 32)
    quiet = s.drive < 0.5
    show = s.since < 200 and s.storm > 0.3  # the curtain has been opened for good
    ease("blue", float(quiet and s.calm > 3), 2.0)
    ease("heat", min(1.0, s.calm / 40) if quiet else 0.0, 3.0 if quiet else 0.2)

    # --- the stagehands: where each half should be, and whether it's hoisted ----------------
    scene = s.scene % 4
    hoist = 0.0
    if quiet:
        goal = np.array([0.03, 0.03]) + 0.12 * st["heat"]
    elif show:
        swap = n // 4 % 2
        if scene == 0 or s.drops >= 2 and scene == 3:
            goal = np.array([1.72, 1.72])
        elif scene == 1:  # one side sweeps out as the other sweeps in
            goal = np.array([1.75, 0.35]) if swap else np.array([0.35, 1.75])
        elif scene == 2:
            goal, hoist = np.array([0.0, 0.0]), (0.25, 0.5, 0.72, 0.9)[n // 2 % 4]
        else:
            goal = np.array([1.7, 1.7]) if swap else np.array([0.5, 0.5])
    elif act == 0:
        goal = np.zeros(2)
    elif act == 1:  # somebody peeks out
        goal = np.full(2, 0.05 + 0.20 * (n // 4 % 2))
    else:
        peek = n // 4 % 4
        goal = np.array([(0.3, 0.8), (0.15, 0.15), (0.8, 0.3), (0.55, 0.55)][peek])
    st["speed"] += (90 * (goal - st["cloth"][0]) * (0.25 if quiet else 1) - 11 * st["speed"]) * min(beats, 0.1) * 0.45
    st["cloth"][0] = np.clip(st["cloth"][0] + st["speed"] * min(beats, 0.1) * 1.6, 0, 1.85)
    if s.drop:
        st["blue"] = st["heat"] = 0.0
        if s.drops % 2:
            st["cloth"][0] = 0.0
            st["speed"][:] = 9.0  # flung
        else:
            st["fell"] = 0.0
    if show and scene == 3 and st["act"] != 3:  # after the blind, the whole cloth is let go
        st["fell"] = 0.0
    st["act"] = scene if show else 0
    dropping = st["fell"] < 3
    if dropping:
        st["cloth"][:] = st["speed"][:] = st["hoist"] = 0.0
        st["fell"] += beats
        if st["fell"] >= 3:  # on the floor. The stage is bare
            st["cloth"][:] = 1.7
    top = 1.05 - 1.05 * min(1.0, (st["fell"] / 2.6) ** 2) if dropping else 1.05
    for i in range(1, NODES):
        st["cloth"][i] += (st["cloth"][i - 1] - st["cloth"][i]) * (1 - np.exp(-beats / 0.055))
    ease("hoist", hoist, 0.25)
    st["sway"] += beats * (0.05 + 0.07 * s.drive)

    # --- the cloth ---------------------------------------------------------------------------
    rail, up, side = st["rail"], g.up, st["side"]
    cloth = st["cloth"].astype(np.float32)
    edge = cloth[st["low"], side] * (1 - st["part"]) + cloth[st["low"] + 1, side] * st["part"]
    across = (rail - edge) / np.maximum(2 - edge, 0.12)  # 0 at the fringe, 1 where it's tied. Folds bunch up
    billow = 0.03 * np.sin(5 * up + 6.28 * st["sway"]) * (1.2 - up)
    fold = ((across + billow) * 4 + 0.25 * np.sin(6.28 * st["sway"])) % 1.0
    here = (across > 0) & (up > st["hoist"]) & (up < top)
    ridge = here * np.clip((0.27 - np.abs(fold - 0.5) * 2) * 9, 0, 1)
    colour = c["velvet"] + (c["moon"] - c["velvet"]) * st["blue"]
    lit = 0.22 + 0.18 * act if not s.drops else 0.7
    lit = (lit + 0.35 * thump) * s.drive + 0.6 * st["blue"] + 0.25 * s.storm
    rgb += colour * (ridge * lit * alive)[:, None]
    # Gold fringe: the leading side of each half, and the hem when it's off the floor
    moving = np.minimum(1.0, np.abs(st["speed"]) * 0.35)[side]
    fringe = np.clip(1.6 - np.abs(rail - edge) / (0.045 + 0.05 * moving), 0, 1) * (up > st["hoist"]) * (up < top)
    glow = (0.12 + 0.22 * act if not s.drops else 0.7) * s.drive + st["heat"] * 1.1
    rgb += c["gold"] * (fringe * (glow + 0.7 * moving) * alive)[:, None]
    if st["hoist"] > 0.05:
        rgb += c["gold"] * (np.clip(1.6 - np.abs(up - st["hoist"]) / 0.03, 0, 1) * (across > 0) * s.drive)[:, None]
    if dropping:
        rgb += c["gold"] * (1.3 * np.clip(1.6 - np.abs(up - top) / 0.05, 0, 1) * (top > 0.02))[:, None]

    # --- the spots behind it: hard beams, seen only where there's no cloth ---------------------
    st["turn"] += beats * (0.03 + 0.10 * s.storm)
    bare = 1 - 0.92 * here * (fold > 0.12)
    warm = 0.0 if act < 1 and not s.drops else 0.45 + 0.12 * act
    power = (warm * (0.4 + 0.6 * thump) * s.drive + 1.0 * s.storm * (0.6 + 0.4 * thump)) * alive
    if power > 0.01:
        swing = 0.75 * np.sin(6.28 * st["turn"] / 2)
        beams = [0.0, 0.0]
        for i in range(2):
            way = 1 if i % 2 else -1
            foot = (way * 0.9, -1.45, 0.9)
            p = turned(st["folded"] if show else f.cube.xyz, yaw=0.6 * way * swing, roll=way * (0.55 + swing), pitch=0.35 * way * swing, at=foot)
            beam = np.clip(0.5 - cone(p, 0.21) / 0.04, 0, 1)
            beams[i % 2] = np.maximum(beams[i % 2], beam * (1.0 if n % 2 == i % 2 else 0.45))
        for beam, hue in zip(beams, (c["lime"], c["gold"])):
            rgb += hue * (beam * bare * power).astype(np.float32)[:, None]

    # --- footlights: they warm up one by one, then kick in turn ----------------------------------
    on = min(8, 1 + s.opened // 4) if not s.drops else 8
    ready = st["order"][st["lamp"] % 8] < on
    turn = (st["lamp"] + n) % 2 == 0
    rgb += c["lamp"] * (st["bulb"] * ready * (0.18 + 0.9 * thump * turn) * (0.25 + 0.75 * s.drive) * alive)[:, None]

    # --- the followspot ----------------------------------------------------------------------------
    rgb *= (1 - 0.62 * h.shine) * s.light
    if h.note:
        st["mark"] = (st["mark"] + 1 + 2 * (h.pitch > 0.5)) % 8
        x, z = MARKS[st["mark"]]
        st["spots"] = st["spots"][-2:] + [[0.0, np.array([x, 0, z]), h.pitch]]
    for i, one in enumerate(st["spots"]):
        newest = i == len(st["spots"]) - 1
        one[0] += 0.0 if h.on and newest else beats
        fade = np.exp(-one[0] / (0.45 if newest else 0.16))
        if fade < 0.04:
            continue
        # A mid-stage mark is on a rail, floor or flies. One at a post can be at any height
        height = np.clip(one[2] * 2.4 - 1.2, -1.1, 1.1)
        if np.abs(one[1]).min() < 0.1:
            height = 1.25 if one[2] > 0.4 else -1.25
        for way in ((1, -1) if show else (1,)):
            gap = ball(f.cube.xyz - (one[1] * way + np.array([0, height, 0])).astype(np.float32), 0.50 * f.size)
            disc = np.clip(0.5 - gap / 0.03, 0, 1)
            rim = np.clip(1.4 - np.abs(gap) / 0.05, 0, 1)
            near = disc[:, None] > 0.5
            np.multiply(rgb, 1 - 0.8 * fade * near, out=rgb)
            rgb += c["lime"] * ((0.75 * disc + 0.5 * rim) * fade * alive * s.hero_light)[:, None]
