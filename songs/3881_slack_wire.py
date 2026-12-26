"""A clown on a slack wire who keeps catching his own toe. One chalk-white wire sags down one front post, along the
floor and up the other, and twangs like a string whenever the bass plucks it. A cherry-red dot in two big mustard
shoes shuffles along it, one shoe per beat, and trips on nothing at every honk. A mustard ring of faces bobs round
the floor behind, and jumps to its feet on the kick; the striped big top turns a notch on the snare.

On the drop he trips properly: the wire flings him from corner to corner of the front, a smear behind him, and at each
landing he takes a bow in a burst of cherry. Then he juggles, then cartwheels as a huge striped wheel, then the whole
troupe runs on. When it's quiet there's only the wire and one clown hanging by a foot.
"""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bretripping", "artist": "", "bpm": 149.98, "seconds": 142}
SWATCHES = {"cherry": "#ff0828", "mustard": "#ffa800", "chalk": "#eef4ff", "sky": "#00a8d8"}
INKS = tuple(SWATCHES)


def hard(d, w=0.04):
    """1 where d is negative, with a hard side."""
    return np.clip(0.5 - d / w, 0, 1)


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # round the front from the middle of the floor: 1 bottom right, 3 top right, 4 middle of the top
    lap = np.where(np.abs(x) > np.abs(y), np.where(x > 0, 2 + y, -2 - y), np.where(y < 0, x, np.where(x > 0, 4 - x, -4 - x)))
    walk = (np.arctan2(x, z) / np.pi * 4).astype(np.float32)  # round the ring, 0 at the front
    # the wire is one strip on each front edge, the one nearest the crowd
    thread, front = (z > 0.97) & at.corner & (y < 0), (z > 0.72) & ~at.corner
    for e in np.unique(at.edge[front]):
        on = np.flatnonzero(front & (at.edge == e))
        cut = np.stack((z, y if np.ptp(x[on]) > 1 else x), 1)[on]
        thread[on[np.abs(cut - cut[np.lexsort((cut[:, 1], -np.round(cut[:, 0], 2)))[0]]).max(axis=1) < 0.03]] = True
    return {"hero": Hero("bass", 45, 260), "score": Score(), "lap": lap.astype(np.float32), "front": z > 0.72, "thread": thread,
            "spots": np.flatnonzero(z > 0.72), "near": lap[z > 0.72].astype(np.float32),
            "x": x, "y": y, "back": z < 0.72, "walk": walk, "faces": hard(np.abs(walk * 3 % 1 - 0.5) - 0.30, 0.1),
            "spoke": (np.arctan2(y, x) / (2 * np.pi)).astype(np.float32),
            "twang": 0.0, "phase": 0.0, "kick": 0.0, "snap": 0.0, "step": 0, "place": -1.0, "way": 1, "trip": 0.0,
            "fly": 9.0, "from": 0.0, "to": 0.0, "bow": 0.0, "roof": 0.0, "turned": 0.0, "wheel": 0.0, "time": 0.0,
            "work": 0.0, "hops": 0}


def render(f, rgb):
    k, c = f.state, f.colour
    h = k["hero"]
    s = k["score"].follow(f, h)
    ear, lap, front, x, y = s.ear, k["lap"], k["front"], k["x"], k["y"]
    beats = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        k["twang"] = k["bow"] = k["trip"] = 0.0
        k["fly"], k["place"] = 9.0, -1.0
    alive = min(1.0, 3 * f.energy)
    k["work"] += (float(s.drive) - k["work"]) * (1 - math.exp(-beats / 1.5))
    work = k["work"]
    k["time"] += beats
    act = s.scene % 4 if s.drops else -1 - s.opened // 32 % 2  # -1 the walk, -2 the walk with a few balls

    # --------------------------------------------------------------- what the music does to him
    if h.note:
        k["twang"], k["trip"] = 1.0, 1.0
    if ear.beat:
        k["kick"], k["step"] = 1.0, k["step"] + 1
    if ear.snap:
        k["snap"], k["roof"] = 1.0, k["roof"] + 1
    if s.drop or act == 0 and ear.beat and k["step"] % 2 == 0:
        k["hops"] += 1  # flung on to another corner, never the same one twice running
        corners = (1.0, -3.0, -1.0, 3.0)
        k["from"], k["to"], k["fly"] = corners[(k["hops"] - 1) % 4], corners[k["hops"] % 4], 0.0
    if s.drop:
        k["work"] = k["twang"] = k["snap"] = k["kick"] = k["bow"] = 1.0
    was = k["fly"]
    k["fly"] = min(9.0, k["fly"] + beats / 0.8)
    if was < 1 <= k["fly"]:
        k["bow"] = 1.0
    for name, last in (("twang", 0.9), ("trip", 0.4), ("kick", 0.35), ("snap", 0.35), ("bow", 0.6)):
        k[name] *= math.exp(-beats / last)
    k["phase"] += beats * (1 + ear.rumble)
    k["turned"] += (k["roof"] - k["turned"]) * (1 - math.exp(-beats / 0.12))
    k["wheel"] += beats / 8 * (0.4 + 1.2 * k["kick"]) * (-1 if f.reverse else 1)
    k["place"] += k["way"] * beats * 0.35 * (0.2 + alive) * (1 - 0.8 * k["trip"])
    if abs(k["place"]) > 2.4:
        k["way"] = -1 if k["place"] > 0 else 1
        k["place"] = 2.4 * (1 if k["place"] > 0 else -1)

    out = {n: np.zeros(len(lap), np.float32) for n in INKS}
    # --------------------------------------------------------------- the crowd of faces and the big top
    bob = k["faces"] * k["back"]
    tier = hard(y + 0.86 - 0.5 * k["kick"] * work)
    out["mustard"] += bob * tier * (0.16 + work * (0.35 + 0.45 * k["kick"]))
    stripe = (k["walk"] * 1.5 + k["turned"] * 0.5) % 1.0
    big = 1.0 if act >= 0 else 0.6  # the walk is smaller than what follows the drop
    tent = hard(0.84 - y) * work * big * (0.35 + 0.65 * k["snap"])
    out["cherry"] += tent * hard(np.abs(stripe - 0.25) - 0.20, 0.1)
    out["chalk"] += tent * hard(np.abs(stripe - 0.75) - 0.09, 0.1) * 0.6
    poles = k["back"] * hard(np.abs(y) - 0.84) * hard(((y * 1.5 - k["phase"] * 0.5) % 1.0) - 0.24, 0.1)
    out["sky"] += poles * work * big * (0.25 + 0.75 * h.level)

    # --------------------------------------------------------------- the wire, slack from corner to corner
    on_wire = front * hard(np.abs(lap) - 3.0)
    waves = 2 + (k["hops"] + k["step"] // 8) % 3
    shape = np.sin(lap * math.pi * waves / 3 + 0.4 * math.sin(k["phase"] * 9)) * math.cos(k["phase"] * math.pi)
    out["chalk"] += on_wire * k["thread"] * (0.25 + 0.20 * alive)
    pluck = k["twang"] * (0.3 + 0.7 * work) * (1.0 if act >= 0 else 0.65)
    out["chalk"] += on_wire * hard(0.70 - shape, 0.1) * pluck * 0.8
    out["sky"] += on_wire * hard(0.70 + shape, 0.1) * pluck * 0.8

    # --------------------------------------------------------------- the big scenes
    def clown(where, size=1.0, bright=1.0):
        """Red nose and body, and a big shoe each side that takes turns to lift."""
        far = (k["near"] - where + 4) % 8 - 4
        here = np.flatnonzero(np.abs(far) < 0.7 * size)  # only the few lights he covers
        d, spot = far[here], k["spots"][here]
        side = k["step"] % 2 * 2 - 1
        body = hard(np.abs(d) - 0.24 * size)
        shoes = hard(np.abs(np.abs(d) - (0.40 + 0.12 * k["kick"]) * size) - 0.11 * size)
        shoes = shoes * np.where(d * side > 0, 1.0, 0.35 + 0.65 * k["trip"])
        gone = 1 - np.maximum(body, hard(np.abs(d) - 0.62 * size))
        for ink in out.values():
            ink[spot] *= gone
        out["cherry"][spot] += body * bright
        out["mustard"][spot] += shoes * bright
        out["chalk"][spot] += hard(np.abs(d) - 0.06 * size) * bright

    if act == 1 or act == -2:  # juggling: balls run up one side, over the top and down the other
        many = 6 if act == 1 else 3
        for i in range(many):
            u = (k["time"] / 4 + i / many) % 1.0
            d = (lap - (1.2 + 5.6 * u) + 4) % 8 - 4
            ball = front * hard(np.abs(d) - 0.17 - 0.08 * k["kick"])
            out[("sky", "cherry", "chalk")[i % 3]] += ball * (0.5 + 0.5 * work)
    elif act == 2:  # the cartwheel: a wheel of fat spokes turning over the whole front
        turn = (k["spoke"] - k["wheel"]) * 5 % 1.0
        wheel = front * (0.55 + 0.45 * k["kick"])
        for ink in out.values():
            ink *= 1 - 0.9 * front
        out["cherry"] += wheel * hard(np.abs(turn - 0.3) - 0.17, 0.08)
        out["mustard"] += wheel * hard(np.abs(turn - 0.75) - 0.08, 0.08)
    if k["bow"] > 0.03:  # the bow, in a burst both ways from where he landed
        d = np.abs((lap - k["to"] + 4) % 8 - 4)
        out["cherry"] += front * hard(np.abs(d - 1.5 * (1 - k["bow"])) - 0.30) * k["bow"]
        out["mustard"] += front * hard(np.abs(d - 0.9 * (1 - k["bow"])) - 0.10) * k["bow"]

    light = float(s.light)
    for ink in out.values():
        ink *= light

    # --------------------------------------------------------------- the clown himself
    show = (0.25 + 0.75 * alive) * float(s.hero_light)
    if act == 0 or k["fly"] < 1.5:
        go = min(1.0, k["fly"])
        go = go * go * (3 - 2 * go)
        path = (k["to"] - k["from"] + 4) % 8 - 4
        where = k["from"] + path * go
        if go < 1:
            d = ((lap - where + 4) % 8 - 4) * (1 if path > 0 else -1)
            out["cherry"] += front * hard(np.maximum(d, -d - 2.2)) * np.clip(1 + d / 3.0, 0, 1) * show
        k["place"] = float(np.clip((where + 4) % 8 - 4, -2.4, 2.4))
        clown(where, 1.25 + 0.45 * k["bow"], show)
    elif act == 3:  # the troupe, all running the same way and all tripping together
        for i in range(4):
            clown(k["time"] * 0.5 + 2 * i + 0.35 * k["trip"], 0.8, show)
    elif act == 1:
        clown(0.35 * math.sin(k["time"] * math.pi / 2), 1.0, show)
    elif act == 2:
        clown(k["wheel"] * 8, 0.8, show)
    else:
        clown(k["place"] + 0.28 * k["trip"] * math.sin(k["phase"] * 12), 1.0 + 0.2 * k["trip"], show)

    ink = np.stack([out[n] for n in INKS], 1).astype(np.float32)
    rgb += ink @ np.stack([c[n] for n in INKS]).astype(np.float32)
    np.clip(rgb, 0, 1, out=rgb)
