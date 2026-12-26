"""A wooden snake puzzle that only bends in ninety-degree clicks. A jointed run of walnut and maple
blocks lies along five edges. Each bar one brass hinge lets go, the tail behind it leaves its edges, its
far end sweeps the other two sides of the face, and it claps down a quarter turn away. Some tries are
blocked by its own body and bounce back. The lead knocks on one block after another, down the snake.
In a breakdown it hangs over green baize and turns very slowly. The drop finds the order: twelve clicks in
a row and it is a solid cube, two-tone all the way through. The second drop solves it from both ends."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "0402 - Sander Van Doorn - Ninety", "artist": "", "bpm": 132, "seconds": 428}
SWATCHES = {"walnut": "#a82a04", "maple": "#ffb14a", "brass": "#fff2cc", "baize": "#00a050"}
PER = 4  # blocks to an edge


def turn(path, j, a, b, tail):
    """The path after the part beyond joint j has turned a quarter, from axis a to axis b."""
    c, new = path[j], []
    for i, v in enumerate(path):
        if (i > j) if tail else (i < j):
            d = v ^ c
            d = (d & ~(a | b)) | (b if d & a else 0) | (a if d & b else 0)
            v = c ^ d
        new.append(v)
    return new


def moves(path):
    """Every quarter turn there is: (new path, joint, from, to, tail or head, fits)."""
    out = []
    for j in range(1, len(path) - 1):
        for tail in (True, False):
            a = path[j] ^ path[j + 1 if tail else j - 1]
            for b in (1, 2, 4):
                if b != a:
                    new = turn(path, j, a, b, tail)
                    out.append((new, j, a, b, tail, len(set(new)) == len(new)))
    return out


def setup(cube):
    at = Place(cube)
    legs = {}
    for a in range(8):
        for d in (1, 2, 4):
            idx, along = cube.route(a, a ^ d)
            along = np.clip(along, 0, 0.9999)
            block = (along * PER).astype(int)
            seam = np.abs(along * PER - block - 0.5) < 0.43
            legs[a, a ^ d] = (idx, along.astype(np.float32), block, seam.astype(np.float32))
    cell = np.clip((cube.xyz01 * 3).astype(int), 0, 2)
    code = cell[:, 0] * 9 + cell[:, 1] * 3 + cell[:, 2]
    order = [int(c) for c in np.unique(code)]
    order.sort(key=lambda c: float(np.median(at.edge[code == c])))
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "at": at, "legs": legs, "cell": cell,
            "odd": (cell.sum(axis=1) % 2).astype(np.float32), "cells": [np.flatnonzero(code == c) for c in order],
            "path": [7, 5, 4, 0, 2, 6], "swing": None, "clap": 0.0, "clapped": (0, 0), "beat": 0, "tries": 0,
            "notes": [], "step": 0, "thump": 0.0, "wide": 0.0, "slam": 0.0, "clicks": 0, "seen": False}


def try_turn(s, rng, length, stuck):
    every = moves(s["path"])
    pick = [m for m in every if m[5] != stuck] or every
    new, j, a, b, tail, fits = pick[int(rng.integers(len(pick)))]
    s["swing"] = {"new": new, "j": j, "a": a, "b": b, "tail": tail, "fits": fits, "go": 0.0, "length": length}


def render(f, rgb):
    st, c, dt, rng = f.state, f.colour, f.dt, f.cube.rng
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, n = s.ear, dt / s.span, f.cube.n
    if f.discontinuity:
        st["notes"].clear()
        st["swing"], st["clap"], st["slam"] = None, 0.0, 0.0
    alive = min(1.0, 0.15 + 3 * f.energy)
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.35)
    st["clap"] *= np.exp(-beats / 0.45)
    st["slam"] *= np.exp(-beats / 1.2)
    calm = s.drive < 0.45
    raging = s.storm > 0.6
    scene = s.scene % 4 if raging else -1
    solid, slices = scene == 0, scene == 3
    second = s.drops % 2 == 0 and s.drops > 0
    if s.drop:
        st["swing"], st["clicks"] = None, 0

    # --- one hinge at a time
    if ear.beat:
        st["beat"] += 1
        every = 1 if raging else 8 if calm else 4
        if st["swing"] is None and ear.beats % every == 0 and not solid and not slices:
            st["tries"] += 1
            try_turn(st, rng, 0.55 if raging else 5.0 if calm else 0.8, not raging and st["tries"] % 3 == 0)
    sw = st["swing"]
    if sw:
        sw["go"] += beats / sw["length"] / (1.0 if sw["fits"] else 1.4)
        if sw["go"] >= 1:
            if sw["fits"]:
                st["path"] = sw["new"]
            st["clap"], st["clapped"] = 1.0, (sw["j"], sw["tail"])
            st["swing"] = sw = None

    maple, walnut, brass = (np.zeros(n, np.float32) for _ in range(3))
    path, legs = st["path"], st["legs"]
    shown = 5 if s.drops or calm else min(5, 1 + s.opened // 16)  # it comes out of its box an edge at a time

    if solid or slices:
        # --- solved: every block of a three by three by three cube, light wood and dark
        flip = (ear.beats // 2 + second) % 2
        light = np.abs(st["odd"] - flip)
        there = np.ones(n, np.float32)
        if solid and s.drops and s.since < 40:
            k = 1 + s.since * 2  # a click every half beat
            place = np.minimum(at.edge, 11 - at.edge) * 2 if second else at.edge
            there = (place <= k).astype(np.float32)
            newest = np.clip(1 - (k - place) / 1.7, 0, 1) * there
            brass += newest * 0.95
            if int(k) != st["clicks"]:
                st["clicks"] = int(k)
                if st["clicks"] == 12:
                    st["slam"] = 1.0
        elif slices:
            # one slice pulled out at a time, first one way through the block, then another
            axis = (ear.beats // 8) % 3
            there = (st["cell"][:, axis] == (0, 1, 2, 1)[(ear.beats // 2) % 4]).astype(np.float32)
        maple += light * there * (0.75 + 0.35 * st["thump"])
        walnut += (1 - light) * there * (0.42 if slices else 0.15 + 0.35 * st["slam"] ** 3)
        brass += st["slam"] * at.corner * 0.6
    else:
        # --- the snake
        bodies = [(path, 1.0)]
        if scene == 2:  # two of them, each on the far side of the other
            bodies = [(path[:4], 1.0), ([v ^ 7 for v in path[:4]], 1.0)]
        level = (0.42 if calm else 0.72) * alive + 0.25 * raging
        for who, (body, much) in enumerate(bodies):
            for i in range(min(shown, len(body) - 1)):
                idx, along, block, seam = legs[body[i], body[i + 1]]
                part = level * much
                if sw and ((i >= sw["j"]) if sw["tail"] else (i < sw["j"])):
                    part *= 0.10 if sw["fits"] else 0.35  # it has let go of this edge
                elif st["clap"] > 0.02:
                    j, tail = st["clapped"]
                    if (i >= j) if tail else (i < j):
                        part *= 1 + 0.9 * st["clap"]
                dark = (block + i * PER + who) % 2
                maple[idx] = np.maximum(maple[idx], (1 - dark) * seam * part)
                walnut[idx] = np.maximum(walnut[idx], dark * seam * part * 0.85)
            for i in range(1, min(shown, len(body) - 1)):  # a brass pin in each hinge, pushed by the kick
                pin = f.cube.corner[body[i]]
                brass[pin] = np.maximum(brass[pin], (0.55 * st["thump"] * s.drive + 0.05) * alive)
        if sw:
            # the loose end sweeps past the two far sides of the face: this is the quarter turn
            go = sw["go"] if sw["fits"] else 0.55 * np.sin(np.pi * min(1.0, sw["go"]))
            if not calm:
                go = go ** 1.6
            hinge = path[sw["j"]]
            a, b = sw["a"], sw["b"]
            for m, base in enumerate((hinge, hinge ^ 7) if scene == 2 else (hinge,)):
                for leg, (p, q) in enumerate(((base ^ a, base ^ a ^ b), (base ^ a ^ b, base ^ b))):
                    idx, along, _, _ = legs[p, q]
                    gap = 2 * go - (along + leg)
                    head = (np.abs(gap) < 0.16).astype(np.float32)
                    trail = np.clip(1 - gap / 0.6, 0, 1) * (gap > 0)
                    brass[idx] = np.maximum(brass[idx], head * (0.55 if calm else 1.0) * alive)
                    walnut[idx] = np.maximum(walnut[idx], trail * 0.55 * alive * sw["fits"])
                if not sw["fits"] and 0.35 < sw["go"] < 0.75:  # wood on wood
                    walnut[f.cube.corner[base ^ a ^ b]] = 1.0

    # --- the table under it, only when the music rests
    st["wide"] += (calm * alive - st["wide"]) * (1 - np.exp(-beats / (3.0 if calm else 0.4)))
    if s.drop:
        st["wide"] = 0.0
    if st["wide"] > 0.01:
        rgb += c["baize"] * ((at.up < 0.10) * ~at.post * 0.30 * st["wide"])[:, None]
    quiet = 1 - 0.45 * h.shine
    rgb += c["maple"] * (maple * quiet)[:, None]
    rgb += c["walnut"] * (walnut * quiet)[:, None]
    rgb += c["brass"] * brass[:, None]
    rgb *= s.light

    # --- the lead knocks on the blocks, one after another
    if h.note:
        st["step"] += 1
        st["notes"] = st["notes"][-3:] + [[0.0, st["step"]]]
    for one in st["notes"]:
        one[0] += 0.0 if h.on and one is st["notes"][-1] else beats
        glow = float(np.exp(-one[0] / 0.4))
        if glow < 0.04:
            continue
        if solid or slices:
            spots = [st["cells"][one[1] * 3 % len(st["cells"])]]
        else:
            k = one[1] % (min(shown, 3 if scene == 2 else 5) * PER)
            spots = []
            for body in ((path, [v ^ 7 for v in path]) if scene == 2 else (path,)):
                idx, _, block, _ = legs[body[k // PER], body[k // PER + 1]]
                spots.append(idx[block == k % PER])
        for spot in spots:
            rgb[spot] = np.maximum(rgb[spot], c["brass"] * (1.0 * glow * alive * s.hero_light))
