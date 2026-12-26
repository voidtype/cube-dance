"""The drawing of a cube that won't stay put. It's inked like a textbook: the near square in solid white line, the far
one dashed, as hidden edges are. Then your eye flips it: the squares run through each other along the four edges between and
the solid one is at the back. The intro inks it stroke by stroke. In the breakdown neither can settle.
At the drop both claim to be the front, one cyan and one red. On the hits they burst through each other and
swap: the winner is a thick solid line, the loser only crop marks at the corners. Later the drawing flips about other axes, and after the second drop it is two rival corners, a cyan Y and
a red Y at opposite ends, each shooting out along its three edges to say it is the nearest."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mat Zo & Olan - Illusion of Depth - 04 Problems", "artist": "", "bpm": 128, "seconds": 348}
SWATCHES = {"ink": "#eef2ff", "cyan": "#00d8ff", "red": "#ff1424", "pencil": "#5a66a8"}
KNOBS = {"front": Knob(1.0, 0.3, 1.4), "back": Knob(0.6, 0.1, 1.0)}
PADS = {"flip": Pad("fire", "cyan"), "both": Pad("hold", "red")}


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    # Which way each light's own edge runs, and how far along it the light is
    axis = np.abs(p).argmin(axis=1)
    run = p[np.arange(cube.n), axis]
    dash = ((run * 3.5 + 0.25) % 1.0 < 0.5).astype(np.float32)
    # A pen's path round the square across each axis, 0 to 4
    pens = []
    for k in range(3):
        u, v = p[:, (k + 1) % 3], p[:, (k + 2) % 3]
        top = np.abs(v) >= np.abs(u)
        path = np.where(top, np.where(v > 0, 0 + (u + 1) / 2, 2 + (1 - u) / 2), np.where(u > 0, 1 + (1 - v) / 2, 3 + (v + 1) / 2))
        pens.append(path.astype(np.float32))
    # The three edges that meet at each corner
    signs = np.sign(p)
    ends = np.sign(np.asarray(cube.corner_xyz))
    touch = np.zeros((8, cube.n), bool)
    for c in range(8):
        same = signs == ends[c]
        same[np.arange(cube.n), axis] = True
        touch[c] = same.all(axis=1)
    # The outermost strips only, for a thin line, and how far each light is from the middle of its edge
    outer = np.sort(np.abs(p), axis=1)[:, 1:].min(axis=1) > 0.94
    dash = dash * outer
    return {"outer": outer.astype(np.float32), "off": np.abs(run), "hero": Hero("stab", 300, 1600), "score": Score(), "p": p, "dash": dash, "pens": pens, "touch": touch,
            "gaps": at.gaps.astype(np.float32), "between": [np.abs(p[:, k]) < 0.85 for k in range(3)],
            "side": 1.0, "d": 1.0, "axis": 2, "gone": 9.0, "clock": 0.0, "ink": 0.0, "hit": 0.0, "burst": 99.0,
            "fast": 0.0, "slow": 0.0, "peak": 1e-3, "quiet": 0.0, "big": False, "drops": 0, "since": 999.0, "lead": 0, "corner": 7,
            "flips": 0, "waiting": False}


def weigh(f, st, s):
    """Loudness against the last few bars, for when no deck says where the chorus is."""
    wave, dt = f.audio.wave, f.dt
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.3 * f.audio.level
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-dt / 0.35))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-dt / 4.5))
    st["peak"] = max(st["slow"], st["peak"] * np.exp(-dt / 300), 1e-3)
    st["since"] += dt / s.span
    jump = st["fast"] > (1.28 if st["drops"] else 1.45) * st["slow"] and st["fast"] > 0.85 * st["peak"] and s.ear.beats > 24 and st["since"] > 32
    st["waiting"] = st["waiting"] or bool(jump) and not st["big"]
    drop = st["waiting"] and s.ear.beat or s.drop and st["since"] > 32
    st["quiet"] = st["quiet"] + dt / s.span if st["slow"] < 0.66 * st["peak"] else 0.0
    if drop:
        st["big"], st["waiting"], st["since"], st["quiet"] = True, False, 0.0, 0.0
        st["drops"] += 1
    elif st["quiet"] > 4 and st["since"] > 24:
        st["big"] = False
    elif not st["big"] and s.opened > 176 and s.drive > 0.9 and st["quiet"] == 0:
        st["big"] = True  # mixed in halfway
    return bool(drop)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, a, span = s.ear, f.audio, s.span
    beats = dt / span
    if f.discontinuity:
        st.update(big=False, drops=0, since=999.0, waiting=False, fast=0.0, slow=0.0, gone=9.0, burst=99.0, ink=0.0, d=st["side"])
    drop = weigh(f, st, s)
    big = st["big"] or f.pad["both"].held
    calm = not big and (s.drive < 0.5 or st["drops"] > 0)
    alive = float(min(1.0, 4 * f.energy))
    st["clock"] += beats
    st["gone"] += beats
    st["burst"] += beats
    st["ink"] += beats
    scene = int(st["since"] // 32) if st["drops"] else 0
    rivals = big and st["drops"] > 1 and scene % 2 == 0  # two corners instead of two squares

    # --- when it flips ------------------------------------------------------------------
    hit = h.note or ear.kick
    if big:
        flip = hit and st["gone"] > (0.8 if scene % 4 == 3 else 1.7)
    elif calm:
        flip = h.note and st["gone"] > 6 or st["gone"] > 16
    else:
        act = s.opened // 16
        flip = st["ink"] > 9 and hit and st["gone"] > (7.5 if act < 2 else 3.5 if act < 4 else 1.7)
    if drop:
        st["burst"], flip, st["d"] = 0.0, True, 0.0
    if flip or f.pad["flip"].pressed:
        st["side"], st["gone"] = -st["side"], 0.0
        st["flips"] += 1
        if big:
            if scene % 4 == 3 and st["flips"] % 2 == 0:
                st["axis"] = (st["axis"] + 1) % 3  # now it tumbles
            elif scene % 4 < 3:
                st["axis"] = (2, 0, 1)[scene % 4]
            if st["flips"] % 4 == 0:
                st["corner"] = (st["corner"] + 3) % 8
        elif calm:
            st["axis"] = 2
    st["hit"] = 1.0 if hit else st["hit"] * float(np.exp(-dt / (0.35 * span)))
    # How long a flip takes: a blink in the drop, most of a bar when it floats
    slow = 0.09 if big else 1.6 if calm else 0.22
    old = st["d"]
    st["d"] += (st["side"] - st["d"]) * (1 - float(np.exp(-beats / slow)))
    if abs(st["side"] - st["d"]) < 0.03:
        st["d"] = st["side"]
    d = float(st["d"])
    k = st["axis"]
    v, dash = st["p"][:, k], st["dash"]
    smear = min(0.35, abs(d - float(old)) * 0.8)

    def square(place, half=0.14):
        """The drawing's square, wherever it is on its way through."""
        return np.clip((half + smear - np.abs(v - place)) / 0.03 + 0.5, 0, 1).astype(np.float32)

    # --- the four edges between the squares, only pencilled in ----------------------------------
    drawn = 1.0 if big or calm else float(np.clip((st["ink"] - 8) / 2, 0, 1))
    if not rivals:
        rgb += c["pencil"] * (st["between"][k] * dash * float((0.0 if big else 0.28) * drawn * alive))[:, None]

    if rivals:
        # Two corners, each sure it's the near one
        near, far = st["corner"], 7 - st["corner"]
        reach = 0.30 + 0.75 * float(np.exp(-st["gone"] / 0.55))
        for which, tint, claims in ((near, c["cyan"], st["side"] > 0), (far, c["red"], st["side"] < 0)):
            long = reach if claims else 0.24
            arm = st["touch"][which] * np.clip((long - st["gaps"][:, which]) / 0.02 + 0.5, 0, 1)
            power = f.knob["front"] * (0.9 + 0.25 * st["hit"]) if claims else f.knob["back"]
            rgb += tint * (arm * float(power * alive)).astype(np.float32)[:, None]
            if claims:  # a white tip on each of the three strokes
                tip = st["touch"][which] * np.clip(1.5 - np.abs(st["gaps"][:, which] - long) / 0.035, 0, 1)
                rgb += c["ink"] * (tip * float(alive * min(1.0, 2 * st["hit"]))).astype(np.float32)[:, None]
    elif big:
        # Both solid. Whoever was hit last shouts, the other glowers.
        front, back = square(d), square(-d)
        # The loser is only crop marks, short strokes at each corner. The winner is a thick solid line that the
        # argument eats away from the middle of each edge until the next hit.
        eaten = min(0.5, max(0.0, st["gone"] - 0.5) * 0.4)
        whole = np.clip((st["off"] - eaten) / 0.02, 0, 1)
        marks = (st["off"] > 0.55).astype(np.float32)
        front = front * (whole if st["side"] > 0 else marks)
        back = back * (marks if st["side"] > 0 else whole)
        shout = float(f.knob["front"] * (0.95 + 0.2 * st["hit"]) * alive)
        glower = float(f.knob["back"] * alive)
        turn = st["side"] > 0
        one, two = c["cyan"], c["red"]
        # cyan always travels with d and red against it, so each really changes ends
        rgb += one * (front * (shout if turn else glower))[:, None] + two * (back * (glower if turn else shout))[:, None]
        if abs(d) < 0.7:  # white where they go through each other
            rgb += c["ink"] * (np.maximum(front, back) * float((0.7 - abs(d)) * alive))[:, None]
    else:
        pen = st["pens"][k]
        # In the intro the solid square is inked first, an edge every two beats, then the dashed one
        first = np.clip((st["ink"] / 2 - pen) / 0.03, 0, 1) if st["ink"] < 8.2 and not calm else 1.0
        second = drawn
        near = square(d) * first * st["outer"]
        far = square(-d) * dash * second
        if calm:
            # Neither can settle. The solid line gives way to the dashes as it goes.
            sure = 0.5 + 0.5 * d * st["side"]
            near = near * (dash + (1 - dash) * float(np.clip(sure, 0, 1)))
            level, lower = 0.36 + 0.30 * h.level, 0.26
        else:
            level, lower = 0.70 + 0.25 * st["hit"], 0.34
        rgb += c["ink"] * (near * float(level * alive * f.knob["front"])).astype(np.float32)[:, None]
        rgb += c["pencil"] * (far * float(lower * 1.6 * alive)).astype(np.float32)[:, None]
        if st["ink"] < 8.2 and not calm:  # the nib
            nib = np.clip(1.5 - np.abs(pen - st["ink"] / 2) / 0.06, 0, 1) * square(d)
            rgb += c["cyan"] * (nib * float(alive)).astype(np.float32)[:, None]

    # --- the drop: they burst out of the middle, leaving the four edges between alight behind them ------------
    if st["burst"] < 3 and not rivals:
        gone = st["burst"]
        out = np.clip((gone * 3.0 - np.abs(v)) / 0.05, 0, 1) * st["between"][k] * float(np.exp(-gone / 0.9))
        half = (v > 0) == (st["side"] > 0)
        rgb += (c["cyan"] * (out * half * 0.9)[:, None] + c["red"] * (out * ~half * 0.9)[:, None]).astype(np.float32)
    rgb *= max(s.light, 0.0)
    f.light("flip", c["cyan"] if st["side"] > 0 else c["red"], 0.4 + 0.6 * st["hit"])
