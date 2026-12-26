"""A sliding-block puzzle with one gap. Five slabs of terracotta, slate and cream sit in the corners of the cube, almost
dark, and a tall teal block is boxed in at the back. It can't get out, only shiver.

Hero: each note shunts one slab along an edge into the gap, where it stops dead and glows. The kick makes the teal
block bump against its neighbours. In a breakdown the slabs barely glow and the teal one breathes.
Drop: the slabs are pushed out through the walls and the way opens. The teal block slides down the side of the cube
and clean out of the front, and where it stood only its cool outline is left. Then blocks sail through the empty frame
one at a time, two pass through each other, and four go round one side in step like a conveyor. After that the
puzzle locks again, so the way out is found more than once. From the second drop on, it leaves by the other wall."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Moving On", "artist": "Break", "bpm": 174, "seconds": 318}
SWATCHES = {"terracotta": "#d9441a", "slate": "#3f62a8", "cream": "#ffdca6", "teal": "#00c2a4", "cool": "#7fdcff"}
PAINT = ("terracotta", "cream", "slate", "terracotta", "cream")
# How far each slab reaches along x, y and z, where 1 is half an edge: flat ones, tall ones, long ones
SHAPE = np.array([(0.95, 0.42, 0.95), (0.42, 0.95, 0.80), (0.95, 0.80, 0.42), (0.60, 0.95, 0.60), (0.95, 0.32, 0.70)])
TEAL_HOME = np.array([0.55, 0.0, -0.55])
TEAL_SIZE = np.array([0.50, 1.10, 0.50])
# Ways through the empty frame: (goes along, long along, which way, which side)
WAYS = ((0, 1, -1, 1), (1, 0, 1, 1), (2, 1, 1, -1), (0, 2, 1, -1), (1, 2, -1, 1), (2, 0, -1, 1))
LOOP = (1, 3, 7, 5)  # the four corners of the front


def corner(i):
    return np.array([1.0 if i & 4 else -1.0, 1.0 if i & 2 else -1.0, 1.0 if i & 1 else -1.0])


def setup(cube):
    p = (cube.xyz / 1.35).astype(np.float32)
    return {"hero": Hero("lead", 300, 1000), "score": Score(), "p": p.T.copy(), "rng": np.random.default_rng(485),
            **fresh()}


def fresh():
    return {"cells": [0, 1, 2, 3, 5], "gap": 7, "came": [None] * 5, "went": np.full(5, 9.0), "heat": np.zeros(5),
            "last": -1, "queue": 0, "wait": 9.0, "free": False, "out": 99.0, "home": 9.0, "bump": 0.0, "since_beat": 1.0, "away": 0}


def paint(st, rgb, at, size, tone, power, lead=None):
    """A solid block: hard sides, lit where the frame is inside it. The face it leads with is brighter."""
    if power < 0.01:
        return
    p = st["p"]
    lit = np.abs(p[0] - float(at[0])) < float(size[0])
    lit &= np.abs(p[1] - float(at[1])) < float(size[1])
    lit &= np.abs(p[2] - float(at[2])) < float(size[2])
    on = np.flatnonzero(lit)
    if not len(on):
        return
    if lead is None:
        rgb[on] += tone * float(power)
        return
    axis, way = lead
    face = (p[axis][on] - float(at[axis])) * way > float(size[axis]) - 0.13
    rgb[on] += np.outer(np.where(face, 1.35, 0.72) * float(power), tone).astype(np.float32)


def seat(i, shape):
    """The middle of a slab pushed into corner i."""
    return corner(i) * (1.06 - shape / 2)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(fresh())
    alive = min(1.0, 3 * f.energy)

    # Is the way open? Every fourth scene, and in a breakdown, the puzzle locks again
    open_ = (s.drops > 0 or s.opened > 96) and s.calm < 8 and s.scene % 4 != 3
    if s.drop or open_ and not st["free"]:
        st.update(free=True, out=0.0)
        st["away"] += 1
    elif st["free"] and not open_:
        st.update(fresh() | {"home": 0.0, "away": st["away"]})
        st["heat"][:] = 0.8
    st["out"] += beats
    st["home"] += beats
    st["went"] += beats
    st["wait"] += beats
    st["heat"] *= np.exp(-beats / 1.6)
    st["bump"] = 1.0 if ear.kick else st["bump"] * np.exp(-beats / 0.25)
    st["since_beat"] = 0.0 if ear.beat else st["since_beat"] + beats
    free, out = st["free"], st["out"]

    # One slab at a time, each into the one gap
    if h.note:
        st["queue"] = min(2, st["queue"] + 1)
    elif ear.beat and st["wait"] > 4 and alive > 0.5:
        st["queue"] = 1
    if st["queue"] and st["wait"] > 0.5 and st["home"] > 1:
        near = [i for i, at in enumerate(st["cells"]) if (at ^ st["gap"]) in (1, 2, 4)]
        fresh_ = [i for i in near if i != st["last"]] or near
        i = fresh_[int(st["rng"].integers(len(fresh_)))]
        st["came"][i], st["cells"][i], st["gap"] = st["cells"][i], st["gap"], st["cells"][i]
        st["went"][i] = 0.0
        st["heat"][i] = 1.0
        st.update(last=i, queue=st["queue"] - 1, wait=0.0)

    quiet = 1 - s.drive
    floor = 0.0 if free else (0.085 + 0.03 * quiet) * alive
    scene = s.scene % 4 if free else 3
    for i in range(5):
        shape = SHAPE[i]
        at, lead = seat(st["cells"][i], shape), None
        go = min(1.0, st["went"][i] / 0.5)
        if st["came"][i] is not None and go < 1:
            was = seat(st["came"][i], shape)
            axis = int(np.argmax(np.abs(at - was)))
            lead = (axis, 1 if at[axis] > was[axis] else -1)
            at = was + (at - was) * (go * go * (3 - 2 * go)) ** 0.7
        power = floor + 0.95 * st["heat"][i] * alive * (0.75 if free else 1.0)
        if free and out < 1.2:  # shoved out through the nearest wall
            push = corner(st["cells"][i])
            axis = 0 if i % 2 else 2
            if st["away"] % 2 == 0:
                axis = 2 - axis
            at = at + np.eye(3)[axis] * push[axis] * 1.9 * out ** 2
            power = 0.9 * (1 - 0.5 * out) * (out < 1.1)
            lead = (axis, push[axis])
        elif free and (scene == 2 or out < 6):
            continue
        paint(st, rgb, at, shape / 2, c[PAINT[i]], power, lead)
        # The clack as it hits the end
        if 0.5 <= st["went"][i] < 0.75 and not free:
            paint(st, rgb, seat(st["cells"][i], np.full(3, 0.36)), np.full(3, 0.18), c["cream"], 0.7)

    glow = alive * (0.62 + 0.38 * ear.thump)
    if not free:
        # Boxed in: it leans on its neighbours with every kick and gets nowhere
        at = TEAL_HOME.copy()
        if st["home"] < 1.5:
            at[0] += 1.6 * (1 - st["home"] / 1.5) ** 2
        at[2] += 0.10 * st["bump"] * s.drive
        breath = 0.30 + 0.12 * np.sin(np.pi * f.t / (4 * s.span)) + 0.30 * st["bump"] * s.drive + 0.35 * ear.lift
        paint(st, rgb, at, TEAL_SIZE, c["teal"], alive * breath)
    else:
        # The place it left: two cool lines where its sides were
        p = st["p"]
        gone = np.clip((out - 1) / 2, 0, 1) * np.exp(-max(0, out - 3) / 10)
        if gone > 0.02:
            hole = (np.abs(np.abs(p[0] - 0.55) - 0.5) < 0.035) & (p[2] < 0) | (np.abs(np.abs(p[2] + 0.55) - 0.5) < 0.035) & (p[0] > 0)
            rgb[hole] += c["cool"] * float(0.8 * gone)
        if out < 4:  # clean out of the side
            at = TEAL_HOME.copy()
            axis, way = (2, 1) if st["away"] % 2 else (0, -1)
            at[axis] += way * (0.16 * out + 0.20 * out ** 2) * 1.05
            paint(st, rgb, at, TEAL_SIZE, c["teal"], 1.15, (axis, way))
        elif scene == 2:  # four in step round the front, one corner a beat
            step = ear.beats
            go = min(1.0, st["since_beat"] / 0.45)
            for j in range(4):
                shape = SHAPE[(0, 1, 2, 4)[j]] * 0.8
                b, a = LOOP[(j + step) % 4], LOOP[(j + step - 1) % 4]
                was, to = seat(a, shape), seat(b, shape)
                axis = int(np.argmax(np.abs(corner(b) - corner(a))))
                tone = c[("terracotta", "teal", "slate", "cream")[j]]
                paint(st, rgb, was + (to - was) * go * go * (3 - 2 * go), shape / 2, tone,
                      glow * (0.9 if j == 1 else 0.55), (axis, corner(b)[axis]) if go < 1 else None)
        else:
            trip, w = int(out // 4), out % 4 / 4
            pair = 2 if scene == 1 else 1
            spots = []
            for j in range(pair):
                along, long_, way, side = WAYS[(trip + 3 * st["away"]) % 6]
                way, side = (way, side) if j == 0 else (-way, side)
                rest = 3 - along - long_
                at, size = np.zeros(3), np.zeros(3)
                at[along], size[along] = way * (-1.75 + 3.5 * w), 0.38 if pair == 2 else 0.46
                size[long_] = 1.1
                at[rest], size[rest] = side * 0.55, 0.5
                tone = c["teal"] if j == 0 else c["terracotta"]
                paint(st, rgb, at, size, tone, glow * 1.1, (along, way))
                spots.append((at, size))
            if pair == 2:  # where they pass through each other
                (a, sa), (b, sb) = spots
                low, high = np.maximum(a - sa, b - sb), np.minimum(a + sa, b + sb)
                if (high > low).all():
                    paint(st, rgb, (low + high) / 2, (high - low) / 2, c["cream"], 1.0)
    rgb *= float(max(s.light, 0.6 * s.hero_light))
