"""A sliding-block puzzle with one gap. Slabs of terracotta, slate and cream sit almost dark in the corners of the cube, and
a tall teal block is boxed in among them at the front. It can't get out, only shove.

Hero: each note shunts one slab along an edge into the gap, where it stops dead and glows. The kick makes the teal
block bump its neighbours. Before a drop the slabs die down, and the last beat is black.
Drop: the teal block fills the whole front at once and shoves every slab out through the walls. Then it goes itself:
out of the side the first time, up through the roof the second, and split in two the third. After that big blocks sail
across the open front, always two or more, cream where they pass through each other, or go round it in step like
a conveyor. Every fourth scene the puzzle locks again, so the way out is found more than once."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Moving On", "artist": "Break", "bpm": 174, "seconds": 318}
SWATCHES = {"terracotta": "#d9441a", "slate": "#3f62a8", "cream": "#ffdca6", "teal": "#00c2a4", "cool": "#7fdcff"}
PAINT = ("terracotta", "cream", "slate", "terracotta", "cream")
# How far each slab reaches along x, y and z, where 1 is half an edge: flat ones, tall ones, long ones
SHAPE = np.array([(0.95, 0.42, 0.95), (0.42, 0.95, 0.80), (0.95, 0.80, 0.42), (0.60, 0.95, 0.60), (0.95, 0.32, 0.70)])
TEAL_HOME = np.array([0.0, 0.0, 0.62])  # boxed in at the front
TEAL_SIZE = np.array([0.42, 1.10, 0.45])
# Each scene's blocks: colour, the way it goes, where along the other way it sits, half its length, how far behind
ACTS = (
    (("teal", 0, 1, 0.0, 0.62, 0.0), ("terracotta", 1, -1, 0.0, 0.42, 0.5)),       # one across, one down
    (("teal", 1, 1, -0.55, 0.62, 0.0), ("terracotta", 1, -1, 0.55, 0.62, 0.0), ("cream", 0, 1, 0.0, 0.26, 0.5)),  # two lifts
)
LOOP = (1, 3, 7, 5)  # the four corners of the front


def corner(i):
    return np.array([1.0 if i & 4 else -1.0, 1.0 if i & 2 else -1.0, 1.0 if i & 1 else -1.0])


def setup(cube):
    p = (cube.xyz / 1.35).astype(np.float32)
    return {"hero": Hero("lead", 300, 1000), "score": Score(), "p": p.T.copy(), "rng": np.random.default_rng(485),
            **fresh()}


def fresh():
    return {"cells": [0, 1, 2, 3, 5], "gap": 7, "came": [None] * 5, "went": np.full(5, 9.0), "heat": np.zeros(5),
            "last": -1, "queue": 0, "wait": 9.0, "free": False, "out": 99.0, "home": 9.0, "bump": 0.0, "since_beat": 1.0, "away": 0, "shoved": False}


def paint(st, rgb, at, size, tone, power, lead=None):
    """A solid block with hard sides, in front of whatever was there. The face it leads with is brighter."""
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
        rgb[on] = tone * float(power)
        return
    axis, way = lead
    face = (p[axis][on] - float(at[axis])) * way > float(size[axis]) - 0.13
    rgb[on] = np.outer(np.where(face, 1.35, 0.85) * float(power), tone).astype(np.float32)


def seat(i, shape):
    """The middle of a slab pushed into corner i."""
    return corner(i) * (1.06 - shape / 2)


def which_drop(f, heard):
    """How many drops the song has had. The deck knows even if we joined halfway."""
    song = f.track
    if not song or not song.phrases or song.elapsed is None:
        return heard
    kinds = [""] + [p.kind for p in song.phrases]
    return sum(p.kind == "chorus" != was and p.time <= song.elapsed + 0.3 for was, p in zip(kinds, song.phrases))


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
        st.update(free=True, out=0.0, shoved=bool(s.drop))
        st["away"] = max(1, which_drop(f, s.drops)) if s.drop else st["away"] + 1
    elif st["free"] and not open_:
        st.update(fresh() | {"home": 0.0, "away": st["away"]})
        st["heat"][:] = 0.8
    for name in ("out", "home", "went", "wait"):
        st[name] = st[name] + beats
    st["heat"] = st["heat"] * np.exp(-beats / (2.6 if s.drive > 0.5 else 1.4))
    st["bump"] = 1.0 if ear.kick else st["bump"] * np.exp(-beats / 0.35)
    st["since_beat"] = 0.0 if ear.beat else st["since_beat"] + beats
    free, out = st["free"], st["out"]
    # Sixteen beats before a drop the colour drains out of the slabs, and the last beat is black
    drain = 1.0 if out < 8 and free or s.togo > 90 else float(np.clip((s.togo - 3) / 13, 0.22, 1))

    # One slab at a time, each into the one gap. While the drums play somebody always has a go
    if h.note:
        st["queue"] = min(2, st["queue"] + 1)
    elif ear.beat and st["wait"] > (0.9 if s.drive > 0.5 and drain == 1 else 3) and alive > 0.3:
        st["queue"] = 1
    if not free and st["queue"] and st["wait"] > 0.6 and st["home"] > 1:
        near = [i for i, at in enumerate(st["cells"]) if (at ^ st["gap"]) in (1, 2, 4)]
        fresh_ = [i for i in near if i != st["last"]] or near
        i = fresh_[int(st["rng"].integers(len(fresh_)))]
        st["came"][i], st["cells"][i], st["gap"] = st["cells"][i], st["gap"], st["cells"][i]
        st["went"][i] = 0.0
        st["heat"][i] = 1.0
        st.update(last=i, queue=st["queue"] - 1, wait=0.0)

    beat = 0.80 + 0.20 * ear.thump
    if not free:
        # Boxed in: it leans on its neighbours with every kick and gets nowhere
        at = TEAL_HOME.copy()
        if st["home"] < 1.5:
            at[0] += 1.6 * (1 - st["home"] / 1.5) ** 2
        at[0] += 0.16 * st["bump"] * s.drive * (1 if ear.beats % 2 else -1)
        breath = 0.26 + 0.05 * np.sin(np.pi * f.t / (4 * s.span)) + 0.55 * st["bump"] * s.drive
        paint(st, rgb, at, TEAL_SIZE, c["teal"], alive * breath * drain)
        for i in range(5):
            shape = SHAPE[i]
            at, lead = seat(st["cells"][i], shape), None
            go = min(1.0, st["went"][i] / 0.5)
            if st["came"][i] is not None and go < 1:
                was = seat(st["came"][i], shape)
                axis = int(np.argmax(np.abs(at - was)))
                lead = (axis, 1 if at[axis] > was[axis] else -1)
                at = was + (at - was) * (go * go * (3 - 2 * go)) ** 0.7
            paint(st, rgb, at, shape / 2, c[PAINT[i]], (0.07 + 0.90 * st["heat"][i]) * alive * drain, lead)
    else:
        first = 4.0 if st["shoved"] else 1.0  # a real drop takes four beats over the shove
        scene = s.scene % 4 if s.drops else 0
        if out < first + 3.5:
            # The whole front at once, and then away: the side, the roof, or both ways
            exit_ = (st["away"] - 1) % 3
            gone = max(0.0, out - first)
            far = 0.30 * gone + 0.20 * gone * gone
            wide = np.array([1.1, 1.1, 0.42])
            if exit_ == 0:
                paint(st, rgb, np.array([-far, 0, 0.62]), wide, c["teal"], beat, (0, -1))
            elif exit_ == 1:
                paint(st, rgb, np.array([0, far, 0.62]), wide, c["teal"], beat, (1, 1))
            else:
                for way in (-1, 1):
                    paint(st, rgb, np.array([way * (0.56 + far), 0, 0.62]), wide * (0.54, 1, 1), c["teal"], beat, (0, way))
        if out >= first:
            if scene == 2:  # four in step round the front, one corner a beat
                step = ear.beats
                go = min(1.0, st["since_beat"] / 0.45)
                for j in range(4):
                    shape = np.array([0.80, 0.80, 0.80])
                    b, a = LOOP[(j + step) % 4], LOOP[(j + step - 1) % 4]
                    was, to = seat(a, shape), seat(b, shape)
                    axis = int(np.argmax(np.abs(corner(b) - corner(a))))
                    tone = c[("terracotta", "teal", "slate", "cream")[j]]
                    paint(st, rgb, was + (to - was) * go * go * (3 - 2 * go), shape / 2, tone,
                          alive * (beat if j % 2 else 0.75 * beat), (axis, corner(b)[axis]) if go < 1 else None)
            else:
                spots = []
                for tone, axis, way, rest, half, late in ACTS[scene % 2]:
                    w = ((out - first) / 4 + late) % 1
                    turn = 1 if int((out - first) / 4 + late) % 2 else -1
                    at, size = np.array([rest, rest, 0.62]), np.array([0.42, 0.42, 0.42])
                    at[axis] = way * turn * (-1.45 + 2.9 * w)
                    size[axis] = half
                    size[1 - axis] = 1.1 if rest == 0 else 0.50
                    paint(st, rgb, at, size, c[tone], alive * beat, (axis, way * turn))
                    spots.append((at, size))
                (a, sa), (b, sb) = spots[:2]  # where two pass through each other
                low, high = np.maximum(a - sa, b - sb), np.minimum(a + sa, b + sb)
                if (high > low).all():
                    paint(st, rgb, (low + high) / 2, (high - low) / 2, c["cream"], alive)
                # and one going round the back, so the sides aren't empty
                w = (out - first) / 8 % 1
                paint(st, rgb, np.array([0.62 * (1 if int((out - first) / 8) % 2 else -1), 0, 1.3 - 2.6 * w]),
                      np.array([0.5, 1.1, 0.34]), c["slate"], 0.8 * alive * beat, (2, -1))
        if out < 4 and st["shoved"]:  # the slabs, shoved out through the nearest wall at full brightness
            for i in range(5):
                shape, cell = SHAPE[i], corner(st["cells"][i])
                axis = i % 2
                at = seat(st["cells"][i], shape) + np.eye(3)[axis] * cell[axis] * 1.25 * (out / 4) ** 1.6
                paint(st, rgb, at, shape / 2, c[PAINT[i]], 1.0, (axis, cell[axis]))
    if not (free and out < 8):
        rgb *= 0.0 if s.togo < 1 else float(max(s.light, 0.5 * s.hero_light, float(s.togo < 90)) * (drain if free else 1.0))
    np.clip(rgb, 0, 1, out=rgb)
