"""Two hoops and one red ball that can never get out. One hoop lies flat on the floor, the other stands
upright on the left, and their rims are broken bars that turn with the bass. The ball falls down a front post
into the floor, and in the same instant it's spat sideways out of the upright hoop, flies the length of the
top rail and falls again, a passage on every beat. At the drop the hoops swap places mid-fall, sweeping through
the cube, and the ball leaves in all six directions at once, bursting on one beat and sucked back on the next.
The second time a third hoop opens straight at the crowd. Blood red on black, nothing else.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Teleportal", "artist": "REZZ", "bpm": 100.0, "seconds": 220}
SWATCHES = {"blood": "#c80010", "red": "#ff0818", "dried": "#5c0008", "hot": "#ff5a48"}
RIM = 0.89  # how far out the hoops rest, 1 is the outside of the frame


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z)).astype(np.float32)
    way = np.abs(p).argmin(axis=0)
    return {"hero": Hero("bass"), "score": Score(), "p": p,
            "along": [((way == k) & ~at.corner) | at.corner for k in range(3)],  # the rails that run each way
            "turn": [(np.arctan2(p[(k + 2) % 3], p[(k + 1) % 3]) / 6.2832).astype(np.float32) for k in range(3)],
            "depth": np.where(at.z > 0.5, 1.0, 0.45).astype(np.float32),
            "clock": 0.0, "spin": 0.0, "side": -1.0, "floor": -1.0, "x": -RIM, "y": -RIM,
            "eat": 0.0, "spit": 0.0, "snap": 0.0, "wide": 0.0}


def ball(way, head, size, tail):
    """A hard block at ``head`` with a dim wake behind it. ``way`` runs upwards in its direction of travel."""
    back = head - way
    return (np.abs(back) < size) + 0.28 * ((back >= size) & (back < size + tail))


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    p, along, depth = st["p"], st["along"], st["depth"]
    busy, big = s.drive > 0.5, s.storm > 0.45
    if f.discontinuity:
        st.update(side=-1.0, floor=-1.0, x=-RIM, y=-RIM, eat=0.0, spit=0.0, snap=0.0)

    # --- the clock: one passage a beat, pulled on to the beat that's heard
    was = int(st["clock"] // 1)
    st["clock"] += beats * (1.0 if busy else 0.5)
    if ear.beat and busy:
        st["clock"] += (round(st["clock"]) - st["clock"]) * 0.6
    n = int(st["clock"] // 1)
    part = float(st["clock"] - n)
    fresh = n > was
    if s.drop:
        st["side"], st["floor"] = -st["side"], -st["floor"]
    elif big and s.since > 4 and ear.beat and ear.beats % 8 == 0:
        st["side"] = -st["side"]
        if s.scene % 2:
            st["floor"] = -st["floor"]
    for name, to in (("x", st["side"] * RIM), ("y", st["floor"] * RIM)):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / 0.28))
    for name, slow in (("eat", 0.35), ("spit", 0.35), ("snap", 0.3)):
        st[name] *= np.exp(-beats / slow)
    if fresh:
        st["eat"] = st["spit"] = 1.0 if busy else 0.6
    if ear.snap and busy:
        st["snap"] = 1.0
    st["spin"] += beats * (0.06 + 0.10 * s.drive + 0.35 * h.level * s.drive) * (-1 if f.reverse else 1)
    st["wide"] += (float(big) - st["wide"]) * (1 - np.exp(-beats / 0.4))

    # --- the hoops: broken rims, the bars longer as the bass opens. They close up before a drop.
    glow = np.zeros(p.shape[1], np.float32)
    close = min(1.0, max(0.25, s.togo / 8))
    duty = (0.17 + 0.10 * s.drive + 0.13 * h.level) * close * (0.7 if big else 1.0)
    hoops = [(0, st["x"], st["spit"], 1), (1, st["y"], st["eat"], -1)]
    if big and s.drops and s.drops % 2 == 0:
        hoops.append((2, RIM, st["snap"], 1))  # the one that opens at the crowd
    for k, there, flash, way in hoops:
        rim = np.abs(p[k] - np.float32(there)) < 0.14
        bars = (st["turn"][k] * 8 + np.float32(way * st["spin"] * 8)) % 1.0 < duty + 0.22 * flash * close
        level = 0.34 + 0.30 * h.level + 0.36 * flash
        np.maximum(glow, (rim & bars) * np.float32(level * alive), out=glow)
    rgb += glow[:, None] * c["blood"]
    # The snare rings the upright hoop as one clean line
    if st["snap"] > 0.05:
        ring = (np.abs(p[0] - np.float32(st["x"])) < 0.14) & (p[2] > 0.5)
        rgb += (ring * np.float32(0.7 * st["snap"] * alive))[:, None] * c["blood"]
    rgb *= s.light

    # --- the ball
    size = 0.17 + 0.07 * ear.thump + 0.08 * h.level
    tail = 0.40 if busy else 0.25
    side, down = st["side"], -1.0  # it always leaves the upright hoop, and always falls
    six = big and (s.since < 32 or s.scene % 2 == 0)
    shot = np.zeros(p.shape[1], np.float32)
    if six:
        out = (n + s.drops) % 2 == 0
        if s.since < 1:
            out, part = True, min(1.0, s.since)
        go = 1 - (1 - part) ** 2 if out else (1 - part) ** 2
        for k in range(3):
            far = np.abs(p[k])
            np.maximum(shot, along[k] * ball(far if out else -far, go if out else -go, 0.7 * size, 0.0), out=shot)
        shot *= 0.55 + 0.45 * depth
    if not six or s.scene % 4 == 2:
        slide, drop = 2.0 * part - 1.0, 2.0 * part * part - 1.0
        first = busy or n % 2 == 0
        if first:  # spat out of the upright hoop, along the top. With the beat on, along the floor too.
            line = along[0] & (p[1] > 0.5) if not big else along[0]
            np.maximum(shot, line * ball(p[0] * np.float32(-side), slide, size, tail) * depth, out=shot)
        if busy or not first:  # and falling down the far posts
            post = along[1] & (p[0] * side < -0.5) if not big else along[1]
            np.maximum(shot, post * ball(p[1] * down, drop, size, tail) * depth, out=shot)
    shot *= np.float32(alive * s.hero_light)
    rgb *= 1 - shot[:, None] * 0.8
    core = shot > 0.4
    rgb += shot[:, None] * c["red"]
    rgb += (core * shot * np.float32(0.22 + 0.4 * ear.thump))[:, None] * (c["hot"] - c["red"]).clip(0)
