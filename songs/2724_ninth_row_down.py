"""A seed merchant's cabinet after hours. Every edge of the cube is a row of small dark drawers with dull brass
pulls, and somebody works down a list on the front: one slides open on each beat, rattles, wrong, and the snare
slams it shut. The drop finds the sixth drawer of the top row. A thick violet root with acid lime tips bursts out
of it and shoves its way along the whole frame: each kick heaves it forward, the bass swells it, and each snare
slams half the drawers on it with a clatter of brass. Later a second, lime root comes up from the floor and the
two fight over the front, and in between the root bursts out of whole rows at a time."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "9A - 6", "artist": "Break", "bpm": 174.0, "seconds": 334}
SWATCHES = {"brass": "#d98a1e", "lamp": "#ffc46a", "violet": "#7414ff", "plum": "#3a0a9c", "lime": "#b4ff0a"}


def _reach(at, along, start, end, part):
    """How far each light is along the frame from a point on the edge start-end, in edges."""
    far = np.full(8, 9.0)
    far[start], far[end] = part, 1 - part
    for _ in range(4):
        for a in range(8):
            for bit in (4, 2, 1):
                far[a] = min(far[a], far[a ^ bit] + 1)
    axis = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    sign = np.stack((at.x, at.y, at.z), 1) >= 0
    bits = np.array([4, 2, 1])
    here = (sign * bits).sum(axis=1)
    low, high = here & ~bits[axis], here | bits[axis]
    p = (along + 1) / 2
    gap = np.minimum(far[low] + p, far[high] + 1 - p)
    own = (low == min(start, end)) & (high == max(start, end))
    spot = part if start < end else 1 - part
    return np.where(own, np.abs(p - spot), gap).astype(np.float32)


def setup(cube):
    at = Place(cube)
    axes = np.stack((at.x, at.y, at.z), 1)
    along = np.take_along_axis(axes, np.abs(axes).argmin(axis=1)[:, None], 1)[:, 0]
    six = np.clip(((along + 1) * 3).astype(int), 0, 5)
    cell = at.edge * 6 + six
    many = np.maximum(np.bincount(cell, minlength=72), 1)
    mid = np.stack([np.bincount(cell, axes[:, k], 72) / many for k in range(3)], 1)
    front = np.flatnonzero(np.isin(np.arange(72) // 6, (10, 0, 2, 1)))
    order = front[np.lexsort((mid[front, 0], -np.round(mid[front, 1] * 3)))]
    # the same drawer on the back of the cabinet
    twin = np.array([np.square(mid - mid[i] * (1, 1, -1)).sum(axis=1).argmin() for i in range(72)])
    return {"hero": Hero("bass", 45, 260), "score": Score(), "cell": cell, "off": np.abs((along + 1) * 3 - six - 0.5),
            "order": order, "twin": twin, "row": np.clip(((mid[:, 1] + 1) * 2.5).astype(int), 0, 4),
            "side": (np.arange(72) // 6 + np.arange(72)) % 2,
            "one": _reach(at, along, 3, 7, 0.92), "two": _reach(at, along, 1, 5, 0.1),
            "face": np.where(at.z > 0.72, 1.0, 0.6).astype(np.float32),
            "open": np.zeros(72), "want": np.zeros(72), "shut": np.zeros(72), "list": 0, "flip": 0, "crawl": 0.0,
            "push": 0.0, "reach": 0.0, "begun": False, "low": 0.0, "burst": 0.0, "swell": 0.0, "up": 0, "rest": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["open"][:] = st["want"][:] = st["shut"][:] = 0
        st.update(begun=False, reach=0.0, low=0.0, burst=0.0)
    alive = min(1.0, 4 * f.energy)
    go = s.drop or (ear.drive > 0.7 and st["low"] > 10 and s.togo > 90 and st["begun"])
    st["low"] = st["low"] + beats if ear.drive < 0.4 else 0.0 if ear.drive > 0.7 else st["low"]
    if go or s.opened > 260 and not st["begun"]:
        st.update(begun=True, reach=0.7, burst=1.0, low=0.0)
        st["open"][:] = st["want"][:] = st["shut"][:] = 0
    awake = st["begun"] and (s.since < 16 or ear.drive > 0.5)
    fall = lambda n: float(np.exp(-beats / n))
    st["burst"] *= fall(1.2)
    st["shut"] *= fall(0.45)
    st["swell"] += (h.level - st["swell"]) * (1 - fall(0.15))
    st["reach"] = min(3.4, st["reach"] + 0.6 * beats) if awake else max(0.0, st["reach"] - 0.9 * beats)
    cell, off, face = st["cell"], st["off"], st["face"]
    pull = off < 0.10

    # The cabinet: dull pulls in the dark, and one drawer after another
    if ear.beat and not awake:
        busy = 2 + min(2, s.opened // 48) if not st["begun"] else 3
        st["want"][:] = 0
        for k in range(busy):
            i = st["order"][(st["list"] + 7 * k) % 24]
            st["want"][[i, st["twin"][i]]] = 1
        st["list"] += 1
    if ear.snap and not awake:
        st["want"][:] = 0
    # they shut faster than they open
    slide = np.where(st["want"] > st["open"], 1 - fall(0.22), 1 - fall(0.09))
    st["open"] += (st["want"] - st["open"]) * slide
    calm = 0.0 if awake else 1.0
    rgb += c["brass"] * (pull * face * alive * (0.10 + (0.16 + 0.22 * ear.air) * calm))[:, None]
    if st["open"].max() > 0.02:
        rattle = 1 - 0.35 * ear.air * (np.sin(f.t * 70) > 0)
        rgb += c["lamp"] * ((off < 0.44 * st["open"][cell]) * face * alive * 0.75 * rattle)[:, None]

    # The root
    if st["reach"] > 0.02:
        if ear.kick and awake:
            st["push"] += 0.20
            st["up"] += 1
        move = st["push"] * (1 - fall(0.13))
        st["push"] -= move
        scene = (s.scene + (2 if s.drops > 1 else 0)) % 4
        st["crawl"] += move + 0.10 * beats
        crawl, fat = st["crawl"], 0.38 + 0.24 * st["swell"]
        glow = alive * face * (0.72 + 0.28 * ear.thump)
        one, two = st["one"], st["two"]
        lime = np.zeros_like(one)
        if s.since < 12:
            scene = 0
        if scene == 2:  # two roots fight, and the line between them is shoved about by the bass
            line = one - two + 0.55 * np.sin(crawl * 1.7) + 0.35 * (st["swell"] - 0.5)
            a = ((one * 0.95 - crawl) % 1.0 > 1 - fat) & (line < 0)
            b = ((two * 0.95 - crawl) % 1.0 > 1 - fat) & (line >= 0)
            body = (a * 1.0).astype(np.float32)
            lime = np.maximum(b * 0.85, (np.abs(line) < 0.07) * 1.0)
        elif scene == 1:  # out of whole rows at once, one row higher on every kick
            row = st["row"][cell]
            hit = (row == st["up"] % 5) | (row == (st["up"] + 3) % 5)
            grown = 0.18 + 0.32 * np.clip(1.4 - st["push"] * 6, 0, 1)
            body = (hit & (off < grown)) * 1.0
            lime = (hit & (np.abs(off - grown) < 0.09)) * 1.0
            thin = (one * 2 - crawl) % 1.0 > 0.80
            body = np.maximum(body, thin * 0.5)
        else:  # it shoves along in thick lengths, a lime tip on each. Later it's dragged back faster.
            way = (one * 0.85 - crawl) % 1.0 if scene == 0 else (-one * 0.85 - 1.5 * crawl) % 1.0
            body = (way > 1 - fat) * 1.0
            lime = (way > 0.86) * 1.0
        grown = one < st["reach"]
        body, lime = body * grown, lime * grown
        front = np.abs(one - st["reach"]) < 0.10
        lime = np.maximum(lime, front * (st["reach"] < 3.3))
        # half the drawers slam on it
        st["rest"] += beats
        if ear.snap and awake and st["rest"] > 1.4:
            st["rest"] = 0.0
            st["flip"] ^= 1
            st["shut"][st["side"] == st["flip"]] = 1.0
        shut = st["shut"][cell]
        free = 1 - (shut > 0.35) * 0.93
        body *= free * (1 - lime)
        lime *= free
        rgb += (c["violet"] * glow[:, None]) * body[:, None]
        rgb += c["lime"] * (lime * glow * 0.95)[:, None]
        # and the brass jumps
        rgb += c["lamp"] * ((off > 0.36) * (off < 0.47) * shut * face * alive * 0.8)[:, None]
        rgb += c["brass"] * (pull * (shut > 0.2) * alive * 0.8)[:, None]
        rgb += c["lime"] * ((one < 0.9 * (1.3 - st["burst"])) * st["burst"] * 0.6)[:, None]
    rgb *= s.light
