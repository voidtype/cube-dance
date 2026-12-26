"""A slip knot, the kind that holds until someone pulls the wrong end. A fat cherry cord is tied round the middle
of a cream crossbar on the crowd's side and hangs down the front post. Every plea in the voice tugs the tail: the
knot slides nearer the end, smaller and fraying pink. While the drums play the cord is hauled hand over hand round
the frame, a jerk a kick, or fought over by two teams. The drop is the last tug: no knot, the cord whips straight and
cracks round three edges a beat, and the bare bar is left swinging. Later the cord is a lasso, then comes unlaid."""
from math import exp

import numpy as np
from cube_dance.songkit import Hero, Place, Score, slab, turned

API = 1
SONG = {"title": "Lose Ya Love", "artist": "Kill The Noise", "bpm": 145, "seconds": 229}
SWATCHES = {"cherry": "#f0061e", "maroon": "#6a0014", "cream": "#ffe2ae", "fray": "#ff6f9c"}
TAU = 2 * np.pi


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1).astype(np.float32)
    size = np.abs(p)
    axis = size.argmin(1)
    x, y, z = p.T
    # Clockwise round the face as the crowd sees it: 0 top left, 1 top right, 2 bottom right, 3 bottom left
    u = np.where(axis == 0, np.where(y > 0, (x + 1) / 2, 2 + (1 - x) / 2),
                 np.where(x > 0, 1 + (1 - y) / 2, 3 + (y + 1) / 2))
    u = np.where(axis == 2, np.where(y > 0, np.where(x > 0, 1.0, 0.0), np.where(x > 0, 2.0, 3.0)), u)
    # Where each lamp sits round its own truss, so a stripe can wind like the lay of a rope
    a, b = size[np.arange(cube.n), (axis + 1) % 3], size[np.arange(cube.n), (axis + 2) % 3]
    lay = np.arctan2(a - np.median(a), b - np.median(b)) / TAU
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "at": g, "xyz": cube.xyz.astype(np.float32),
            "c": ((u - 0.5) % 4).astype(np.float32),  # cord from the middle of the bar, clockwise
            "side": (axis == 2).astype(np.float32), "front": ((axis != 2) & (z > 0)).astype(np.float32),
            "back": ((axis != 2) & (z < 0)).astype(np.float32),
            "deep": ((1 - z) / 2).astype(np.float32), "level": (axis == 0).astype(np.float32), "lay": lay.astype(np.float32),
            "bar": ((axis == 0) & (y > 0)).astype(np.float32), "x": x, "y": y,
            "haul": 0.0, "pull": 0.0, "steps": 0, "slid": 0.0, "wait": 9.0, "tugs": [], "team": 0.0,
            "whip": 9.0, "from": 0, "sway": 0.0, "swing": 0.0, "spin": 0.0, "cinch": 0.0, "kick": 0.0, "beat": 0.0}


def render(f, rgb):
    st, col = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["tugs"].clear()
        st.update(steps=0, slid=0.0, whip=9.0, wait=9.0)
    alive, voice = float(min(1.0, 4 * f.energy)), float(h.level)
    c, front, side, back = st["c"], st["front"], st["side"], st["back"]

    paint = {name: np.zeros(len(rgb), np.float32) for name in SWATCHES}

    def add(name, much):  # one sheet of light for each colour, mixed once at the end
        paint[name] += much

    def rope(offset, turns=3):
        return np.clip(4 * np.abs((turns * c + 0.5 * st["lay"] - offset) % 1 - 0.5) - 0.9, 0, 1) * 1.0

    # What's heard, as hands on the cord
    st["kick"] = 1.0 if ear.beat or ear.kick else st["kick"] * exp(-beats / 0.4)
    st["cinch"] = 1.0 if ear.snap else st["cinch"] * exp(-beats / 0.5)
    if ear.beat:
        st["pull"] += 0.75
        st["whip"], st["from"] = 0.0, ear.beats
        st["swing"] = 0.55
    st["haul"] += (st["pull"] - st["haul"]) * (1 - exp(-beats / 0.12))
    st["whip"] += beats
    st["sway"] += beats / 4
    st["swing"] *= exp(-beats / 6)
    st["spin"] += beats * (0.3 + 0.35 * ear.rumble)
    st["wait"] += beats
    kick, snare, low = st["kick"], st["cinch"], float(ear.rumble)
    storm = float(np.clip(1.6 * s.storm - 0.5, 0, 1)) if s.since < 990 else 0.0
    work = float(np.clip((s.drive - 0.35) * 2.5, 0, 1)) * (1 - storm)
    # Everything narrows to the knot before the drop
    last = float(np.clip(1 - s.togo / 12, 0, 1)) if s.since > 20 else 0.0
    work *= 1 - last

    # The bare minimum: the cream bar, its twin behind, and the slack below
    quiet = (1 - storm) * alive
    add("cream", st["bar"] * (0.32 * front) * quiet * (1 - 0.6 * last))
    add("maroon", front * (c > 2) * (c < 3) * rope(0.25 * st["sway"]) * (0.5 * quiet * (1 - work) * (1 - last)))

    if work > 0.01:  # the drums: hauling, then a tug of war, eight bars each
        if (ear.beats // 32) % 2 == 0:
            reach = 2.2 + 1.8 * low
            on = front * (c < reach)
            add("cherry", on * rope(st["haul"]) * (work * (0.35 + 0.65 * kick)))
            fist = np.abs((c - st["haul"] * 0.667 + 0.25) % 1.0 - 0.5)
            add("cream", front * np.clip((0.10 + 0.10 * snare - fist) * 14, 0, 1) * (work * (0.25 + 0.75 * snare)))
        else:
            goal = 0.55 if ear.beats % 2 else -0.55
            st["team"] += (goal - st["team"]) * (1 - exp(-beats / 0.15))
            mark = st["x"] - st["team"]
            pattern = np.clip(2.5 * np.sin(TAU * (2.5 * mark + st["lay"])) + 0.7, 0, 1)
            add("cherry", st["level"] * (front + 0.4 * (st["y"] > 0)) * pattern * (work * (0.3 + 0.5 * low + 0.3 * kick)))
            add("cream", st["level"] * front * np.clip((0.16 + 0.12 * snare - np.abs(mark)) * 10, 0, 1) * work)
            brace = np.where(st["x"] > 0, st["team"] > 0, st["team"] < 0) * g.post * front
            add("cherry", brace * (np.abs(st["y"]) < 0.25 + 0.75 * kick) * (0.85 * work))
        # each kick also runs a jerk back along the sides
        add("fray", side * np.clip(1 - np.abs(st["whip"] * 1.6 - st["deep"]) * 5, 0, 1) * (0.8 * work))

    if storm > 0.01:
        act = s.scene % 3
        if act == 0:  # the whip: three edges in a beat, first one way, then the other
            way = 1 if st["from"] % 2 == 0 else -1
            run = (way * (c - 0.5) + (0 if way > 0 else 1)) % 4
            behind = 4.2 * st["whip"] - run
            lash = (run < 3.05) * (behind > 0) * np.clip(1.6 - behind / 1.0, 0, 1)
            add("cherry", front * lash * (1.1 * storm))
            add("fray", front * np.clip(1 - np.abs(behind) * 6, 0, 1) * (run < 3.05) * (1.2 * storm))
            add("cherry", side * (st["y"] > 0) * np.clip((st["cinch"] * 1.2 - st["deep"]) * 6, 0, 1) * (0.8 * storm))
        elif act == 1:  # a lasso, wide and tilted, its loop swelling with the bass
            ring = slab(turned(st["xyz"], TAU * st["spin"] / 2, 0.62), 0.15 + 0.15 * low)
            loop = np.clip(-ring * 20, 0, 1)
            add("cherry", loop * (0.55 + 0.45 * rope(st["haul"], 4)) * storm)
            add("fray", np.clip(1 - np.abs(ring) * 14, 0, 1) * (0.9 * snare * storm))
            add("cherry", front * rope(st["haul"]) * (st["y"] > 0.7) * (0.75 * kick * storm))
        else:  # unlaid: the strands of the cord run apart
            odd = (st["lay"] > 0).astype(np.float32)
            one = (c - 0.667 * st["haul"]) % 1.0
            two = (-c - 0.667 * st["haul"]) % 1.0
            on = np.where(odd, one, two) < 0.22 + 0.16 * low
            add("cherry", front * odd * on * (storm * (0.55 + 0.6 * kick)))
            add("fray", front * (1 - odd) * on * (storm * (0.35 + 0.75 * snare)))
        # the bar, bare and swinging
        tilt = float((0.12 + st["swing"]) * np.sin(TAU * st["sway"]))
        bar = slab(turned(st["xyz"], 0, 0, tilt, (0, 0.35, 0)), 0.11 + 0.07 * snare)
        add("cream", np.clip(-bar * 25, 0, 1) * (0.4 + 0.6 * front) * ((0.9 if act != 1 else 0.35) * storm))
        if s.since < 3:  # the last tug: straight, all at once, from the knot outward
            gone = np.minimum(c, 4 - c)
            add("cherry", front * (gone < 5 * s.since) * (1.3 * (1 - s.since / 3)))
            add("cream", front * np.clip(1 - np.abs(gone - 5 * s.since) * 4, 0, 1) * 1.3)

    dim = float(s.light * (1 - 0.3 * h.shine * (1 - storm)))
    for sheet in paint.values():
        sheet *= dim

    # The hero: the knot and its tail. Each plea is a tug.
    if h.note:
        st["tugs"] = st["tugs"][-3:] + [0.0]
        if st["wait"] > 7:
            st["wait"] = 0.0
            st["steps"] = st["steps"] + 1 if st["steps"] < 12 else 0  # tied again if nobody let go
    if s.drop:
        st["steps"] = 0
    st["tugs"] = [t + beats for t in st["tugs"] if t < 2]
    goal = max(st["steps"] / 12, last)
    st["slid"] += (goal - st["slid"]) * (1 - exp(-beats / 0.25))
    slid, show = st["slid"], float(s.hero_light) * alive
    here = 0.44 * slid
    tied = 1 - storm
    tail = front * (c > here) * (c < 1.5) * tied
    add("cherry", tail * (0.35 + 0.65 * rope(st["haul"] + 2 * slid)) * ((0.55 + 0.6 * voice) * show * (1 - 0.4 * last)))
    far = np.where(c > 2, c - 4, c) - here
    wide = 0.24 - 0.15 * slid + 0.05 * voice
    add("cherry", front * np.clip((wide - np.abs(far)) * 22, 0, 1) * (1.4 * tied * show))
    loose = front * (np.abs(far) < wide + 0.10 + 0.12 * slid) * (g.grain < 0.2 + 0.5 * slid)
    add("fray", loose * (tied * show * (0.4 + 0.8 * voice)))
    for t in st["tugs"]:  # the tug climbs the tail, or runs the whole loop once the cord is free
        if storm < 0.5:
            jerk = front * (c < 1.5) * np.clip(1 - np.abs(1.5 - 2.2 * t - c) * 6, 0, 1)
        else:
            jerk = front * np.clip(1 - np.abs((c - 2.5 * t + 2) % 4 - 2) * 5, 0, 1)
        add("cream", jerk * (1.2 * show * (1 - t / 2)))
    rgb += np.stack(list(paint.values()), 1) @ np.stack([col[name] for name in paint])
