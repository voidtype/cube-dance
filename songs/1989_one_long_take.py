"""One long take. A loose white picture frame slides round the front of the cube and never cuts, hurrying to
keep one dancer inside it: a denim-blue body with a cherry-red head. She takes a step for every syllable,
slips out past the frame's edge, spins on the high notes, and when the singing stops she hides in a corner
until it sways over and finds her. Dim street windows drift by on the sides, because the camera is walking.
At the drop the frame snaps wide to all four corners and a whole crew falls into it from above, landing on
the same count, and from then on they all dance the same eight counts: slides, a walk round, a split, a spin.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hideaway", "artist": "Kiesza", "bpm": 123, "seconds": 252}
SWATCHES = {"frame": "#fff4e0", "denim": "#1f5cff", "cherry": "#ff0a30", "window": "#3a4a86"}

# Marks on the pavement, going round the front from the bottom left corner: 0-2 is the bottom rail,
# 2-4 up the right post, 4-6 back along the top, 6-8 down the left post. The lead is first.
MARKS = np.array([1.0, 0.22, 1.78, 2.95, 7.05, 3.75, 6.25])
ABOVE = np.array([5.0, 5.3, 4.7, 4.9, 5.1, 5.0, 5.0])  # where each one drops from


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T / 1.3
    face = np.flatnonzero(z > 0.73)
    fx, fy = x[face], y[face]
    post = np.abs(fx) >= np.abs(fy)
    p = np.where(post, np.where(fx > 0, 3 + fy, 7 - fy), np.where(fy < 0, 1 + fx, 5 - fx)) % 8
    rest = np.flatnonzero((z <= 0.73) & (np.abs(x) > 0.73) & (np.abs(y) > 0.73))
    lane = (np.round(x[rest]) + 2 * np.round(y[rest])) * 0.37
    return {"hero": Hero("voice", 300, 1400), "score": Score(), "at": at, "face": face, "rest": rest,
            "p": p.astype(np.float32), "rim": np.maximum(np.abs(fx), np.abs(fy)) > 0.95,
            "deep": z[rest].astype(np.float32), "lane": lane.astype(np.float32), "ground": y[rest] < 0,
            "her": 1.0, "goal": 1.0, "way": 1, "steps": 0, "spin": 0.0, "cam": 1.0, "speed": 0.0, "quiet": 0.0,
            "hot": 0.0, "walk": 0.0, "clock": 0.0, "wide": 0.0, "count": 0, "trail": [], "friend": 1.0, "join": 0.0}


def off(p, where):
    """How far round the front from a place, the short way."""
    return (p - where + 4) % 8 - 4


def dancer(out, p, where, way, body, head, light=1.0, size=1.0):
    d = off(p, where) * way
    out[np.abs(d) < 0.27 * size] = body * light
    out[(d >= 0.27 * size) & (d < 0.47 * size)] = head * light


def moves(act, n, part):
    """The crew's shared count: how far round everyone has moved from their mark at count n."""
    snap = 1 - (1 - min(1.0, part / 0.35)) ** 3  # a sharp step, then hold
    if act == 0:  # slide, slide, slide, back
        a = (0, 0.42, 0, -0.42, 0, 0.42, 0.84, 0.42)
        go = a[n % 8] + (a[(n + 1) % 8] - a[n % 8]) * snap
        return np.full(7, go)
    if act == 1:  # the whole line walks round, a step a beat, four one way and four back
        a = (0, 0.5, 1.0, 1.5, 2.0, 1.5, 1.0, 0.5)
        return np.full(7, a[n % 8] + (a[(n + 1) % 8] - a[n % 8]) * snap)
    if act == 2:  # split: they part from the middle, and close
        a = (0, 0.3, 0.6, 0.9, 0.9, 0.6, 0.3, 0)
        go = a[n % 8] + (a[(n + 1) % 8] - a[n % 8]) * snap
        return go * np.array([0, -1, 1, 1, -1, 1, -1])
    a = (0, 0.25, 0, -0.25)  # rock on the spot, spinning
    return np.full(7, a[n % 4] + (a[(n + 1) % 4] - a[n % 4]) * snap)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st["trail"].clear()
        st.update(quiet=0.0, wide=0.0, speed=0.0, clock=0.0, cam=st["her"], goal=st["her"])
    storm = s.storm > 0.6
    if s.drop:
        st["clock"] = 0.0
    st["clock"] += beats
    alive = min(1.0, 4 * f.energy)
    p, rim = st["p"], st["rim"]
    out = np.zeros((len(p), 3), np.float32)

    # She steps on every syllable, and turns back after a few
    st["quiet"] += beats
    if h.note and st["quiet"] > 0.3:
        st["quiet"], st["hot"] = 0.0, 1.0
        st["steps"] += 1
        if st["steps"] % 7 == 0:
            st["way"] = -st["way"]
        st["goal"] += st["way"] * (0.3 + 0.55 * h.pitch)
        if h.pitch > 0.6:
            st["spin"] = 1.0
    st["hot"] *= np.exp(-beats / 0.5)
    st["spin"] = max(0.0, st["spin"] - beats)
    hiding = st["quiet"] > 4
    if hiding:  # tuck into the nearest corner
        st["goal"] += (np.round(st["goal"] / 2) * 2 - st["goal"]) * (1 - np.exp(-beats / 0.6))
    st["her"] += (st["goal"] - st["her"]) * (1 - np.exp(-beats / 0.13))

    # The camera: a heavy frame on a spring, always a little late
    look = st["her"] + (1.3 * np.sin(st["walk"] * 0.7) if hiding and st["quiet"] < 14 else 0.0)
    push = 2.4 * (look - st["cam"]) - 2.0 * st["speed"]
    step = min(beats, 0.2)
    st["speed"] += push * step
    st["cam"] += st["speed"] * step
    st["walk"] += beats * (0.5 + 0.5 * s.drive)
    st["wide"] += (float(storm) - st["wide"]) * (1 - np.exp(-beats / 0.15))

    # The street goes by on both sides
    pane = (st["deep"] * 0.8 + st["lane"] - 0.11 * st["walk"]) % 1
    lit = (pane < 0.2) & ((pane * 20) % 1 < 0.6)
    rgb[st["rest"]] = (lit * alive * (0.5 + 0.35 * s.ear.crack))[:, None] * c["window"]

    if storm:
        clock = st["clock"]
        n, part = int(clock), clock % 1
        act = (n // 32) % 4
        where = MARKS + moves(act, n, part)
        again = s.drops > 1 and s.drops % 2 == 0
        if s.since < 1.5:  # falling in from the top, all landing on one count
            fall = min(1.0, s.since) ** 2
            down = np.where(np.array([0, 1, 0, 0, 1, 0, 1]) > 0, (MARKS - ABOVE) % 8, -((ABOVE - MARKS) % 8))
            hop = 0.25 * np.sin(np.pi * max(0.0, s.since - 1) * 2)
            where = ABOVE + down * (fall - hop * 0.25)
        flip = act == 3 and n % 2 == 1
        turn = -1 if n % 8 >= 4 else 1
        for i in range(6, -1, -1):
            body, head = (c["denim"], c["cherry"]) if (i % 2 == 0) != flip else (c["cherry"], c["denim"])
            if again:
                body, head = head, body
            if i == 0:  # the lead sings
                body = body + (c["frame"] - body) * (0.3 + 0.6 * st["hot"])
            dancer(out, p, where[i], turn, body, head, 0.62 + 0.38 * s.ear.thump if i else 1.0,
                   (1.15 if i == 0 else 0.7) + 0.12 * s.ear.thump)
        # Two more on each side of the street, on the same count
        z = st["deep"] - 1.2 * (where[1] - MARKS[1]) if s.since > 1.5 else st["deep"]
        for spot in (-0.45, 0.35):
            there = np.abs(z - spot) < 0.16
            rgb[st["rest"][there & st["ground"]]] = c["denim"] * 0.75
            rgb[st["rest"][there & ~st["ground"]]] = c["cherry"] * 0.6
        # The frame has pulled back as far as it goes: four corner marks, still hand-held
        sway = 0.07 * np.sin(st["walk"] * 0.8)
        corner = np.abs((p + sway + 1) % 2 - 1) < 0.34 + 0.12 * s.ear.crack
        out[corner & rim] = c["frame"] * (0.7 + 0.3 * s.ear.crack)
        out *= s.light
    else:
        half = 0.85 + 0.08 * np.sin(st["walk"] * 0.39) + 2.0 * st["wide"]
        d = np.abs(off(p, st["cam"]))
        # Once the beat is going a friend copies her a beat behind, on the other side
        st["trail"].append((st["walk"], st["her"]))
        while len(st["trail"]) > 2 and st["trail"][1][0] < st["walk"] - 1:
            st["trail"].pop(0)
        st["join"] += (float(s.opened > 32 and s.drive > 0.7) - st["join"]) * (1 - np.exp(-beats / 2))
        if st["join"] > 0.05:
            dancer(out, p, st["trail"][0][1] + 4, st["way"], c["denim"], c["cherry"], 0.6 * st["join"], 0.8)
        way = st["way"] * (-1 if st["spin"] > 0 and int(st["spin"] * 4) % 2 else 1)
        inside = abs(off(st["her"], st["cam"])) < half
        light = (0.72 + 0.28 * max(st["hot"], h.level)) if inside else 0.5
        if hiding:
            light = 0.4
        body = c["denim"] + (c["frame"] - c["denim"]) * 0.35 * st["hot"]
        out[(d < half) & rim] = c["frame"] * 0.2 * s.light
        dancer(out, p, st["her"], way, body, c["cherry"], light * max(0.4, alive) * s.hero_light,
               1.15 + 0.15 * s.ear.thump * s.drive)
        ends = np.abs(d - half) < 0.085
        out[ends] = c["frame"] * 0.95 * max(0.4, alive) * s.light
    rgb[st["rest"]] *= s.light
    rgb[st["face"]] = out
    np.clip(rgb, 0, 1, out=rgb)
