"""A crossroads at midnight, and something answers. Candles stand in the four corners of the floor
and a hand draws a veve in chalk: every lead note is one stroke that draws itself, white-hot at the
tip, with its mirror image opposite, and the dust stays until it's rubbed out. Under the beat, two
roads that cross at the cube's heart take turns to flash on the kicks, while the wax burns lower.

In a breakdown the flames leave their wicks and wander round the cube as violet spirits. At the drop
the candles are snuffed, fire runs along the chalk from all four corners until it meets in the
middle, and the crossroads itself stands up and spins: four red blades that whirl, stagger on every
snare, and turn back. At the second drop the rider falls over backwards. The axis tips, the red
cross gets a violet one turning against it, and bone-white sparks show only where the two cut.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "01 - Loa", "artist": "", "bpm": 175, "seconds": 279}
SWATCHES = {"chalk": "#fff4e2", "flame": "#ff9a20", "blood": "#ff0c08", "spirit": "#7a18ff", "wax": "#8a4a18"}
RING = (0, 1, 5, 4)  # the floor's corners in order, add 2 for the ceiling


def setup(cube):
    at = Place(cube)
    strokes = []  # each is a stroke and its mirror image: (lights, how far along)

    def pair(a, b, lo, hi):
        both = [cube.route(a, b), cube.route(a ^ 5, b ^ 5)]
        cut = [(i[(p >= lo) & (p <= hi)], (p[(p >= lo) & (p <= hi)] - lo) / (hi - lo)) for i, p in both]
        strokes.append(tuple(np.concatenate(v) for v in zip(*cut)))

    for up in (0, 2):  # floor strokes 0-7, ceiling 8-15, posts 16-19
        for k in (0, 1):
            a, b = RING[k] + up, RING[k + 1] + up
            pair(a, b, 0.0, 0.5)
            pair(b, a, 0.0, 0.5)
            pair(a, b, 0.28, 0.72)
            pair(b, a, 0.28, 0.72)
    for k in (0, 1):
        pair(RING[k], RING[k] + 2, 0.0, 0.62)
        pair(RING[k] + 2, RING[k], 0.0, 0.62)
    xyz = np.array(cube.xyz, np.float32)
    feet = cube.corner_xyz[list(RING)]
    off = np.stack([np.hypot(xyz[:, 0] - c[0], xyz[:, 2] - c[2]) for c in feet])
    quarter = off.argmin(axis=0)
    high = ((xyz[:, 1] - xyz[:, 1].min()) / np.ptp(xyz[:, 1])).astype(np.float32)
    return {
        "hero": Hero("lead", 300, 1100), "score": Score(), "at": at, "xyz": xyz, "strokes": strokes,
        "chalk": np.zeros(cube.n, np.float32), "pens": [], "count": 0,
        "quarter": quarter, "column": off.min(axis=0) < 0.32, "high": high,
        "floor": high < 0.13, "arm": at.arm.astype(np.float32),
        # each road is a sheet through the heart: x = 0 and z = 0
        "road": np.abs(np.stack((xyz[:, 0], xyz[:, 2]))), "rail": np.array(cube.rails),
        "dust": (0.45 + 0.55 * at.grain).astype(np.float32),
        "red": np.zeros(cube.n, np.float32), "violet": np.zeros(cube.n, np.float32),
        "clock": 0.0, "spin": 0.0, "way": 1.0, "jolt": 0.0, "tip": 0.0, "kicks": 0, "hits": np.zeros(2),
        "ghost": 0.0, "wax": 0.62, "snaps": 0, "since": 999.0, "drops": 0, "away": 0.0, "hush": 1.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["pens"].clear()
        for k in ("chalk", "red", "violet"):
            st[k][:] = 0
    st["clock"] += beats
    t = st["clock"]
    st["since"] = 999.0 if f.discontinuity else min(999.0, st["since"] + beats)
    song = f.track if f.track and f.track.phrase else None
    resting = song.phrase.kind != "chorus" if song else s.drive < 0.5
    if s.drop and (st["away"] > 5 or not st["drops"]):  # a new phrase inside the same drop isn't another drop
        st["since"], st["drops"] = 0.0, st["drops"] + 1
        st["pens"].clear()
        st["chalk"][:] = 0  # rubbed out
    st["away"] = st["away"] + beats if resting else st["away"] * np.exp(-beats / 2)
    since, drops = st["since"], st["drops"]
    alive = min(1.0, 4 * f.energy)
    storm, xyz = s.storm, st["xyz"]
    fury = s.storm if drops else 0.0
    second = drops > 0 and drops % 2 == 0
    duck = 1 - 0.3 * h.shine

    floating = s.calm > 4 and s.opened >= 8
    st["ghost"] += (floating - st["ghost"]) * (1 - np.exp(-beats / 3))
    ghost = st["ghost"]

    # Candles: wax that burns down as the beats pass, and a flame that leans and leaps on the kick
    snuffed = np.clip((since - 28) / 6, 0, 1) if drops and fury > 0.4 else 1.0
    st["wax"] += (0.16 + 0.46 * 0.5 ** (s.opened / 90) - st["wax"]) * (1 - np.exp(-beats / 4))
    lone = np.ones(4) if s.opened >= 4 else np.clip(0.25 + t / 8 - np.arange(4), 0, 1)
    flick = 0.5 + 0.25 * np.sin(t * 2.3 + np.arange(4) * 1.9) + 0.25 * np.sin(t * 5.1 + np.arange(4) * 4.1)
    q, high = st["quarter"], st["high"]
    base = st["wax"]
    tall = 0.10 + 0.05 * flick + 0.13 * ear.thump * (s.drive > 0.4)
    level = snuffed * (1 - ghost) * (1 - 0.75 * fury) * alive
    if level > 0.01:
        up = (high - base) / tall[q]
        flame = np.where((up > 0) & (up < 1), 1 - 0.55 * up, 0) * st["column"]
        body = (high <= base) * st["column"] * (0.05 + 0.13 * np.clip(1 - (base - high) / 0.25, 0, 1))
        rgb += (flame * lone[q] * level * (0.75 + 0.25 * flick[q]))[:, None] * c["flame"]
        rgb += (body * lone[q] * level)[:, None] * c["wax"]

    # Spirits: the four flames off their wicks, circling and bobbing at their own pace
    if ghost > 0.02:
        for k in range(4):
            a = np.pi / 4 + k * np.pi / 2 + (t * 0.10 if k % 2 else -t * 0.075)
            d = np.array([np.cos(a), np.sin(a)])
            d *= 1.28 / np.abs(d).max()
            # they keep to the rails, then slip up or down a post when they come to one
            y = 1.25 * np.clip(2.2 * np.sin(t * 0.13 + 1.7 * k), -1, 1)
            gap = np.sqrt((xyz[:, 0] - d[0])**2 + (xyz[:, 2] - d[1])**2 + (xyz[:, 1] - y)**2)
            near = np.clip(1.6 - gap / 0.22, 0, 1)
            halo = np.clip(1 - gap / 0.75, 0, 1) ** 2
            rgb += (ghost * alive * near)[:, None] * c["flame"] * 0.8
            rgb += (ghost * alive * halo * 0.75)[:, None] * c["spirit"]

    # The two roads swap on the kicks. Each opens out from the middle of the edges it crosses
    if ear.beat:
        st["kicks"] += 1
        st["hits"][st["kicks"] % 2] = 1.0
    st["hits"] *= np.exp(-beats / 0.45)
    if s.drive > 0.3 and fury < 0.6:
        for k in (0, 1):
            hit = st["hits"][k]
            reach = 0.10 + 0.42 * (1 - hit)
            line = (st["road"][k] < reach) & (st["road"][k] > reach - 0.22) & st["rail"]
            rgb += (line * hit * (1 - fury) * alive * 0.9 * duck)[:, None] * c["blood"]

    # The possessed spin. The snare staggers it, and every eighth one turns it round
    if ear.snap:
        st["snaps"] += 1
        st["jolt"] = 1.0
        if st["snaps"] % 8 == 0:
            st["way"] = -st["way"]
    st["jolt"] *= np.exp(-beats / 0.35)
    reel = s.scene % 2
    rate = (0.30 if reel else 0.62) + (1.9 if reel else 0.9) * st["jolt"]
    st["spin"] += beats * rate * st["way"]
    lean = (1.15 if second else 0.0) + (0.32 if second or reel else 0.10) * np.sin(t * np.pi / 8)
    st["tip"] += (lean - st["tip"]) * (1 - np.exp(-beats / 1.5))
    fade = np.exp(-beats / 0.4)
    st["red"] *= fade
    st["violet"] *= fade
    if fury > 0.05:
        risen = np.clip((since - 1.8) / 0.7, 0, 1)  # the fire gets there first
        p = turned(xyz, st["spin"], st["tip"])
        cross = np.minimum(np.abs(p[:, 0]), np.abs(p[:, 2]))
        blade = np.clip(2.5 - cross / 0.055, 0, 1) * risen
        np.maximum(st["red"], blade, out=st["red"])
        rgb += (st["red"] * st["red"] * float(fury * duck))[:, None] * c["blood"]
        rgb += (blade * fury * 0.5 * duck)[:, None] * c["flame"]
        if second:
            p = turned(xyz, -0.8 * st["spin"] + 0.6, -st["tip"])
            other = np.clip(2.5 - np.minimum(np.abs(p[:, 0]), np.abs(p[:, 2])) / 0.055, 0, 1) * risen
            np.maximum(st["violet"], other, out=st["violet"])
            rgb += (st["violet"] * st["violet"] * float(fury * duck))[:, None] * c["spirit"]
            met = np.minimum(st["red"], st["violet"]) > 0.5
            rgb += (met * fury * 0.8)[:, None] * c["chalk"]
        # the drop: fire along the chalk from the corners to the crossroads, then up through it
        if since < 6:
            # It has most of the way done on the first beat, behind a white-hot front
            run = 0.62 + since / 2
            lit = np.clip(1.25 - (run - st["arm"]) / (0.68 if drops > 1 else 0.9), 0, 1) * (st["arm"] < run)
            front = np.abs(st["arm"] - run + 0.07) < 0.07
            roof = high > 0.87
            where = st["floor"] | roof if drops > 1 else st["floor"]
            rgb *= 1 - 0.7 * float(np.clip(2.5 - since, 0, 1))
            rgb += (lit * where)[:, None] * c["flame"] * 1.3
            rgb += (front * where)[:, None] * c["chalk"]
            # up the posts too, and from the third drop on it falls to meet itself halfway
            tall = np.minimum(high, 1 - high) * 1.6 if drops > 2 else high
            tail = 0.22 if drops > 2 else 0.3 if drops > 1 else 0.5  # dark between the fires, so it stays a drawing
            rise = 0.22 + since / 1.8
            post = np.clip(1.3 - np.abs(tall - rise) / tail, 0, 1) * (tall < rise) * ~st["floor"] * ~(roof & where)
            rgb += post[:, None] * c["blood"]
            rgb += (post * (tall > rise - 0.07) * 0.8)[:, None] * c["chalk"]

    rgb *= s.light

    # The hand that draws. Low notes on the floor; once it's awake, high ones reach the ceiling
    if h.note:
        n = st["count"] = st["count"] + 1
        step = (n * 3) % 8
        if drops or s.opened > 48:
            step = (n * 3) % 4 + 16 if n % 4 == 3 else step + 8 * (h.pitch > 0.5)
        st["pens"].append([step, 0.0])
        del st["pens"][:-4]
    st["chalk"] *= np.exp(-beats / (1.1 if fury > 0.4 else 3.2))
    tip = np.zeros(len(high), np.float32)
    for pen in st["pens"]:
        was, pen[1] = pen[1], pen[1] + beats / 0.8
        lights, along = st["strokes"][pen[0]]
        st["chalk"][lights[along <= pen[1]]] = 1.0
        head = np.clip(1 - np.abs(along - min(pen[1], 1.0)) / 0.2, 0, 1) * min(1.0, 2.2 - pen[1])
        tip[lights] = np.maximum(tip[lights], head)
    st["pens"] = [p for p in st["pens"] if p[1] < 1.9]
    drawn = st["chalk"] * st["chalk"] * st["dust"] * (0.5 + 0.4 * h.level)
    # The hand goes faint for the last sixteen beats before a drop, so the fire has a dark to land in
    st["hush"] += ((0.45 if s.togo < 16.5 else 1.0) - st["hush"]) * (1 - np.exp(-beats / 0.7))
    hand = np.maximum(drawn, tip) * float(st["hush"] * s.hero_light * alive * np.clip(since / 2 - 1, 0.15, 1))
    rgb *= (1 - 0.8 * np.minimum(1, hand))[:, None]
    rgb += hand[:, None] * c["chalk"]
    np.clip(rgb, 0, 1, out=rgb)
