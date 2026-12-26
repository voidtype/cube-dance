"""A fishing jig having the time of its life.

One flashy silver lure with a fuchsia skirt hops on a hair-thin line down a front post: two twitches up, one flop
down, a wink of light at every flick, and the skirt flares with the voice. Dark fish hang about on the rest of
the front. One of them copies the step, a beat late, then another, until the whole water is doing it.

The drop is the bite. The line goes rigid and white, the lure is yanked to the top, and the shoal dances after it,
up both front posts, over the top edge and away: two steps up, one step back. Later it leads them round the
front in a conga line, and the two sides swap ways. From the second drop there are two lures.
"""
import numpy as np

from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Gettin' Jiggy Wit It", "artist": "Will Smith", "bpm": 107.9, "seconds": 228}
SWATCHES = {"silver": "#e6f4ff", "skirt": "#ff1f9c", "deep": "#067a86", "scale": "#4dffd8"}
SILVER, SKIRT, DEEP, SCALE = range(4)
GAP, LOOP = 0.80, 9.6  # metres from fish to fish, and round the front
HOMES = ((1.75, 1), (0.55, 1), (3.3, 1), (8.3, -1), (4.6, -1), (6.9, 1))  # metres round the front, and which way they face


def _along(p, points):
    """For each light, metres along a bent line to the nearest place on it."""
    best, where, gone = np.full(len(p), 9.0), np.zeros(len(p)), 0.0
    for a, b in zip(points[:-1], points[1:]):
        long = np.linalg.norm(b - a)
        t = (p - a) @ (b - a) / long**2
        away = np.linalg.norm(p - (a + np.clip(t, 0, 1)[:, None] * (b - a)), axis=1)
        near = away < best
        best[near], where[near] = away[near], gone + np.clip(t[near], -0.06, 1.06) * long
        gone += long
    return where.astype(np.float32), best < 0.3


def setup(cube):
    p = cube.xyz.astype(np.float64)
    front = np.flatnonzero(p[:, 2] > 1.0)
    q = p[front]
    e = 1.2
    ring = np.array([(-e, -e), (-e, e), (e, e), (e, -e), (-e, -e)])
    around, _ = _along(q[:, :2], ring)  # up the left post, over, down the right, back along the floor
    over = np.zeros(cube.n, np.float32)
    on = np.zeros(cube.n, bool)
    for side in (-1, 1):  # up a front post, back over the top, down behind
        way, near = _along(p, np.array([(side * e, -e, e), (side * e, e, e), (side * e, e, -e), (side * e, -e, -e)]))
        over[near], on = way[near], on | near
    x, y, z = (v.astype(np.float32) for v in q.T)
    outer = z > 1.28
    return {"hero": Hero("voice", 250, 1300), "score": Score(), "front": front, "around": around, "over": over, "on": on,
            "left": cube.xyz[:, 0] < 0, "fade": np.where(over < 2.5, 1.0, 0.42).astype(np.float32) * on,
            "x": x, "y": y, "post": [(x * k > 1.0) for k in (-1, 1)], "beam": (y > 1.0),
            "hair": [outer & (np.abs(x * k - 1.31) < 0.06) for k in (-1, 1)], "rod": outer & (np.abs(y - 1.31) < 0.06),
            "strand": cube.rng.random(len(cube.runs)).astype(np.float32)[np.searchsorted(
                [r.start for r in cube.runs], front, side="right") - 1],
            "count": 0, "part": 0.0, "wink": 0.0, "flick": 0.0, "skirt": 0.0, "tide": 0.0}


def _jig(w):
    """Two twitches up, one flop down, and a little bounce. Height over a bar, 0 to 1."""
    w = np.asarray(w, np.float32) % 4
    up = lambda v: np.clip(v / 0.30, 0, 1) ** 0.6
    return 0.5 * up(w) * (w < 2) + 0.5 * up(w - 1) * ((w >= 1) & (w < 2)) \
        + np.where(w >= 2, np.clip(1 - np.clip((w - 2) / 0.55, 0, 1) ** 2, 0, 1), 0) \
        + np.where(w >= 2.55, 0.14 * np.abs(np.sin(np.pi * (w - 2.55) / 0.72)) * np.clip((4 - w) / 1.4, 0, 1), 0)


def _fish(q):
    """The shape of a fish by metres back from its nose: body, a thin waist, a tail. And its eye."""
    return ((q > 0) & (q < 0.36)) | ((q > 0.42) & (q < 0.55)), (q > 0.05) & (q < 0.12)


def render(f, rgb):
    st, h = f.state, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(count=0, part=0.0, wink=0.0, flick=0.0)
    alive, drive = float(min(1.0, 3 * f.energy)), float(s.drive)
    st["part"] = min(0.999, st["part"] + beats)
    if ear.beat:
        st["count"] += 1
        st["part"] = 0.0
        st["flick"] = 1.0
    if s.drop:
        st.update(count=0, part=0.0)
    if h.note:
        st["wink"] = 1.0
    st["wink"] *= float(np.exp(-beats / 0.35))
    st["flick"] *= float(np.exp(-beats / 0.30))
    st["skirt"] += (float(h.level) - st["skirt"]) * (1 - float(np.exp(-beats / 0.2)))
    st["tide"] += beats
    w, bar = st["count"] % 4 + st["part"], st["count"] // 4
    act = st["count"] // 32
    x, y, around, front = st["x"], st["y"], st["around"], st["front"]
    bite = bool(s.drops and s.storm > 0.70 and (drive > 0.4 or s.since < 20))
    still = drive < 0.4 and s.calm > 3
    ink = np.zeros((4, len(front)), np.float32)  # the front of the cube
    lures = []  # (path, place, facing): each lure is on a post, or on the way round the front

    if not bite:
        # --- the line, the lure, and fish that learn the step -----------------------------------
        side = act % 2
        slow = np.sin(st["tide"] * 2 * np.pi / 32)
        high = 0.10 + 0.32 * slow + (0.06 * np.sin(0.8 * st["tide"]) if still else 0.75 * float(_jig(w)) - 0.45)
        line = (st["hair"][side] & (y > high)) | (st["rod"] & (x * (2 * side - 1) > 0))
        ink[SILVER] += line * (alive * (0.34 + 0.35 * st["flick"] * drive))
        lures.append((st["post"][side], y - high))
        known = min(len(HOMES), (2 if s.drops else 0) + act + st["count"] // 16 % 2 + (st["count"] >= 8))
        for k, (home, way) in enumerate(HOMES):
            if side == 0 and (home < 2.6 or 4.8 < home < 7.2):
                home, way = 7.2 - home, -way  # the lure is on their post, so they've moved across
            copies = k < known and not still
            step = 0.45 * float(_jig(w - 1 - 0.25 * (k % 3))) if copies else 0.05 * float(np.sin(0.4 * st["tide"] + 2 * k))
            nose = home + way * (step + 0.1)
            gap = (way * (nose - around) + LOOP / 2) % LOOP - LOOP / 2
            body, eye = _fish(gap)
            glow = 0.55 if copies else 0.26
            ink[DEEP] += body * (glow * alive)
            ink[SCALE] += eye * ((0.8 if copies else 0.35) * alive)
    else:
        # --- the bite ---------------------------------------------------------------------------
        order = (0, 1, 2) if s.drops % 2 else (1, 2, 0)
        scene, two = order[s.scene % 3], s.drops >= 2
        # a bar takes the shoal one fish further on: two steps up and one back
        travel = GAP * (bar + float(np.clip(w / 0.3, 0, 1) * 0.75 + np.clip((w - 1) / 0.3, 0, 1) * 0.75
                                    - np.clip((w - 2) / 0.5, 0, 1) * 0.5))
        hit = 0.70 + 0.30 * st["flick"]
        taut = st["rod"] | st["hair"][0] | st["hair"][1]
        yank = min(1.0, s.since / 1.5)
        if scene in (0, 2):  # up the posts and over the top. Or up one and down the other.
            over = st["over"]
            place = np.where(st["left"] | (scene == 0), travel - over, travel + over)
            back = place % GAP
            body, eye = _fish(back)
            odd = np.floor(place / GAP).astype(int) % 3 == 0
            arrived = over < 0.8 + 7.0 * s.since / 2 if s.since < 2 else 1.0
            glow = st["fade"] * arrived * (hit * alive * float(s.light))
            rgb += np.stack((body * ~odd * glow, eye * glow, body * odd * glow), 1).astype(np.float32) @ np.stack(
                [f.colour[k] for k in ("deep", "silver", "scale")])
            sway = 0.62 * np.sin(np.pi * (bar + float(_jig(w))) / 4)
            if s.since < 1.5:  # yanked up the post first
                lures.append((st["post"][1], y - (-1.2 + 2.4 * yank)))
            else:
                for go in ((-1, 1) if two else (1,)):
                    lures.append((st["beam"] & (np.abs(x) < 1.1), go * x - (0.55 + 0.35 * sway if two else sway)))
        else:  # a conga line round the front, the lure at its head
            lead = travel * 1.5
            for turn in ((0.0, LOOP / 2) if two else (0.0,)):
                back = (lead + turn - around) % LOOP
                line = back - 0.55
                many = (4 if two else 7) * GAP
                body, eye = _fish(line % GAP)
                here = (line > 0) & (line < many)
                odd = (line // GAP) % 2 == 1
                ink[DEEP] += body * here * ~odd * (1.0 * hit * alive)
                ink[SCALE] += body * here * odd * (0.75 * hit * alive)
                ink[SILVER] += eye * here * (0.8 * alive)
                near = (back + LOOP / 2) % LOOP - LOOP / 2
                lures.append((np.ones(len(x), bool), -near))
        white = 0.42 + 0.58 * float(np.exp(-s.since / 2.5)) + 0.15 * st["flick"]
        if s.since < 4:  # the lure goes up so fast it leaves its colour behind it
            wake = (st["post"][0] | st["post"][1]) & (y < -1.0 + 2.4 * yank)
            ink[SKIRT] += wake * (0.95 * alive * max(0.0, 1 - s.since / 4))
        ink[SILVER] += taut * (white * alive)  # rigid at once

    # --- the lure, last so it stays on top ------------------------------------------------------
    pal = np.stack([f.colour[k] for k in SWATCHES])
    part = rgb[front] + (ink.T @ pal) * float(s.light)
    show = alive * float(s.hero_light)
    flare = 0.20 + 0.22 * st["strand"] + 0.34 * st["skirt"] + 0.12 * st["flick"]
    for on, gap in lures:  # gap is metres ahead of its middle: silver body, a dark band, then the skirt
        body = on & (np.abs(gap) < 0.19 * f.size)
        band = on & (np.abs(gap - 0.03) < 0.022)
        skirt = on & (gap < -0.19) & (gap > -0.19 - flare)
        clear = on & (np.abs(gap + 0.1) < 0.75)
        part[clear] *= 0.25
        part[body] = f.colour["silver"] * (show * min(1.0, 0.62 + 0.4 * max(st["wink"], st["flick"] * drive)))
        part[band] = 0
        part[skirt] = f.colour["skirt"] * (show * (0.80 + 0.20 * st["skirt"]))
        if st["wink"] > 0.35:  # a glint off its nose
            part[on & (gap > 0.19) & (gap < 0.19 + 0.25 * st["wink"])] = f.colour["silver"] * show
    rgb[front] = part
