"""Hopscotch on a pavement. Squares are chalked in pink and powder blue along the ground at the crowd's feet, a white
pebble is tossed ahead, and one hopping light lands square to square on the beat, skipping the one with the pebble.
Philippa's voice chalks strokes along the top beam, a new one for every syllable, and they smudge away. In the
breakdown it rains and the colours run down the posts. At the drop the court folds up the walls: one foot, two feet,
one foot, two feet up the front, HOME on the top beam, then over the roof and round again. The second drop has two
hoppers, one going up as the other comes down.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Back to the Street", "artist": "Bcee / Philippa Hanna", "bpm": 174, "seconds": 295}
SWATCHES = {"pink": "#ff3f86", "powder": "#4a9dff", "lemon": "#ffd84a", "chalk": "#f4f0ff"}
# Cells: 0-3 up the left post, 4-8 along the front of the ground, 9-12 up the right post, 13-17 the front of the
# roof, 18-20 and 21-23 back along its sides, 24 the far end of it, 25-28 down the two back posts, 29 the rest.
CELLS = 30
WALK = (3, 2, 1, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12)  # the court while it's flat: down one side, along, up the other
GROUND = (4, 5, 6, 7, 8)
HOME = (13, 14, 15, 16, 17)
# One foot, two feet, up the wall and over the roof
# How soon each cell folds up after the drop, in rows
ROW = np.array([1, 2, 3, 4, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 5, 5, 5, 5, 6, 7, 8, 6, 7, 8, 9, 99, 99, 99, 99, 99])
CLIMB = (GROUND, (0,), (1, 10), (11,), (3, 12), HOME, (18, 21), (20, 23))
SHOWN = 72  # places along the top beam the voice can write on


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    cell, u = np.full(cube.n, 29), np.zeros(cube.n)
    v = (y + 0.74) / 1.48 * 4
    side = np.clip((z + 1) / 1.75 * 3, 0, 2.999)
    along = np.clip((x + 1) / 2 * 5, 0, 4.999)
    front, high, low = z > 0.74, y > 0.74, y < -0.74
    middle = ~high & ~low
    for mask, first, p in ((front & low, 4, along), (front & high, 13, along),
                           (front & middle & (x < 0), 0, v), (front & middle & (x > 0), 9, v),
                           (~front & high & (x < -0.74), 18, 2.999 - side), (~front & high & (x > 0.74), 21, 2.999 - side)):
        p = np.clip(p, 0, None)
        cell[mask], u[mask] = first + p[mask].astype(int), p[mask] % 1.0
    back = high & (cell == 29)
    cell[back], u[back] = 24, (x[back] + 1) / 2
    for i, sx in enumerate((-1, 1)):
        m = middle & ~front & (x * sx > 0)
        cell[m], u[m] = 25 + 2 * i + (y[m] > 0), (y[m] + 0.74) / 0.74 % 1.0
    line = ((u < 0.19) | (u > 0.81)) & (cell < 25)
    body = (u > 0.05) & (u < 0.95)
    dust = 0.30 + 0.70 * (at.grain > 0.22) * (0.6 + 0.4 * at.grain)  # chalk never fills in evenly
    tint = np.array([i % 2 for i in range(CELLS)])
    tint[9:13] = 1 - tint[9:13]  # the two posts are opposite colours
    top = np.flatnonzero(front & high)
    posts = np.flatnonzero(middle)
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": at, "cell": cell, "tint": tint,
            "line": (line * dust).astype(np.float32), "body": (body * dust).astype(np.float32),
            "fill": np.zeros(CELLS), "hot": np.zeros(CELLS), "drawn": np.zeros(CELLS), "step": 0, "climb": 0,
            "peb": 6, "peb_was": 6, "fly": 9.0, "top": top, "slot": np.clip((x[top] + 1) / 2 * SHOWN, 0, SHOWN - 1).astype(int),
            "wrote": np.zeros(SHOWN), "ink": np.zeros(SHOWN, int), "pen": 0.0, "pens": 0,
            "posts": posts, "lane": at.lane[posts], "rain": 0.0, "wet": 0.0, "dust": dust[top].astype(np.float32),
            "topgrain": at.grain[top], "puff": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats, alive = f.dt / s.span, min(1.0, 3 * f.energy)
    fill, hot, drawn = st["fill"], st["hot"], st["drawn"]
    if f.discontinuity:
        fill[:] = hot[:] = drawn[:] = 0
        st["wrote"][:] = 0
    two = np.array([c["pink"], c["powder"]])
    folded = s.since < 30 or s.storm > 0.6
    twice = s.drops % 2 == 0 and s.drops > 0
    if s.drop:
        fill[:] = hot[:] = drawn[:] = 0
        st["climb"] = 0
    fill *= np.exp(-beats / (1.25 if folded else 1.5))
    hot *= np.exp(-beats / 0.28)
    st["fly"] += beats
    st["puff"] += beats
    st["wet"] += ((s.calm > 6) * 1.0 - st["wet"]) * (1 - np.exp(-beats / (4.0 if s.calm > 6 else 0.7)))

    # --- hopping -----------------------------------------------------------------
    if (s.ear.beat or s.drop) and alive > 0.3:
        if folded:
            n = st["climb"]
            st["climb"] += 1
            land = [CLIMB[n % 8]]
            if n % 8 == 5:
                st["puff"] = 0.0
            if twice or s.scene % 2:  # another hopper, coming the other way
                land.append(CLIMB[(4 - n) % 8])
            for squares in land:
                for k in squares if s.since > 2 or s.drop else ():
                    fill[k], hot[k] = 1.15, 1.0
        else:
            n = st["step"]
            st["step"] += 1
            k = n % 24
            k = WALK[k if k < 13 else 24 - k]  # there and back
            if n % 8 == 4:  # toss the pebble a few squares on
                m = (n + 5) % 24
                st["peb_was"], st["peb"], st["fly"] = st["peb"], WALK[m if m < 13 else 24 - m], 0.0
            if k != st["peb"]:
                fill[k] = hot[k] = 1.0
    # The drop: the whole court folds up the wall and over the roof, a row at a time
    if s.since < 2.4:
        now = (ROW * 0.24 <= s.since) & (ROW * 0.24 > s.since - beats - 1e-6)
        fill[now] = 1.4
        hot[now] = 1.6
    # The court is chalked a square at a time from the middle of the ground out. The rain takes it back.
    if folded:
        goal = np.zeros(CELLS)
        goal[:13] = 1
        goal[ROW * 0.24 > s.since] = 0
        drawn += (goal - drawn) * (1 - np.exp(-beats / 0.3))
    else:
        many = 2 + min(5, s.opened // 12) if not s.drops else 6
        reach = np.abs(np.arange(13) - 6) < many
        goal = np.zeros(CELLS)
        goal[np.array(WALK)] = reach * (1 - 0.75 * st["wet"])
        drawn += (goal - drawn) * (1 - np.exp(-beats / 2.0))

    # --- the court --------------------------------------------------------------------
    paint = two[st["tint"]]
    if folded and s.scene % 2:
        paint = two[1 - st["tint"]]
    paint[13:18] = c["lemon"] if folded else paint[13:18]
    pulse = 0.55 + 0.45 * s.ear.thump
    outline = paint * (drawn * (0.90 if folded else 0.62) * (0.75 + 0.25 * pulse) * alive)[:, None]
    solid = paint * (fill * 1.05 * alive)[:, None] + c["chalk"] * (hot * 0.38 * alive)[:, None]
    cell = st["cell"]
    rgb += outline.astype(np.float32)[cell] * st["line"][:, None]
    rgb += solid.astype(np.float32)[cell] * st["body"][:, None]

    # the pebble: it skitters along, then lies in its square
    if not folded and st["wet"] < 0.9 and s.opened >= 4:
        go = min(1.0, st["fly"] / 1.2)
        a, b = WALK.index(st["peb_was"]), WALK.index(st["peb"])
        k = WALK[int(round(a + (b - a) * go))]
        here = np.flatnonzero(cell == k)
        rgb[here] = c["chalk"] * (st["body"][here] * (0.55 + 0.45 * (go < 1)) * alive * (1 - st["wet"]))[:, None]

    # --- rain ------------------------------------------------------------------------
    st["rain"] += beats * 0.16
    if st["wet"] > 0.02:
        y = st["at"].up[st["posts"]]
        lane = st["lane"]
        run = (y + st["rain"] * (0.6 + 0.8 * lane) + 7 * lane) % 1.0  # a drop with a streak above it
        drip = np.where(run < 0.30, (1 - run / 0.30) ** 1.5, 0) * (lane < 0.75)
        tone = two[(lane * 50).astype(int) % 2]
        front = np.where(st["at"].z[st["posts"]] > 0, 1.0, 0.45)
        rgb[st["posts"]] += (tone * (drip * front * 0.85 * st["wet"] * alive)[:, None]).astype(np.float32)

    rgb *= s.light

    # --- the voice, in chalk along the top ------------------------------------------------
    st["wrote"] *= np.exp(-beats / (5.0 if not folded else 2.0))
    if h.note:
        st["pens"] += 1
        st["pen"] = (st["pen"] + 3) % SHOWN  # lift the chalk
    if h.on:
        was = st["pen"]
        st["pen"] = was + beats * (9 + 5 * h.level)
        k = np.arange(int(was), int(st["pen"]) + 2) % SHOWN
        st["wrote"][k], st["ink"][k] = 1.0, st["pens"] % 3
        st["pen"] %= SHOWN
    inks = np.array([c["chalk"], c["pink"], c["powder"]])
    wrote, slot = st["wrote"], st["slot"]
    gone = st["topgrain"] < 0.15 + 0.85 * wrote[slot]  # it goes a grain at a time
    share = (0.45 if folded else 1.0) * alive * s.hero_light
    tone = inks[st["ink"]] * (np.clip(wrote * 1.3, 0, 1) * share)[:, None]
    write = tone.astype(np.float32)[slot] * (gone * st["dust"])[:, None]
    if folded:
        busy = min(1.0, fill[15] * 2)
        write = write * (1 - busy)
    tip = np.abs(slot - st["pen"]) < 2.2
    write[tip] += c["chalk"] * (h.shine * share)
    rgb[st["top"]] += write
    # Home: the chalk dust that both feet knock off the roof falls down the front
    if folded and st["puff"] < 2.5:
        y = st["at"].up[st["posts"]]
        level = 0.95 - 0.36 * st["puff"]
        fleck = (np.abs(y - level - 0.18 * (st["at"].grain[st["posts"]] - 0.5)) < 0.05) & (st["at"].z[st["posts"]] > 0)
        rgb[st["posts"][fleck]] += c["lemon"] * (0.7 * (1 - st["puff"] / 2.5))
    np.clip(rgb, 0, 1, out=rgb)
