"""A polygraph. The cube is the machine: cream chart paper feeds along the top and bottom rails, a
notch a beat, and three pens, black-cherry, teal and grey, ride up and down the posts. Whatever a pen
does on the first post, the next post repeats a moment later, so a twitch travels round the paper.

Calm, each pen is one thin tick. When the voice asks, the cherry pen twitches first and the other two
cover for it. The breakdown is a pulse: flat lines, and one slow heartbeat walking round. The drop is
the lie: the pens slam from floor to ceiling and their wet ink scribbles the posts solid, two posts at
a time. In the second lie they tear off the paper and slash along the rails as well.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ask Me", "artist": "Duck Sauce", "bpm": 124.0, "seconds": 372}
SWATCHES = {"cherry": "#d0083c", "teal": "#00a894", "grey": "#8b93a3", "cream": "#ffe2b0"}
PENS = ("cherry", "teal", "grey")
REST = np.array([0.72, 0.50, 0.28])       # where each pen sits when nobody is lying
LONG = 64                                 # how many moments of each pen's past are kept
STEP = 1 / 12                             # beats between them


def setup(cube):
    at = Place(cube)
    rails = np.flatnonzero(np.abs(at.y) > 0.72)
    side = np.asarray(cube.xyz01)
    # how far round the paper each light is, 0 to 4, square not circular
    x, z = side[:, 0], side[:, 2]
    dist = np.stack((x, 1 - z, 1 - x, z))              # z=0 side, x=1 side, z=1 side, x=0 side
    face = np.argmin(np.stack((z, 1 - x, 1 - z, x)), axis=0)
    along = np.choose(face, (x, z, 1 - x, 1 - z)) + face
    posts = [np.flatnonzero((np.abs(at.y) < 0.99) & (np.hypot(x - a, z - b) < 0.17))
             for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
    # each pen has its own strips on a post, so three inks can lie side by side
    lanes = []
    for p in posts:
        turn = np.arctan2(z[p] - z[p].mean(), x[p] - x[p].mean()) / (2 * np.pi) % 1.0
        lanes.append((turn * 3).astype(int) % 3)
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "at": at, "posts": posts, "lanes": lanes,
            "rails": rails, "along": along[rails], "top": at.y[rails] > 0, "ink": np.zeros((3, cube.n), np.float32),
            "past": np.tile(REST, (LONG, 1)), "since": 0.0, "kicked": np.full(3, 9.0), "size": 0.0, "asks": 0,
            "feed": 0.0, "goal": 0.0, "clock": 0.0, "was": np.tile(REST, (4, 1)), "marks": [], "slash": 9.0,
            "beatage": 9.0, "pair": 0}


def add(rgb, tint, amount, where=None):
    """Add light only where there is some: most of the cube is dark."""
    lit = np.flatnonzero(amount > 0.004)
    at = lit if where is None else where[lit]
    rgb[at] += tint * amount[lit].astype(np.float32)[:, None]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["ink"][:] = 0
        st["past"][:] = REST
        st["was"][:] = REST
        st["marks"].clear()
    alive = min(1.0, 3 * f.energy)
    calm = s.drive < 0.5
    lying = s.storm > 0.72 and not calm
    torn = lying and (s.drops % 2 == 0 or s.scene % 2 == 1)
    st["clock"] += beats
    st["beatage"] = 0.0 if ear.beat else st["beatage"] + beats
    if ear.beat:
        st["pair"] += 1
        st["goal"] += 0.125

    # --- the hand on each pen ---------------------------------------------------------------------
    if h.note:
        st["asks"] += 1
        st["kicked"][:] = (0.0, -0.35, -0.6)           # cherry first, the others cover for it
        st["size"] = 0.10 + 0.13 * h.level
        st["marks"] = st["marks"][-11:] + [st["feed"]]
    st["kicked"] += beats
    k = np.maximum(st["kicked"], 0)
    twitch = st["size"] * np.sin(k * 2 * np.pi * 2.5) * np.exp(-k / 0.45) * (st["kicked"] > 0) * (1.0, 0.7, 0.55)
    if lying:
        # floor to ceiling on the beat, the three of them out of step
        turn = st["clock"] * np.array([0.5, 0.5, 0.25]) + np.array([0.0, 0.33, 0.6])
        hand = 0.5 + 0.56 * np.clip(1.5 * np.sin(2 * np.pi * turn), -1, 1)
        if s.since < 1:
            hand = np.full(3, float(np.clip(s.since * 2, 0, 1)))
    elif calm:
        beat = st["clock"] % 4
        heart = 0.26 * np.exp(-((beat - 0.5) / 0.10) ** 2) - 0.14 * np.exp(-((beat - 0.75) / 0.09) ** 2)
        hand = REST + heart * np.array([1.0, 0.0, 0.0]) + 0.5 * twitch
    else:
        hand = REST + twitch + 0.012 * np.sin(st["clock"] * np.array([1.1, 1.7, 0.9]))
    st["since"] += beats
    while st["since"] >= STEP:
        st["since"] -= STEP
        st["past"] = np.vstack((hand, st["past"][:-1]))

    # --- wet ink on the posts ----------------------------------------------------------------------
    ink = st["ink"]
    dry = 0.22 if not lying else 1.5
    ink *= np.exp(-beats / dry)
    y = st["at"].up
    delay = 0 if s.since < 1 else (6 if not lying else 5)
    for j, post in enumerate(st["posts"]):
        now = st["past"][j * delay]
        rows, lane = y[post], st["lanes"][j]
        writing = 1.0 if not lying or s.since < 4 or (st["pair"] // 2 + j) % 2 == 0 else 0.0
        for pen in range(3):
            lo, hi = sorted((float(st["was"][j, pen]), float(now[pen])))
            wet = np.clip((0.018 - np.maximum(lo - rows, rows - hi)) * 90, 0, 1) * writing
            own = lane == pen if lying else True
            ink[pen, post] = np.maximum(ink[pen, post], wet * own)
        st["was"][j] = now
    bold = 1.0 if lying else 0.75
    for pen, name in enumerate(PENS):
        show = ink[pen] ** (1.0 if lying else 1.5) * bold * alive
        if not lying and pen:
            show = show * (0.6 - 0.3 * calm)
        add(rgb, c[name], show)

    # --- the paper -------------------------------------------------------------------------------------
    st["feed"] += (st["goal"] - st["feed"]) * (1 - np.exp(-beats / 0.10))
    rails, along, top = st["rails"], st["along"], st["top"]
    grid = (along - st["feed"]) * 8 % 1.0
    ticks = (grid < 0.13) * (0.45 if not lying else 0.18) * (0.7 + 0.3 * np.exp(-st["beatage"] / 0.3))
    paper = ticks * alive * np.where(top, 1.0, 0.8 if not calm else 0.0)
    add(rgb, c["cream"], paper, rails)
    # every question leaves a cherry mark that rides away on the bottom paper
    red = np.zeros(len(rails), np.float32)
    for mark in st["marks"]:
        gone = st["feed"] - mark
        if gone < 2:
            away = np.abs((along - gone + 2) % 4 - 2)
            red = np.maximum(red, np.clip((0.045 - away) * 60, 0, 1) * (1 - gone / 2))
    add(rgb, c["cherry"], (red * ~top * alive * 0.9), rails)
    if torn:
        # the pens have left the posts: hard slashes run off along the rails and whip back
        reach = 0.5 + 0.5 * np.sin(2 * np.pi * (st["clock"] * 0.25))
        for pen, name in enumerate(PENS[:2]):
            head = (reach * 2 + pen * 2) % 4
            behind = (head - along) % 4 if np.cos(2 * np.pi * st["clock"] * 0.25) > 0 else (along - head) % 4
            slash = np.clip((0.55 - behind) * 30, 0, 1) * (top == (pen == 0))
            add(rgb, c[name], (slash * alive), rails)

    # --- the needle tips, which is where the voice is ------------------------------------------------------
    rgb *= s.light
    for j, post in enumerate(st["posts"]):
        now = st["past"][j * delay]
        tip = np.clip((0.022 - np.abs(y[post] - now[0])) * 90, 0, 1)
        if lying:
            tip = tip * (0.4 + 0.6 * h.shine)
        glow = (0.30 + 0.9 * h.shine) * (1.0 if j == 0 or lying or not calm else 0.6)
        rgb[post] += (c["cherry"] * 0.6 + c["cream"] * 0.7 * h.shine) * (tip * glow * alive * s.hero_light)[:, None]
