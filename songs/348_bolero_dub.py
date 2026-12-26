"""One snare, one post. A bolero figure is written down a single edge as long dashes and quick
triplets, and played there again and again, dry and red, by a player who never stops.

Each phrase of the intro another edge picks the figure up in wine and then brass, a dub echo
late, and every snare that's heard burns its own dash white and throws it out to the next edges,
later and darker each time. The drop is the whole frame playing that one figure: first in unison,
posts against rails, then as a canon running round the cube, then as flat plates of light cut
across it. Every eight bars it all stops dead for a bar and there's only the lone post again.
In the breakdown the four posts pass long, slow brass notes between them. The second drop
starts on the plates, now climbing as rings, and the third on the canon.
"""

import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bolero Dub (Extended Mix)", "artist": "Isenberg", "bpm": 176.0, "seconds": 300}
SWATCHES = {"red": "#ff1c12", "wine": "#96001f", "brass": "#ff9d1f", "bone": "#fff0d8"}

FIGURE = 8.0  # beats: tum, ta-ta-ta, tum, ta-ta-ta, tum, tum, ta-ta-ta, ta-ta-ta
STARTS = np.array([0, 1, 4 / 3, 5 / 3, 2, 3, 10 / 3, 11 / 3, 4, 5, 6, 19 / 3, 20 / 3, 7, 22 / 3, 23 / 3], np.float32)
LENGTHS = np.diff(np.append(STARTS, FIGURE)).astype(np.float32)


def _written(along):
    """Which dash of the figure is at each place on a line from 0 to 1, or -1 in a gap."""
    at = np.clip(along, 0, 0.9999) * FIGURE
    dash = np.searchsorted(STARTS, at, side="right") - 1
    gap = np.where(LENGTHS[dash] > 0.5, 0.2, 0.09)
    return np.where(at - STARTS[dash] < LENGTHS[dash] - gap, dash, -1)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    side = np.where(p >= 0, 1, -1)
    along = cube.xyz01[np.arange(cube.n), axis]
    # The lone post is the one at the front. Hops say how far an echo has to go to reach an edge.
    post = axis == 1
    away = (side[:, 0] < 0).astype(int) + (side[:, 2] < 0)
    hops = np.where(post, 2 * away, np.where(axis == 0, side[:, 2] < 0, side[:, 0] < 0) * 2 + 1 + (side[:, 1] < 0))
    # Going round: each edge has its own place in the canon
    lap = np.floor((at.around * 8 + 0.5) % 8)
    canon = np.where(post, lap, lap + np.where(side[:, 1] > 0, 0.0, 4.0)) % 8
    # The order edges join in the intro
    join = np.full(cube.n, 9)
    join[post & (away == 0)] = 0
    join[post & (side[:, 0] < 0) & (side[:, 2] > 0)] = 1
    join[post & (side[:, 0] > 0) & (side[:, 2] < 0)] = 2
    join[(axis == 0) & (side[:, 1] > 0) & (side[:, 2] > 0)] = 3
    # Rails are read away from the lone post, posts from the top down, as a page is
    read = 1 - along
    plates = 0.5 + (at.x + at.z) / 4
    return {
        "hero": Hero("drums"), "score": Score(), "at": at, "post": post, "lone": post & (away == 0),
        "hops": hops.astype(np.float32), "canon": canon.astype(np.float32), "join": join,
        "edge_dash": _written(read), "plate_dash": _written(1 - plates), "ring_dash": _written(at.up),
        "knot": np.clip(1.6 - 7 * at.arm, 0, 1).astype(np.float32),
        "pos": 0.0, "echo": [], "cut": 0.0,
    }


def _play(pos, late, dash, fade, stay=0.0):
    """The figure as light: 1 as a dash is struck, then what stays written until the page turns."""
    page = (pos - late) % FIGURE
    age = page - STARTS[dash]
    ink = np.where(age >= 0, stay + (1 - stay) * np.exp(-np.maximum(age, 0) / fade), stay * np.exp(-page / 1.6))
    return (ink * (dash >= 0)).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    ear, g = s.ear, st["at"]
    if f.discontinuity:
        st["echo"], st["cut"] = [], 0.0
    beats = f.dt / s.span
    # The player's own clock. It leans on every beat it hears, and starts again with a drop.
    st["pos"] += beats
    if ear.beat:
        off = (st["pos"] + 0.5) % 1.0 - 0.5
        st["pos"] -= off * (1.0 if abs(off) < 0.2 else 0.5)
    if s.drop:
        st["pos"], st["echo"] = 0.0, []
    pos = st["pos"]
    storm = float(np.clip(1.6 * s.storm - 0.45, 0, 1))
    calm = float(np.clip((s.calm - 4) / 6, 0, 1)) * (1 - storm)
    # Dead stop for the last bar of every eight: only the lone post goes on
    stop = storm > 0.4 and s.since < 900 and s.since % 32 >= 28
    st["cut"] += (float(stop) - st["cut"]) * (1 - np.exp(-f.dt / 0.02))
    band = 1 - st["cut"]
    heard = 0.35 + 0.65 * min(1.0, 2 * f.energy)
    lone, dash = st["lone"], st["edge_dash"]

    # --- the band in the intro and between drops: one more edge each phrase, each one later --
    quiet = (1 - storm) * (1 - calm) * heard
    if quiet > 0.02:
        players = min(3, s.opened // 32)
        for k in range(1, players + 1):
            who = st["join"] == k
            glow = _play(pos, 0.75 * k, dash[who], 1.2, 0.4)
            tone = c["wine"] * 1.6 if k < 3 else c["brass"]
            rgb[who] += tone * (glow * quiet * 0.9)[:, None]

    # --- the breakdown: long brass notes handed from post to post, half as fast --------------
    if calm > 0.02:
        turn = pos / 8.0
        for k in range(4):
            here = (turn - k) % 4.0  # each post holds the page for two bars
            swell = np.clip(here * 3, 0, 1) * np.clip(1.6 - here, 0, 1)
            if swell < 0.02:
                continue
            who = np.flatnonzero(st["post"] & (g.quarter == k) & ~lone)
            shown = np.clip((here * 1.3 - (1 - g.up[who])) * 9, 0, 1) * (dash[who] >= 0)
            rgb[who] += c["brass"] * (shown * swell * calm * (0.6 + 0.4 * ear.voice))[:, None]

    # --- the drop: the whole frame has it ----------------------------------------------------
    if storm > 0.02:
        scene = (s.scene + 2 * max(0, s.drops - 1)) % 3
        push = storm * band
        if scene == 0:  # in unison, posts red and rails brass, written out until the page turns
            glow = _play(pos, 0.0, dash, 1.0, 0.45)
            tone = np.where(st["post"][:, None], c["red"], c["brass"])
        elif scene == 1:  # a canon round the cube, red turning to wine
            glow = _play(pos, st["canon"], dash, 0.9, 0.42)
            lead = (np.floor(pos / 2) % 8 == st["canon"])[:, None]
            tone = np.where(lead, c["brass"], c["red"])
        else:  # plates cut straight across the frame, or rings climbing it
            sheet = st["ring_dash"] if s.drops % 2 == 0 else st["plate_dash"]
            glow = _play(pos, 0.0, sheet, 0.9, 0.42)
            echo = _play(pos, 1.5, sheet, 0.8)
            rgb += c["wine"] * (echo * push * 0.8)[:, None]
            tone = np.where((LENGTHS[sheet] > 0.5)[:, None], c["brass"], c["red"])
        # The drop strikes every dash of the page at once
        glow = np.maximum(glow, np.where(st["edge_dash"] >= 0, np.exp(-s.since / 0.9), 0) if s.since < 5 else 0)
        rgb += tone * (glow * push * (0.85 + 0.25 * ear.rumble))[:, None]
        rgb += c["wine"] * (st["knot"] * ear.thump * push * 1.3)[:, None]

    # --- the dub: what the snare just struck comes back from further away --------------------
    if ear.snap and (not st["echo"] or st["echo"][-1][0] > 0.3):
        now = int(np.searchsorted(STARTS, pos % FIGURE, side="right") - 1)
        st["echo"] = st["echo"][-3:] + [[0.0, now]]
    reach = 0.35 + 0.65 * max(storm, calm)
    for one in st["echo"]:
        one[0] += beats
        if one[0] > 5:
            continue
        who = np.flatnonzero(dash == one[1])
        age = one[0] - 0.75 * st["hops"][who]
        glow = np.where(age >= 0, np.exp(-np.maximum(age, 0) / 0.35), 0) * 0.72 ** st["hops"][who] * reach
        rgb[who] += c["brass"] * (glow * band * 0.9 * (st["hops"][who] > 0))[:, None]
    rgb *= s.light

    # --- the lone post, dry, over everything ---------------------------------------------------
    who = np.flatnonzero(lone)
    rgb[who] *= 0.15
    glow = _play(pos, 0.0, dash[who], 0.8, 0.3)
    ghost = 0.10 * (dash[who] >= 0)  # the page it reads from
    hot = glow**3 * (0.35 + 0.65 * ear.crack)
    level = heard * s.hero_light
    rgb[who] += (c["red"] * (0.95 * glow + ghost)[:, None] + c["bone"] * (0.8 * hot)[:, None]) * level
