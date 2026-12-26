"""A rear-view mirror. The front of the frame is a windscreen: every note of the tune is a street lamp that
appears dead ahead in the middle of the top rail, splits, and rushes out past the corners and away down the
sides, over lane dashes the kick lays on the floor, all in cool dusk. One short strip in the middle of the back
top edge is the mirror. It plays the same lamps small and sepia, eight bars late, shrinking inwards as they recede.

In a breakdown the road slows and the mirror slowly widens. At the drop it bursts: the past swells out of the
strip and swallows the cube, so the frame runs backwards in sepia and only a short strip at the front still shows now.
Every eight bars the line between then and now moves: it swings round like a door, or closes in from both
sides. Later drops start with the frame torn down the middle, one half driving off, the other coming back.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "02. Random Movement - Somewhere Back There", "artist": "", "bpm": 172, "seconds": 368}
SWATCHES = {"dusk": "#2436d8", "lamp": "#59c8ff", "now": "#e6f6ff", "sepia": "#c8641a", "umber": "#6b2606", "cream": "#ffd08a"}
AGO = 32.0      # beats: how late the mirror is
BINS = 360


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # The road: 0 dead ahead, 1 at a front corner, 3 at the back, out along the top (or the floor)
    ahead, side = z > 1.0, np.abs(x) > 1.0
    road = np.where(ahead & (np.abs(x) < 1.3), np.abs(x) / 1.35, 1 + (1.35 - z) / 1.35)
    on = (ahead | side) & (np.abs(y) > 1.0)
    top, floor = np.flatnonzero(on & (y > 0)), np.flatnonzero(on & (y < 0))
    cell = lambda v, full: np.clip(v / full * BINS, 0, BINS - 1).astype(int)
    flat = np.abs(cube.xyz).argmin(axis=1)
    back = np.sqrt(x ** 2 + (y - 1.3) ** 2 + (z + 1.3) ** 2)
    return {
        "hero": Hero("voice", 280, 1000), "score": Score(), 
        "top": top, "top_at": cell(road[top], 3.0), "floor": floor, "floor_at": cell(road[floor], 3.0),
        "glass": np.flatnonzero((z < -1.0) & (y > 1.0)), "front_strip": np.flatnonzero(ahead & (y > 1.0)),
        "post": np.flatnonzero((np.abs(x) > 1.0) & (np.abs(z) > 1.0)),
        "deep": cell(1.35 - z, 2.7), "rail": side & (np.abs(y) > 1.0) & (np.abs(z) < 1.1),
        # where a sepia dash is along its own edge: inwards on the faces, backwards down the sides
        "run": np.where(flat == 0, np.abs(x), np.where(flat == 1, np.abs(y), z)).astype(np.float32),
        "back": back, "lamps": [], "dashes": [], "signs": [], "beat": 0.0, "road": 0.0, "wide": 0.42, "tape": 0.0, "blind": 9.0,
    }


EDGE = ((np.arange(BINS) + 0.5) / BINS).astype(np.float32)


def comets(marks, way=1):
    """Hard-headed dots with tails on a line from 0 to 1. Each mark is (place, size, tail, amount)."""
    if not marks:
        return np.zeros(BINS, np.float32)
    at, size, tail, amount = np.array(marks, np.float32).T[:, :, None]
    gap = (at - EDGE) * way
    lit = np.clip(np.minimum(1 - (gap - size) / tail, 1 + (gap + size * 0.5) * 60), 0, 1)
    return np.minimum((lit * np.sqrt(lit) * amount).sum(axis=0), 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["lamps"], st["dashes"], st["signs"], st["blind"] = [], [], [], 9.0
    x, y, z = f.cube.xyz.T
    st["beat"] += beats
    now = st["beat"]
    st["road"] += beats * (0.45 + 0.55 * s.drive)
    road = st["road"]
    alive = min(1.0, 4 * f.energy)
    st["blind"] += beats
    if h.note and st["blind"] > 0.4:
        st["blind"] = 0.0
        st["lamps"].append((now, road, h.pitch))
    if ear.beat and s.drive > 0.4:
        st["dashes"].append(road)
    if ear.snap and s.drive > 0.4 and (not st["signs"] or now - st["signs"][-1] > 0.8):
        st["signs"].append(now)
    st["lamps"] = [a for a in st["lamps"] if now - a[0] < AGO + 8]
    st["dashes"] = [a for a in st["dashes"] if road - a < 5]
    st["signs"] = [a for a in st["signs"] if now - a < 3]

    old = [now - a[0] - AGO for a in st["lamps"] if AGO < now - a[0] < AGO + 6]

    # --- how much of the frame belongs to the past ------------------------------------
    n = f.cube.n
    storm = s.storm > 0.6 and s.drops > 0
    since = s.since
    if s.drops == 0 or not storm:
        past, seam = np.zeros(n, np.float32), None
    else:
        act = (s.scene + (s.drops - 1)) % 4
        if s.scene == 0 and since < 6:
            line = st["back"] - (1.0 + 3.2 * (1 - np.exp(-since / 0.55)))     # bursts out of the mirror
            if s.drops % 2 == 0:
                line = np.maximum(line, x + 0.02)                             # only half gets away
        elif act == 0:
            line = z - 1.05 - 0.35 * ear.thump
        elif act == 1:
            line = x * np.cos(since * np.pi / 32) + z * np.sin(since * np.pi / 32) - 0.12 * ear.thump
        elif act == 2:
            line = 0.85 - 0.35 * np.cos(since * np.pi / 8) - np.abs(x) - 0.15 * ear.thump
        else:
            line = y * np.cos(since * np.pi / 16) + x * np.sin(since * np.pi / 16)
        past = (line < 0).astype(np.float32)
        seam = np.clip(1.4 - np.abs(line) / 0.07, 0, 1)
    here = 1 - past

    # --- now: dusk, lane dashes, signs ---------------------------------------------------
    top, floor, post = st["top"], st["floor"], st["post"]
    ink = np.zeros((n, 3), np.float32)
    sky = (0.16 + 0.12 * ear.voice) * np.clip(1 - 2.4 * EDGE, 0, 1)
    ink[top] += c["dusk"] * (sky[st["top_at"]] * alive)[:, None]
    lane = comets([(d, 0.02 + 0.05 * d, 0.03, 0.75 * np.exp(-0.4 * d))
                   for d in (0.16 * (road - born) ** 1.6 for born in st["dashes"]) if d < 1.15])
    ink[floor] += c["dusk"] * (1.25 * lane[st["floor_at"]])[:, None]
    for born in st["signs"]:
        a = now - born                                              # a sign goes by: front posts, then back
        lit = np.where(z[post] > 0, np.exp(-a / 0.5) * (a < 1.2), 0.5 * np.exp(-(a - 0.75) / 0.5) * (a > 0.75))
        ink[post] += c["dusk"] * (0.9 * lit * (np.abs(y[post] - 0.45) < 0.32))[:, None]
    rgb += ink * here[:, None]

    # --- then: the frame running backwards --------------------------------------------------
    if storm:
        st["tape"] += beats * 0.32
        film = ((st["run"] + st["tape"]) / 0.62 % 1.0) < 0.36 + 0.10 * ear.thump + 0.22 * np.exp(-since / 2.5)
        rgb += (c["umber"] * 0.45 + c["sepia"] * (0.30 + 0.25 * ear.rumble + 0.40 * max(ear.thump, np.exp(-since / 3)))) * (film * past)[:, None]
        gates = comets([(0.13 + 0.80 * (1 - np.exp(-a * 0.55)), 0.035, 0.14, np.exp(-a / 4)) for a in old])
        rgb += (c["sepia"] * 0.4 + c["cream"] * 0.6) * (gates[st["deep"]] * st["rail"] * past)[:, None]
        rgb += c["cream"] * (seam * (0.45 + 0.75 * np.exp(-since / 2) + 0.3 * ear.thump))[:, None]

    # --- the mirror itself: the same lamps, small, sepia and shrinking ------------------------
    aim = 0.42 + 0.75 * min(1.0, s.calm / 64) + (0.10 * ear.lift if s.drive < 0.5 else 0)
    st["wide"] += (aim - st["wide"]) * (1 - np.exp(-beats / 3))
    if not storm:
        glass, wide = st["glass"], st["wide"]
        where = np.abs(x[glass]) / wide
        small = comets([(0.88 * np.exp(-a * 0.5), 0.05, 0.12, 1.2 * np.exp(-a / 3)) for a in old], -1)
        inside = where < 1
        shown = small[np.clip(where * BINS, 0, BINS - 1).astype(int)]
        rim = np.clip(1.5 - np.abs(where - 1) * wide / 0.035, 0, 1)
        rgb[glass] += (c["umber"] * (0.95 * inside * alive)[:, None] + c["cream"] * (shown * inside)[:, None]
                       + c["sepia"] * (0.8 * rim * alive)[:, None])
    rgb *= s.light

    # --- the tune: street lamps coming at you ---------------------------------------------------
    rgb[top] *= 1 - 0.6 * h.shine
    ahead = [(0.02 + 0.55 * (road - was) ** 1.6) / 3 for _, was, _ in st["lamps"][-14:]]
    ahead = [d for d in ahead if d < 1.1]
    beam = comets([(d, 0.018 + 0.05 * d, 0.05 + 0.35 * d, 1.0 - 0.45 * d) for d in ahead])
    hot = comets([(d, 0.016 + 0.05 * d, 0.012, 1.0) for d in ahead])
    if h.on:                                                        # the note still sounding glows dead ahead
        hot += 0.9 * h.level * (EDGE < 0.05 + 0.06 * h.pitch)
    beam, hot = np.minimum(beam, 1)[st["top_at"]], np.minimum(hot, 1)[st["top_at"]]
    if storm:                                                       # now is only a strip at the front
        near = (z[top] > 1.0) | (past[top] < 0.5)
        beam, hot = beam * near, hot * near
    glow = s.hero_light * min(1.0, 6 * f.energy)
    under = 1 - np.maximum(beam, hot) * glow
    rgb[top] *= under[:, None]
    rgb[top] += (c["lamp"] * (0.85 * beam * glow)[:, None] + c["now"] * (1.1 * hot * glow)[:, None])
    np.clip(rgb, 0, 1, out=rgb)
