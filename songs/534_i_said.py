"""A typewriter. An ivory dot hammers along the top front edge a letter at a time, and each letter stays there
in ink. At the end of the line a brass bell rings in the corner, the carriage slams back, and the page moves
down the posts by one more line of type. On the drop every key is hit together: a fan of mint type bars jams
at one point on each kick, and a red ribbon jumps up to strike all four top edges on each snare. Later the text
runs round every edge, the ribbon spools from reel to reel, and the carriage itself is thrown from side to side.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I Said - Michael Woods Remix", "artist": "deadmau5/Chris Lake/Michael Woods", "bpm": 127.74, "seconds": 425}
SWATCHES = {"ivory": "#fff1cf", "brass": "#ffa412", "ribbon": "#ff0c24", "key": "#12e0a4", "ink": "#2438ff"}
KNOBS = {"type": Knob(1.0, 0.3, 1.5), "jam": Knob(1.0, 0.4, 1.6)}
PADS = {"bell": Pad("fire", "brass"), "return": Pad("fire", "ivory"), "ribbon": Pad("fire", "ribbon")}
COLS = 16       # letters in a line
ROW = 0.235     # height of a line of type on the posts


def setup(cube):
    at = Place(cube)
    front = at.z > 0.7
    ring = (np.arctan2(at.x, at.z) / (2 * np.pi)) % 1.0        # 0 in the middle of the front
    corner = np.array([1.3, 1.3, 1.3], np.float32)
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": at,
            "line": np.flatnonzero(front & (at.y > 0.74)), "keys": np.flatnonzero(front & (at.y < -0.74)),
            "roof": np.flatnonzero(at.y > 0.74), "posts": np.flatnonzero(np.abs(at.y) < 0.76),
            "fan": np.arctan2(at.x, at.y + 1.25).astype(np.float32), "ring": ring.astype(np.float32),
            "bell_gap": np.linalg.norm(cube.xyz - corner, axis=1).astype(np.float32),
            "bell_gap2": np.linalg.norm(cube.xyz - corner * (-1, 1, 1), axis=1).astype(np.float32),
            "ink": cube.rng.random((512, 4)) < 0.68,           # which quarters of each letter have ink
            "strip": at.run % 5, "front": front,
            "col": 0, "rows": 0, "since": 9.0, "slam": 9.0, "bell": 9.0, "side": 0, "ribbon": 9.0, "hit": 9.0,
            "press": 0, "reel": 0.0, "throw": 9.0, "from": -0.55, "to": 0.55}


def letters(st, cells, idx, line):
    """Ink where there's a letter: `cells` counts letters along an edge, with a gap after each."""
    n = np.floor(cells).astype(int)
    part = cells - n
    quarter = np.minimum((part * 5).astype(int), 3)
    return st["ink"][(n * 7 + line * 31 + st["strip"][idx] * 3) % 512, quarter] & (part < 0.8)


def render(f, rgb):
    st, c, k, at = f.state, f.colour, f.knob, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    alive = min(1.0, 5 * f.energy)
    for name in ("since", "slam", "bell", "ribbon", "hit", "throw"):
        st[name] += step
    if f.discontinuity:
        st["col"] = st["rows"] = 0
    busy = s.drive > 0.5
    storm = s.storm > 0.4 and s.drops > 0
    scene = s.scene % 4 if storm else -1
    warm = not storm and busy and s.drops > 0    # between the drops, with the drums going
    x, y, z = at.x, at.y, at.z

    # --- Typing: the riff strikes the letters, and the kick and snare are keys too
    if s.drop:                                   # a clean sheet
        st["rows"], st["col"], st["bell"], st["ribbon"] = 0, 0, 0.0, 0.0
    if (h.note or ear.beat or ear.snap) and st["since"] > 0.24 and st["slam"] > 0.7 and f.energy > 0.02:
        st["since"] = 0.0
        st["press"] = (st["press"] * 5 + 3) % 11
        st["col"] += 1
    if ear.kick:
        st["hit"] = 0.0
    if (ear.snap and busy and st["ribbon"] > 0.8) or f.pad["ribbon"].pressed:
        st["ribbon"] = 0.0
    if st["col"] >= COLS or f.pad["return"].pressed:
        st["bell"], st["slam"], st["col"], st["side"] = 0.0, 0.0, 0, 0
        st["rows"] += 1
    if f.pad["bell"].pressed:
        st["bell"] = 0.0
    hit, struck = float(np.exp(-st["hit"] / 0.35)), float(np.exp(-st["since"] / 0.3))
    here = -0.94 + 1.88 * (st["col"] - 0.5) / COLS   # where the type bar strikes

    # --- The page: finished lines hang down the posts, one notch lower after each return
    posts = st["posts"]
    notch = min(1.0, st["slam"] / 0.25)
    down = (0.98 - y[posts]) / ROW + 1 - notch
    row = np.floor(down).astype(int)
    count = min(st["rows"], 8) if not storm else 8
    seen = (row < count) & (row >= 0) & (down - row > 0.36) if storm or st["rows"] else np.zeros(len(posts), bool)
    if not storm and not warm:
        seen &= st["front"][posts]
    if scene in (-1, 0, 1):
        fresh = np.exp(-0.25 * np.maximum(row, 0)) * (0.5 if not storm else 0.35 if scene else 0.22)
        if scene == 1:                           # all of it is being typed at once, a line lighting on each beat
            fresh = np.where((row - ear.beats) % 4 == 0, 0.9, 0.25)
        rgb[posts] += c["ivory"] * (seen * fresh * alive)[:, None]

    # --- The kick is a key going down, on the keyboard along the floor
    keys = st["keys"]
    which = np.floor((x[keys] + 1) * 5.5).astype(int)
    pressed = (which == st["press"]) * struck + ((which + ear.beats) % 2 == 0) * hit * busy
    gap = ((x[keys] + 1) * 5.5) % 1 < 0.72
    rgb[keys] += c["key"] * (gap * np.clip(0.13 + pressed, 0, 1) * alive)[:, None]

    if scene in (0, 1) or warm:
        # --- Jammed: seven type bars that all want the same spot
        aim = float(np.arctan2(here if scene == 0 else 0.0, 2.2))
        spread = (0.34 - 0.24 * hit) * k["jam"]
        bar = (st["fan"] - aim) / spread
        near = np.round(bar)
        lit = (np.abs(bar - near) < 0.24) & (np.abs(near) <= 3) & (y > -0.95)
        if scene != 0:
            lit &= (near.astype(int) + ear.beats) % 2 == 0
        level = (0.34 + 0.66 * hit) * (1 if scene == 0 else 0.7)
        bars = np.flatnonzero(lit)
        rgb[bars] = c["key"] * level
    elif scene == 2:
        # --- The ribbon spools from reel to reel right round the frame, kicked along by the bass
        st["reel"] += step * (0.10 + 0.5 * hit)
        tape = (st["ring"] * 4 + 0.35 * y - st["reel"]) % 1.0
        wound = np.flatnonzero(tape < 0.40)
        rgb[wound] = c["ribbon"] * (0.45 + 0.55 * hit)
        typed = wound[(tape[wound] > 0.13) & (tape[wound] < 0.27)]
        rgb[typed] = c["ivory"] * (0.5 + 0.5 * h.level)
    elif scene == 3:
        # --- The carriage is thrown from side to side with the whole page in it
        if ear.beat and ear.beats % 2 == 0:
            st["from"], st["to"], st["throw"] = st["to"], -np.sign(st["to"]) * 0.6, 0.0
        go = min(1.0, st["throw"] / 0.45) ** 2
        mid = st["from"] + (st["to"] - st["from"]) * go
        off = np.abs(x - mid)
        sheet = np.flatnonzero(off < 0.44)
        lines = ((y[sheet] + z[sheet]) * 3.2 + st["rows"]) % 1.0 < 0.45
        rgb[sheet] = c["ivory"] * (lines * (0.45 + 0.45 * hit))[:, None]
        rgb[np.flatnonzero(np.abs(off - 0.44) < 0.05)] = c["key"]
        if go >= 1 and st["throw"] - step < 0.45:
            st["bell"], st["side"] = 0.0, int(mid < 0)

    # --- The snare: the red ribbon jumps up and strikes all four top edges
    r = st["ribbon"]
    if r < 1.6 and scene != 2:
        lift = min(1.0, r / 0.12) * np.clip(1.5 - r, 0, 1) ** 0.6
        level = 0.95 * np.clip(1.6 - r, 0, 1)
        if storm:
            band = np.flatnonzero(np.abs(y - (-0.2 + 1.1 * lift)) < 0.17)
            rgb[band] = c["ribbon"] * level
        else:                                    # only a dab of red under the letter, until the drop
            roof = st["line"]
            rgb[roof] += c["ribbon"] * ((np.abs(x[roof] - here) < 0.26) * level)[:, None]

    # --- The bell, in brass
    b = st["bell"]
    if b < 2.5:
        gap = st["bell_gap2" if st["side"] else "bell_gap"]
        ring = np.flatnonzero((np.abs(gap - 0.25 - 0.95 * b) < 0.10) | ((gap < 0.42) & (b < 1.2)))
        rgb[ring] = np.maximum(rgb[ring], c["brass"] * (1 - b / 2.5) ** 0.7 * alive)
    rgb *= s.light

    # --- The line being typed, always on top
    line, light = st["line"], max(s.light, s.hero_light) * alive * k["type"]
    lx = x[line]
    cells = (lx + 0.94) / 1.88 * COLS
    if st["slam"] < 0.7:                         # the carriage goes back, and takes the line with it
        gone = (st["slam"] / 0.5) ** 2 * COLS
        done = (cells + gone < COLS) & (cells >= -1)
        word = letters(st, np.clip(cells + gone, 0, COLS), line, st["rows"] - 1)
        edge = np.abs(cells - (COLS - gone)) < 0.8
    else:
        done = (cells < st["col"]) & (cells >= 0)
        word = letters(st, np.clip(cells, 0, COLS), line, st["rows"])
        edge = np.zeros(len(line), bool)
    rgb[line] *= 0.35
    rgb[line] += c["ivory"] * (done * word * 0.62 * light)[:, None]
    dot = (np.abs(lx - here) < 0.075 + 0.05 * struck) & (st["slam"] >= 0.7) & (st["col"] > 0) | edge
    rgb[line[dot]] = c["ivory"] * ((0.6 + 0.4 * max(struck, h.level)) * light)
    np.clip(rgb, 0, 1, out=rgb)
