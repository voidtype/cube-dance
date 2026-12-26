"""Brute force on a login. Tiny acid-green blocks riffle down the four posts too quickly to read, and
one at a time a row stops and freezes solid white, until a single gap is left still spinning. Each
note of the lead types one star of the password along the roof. Before the drop everything goes dark
but that last gap. Then it bites: the front of the cube splits down the middle, two white door edges
slide apart to the posts, and behind them stand violet towers of stacked data that jump to new
heights, with green packets streaming out of the back towards the crowd. Later the towers take
turns round the cube, or a white scan line steps down through violet code. The second drop cracks
all four sides at once, and the doors slam and open again every four bars.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hackers", "artist": "Metrik", "bpm": 174.0, "seconds": 253}
SWATCHES = {"acid": "#a8ff00", "violet": "#6a14ff", "lilac": "#c79bff", "white": "#f4fff0"}
ROWS, STARS, LAST = 14, 16, 8
ORDER = [0, 13, 5, 10, 2, 12, 7, 3, 11, 1, 6, 9, 4]  # the row that cracks next. Row 8 is the last gap.


def setup(cube):
    g = Place(cube)
    rng = cube.rng
    post = np.flatnonzero((np.abs(g.x) > 0.72) & (np.abs(g.z) > 0.72))
    up = np.clip((g.y[post] + 1) / 2, 0, 0.9999) * ROWS
    rail = np.flatnonzero((np.abs(g.y) > 0.72) & ~((np.abs(g.x) > 0.72) & (np.abs(g.z) > 0.72)))
    ends = rail[np.abs(g.z[rail]) > 0.72]    # along the front and the back
    sides = rail[np.abs(g.x[rail]) > 0.72]   # from back to front
    roof = np.flatnonzero((g.y > 0.72) & ~cube.posts)
    x, z = g.x[roof], g.z[roof]
    m = np.maximum(np.maximum(np.abs(x), np.abs(z)), 1e-6)
    x, z = x / m, z / m
    # once round the roof, starting at the left end of the front
    lap = np.where(z >= np.abs(x), (x + 1) / 8, np.where(x >= np.abs(z), 0.25 + (1 - z) / 8,
                   np.where(-z >= np.abs(x), 0.5 + (1 - x) / 8, 0.75 + (z + 1) / 8))) % 1.0
    slot = lap * STARS
    mid = np.abs(slot % 1.0 - 0.5) < 0.24
    return {"hero": Hero("lead", 400, 1300), "score": Score(), "at": g, "rng": rng,
            "post": post, "row": up.astype(int), "tile": (up % 1.0 < 0.72), "lane": g.run[post] % 61,
            "which": (g.x[post] > 0) * 2 + (g.z[post] > 0), "code": rng.random((97, 61)) > 0.62,
            "ends": ends, "sides": sides, "roof": roof[mid], "slot": slot[mid].astype(int),
            "typed": np.full(STARS, 99.0), "count": 0, "scroll": 0.0, "locks": 0, "locked": np.full(ROWS, 99.0),
            "full": 0.0, "beat": 0, "high": np.full(4, 5.0), "goal": np.full(4, 5.0), "flow": 0.0, "gate": 9.0}


def render(f, rgb):
    s, c, g = f.state, f.colour, f.state["at"]
    h, score = s["hero"], s["score"]
    if f.discontinuity:
        s["locks"], s["count"] = 0, 0
        s["typed"][:] = 99.0
    q = score.follow(f, h)
    ear, beats = q.ear, f.dt / q.span
    alive = min(1.0, 3 * f.energy)
    storm = q.storm if q.drops else 0.0
    spun = storm > 0.5
    second = q.drops > 0 and q.drops % 2 == 0
    scene = q.scene % 4 if spun else 0
    way = -1 if f.reverse else 1
    white, acid, violet = c["white"], c["acid"], c["violet"]

    # --- cracking the rows ---------------------------------------------------------------
    if q.drop:
        s["locks"], s["full"], s["beat"], s["gate"] = 0, 0.0, 0, 0.0
        s["typed"][:] = 99.0
    s["scroll"] += beats * 7 * way
    s["locked"] += beats
    s["gate"] += beats
    if ear.beat:
        s["beat"] += 1
    if not spun:
        if q.togo < 40:  # the deck says how long is left, so the last row goes just in time
            target = int(np.clip(13 - (q.togo - 9) / 2.4, s["locks"], 13))
        else:
            target = s["locks"] + (ear.beat and s["beat"] % 4 == 0)
        if s["locks"] < 13 and target > s["locks"]:
            s["locked"][ORDER[s["locks"]]] = 0.0
            s["locks"] += 1
        if s["locks"] >= 13:
            s["full"] += beats
            if s["full"] > 12 and q.togo > 40:  # wrong password. Start again.
                s["locks"], s["full"] = 0, 0.0
    done = np.zeros(ROWS, bool)
    done[ORDER[:s["locks"]]] = True

    post, row, tile, which = s["post"], s["row"], s["tile"], s["which"]
    code = s["code"][(row + int(s["scroll"])) % 97, s["lane"]] & tile
    if not spun:
        fresh = 0.30 + 0.70 * np.exp(-s["locked"] / 1.2)
        solid = np.where(done, fresh, 0.0)[row]
        spin = code & ~done[row]
        level = 0.55 + 0.30 * ear.thump * q.drive
        rgb[post] += acid * (spin * level * alive * (1 - storm))[:, None]
        rgb[post] += white * (tile * solid * alive * (1 - storm))[:, None]
        # the last gap outlives the fade
        gap = (row == LAST) & code
        keep = (q.hero_light - q.light) * (s["locks"] >= 13)
    else:
        gap, keep = None, 0.0

    # --- behind the doors ------------------------------------------------------------------
    if spun:
        if ear.beat and (s["beat"] % 2 == 0 or q.since < 1):
            n = s["beat"] // 2
            if scene == 1:  # the tall one goes round the cube
                s["goal"][:] = 3
                s["goal"][[1, 3, 2, 0][n % 4]] = ROWS
                s["goal"][[2, 0, 1, 3][n % 4]] = 7
            elif scene == 3:  # pairs swap
                s["goal"][:] = np.where((np.arange(4) + np.arange(4) // 2 + n) % 2, 12, 4)
            else:
                s["goal"] = s["rng"].integers(3, ROWS + 1, 4).astype(float)
        s["high"] += (s["goal"] - s["high"]) * (1 - np.exp(-beats / 0.18))
        if scene == 2:  # violet code with a scan line stepping down through it
            line = ROWS - 1 - s["beat"] % ROWS
            rgb[post] += violet * (code * (row != line) * 0.9 * storm)[:, None]
            rgb[post] += white * ((row == line) * tile * storm)[:, None]
        else:
            tall = np.round(s["high"])[which]
            body = tile * (row < tall - 1) * (0.42 + 0.30 * ear.thump + 0.12 * (row % 3 == 0))
            rgb[post] += violet * (body * storm)[:, None]
            rgb[post] += c["lilac"] * (tile * (row == tall - 1) * 0.95 * storm)[:, None]
        # packets come out of the back towards the crowd
        s["flow"] += beats * way * (0.75 if scene != 3 else 1.1)
        i = s["sides"]
        lane = (g.y[i] > 0) + 2 * (g.x[i] > 0)
        gone = (g.z[i] * 0.5 + 0.5 - s["flow"] * 0.5 + np.array([0, 0.5, 0.25, 0.75])[lane]) % 1.0
        packet = (gone < 0.10) | (gone > 0.14) & (gone < 0.17) | (gone > 0.21) & (gone < 0.23)
        rgb[i] += acid * (packet * 0.85 * storm)[:, None]

    # The doors: two white edges sliding apart, dragging what's left of the wall with them
    if spun or s["gate"] < 3:
        if second and s["gate"] > 16 and ear.beat and s["beat"] % 16 == 0 and spun:
            s["gate"] = 0.0
        apart = 1 - (1 - min(1.0, s["gate"] / 2.5)) ** 2
        if s["gate"] < 5:
            fade = np.clip((5 - s["gate"]) / 2, 0, 1)
            for i, along, only in ((s["ends"], g.x, not second), (s["sides"], g.z, None)):
                if only is None and not second:
                    continue
                if only:
                    i = i[g.z[i] > 0]
                off = np.abs(along[i]) - 0.76 * apart
                rgb[i] *= ((off > 0) * 0.0 + (off <= 0))[:, None]
                rgb[i] += white * ((np.abs(off) < 0.055) * 1.2 * fade)[:, None]
                rgb[i] += violet * ((off >= 0.055) * 0.55 * fade)[:, None]

    rgb *= (1 - 0.35 * h.shine * (1 - 0.5 * storm)) * q.light
    if keep > 0.01:
        rgb[post] += acid * (gap * keep * alive)[:, None]

    # --- the password ------------------------------------------------------------------------
    if h.note:
        if s["count"] >= STARS:
            s["count"] = 0
            if not spun:
                s["typed"][:] = 99.0
        s["typed"][s["count"]] = 0.0
        s["count"] += 1
    s["typed"] += beats
    hot = np.exp(-s["typed"] / 0.5)
    stay = np.where(s["typed"] < 98, 0.0 if spun else 0.38, 0.0) * np.exp(-s["typed"] / 24)
    who, slot = s["roof"], s["slot"]
    rgb[who] *= (1 - 0.9 * hot[slot])[:, None]
    rgb[who] += (white * (1.15 * hot[slot])[:, None] + acid * stay[slot][:, None]) * (alive * q.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
