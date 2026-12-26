"""A deluge caught in a paper cup.

It begins with single slate-blue drops falling down black posts. Then a cup folds itself around them: a thin cream
rim round the top, and a cream seam down each post that slopes from the outside bar at the rim to the
inside bar at the base. Every sung syllable is one big pale drop, it splashes, and the water in the cup
climbs. The chorus splits the cup down a front corner: the torn rim flashes white-gold and inside one beat warm
lamp light has poured down the seam and right across the front floor, one bright gulp for each word. The
next chorus splits the other front corner, and from the third both go at once. The last two tear the back
as well, until there's no cup left. In between the paper closes, every drop of gold drains out, and it fills
again in cream and blue.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Don't Dream It's Over", "artist": "Crowded House", "bpm": 163.16, "seconds": 239}
SWATCHES = {"paper": "#f3e2bd", "slate": "#2c5f96", "drop": "#9fd4ff", "lamp": "#ff9a1c", "wick": "#ffe2a0"}

CORNERS = (7, 3, 6, 2)  # top corners in the order the cup gives way: near, left, right, far
SPLITS = ((0,), (1,), (0, 1), (0, 1), (0, 1, 2), (0, 1, 2, 3))


def setup(cube):
    x, y, z = cube.xyz.T
    g = Place(cube)
    up = cube.xyz01[:, 1]
    column = (np.abs(x) > 0.96) & (np.abs(z) > 0.96)  # the posts with their corner pieces
    posts = []
    for k in CORNERS:
        sx, sz = np.sign(cube.corner_xyz[k][[0, 2]])
        pix = np.flatnonzero(column & (x * sx > 0) & (z * sz > 0))
        ox, oz = np.abs(x[pix]) > 1.17, np.abs(z[pix]) > 1.17
        depth = ox.astype(int) + oz  # 2 the outside bar, 0 the inside one
        h = up[pix]
        seam = np.where(h > 0.64, depth == 2, np.where(h > 0.32, ox & ~oz, depth == 0))
        fold = (np.abs(h - 0.64) < 0.015) | (np.abs(h - 0.32) < 0.015)
        posts.append({"pix": pix, "h": h.astype(np.float32), "seam": (seam | fold) & (h > 0.05) & (h < 0.97),
                      "wet": ((depth == 0) | ~ox & oz) & ~seam, "lane": (ox * 2 + oz).astype(np.float32)})
    side = np.maximum(np.abs(x), np.abs(z))
    rim = np.flatnonzero((y > 1.27) & (side > 1.315))
    base = np.flatnonzero((y < -1.2) & (side < 1.1) & ~column)
    floor = np.flatnonzero((y < -0.94) & ~g.post)

    def away(pix):  # how many edges from each corner, going round the square
        out = []
        for k in CORNERS:
            sx, sz = np.sign(cube.corner_xyz[k][[0, 2]])
            out.append(((1.3 - x[pix] * sx) + (1.3 - z[pix] * sz)) / 2.6)
        return np.clip(np.array(out, np.float32), 0, 2)

    return {
        "hero": Hero("voice", 280, 1100), "score": Score(fade=False), "posts": posts,
        "rim": rim, "rim_away": away(rim), "base": base, "floor": floor, "floor_away": away(floor),
        "floor_front": np.where(z[floor] > 0.9, 1.0, 0.45).astype(np.float32), "bar": (side[floor] > 1.17).astype(np.float32),
        "drops": [], "splash": np.full(4, 9.0), "gulps": [], "turn": 0, "level": 0.08, "form": 0.0, "slosh": 0.0,
        "open": 0.0, "which": 0, "chorus": False, "pour": 0.0, "flow": 0.0,
    }


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["drops"].clear(), m["gulps"].clear(), m["splash"].fill(9.0)
    alive = min(1.0, 4 * f.energy)
    dim = 0.25 + 0.75 * alive
    if s.togo < 2.5:  # the drops hold off, a breath before it gives
        dim *= 0.3

    # --- is the cup holding? --------------------------------------------------------------
    song = f.track.phrase if f.track else None
    holding = song.kind != "chorus" if song else s.storm < (0.42 if m["chorus"] else 0.62)
    holding = holding and not s.drop and not (m["chorus"] and m["pour"] < 4)
    if s.drop or not holding and not m["chorus"]:
        if not m["chorus"] or s.drop and m["open"] > 0.5:
            m["which"] = (m["which"] + 1) if m["pour"] > 0 or m["open"] > 0 else m["which"]
        m["chorus"], m["pour"], m["open"] = True, 0.0, 0.0
        m["gulps"].clear()
    elif holding:
        m["chorus"] = False
    split = SPLITS[min(m["which"], len(SPLITS) - 1)]
    if m["chorus"]:
        m["pour"] += beats
        m["open"] += (1.0 - m["open"]) * (1 - np.exp(-beats / 0.08))
        m["level"] += (0.10 - m["level"]) * (1 - np.exp(-beats / 5))
        m["form"] = 1.0
    else:
        m["open"] = max(0.0, m["open"] - beats / 3) if m["open"] < 0.999 else 0.998
        m["level"] = min(0.58, m["level"] + beats * alive / 200)
        m["form"] = min(1.0, m["form"] + beats * alive / 40)
    open_ = m["open"]
    running = open_ * (1.0 if m["chorus"] else open_)
    m["flow"] += beats * 0.55
    m["slosh"] += beats / 5

    # --- drops -----------------------------------------------------------------------------
    if not m["chorus"] and alive > 0.1:
        if h.note and h.since < 0.01 and (not m["drops"] or m["drops"][-1][1] > 0.35):
            m["drops"].append([(0, 2, 1, 3)[m["turn"] % 4], 0.0, 1.0])
            m["turn"] += 1
        elif ear.snap and len(m["drops"]) < 6:  # the drums only spit
            m["drops"].append([(3, 1, 0, 2)[m["turn"] % 4], 0.0, 0.4])
    m["splash"] += beats
    kept = []
    for d in m["drops"]:
        d[1] += beats
        fall = 1.0 - 0.16 * d[1] ** 2
        if fall > m["level"]:
            kept.append(d)
        elif d[2] > 0.5:
            m["splash"][d[0]] = 0.0
            m["level"] = min(0.58, m["level"] + 0.010)
    m["drops"] = kept
    if m["chorus"] and h.note and (not m["gulps"] or m["gulps"][-1] > 0.22):
        m["gulps"].append(0.0)
    m["gulps"] = [v + beats * (0.30 + 0.25 * min(v, 1.0)) for v in m["gulps"] if v < 2.6]

    # --- each post: water, seam, then what falls ------------------------------------------------
    for k, p in enumerate(m["posts"]):
        pix, y = p["pix"], p["h"]
        torn = k in split and open_ > 0.02
        top = m["level"] + 0.035 * np.sin(2 * np.pi * (m["slosh"] + k / 4 + 0.09 * p["lane"]))
        under = top - y
        band = 0.55 + 0.45 * (((y * 3.0 + p["lane"] * 0.27 + m["slosh"] * 0.5) % 1) < 0.6)
        water = (under > 0) * p["wet"] * band * 0.52
        line = np.abs(under) < 0.017 + 0.02 * np.exp(-m["splash"][k] / 0.8)
        cold = 1 - running if torn else 1 - 0.75 * running
        rgb[pix] += c["slate"] * (water * cold * dim)[:, None]
        rgb[pix] += c["drop"] * (line * (0.55 + 0.45 * np.exp(-m["splash"][k])) * cold * dim)[:, None]
        drawn = np.clip(m["form"] * 5 - 1 - (k * 0.6), 0, 1)  # seams fold down one after another
        paper = p["seam"] * (y > 1 - drawn) * (0.29 - 0.23 * running)
        if torn:
            paper = paper * (1 - open_)
        rgb[pix] = np.maximum(rgb[pix], c["paper"] * (paper * dim)[:, None])
        # splash: a crown of two droplets thrown up off the surface
        age = m["splash"][k]
        if age < 1.6:
            hop = m["level"] + 0.40 * age - 0.25 * age * age
            on = (np.abs(y - hop) < 0.022) & ((p["lane"] == 1) | (p["lane"] == 2))
            rgb[pix[on]] = c["drop"] * (1 - age / 1.6)
        for post, age, big in m["drops"]:
            if post != k:
                continue
            tail = y - (1.0 - 0.16 * age**2)
            long_ = (0.05 + 0.05 * age) * (0.6 + 0.4 * big)
            on = (tail > -0.03) & (tail < long_)
            if big < 0.5:
                on &= p["lane"] == 0
            glow = (0.35 + 0.65 * big) * np.clip(1.15 - np.maximum(tail, 0) / long_, 0, 1)
            rgb[pix[on]] = c["drop"] * (glow[on] * dim)[:, None]
        if torn:  # lamp light coming down the torn corner in ropes, one to each bar
            way = 1 - y
            out = way < 0.15 + m["pour"] * 2.0
            rope = 0.5 + 0.5 * np.sin(2 * np.pi * (way * 2.2 - m["flow"] * 1.6 + p["lane"] * 0.31))
            gold = out * running * (0.68 + 0.32 * rope) * (0.85 + 0.15 * h.shine)
            rgb[pix] = np.maximum(rgb[pix], c["lamp"] * gold[:, None])
            for v in m["gulps"]:
                on = np.abs(way - v) < 0.075
                rgb[pix[on]] = c["wick"] * running

    # --- the rim peels back from the gap, the base holds -----------------------------------------
    near = m["rim_away"][list(split)].min(axis=0)
    drawn = m["rim_away"][0] < m["form"] * 2.6  # the rim is folded first, round from the near corner
    rim = drawn * (near > 0.62 * open_) * (0.35 + 0.29 * running)
    curl = open_ * ((near > 0.62 * open_) & (near < 0.62 * open_ + 0.05))
    rgb[m["rim"]] += c["paper"] * (np.maximum(rim, curl) * dim)[:, None]
    if running > 0.02:  # the torn edge: a white-gold flash, then the lamp showing through
        torn = near < 0.62 * open_
        flash = float(np.exp(-m["pour"] / 0.9)) if m["chorus"] else 0.0
        rgb[m["rim"]] += (c["lamp"] * 0.75 + c["wick"] * (0.9 * flash)) * (torn * running)[:, None]
    rgb[m["base"]] += c["paper"] * ((m["form"] > 0.9) * 0.22 * (1 - 0.8 * running) * dim)

    # --- and it runs away over the floor -------------------------------------------------------------
    if running > 0.02:
        dist = m["floor_away"][list(split)].min(axis=0)
        reach = np.clip((m["pour"] - 0.35) * 2.0, 0, 1.35)
        ripple = (dist * 3.2 - m["flow"] * 1.3 + 0.35 * m["bar"]) % 1
        gold = (dist < reach) * running * (0.42 + 0.55 * (ripple < 0.45)) * (1 - 0.2 * dist) * m["floor_front"]
        lip = (np.abs(dist - reach) < 0.035) * m["floor_front"]
        fl = m["floor"]
        rgb[fl] = np.maximum(rgb[fl], c["lamp"] * np.maximum(gold, lip * 0.9 * running)[:, None])
        for v in m["gulps"]:
            if v > 0.95:
                on = (np.abs(dist - (v - 1)) < 0.06) & (dist < reach)
                rgb[fl[on]] = c["wick"] * running * (1 - 0.35 * (v - 1))
    rgb *= s.light
