"""A riveting gang joins two halves of a ship. The cube is split corner to corner: two opposite posts are the seam, the
other two are the bows of a dark sea-green hull. Every sung syllable tosses a cherry-red rivet, up a bow, over the
rail and down on to the seam, where the next snare hammers it flat and it cools to rose gold. In the breakdown the
unfinished ship floats on a tilting waterline. At the drop the halves are dragged apart with all their weight: the
metal stretches from the seam along the rails, red at the ends, and is hauled back in, again and again, and holds.
The second drop pulls along the other diagonal."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Love so True", "artist": "Break", "bpm": 174, "seconds": 273}
SWATCHES = {"cherry": "#ff0626", "rose": "#ff8f78", "hot": "#ffd9c4", "hull": "#04606a", "sea": "#0a3cff"}
ROWS = 8


def setup(cube):
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p.T
    at, seams = Place(cube), []
    for sign in (1, -1):  # the seam through x = z, then the one through x = -z
        away = np.abs(x - sign * z) / 2  # 0 on the seam, 1 at the bows
        posts = np.flatnonzero((at.post | at.corner) & (x * z * sign > 0))
        row = np.clip(((y[posts] + 1.04) / 2.08 * ROWS).astype(int), 0, ROWS - 1)
        middle = -1.04 + 2.08 * (row + 0.5) / ROWS
        seams.append({"away": away, "posts": posts, "slot": row * 2 + (x[posts] > 0), "off": np.abs(y[posts] - middle),
                      "sign": sign})
    strake = ((y + 1.1) / 0.36 % 1.0 < 0.6) & (np.abs(y) < 0.86) | (np.abs(y) >= 0.86)
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "at": at, "ends": np.abs(y) > 0.8, "y": y, "x": x, "z": z,
            "seams": seams, "strake": strake, "heat": np.zeros(2 * ROWS), "flat": np.zeros(2 * ROWS),
            "there": np.zeros(2 * ROWS), "air": [], "next": 0, "gap": 9.0, "pull": 0.0, "speed": 0.0, "blow": 0.0,
            "float": 0.0, "bob": 0.0, "side": 0}


def path(sign, slot, bow):
    """The corners a rivet goes by: foot of the bow, its top, the top of the seam, the slot."""
    sx = 1.0 if slot % 2 else -1.0
    end = np.array([sx, 1.0, sx * sign])
    start = np.array([bow, 1.0, -bow * sign])
    low = -1.04 + 2.08 * (slot // 2 + 0.5) / ROWS
    return np.array([start * (1, -1, 1), start, end, (end[0], low, end[2])], np.float32)


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, y = s.ear, m["y"]
    beats = min(f.dt / s.span, 0.4)
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))
    if f.discontinuity:
        m.update(air=[], next=0, pull=0.0, speed=0.0, blow=0.0, float=0.0, gap=9.0)
        m["heat"][:], m["flat"][:], m["there"][:] = 0, 0, 0
    alive = min(1.0, 4 * f.energy)
    storm = 1.0 if s.since < 20 else float(np.clip(2.5 * s.storm - 0.6, 0, 1)) if s.drops else 0.0
    m["float"] = ease(m["float"], float(s.calm > 4 and s.since > 8), 2.0)
    kind = s.scene % 4
    side = max(s.drops - 1, 0) % 2
    if kind == 3 and storm > 0.5:  # the strain changes corners every two bars
        side = (side + (ear.beats // 8) % 2) % 2
    if side != m["side"]:
        m["side"], m["air"] = side, []
    seam = m["seams"][side]
    away = seam["away"]

    # --- throw, catch, hammer ----------------------------------------------------
    m["gap"] += beats
    m["heat"] *= np.exp(-beats / 9.0)
    m["blow"] *= np.exp(-beats / 0.4)
    if s.drop:
        m["there"][:], m["flat"][:], m["heat"][:] = 1, 1, 1  # every rivet takes the load
        m["air"], m["pull"], m["speed"], m["blow"] = [], 0.70, 2.6, 1.0
    busy = kind == 1 and storm > 0.5
    call = h.note and m["gap"] > 0.9 or ear.beat and m["gap"] > (0.9 if busy else 6.0)
    if call and s.since > 6 and len(m["air"]) < 4 and alive > 0.2:
        slot = m["next"] % (2 * ROWS)
        if slot == 0:
            m["there"][:] = 0  # a new seam
        m["air"].append([0.0, slot, path(seam["sign"], slot, 1.0 if m["next"] // 2 % 2 else -1.0)])
        m["next"] += 1
        m["gap"] = 0.0
    trip = 3.0 if m["float"] > 0.5 else 2.0
    for one in m["air"]:
        one[0] += beats / trip
        if one[0] >= 1:
            m["there"][one[1]], m["flat"][one[1]], m["heat"][one[1]] = 1, 0, 1
    m["air"] = [v for v in m["air"] if v[0] < 1]
    if ear.snap or ear.beat:
        struck = (m["there"] > 0) & (m["flat"] < 0.5)
        if struck.any():
            m["flat"][struck] = 1
            m["blow"] = 1.0

    # --- the weight ------------------------------------------------------------------
    if storm > 0.3 and ear.beat and ear.beats % 2 == 0 and s.since > 3 and not busy:
        m["speed"] += 3.0
    m["speed"] += (-(6.0 * (m["pull"] - 0.10 * storm)) - 3.2 * m["speed"]) * beats
    m["pull"] = float(np.clip(m["pull"] + m["speed"] * beats, 0, 0.86))
    pull = m["pull"] * storm
    if kind == 2 and storm > 0.5:  # it twists: the deck gives, then the keel
        lean = 1.0 if ear.beats // 4 % 2 else -1.0
        reach = np.where(y * lean > 0, 1.25 * pull, 0.35 * pull)
    else:
        reach = pull

    # --- hull and water ----------------------------------------------------------------
    joined = m["there"].mean() * (1 - storm)
    hull = m["strake"] & (away > np.maximum(0.80 - 0.42 * joined, reach + 0.16))
    rgb[hull] += c["hull"] * ((0.34 + 0.30 * ear.thump * s.drive) * (1 - 0.75 * m["float"]) * (1 - 0.35 * storm) * alive)
    if m["float"] > 0.02:
        m["bob"] += beats / 16
        water = -0.42 + 0.42 * np.sin(TAU * m["bob"]) * m["x"] + 0.34 * np.sin(TAU * 0.73 * m["bob"] + 1) * m["z"]
        line = np.abs(y - water) < 0.09
        rgb[line] += c["sea"] * (0.9 * m["float"] * alive)
        deep = (y < water - 0.2) & (y > water - 0.3)
        rgb[deep] += c["sea"] * (0.35 * m["float"] * alive)

    # --- the metal that stretches ---------------------------------------------------------
    if pull > 0.01:
        taut = (away < reach) & m["ends"]
        far = np.clip(away[taut] / np.maximum(reach[taut] if np.ndim(reach) else reach, 0.05), 0, 1)[:, None] ** 2
        rgb[taut] = (c["rose"] * (1 - far) + c["cherry"] * far) * (storm * alive * (0.75 + 0.25 * ear.thump))
    rgb *= s.light

    # --- the rivets -------------------------------------------------------------------------
    slot, posts = seam["slot"], seam["posts"]
    size = np.where(m["flat"] > 0.5, 0.100, 0.055)[slot]
    lit = (m["there"][slot] > 0) & (seam["off"] < size)
    heat = np.clip(m["heat"], 0, 1)[slot][lit][:, None]
    tone = c["rose"] * (1 - heat) + c["cherry"] * heat
    sung = 0.42 + 0.4 * h.level + 0.18 * ear.thump * s.drive
    power = np.maximum(sung, heat) * alive * s.hero_light
    tone = tone + (c["hot"] - tone) * (0.7 * m["blow"] * (heat > 0.75))
    rgb[posts[lit]] = tone * power
    for t, _, way in m["air"]:
        go = 3 * (t + 0.10 * np.sin(TAU * t))  # quick off the tongs, slow over the top
        for late, bright in ((0.16, 0.35), (0.0, 1.0)):
            u = min(max(go - late, 0.0), 2.999)
            i = int(u)
            spot = way[i] + (way[i + 1] - way[i]) * (u - i)
            near = 0.17 if bright == 1 else 0.12
            hit = np.flatnonzero(np.abs(y - spot[1]) < near)
            hit = hit[(np.abs(m["x"][hit] - spot[0]) < near) & (np.abs(m["z"][hit] - spot[2]) < near)]
            rgb[hit] = (c["cherry"] if bright < 1 else c["cherry"] * 0.8 + c["hot"] * 0.2) * (bright * alive * s.hero_light)
