"""A bebop trio on a dark bandstand, printed like an old jazz sleeve: tobacco, steel, ivory, one red.

The bass WALKS: two amber feet stride round the floor, one planted while the other swings past it,
and when a foot finds a corner the neck of the bass is plucked up that post. The brushes are a comb of
steel bristles rubbing back and forth on the top ring, flung to the far side by a snare. The piano is
the star: every stab throws a handful of ivory keys at the MIDDLE of the bars, never the corners; they
splay as they hit, hang while the chord rings and then slide off. One key in each is the red blue note.
In a breakdown the players rest and smoke rings drift up through the frame.
First drop: the piano lid. A red wedge hinged on a floor edge is thrown open and chops with the beat.
Second drop: the stage door, the same wedge on a corner post, slamming round from post to post.
Third drop: two lids, facing each other, flung up against the posts like raised wings.
Each is flung wide on the first beat, a thick red wedge with a white edge, before it starts to chop.
After that the trio trades fours, plays upside down, then two basses walk in contrary motion.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, donut, skin, turned

API = 1
SONG = {"title": "Jazz In The Middle", "artist": "Quinten 909", "bpm": 121, "seconds": 386}
SWATCHES = {"tobacco": "#ff7a12", "steel": "#3f8fd8", "ivory": "#fff0cf", "red": "#f01022", "smoke": "#4a3bb8"}

WALK = (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, 2, 1, 1, 2, -1)  # quarter sides; a line with approach notes
FACES = ((2, 1), (0, 1), (2, -1), (0, -1))                  # front, right, back, left
KEYS = np.array([-0.40, -0.20, 0.06, 0.30], np.float32)
POSTS = ((1, 1), (-1, 1), (-1, -1), (1, -1))


def setup(cube):
    p = Place(cube)
    x, y, z = p.x, p.y, p.z
    # Distance round the square, in sides: 0-4, whole numbers in the corners
    lap = np.select([(z >= np.abs(x)), (x >= np.abs(z)), (-z >= np.abs(x))],
                    [(x + 1) / 2, 1 + (1 - z) / 2, 2 + (1 - x) / 2], 3 + (z + 1) / 2) % 4
    pos = np.stack((x, y, z), 1)
    flat = np.abs(pos)
    axis = flat.argmin(axis=1)
    along = np.take_along_axis(pos, axis[:, None], 1)[:, 0]
    return {"hero": Hero("stab", 280, 1300), "score": Score(), "at": p, "lap": lap.astype(np.float32),
            "along": along, "axis": axis,
            "face": [side * pos[:, a] > 0.93 for a, side in FACES],
            "floor": y < -0.90, "roof": y > 0.90, "edge": ~p.corner,
            "comb": np.sin(lap * 2 * np.pi * 14) > -0.1, "xyz": cube.xyz,
            "foot": 0.0, "last": -1.0, "i": 0, "step": 9.0, "neck": np.zeros(4),
            "brush": 0.0, "spot": 2.0, "aim": 2.0, "air": 0.0, "throws": [], "n": 0,
            "smoke": 0.0, "chop": 0.0, "open": 0.0, "hinge": 0, "calm": 0.0}


def _near(lap, where):
    return (lap - where + 2) % 4 - 2


def _feet(m, lap, there, beats, mirror=False):
    """The planted foot, and the other one swinging past it late in the beat."""
    q = float(np.clip((beats - 0.45) / 0.4, 0, 1))
    q = q * q * (3 - 2 * q)
    on, back = m["foot"], m["last"]
    swing = back + (m["foot"] + WALK[m["i"] % 16] * 0.25 - back) * q
    if mirror:
        on, swing = 2 - on, 2 - swing
    long = 0.18 * min(1.0, 0.4 + beats * 5)  # heel, then toe
    planted = np.abs(_near(lap, on)) < long
    moving = np.abs(_near(lap, swing)) < 0.09
    return there * np.maximum(planted * (0.45 + 0.75 * np.exp(-beats * 1.6)), moving * (0.12 + 0.35 * q))


def render(f, rgb):
    m, c = f.state, f.colour
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, lap = s.ear, m["lap"]
    if f.discontinuity:
        m["throws"].clear()
        m["neck"][:] = 0
    beats = f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    going = float(np.clip(s.drive * 1.6, 0, 1))
    m["calm"] += ((1 - going) * alive - m["calm"]) * (1 - np.exp(-beats / 2))
    act = s.scene % 4 if s.drops else -1
    storm = s.storm if s.drops else 0.0
    # Trading fours: the player whose bar it is gets the light, the others sit back
    turn = ear.beats // 4 % 4
    bass_up = brush_up = piano_up = 1.0
    if act == 1 and storm > 0.4:
        bass_up, brush_up, piano_up = ((1.3, 0.0, 0.5), (0.0, 1.4, 0.5), (0.0, 0.0, 1.1), (0.5, 0.5, 1.1))[turn]
    solo = turn if act == 1 and storm > 0.4 else -1
    flip = act == 2 and storm > 0.4
    ground, sky = (m["roof"], m["floor"]) if flip else (m["floor"], m["roof"])

    # --- the bass walks ---
    m["step"] += beats
    m["neck"] *= np.exp(-beats / 0.8)
    if ear.beat and going > 0.3:
        m["last"], m["foot"] = m["foot"], m["foot"] + WALK[m["i"] % 16] * 0.25
        m["i"] += 1
        m["step"] = 0.0
        if abs(m["foot"] - round(m["foot"])) < 0.01:
            m["neck"][int(round(m["foot"])) % 4] = 1.0
        elif s.opened > 24 and m["i"] % 2 == 0 or solo == 0:  # warmed up: he digs in
            m["neck"][int(round(m["foot"])) % 4] = 1.0 if solo == 0 else 0.7
    walk = _feet(m, lap, ground, m["step"])
    if act == 3 and storm > 0.4 or solo == 0:
        walk = np.maximum(walk, _feet(m, lap, sky, m["step"], True))
    up = 1 - g.up if flip else g.up
    for k in range(4):
        if m["neck"][k] > 0.04:  # a plucked neck, its top end sinking back to the floor
            on = (np.abs(_near(lap, k)) < 0.06) & (up < 0.12 + 0.75 * m["neck"][k])
            walk = np.maximum(walk, on * 0.75 * m["neck"][k] ** 0.5)
    rgb += c["tobacco"] * (walk * bass_up * alive * (0.25 + 0.75 * going))[:, None]

    # --- the brushes ---
    if ear.snap:
        m["aim"] += 2.0 if storm > 0.4 else 1.0
    m["spot"] += (m["aim"] - m["spot"]) * (1 - np.exp(-beats / 0.12))
    m["air"] += (ear.air - m["air"]) * (1 - np.exp(-beats / (0.05 if ear.air > m["air"] else 0.3)))
    m["brush"] += beats * (0.25 + 0.75 * m["air"])
    rub = 0.42 * np.sin(np.pi * m["brush"])
    off = _near(lap, m["spot"] + 0.5 + rub)
    fan = np.abs(off) < 0.16 + 0.22 * m["air"]
    if solo == 1:  # his four bars: brushes on both rings, rubbing against each other
        fan = np.abs(off) < 0.35 + 0.45 * m["air"]
        low = np.abs(_near(lap, m["spot"] + 2.5 - rub)) < 0.35 + 0.45 * m["air"]
        fan, sky = np.where(sky, fan, low), sky | ground
    if act != 3 or storm <= 0.4:
        there = 1.0 if s.drops or s.opened > 15 or m["calm"] > 0.5 else 0.0
        rgb += c["steel"] * (sky * fan * m["comb"] * (0.2 + 0.9 * m["air"]) * there * brush_up * alive)[:, None]

    # --- smoke, while the players rest ---
    m["smoke"] = (m["smoke"] + beats / 16) % 1.0
    if m["calm"] > 0.05:
        for k in range(2):
            q = (m["smoke"] + k / 2) % 1.0
            lean = 0.35 * np.sin(2 * np.pi * (q + 0.3 * k))
            d = donut(turned(m["xyz"], pitch=lean, roll=0.6 * lean, at=(0, -1.6 + 3.2 * q, 0)), 1.55, 0.36)
            rgb += c["smoke"] * (skin(d, 0.13) * m["calm"] * 0.8 * np.sin(np.pi * q))[:, None]

    # --- the drop: a lid, and then a door ---
    m["chop"] *= np.exp(-beats / 0.5)
    if s.drop:
        m["open"], m["hinge"], m["chop"], m["calm"] = 0.45, 0, 0.0, 0.0
        if s.drops % 4 == 3:
            m["open"] = 0.8
        elif s.drops % 2 == 0:
            m["hinge"] = 2
    elif ear.beat and act == 0:
        m["chop"] = 1.0
        if ear.beats % 4 == 0:
            m["hinge"] += 1
    if act == 0 and storm > 0.3:
        m["open"] += (1 - m["open"]) * (1 - np.exp(-beats / 0.25))
        sx, sz = POSTS[m["hinge"] % 4]
        flung = float(np.clip(1.5 - s.since / 2, 0, 1))  # the first beat: as wide as it goes, and thick
        wings = s.drops % 4 == 3
        if s.drops % 2:  # lid, hinged along a floor edge, a new side each bar
            a, b = ((g.x * sx, g.z * sz) if m["hinge"] % 2 else (g.z * sz, g.x * sx))
            if wings:  # the last time, both sides open like wings
                a = np.abs(a)
            angle = np.arctan2(g.y + 1.0, np.maximum(1.0 - a, 1e-3))
            reach = 1.15 - 0.75 * m["chop"] * (1 - flung) + 0.60 * flung * wings
        else:            # door, hinged on a post
            angle = np.arctan2(np.maximum(1 - g.x * sx, 0), np.maximum(1 - g.z * sz, 0) + 1e-3)
            reach = 1.25 - 0.95 * m["chop"] * (1 - flung)
        gap = angle - reach * m["open"]
        sheet = np.abs(gap) < 0.05
        fill = (gap < 0) & (gap > -0.36 - 0.30 * (1 - flung if wings else flung))
        if wings:  # raised, they hang from the top as two red arches, then come down
            raised = g.y > -0.35 - 1.2 * (1 - flung)
            fill, sheet = fill & raised, sheet & raised
        big = 1.0 if s.since < 16 else 0.65
        rgb *= (1 - 0.8 * (sheet | fill))[:, None]
        rgb += c["red"] * ((fill * (0.42 + 0.58 * flung) + sheet * 1.0) * big * storm * alive)[:, None]
        rgb += c["ivory"] * (sheet * flung * storm * alive)[:, None]

    rgb *= s.light

    # --- the piano, thrown in the middle ---
    if h.note and alive > 0.3 and (not m["throws"] or m["throws"][-1][0] > 0.4):
        m["n"] += 1
        face = m["n"] * 3 % 4 if m["n"] % 5 else (m["n"] + 2) % 4
        m["throws"] = m["throws"][-2:] + [[0.0, face, float(np.clip(h.pitch, 0, 1)), m["n"], 1.0]]
    keys, blue = np.zeros(g.n, np.float32), np.zeros(g.n, np.float32)
    for j, w in enumerate(m["throws"]):
        w[0] += beats
        newest = j == len(m["throws"]) - 1
        w[4] = 1.0 if newest and h.on and w[0] < 1.5 else w[4] * np.exp(-beats / 0.35)
        if w[4] < 0.03:
            continue
        splay = 1 - np.exp(-w[0] / 0.09)
        slide = 0.5 * (1 - w[4]) ** 2
        where = (KEYS * (-1 if w[3] % 2 else 1)) * splay + 0.5 * (w[2] - 0.5) - slide
        bars = m["face"][w[1]] & m["edge"]
        if solo >= 2 or not s.drops and s.opened > 64:  # two hands: the opposite side answers
            bars = bars | (m["face"][(w[1] + 2) % 4] & m["edge"])
        if storm < 0.4:  # only the two posts of that side until the band is up to speed
            bars = bars & (m["axis"] == 1)
        for k, spot in enumerate(where):
            on = (np.abs(m["along"] - spot) < (0.075 if k % 2 else 0.05)) & bars
            hit = w[4] * (0.7 + 0.5 * np.exp(-w[0] / 0.3))
            if k == w[3] % 4:
                blue = np.maximum(blue, on * hit)
            else:
                keys = np.maximum(keys, on * hit)
    top = np.maximum(keys, blue)
    rgb *= (1 - 0.9 * np.clip(top, 0, 1))[:, None]
    rgb += (c["ivory"] * keys[:, None] + c["red"] * blue[:, None]) * (piano_up * alive * s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
