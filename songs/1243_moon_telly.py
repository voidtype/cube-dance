"""July 1969 on the front-room telly. The posts are a lander's legs in crinkled gold foil, the floor is grey dust,
and a fuzzy blue-white bar rolls up the picture. A white boot comes down a front leg, one rung for each line sung, and the
rungs it has used stay marked. When it reaches the dust it leaves a ribbed print and starts down the other leg.

The chorus slams the boot down, and silver guitar strings burst from the print, out along the floor, up both legs and
across the top. A strum sets how many pieces the string shakes in, and the pieces swap with the gold between them as it rings. After
eight bars boots stamp ribbed prints round the picture until the bar wipes them, then rings chase up the strings, then
two boots take slow moon hops. The kick crumples the foil and the snare lights the corners.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Summer Of '69", "artist": "Bryan Adams", "bpm": 139.14, "seconds": 216}
SWATCHES = {"foil": "#ff9a14", "deep": "#b84a00", "tube": "#5a9cff", "dust": "#7d8590", "boot": "#ffffff", "string": "#d4e2ff"}
RUNGS = 7
SHAKES = (1.5, 2.5, 3.5, 2.0)  # pieces for every edge of string


def setup(cube):
    at = Place(cube)
    use = np.flatnonzero(at.z > -0.72)
    x, y, z = (v[use].astype(np.float32) for v in (at.x, at.y, at.z))
    front = z > 0.72
    tall = np.abs(x) > np.abs(y)
    # Along the string: 0 at the print in the middle of the floor, 1 at the bottom corners, 3 at the top ones, 4 where they meet
    d = np.where(tall, 2 + y, np.where(y < 0, np.abs(x), 4 - np.abs(x)))
    lap = np.where(tall, np.where(x > 0, 2 + y, 6 - y), np.where(y < 0, x, 4 - x)) % 8  # anticlockwise, eight half-edges
    face = np.flatnonzero(front)
    leg = np.flatnonzero(front & (np.abs(x) > 0.72))
    # Foil: every strip is creased into facets about a hand wide
    facet = (at.run[use][leg] * 31 + np.floor((y[leg] + 1) * 9)).astype(int) % 256
    return {"hero": Hero("voice", 260, 1200), "strum": Hero("stab", 300, 2000), "score": Score(), "use": use, "y": y,
            "front": front, "near": np.where(front, 1.0, 0.5).astype(np.float32), "grain": at.grain[use].astype(np.float32),
            "face": face, "d": d[face].astype(np.float32), "lap": lap[face].astype(np.float32),
            "cross": np.flatnonzero(front & (np.abs(x) > 0.8) & (np.abs(y) > 0.8)),
            "leg": leg, "ly": y[leg], "right": x[leg] > 0, "facet": facet, "foil": cube.rng.random((8, 256)).astype(np.float32),
            "dirt": np.flatnonzero(front & (y < -0.8)), "dx": x[front & (y < -0.8)],
            "bar": 0.2, "fold": 0, "rung": 0, "side": -1, "high": 0.8, "rest": 9.0, "land": 9.0, "ring": 0.0, "shake": 0,
            "flip": 0.0, "print": [], "step": 0, "hop": 0.0, "kick": 0.0, "wave": [], "storm": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["strum"]
    s = st["score"].follow(f, h)
    ear, y = s.ear, st["y"]
    g.hear(f.audio, ear, dt, s.span)
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = np.float32(min(1.0, 3 * f.energy))
    if f.discontinuity:
        st["print"].clear(), st["wave"].clear()
        st.update(rung=0, high=0.8, land=9.0, ring=0.0)
    st["storm"] += ((s.storm > 0.7) - st["storm"]) * (1 - np.exp(-beats / 0.8))
    storm, scene = float(st["storm"]), s.scene % 4
    if s.drop:
        st["storm"] = storm = 1.0
    singing = storm > 0.5
    out = np.zeros((len(y), 3), np.float32)
    face, leg = st["face"], st["leg"]

    # --- the foil legs -------------------------------------------------------------------
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.5)
    if ear.kick:
        st["fold"] = (st["fold"] + 3) % 8
    crease = st["foil"][st["fold"]][st["facet"]]
    shine = (crease > 0.66 - 0.30 * st["kick"] * s.drive) * (0.35 + 0.65 * crease)
    foil = c["deep"] + (c["foil"] - c["deep"]) * crease[:, None]
    quiet = 1 - 0.75 * storm * (scene != 2)  # the strings need the legs dark
    out[leg] += foil * (shine * alive * np.float32(quiet * (0.42 + 0.58 * st["kick"] * s.drive)))[:, None]

    # --- dust, thrown out from the print by each kick ---------------------------------------
    st["land"] += beats
    puff = min(st["land"], 4.0)
    dx = np.abs(st["dx"])
    dust = 0.24 + 0.7 * (np.abs(dx - 0.55 * puff) < 0.16) * np.exp(-puff / 1.2)
    out[st["dirt"]] += c["dust"] * (dust * alive * (1 - 0.7 * storm))[:, None]
    if ear.kick and s.drive > 0.5:
        st["land"] = 0.0

    # --- the picture bar -----------------------------------------------------------------------
    st["bar"] = (st["bar"] + way * beats / (4 if s.drive > 0.5 else 8)) % 1.0
    where = -1.25 + 2.5 * st["bar"]
    snow = (st["grain"] * 7 + f.t * 2.3) % 1.0
    bar = (np.abs(y - where) < 0.14 - 0.05 * snow) * (0.45 + 0.55 * snow)
    if s.drops >= 2 and singing:  # the picture has lost its hold: two bars
        bar = np.maximum(bar, np.abs(y - (where + 2.5) % 2.5 + 1.25) < 0.06)
    out *= (bar == 0)[:, None]
    out += c["tube"] * (bar * st["near"] * alive * np.float32(0.62 - 0.2 * storm))[:, None]
    out += c["boot"] * ((np.abs(y - where - 0.13) < 0.018) * st["near"] * alive * np.float32(0.6))[:, None]

    # --- the snare: all four corners -----------------------------------------------------------
    out[st["cross"]] += c["string"] * np.float32(ear.crack * s.drive * 0.85) * alive

    # --- the strings -----------------------------------------------------------------------------
    if g.note or s.drop:
        st["ring"], st["shake"] = 1.0, (st["shake"] + 1) % 4
        st["wave"] = st["wave"][-3:] + [0.0]
    st["ring"] *= np.exp(-beats / (1.6 if g.on else 0.7))
    st["flip"] += beats * 2
    out *= np.float32(1 - 0.30 * h.shine * (1 - storm)) * np.float32(s.light)
    d, lap = st["d"], st["lap"]
    st["wave"] = [w + beats * 2.6 for w in st["wave"] if w < 4.6]
    if storm < 0.97 and s.drive > 0.3:  # in the verses the guitar has one string, across the top
        lit = (np.floor(d * SHAKES[st["shake"]] * 1.6).astype(int) + int(st["flip"])) % 2 == 0
        chug = lit * (d > 3.08) * np.float32((0.18 + 0.72 * st["ring"]) * s.drive * (1 - storm) * s.light) * alive
        out[face] += c["string"] * chug[:, None]
    if storm > 0.03:
        gold = np.zeros(len(d), np.float32)
        tone = np.zeros(len(d), np.float32)
        ringing = 0.30 + 0.70 * st["ring"]
        out_to = 4.5 * min(1.0, s.since / 0.75)  # after a drop they shoot out of the print
        if scene in (0, 3):
            piece = np.floor(d * SHAKES[st["shake"]] + 0.25).astype(int)
            lit = (piece + int(st["flip"])) % 2 == 0
            tone = np.where(lit, ringing, 0) * (0.6 if scene == 3 else 1.0)
            gold = ~lit * np.float32(0.24 + 0.5 * st["kick"] * s.drive)
        elif scene == 2:
            for w in st["wave"]:
                tone = np.maximum(tone, (np.abs(d - w) < 0.30) * 1.0)
                tone = np.maximum(tone, (np.abs(d - w + 0.52) < 0.09) * 0.7)
        tone, gold = tone * (d < out_to), gold * (d < out_to)
        out[face] = out[face] * (1 - 0.8 * storm * (tone > 0))[:, None] + c["string"] * (tone * alive * np.float32(storm * s.light))[:, None]
        out[face] += c["foil"] * (gold * alive * np.float32(storm * s.light))[:, None]
        tip = np.abs(d - out_to) < 0.18
        out[face] += c["boot"] * (tip * (s.since < 0.75) * alive)[:, None]

    # --- the boot ----------------------------------------------------------------------------------
    show = alive * np.float32(s.hero_light)
    st["rest"] += beats
    white = np.zeros(len(leg), np.float32)
    ly, right = st["ly"], st["right"]
    if singing and scene == 1:  # prints stamped round the picture, one a beat, wiped every two bars
        if ear.beat:
            st["step"] += way
            st["print"] = ([] if len(st["print"]) >= 8 else st["print"]) + [[(st["step"] * 3) % 8, 0.0]]
        tread = lap * 9 % 1.0 < 0.55
        mark = np.zeros(len(lap), np.float32)
        for p in st["print"]:
            p[1] += beats
            near = np.abs((lap - p[0] + 4) % 8 - 4)
            mark = np.maximum(mark, (near < 0.42) * (tread | (p[1] < 0.3)) * (0.42 + 0.58 * np.exp(-p[1] / 0.8)))
        out[face] = out[face] * (mark == 0)[:, None] + c["boot"] * (mark * show)[:, None]
    elif singing and scene == 3:  # moon hops, one leg and then the other, the way the beat goes
        st["hop"] = (st["hop"] + beats / 4) % 1.0
        for k in (0.0, 0.5):
            u = (st["hop"] + k) % 1.0
            high = -0.86 + 6.4 * u * (1 - u)
            white += (np.abs(ly - high) < 0.17) * (right == (k > 0))
    else:
        st["print"].clear()
        if h.note and st["rest"] > 1.4 and not singing:
            st["rest"] = 0.0
            st["rung"] += 1
            if st["rung"] == RUNGS:
                st["land"] = 0.0
            elif st["rung"] > RUNGS:
                st["rung"], st["side"], st["high"] = 0, -st["side"], 0.9
        goal = -0.86 if singing else 0.86 - st["rung"] * 1.72 / RUNGS
        st["high"] += (goal - st["high"]) * (1 - np.exp(-beats / 0.12))
        mine = right == (st["side"] > 0)
        if not singing:
            used = np.floor((0.86 - ly) * RUNGS / 1.72 + 0.5)
            rung = np.abs(0.86 - used * 1.72 / RUNGS - ly) < 0.03
            white += 0.55 * rung * mine * (ly > st["high"])
            gap = ly - st["high"]
            white = np.maximum(white, ((np.abs(gap) < 0.17) & (np.abs(gap + 0.07) > 0.022)) * mine)
            st["storm"] = min(st["storm"], 0.99)
    if singing:
        st["rung"] = 0
    lit = white > 0
    out[leg] = out[leg] * (~lit)[:, None] + c["boot"] * (white * show * (0.75 + 0.25 * h.level))[:, None]
    # The print itself, ribbed, in the middle of the floor. It stays through the chorus
    if singing and scene != 1 or st["rung"] == RUNGS:
        sole = (np.abs(st["dx"]) < 0.40) & (np.abs(st["dx"] * 7 % 1.0 - 0.5) < 0.30)
        k = st["dirt"]
        out[k] = out[k] * (np.abs(st["dx"]) > 0.40)[:, None] + c["boot"] * (sole * show)[:, None]
    rgb[st["use"]] += out
