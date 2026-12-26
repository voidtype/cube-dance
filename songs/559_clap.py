"""A pair of flat hands. Two full-height planes, one lemon and one ultramarine, rush in from opposite sides on
every beat. Most times they stop just short, with a slot of darkness between them. On the clap they meet dead centre,
and a thin square of white air is squeezed out: it runs along the rails, round the front corners and down the posts.
Wide open, the hands show their fingers as hard bars on the front posts. The bass ripples back along the sleeves.
In a breakdown they hover, almost touching. Before a drop they press together to a sliver, then are flung wide with
three rings of air. In the chorus they clap sideways, then from floor and roof, then in turn; later drops swap the
colours and bring a second pair.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Clap", "artist": "Wolfgang Gartner", "bpm": 128, "seconds": 482}
SWATCHES = {"lemon": "#ffe600", "ultramarine": "#1a22ff", "air": "#ffffff"}


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z)).astype(np.float32)
    # All the strips of an edge count as one line, so air and fingers end in clean, square cuts
    along = np.abs(p).argmin(axis=0)
    for a in range(3):
        on = np.asarray(cube.edges) & (along != a)
        p[a, on] = np.sign(p[a, on])
    # How far the squeezed air has to go to each light: out from the middle slice, then round the corners
    way = [np.abs(p[a]) + sum(1 - np.abs(p[b]) for b in range(3) if b != a) for a in (0, 1)]
    # Fingers: four hard bars across each palm, seen when the hand is flat against a side
    bars = [((p[1 - a] * 2.0 + 0.25) % 1.0 < 0.62) & ((p[2] * 2.0 + 0.25) % 1.0 < 0.62) for a in (0, 1)]
    return {
        "hero": Hero("drums"), "score": Score(), "p": p, "way": way, "bars": bars,
        "depth": np.where(p[2] > 0.7, 1.0, np.where(p[2] < -0.7, 0.32, 0.12 + 0.6 * np.clip(p[2], 0, 1))).astype(np.float32),
        "claps": np.array([0.0, 1.0]), "air": [], "gap": 0.7, "pulse": 0.0, "flow": 0.0, "still": 1.0, "fling": 0.0,
    }


def render(f, rgb):
    m, c, a = f.state, f.colour, f.audio
    s = m["score"].follow(f, m["hero"])
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["air"].clear()
    alive = min(1.0, 3 * f.energy)
    q, n = float(a.beat) % 1.0, int(a.beats)

    # Learn which beats carry the clap, so the hands can already be on their way
    if ear.snap:
        where = n if q < 0.5 else n + 1
        if min(q, 1 - q) < 0.25:
            m["claps"][where % 2] += 1
    m["claps"] *= np.exp(-beats / 24)
    likely = m["claps"] >= 0.75 * m["claps"].max()
    k = n if q < 0.55 else n + 1  # the beat these hands belong to: they change over while wide open
    act = s.scene % 4 if s.storm > 0.5 else 0
    pair = (0, 1, k // 2 % 2, k % 2)[act]
    both = s.drops >= 3 and act % 2 == 1 and s.storm > 0.5

    # --- how far apart they are ---------------------------------------------------------
    reach = 0.03 if likely[k % 2] else 0.36
    if q < 0.55:
        want = reach + (0.97 - reach) * (1 - (1 - q / 0.55) ** 2.2)
    else:
        want = 0.97 - (0.97 - reach) * ((q - 0.55) / 0.45) ** 2.2
    m["still"] += (float(s.drive < 0.45) - m["still"]) * (1 - np.exp(-beats / 0.7))
    hover = 0.62 - 0.40 * ear.voice + 0.06 * np.sin(0.8 * f.t)
    want += (hover - want) * m["still"]
    press = float(np.clip((8 - s.togo) / 6, 0, 1)) if s.togo < 8 else 0.0
    want += (0.09 + 0.02 * np.sin(23 * f.t) - want) * press  # shut tight before the drop
    if s.drop:
        m["fling"], m["pulse"] = 1.0, 1.0
        m["air"] = [[-0.55 * i, i % 2, 1.0] for i in range(3)]
    m["fling"] *= np.exp(-beats / 1.4)
    want = max(want, 0.97 * min(1.0, 3 * m["fling"])) if m["fling"] > 0.25 else want
    m["gap"] += (want - m["gap"]) * (1 - np.exp(-f.dt / 0.018))
    gap = float(m["gap"])

    m["pulse"] = 1.0 if ear.kick else m["pulse"] * np.exp(-beats / 0.35)
    m["flow"] += beats * 1.5
    if ear.snap and s.drive > 0.4 and s.since > 1 and press < 0.3:
        m["air"] = m["air"][-3:] + [[0.0, pair, 0.9]]

    # --- the hands ----------------------------------------------------------------------
    hold = 1 - 0.65 * press
    power = alive * hold * (0.62 + 0.38 * s.storm) * (1 - 0.45 * m["still"])
    sleeve = 0.16 + 0.50 * (1 - gap) * s.drive * (1 - press)
    left, right = ("lemon", "ultramarine") if s.drops % 2 == 0 else ("ultramarine", "lemon")
    for axis in ((0, 1) if both else (pair,)):
        u, bars = m["p"][axis], m["bars"][axis]
        for side, name in ((-1, left), (1, right)):
            back = u * side - gap  # how far behind the palm, on this hand's own side
            wall = 1 - (1 - bars) * (np.abs(u) > 0.84) * (1 - min(1.0, 2 * m["fling"]))
            palm = (np.abs(back) < 0.085 + 0.06 * m["pulse"] * s.drive) * (u * side > 0)
            arm = (back > 0) & (back < sleeve)
            ripple = 0.30 + 0.55 * ear.rumble * ((back * 5 - m["flow"] * 2) % 1.0 < 0.5)
            light = np.maximum(palm * (0.85 + 0.5 * m["pulse"]), arm * ripple) * wall * m["depth"] * power
            rgb += light.astype(np.float32)[:, None] * c[name]
    rgb *= s.light

    # --- the clap ------------------------------------------------------------------------
    for one in m["air"]:
        one[0] += beats * 2.1
        if one[0] < 0:
            continue
        ring = np.abs(m["way"][one[1]] - one[0]) < 0.10 + 0.05 * one[0]
        fade = one[2] * (1.25 - 0.4 * one[0]) * alive * s.hero_light
        light = (ring * max(0.0, fade) * (0.1 + 0.9 * m["depth"])).astype(np.float32)[:, None]
        rgb *= 1 - 0.8 * np.minimum(light, 1)
        rgb += light * c["air"]
    m["air"] = [one for one in m["air"] if one[0] < 2.3]
