"""Chapbooks for sale on a string in a Brazilian market. Folded covers in guava, lime and maize paper hang all round the
front of the cube, each with a blunt black woodcut on it: a rooster's stripes, a guitar, a dancer with one hip out.
They swing in pairs, and every guitar strum runs along the string and lifts them one after another. When the drums come
the dancers step off their covers: giants in cream with feet on the floor edge and heads along the top, hips going one way
and shoulders the other, crossing in front of the crowd. The empty pages they left flap behind them and swap colours on
the snare. In a breakdown they step back into the paper. After the second drop the paper has turned blue for the night.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "LK (Original Mix)", "artist": "Stamina MC, DJ Marky, XRS", "bpm": 174, "seconds": 329}
SWATCHES = {"guava": "#ff3f5e", "lime": "#8fe000", "maize": "#ffb400", "night": "#1f3dff", "cream": "#fff1d8"}

# Middle across, top edge, half width, half height, woodcut
CARDS = ((-1.10, 1.35, 0.24, 0.36, 0), (-0.40, 1.35, 0.28, 0.36, 1), (0.40, 1.35, 0.28, 0.36, 2), (1.10, 1.35, 0.24, 0.36, 0),
         (-1.15, 0.48, 0.26, 0.38, 2), (1.15, 0.48, 0.26, 0.38, 1), (-1.15, -0.42, 0.26, 0.42, 1), (1.15, -0.42, 0.26, 0.42, 2),
         (-0.62, -0.75, 0.24, 0.32, 0), (0.0, -0.75, 0.24, 0.32, 2), (0.62, -0.75, 0.24, 0.32, 1))
PAIR = np.array([1, -1, 1, -1, 1, -1, -1, 1, 1, -1, 1])
N = len(CARDS)


def setup(cube):
    g = Place(cube)
    x, y, z = np.array(cube.xyz, np.float32).T
    flat = np.flatnonzero(np.abs(z) > 0.93)  # the front and the back, where the string hangs
    return {"hero": Hero("stab"), "score": Score(), "at": g, "x": x, "y": y, "z": z, "flat": flat, "fx": x[flat], "fy": y[flat],
            "near": np.where(z[flat] > 0, 1.0, 0.35).astype(np.float32),
            "front": np.flatnonzero(z > 0.93), "sides": np.flatnonzero((np.abs(x) > 0.93) & (z < 0.93)),
            "swing": np.zeros(N), "push": np.zeros(N), "lift": np.zeros(N), "flap": np.zeros(N), "strums": [],
            "colour": 0, "off": 0.0, "step": 0, "foot": 0.0, "walk": 0.0, "slam": 0.0, "hop": 0.0}


def woodcut(kind, u, v):
    """True where there's paper, False where there's black ink. u and v go from -1 to 1 across the cover."""
    if kind == 0:  # the rooster: tail feathers
        return (u * 0.8 + v) % 0.7 < 0.40
    if kind == 1:  # the guitar: a body with a hole and a neck
        r = u * u + (v + 0.35) ** 2
        return ~(((r < 0.42) & (r > 0.06)) | ((np.abs(u) < 0.16) & (v > -0.1)))
    return np.abs(u - 0.45 * np.sign(np.sin(4.5 * v + 0.6))) > 0.38  # the dancer: one hip out


def dancer(a, y, hip, foot):
    """A block-cut figure as tall as the cube. a is metres to the side of its middle."""
    head = (np.abs(a - 0.20 * hip) < 0.25) & (y > 0.98)
    chest = (np.abs(a - 0.10 * hip) < 0.15 + 0.10 * (y > 0.62)) & (y > 0.12) & (y < 0.90)
    hips = (np.abs(a + 0.14 * hip) < 0.25) & (y > -0.32) & (y < 0.05)
    apart = 0.10 + 0.30 * np.clip(-0.38 - y, 0, 1)
    left, right = np.abs(a + apart) < 0.10, np.abs(a - apart) < 0.10
    legs = (left | right) & (y < -0.38) & (y > -0.95)
    shoe = (y < -0.97) & ((np.abs(a + 0.34) < 0.20) & (foot > 0) | (np.abs(a - 0.34) < 0.20) & (foot < 0))
    return head | chest | hips | legs | shoe


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["strums"].clear()
        st["swing"][:] = st["push"][:] = st["lift"][:] = 0
    alive = min(1.0, 3 * f.energy)
    hold = float(np.clip((s.togo - 0.5) / 4, 0.2, 1)) if s.togo < 90 else 1.0
    st["slam"] = 1.0 if s.drop else st["slam"] * np.exp(-beats / 6)
    st["hop"] *= np.exp(-beats / 0.4)
    dancing = s.storm > 0.3 and s.drive > 0.5 and (s.drops > 0 or s.storm > 0.6)
    st["off"] += (float(dancing) - st["off"]) * (1 - np.exp(-beats / (0.25 if dancing else 1.5)))
    off, scene = st["off"], s.scene % 4

    # The strum runs along the string, left to right and then back
    if h.note and (not st["strums"] or st["strums"][-1][0] > 0.4):
        st["strums"] = st["strums"][-2:] + [[0.0, 1 if len(st["strums"]) % 2 else -1]]
    place = np.array([k[0] for k in CARDS])
    st["lift"] *= np.exp(-beats / 0.6)
    for w in st["strums"]:
        was = w[0]
        w[0] += beats
        here = place * w[1] + 1.2
        hit = (here >= was * 3.0) & (here < w[0] * 3.0)
        st["lift"][hit] = 1.0
        st["push"][hit] += 0.55 * PAIR[hit]
    st["strums"] = [w for w in st["strums"] if w[0] < 1.0]
    if ear.beat:
        st["push"] += (0.30 if s.drive > 0.5 else 0.12) * PAIR * (1 if ear.beats % 2 else -1)
    rate = 2 * np.pi * 0.5
    st["push"] += (-rate * rate * st["swing"] - 0.5 * st["push"]) * beats
    st["swing"] = np.clip(st["swing"] + st["push"] * beats, -0.45, 0.45)
    if ear.snap and dancing or s.drop:
        st["colour"] += 1
        st["hop"] = 1.0
    st["flap"] += beats * (0.25 + 0.2 * ear.thump) * off * np.pi * (1.5 if scene == 2 else 1.0)

    # The covers. A dancer's page is empty while she's out, and the wind turns it
    x, y = st["fx"], st["fy"]
    pages = np.zeros((len(x), 3), np.float32)
    level = alive * hold * (0.50 + 0.35 * off + 0.15 * st["slam"])
    papers = [c["guava"], c["lime"], c["maize"]]
    if s.drops >= 2:
        papers = [c["night"], c["maize"], c["night"], c["guava"]]
    for k, (cx, top, wide, tall, kind) in enumerate(CARDS):
        sw = float(st["swing"][k])
        cs, sn = float(np.cos(sw)), float(np.sin(sw))
        dx, dy = x - cx, y - top - 0.10 * float(st["lift"][k])
        half = wide * (1 - 0.6 * off * float(np.sin(st["flap"][k] + 0.55 * k) ** 2))
        u, v = (dx * cs + dy * sn) / half, (dy * cs - dx * sn) / tall + 1
        there = (np.abs(u) < 1) & (np.abs(v) < 1.02)
        if off < 0.5:
            there &= woodcut(kind, u, v)
        bright = level * (0.62 + 0.38 * float(st["lift"][k]) + 0.25 * off * ear.rumble)
        pages[there] = papers[(k + st["colour"]) % len(papers)] * min(1.0, bright)
    pages *= st["near"][:, None]
    rgb[st["flat"]] = pages

    # The dancers: a step on every beat, hips the other way each time
    if ear.beat:
        st["step"] += 1
    side = 1.0 if st["step"] % 2 else -1.0
    st["foot"] += (side - st["foot"]) * (1 - np.exp(-beats / 0.12))
    st["walk"] += beats / (8 if scene != 3 else 4)
    if off > 0.05:
        hip = st["foot"] * (1 + 0.5 * st["hop"])
        there = 1.12 * float(np.clip(1.35 * np.cos(np.pi * st["walk"]), -1, 1))  # she waits at a post, then crosses
        if scene == 1:
            there = 1.12
        for idx, lateral, spots in ((st["front"], st["x"], (there, -there)), (st["sides"], st["z"], (-there,))):
            a0, b = lateral[idx], st["y"][idx] - 0.10 * st["hop"]
            body, room = np.zeros(len(idx), bool), np.zeros(len(idx), bool)
            for i, spot in enumerate(spots):
                a = a0 - float(spot)
                body |= dancer(a, b, float(hip * (1 if i else -1)), side * (1 if i else -1))
                room |= np.abs(a) < 0.48
            rgb[idx] *= np.where(room, 1 - 0.88 * off, 1.0).astype(np.float32)[:, None]
            glow = off * alive * hold * (0.80 + 0.20 * ear.thump) * (1.0 if lateral is st["x"] else 0.55)
            rgb[idx[body]] = c["cream"] * min(1.0, glow)
    # The string itself, and a line of light down it for each strum
    string = (st["y"] > 1.26) & (st["z"] > 1.2)
    rgb[string] = np.maximum(rgb[string], c["cream"] * (0.25 * alive * hold * (1 - off) * (0.4 + 0.6 * h.level)))
    rgb *= min(s.light, 1.0)
