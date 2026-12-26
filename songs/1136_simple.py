"""One steel paperclip and nothing else in the room. It hangs on the front top edge as short silver strokes, slides
when the bass leans on it, and is bent into a hook, a zigzag, a heart and back into a paperclip round the front of the cube.
The drop clips on a second and a third, copper and grape: a jingling chain swung lazily from that same edge,
bunching and pulling tight on the kick. The clap runs a glint down the wire. After that a second, copper wire bends along with the first. Everything behind stays dark."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Simple", "artist": "GRiZ", "bpm": 110.0, "seconds": 296}
SWATCHES = {"steel": "#c4dcff", "glint": "#ffffff", "copper": "#ff6a1c", "grape": "#8a1cff", "shade": "#28407a"}


def setup(cube):
    g = Place(cube)
    face = np.flatnonzero(g.z > 0.7)
    x, y, z = g.x[face], g.y[face], g.z[face]
    flat = np.abs(y) >= np.abs(x)
    loop = np.where(flat, np.where(y < 0, x, 4 - x), np.where(x > 0, 2 + y, 6 - y))
    hang = loop % 8 - 4  # 0 in the middle of the top edge, + down the left post, - down the right, 4 at the floor
    side = np.flatnonzero((np.abs(g.z) <= 0.7) & (g.y > 0.7))
    return {"hero": Hero("bass", 45, 240), "score": Score(fade=False), "face": face, "hang": hang.astype(np.float32),
            "outer": np.maximum(np.abs(x), np.abs(y)) > 0.86, "near": z > 0.86, "corner": g.corner[face], "top": y > 0,
            "side": side, "side_z": g.z[side].astype(np.float32), "side_x": g.x[side] > 0,
            "slide": 0.0, "goal": 0.0, "way": 1, "pluck": 0.0, "glint": 9.0, "shape": 0, "bent": 9.0, "clock": 0.0,
            "pull": 0.0, "speed": 0.0, "count": 1.0, "hits": 0}


def clip(d, half, outer, near):
    """A paperclip of the given half length, seen as (lit, how far along its wire 0-1). d is from its middle.
    One long stroke outside, a shorter one inside, and the end of the wire tucked in between them."""
    long = outer & (np.abs(d) < half)
    short = ~outer & near & (d > -0.55 * half) & (d < half)
    tail = ~outer & ~near & (d > -half) & (d < 0.45 * half)
    bends = (np.abs(np.abs(d) - half + 0.05) < 0.05) & ~(outer & near)
    t = (d / half + 1) / 2
    along = np.where(outer, t / 3, np.where(near, (2 - t) / 3, (2 + t) / 3))
    return long | short | tail | bends, along


def bent(shape, m, a):
    """The same wire bent into other things round the front. a is how far it has slid."""
    d, outer, near = m["hang"], m["outer"], m["near"]
    if shape == 0:    # hanging on the top edge
        return clip(d - a * 0.35, 0.62, outer, near)
    if shape == 1:    # a hook: a short top, one long post, and the curl along the floor
        e = -d if a >= 0 else d
        return (e > -0.45) & (e < 3.75) & (outer | (e > 2.9)), np.clip((e + 0.45) / 4.2, 0, 1)
    if shape == 2:    # a zigzag, swapping lines every half edge
        q = d + 0.5 * a
        return (np.floor(q * 2).astype(int) % 2 == 0) == outer, (d + 4) / 8
    if shape == 3:    # a heart: two humps on the top, the sides pinched in, a point at the floor
        e = np.abs(d)
        beat = 0.10 * abs(a)
        return np.where(e < 1.15, (e > 0.24 - beat) & outer, np.where(e < 2.3 + beat, outer, ~outer)) & (e < 3.95), e / 4
    return clip(((d - 0.6 * a + 4) % 8) - 4, 2.6, outer, near)  # a giant one, right round the front


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        m["bent"], m["count"] = 9.0, 1.0
    alive = min(1.0, 3 * f.energy)
    busy, storm = s.drive * alive, float(np.clip((s.storm - 0.6) / 0.3, 0, 1))
    outer, near, d = m["outer"], m["near"], m["hang"]
    out = np.zeros((len(d), 3), np.float32)
    m["clock"] += b

    # The bass leans on the wire: every note pushes it the other way
    if h.note:
        m["way"] = -m["way"]
        m["goal"] = m["way"] * (0.45 + 0.55 * h.pitch)
    m["slide"] += (m["goal"] - m["slide"]) * (1 - np.exp(-b / 0.16))
    # The kick pulls the chain tight, and it bounces back
    if ear.beat and s.drive > 0.4:
        m["speed"] -= 4.2
        m["pluck"] = 1.0
        m["hits"] += 1
        if m["hits"] % 16 == 0:
            m["shape"] += 1
            m["bent"] = 0.0
    m["pluck"] *= np.exp(-b / 0.45)
    step = min(b, 0.1)
    m["speed"] += (-22 * m["pull"] - 3.2 * m["speed"]) * step
    m["pull"] = float(np.clip(m["pull"] + m["speed"] * step, -1, 1))
    if ear.snap and m["glint"] > 0.8 and s.drive > 0.3:
        m["glint"] = 0.0
    m["glint"] += b
    m["bent"] += b
    if s.drop:
        m["bent"], m["count"] = 0.0, 1.0

    shine = np.exp(-m["glint"] / 0.9)
    weight = (0.38 + 0.30 * h.level + 0.45 * m["pluck"] * busy) * alive

    # --- one wire, bent into something new every four bars
    lone = 1 - storm
    if lone > 0.02:
        shape = (0, 1, 2, 4, 3, 2, 1, 4)[m["shape"] % 8] if s.drive > 0.4 else 0
        a = m["slide"] + 0.12 * np.sin(np.pi * m["clock"] / 4)
        on, along = bent(shape, m, a)
        drawn = np.clip((m["bent"] * 1.1 - along) * 10, 0, 1)  # it runs back into the wire's end and out again
        wire = on * drawn
        out += c["steel"] * (wire * lone * weight)[:, None]
        if s.drops and s.drive > 0.4:  # the friend it made in the drop, always half a face away and on the other line
            other = dict(m, hang=(d + 8) % 8 - 4, outer=~outer)
            on2, along2 = bent(shape, other, -a)
            out += c["copper"] * (on2 * ~on * np.clip((m["bent"] * 1.1 - along2) * 10, 0, 1) * (lone * busy * (0.35 + 0.8 * m["pluck"])))[:, None]
        spark = np.abs(along - m["glint"] * 1.2) < 0.09
        out += c["glint"] * (wire * spark * shine * lone * 1.2)[:, None]
        # its shadow on the sides swings the other way when the beat is on
        rgb[m["side"]] += c["shade"] * ((np.abs(m["side_z"] + 0.6 * a) < 0.38) * busy * lone * (0.35 + 0.8 * m["pluck"]))[:, None]
        out += c["steel"] * (m["corner"] * (m["top"] == (m["hits"] % 2 == 1)) * (lone * m["pluck"] * busy * 0.55))[:, None]

    # --- the chain: silver, copper, grape, clipped on one at a time and swung from the top edge
    if storm > 0.02:
        many = 5 + 2 * (s.drops >= 2 or s.scene % 2)
        m["count"] = min(float(many), 1 + 2 * s.since) if s.since < 8 else m["count"] + (many - m["count"]) * (1 - np.exp(-b / 0.7))
        swing = np.sin(np.pi * m["clock"] / 4) * (0.75 if s.scene % 2 == 0 else 1.5) + 0.18 * m["slide"]
        gap = 1.12 + 0.24 * m["pull"]
        gleam = np.zeros(len(d), np.float32)
        for i in range(int(np.ceil(m["count"]))):
            here = min(1.0, m["count"] - i)
            k = (i + 1) // 2 * (1 if i % 2 else -1)  # the middle first, then one each side
            # The ends hang back a little as it swings, and the whole chain hangs lower with every swing
            lag = np.sin(np.pi * (m["clock"] - 0.35 * abs(k)) / 4) * 0.22 * k * (1 if k > 0 else -1)
            centre = k * gap + swing + lag
            e = (d - centre + 4) % 8 - 4
            on, along = clip(e, 0.50 + 0.05 * h.level, outer, near)
            tint = c[("steel", "copper", "grape")[i % 3]]
            jump = 0.75 + 0.35 * h.level + 0.60 * m["pluck"] * ((i + m["hits"]) % 2 == 0)
            wire = on * here * storm * alive
            out += tint * (wire * jump)[:, None]
            spark = np.abs(along - m["glint"] * 1.6 + 0.25 * abs(k)) < 0.12
            gleam += wire * spark * shine
        out += gleam[:, None] * c["glint"]
        # Copper and grape take turns on the sides, where the chain is hooked on
        for tint, side in (("copper", 1), ("grape", -1)):
            hook = (m["side_x"] == (side > 0)) * (np.abs(m["side_z"] - 0.35 * m["pull"] - 0.25) < 0.42)
            turn = 1.0 if (m["hits"] % 2 == 0) == (side > 0) else 0.25
            rgb[m["side"]] += c[tint] * (hook * storm * alive * turn * (0.25 + 0.75 * m["pluck"]))[:, None]
    rgb[m["face"]] += out
    rgb *= s.light
