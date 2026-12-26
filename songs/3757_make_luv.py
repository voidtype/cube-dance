"""Folding a big linen sheet with someone you fancy, and giving up on it.

A pleated peach sheet is held level by two plum hands on the left and two cobalt ones on the right, and every
bass note sends a cream crease running through it. Before a drop they fold it down to a little parcel on the
floor. On the drop it's flung up, balloons under the roof and drifts down for two bars onto four lumps of coral,
which carry on bumping about beneath it. Every eight bars they try something else: folding it properly, half
over half and brighter with each layer, until it springs open again; or shaking it out between them, one side
up while the other goes down. The snare snaps its hem white.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Make Luv - Radio Edit", "artist": "Room 5", "bpm": 124.79, "seconds": 212}
SWATCHES = {"peach": "#ff9e78", "cream": "#fff0dc", "coral": "#ff3b2e", "plum": "#b0128f", "cobalt": "#1f4bff"}


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    along = np.where(np.abs(z) > 0.8, x, z)
    pleat = np.where(np.abs(np.sin(8.5 * along + 3.2 * y)) > 0.24, 1.0, 0.10)
    return {"hero": Hero("bass", 45, 200), "score": Score(), "x": x, "y": y, "z": z,
            "dome": (0.5 * (x * x + z * z)).astype(np.float32), "pleat": pleat.astype(np.float32),
            "weight": np.where(z > 0.6, 1.0, np.where(z < -0.7, 0.32, 0.10)).astype(np.float32),
            "way": (np.abs(x) + (y + 1) + 0.5 * (1 - z)).astype(np.float32),
            "walls": [(i, x[i], y[i], z[i]) for i in (np.flatnonzero(z > 0.42), np.flatnonzero(z < -0.42))],
            "clock": 0.0, "act": 0, "creases": [], "snap": 0.0, "hop": 0.0, "side": 0, "walk": 0.0,
            "busy": 0.0}


def smooth(v):
    v = min(1.0, max(0.0, float(v)))
    return v * v * (3 - 2 * v)


def cut(d, soft=0.05):
    return np.clip(0.5 + d / soft, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    x, y, z, weight = st["x"], st["y"], st["z"], st["weight"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(clock=0.0, act=0, creases=[], busy=0.0)
    if s.drop:
        st.update(clock=0.0, act=0, busy=1.0)
    else:
        st["clock"] += beats
        if st["clock"] >= 32:
            st["clock"] -= 32
            st["act"] += 1
    st["busy"] += ((s.drive > 0.5) - st["busy"]) * (1 - np.exp(-beats / 1.5))
    busy = st["busy"]
    nearly = smooth(1 - s.togo / 8)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.35)
    if ear.beat:
        st["hop"], st["side"] = 1.0, 1 - st["side"]
    st["hop"] *= np.exp(-beats / 0.45)
    st["walk"] += beats / 16

    # --- where the sheet is: ``cloth`` is how much of it is at each light, ``hem`` its edge
    act = (st["act"] + (s.drops >= 3)) % 3 if busy > 0.5 and nearly < 0.05 else 3
    if s.since < 32:
        act = 0
    ripple = 0.09 * np.sin(4 * x + 2 * z - 2 * np.pi * st["clock"] / 4) * (0.5 + ear.rumble)
    layers, held = 1.0, np.zeros(2)
    if act == 0:  # flung up, and down it drifts
        p = st["clock"] % 8
        rise = 1 - (1 - min(1.0, p / 0.7)) ** 3
        height = -0.6 + 1.85 * rise if p < 0.7 else 1.25 - 1.45 * smooth((p - 0.7) / 7.5)
        top = height + 0.15 - 0.55 * st["dome"] + ripple
        hang = 0.78 + 0.22 * ear.rumble
        layers = 1 + 0.4 * np.exp(-p / 1.5)  # it catches the light as it goes up
        gap = np.minimum(top - y, y - top + hang)
    elif act == 1:  # folded: right over left, top over bottom, and sprung open again
        p = st["clock"] % 16
        a, b = smooth((p - 3) / 1.5), smooth((p - 8) / 1.5)
        a, b = (a, b) if p < 14 else (1 - smooth(p - 14), 1 - smooth(p - 14))
        layers = 1 + 0.35 * a + 0.35 * b
        sign = 1 if st["clock"] < 16 else -1
        gap = np.minimum(sign * x + 1.12 - 1.17 * a, y + 1.12 - 1.17 * b) + 0.4 * ripple
        gap = np.minimum(gap, 0.86 - np.abs(((y - x) * 1.5 + st["clock"] / 2) % 2.0 - 1.0))  # a slack fold runs through
    elif act == 2:  # shaken out between them
        swing = 2 * np.pi * st["clock"] / 4
        top = 0.12 + 0.92 * np.sin(swing - 1.5 * x) * (0.75 + 0.25 * x * x) + 0.4 * ripple
        gap = 0.34 + 0.10 * ear.rumble - np.abs(y - top)
    else:  # held level, then folded down to a parcel
        held[:] = 0.30 + 0.20 * np.sin(2 * np.pi * st["walk"] + np.array([0.0, 0.9]))
        held = held * (1 - nearly) - 0.95 * nearly
        top = held[0] + (held[1] - held[0]) * (x + 1) / 2 + ripple * (1 - nearly)
        gap = np.minimum(0.36 - 0.16 * nearly - np.abs(y - top), 1.2 - 0.95 * nearly - np.abs(x))
    cloth = cut(gap) * st["pleat"] * weight
    hem = np.clip(1 - np.abs(gap - 0.03) / 0.06, 0, 1) * weight
    bright = alive * layers * (0.50 + 0.18 * busy + 0.16 * st["hop"] * busy) * (1 - 0.6 * nearly)
    rgb += c["peach"] * (cloth * bright)[:, None]
    rgb += c["cream"] * (hem * alive * (0.25 + 0.75 * st["snap"] * busy) * (1 - 0.7 * nearly))[:, None]

    # --- the couple: hands while they hold it, lumps of coral while it covers them
    for i, (sx, sz) in enumerate(((-1, 1), (1, 1), (-1, -1), (1, -1))):
        own = c["plum"] if sx < 0 else c["cobalt"]
        dim = 1.0 if sz > 0 else 0.4
        jump = st["hop"] * ((i + i // 2) % 2 == st["side"]) * busy
        px = sx * (0.62 + 0.34 * np.sin(2 * np.pi * (st["walk"] + 0.21 * i)))
        low = -0.95 + 0.42 * jump
        if act == 3:
            px, low = sx * (0.95 - 0.70 * nearly), held[int(sx > 0)]
        elif act == 2:
            px, low = sx * 0.95, 0.12 + 0.92 * np.sin(2 * np.pi * st["clock"] / 4 - 1.5 * sx)
        idx, wx, wy, wz = st["walls"][0 if sz > 0 else 1]
        far = np.sqrt(np.square(wx - np.float32(px)) + np.square(wy - np.float32(low)) + np.square(wz - np.float32(0.93 * sz)))
        close = far < 0.62
        idx, far = idx[close], far[close]
        body = cut((0.40 + 0.12 * jump) - far) * (busy if act < 2 else 0.0)
        hand = cut((0.15 if act < 2 else 0.24) + 0.05 * st["hop"] - far)
        part = rgb[idx] * (1 - np.maximum(0.85 * body, hand))[:, None]
        part += c["coral"] * (body * (1 - hand) * (0.62 + 0.38 * jump) * dim * alive)[:, None]
        part += own * (hand * dim * alive * (1 - 0.5 * nearly) * 1.1)[:, None]
        rgb[idx] = part
    rgb *= s.light

    # --- the bassline: a cream crease from the floor between them, one for each note
    if h.note:
        st["creases"] = st["creases"][-3:] + [0.0]
    st["creases"] = [age + beats for age in st["creases"] if age < 2.2]
    if st["creases"]:
        crest = np.zeros_like(y)
        for age in st["creases"]:
            crest += np.clip(1.3 - np.abs(st["way"] - np.float32(1.9 * age)) / 0.13, 0, 1) * np.float32(1 - age / 2.3)
        crest *= weight * (0.25 + 0.75 * cut(gap))
        rgb += c["cream"] * (crest * 0.85 * alive * (0.4 + 0.6 * h.level) * s.hero_light * (1 - 0.8 * nearly))[:, None]
