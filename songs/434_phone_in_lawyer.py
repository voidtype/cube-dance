"""A phone-in lawyer's advert on late telly. An edge of the cube with its two corners is the handset,
a curly cord winds round the truss from its end back to the hook, and three posts are the keypad: 1 to 9
as fat squares, three to a post, and 0 on the corner under them. Every stab of the tune punches the
next key of the number, 1-800-BEN-SLEY, in hot red, and the last few digits stay lit in teal.

Intro: the handset sits on its hook along the top, and rings. Drop: it leaps off, the cord snaps dead
straight behind it and then curls up again, and every leap after that yanks it straight. Every eight bars
the call moves on: leaping, dialling big, hanging and swinging, and two people talking over each other.
Breakdown: left off the hook on the floor, engaged tone. The second drop starts with the argument.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "1-800-BEN-SLEY", "artist": "Bensley", "bpm": 174, "seconds": 202}
SWATCHES = {"beige": "#ffc27a", "teal": "#00c8a8", "red": "#ff0c18", "cream": "#fff0d0"}
KNOBS = {"cord": Knob(1.0, 0.2, 1.4), "keys": Knob(1.0, 0.2, 1.4), "curls": Knob(7.0, 3.0, 12.0)}
PADS = {"leap": Pad("fire", "red"), "hang up": Pad("hold", "beige")}
NUMBER = (1, 8, 0, 0, 2, 3, 6, 7, 5, 3, 9)  # B-E-N-S-L-E-Y on the keys is 236-7539
HOOK = 2                                    # the corner the cord is fixed to
REST, FLOOR = (3, 7), (1, 5)                # on the hook, and left lying
LEAPS = ((5, 7), (1, 5), (1, 3), (3, 7), (7, 6), (4, 5), (6, 4), (3, 7))
SWING = ((1, 3), (1, 5), (5, 7), (1, 5))    # hanging: up one side, through the bottom, up the other


def setup(cube):
    p = cube.xyz
    ways = {}
    for a in range(8):
        for axis, bit in enumerate((4, 2, 1)):
            idx, along = cube.route(a, a ^ bit)
            u, v = [i for i in range(3) if i != axis]
            mid = cube.corner_xyz[a] * (1.15 / 1.3)
            wind = np.arctan2(p[idx, v] - mid[v], p[idx, u] - mid[u]) / (2 * np.pi)
            ways[a, a ^ bit] = idx, along.astype(np.float32), wind.astype(np.float32)
    keys = [cube.corner[5]]
    for row in (0.62, 0.0, -0.62):
        for post in (1, 5, 4):  # left, near and right posts
            c = cube.corner_xyz[post]
            on = (np.abs(p[:, 0] - c[0]) < 0.45) & (np.abs(p[:, 2] - c[2]) < 0.45) & (np.abs(p[:, 1] - row) < 0.19)
            keys.append(np.flatnonzero(on))
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "ways": ways, "keys": keys,
            "glow": np.zeros(10), "red": np.zeros(10), "digit": 0, "wait": 0.0, "phone": REST, "from": REST,
            "leap": 99.0, "n": 0, "bounce": 0.0, "speed": 0.0, "talk": 0, "said": np.zeros(2), "tone": 0.0}


def _path(a, b):
    """The corners between two corners, along the frame."""
    out = [a]
    for bit in (1, 4, 2):
        if (a ^ b) & bit:
            out.append(out[-1] ^ bit)
    return out


def _handset(st, rgb, edge, ends, bar, colour, grip, ghost=False):
    """Two fat ends and a thin handle. It blacks out what's behind it, so it always reads. A ghost doesn't."""
    idx, along, wind = st["ways"][edge]
    side = np.minimum(along, 1 - along)
    cup = side < 0.23
    hot = np.where(along < 0.5, ends[0], ends[1])
    handle = (~cup) & (np.abs((wind - grip + 0.5) % 1.0 - 0.5) < 0.2)
    look = colour * np.where(cup, hot, handle * bar)[:, None]
    rgb[idx] = np.maximum(rgb[idx], look) if ghost else look


def _cord(st, rgb, corners, curl, turns, slip, colour, bright):
    """A line from corner to corner: a spiral round the truss, or pulled dead straight."""
    legs = len(corners) - 1
    for i in range(legs):
        idx, along, wind = st["ways"][corners[i], corners[i + 1]]
        s = along + i
        wave = st["bounce"] * np.sin(np.pi * s / legs * 2)  # the curls bunch up and spread as it bounces
        coil = (turns * (s + 0.35 * wave) + wind + slip) % 1.0 < 0.30
        tight = np.abs((wind - 0.125 + 0.5) % 1.0 - 0.5) < 0.13 + 0.06 * (1 - curl)
        line = np.where(coil, curl, 0) + np.where(tight, 1 - curl, 0)
        rgb[idx] = np.maximum(rgb[idx], colour * (line * bright)[:, None])


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, ways = st["hero"], st["ways"]
    s = st["score"].follow(f, h)
    beats, ear = f.dt / s.span, s.ear
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(phone=REST, leap=99.0, digit=0, bounce=0.0, speed=0.0, n=0)
        st["glow"][:] = st["red"][:] = 0
    second = s.drops >= 2
    calm = s.calm > 4 and s.since > 12
    scene = ((3, 0, 2, 1) if second else (0, 1, 2, 3))[s.scene % 4] if s.drops and not calm else -1
    count = ear.beats - s._began

    # --- the number, a key for each stab --------------------------------------------
    st["wait"] += beats
    st["glow"] *= np.exp(-beats / 3.0)
    st["red"] *= np.exp(-beats / 0.8)
    if h.note and st["wait"] > 0.4 or st["wait"] > 2 and ear.beat:
        key = NUMBER[st["digit"] % len(NUMBER)]
        st["digit"] += 1
        st["wait"] = 0.0
        st["glow"][key] = st["red"][key] = 1.0
        st["talk"] ^= 1
        st["said"][st["talk"]] = 1.0
        st["speed"] += 2.0 * (1 if st["digit"] % 2 else -1)
    st["said"] *= np.exp(-beats / 0.7)

    # --- where the handset is -------------------------------------------------------
    st["leap"] += beats
    go = s.drop or f.pad["leap"].pressed
    if scene == 0 and ear.beat and count % 4 == 0 and st["leap"] > 1.5:
        go = True
    if go:
        st["from"], st["n"] = st["phone"], st["n"] + 1
        st["phone"], st["leap"] = LEAPS[(st["n"] - 1) % len(LEAPS)], 0.0
        st["speed"] += 9.0
        if s.drop:  # every key at once
            st["red"][:] = st["glow"][:] = 1.0
    elif scene == 2 and ear.beat and count % 2 == 0:
        st["n"] += 1
        st["phone"], st["leap"] = SWING[st["n"] % 4], 0.0
        st["speed"] += 5.0
    elif calm:
        st["phone"] = FLOOR
    elif scene in (1, -1) and st["leap"] > 8 or f.pad["hang up"].held:
        st["phone"] = REST
    # The cord is a spring, and kicks flick it
    if ear.kick:
        st["speed"] += 2.5
    step = min(beats, 0.25)
    st["speed"] += (-14 * st["bounce"] - 1.5 * st["speed"]) * step
    st["bounce"] = float(np.clip(st["bounce"] + st["speed"] * step * 0.7, -1.2, 1.2))
    st["tone"] += beats

    # --- the keypad ------------------------------------------------------------------
    big = 1.0 if scene == 1 else 0.7 if scene in (0, 2, 3) else 0.85
    faint = 0.17 if scene != 1 else 0.20 + 0.12 * ear.thump
    for i, idx in enumerate(st["keys"]):
        red, glow = float(st["red"][i]), float(st["glow"][i])
        tone = c["red"] * min(1.0, 1.5 * red) if red > 0.3 else c["beige"] * faint * (1 - glow) + c["teal"] * (0.7 * glow)
        rgb[idx] = tone * (big * alive * k["keys"])
    if scene == 1:  # dialling big: the key just pressed pushes its whole post
        key = NUMBER[(st["digit"] - 1) % len(NUMBER)]
        post = ((1, 3), (5, 7), (4, 6))[(key - 1) % 3] if key else (1, 5)
        idx, along, wind = ways[post]
        push = float(st["red"][key])
        rgb[idx] = np.maximum(rgb[idx], c["red"] * (0.9 * push * alive * (np.abs(along - 0.5) < 0.5 * push))[:, None])

    # --- the cord ---------------------------------------------------------------------
    leap = st["leap"]
    snap = float(np.exp(-max(0.0, leap - 1.0) / 0.35)) if leap < 6 else 0.0  # 1 is dead straight
    end = st["phone"][1] if st["phone"] != REST else 7
    route = _path(HOOK, end)
    cord = c["red"] if second else c["teal"]
    colour = cord + ((c["cream"] if second else c["red"]) - cord) * min(1.0, 1.6 * snap)
    bright = alive * k["cord"] * (0.42 + 0.35 * ear.thump * s.drive + 0.6 * snap) * (0.55 if calm else 1.0)
    if scene == 3:  # the wire between two people, and each word runs along it
        for a, b in ((3, 2), (5, 4)):
            idx, along, wind = ways[a, b]
            word = 1 - st["said"][st["talk"]]
            at = word if st["talk"] else 1 - word
            tight = np.abs((wind - 0.125 + 0.5) % 1.0 - 0.5) < 0.13
            rgb[idx] = np.maximum(rgb[idx], cord * (tight * 0.45 * alive)[:, None])
            rgb[idx] += c["cream"] * ((np.abs(along - at) < 0.12) * 0.9 * alive * (word < 0.95))[:, None]
    else:
        _cord(st, rgb, route, 1 - snap, k["curls"], 0.0, colour, bright)
    rgb *= s.light

    # --- the handset, on top ------------------------------------------------------------
    show = s.hero_light * alive
    body = c["red"] if second and scene != 3 else c["beige"]
    if scene == 3:  # across the cube from each other, talking in turn
        for who, edge in enumerate(((1, 3), (4, 6))):
            said = float(st["said"][who])
            tone = c["red"] if who else c["beige"]
            _handset(st, rgb, edge, (0.25 + 0.9 * said, 0.25 + 0.4 * said), 0.3 + 0.4 * said, tone * show, 0.125)
    else:
        ends, bar = (0.8, 0.8), 0.5
        if calm:  # engaged: one end hums, a beat on and a beat off
            hum = 0.25 + 0.5 * float(st["tone"] % 2 < 1)
            ends, bar = (hum, 0.2), 0.15
        elif not s.drops:  # ring ring, then a gap
            ring = st["tone"] % 8
            shake = ring < 1.5 or 2 <= ring < 3.5
            left = float(st["tone"] * 2 % 1 < 0.5)
            ends = (0.35 + 0.6 * left, 0.95 - 0.6 * left) if shake else (0.35, 0.35)
            bar = 0.55 if shake else 0.25
        flash = np.exp(-leap / 0.7) if scene >= 0 else 0.0
        tone = body + (c["cream"] - body) * (0.7 * flash)
        if leap < 1.2 and scene == 0:  # a ghost of where it was
            _handset(st, rgb, st["from"], (0.35 * (1 - leap / 1.2),) * 2, 0.0, body * show, 0.125, True)
        _handset(st, rgb, st["phone"], ends, bar, tone * show, 0.125)
    f.light("leap", c["red"], 0.2 + 0.8 * snap)
