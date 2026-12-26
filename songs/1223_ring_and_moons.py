"""A planet's ring with two moons for bullies. A neat band of small lilac dots runs round the front square, pinched by
two hard iron-grey balls, one leaning in from inside and one from outside. On every snare one of them barges in and the
dots pile up violet on both sides of the dent. On the drop the dots turn together, braid into a thick violet rope that
winds round the whole frame with the growl, and fling both moons out through the corners to the back. They come charging
round again, and get thrown again. The second time the rope runs the other way, split in two, with a hot-pink strand.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bullying", "artist": "Waeys, Was A Be", "bpm": 174.0, "seconds": 240}
SWATCHES = {"lilac": "#b48cff", "violet": "#6a08ff", "iron": "#8c949c", "pink": "#ff1478", "dusk": "#1c0a50"}
LAP, DOTS = 10.4, 32
CORNERS = (1.3, 3.9, 6.5, 9.1)   # metres round the square, clockwise from the middle of the top


def gap(a, b):
    """Signed metres round the square from b to a, the short way."""
    return (a - b + LAP / 2) % LAP - LAP / 2


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    rail = np.abs(x) < 1.0
    # Clockwise round the square seen from the front, from the middle of the top rail. Depth rails take their corner's.
    way = np.where(rail & (np.abs(z) > 0.98), np.where(y > 0, np.abs(x), 5.2 - np.abs(x)),
                   np.where(np.abs(z) > 0.98, 2.6 - y, np.where(y > 0, 1.3, 3.9)))
    way = np.where(x > 0, way, LAP - way) % LAP
    way = way.astype(np.float32)
    # The road out for a flung moon: from a front corner, down the depth rail, then both ways along the back square
    deep, side, out = (1.3 - z), np.abs(z) <= 0.98, {}
    for corner in CORNERS:
        d = np.abs(gap(way, corner))
        road = np.where(side | (deep < 0.32), np.where(d < 0.33, deep, 99.0), 2.6 + d)
        out[corner] = road.astype(np.float32)
    return {"hero": Hero("bass", 60, 300), "score": Score(), "at": Place(cube), "way": way, "road": out,
            "deep": 1.3 - z, "front": np.flatnonzero(z > 0.98),
            "spin": 0.0, "wind": 0.0, "moon": [2.6, 7.8], "lean": [0.0, 0.0], "turn": 0, "n": 0,
            "flung": [], "braid": 0.0, "swell": 0.0}


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["flung"].clear()
        m["n"] = 0
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))
    alive, go, way = min(1.0, 3 * f.energy), s.drive, m["way"]
    big = s.storm > 0.4 or go > 0.8 and s.drops > 0
    late = s.drops >= 2
    flip = -1.0 if late else 1.0
    scene = s.scene % 4 if big else -1

    if s.drop:
        m["n"] = 0
        m["flung"] = [[corner, 0.0] for corner in CORNERS]
    elif ear.beat:
        m["n"] += 1
    if ear.snap or s.drop:
        m["turn"] ^= 1
        m["lean"][m["turn"]] = 1.0
        if big and not s.drop:                     # barged in, and thrown out through the nearest corners
            at = (1.3, 6.5) if m["turn"] else (9.1, 3.9)
            m["flung"] = m["flung"][-4:] + [[one, 0.0] for one in at]
    m["lean"] = [ease(v, 0.0, 0.9 if big else 0.6) for v in m["lean"]]
    m["braid"] = ease(m["braid"], float(big), 0.3)
    m["swell"] = 1.0 if ear.kick else ease(m["swell"], 0.0, 0.6)
    m["spin"] = (m["spin"] + flip * beats * (0.16 + 0.4 * go + (1.2 if scene == 1 else 0.0))) % LAP
    m["wind"] += flip * beats * (0.35 + 0.9 * h.level) * (1.5 if scene == 3 else 1.0)
    pace = (1.7 if big else 0.22) * (0.5 + go)
    m["moon"] = [(m["moon"][0] - flip * beats * pace) % LAP, (m["moon"][1] - flip * beats * pace) % LAP]

    # --- the braid: strands wound round every edge, thick near the crowd, swelling to the back on the kick
    if m["braid"] > 0.01:
        reach = 1.05 + 1.0 * h.level + 0.9 * m["swell"]
        near = m["deep"] < reach
        half = np.where(way < LAP / 2, 1.0, -1.0) if late or scene == 2 else 1.0   # split in two, running to the floor
        turn = 2 * np.pi * 5 * way / LAP + 2.4 * m["deep"]
        one = np.sin(turn - 2 * np.pi * m["wind"] * half)
        two = np.sin(-turn + 0.8 - 2 * np.pi * 0.7 * m["wind"] * half)
        fat = 0.35 - 0.55 * h.level
        a, b = near & (one > fat), near & (two > 0.62)
        power = m["braid"] * alive * (0.55 + 0.5 * h.level + 0.2 * m["swell"])
        rgb[a & ~b] += c["violet"] * np.float32(power)
        rgb[b] += c["pink" if late else "lilac"] * np.float32(0.95 * power)
    else:
        # The ring's faint shadow on the back of the frame
        shade = (m["deep"] > 1.6) & ((way * 2 - m["spin"]) % 1.0 < 0.3)
        rgb[shade] += c["dusk"] * np.float32(alive * (0.4 + 0.5 * ear.rumble))

    # --- the dots, shoved aside by the moons
    idx = m["front"]
    w = way[idx]
    size = [0.24 + (0.42 if big else 0.52) * v for v in m["lean"]]
    pushed, crowd = w.copy(), np.zeros(len(w), np.float32)
    for at, r, v in zip(m["moon"], size, m["lean"]):
        d = gap(w, at)
        press = np.exp(-np.maximum(np.abs(d) - r, 0) / 0.45)
        pushed -= np.sign(d) * r * press
        crowd = np.maximum(crowd, press * v)
    pitch = LAP / DOTS
    dot = np.abs((pushed - m["spin"]) % pitch - pitch / 2) < 0.075 + 0.03 * ear.thump
    calm = 1 - 0.75 * m["braid"] * (scene != 1)
    lit = 0.75 + 0.35 * ear.thump
    rgb[idx] += (c["lilac"] * (1 - crowd)[:, None] + c["violet"] * (1.4 * crowd)[:, None]) * (dot * lit * calm * alive)[:, None]

    # --- moons on their way out: down the depth rails and on to the back square
    for one in m["flung"]:
        one[1] += beats * 2.6
    m["flung"] = [one for one in m["flung"] if one[1] < 4.6]
    for corner, far in m["flung"]:
        rock = np.flatnonzero(np.abs(m["road"][corner] - far) < 0.30)
        rgb[rock] = c["iron"] * np.float32(alive * (1.1 - 0.12 * far))

    # --- the moons, hard and grey, on top of everything
    for at, r, v in zip(m["moon"], size, m["lean"]):
        d = np.abs(gap(w, at))
        hole, ball = d < r + 0.09, d < r
        rgb[idx[hole]] = 0
        rgb[idx[ball]] = c["iron"] * np.float32((0.55 + 0.55 * v) * alive)
    rgb *= s.light
