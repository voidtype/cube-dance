"""The ascent of shapes. A stooped triangle, three blocks of tobacco orange, limps round the front frame. As the
tune fills out others fall in behind it: a square, a pentagon, each with a block more, a brighter mustard and a
better strut, until five of them hustle round in a queue. The bass puffs their chests out and the snare turns heads.

Before a drop the queue thins to the lone triangle. The drop is the first true circle: a cream wheel as tall as
the cube rolls through and knocks the queue flying. Then it spins on the spot, and later two wheels pass through
each other. In a breakdown the shapes only dream of it, a faint brown ring that breathes.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Huxley Hustle", "artist": "Opiuo", "bpm": 182.0, "seconds": 342}
SWATCHES = {"tobacco": "#8a3404", "rust": "#ff5a00", "mustard": "#ffb000", "lemon": "#ffe23a", "cream": "#fff0d2"}
SIDES = (3, 4, 5, 6, 7)
STRIDE = (2.0, 2.0, 1.0, 1.0, 0.5)  # beats to a step: the triangle limps, the last one glides
PACE, BLOCK = 0.11, 0.115           # edges a beat, edges a block


def setup(cube):
    g = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (g.x, g.y, g.z))
    flat = np.abs(y) >= np.abs(x)
    loop = np.where(flat, np.where(y < 0, (x + 1) / 2, 2 + (1 - x) / 2), np.where(x > 0, 1 + (y + 1) / 2, 3 + (1 - y) / 2))
    face = np.flatnonzero(np.abs(z) > 0.66)  # the front frame, and a dimmer twin behind it
    side = np.abs(z) <= 0.66
    starts = np.cumsum([0] + [n * BLOCK + 0.19 for n in SIDES[:-1]])
    return {"hero": Hero("bass"), "score": Score(), "face": face, "u": loop[face].astype(np.float32), "x": x[face], "y": y[face],
            "near": np.where(z[face] > 0, 1.0, 0.55).astype(np.float32), "low": side & (y < 0), "high": side & (y > 0),
            "starts": starts, "fling": cube.rng.uniform(-1.6, 1.6, (len(SIDES), 7)), "walk": 0.0, "count": 1.0, "loose": 0.0,
            "rms": 0.0, "peak": 0.58, "wheel": 0.0, "roll": 0.0, "act": 0, "rolling": False, "spin": 0.0}


def render(f, rgb):
    q, c, h = f.state, f.colour, f.state["hero"]
    s = q["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        q.update(loose=0.0, wheel=0.0, rolling=False)
    alive, drive = min(1.0, 4 * f.energy), s.drive
    ease = lambda beats: 1 - np.exp(-b / beats)
    wave = f.audio.wave
    now = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.3 * f.energy
    q["rms"] += (now - q["rms"]) * (1 - np.exp(-f.dt / 0.5))
    q["peak"] = max(q["rms"], q["peak"] * np.exp(-f.dt / 400), 0.58)
    hush = float(np.clip((s.togo - 1) / 9, 0, 1)) if s.togo < 90 else 1.0

    # The circle turns up at a drop, and stays wherever the tune is at its very loudest
    want = s.since < 32 or drive > 0.6 and (s.storm > 0.8 or q["rms"] > (0.72 if q["rolling"] else 0.86) * q["peak"])
    if s.drop or want and not q["rolling"]:
        q["roll"], q["loose"] = 0.0, 1.0
        q["act"] += 1
    q["rolling"] = want
    q["wheel"] += (float(want) - q["wheel"]) * ease(0.15 if want else 2.0)
    q["roll"] += b
    q["loose"] *= np.exp(-b / 5)

    # --- the queue ---------------------------------------------------------------------
    q["walk"] += b * (0.45 + 0.55 * drive) * alive
    many = min(5.0, 1 + s.opened / 24) if drive > 0.4 else 2.0
    many = 1 + (many - 1) * hush
    q["count"] += (many - q["count"]) * ease(1.0)
    u, near, face = q["u"], q["near"], q["face"]
    rust, mustard, lemon, cream = (np.zeros(len(face), np.float32) for _ in range(4))
    puff = float(0.52 + 0.30 * h.level)  # how much of its slot a block fills
    lit = float(alive) * (0.55 + 0.35 * drive + 0.35 * ear.thump * drive) * (0.45 + 0.55 * hush) * (1 - 0.35 * q["wheel"])
    lit, loose = float(lit), float(q["loose"])  # plain floats keep the arrays small and quick
    lap = 2 if drive > 0.4 and q["rms"] > 0.4 * q["peak"] and q["count"] < 3.05 and hush > 0.9 else 4  # a short queue has a twin across from it
    for i, (n, stride) in enumerate(zip(SIDES, STRIDE)):
        here = float(min(1.0, q["count"] - i))
        if here <= 0.05:
            break
        t = q["walk"] / stride + 0.5 * (i == 1)
        step = np.floor(t) + min(1.0, (t % 1.0) * 1.9) ** 2 * (3 - 2 * min(1.0, (t % 1.0) * 1.9))
        head = float(PACE * stride * step - q["starts"][i])
        if q["loose"] > 0.03:  # knocked flying, each block its own way
            on = np.zeros(len(face), bool)
            for k in range(n):
                on |= (head - k * BLOCK + loose * float(q["fling"][i, k]) - u) % lap < BLOCK * puff
        else:
            behind = (head - u) % lap
            on = (behind < n * BLOCK) & (behind % BLOCK < BLOCK * puff)
        tone = on * (lit * here)
        (rust if i == 0 else mustard if i < 3 else lemon)[:] += tone
        if ear.crack > 0.3 and drive > 0.4 and i == s.ear.beats % max(1, int(q["count"])):
            cream += tone * ear.crack  # one of them turns its head
    mustard += rust * 0.12

    # --- the circle ---------------------------------------------------------------------
    x, y = q["x"], q["y"]
    if q["wheel"] > 0.02:
        scene = int(q["roll"] // 32) % 3
        if q["act"] >= 3:
            scene = (2, 0, 1)[scene]
        power = float(q["wheel"] * (0.12 + 0.88 * hush) * alive)
        go = q["roll"] % 8 / 8
        spread = float(1.9 - 3.8 * go)
        if scene == 0:  # it rolls through, one way and then back
            spread *= 1 if int(q["roll"] // 8) % 2 else -1
            wheels = ((-spread if q["roll"] < 0 else spread, 1),)
        elif scene == 1:  # on the spot, a little hop on each kick
            wheels = ((0.0, 1),)
        else:  # two, through each other
            wheels = ((spread, 1), (-spread, -1))
        q["spin"] += b * TAU / 10 * (1.5 if scene == 1 else 1.0)
        for at, way in wheels:
            dx, dy = x - at, y - float(0.10 * ear.thump)
            r = np.sqrt(dx * dx + dy * dy)
            turn = (np.arctan2(dy, dx) * 5 / TAU + float(way * (q["spin"] if scene == 1 else -at * 5 / TAU))) % 1.0
            tyre = (np.abs(r - 0.98) < 0.15 + 0.05 * h.level) & (turn < 0.74)
            hub = (r < 0.80) & (np.abs(turn - 0.37) < 0.16)
            hide = 1 - 0.85 * power * (r < 1.18)
            rust *= hide
            mustard *= hide
            lemon *= hide
            cream += tyre * power * (0.75 + 0.35 * ear.thump)
            mustard += hub * power * (0.5 + 0.4 * h.level)
    elif drive < 0.4:  # a dream of it
        r = np.sqrt(x * x + y * y)
        ring = np.abs(r - 0.93 - 0.14 * np.sin(q["walk"] * TAU / 16)) < 0.07
        rust += ring * (0.18 + 0.35 * h.level) * alive * (0.3 + 0.7 * hush)

    out = np.multiply.outer(rust * near, c["rust"])
    out += np.multiply.outer(mustard * near, c["mustard"])
    out += np.multiply.outer(lemon * near, c["lemon"])
    out += np.multiply.outer(cream * near, c["cream"])
    rgb[face] += out
    # The pavement: kick below, snare above, on the rails that run away from the crowd
    rgb[q["low"]] += c["tobacco"] * (ear.thump * drive * alive * hush * 1.0)
    rgb[q["high"]] += c["mustard"] * (ear.crack * drive * alive * hush * 0.6)
    rgb *= max(s.light, 0.7 * s.hero_light)
