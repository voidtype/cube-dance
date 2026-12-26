"""A smoke alarm nobody will get up for. One red pinprick on the front beam blinks and chirps
while a charcoal ceiling of smoke comes down the posts, a hand's width for every word from the MC,
eating the pale grey lines as it goes. Only a knee-high strip of clear air is left, lit dirty
orange from under a door, with the shadow of two feet shuffling about in it. Every eight bars
someone flaps a tea towel and the ceiling jumps back up. The drop kicks the
door in: a hard white wedge splits the smoke, as wide as the bass is loud, and what's left rolls
up the walls in curls with a burning edge. Each new kick at the door comes from another angle,
and from the third drop the whole smoke bank has caught the alarm's red.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Smoke", "artist": "Skrillex/ISOxo/Cristale/TeeZandos", "bpm": 145, "seconds": 150}
SWATCHES = {"alarm": "#ff0008", "grey": "#9fb0c4", "smoke": "#4a4f63", "door": "#ff5a08", "day": "#fff8ea"}
ANGLES = (0.0, 0.8, 1.571, -0.8)    # which way the wedge splits the smoke
KNEE = -0.78


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    f, b = np.flatnonzero(p[:, 2] > 0.8), np.flatnonzero(p[:, 2] <= 0.8)
    x, y, z = p[f].T
    return {"hero": Hero("voice", 250, 1400), "bass": Hero("bass"), "score": Score(), "at": Place(cube),
            "f": f, "b": b, "x": x, "y": y, "bx": p[b, 0], "by": p[b, 1], "bz": p[b, 2],
            "lane": cube.rng.random(len(cube.runs))[np.repeat(np.arange(len(cube.runs)), [r.stop - r.start for r in cube.runs])][f]
            if sum(r.stop - r.start for r in cube.runs) == cube.n else np.zeros(len(f)),
            "top": y > 1.0, "post": np.abs(x) > 0.95,
            "lid": 1.0, "to": 1.0, "clock": 0.0, "chirp": 9.0, "wide": 0.0, "angle": 0.0, "kicks": 0,
            "feet": 0.3, "feet_to": 0.3, "climb": 0.0, "boot": 0.0}


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    low = m["bass"].hear(f.audio, ear, f.dt, s.span)
    alive = max(0.2, min(1.0, 3 * f.energy))
    x, y = m["x"], m["y"]
    was = m["clock"]
    m["clock"] += step
    clock = m["clock"]
    m["chirp"] += step
    if int(clock / 4) != int(was / 4):
        m["chirp"] = 0.0
    if int(clock / 32) != int(was / 32):  # somebody flaps a tea towel at it
        m["to"] = 1.0
    if f.discontinuity:
        m["lid"], m["to"], m["wide"] = 0.7, 0.7, 0.0
    storm = s.storm > 0.5 and s.drops > 0
    if s.drop:
        m["wide"], m["boot"], m["to"], m["chirp"] = 0.0, 1.0, 1.0, 0.0
        m["angle"] = ANGLES[(s.drops - 1) % 4]
    out = np.zeros((len(x), 3), np.float32)
    # Slow billows, two waves crossing
    billow = 0.5 + 0.5 * np.sin(3.1 * x + 0.5 * clock) * np.sin(2.3 * y - 0.31 * clock + 1.7 * x)

    if storm:
        # --- the door is in
        angle = ANGLES[(s.drops - 1 + s.scene) % 4]
        m["angle"] += (angle - m["angle"]) * (1 - np.exp(-step / 0.3))
        m["boot"] *= np.exp(-step / 1.5)
        want = 0.14 + 0.22 * low.level + 0.34 * ear.thump + 0.40 * m["boot"]
        m["wide"] += (want - m["wide"]) * (1 - np.exp(-step / (0.16 if want > m["wide"] else 0.45)))
        off = np.abs(x * np.cos(m["angle"]) + y * np.sin(m["angle"]))
        gone = off - m["wide"]
        beam = np.clip(0.5 - gone / 0.04, 0, 1)
        m["climb"] += step * (0.14 + 0.3 * ear.rumble)
        # The halves roll up: bands that climb the posts and curl outward along the beams
        roll = y + 0.8 * np.abs(x) + 0.16 * np.sin(5 * y - 2.2 * clock) + 0.1 * m["lane"]
        curl = np.clip((0.27 - (roll - m["climb"]) % 0.72) / 0.05, 0, 1) * (1 - beam)
        burning = np.clip(1.4 - np.abs(gone - 0.09) / 0.07, 0, 1) * (1 - beam)
        bank = c["alarm"] if s.drops >= 3 else c["grey"] * 0.75
        out += (curl * (0.55 + 0.45 * billow))[:, None] * bank
        out += (burning * 0.9)[:, None] * c["door"]
        out += (beam * (0.62 + 0.38 * ear.thump))[:, None] * c["day"]
        back = np.abs(m["bx"] * np.cos(m["angle"]) + m["by"] * np.sin(m["angle"])) < m["wide"] * (0.6 + 0.3 * m["bz"])
        rgb[m["b"]] = (back * 0.2)[:, None] * c["day"]
    else:
        # --- the ceiling comes down
        if h.note:
            m["to"] = max(KNEE + 0.12, m["to"] - 0.07)
            m["feet_to"] = 0.75 * np.sin(2.4 * (m["kicks"] + 1))
            m["kicks"] += 1
        elif h.held < 0.08:
            m["to"] = min(1.0, m["to"] + 0.03 * step)
        m["lid"] += (m["to"] - m["lid"]) * (1 - np.exp(-step / 0.35))
        m["feet"] += (m["feet_to"] - m["feet"]) * (1 - np.exp(-step / 0.25))
        lid = m["lid"] + 0.07 * np.sin(4 * x + 0.8 * clock) + 0.04 * np.sin(23 * m["lane"] - 1.3 * clock)
        smoke = np.clip((y - lid) / 0.04 + 0.5, 0, 1)
        belly = np.clip(1.4 - np.abs(y - lid) / 0.07, 0, 1)
        strip = np.clip((KNEE - y) / 0.03 + 0.5, 0, 1)
        feet = np.minimum(np.abs(x - m["feet"] + 0.2), np.abs(x - m["feet"] - 0.2))
        lit = strip * np.clip((feet - 0.09) / 0.04, 0, 1)
        lines = (1 - smoke) * (1 - strip) * m["post"]
        out += (smoke * np.square(billow) * (0.75 + 0.25 * ear.thump * s.drive))[:, None] * c["smoke"]
        out += (lines * 0.34 * alive)[:, None] * c["grey"]
        out += (belly * (0.45 + 0.55 * h.level))[:, None] * c["grey"]
        out += (lit * (0.34 + 0.66 * h.level) * alive)[:, None] * c["door"]
        # A few back lines so the room has depth
        rgb[m["b"]] = ((m["by"] < m["lid"]) * (np.abs(m["bx"]) > 1.2) * (m["bz"] < -1.2) * 0.12 * alive)[:, None] * c["grey"]
    rgb *= s.light
    out *= s.light
    # --- the alarm, over everything: a pinprick, and a chirp that runs out along the beam
    away = np.abs(x) + 6 * np.maximum(0, 1.05 - y)
    age = m["chirp"]
    pin = np.clip((0.11 - away) / 0.03, 0, 1) * (0.35 + 0.65 * np.exp(-age / 0.7))
    ring = np.clip(1.3 - np.abs(away - 0.15 - 1.5 * age) / 0.06, 0, 1) * max(0.0, 1 - age / 0.9)
    red = np.minimum(1, pin + ring) * max(s.hero_light, 0.35)
    out *= (1 - np.clip((0.2 - away) / 0.03, 0, 1))[:, None]
    out += red[:, None] * c["alarm"]
    rgb[m["f"]] = out
