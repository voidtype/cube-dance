"""The chilli eater. The front of the cube is a big square bald head: two white slots for eyes in the top rail, a row
of teeth in the bottom one that clamps shut on every kick. A flush starts at the collar and climbs a finger's width
each round, salmon, then brick, then beetroot. Beads of sweat pop out along its edge and roll down the posts, and at
the end of a round a green chilli slides along the jaw and into the mouth.

The sax is what he won't say out loud: a brass lump that wriggles up and down both cheeks with the tune. For the long
breakdown he holds his breath, brimful of crimson, not blinking. At the drop the steam goes from both ears, flat and
white on all four posts, then puffs again on the claps. Between rounds the heat changes: it seesaws from cheek to
cheek, or climbs him in rungs. From the second drop on his eyes roll.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Man With The Red Face - Original Club Mix", "artist": "Mark Knight, Funkagenda", "bpm": 127,
        "seconds": 635}
SWATCHES = {"salmon": "#ff7850", "brick": "#ff1a04", "beet": "#d40030", "brass": "#ffbe28", "white": "#fff4e4",
            "sweat": "#8fe6ff", "chilli": "#48ff18"}
BEADS = 8


def setup(cube):
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    front = z > 1.0
    post = np.abs(x) > 1.0
    return {
        "hero": Hero("lead", 280, 1100), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
        "front": front, "face": front.astype(np.float32), "rest": (~front).astype(np.float32),
        "cheek": np.flatnonzero(front & post), "jaw": np.flatnonzero(front & (y < -1.0)),
        "brow": np.flatnonzero(front & (y > 1.0) & (np.abs(x) < 1.0)),
        "posts": np.flatnonzero(post & (np.abs(z) > 1.0)), "floor": np.flatnonzero(~front & (y < -1.0)),
        "rng": cube.rng, "flush": -1.2, "bite": 0.0, "side": 1.0, "rock": 0.0, "climb": 0.0, "tune": 0.0,
        "steam": 9.0, "blast": 0.0, "wag": 0.0, "look": 0.0, "count": 0, "blink": 9.0, "brim": 0.0,
        "bead": np.zeros((BEADS, 4)), "next": 0,  # which side, front or back, height, speed
        "roll": 0.0,
    }


def sweat(st, top):
    k, rng = st["next"], st["rng"]
    st["bead"][k] = (rng.choice((-1.0, 1.0)), 1.0 if rng.random() < 0.75 else -1.0, top, 0.05)
    st["next"] = (k + 1) % BEADS


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    x, y, z = st["x"], st["y"], st["z"]
    if f.discontinuity:
        st.update(count=0, steam=9.0, blast=0.0)
        st["bead"][:, 2] = -9.0
    storm = float(s.storm) if s.drops else 0.0
    party = storm > 0.5
    if s.drop:
        st.update(count=0, steam=0.0, blast=1.0)
    if ear.beat:
        st["count"] += 1
        st["side"] = -st["side"]
    if ear.kick or ear.beat and s.drive > 0.6:
        st["bite"] = 1.0
    if ear.snap:
        st["wag"] = 1.0
        if party and st["steam"] > 3.5:
            st["steam"], st["blast"] = 0.0, 0.0
        if st["rng"].random() < 0.35 + 0.6 * storm:
            sweat(st, float(np.clip(st["flush"], -0.6, 1.2)))
        if st["blink"] > 12 and s.drive > 0.5:
            st["blink"] = 0.0
    st["blink"] += step
    st["steam"] += step
    st["bite"] *= np.exp(-step / 0.35)
    st["wag"] *= np.exp(-step / 0.3)
    st["rock"] += (st["side"] - st["rock"]) * (1 - np.exp(-step / 0.18))
    st["climb"] += step / 4
    st["roll"] += step / 8
    st["tune"] += ((h.pitch * 1.9 - 0.95) - st["tune"]) * (1 - np.exp(-step / 0.12))
    st["look"] += ((h.pitch - 0.5) * h.shine - st["look"]) * (1 - np.exp(-step / 0.5))
    breath = 1.0 if s.calm > 6 else 0.0
    st["brim"] += (breath - st["brim"]) * (1 - np.exp(-step / 10))
    bite, brim = float(st["bite"]), float(st["brim"])

    # How far up the flush has come: a step each round
    rounds = st["count"] // 32
    if s.drops:
        goal = 0.10 + 0.15 * min(s.drops, 3) + 0.13 * min(rounds, 6)
    else:
        goal = -0.85 + 0.17 * min(rounds, 8)
    goal = goal + (1.5 - goal) * brim
    st["flush"] += (goal - st["flush"]) * (1 - np.exp(-step / 2.0))
    top = st["flush"] + 0.13 * bite * s.drive
    scene = (s.scene + s.drops) % 3 if party else 0
    line = np.full(len(x), top, np.float32)
    if scene == 1:  # from cheek to cheek
        line += (0.42 * float(st["rock"]) * np.clip(x, -1, 1)).astype(np.float32)

    # The face, filled to the line with a hot rim
    red = np.clip((line - y) * 16, 0, 1)
    if scene == 2:  # rungs of heat climbing him
        red = red * (0.12 + 0.88 * ((y * 1.25 - st["climb"] * 1.25) % 1.0 < 0.62))
    rim = np.clip(1.6 - np.abs(y - line) / 0.05, 0, 1)
    body = (0.58 + 0.22 * storm + 0.30 * bite * s.drive) * (1 - 0.45 * h.shine * (1 - storm)) * (1 - 0.35 * brim)
    slow = 0.85 + 0.15 * np.sin(st["roll"] * 2 * np.pi)
    glow = st["face"] * (0.09 + red * float(body * slow))
    # The back of his neck: a collar of the same heat behind the line
    band = np.clip((y - line + 0.60) * 10, 0, 1) * red
    glow += st["rest"] * band * float(0.20 + 0.30 * storm * bite + 0.15 * storm)
    # The bass simmers along the floor
    i = st["floor"]
    pot = (z[i] * 0.8 + x[i] * 0.4 - st["climb"]) % 1.0 < 0.45
    glow[i] += pot * float(0.55 * ear.rumble * s.drive)
    heat = float(np.clip((st["flush"] + 1.1) / 1.0, 0, 2))
    tone = c["salmon"] + (c["brick"] - c["salmon"]) * min(heat, 1.0) + (c["beet"] - c["brick"]) * max(heat - 1.0, 0.0)
    rgb += glow[:, None] * tone.astype(np.float32)
    rgb += (rim * st["face"] * float(0.35 + 0.45 * bite))[:, None] * c["salmon"]

    # Teeth clamp on the kick, and the chilli of the round slides in
    i = st["jaw"]
    ajar = 0.10 + 0.16 * (1 - bite)
    wide = np.abs(x[i])
    mouth = wide < 0.80
    teeth = mouth & (np.abs(y[i] + 1.18) > ajar - 0.05) & ((x[i] * 5.0) % 1.0 < 0.8)
    rgb[i] *= 1 - 0.92 * mouth[:, None]
    rgb[i] += (teeth * float(0.35 + 0.6 * bite * s.drive))[:, None] * c["white"]
    left = 32 - st["count"] % 32 - f.audio.beat
    if left < 6 and s.drive > 0.4 and st["count"] > 8:
        spot = 1.3 * np.clip((left - 1) / 5, 0, 1)
        pod = np.clip(1.5 - np.abs(x[i] - float(spot)) / 0.20, 0, 1)
        rgb[i] = rgb[i] * (1 - pod[:, None]) + pod[:, None] * c["chilli"]

    # Eyes: two white slots, rolling later on
    i = st["brow"]
    shut = st["blink"] < 0.35 and brim < 0.3
    look = 0.16 * float(st["look"])
    if s.drops > 1 and party:
        look = 0.22 * float(np.sin(st["climb"] * np.pi))
    half = 0.17 + 0.05 * storm + 0.05 * brim
    eye = np.abs(np.abs(x[i] - look) - 0.52) < half
    rgb[i] *= 1 - 0.9 * (np.abs(np.abs(x[i]) - 0.52) < 0.42)[:, None]
    rgb[i] += (eye * (0.06 if shut else 0.85))[:, None] * c["white"]

    # Steam from the ears, a flat jet that swells and lifts as it thins
    age = st["steam"]
    if age < 4:
        big = 1.0 if st["blast"] else 0.5
        lift = 0.30 + 0.16 * age
        thick = big * (0.22 + 0.75 * (1 - np.exp(-age / 0.8)))
        i = st["posts"]
        puff = np.clip((thick - np.abs(y[i] - lift)) * 9, 0, 1) * float(np.exp(-age / (1.6 if big == 1 else 0.7)))
        if age > 0.5:
            puff = puff * ((y[i] * 4 - age * 1.5) % 1.0 < max(0.4, 1.2 - 0.3 * age))
        rgb[i] = rgb[i] * (1 - puff[:, None]) + puff[:, None] * c["white"]
        if big == 1:
            i = st["brow"]
            rgb[i] += (np.abs(x[i]) > 1 - age)[:, None] * c["white"] * float(np.exp(-age / 1.2))

    # Sweat
    bead = st["bead"]
    bead[:, 3] += step * 0.10
    bead[:, 2] -= bead[:, 3] * step
    i = st["posts"]
    wet = np.zeros(len(i), np.float32)
    for sx, sz, at, _ in bead.tolist():
        if at > -1.0:
            d = y[i] - at
            wet = np.maximum(wet, ((d > -0.07) & (d < 0.10) & (x[i] * sx > 0) & (z[i] * sz > 0)))
    rgb[i] = rgb[i] * (1 - wet[:, None]) + wet[:, None] * c["sweat"]
    hush = 0.3 * float(np.clip(1 - s.togo / 16, 0, 1)) if s.togo < 90 else 0.0
    rgb *= float(s.light) * (1 - hush)

    # The sax, in both cheeks
    i = st["cheek"]
    d = np.abs(y[i] - float(st["tune"]) - 0.10 * np.sin(4 * x[i] * st["wag"]))
    lump = np.clip(1.6 - d / (0.16 + 0.12 * float(h.level)), 0, 1) * float(h.shine * (0.45 + 0.55 * h.level) * s.hero_light)
    rgb[i] = rgb[i] * (1 - lump[:, None]) + lump[:, None] * c["brass"]
    np.clip(rgb, 0, 1, out=rgb)
