"""The game with the four greedy hippos. A flat snout in pink, yellow, green or orange crouches in each bottom
corner with two white eyes, and white marbles skitter round the floor between them. They wake one by one in the
intro; in a breakdown one neck sneaks out while the others blink. At the drop the necks shoot out and chomp on
the beat and marbles vanish by the mouthful: first in pairs while the other two rear back, then head to head along the edges, then rearing up
the posts at marbles on the top square, then all of them after the last one, which keeps getting away.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Stampede - Original Mix", "artist": "Audio", "bpm": 174, "seconds": 295}
SWATCHES = {"pink": "#ff2a8c", "yellow": "#ffc800", "green": "#22dd3c", "orange": "#ff5200", "marble": "#f4f6ff"}
NAMES = ("pink", "yellow", "green", "orange")
CORNERS = ((-1, 1), (1, 1), (1, -1), (-1, -1))  # x and z signs, going round
SIDE = 2.7
MARBLES = 14
ROUND, BACK, UP = 0, 1, 2


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32) / 1.35
    side = np.abs(z) >= np.abs(x)
    u = np.where(side, np.where(z > 0, (x + 1) / 2, 2 + (1 - x) / 2), np.where(x > 0, 1 + (1 - z) / 2, 3 + (z + 1) / 2)) % 4
    floor, roof = y < -0.70, y > 0.70
    ways, eyes, body = [], [], []
    for k, (a, b) in enumerate(CORNERS):
        upright = (np.abs(x - a) < 0.32) & (np.abs(z - b) < 0.32)
        there = []
        for way in (1, -1):
            d = ((u - k) * way) % 4 * SIDE
            on = np.flatnonzero(floor & (d < SIDE))
            there.append((on, d[on]))
        on = np.flatnonzero(upright)
        there.append((on, (y[on] + 1) * 1.35))
        ways.append(there)
        body.append(np.flatnonzero(upright & floor))
        p = cube.xyz
        spot = [np.linalg.norm(p - np.array(q), axis=1) < 0.085 for q in
                ((a * 1.35, -1.03, b * 1.17), (a * 1.17, -1.03, b * 1.35), (a * 1.02, -1.0, b * 1.17), (a * 1.17, -1.0, b * 1.02))]
        eyes.append(np.flatnonzero(np.any(spot, axis=0)))
    fl, rf = np.flatnonzero(floor), np.flatnonzero(roof)
    rng = cube.rng
    return {"hero": Hero("drums"), "score": Score(), "ways": ways, "eyes": eyes, "body": body,
            "rings": ((fl, u[fl].astype(np.float32)), (rf, u[rf].astype(np.float32))), "rng": rng,
            "at": rng.random(MARBLES) * 4, "speed": rng.choice((-1, 1), MARBLES) * (0.12 + 0.2 * rng.random(MARBLES)),
            "there": np.ones(MARBLES, bool), "jolt": 0.0, "age": np.full(4, 9.0), "way": np.zeros(4, int),
            "long": np.zeros(4), "gulp": np.full(4, 9.0), "awake": np.zeros(4), "beat": 0, "serve": 0.0,
            "sneak": 0.0, "sneaker": 0, "last": 0.5, "lastv": 1.0, "blink": 0.0, "clash": 9.0, "clash_at": 0.5}


def reach_of(age):
    """How far out a neck is, 0 to 1, this many beats after it shot out."""
    return np.clip(age / 0.16, 0, 1) * np.clip((1.12 - age) / 0.3, 0, 1)


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["age"][:] = 9.0
        m["gulp"][:] = 9.0
        m["there"][:] = True
        m["sneak"] = 0.0
    alive = min(1.0, 4 * f.energy)
    raging = bool(s.drops) and s.storm > 0.45
    song = f.track
    late = s.drops > 1 or bool(song and song.duration and song.elapsed > 0.5 * song.duration)
    scene = (s.scene + 2 * late) % 4 if raging else -1
    calm = not raging and s.drive < 0.4
    m["age"] += beats
    m["gulp"] += beats
    m["clash"] += beats
    m["blink"] = (m["blink"] + beats) % 7.0

    # --- who lunges, and which way -----------------------------------------------------
    if s.drop:
        m["there"][:] = True
        m["beat"], m["sneak"] = 0, 0.0
        m["age"][:], m["way"][:], m["long"][:] = 0.0, ROUND, 2.35  # all four at once
    elif ear.beat and s.drive > 0.3:
        m["beat"] += 1
        n = m["beat"]
        if scene == 0:
            # one pair lunges while the other rears back up its post, ready to go next
            side = BACK if n % 8 > 3 else ROUND
            who, way, far = [n % 2, n % 2 + 2, 1 - n % 2, 3 - n % 2], [side, side, UP, UP], 2.2
        elif scene == 1:  # neighbours butt heads halfway along the edge they share
            who = [0, 1, 2, 3]
            way, far = [ROUND if (k + n) % 2 == 0 else BACK for k in who], 1.32
            m["clash"], m["clash_at"] = 0.0, 0.5 + n % 2
        elif scene == 2:
            who, way, far = ([n % 4, (n + 2) % 4] if late else [n % 4]), [UP, UP], 2.7
        elif scene == 3:  # whoever is nearest goes for the last marble
            near = (m["last"] + 0.35 * np.sign(m["lastv"])) % 4
            k = int(near) if m["lastv"] < 0 else int(near + 1) % 4
            who, way, far = [k, (k + 2) % 4], [ROUND if m["lastv"] < 0 else BACK, UP], 1.9
        else:
            count = 1 + min(3, s.opened // 24)
            who, way, far = ([n // 2 % count] if n % 2 == 0 else []), [ROUND], 0.9 + 0.25 * count
        for k, w in zip(who, way):
            m["age"][k], m["way"][k], m["long"][k] = 0.0, w, 1.5 if w == UP and scene == 0 else far
    out = reach_of(m["age"]) * m["long"]

    # In a breakdown one neck creeps along the floor and gives up
    if calm and alive > 0.3:
        m["sneak"] += beats / 14
        if m["sneak"] > 1:
            m["sneak"], m["sneaker"] = 0.0, (m["sneaker"] + 1) % 4
        k, p = m["sneaker"], m["sneak"]
        creep = 1.9 * min(p / 0.8, 1.0) * np.clip((1 - p) / 0.06, 0, 1)
        if creep > out[k]:
            out[k], m["way"][k] = creep, ROUND

    # --- marbles -------------------------------------------------------------------------
    m["jolt"] = max(m["jolt"] * np.exp(-beats / 0.6), 1.0 * ear.thump * s.drive)
    m["at"] = (m["at"] + m["speed"] * beats * (0.35 + 1.6 * m["jolt"])) % 4
    high = scene == 2
    m["serve"] += beats
    if m["serve"] > (0.45 if raging else 2.0) and not m["there"].all():
        j = int(np.flatnonzero(~m["there"])[0])
        m["serve"], m["there"][j] = 0.0, True
        m["at"][j], m["speed"][j] = m["rng"].random() * 4, -m["speed"][j]
    if scene != 3:
        for k in range(4):
            if 0.08 < m["age"][k] < 0.6 and out[k] > 0.3:
                if m["way"][k] == UP:
                    gap = np.abs((m["at"] - k + 2) % 4 - 2) if high else np.full(MARBLES, 9.0)
                    bite = gap < 0.4
                else:
                    gap = (m["at"] - k) * (1 if m["way"][k] == ROUND else -1) % 4 * SIDE
                    bite = gap < out[k]
                bite &= m["there"]
                if bite.any():
                    m["there"][bite] = False
                    m["gulp"][k] = 0.0
    show = s.hero_light * alive

    # --- the hippos ------------------------------------------------------------------------
    crouch = 1.0 if raging or calm else 0.8
    waking = 4 if s.drops or calm else 1 + min(3, s.opened // 24)
    for k in range(4):
        m["awake"][k] += ((k < waking) - m["awake"][k]) * (1 - np.exp(-beats / 1.0))
        tone, up = c[NAMES[k]], m["awake"][k] * crouch
        shake = 0.0 if not calm else 0.35 * ear.lift * np.sin(TREMBLE * f.t + k)
        full = np.exp(-m["gulp"][k] / 0.5)
        rgb[m["body"][k]] += (tone * (0.30 + 0.25 * raging + 0.25 * ear.thump * s.drive + 0.55 * full + shake) * up * alive) * s.light
        # flat snout, always a little way out along both edges
        for way in (ROUND, BACK):
            on, d = m["ways"][k][way]
            rgb[on] += tone * ((d < 0.62) * (d > 0.3) * 0.55 * up * alive * s.light)[:, None]
        if out[k] > 0.35:
            on, d = m["ways"][k][m["way"][k]]
            tip = out[k]
            neck = (d < tip - 0.5) * (0.65 if raging else 0.42)
            head = ((d >= tip - 0.5) & (d < tip)) * 1.0
            lump = np.abs(d - (tip - 0.5) * (1 - m["gulp"][k] / 0.7)) < 0.16 if m["gulp"][k] < 0.7 else np.zeros(len(d), bool)
            rgb[on] = np.maximum(rgb[on], tone * ((neck + head) * show)[:, None])
            teeth = (np.abs(d - tip + 0.05) < 0.05) * 1.0 + 0.7 * lump
            rgb[on] += c["marble"] * (teeth * show)[:, None]
        if (m["blink"] + 1.7 * k) % 7.0 > 0.3:
            rgb[m["eyes"][k]] = c["marble"] * (0.9 * up * alive * s.light)

    # --- marbles on top of everything -----------------------------------------------------
    on, u = m["rings"][1 if high else 0]
    if scene == 3:  # the last one darts about, faster on every kick
        if ear.beat and m["rng"].random() < 0.3:
            m["lastv"] *= -1
        m["last"] = (m["last"] + m["lastv"] * beats * (0.35 + 0.9 * m["jolt"])) % 4
        d = ((u - m["last"] + 2) % 4 - 2) * SIDE
        wake = np.clip(1 + d * np.sign(m["lastv"]) / 0.9, 0, 1) * (d * m["lastv"] < 0)
        rgb[on] += c["marble"] * ((1.3 * (np.abs(d) < 0.13) + 0.35 * wake**2) * show)[:, None]
    else:
        few = MARBLES if raging else 7 if s.drops or calm else 4 + 3 * min(3, s.opened // 24)
        some = m["at"][:few][m["there"][:few]]
        if len(some):
            gap = np.abs((u[:, None] - some[None].astype(np.float32) + 2) % 4 - 2).min(axis=1) * SIDE
            rgb[on] += c["marble"] * ((gap < 0.075) * 1.1 * show)[:, None]
    if scene == 1 and m["clash"] < 0.8:
        on, u = m["rings"][0]
        gap = np.abs((u - m["clash_at"] + 1) % 2 - 1) * SIDE
        spark = np.abs(gap - 0.9 * max(0.0, m["clash"] - 0.14)) < 0.06
        rgb[on] += c["marble"] * (spark * (m["clash"] > 0.14) * np.exp(-m["clash"] / 0.3) * 1.3 * show)[:, None]


TREMBLE = 38.0
