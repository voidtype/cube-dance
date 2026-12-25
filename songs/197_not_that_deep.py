"""A paddling pool, ankle deep, taken far too seriously.

Four rubber ducks are the hero: every note makes one hop up its post and plop back. In the intro a giant
pink foot, five toes along one edge, dips towards the water, touches it and snatches itself away. In a
breakdown a striped swimming ring floats in the dark, and before a drop a depth gauge swears it's getting
deep. It isn't: the first drop is two big feet stomping about in a puddle, with drops flying up the posts,
then a duck race round the rim. From the second drop on a whale lands on the pool, gets stuck in the frame
and is shoved by every kick, with the ducks riding on top and its tail slapping on the snare. The third time it dives in crooked, nose
down; the fourth time it comes back wearing the swimming ring. Every drop opens on one hard wall of water
thrown up a different side of the cube, and the last one tips the whole pool out from above.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, donut, inside, skin, turned

API = 1
SONG = {"title": "Not that Deep", "artist": "Venjent", "bpm": 172, "seconds": 207}
SWATCHES = {"water": "#00b4e6", "foam": "#d8fbff", "duck": "#ffc800", "beak": "#ff4a00",
            "toe": "#ff3f78", "whale": "#3a22e0", "belly": "#00e0b0"}
RIM = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)], np.float32)
FLOOR = -0.86
THROWN = np.array([(0, 1), (1, 0), (-0.5, 0.5), (0.5, 0.5)], np.float32)  # which way each drop splashes


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    toes = np.zeros(cube.n, np.float32)
    which = np.full(cube.n, -1)
    for i, (a, b) in enumerate(((-1.1, -0.50), (-0.38, -0.12), (0.0, 0.24), (0.36, 0.58), (0.70, 1.1))):
        here = (x > a) & (x < b)
        toes[here], which[here] = 1, i
    tall = np.flatnonzero((np.abs(x) > 0.86) & (np.abs(z) > 0.86))
    quad = [np.flatnonzero((x[tall] * a > 0) & (z[tall] * b > 0)) for a, b in RIM[:4]]
    return {"quad": quad, "quad_y": [y[tall][q] for q in quad],
            "post": (np.abs(x) > 0.86) & (np.abs(z) > 0.86), "hero": Hero("voice", 280, 1100), "score": Score(), "at": at, "x": x, "y": y, "z": z,
            "xyz": np.array(cube.xyz, np.float32), "toes": toes, "which": which, "tall": tall,
            "low": y < -0.86, "clock": 0.0, "tilt": np.zeros(2), "push": np.zeros(2),
            "hop": np.zeros(4), "leap": np.zeros(4), "glow": np.zeros(4),
            "u": np.arange(4.0), "goal": np.arange(4.0), "turn": 0, "roost": np.full(4, FLOOR),
            "feet": np.array([9.0, 9.0]), "splash": [], "whale": 3.4, "sink": 0.0, "tail": 0.0,
            "gauge": 0.0, "step": 0, "dip": 1.0, "speeds": cube.rng.uniform(1.5, 3.3, (4, 5))}


def foot(m, side, height):
    """Five toes as a hard-edged row on one side of the cube, at a height."""
    return m["toes"] * (np.abs(m["y"] - height) < 0.15) * (m["z"] * side > 0.84)


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    x, y, z = m["x"], m["y"], m["z"]
    if f.discontinuity:
        m["splash"].clear()
        m["feet"][:] = 9
        m["hop"][:] = m["leap"][:] = m["tilt"][:] = m["push"][:] = 0
    alive = min(1.0, 0.25 + 3 * f.energy)
    m["clock"] += beats
    ease = lambda now, to, b: now + (to - now) * (1 - np.exp(-beats / b))
    storm = s.storm > 0.42 and s.drops > 0
    intro = not storm and s.drops == 0 and s.drive > 0.4
    act = s.scene % 4
    # what's in the pool: feet, ducks racing, the ring, the whale
    big = storm and s.drops >= 2 and act in (0, 2)
    ring = storm and act == (2 if s.drops < 2 else 3)
    race = storm and act == 1
    stomp = storm and not big and not race and not ring

    def splash(px, pz, power):
        m["splash"] = m["splash"][-2:] + [[0.0, px, pz, power]]
        m["push"] += np.array((px, pz)) * 1.6 * power

    if s.drop:
        m["whale"], m["sink"], m["step"] = 3.2, 0.0, 0
        splash(0, 1, 1.25)
    if ear.beat:
        m["step"] += 1
        if stomp or ring:
            side = m["step"] % 2
            if stomp:
                m["feet"][side] = 0.0
            splash(0, 1 - 2 * side, 0.9 if stomp else 0.45)
        elif big:
            m["sink"] = 1.0
            if m["step"] % 2:
                splash(1 if m["step"] % 4 == 1 else -1, 0, 0.8)
        elif race and m["step"] % 2:
            splash(*RIM[m["step"] // 2 % 4], 1.0)  # each buoy they pass
    if ear.snap:
        m["tail"] = 1.0
    m["feet"] += beats
    m["sink"] *= np.exp(-beats / 0.45)
    m["tail"] *= np.exp(-beats / 0.4)

    # --- the water: a shallow puddle that slops from side to side ------------------
    m["push"] += (-2.2 * m["tilt"] - 0.7 * m["push"]) * min(beats, 0.2)
    m["tilt"] += m["push"] * min(beats, 0.2)
    lean = np.clip(m["tilt"], -1.2, 1.2) * (0.62 if storm else 0.24)
    level = FLOOR + 0.02 + lean[0] * x + lean[1] * z
    wet = y < level
    glint = np.sin(7 * x + 1.1 * m["clock"]) + np.sin(6 * z - 0.8 * m["clock"]) + 0.6 * np.sin(5 * (x - z) + 1.7 * m["clock"])
    pool = wet * (0.06 + 0.5 * (glint > (0.2 if storm else 0.85)))
    pool += 0.55 * wet * (y > -0.84)  # where it has slopped up a post it's solid
    pool += 0.75 * (np.abs(y - level) < 0.035) * m["post"]
    if intro and s.opened < 32:
        pool = pool * (z > 0.84)  # at first there's only one side of it
    rgb += c["water"] * (pool * alive * (0.9 if storm else 0.65))[:, None]

    # --- drops thrown up the posts, and two waves that run away along the floor ----------
    tall = m["tall"]
    spray = np.zeros(len(tall), np.float32)
    for one in m["splash"]:
        one[0] += beats
        age, px, pz, power = one
        for k, (cx, cz) in enumerate(RIM[:4]):
            wait = age - 0.12 * np.hypot(cx - px, cz - pz)
            if wait <= 0:
                continue
            v = m["speeds"][k] * power
            for tip in -1 + v * wait - 0.95 * wait**2:
                if tip > -0.85:
                    spray[m["quad"][k]] += np.abs(m["quad_y"][k] - tip) < 0.055
        if age < 1.6:
            far = np.hypot(x - px, z - pz)
            rgb += c["foam"] * (m["low"] * (np.abs(far - 1.7 * age) < 0.10) * (1 - age / 1.6) * 0.8 * power)[:, None]
    m["splash"] = [one for one in m["splash"] if one[0] < 4]
    rgb[tall] += c["foam"] * np.minimum(spray, 1)[:, None] * 0.8

    # --- the foot that tests the water ------------------------------------------------
    if intro:
        cycle = m["step"] % 16 + min(1.0, f.audio.beat)
        if cycle < 8:
            goal = 1.0
        elif cycle < 14:
            goal = 1.0 - 1.6 * (cycle - 8) / 6 + 0.10 * np.sin(cycle * np.pi)
        else:
            goal = -0.95 if cycle < 14.7 else 1.0  # cold!
        was = m["dip"]
        m["dip"] = ease(m["dip"], goal, 0.12)
        if was > -0.85 >= m["dip"]:
            splash(0, 1, 0.55)
        wiggle = np.where(m["which"] == m["step"] % 5, 1.0, 0.16 if m["dip"] > 0.8 else 0.8)
        rgb += c["toe"] * (foot(m, 1, m["dip"]) * wiggle * alive)[:, None]
    # --- two feet stomping ------------------------------------------------------------
    if stomp:
        for side, age in zip((1, -1), m["feet"]):
            up = np.sin(np.pi * np.clip((age - 0.7) / 1.3, 0, 1))
            hot = 0.75 + 0.6 * np.exp(-age / 0.25)
            sole = -0.97 + 1.1 * up
            rgb += c["toe"] * (1.3 * foot(m, side, sole) * hot)[:, None]
            # and the leg it hangs from: an L with a rolled-up trouser at the knee
            leg = (z * side > 0.86) * (x * side > 0.86) * (y > sole + 0.15)
            knee = y > sole + 1.25
            rgb += np.where(knee[:, None], c["whale"] * ((y * 6 + 60) % 1 < 0.6)[:, None], c["toe"] * 0.8) * (leg * hot)[:, None]

    # --- the swimming ring: floats in a breakdown, tumbles in a drop ------------------
    rest = float(np.clip((s.calm - 2) / 6, 0, 1)) if not storm and not intro else 0.0
    if ring or rest > 0:
        turn = m["clock"] * (np.pi / 8 if ring else np.pi / 32)
        p = turned(m["xyz"], turn, 0.35 + (turn if ring else 0.25 * np.sin(turn)), 0, (0, 0.1 * np.sin(turn), 0))
        band = inside(donut(p, 1.62, 0.30 + 0.05 * (ring and ear.thump)))
        stripe = np.sin(4 * np.arctan2(p[:, 2], p[:, 0])) > 0
        rgb += np.where(stripe[:, None], c["toe"], c["foam"] * 0.75) * (band * (0.95 if ring else 0.4 * rest * alive))[:, None]

    # --- the depth gauge that lies ------------------------------------------------------
    deep = 0.0 if storm or intro else max(1 - s.togo / 32, 0.8 * ear.lift * (1 - s.drive))
    m["gauge"] = ease(m["gauge"], float(np.clip(deep, 0, 1)), 0.2 if storm else 1.0)
    if m["gauge"] > 0.03:
        top = -1 + 2 * m["gauge"]
        tick = (y < top) * ((y * 5 + 50) % 1 < 0.45) * m["post"]
        rgb += c["water"] * (tick * (x * z > 0) * 0.55)[:, None]
        rgb += c["beak"] * ((np.abs(y - top) < 0.05) * (np.abs(x) > 0.86))[:, None]

    # --- the whale that can't fit ----------------------------------------------------------
    if big:
        m["whale"] = ease(m["whale"], 0.42, 0.35)
        wriggle = 0.20 * np.sin(m["clock"] * np.pi / 2)
        visit = (s.drops - 2) % 3  # lands flat, dives in crooked, comes back in a swimming ring
        nose = (0.0, 0.62, -0.30)[visit]
        p = turned(m["xyz"], 0.5 * wriggle + (0 if act == 0 else np.pi / 2), nose + 0.13 * np.sin(m["clock"] * np.pi / 4),
                   wriggle, (0, m["whale"] - 0.38 * m["sink"], 0))
        d = (np.sqrt((p[:, 0] / 1.85) ** 2 + (p[:, 1] / 1.35) ** 2 + (p[:, 2] / 2.5) ** 2) - 1) * 1.4
        groove = (p[:, 1] * 5 + 50) % 1 < 0.42
        rgb *= (1 - 0.9 * inside(d))[:, None]  # it's in the way of everything
        rgb += c["whale"] * (inside(d) * np.where(groove, 0.95, 0.0))[:, None]
        rgb += c["belly"] * (skin(d, 0.09) * (0.8 + 0.4 * m["sink"]))[:, None]
        if visit == 2:  # the ring round its middle, orange where the two solids cut each other
            q = p[:, [0, 2, 1]]
            band = inside(donut(q, 1.55, 0.30 + 0.08 * m["sink"])) > 0.5
            stripe = np.sin(4 * np.arctan2(q[:, 2], q[:, 0]) + m["clock"] * np.pi / 4) > 0
            rgb[band] = np.where(stripe[band, None], c["toe"], c["foam"] * 0.8)
            rgb[band & (np.abs(d) < 0.12)] = c["beak"] * 1.2
        back = z if act == 0 else x
        fluke = (back < -0.84) * (np.abs(y - 0.45 - 0.55 * np.abs(x if act == 0 else z)) < 0.17)
        rgb += c["belly"] * (fluke * m["tail"])[:, None]

    # --- the first beat of a drop: a wall of water up one side, and nothing else -------------
    if s.since < 1.75:
        way = THROWN[(s.drops - 1) % 4]
        near = np.clip(0.5 + 0.45 * (x * way[0] + z * way[1]), 0, 1)
        top = -1.05 + 2.75 * near * (1 - (s.since / 1.75) ** 2)
        up = -y if s.drops % 4 == 0 else y  # the last one pours out of the top
        rgb *= 0.25 + 0.75 * min(1.0, s.since / 1.75) ** 2
        wall = (up < top) & (near > 0.3)
        rgb[wall] = c["foam"] * 1.2
        rgb[wall & (up > top - 0.22) & m["post"]] = c["water"]

    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the ducks, last and brightest -------------------------------------------------------
    if h.note:
        i = m["turn"] % 4 if s.opened >= 32 or storm else 2 + m["turn"] % 2
        m["turn"] += 1
        m["glow"][i] = 1.0
        if race:
            m["glow"][:] = 1.0
            m["goal"] += 0.5
        else:
            m["leap"][i] = 1.9 + 1.0 * h.pitch
    if not race:
        m["goal"] = np.ceil(m["goal"])
    m["u"] = ease(m["u"], m["goal"], 0.25)
    m["glow"] *= np.exp(-beats / 1.0)
    m["hop"] += m["leap"] * beats
    m["leap"] -= 1.9 * beats
    down = m["hop"] <= 0
    m["hop"][down] = 0
    m["leap"][down] = np.maximum(m["leap"][down], 0)
    m["roost"] = ease(m["roost"], np.where(big | (race & (s.drops > 2) & (np.arange(4) % 2 > 0)), 0.92, FLOOR), 0.6)  # later races use both rims
    for i in range(4):
        if intro and s.opened < 32 and i < 2:
            continue
        u = m["u"][i] % 4
        a, b = RIM[int(u)], RIM[int(u) + 1]
        px, pz = a + (b - a) * (u % 1)
        go = b - a
        hop = min(m["hop"][i], 1.7)
        roost = m["roost"][i]
        cy = roost - hop if roost > 0 else roost + hop + 0.04 * np.sin(m["clock"] * 0.8 + i)
        size = (0.25 if storm else 0.20) + 0.07 * m["glow"][i]
        dx, dz = x - px, z - pz
        level_with = np.abs(y - cy)
        body = np.maximum(np.maximum(np.abs(dx), np.abs(dz)), level_with) < size
        ahead = dx * go[0] / 2 + dz * go[1] / 2
        beak = (ahead > size) & (ahead < size + 0.13) & (level_with < 0.16) & (np.abs(dx * go[1] / 2 + dz * go[0] / 2) < 0.2)
        beak |= body & (np.abs(y - cy - 0.02) < 0.045) & (hop > 0.1)
        if race:  # a wake that stretches with every spurt
            side = np.abs(dx * go[1] / 2) + np.abs(dz * go[0] / 2) < 0.2
            wake = side & (ahead < -size) & (ahead > -size - 0.25 - 0.7 * m["glow"][i]) & (level_with < 0.3)
            rgb[wake] = c["foam"] * 0.8 * s.light
        lit = (0.45 + 0.75 * m["glow"][i]) * s.hero_light * alive
        rgb[body] = c["duck"] * lit
        rgb[beak] = c["beak"] * lit
