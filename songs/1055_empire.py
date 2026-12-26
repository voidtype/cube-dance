"""A railway laid across a continent. Two gangs work round the front of the cube from opposite corners. On every beat
a heavy iron sleeper thuds down at the head of each line and the whole track is hauled one place along, with rails of
cold steel blue behind it and orange sparks off the hammer on the snare. The gap between the two lines never closes.
The voice is gold, running out along both lines from home.

At the drop the lines meet: a gold spike is hammered into both joins, and a black engine the height of the cube
ploughs through, a white lamp on its nose, iron wheels, a firebox glowing at its back and lit carriages behind. Later
the front is one great driving wheel turning on the kick, then a pair of pistons as tall as the posts, and square
hoops of firelight come up the track from the far wall. Each new drop starts with a different one of the three.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Empire", "artist": "Spor", "bpm": 171, "seconds": 264}
SWATCHES = {"rail": "#1f5cff", "iron": "#b4c8dc", "gold": "#ffae14", "fire": "#ff3c04", "lamp": "#fff2cc"}
TIE = 0.29  # metres from one sleeper to the next
TRAIN = 4.8  # metres from one engine's nose to the next


def setup(cube):
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    big = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-3)
    a, b = x / big * 1.3, y / big * 1.3
    ring = np.where(b <= -1.29, a + 1.3, np.where(a >= 1.29, 3.9 + b, np.where(b >= 1.29, 6.5 - a, 9.1 - b)))
    out = np.minimum(ring, 10.4 - ring)  # metres from the bottom left corner, 5.2 is top right
    home = np.minimum(out, 5.2 - out)  # from the nearer home corner, 2.6 is where the lines meet
    front = z > 1.0
    side = np.abs(z) <= 1.0
    return {
        "hero": Hero("voice", 260, 1400), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
        "home": home.astype(np.float32), "front": front, "face": front.astype(np.float32),
        "side": side.astype(np.float32), "back": (z < -1.0).astype(np.float32),
        "angle": (np.arctan2(y, x) / (2 * np.pi)).astype(np.float32),
        "post": np.abs(x) > 1.0, "rail": np.abs(y) > 1.0,
        "join": np.minimum(np.sqrt((x + 1.2) ** 2 + (y - 1.2) ** 2 + (z - 1.2) ** 2),
                           np.sqrt((x - 1.2) ** 2 + (y + 1.2) ** 2 + (z - 1.2) ** 2)).astype(np.float32),
        "laid": 0, "haul": 0.0, "thud": 0.0, "spark": 0.0, "beat": 0, "travel": 0.0, "wheel": 0.0,
        "stroke": 1.0, "piston": 0.0, "hoop": 9.0, "way": 1.0, "last": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    x, y, z, home, face = st["x"], st["y"], st["z"], st["home"], st["face"]
    if f.discontinuity:
        st.update(thud=0.0, spark=0.0, hoop=9.0)
    if ear.beat:
        st["beat"] += 1
        if s.drive > 0.45 or st["beat"] % 4 == 0:
            st["laid"] += 1
            st["thud"] = 1.0
    if ear.kick:
        st["stroke"] = -st["stroke"]
    if ear.snap:
        st["spark"] = 1.0
        if st["hoop"] > 1.6:
            st["hoop"] = 0.0
    st["thud"] *= np.exp(-step / 0.32)
    st["spark"] *= np.exp(-step / 0.35)
    st["haul"] += (st["laid"] - st["haul"]) * (1 - np.exp(-step / 0.10))
    chuff = float(ear.thump)
    st["travel"] += step * (0.8 + 0.9 * chuff)
    st["wheel"] += step * (0.05 + 0.14 * chuff)
    st["piston"] += (st["stroke"] - st["piston"]) * (1 - np.exp(-step / 0.13))
    st["hoop"] += step
    thud, spark = float(st["thud"]), float(st["spark"])
    party = s.drops > 0 and s.storm > 0.45
    build = float(np.clip(1 - s.togo / 16, 0, 1)) if s.togo < 90 else 0.0
    low = float(1 - s.drive)

    blue = np.zeros(len(x), np.float32)
    iron = np.zeros(len(x), np.float32)
    gold = np.zeros(len(x), np.float32)
    fire = np.zeros(len(x), np.float32)
    lamp = np.zeros(len(x), np.float32)

    # The track running back through the cube, always being hauled forward
    deep = ((z / TIE + float(st["travel"] * 2 if party else st["haul"])) % 1.0 < 0.36) * st["side"]
    iron += deep * float(0.10 + 0.40 * thud * s.drive)

    if not party:
        # Two lines, laid from bottom left and top right, and the gap that never closes
        head = float(0.95 + min(1.1, s.opened / 60) - 0.25 * build) if s.opened else 0.95
        head = round(head / TIE) * TIE
        place = (home - float(st["haul"]) * TIE) / TIE % 1.0
        there = home < head
        tie = (place < 0.56) * there
        tie_gap = (place > 0.80) & there
        newest = (home > head - TIE * 1.6) * there
        blue += there * face * ~tie_gap * (0.34 + 0.25 * thud)
        iron += tie * face * (0.42 + 0.45 * thud * s.drive)
        iron += newest * face * 0.8 * thud
        fire += np.clip(1.4 - np.abs(home - head) / 0.22, 0, 1) * face * spark
        back = there * st["back"]
        iron += tie * back * float(0.08 + 0.25 * thud * s.drive)
        # A surveyor's lamp waits at the join
        gold += np.clip(1.4 - st["join"] / 0.32, 0, 1) * float(0.25 + 0.5 * build + 0.2 * low)
        blue *= 1 - 0.5 * low
    else:
        mode = (s.scene + s.drops - 1) % 3
        if s.scene != st["last"]:
            st["last"], st["way"] = s.scene, -st["way"]
        if mode == 0:  # the engine and its carriages
            u = (float(st["travel"]) * 1.0 - st["way"] * x) % TRAIN
            nose = u < 0.34
            engine = (u >= 0.34) & (u < 1.75)
            box = (u >= 1.45) & (u < 1.95)
            cars = u >= 2.1
            low_rail = y < -1.0
            lamp += nose * face
            spoke = (u * 3.4 + float(st["wheel"]) * 9) % 1.0 < 0.5
            iron += engine * low_rail * spoke * face * (0.55 + 0.45 * chuff)
            gold += (np.abs((u - 0.75) % 0.45 - 0.22) < 0.055) * engine * ~low_rail * face * 0.8
            fire += box * face * (0.65 + 0.35 * chuff)
            glass = (u % 0.62 < 0.36) & (y % 0.62 < 0.34)
            gold += cars * glass * ~low_rail * face * 0.85
            blue += cars * low_rail * face * (x * st["way"] % 1.0 < 0.5) * 0.8
            iron += cars * low_rail * ((x * st["way"] + float(st["travel"]) * 2) / TIE % 1.0 < 0.45) * face * 0.5
        elif mode == 1:  # the great driving wheel
            turn = (st["angle"] - float(st["wheel"]) * st["way"]) % 1.0
            arm = turn * 8 % 1.0
            weight = np.abs(turn - 0.5) < 0.09
            iron += (arm < 0.42) * face * (0.60 + 0.40 * chuff) * ~weight
            blue += ((arm >= 0.42) & (arm < 0.60)) * face * 0.75 * ~weight
            fire += weight * face
            gold += weight * face * 0.35
        else:  # pistons in the posts, rods along the rails
            slide = float(st["piston"])
            at = slide * np.where(x > 0, 0.62, -0.62)
            block = (np.abs(y - at) < 0.50) & st["post"]
            iron += block * face * (0.65 + 0.35 * chuff)
            chamber = st["post"] & ~block & ((y - at) * slide * np.sign(x) < 0) & ~st["rail"]
            fire += chamber * face * (0.45 + 0.55 * chuff)
            rod = (np.abs(x - slide * 0.55 * np.where(y > 0, 1, -1)) < 0.55) & st["rail"]
            gold += rod * face * 0.85
            blue += (st["rail"] & ~rod) * ~st["post"] * face * 0.45
        deep_back = st["back"] * ((home / TIE - float(st["travel"]) * 2) % 1.0 < 0.36)
        # Hoops of firelight come up the line from the far wall and land on the front
        at = -1.4 + 2.6 * float(st["hoop"])
        hoop = np.clip(1.5 - np.abs(z - at) / 0.16, 0, 1)
        fire += hoop * (1 - face) * 0.8
        fire += face * 0.10 * float(np.exp(-((st["hoop"] - 1.0) / 0.25) ** 2))
        iron += deep_back * float(0.08 + 0.3 * chuff)
        # The spike goes in
        if s.since < 6:
            r = 0.45 + 1.6 * min(1.0, s.since / 1.5)
            burst = np.clip((r - st["join"]) * 8, 0, 1) * float(np.exp(-s.since / 1.6))
            rim = np.clip(1.5 - np.abs(st["join"] - r) / 0.10, 0, 1) * float(np.exp(-s.since / 1.2))
            hide = 1 - np.minimum(burst + rim, 1)
            iron *= hide
            blue *= hide
            fire *= hide
            gold += burst * 1.1
            lamp += rim * face

    for light, name in ((blue, "rail"), (iron, "iron"), (gold, "gold"), (fire, "fire"), (lamp, "lamp")):
        rgb += light[:, None] * c[name]
    rgb *= float(s.light) * (1 - 0.45 * build)

    # The voice: gold running out along both lines from home
    reach = float(0.35 + 1.9 * h.level)
    if party:
        song = np.clip((reach * 0.4 - home) * 8, 0, 1) * face * float(h.shine * h.level * 0.7)
    else:
        song = np.clip((reach - home) * 8, 0, 1) * face * float(h.shine * (0.35 + 0.5 * h.level))
    song = (song * float(s.hero_light))[:, None]
    rgb *= 1 - song
    rgb += song * c["gold"]
    np.clip(rgb, 0, 1, out=rgb)
