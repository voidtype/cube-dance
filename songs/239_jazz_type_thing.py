"""A jazz trio in a locked back room, watched through a keyhole.

Three players, each with a gait of its own. The bass is a pair of brass shoes that leapfrog round
the floor, a step to the beat. The drummer is a wire brush, a comb of pale bristles that swishes
to and fro over a top corner and turns on the snare. The horn, the hero, is a chord of three hot
bars stabbed onto a post, higher when it sounds brighter. The keyhole itself is a round head and a
flared skirt of bottle-green light with a brass rim, wrapped round one post at a time.
Intro: the eye finds one player, then two, then three. Breakdown: the shoes stop, the eye widens
and drifts, and smoke curls up. First drop: the key clunks round and the door opens in notches,
its light sweeping over the floor like a fan. Each eight bars somebody else takes the solo.
Second drop: we're inside, looking back. The wall is lit and the keyhole is a black hole in it.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Jazz Type Thing (Original Mix)", "artist": "Zero T & Onj", "bpm": 174, "seconds": 270}
SWATCHES = {"baize": "#04705a", "brass": "#ff9a1c", "brush": "#a9c8ff", "horn": "#ff2438", "hot": "#ffe2c0",
            "smoke": "#3b3f9c"}
KNOBS = {"keyhole": Knob(1.0, 0, 1.5), "horn": Knob(1.0, 0.3, 1.4)}
PADS = {"door": Pad("fire", "brass"), "stab": Pad("fire", "horn")}


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    m = np.maximum(np.maximum(np.abs(x), np.abs(z)), 1e-3)
    # Once round the room is 0 to 4, with a post at each whole number
    walk = np.where((np.abs(x) >= np.abs(z)) & (x > 0), (z / m + 1) / 2,
                    np.where((np.abs(z) > np.abs(x)) & (z > 0), 1 + (1 - x / m) / 2,
                             np.where(x < 0, 2 + (1 - z / m) / 2, 3 + (x / m + 1) / 2)))
    # The door hangs on post 0: 0 along one wall, 1 along the other
    hinge = np.arctan2(1.02 - x, z + 1.02) / (np.pi / 2)
    return {"hero": Hero("stab", 290, 1300), "score": Score(), "at": at, "walk": walk.astype(np.float32),
            "hinge": hinge.astype(np.float32), "floor": at.up < 0.10, "roof": at.up > 0.90,
            "feet": np.array([0.0, 0.5]), "goal": np.array([0.0, 0.5]), "steps": 0,
            "eye": 1.0, "look": 1.0, "wide": 0.6, "twist": 0.0,
            "stroke": 1.0, "sweep": 0.0, "corner": 2, "swish": np.zeros(cube.n, np.float32),
            "post": 1, "height": 0.5, "stab": 0.0, "age": 9.0, "door": 99.0, "beats": 0, "smoke": 0.0}


def gap(a, b):
    """The short way round the room."""
    return (a - b + 2) % 4 - 2


def keyhole(s, eye, wide, twist):
    """Below 0 inside a keyhole looked through from the middle of the room, turned about its head."""
    at, a = s["at"], (eye * 90 - 45) * np.pi / 180
    ahead = np.maximum(at.x * np.cos(a) + at.z * np.sin(a), 1e-3)
    u, v = (at.z * np.cos(a) - at.x * np.sin(a)) / ahead, at.y / ahead - 0.42
    u, v = u * np.cos(twist) - v * np.sin(twist), u * np.sin(twist) + v * np.cos(twist)
    head = np.hypot(u, v) - 0.62 * wide
    skirt = np.maximum(np.abs(u) - wide * (0.12 - 0.34 * v), v)
    return np.where(ahead > 0.25, np.minimum(head, np.maximum(skirt, -v - 1.35)), 9.0)


def render(f, rgb):
    s, c, k = f.state, f.colour, f.knob
    at, h, walk = s["at"], s["hero"], s["walk"]
    q = s["score"].follow(f, h)
    ear, beats = q.ear, f.dt / q.span
    if f.discontinuity:
        s["swish"][:] = 0
        s["door"], s["stab"] = 99.0, 0.0
    alive = min(1.0, 4 * f.energy)
    ease = lambda length: 1 - np.exp(-beats / length)

    # --- who is playing, and who has the solo ---
    playing = q.drive > 0.4
    if ear.beat:
        s["beats"] += 1
    act = 3 if q.drops else min(3, 1 + q.opened // 24)
    solo = q.scene % 4 if q.storm > 0.6 else 0  # 0 all, 1 shoes, 2 brush, 3 horn
    inside_room = q.drops >= 2 and q.drops % 2 == 0 and q.storm > 0.4
    if q.drop or f.pad["door"].pressed:
        s["door"], s["twist"] = 0.0, 0.0
    s["door"] += beats

    # --- the eye: slides to another post every two bars, drifts in a breakdown ---
    if playing and ear.beat and s["beats"] % 8 == 0:
        s["look"] += (1, 1, -1, 2)[s["beats"] // 8 % 4]
    if not playing:
        s["look"] += 0.045 * beats
    s["eye"] += (s["look"] - s["eye"]) * ease(0.25 if playing else 2.0)
    s["wide"] += ((0.62 + 0.13 * act if playing else 1.2) - s["wide"]) * ease(0.6 if playing else 5.0)
    turn = np.pi / 2 * min(3, int(s["door"] * 2)) / 3 if s["door"] < 2 else 0.0  # the key, in three clunks
    s["twist"] += (turn - s["twist"]) * ease(0.08)
    hole = keyhole(s, s["eye"], s["wide"], s["twist"])
    seen = np.clip(0.5 - hole / 0.04, 0, 1)
    rim = np.clip(1.6 - np.abs(hole) / 0.05, 0, 1)
    if inside_room:
        # Looking back at the lit wall with a hole in it, hard-sided and round one corner
        wall = np.abs(gap(walk, s["eye"])) < 0.72
        rgb += c["baize"] * (wall * (1 - seen) * 0.42 * alive * k["keyhole"])[:, None]
        rgb += c["brass"] * (rim * 0.8 * alive * k["keyhole"])[:, None]
    else:
        glow = alive * k["keyhole"] * (0.5 - 0.15 * q.storm)
        rgb += c["baize"] * (seen * glow)[:, None]
        rgb += c["brass"] * (rim * glow * 0.9)[:, None]

    # --- smoke, two thin curls going up when the band rests ---
    s["smoke"] += beats / 24
    if not playing:
        for j in (0.0, 0.5):
            up = (s["smoke"] + j) % 1.0
            curl = up * 1.2 - 0.1 + 0.09 * np.sin(np.pi * walk + 5 * up + 6 * j)
            rgb += c["smoke"] * (np.clip(1.5 - np.abs(at.up - curl) / 0.022, 0, 1) * (1 - up) * 1.1 * alive)[:, None]

    # --- the door: its light fans over the floor in notches, then the shadow follows it out ---
    d = s["door"]
    if d < 12:
        notch = lambda b: np.clip(np.floor(b * 2) / 6 + min(1, (b * 2 % 1) * 6) / 6, 0, 1.02)
        opened, shut = notch(d + 0.3), notch(d - 8) if d > 8 else -0.05
        low = at.up < 0.16
        rgb += c["brass"] * (low * (s["hinge"] < opened) * (s["hinge"] > shut) * 0.62)[:, None]
        leaf = np.abs(s["hinge"] - (opened if d < 8 else shut)) < 0.035
        near = np.abs(gap(walk, 0)) < 0.05
        rgb += c["hot"] * ((leaf | near) * 0.9 * (1 if d < 11 else 12 - d))[:, None]

    # --- the shoes: whichever is behind steps past the other ---
    way = -1 if q.scene % 2 else 1
    if ear.beat and (playing or ear.rumble > 0.5):
        s["steps"] += 1
        s["goal"][s["steps"] % 2] = s["goal"][1 - s["steps"] % 2] + 0.5 * way
    s["feet"] += (s["goal"] - s["feet"]) * ease(0.13)
    size = 0.15 + 0.10 * (solo == 1)
    for j in (0, 1):
        lands = ear.thump if s["steps"] % 2 == j else 0.0
        shoe = (np.abs(gap(walk, s["feet"][j])) < size) & (at.up < 0.10 + (0.30 if solo == 1 else 0.08) * lands)
        rgb[shoe] = c["brass"] * alive * (0.55 + 0.45 * lands) * (0.55 if solo in (2, 3) else 1)

    # --- the brush: a stroke each way, turning on the snare ---
    s["swish"] *= np.exp(-beats / 0.25)
    if act >= 2 or not playing:
        if ear.snap or ear.beat and s["beats"] % 2 == 0:
            s["stroke"] = -s["stroke"]
        if ear.beat and s["beats"] % 16 == 0:
            s["corner"] += 1
        reach = 0.85 if solo == 2 else 0.48
        before = s["sweep"]
        s["sweep"] += (s["stroke"] * reach - before) * ease(0.35 if playing else 2.5)
        fast = np.clip((s["sweep"] - before) / max(beats, 1e-3), -1.5, 1.5)
        from_brush = gap(walk, s["corner"] + s["sweep"])
        fan = 0.075 + 0.05 * abs(fast)
        comb = (np.abs(from_brush) < 3.4 * fan) & (np.abs((from_brush / fan + 0.5) % 1 - 0.5) < 0.24)
        deep = at.up > (0.62 if solo == 2 else 0.90)
        bristle = (comb & deep) * (0.6 + 0.4 * ear.crack) * alive * (0.5 if solo in (1, 3) else 1)
        np.maximum(s["swish"], bristle * 0.55, out=s["swish"])
        rgb += c["smoke"] * s["swish"][:, None]
        rgb += c["brush"] * bristle[:, None]
    rgb[rgb.max(axis=1) < 0.05] = 0  # hard dark between the players
    rgb *= q.light

    # --- the horn, the hero ---
    s["age"] += beats
    if (h.note and s["age"] > 0.45) or f.pad["stab"].pressed:
        s["age"], s["stab"] = 0.0, 1.0
        s["height"] = 0.30 + 0.40 * float(np.clip(h.pitch, 0, 1))
        # In the intro it only plays where we're looking. Let loose, it crosses the room.
        s["post"] = s["post"] + (2 if s["post"] % 2 else 1) if q.storm > 0.5 else int(round(s["look"]))
    s["stab"] *= np.exp(-beats / 0.9)
    blow = max(s["stab"], 0.5 * h.level * (s["age"] < 2)) * k["horn"] * alive * q.hero_light
    if blow > 0.04 and (act >= 3 or not playing):
        near = np.abs(gap(walk, s["post"]))
        if solo == 3:
            near = np.minimum(near, np.abs(gap(walk, s["post"] + 2)))
        spread = 0.13 + 0.05 * min(1.0, s["age"])  # the chord opens as it rings
        thick = 0.025 + 0.035 * s["stab"]
        off = np.abs(at.up[:, None] - s["height"] - spread * np.array([-1.3, 0, 1.0]))
        bar = (off < thick).any(axis=1) & (near < 0.16)
        halo = (np.abs(at.up - s["height"]) < 2.0 * spread) & (near < 0.16)
        rgb[halo] *= 0.15
        hot = min(1.0, 1.4 * s["stab"])
        rgb[bar] = np.minimum(1, (c["horn"] * (1 - hot) + c["hot"] * hot) * min(1.0, 0.2 + blow))
        rgb[halo & ~bar] += c["horn"] * 0.45 * min(1.0, blow)
