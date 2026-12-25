"""A jazz trio in a locked back room, watched through a keyhole.

Three players, each with a gait of its own. The bass is a pair of brass shoes that leapfrog round
the floor, a step to the beat. The drummer is a wire brush, a comb of pale bristles that swishes
to and fro over a top corner and turns on the snare. The horn, the hero, is a chord of three hot
bars stabbed onto a post, higher when it sounds brighter. The keyhole itself is a round head and a
flared skirt of bottle-green light with a brass rim, wrapped round one post at a time.
Intro: the eye finds one player, then two, then three. Breakdown: the shoes stop, the eye widens
and drifts, and smoke curls up. First drop: the door is flung open, white-hot light cuts
across the floor, and the key clunks round. Each eight bars somebody else takes the solo, and the
horn answers itself from post to post. Halfway in, a second eye turns up, and where the two looks
cross the light goes hot. Second drop: we're inside, looking back. The wall is ablaze and the
keyhole is a black hole in it, with the horn playing in the dark; later there's a wall behind too.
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
            "post": 1, "height": 0.5, "stab": 0.0, "age": 9.0, "door": 99.0, "blaze": 99.0, "usual": 0.5, "from": 1, "was": 0.5, "beats": 0, "smoke": 0.0}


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
        s["door"] = s["blaze"] = 99.0
        s["stab"] = 0.0
    alive = min(1.0, 4 * f.energy)
    ease = lambda length: 1 - np.exp(-beats / length)

    # --- who is playing, and who has the solo ---
    playing = q.drive > 0.4
    if ear.beat:
        s["beats"] += 1
    act = 3 if q.drops else min(3, 1 + q.opened // 24)
    solo = q.scene % 4 if q.storm > 0.6 else 0  # 0 all, 1 shoes, 2 brush, 3 horn
    inside_room = q.drops >= 2 and q.drops % 2 == 0 and q.storm > 0.4
    late = q.storm > 0.6 and q.drops and q.scene >= 4
    if q.drop and inside_room:
        s["blaze"], s["look"], s["eye"] = 0.0, 1.0, 1.0
    elif q.drop or f.pad["door"].pressed:
        s["door"], s["twist"] = 0.0, 0.0
    else:
        s["door"] += beats
        s["blaze"] += beats

    # --- the eye: slides to another post every two bars, drifts in a breakdown ---
    if playing and ear.beat and s["beats"] % 8 == 0:
        s["look"] += (1, 1, -1, 2)[s["beats"] // 8 % 4]
    if not playing:
        s["look"] += 0.045 * beats
    s["eye"] += (s["look"] - s["eye"]) * ease(0.25 if playing else 2.0)
    s["wide"] += ((0.66 if inside_room else 0.62 + 0.13 * act if playing else 1.2) - s["wide"]) * ease(0.6 if playing else 5.0)
    turn = np.pi / 2 * min(3, int(s["door"] * 2)) / 3 if s["door"] < 2 else 0.0  # the key, in three clunks
    s["twist"] += (turn - s["twist"]) * ease(0.08)
    hole = keyhole(s, s["eye"], s["wide"], s["twist"])
    seen = np.clip(0.5 - hole / 0.04, 0, 1)
    rim = np.clip(1.6 - np.abs(hole) / 0.05, 0, 1)
    if inside_room:
        # Looking back at the lit wall with a hole in it. It starts white-hot and cools to baize.
        new = s["blaze"]
        side = 1.06 if new < 8 else 0.86 if new < 32 else 0.72
        wall = np.abs(gap(walk, s["eye"])) < side
        if late:  # another wall behind us, with a keyhole of its own
            behind = keyhole(s, s["eye"] + 2, s["wide"], 0.0)
            wall |= np.abs(gap(walk, s["eye"] + 2)) < 0.55
            seen = np.maximum(seen, np.clip(0.5 - behind / 0.04, 0, 1))
            rim = np.maximum(rim, np.clip(1.6 - np.abs(behind) / 0.05, 0, 1))
        heat = np.exp(-max(0.0, new - 1) / 0.8)
        paint = c["baize"] * 0.5 if new >= 8 else c["hot"] * heat + c["brass"] * 0.6 * (1 - heat)
        rgb += paint * (wall * (1 - seen) * alive * k["keyhole"])[:, None]
        rgb += c["brass"] * (rim * wall * 0.8 * alive * k["keyhole"])[:, None]
    else:
        glow = alive * k["keyhole"] * (0.5 - 0.15 * q.storm)
        rgb += c["baize"] * (seen * glow)[:, None]
        rgb += c["brass"] * (rim * glow * 0.9)[:, None]
        if late:
            # The second eye goes round the other way. Hot where both are looking.
            other = np.clip(0.5 - keyhole(s, 3 - s["eye"], s["wide"], -s["twist"]) / 0.04, 0, 1)
            rgb += c["smoke"] * (other * (1 - seen) * 0.8 * alive * k["keyhole"])[:, None]
            both = other * seen
            rgb += (c["hot"] * 0.8 - rgb) * (both * alive * min(1.0, k["keyhole"]))[:, None]

    # --- smoke, two thin curls going up when the band rests ---
    s["smoke"] += beats / 24
    if not playing:
        for j in (0.0, 0.5):
            up = (s["smoke"] + j) % 1.0
            curl = up * 1.2 - 0.1 + 0.09 * np.sin(np.pi * walk + 5 * up + 6 * j)
            rgb += c["smoke"] * (np.clip(1.5 - np.abs(at.up - curl) / 0.034, 0, 1) * (1 - up) * 1.1 * alive)[:, None]

    # --- the door: flung most of the way in one go, two more notches, then the shadow follows it out ---
    d = s["door"]
    if d < 12:
        notch = lambda b: np.clip(np.floor(b * 2) / 6 + min(1, (b * 2 % 1) * 6) / 6, 0, 1.02)
        opened, shut = (0.67, 0.84, 1.02)[min(2, int(d))], notch(d - 8) if d > 8 else -0.05
        low = at.up < 0.16
        heat = np.exp(-max(0.0, d - 0.8) / 0.5)
        fan = low & (s["hinge"] < opened) & (s["hinge"] > shut)
        rgb += (c["hot"] * heat + c["brass"] * 0.62 * (1 - heat)) * fan[:, None]
        lintel = s["roof"] & (np.abs(gap(walk, 0)) < 0.8) & (d < 4)
        rgb += c["hot"] * (lintel * 0.9)[:, None]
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
        # Up or down from its usual note is up or down the post, and which way round it goes
        note = float(np.clip(h.pitch, 0, 1))
        rise = note - s["usual"]
        s["usual"] += 0.15 * rise
        s["from"], s["was"] = s["post"], s["height"]
        s["height"] = float(np.clip(0.5 + 0.9 * rise, 0.24, 0.76))
        # In the intro it only plays where we're looking. Let loose, it walks the room.
        if inside_room and s["beats"] % 8 < 4:
            s["post"] = int(round(s["look"]))
        elif q.storm > 0.5:
            s["post"] += 1 if rise > 0.04 else -1 if rise < -0.04 else 2
        else:
            s["post"] = int(round(s["look"]))
    s["stab"] *= np.exp(-beats / 0.9)
    blow = max(s["stab"], 0.5 * h.level * (s["age"] < 2)) * k["horn"] * alive * q.hero_light
    if blow > 0.04 and (act >= 3 or not playing):
        near = np.abs(gap(walk, s["post"]))
        if solo == 3:
            near = np.minimum(near, np.abs(gap(walk, s["post"] + 2)))
        spread = 0.10 + 0.05 * min(1.0, s["age"])  # the chord opens as it rings
        thick = 0.025 + 0.025 * s["stab"]
        if q.storm > 0.5 and q.drops and s["age"] < 2 and gap(s["from"], s["post"]):
            # The last chord hangs on where it was, cooling
            echo = (np.abs(at.up[:, None] - s["was"] - 0.15 * np.array([-1.0, 0, 1.0])) < 0.02).any(axis=1)
            echo &= np.abs(gap(walk, s["from"])) < 0.16
            rgb[echo] = np.maximum(rgb[echo], c["horn"] * 0.7 * blow)
        off = np.abs(at.up[:, None] - s["height"] - spread * np.array([-1.0, 0, 1.0]))
        bar = (off < thick).any(axis=1) & (near < 0.16)
        halo = (np.abs(at.up - s["height"]) < 1.6 * spread) & (near < 0.16)
        rgb[halo] *= 0.1
        hot = min(1.0, 1.4 * s["stab"])
        rgb[bar] = np.minimum(1, (c["horn"] * (1 - hot) + c["hot"] * hot) * min(1.0, 0.2 + blow))
        rgb[halo & ~bar] += c["horn"] * 0.35 * min(1.0, blow)
